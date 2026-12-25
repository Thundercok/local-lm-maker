"""Minimal, readable training loop for tool_lm."""

from __future__ import annotations

import argparse
import json
import math
import random
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from tool_lm.data.generate import DEFAULT_DATA_DIR
from tool_lm.generate import generate_one, select_device
from tool_lm.metrics import compute_metrics
from tool_lm.model.tokenizer import CharTokenizer
from tool_lm.model.transformer import ModelConfig, ToolTransformer


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_git_info() -> dict[str, Any]:
    try:
        sha = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL).decode().strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], stderr=subprocess.DEVNULL).decode().strip())
        return {"git_sha": sha, "git_dirty": dirty}
    except Exception:
        return {"git_sha": None, "git_dirty": None}


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


class ToolCallDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    def __init__(self, rows: list[dict[str, Any]], tok: CharTokenizer, max_seq_len: int, mask_prompt: bool) -> None:
        self.samples: list[tuple[list[int], int]] = []
        for r in rows:
            ids, plen = tok.encode_example(r["input"], r["target"])
            if len(ids) <= max_seq_len:
                self.samples.append((ids, plen if mask_prompt else 0))
        self.pad_id = tok.pad_id

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        ids, mask_len = self.samples[idx]
        x = torch.tensor(ids[:-1], dtype=torch.long)
        y = torch.tensor(ids[1:], dtype=torch.long)
        # Mask prompt tokens (target indices strictly before mask_len - 1).
        if mask_len > 1:
            y[: mask_len - 1] = -100
        return x, y


def _collate(batch: list[tuple[torch.Tensor, torch.Tensor]], pad_id: int) -> tuple[torch.Tensor, torch.Tensor]:
    max_len = max(x.size(0) for x, _ in batch)
    xs = torch.full((len(batch), max_len), pad_id, dtype=torch.long)
    ys = torch.full((len(batch), max_len), -100, dtype=torch.long)
    for i, (x, y) in enumerate(batch):
        xs[i, : x.size(0)] = x
        ys[i, : y.size(0)] = y
    return xs, ys


def build_optimizer(model: ToolTransformer, lr: float, weight_decay: float) -> torch.optim.AdamW:
    decay = [p for p in model.parameters() if p.requires_grad and p.ndim >= 2]
    no_decay = [p for p in model.parameters() if p.requires_grad and p.ndim < 2]
    return torch.optim.AdamW(
        [{"params": decay, "weight_decay": weight_decay}, {"params": no_decay, "weight_decay": 0.0}],
        lr=lr,
        betas=(0.9, 0.95),
    )


def get_lr(step: int, total_steps: int, warmup_steps: int, peak_lr: float) -> float:
    if step < warmup_steps:
        return peak_lr * (step + 1) / max(1, warmup_steps)
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    progress = min(max(progress, 0.0), 1.0)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return peak_lr * (0.1 + 0.9 * cosine)


@torch.no_grad()
def evaluate_loss(model: ToolTransformer, loader: DataLoader[Any], device: torch.device, amp_dtype: torch.dtype | None) -> float:
    model.eval()
    total_loss, total_toks = 0.0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            logits = model(x)
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1), ignore_index=-100, reduction="sum")
        n_toks = int((y != -100).sum().item())
        total_loss += float(loss.item())
        total_toks += n_toks
    return total_loss / max(1, total_toks)


@torch.no_grad()
def eval_val_subset(model: ToolTransformer, tok: CharTokenizer, rows: list[dict[str, Any]], device: torch.device) -> dict[str, Any]:
    recs = []
    for r in rows:
        res = generate_one(model, tok, r["input"], device=device, max_new_tokens=160, temperature=0.0)
        recs.append({"input": r["input"], "gold": r["target"], "pred": res.raw_text, "latency_ms": res.latency_ms, "mean_logprob": res.mean_logprob})
    m, _ = compute_metrics(recs)
    return m


def _save_ckpt(path: Path, model: ToolTransformer, opt: torch.optim.Optimizer, tok: CharTokenizer, cfg: dict[str, Any], step: int, best_val: float) -> None:
    torch.save(
        {
            "step": step,
            "best_val": best_val,
            "model_config": model.cfg.to_dict(),
            "model_state": model.state_dict(),
            "optimizer_state": opt.state_dict(),
            "tokenizer_tokens": tok.itos,
            "run_config": cfg,
        },
        path,
    )


def main() -> None:
    p = argparse.ArgumentParser(description="Train tool_lm from scratch.")
    p.add_argument("--data-dir", type=str, default=DEFAULT_DATA_DIR)
    p.add_argument("--out-dir", type=str, required=True)
    p.add_argument("--preset", type=str, default="small", choices=["tiny", "small", "medium"])
    p.add_argument("--max-seq-len", type=int, default=256)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--max-steps", type=int, default=0, help="Optional hard step cap (0 = full epochs).")
    p.add_argument("--lr", type=float, default=6e-4)
    p.add_argument("--weight-decay", type=float, default=0.1)
    p.add_argument("--warmup-ratio", type=float, default=0.05)
    p.add_argument("--dropout", type=float, default=0.0)
    p.add_argument("--mask-prompt", type=str, default="true", choices=["true", "false"])
    p.add_argument("--eval-every", type=int, default=100)
    p.add_argument("--eval-subset", type=int, default=32)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--resume", type=str, default=None)
    args = p.parse_args()

    set_seed(args.seed)
    mask_prompt = args.mask_prompt == "true"
    device = select_device(args.device)
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else (torch.float16 if device.type == "cuda" else None)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tok = CharTokenizer()
    tok.save(out_dir / "tokenizer.json")

    train_rows = load_jsonl(Path(args.data_dir) / "train.jsonl")
    val_rows = load_jsonl(Path(args.data_dir) / "val.jsonl")
    train_ds = ToolCallDataset(train_rows, tok, args.max_seq_len, mask_prompt)
    val_ds = ToolCallDataset(val_rows, tok, args.max_seq_len, mask_prompt)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=lambda b: _collate(b, tok.pad_id))
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, collate_fn=lambda b: _collate(b, tok.pad_id))

    model_cfg = ModelConfig.from_preset(args.preset, vocab_size=tok.vocab_size, max_seq_len=args.max_seq_len, dropout=args.dropout)
    model = ToolTransformer(model_cfg).to(device)
    opt = build_optimizer(model, args.lr, args.weight_decay)

    stats = model.count_parameters()
    total_steps = args.max_steps if args.max_steps > 0 else args.epochs * max(1, len(train_loader))
    warmup_steps = max(1, int(total_steps * args.warmup_ratio))
    run_cfg = {**vars(args), "mask_prompt": mask_prompt, "device_used": str(device), "amp_dtype": str(amp_dtype), **stats, **get_git_info()}
    (out_dir / "config.json").write_text(json.dumps(run_cfg, indent=2), encoding="utf-8")
    print(f"device={device} amp={amp_dtype} params={stats['total_params']:,} (non_emb={stats['non_embedding_params']:,}, {stats['param_memory_mb']} MB)")

    step, best_val = 0, float("inf")
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state"])
        opt.load_state_dict(ckpt["optimizer_state"])
        step, best_val = int(ckpt["step"]), float(ckpt["best_val"])
        print(f"Resumed from {args.resume} at step {step}")

    log_path = out_dir / "train_log.jsonl"
    subset = val_rows[: args.eval_subset]
    t_start = time.perf_counter()
    toks_seen = 0
    history: list[dict[str, Any]] = []

    print("step | tr_loss | val_loss | tok/s  | lr       | json% | exact% | tier% | esc_f1")
    for _epoch in range(args.epochs):
        for x, y in train_loader:
            if step >= total_steps:
                break
            model.train()
            lr = get_lr(step, total_steps, warmup_steps, args.lr)
            for pg in opt.param_groups:
                pg["lr"] = lr
            x, y = x.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                logits = model(x)
                loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1), ignore_index=-100)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss {loss.item()} at step {step}; aborting.")
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            if not torch.isfinite(grad_norm):
                raise RuntimeError(f"Non-finite grad_norm {grad_norm.item()} at step {step}; aborting.")
            opt.step()
            toks_seen += int((x != tok.pad_id).sum().item())
            step += 1

            if step % args.eval_every == 0 or step == 1 or step == total_steps:
                val_loss = evaluate_loss(model, val_loader, device, amp_dtype)
                sub_m = eval_val_subset(model, tok, subset, device) if subset else {}
                tps = toks_seen / max(1e-6, time.perf_counter() - t_start)
                row = {
                    "step": step,
                    "train_loss": round(float(loss.item()), 4),
                    "val_loss": round(val_loss, 4),
                    "tok_per_s": round(tps, 1),
                    "lr": round(lr, 6),
                    "val_json_pct": sub_m.get("json_validity_pct"),
                    "val_exact_pct": sub_m.get("exact_match_pct"),
                    "val_tier_pct": sub_m.get("tier_accuracy_pct"),
                    "val_esc_f1": sub_m.get("escalation_f1"),
                }
                history.append(row)
                with log_path.open("a", encoding="utf-8") as lf:
                    lf.write(json.dumps(row) + "\n")
                print(
                    f"{step:4d} | {row['train_loss']:7.4f} | {row['val_loss']:8.4f} | {row['tok_per_s']:6.0f} | "
                    f"{row['lr']:.2e} | {str(row['val_json_pct']):>5} | {str(row['val_exact_pct']):>6} | "
                    f"{str(row['val_tier_pct']):>5} | {str(row['val_esc_f1']):>6}"
                )
                if val_loss < best_val:
                    best_val = val_loss
                    _save_ckpt(out_dir / "best.pt", model, opt, tok, run_cfg, step, best_val)
                _save_ckpt(out_dir / "last.pt", model, opt, tok, run_cfg, step, best_val)
        if step >= total_steps:
            break

    summary = {"best_val_loss": round(best_val, 4), "final_step": step, "last_log": history[-1] if history else None}
    (out_dir / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
