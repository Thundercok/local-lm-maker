"""Loop v0 runner: onboarding seed -> rounds of work, correction, short update, gate.

Modes
- ``loop``          C1 outcome + C2 teacher + C3 human (decaying budget), combined.
- ``teacher_only``  every logged item labelled by the teacher's majority vote; no human.
- ``oracle``        every logged item labelled by a human (upper bound; costs n labels/round).
- ``static``        no updates after round 0 (the "no loop" baseline).

Usage
    python -m tool_lm.loop.run --out-dir runs/loop/seed300_s0 --mode loop --seed 0
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import random
import time
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from tool_lm.data.generate import DEFAULT_DATA_DIR, _normalize
from tool_lm.data.heldout import HELDOUT_SPLIT
from tool_lm.loop.correctors import HumanOracle, OutcomeSignal, SimulatedTeacher
from tool_lm.loop.decode import decode_batch, exact_match
from tool_lm.loop.stream import WorkStream, load_split, select_seed
from tool_lm.model.tokenizer import CharTokenizer
from tool_lm.model.transformer import ModelConfig, ToolTransformer
from tool_lm.train import ToolCallDataset, _collate, build_optimizer

MODES = ("loop", "teacher_only", "oracle", "static")
GATES = ("anchor", "work_mix")


@dataclass
class LoopConfig:
    mode: str = "loop"
    seed: int = 0
    data_dir: str = DEFAULT_DATA_DIR
    preset: str = "tiny"
    max_seq_len: int = 192
    threads: int = 2
    # round 0: onboarding
    seed_size: int = 300
    seed_epochs: int = 40
    seed_min_steps: int = 200
    # work stream
    rounds: int = 8
    stream_per_round: int = 200
    drift_per_round: float = 0.15
    drift_max: float = 0.6
    # C1 outcome signal
    c1_detect: float = 0.7
    c1_false_alarm: float = 0.05
    c1_label_rate: float = 0.3
    confident_min_prob: float = 0.8
    # C2 teacher
    teacher_accuracy: float = 0.9
    teacher_k: int = 3
    # C3 human
    human_b0: int = 40
    human_gamma: float = 0.6
    audit_frac: float = 0.05
    teacher_precision_floor: float = 0.95
    # update
    update_steps: int = 150
    update_lr: float = 3e-4
    batch_size: int = 32
    replay_ratio: float = 2.0
    holdout_frac: float = 0.2
    # gate
    anchor_max_drop_pp: float = 1.0
    # "anchor" (v0): val may drop <= anchor_max_drop_pp and the recent holdout may not get worse.
    # "work_mix": score = (1 - w) * val + w * recent, w = this round's new-domain share; the candidate's
    # mix may drop <= anchor_max_drop_pp and val may drop <= anchor_floor_pp. The recent set is the
    # held-out external labels of the last recent_window rounds, kept out of the replay buffer.
    gate: str = "anchor"
    anchor_floor_pp: float = 5.0
    recent_window: int = 3
    # reporting
    report_limit: int = 0  # 0 = full test_id / test_ood (reported as test_new_domain) / test_heldout
    extra: dict[str, Any] = field(default_factory=dict)


def train_steps(model: ToolTransformer, tok: CharTokenizer, rows: list[dict[str, Any]], *, steps: int, lr: float,
                batch_size: int, seed: int, device: torch.device) -> float:
    """Short supervised update on ``rows`` (input/target). Returns last loss."""
    if steps <= 0 or not rows:
        return float("nan")
    ds = ToolCallDataset(rows, tok, model.cfg.max_seq_len, mask_prompt=True)
    gen = torch.Generator().manual_seed(seed)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True, generator=gen, collate_fn=lambda b: _collate(b, tok.pad_id))
    opt = build_optimizer(model, lr, weight_decay=0.1)
    warmup = max(1, steps // 20)
    model.train()
    step, last = 0, float("nan")
    while step < steps:
        for x, y in loader:
            if step >= steps:
                break
            for pg in opt.param_groups:
                pg["lr"] = lr * min(1.0, (step + 1) / warmup)
            x, y = x.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)
            logits = model(x)
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1), ignore_index=-100)
            if not torch.isfinite(loss):
                raise RuntimeError(f"non-finite loss at update step {step}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            last = float(loss.item())
            step += 1
    model.eval()
    return last


def gate_decision(gate: str, *, champ_anchor: float, cand_anchor: float, champ_recent: float | None,
                  cand_recent: float | None, new_share: float, max_drop_pp: float, floor_pp: float) -> tuple[bool, dict[str, Any]]:
    """Promote or roll back. Pure: scores are exact-match percentages on the same item sets."""
    if gate == "anchor" or champ_recent is None or cand_recent is None:
        recent_ok = cand_recent is None or champ_recent is None or cand_recent >= champ_recent
        return cand_anchor >= champ_anchor - max_drop_pp and recent_ok, {}
    if gate != "work_mix":
        raise ValueError(f"gate must be one of {GATES}")
    w = min(max(new_share, 0.0), 1.0)
    champ_mix = (1.0 - w) * champ_anchor + w * champ_recent
    cand_mix = (1.0 - w) * cand_anchor + w * cand_recent
    ok = cand_mix >= champ_mix - max_drop_pp and cand_anchor >= champ_anchor - floor_pp
    return ok, {"mix_weight": round(w, 3), "champion_mix": round(champ_mix, 2), "candidate_mix": round(cand_mix, 2)}


def _majority(labels: list[str]) -> tuple[str, int]:
    lab, n = Counter(labels).most_common(1)[0]
    return lab, n


def correct_round(cfg: LoopConfig, items: list[dict[str, Any]], preds: list[Any], round_idx: int, rng: random.Random,
                  c1: OutcomeSignal, teacher: SimulatedTeacher, human: HumanOracle, budget: int,
                  audit_state: dict[str, int]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Turn one round of logged work into accepted corrections. Returns (accepted, stats)."""
    accepted: list[dict[str, Any]] = []
    human_before = human.used
    if cfg.mode == "static":
        return [], {"human_used": 0, "dropped": len(items)}
    if cfg.mode == "oracle":
        for it in items:
            accepted.append({"input": it["input"], "target": human.label(it["target"]), "source": "c3", "gold": it["target"]})
        return accepted, {"human_used": human.used - human_before, "dropped": 0}
    if cfg.mode == "teacher_only":
        for it in items:
            lab, _ = _majority(teacher.samples(it["input"], it["target"], round_idx))
            accepted.append({"input": it["input"], "target": lab, "source": "c2", "gold": it["target"]})
        return accepted, {"human_used": 0, "dropped": 0}

    queue: list[dict[str, Any]] = []
    c2_accepted: list[dict[str, Any]] = []
    for it, pr in zip(items, preds):
        out = c1(it["input"], pr.text, it["target"], round_idx)
        if out.label is not None:
            accepted.append({"input": it["input"], "target": out.label, "source": "c1_label", "gold": it["target"]})
            continue
        if out.ok and pr.min_prob >= cfg.confident_min_prob:
            accepted.append({"input": it["input"], "target": pr.text, "source": "c1_ok", "gold": it["target"]})
            continue
        samples = teacher.samples(it["input"], it["target"], round_idx)
        lab, votes = _majority(samples)
        contradicted = (not out.ok and lab == pr.text) or (out.ok and lab != pr.text)
        if votes == cfg.teacher_k and not contradicted:
            rec = {"input": it["input"], "target": lab, "source": "c2", "gold": it["target"]}
            accepted.append(rec)
            c2_accepted.append(rec)
        else:
            queue.append(it)

    rng.shuffle(queue)
    to_human, dropped = queue[:budget], queue[budget:]
    for it in to_human:
        accepted.append({"input": it["input"], "target": human.label(it["target"]), "source": "c3", "gold": it["target"]})

    # spot audits of teacher labels (count as human labels); fix what the audit catches
    n_audit = min(len(c2_accepted), math.ceil(cfg.audit_frac * len(c2_accepted))) if c2_accepted else 0
    for rec in rng.sample(c2_accepted, n_audit):
        truth = human.label(rec["gold"])
        audit_state["audited"] += 1
        audit_state["teacher_right"] += int(truth == rec["target"])
        if truth != rec["target"]:
            rec["target"], rec["source"] = truth, "c3_audit"
    return accepted, {"human_used": human.used - human_before, "dropped": len(dropped), "queued": len(queue)}


def run(cfg: LoopConfig, out_dir: Path) -> list[dict[str, Any]]:
    if cfg.mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    if cfg.gate not in GATES:
        raise ValueError(f"gate must be one of {GATES}")
    torch.set_num_threads(cfg.threads)
    torch.manual_seed(cfg.seed)
    rng = random.Random(cfg.seed)
    # The work stream gets its own RNG so that every mode sees the same requests for a given seed.
    # Sharing `rng` with correct_round/replay made the stream depend on how many draws the mode used,
    # so loop vs teacher_only vs static were not paired on their inputs after round 1.
    stream_rng = random.Random(1_000_003 * (cfg.seed + 1))
    device = torch.device("cpu")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")

    tok = CharTokenizer()
    splits = {n: load_split(cfg.data_dir, n) for n in ("train", "val", "test_id", "test_ood")}
    # test_ood shares templates and entity pools with the stream's new-domain requests (TL-01), so the
    # loop reports it as test_new_domain. test_heldout (tool_lm/data/heldout.py) uses a third template and
    # word-pool family the stream never draws from; older data dirs without it report None.
    heldout_path = Path(cfg.data_dir) / f"{HELDOUT_SPLIT}.jsonl"
    splits[HELDOUT_SPLIT] = load_split(cfg.data_dir, HELDOUT_SPLIT) if heldout_path.exists() else []
    anchor = splits["val"]
    report = {n: (splits[n][: cfg.report_limit] if cfg.report_limit else splits[n])
              for n in ("test_id", "test_ood", HELDOUT_SPLIT)}
    exclude = {_normalize(r["input"]) for n in ("val", "test_id", "test_ood", HELDOUT_SPLIT) for r in splits[n]}

    model = ToolTransformer(ModelConfig.from_preset(cfg.preset, vocab_size=tok.vocab_size, max_seq_len=cfg.max_seq_len)).to(device)
    seed_rows = select_seed(splits["train"], cfg.seed_size, rng)
    seed_steps = max(cfg.seed_min_steps, math.ceil(cfg.seed_epochs * len(seed_rows) / cfg.batch_size)) if seed_rows else 0
    t0 = time.perf_counter()
    train_steps(model, tok, seed_rows, steps=seed_steps, lr=6e-4, batch_size=cfg.batch_size, seed=cfg.seed, device=device)

    stream = WorkStream(exclude, stream_rng, cfg.drift_per_round, cfg.drift_max)
    c1 = OutcomeSignal(cfg.c1_detect, cfg.c1_false_alarm, cfg.c1_label_rate, cfg.seed)
    teacher = SimulatedTeacher(cfg.teacher_accuracy, cfg.teacher_k, cfg.seed)
    human = HumanOracle()
    audit_state = {"audited": 0, "teacher_right": 0}
    buffer: list[dict[str, Any]] = [dict(r) for r in seed_rows]
    budget_boost = 1.0
    recent_rounds: list[list[dict[str, Any]]] = []  # work_mix: held-out labels per round, never trained on

    champion_anchor = exact_match(model, tok, anchor, device=device)
    log: list[dict[str, Any]] = []

    def _report(round_idx: int, extra: dict[str, Any]) -> dict[str, Any]:
        row = {
            "round": round_idx,
            "mode": cfg.mode,
            "seed": cfg.seed,
            "seed_size": cfg.seed_size,
            "test_id_exact": round(exact_match(model, tok, report["test_id"], device=device), 2),
            "test_new_domain_exact": round(exact_match(model, tok, report["test_ood"], device=device), 2),
            "test_heldout_exact": (round(exact_match(model, tok, report[HELDOUT_SPLIT], device=device), 2)
                                   if report[HELDOUT_SPLIT] else None),
            "anchor_exact": round(champion_anchor, 2),
            "human_labels_cum": human.used,
            "elapsed_s": round(time.perf_counter() - t0, 1),
            **extra,
        }
        log.append(row)
        with (out_dir / "rounds.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
        print(json.dumps(row), flush=True)
        return row

    (out_dir / "rounds.jsonl").write_text("", encoding="utf-8")
    _report(0, {"seed_steps": seed_steps})

    for r in range(1, cfg.rounds + 1):
        items = stream.sample(r, cfg.stream_per_round)
        preds = decode_batch(model, tok, [it["input"] for it in items], device=device)
        work_err = 100.0 * sum(p.text != it["target"] for p, it in zip(preds, items)) / len(items)
        new_share = sum(it["domain"] == "new" for it in items) / len(items)

        budget = int(round(cfg.human_b0 * (cfg.human_gamma ** (r - 1)) * budget_boost))
        accepted, cstats = correct_round(cfg, items, preds, r, rng, c1, teacher, human, budget, audit_state)
        label_prec = (100.0 * sum(a["target"] == a["gold"] for a in accepted) / len(accepted)) if accepted else None
        by_source = Counter(a["source"] for a in accepted)

        promoted = False
        cand_anchor = champion_anchor
        if accepted:
            rng.shuffle(accepted)
            # Recent holdout only from externally labelled items: a c1_ok label *is* the
            # champion's own prediction, so it would bias the comparison toward the champion.
            external = [a for a in accepted if a["source"] != "c1_ok"]
            n_hold = int(cfg.holdout_frac * len(external))
            held_now = external[:n_hold]
            held = {id(a) for a in held_now}
            if cfg.gate == "work_mix":
                recent_rounds = (recent_rounds + [held_now])[-max(cfg.recent_window, 1):]
                holdout = [a for rnd in recent_rounds for a in rnd]
            else:
                holdout = held_now
            fresh = [a for a in accepted if id(a) not in held]
            n_replay = min(len(buffer), int(cfg.replay_ratio * len(fresh)))
            batch_rows = fresh + rng.sample(buffer, n_replay)
            candidate = copy.deepcopy(model)
            train_steps(candidate, tok, batch_rows, steps=cfg.update_steps, lr=cfg.update_lr,
                        batch_size=cfg.batch_size, seed=cfg.seed * 1000 + r, device=device)
            cand_anchor = exact_match(candidate, tok, anchor, device=device)
            if holdout:
                champ_recent = exact_match(model, tok, holdout, device=device)
                cand_recent = exact_match(candidate, tok, holdout, device=device)
            else:
                champ_recent = cand_recent = None
            promoted, gate_info = gate_decision(cfg.gate, champ_anchor=champion_anchor, cand_anchor=cand_anchor,
                                                champ_recent=champ_recent, cand_recent=cand_recent, new_share=new_share,
                                                max_drop_pp=cfg.anchor_max_drop_pp, floor_pp=cfg.anchor_floor_pp)
            if promoted:
                model, champion_anchor = candidate, cand_anchor
            keep_out = held if cfg.gate == "work_mix" else set()
            buffer.extend({"input": a["input"], "target": a["target"]} for a in accepted if id(a) not in keep_out)
            recent_n = len(holdout)
        else:
            champ_recent = cand_recent = None
            gate_info, recent_n = {}, 0

        teacher_prec_est = (audit_state["teacher_right"] / audit_state["audited"]) if audit_state["audited"] else None
        if cfg.mode == "loop":
            low = teacher_prec_est is not None and audit_state["audited"] >= 10 and teacher_prec_est < cfg.teacher_precision_floor
            budget_boost = 2.0 if low else 1.0

        _report(r, {
            "work_error_pct": round(work_err, 2),
            "new_domain_share": round(new_share, 3),
            "human_budget": budget if cfg.mode == "loop" else None,
            "human_labels_round": cstats["human_used"],
            "accepted": len(accepted),
            "dropped": cstats.get("dropped", 0),
            "label_precision_pct": round(label_prec, 2) if label_prec is not None else None,
            "by_source": dict(by_source),
            "recent_champion": round(champ_recent, 2) if champ_recent is not None else None,
            "recent_candidate": round(cand_recent, 2) if cand_recent is not None else None,
            "candidate_anchor": round(cand_anchor, 2),
            "promoted": promoted,
            "gate": cfg.gate,
            "recent_n": recent_n,
            **gate_info,
            "teacher_precision_est": round(teacher_prec_est, 4) if teacher_prec_est is not None else None,
            "buffer_size": len(buffer),
        })
    torch.save({"model_config": model.cfg.to_dict(), "model_state": model.state_dict(), "tokenizer_tokens": tok.itos},
               out_dir / "champion.pt")
    tok.save(out_dir / "tokenizer.json")
    return log


def main() -> None:
    p = argparse.ArgumentParser(description="Run learn-from-corrections loop v0 (CPU, offline).")
    p.add_argument("--out-dir", required=True)
    for f_name, f_def in LoopConfig.__dataclass_fields__.items():
        if f_name == "extra":
            continue
        default = f_def.default
        p.add_argument(f"--{f_name.replace('_', '-')}", type=type(default), default=default)
    args = vars(p.parse_args())
    out_dir = Path(args.pop("out_dir"))
    run(LoopConfig(**args), out_dir)


if __name__ == "__main__":
    main()
