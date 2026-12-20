"""Inference and decoding for tool_lm (greedy default, optional JSON constraint)."""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from tool_lm.data.schema import validate_tool_call
from tool_lm.model.tokenizer import CharTokenizer
from tool_lm.model.transformer import ModelConfig, ToolTransformer


def select_device(requested: str = "auto") -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class _JsonPrefixFilter:
    """Minimal state-machine filter preventing obvious malformed JSON tokens.

    Tracks brace/bracket nesting and string quoting. Kept strictly optional
    (off by default) so raw model capability is measured honestly.
    """

    def __init__(self, tokenizer: CharTokenizer) -> None:
        self.tok = tokenizer
        self.in_string = False
        self.escape = False
        self.stack: list[str] = []
        self.started = False
        self.finished = False

    def feed(self, ch: str) -> None:
        if self.finished:
            return
        if self.in_string:
            if self.escape:
                self.escape = False
            elif ch == "\\":
                self.escape = True
            elif ch == '"':
                self.in_string = False
            return
        if ch == "{":
            self.started = True
            self.stack.append("}")
        elif ch == "[":
            self.started = True
            self.stack.append("]")
        elif ch == '"':
            self.in_string = True
        elif ch in ("}", "]"):
            if self.stack and self.stack[-1] == ch:
                self.stack.pop()
                if self.started and not self.stack:
                    self.finished = True

    def allowed_mask(self, vocab_size: int, device: torch.device) -> torch.Tensor:
        mask = torch.zeros(vocab_size, dtype=torch.bool, device=device)
        if not self.started:
            mask[self.tok.stoi["{"]] = True
            return mask
        if self.finished:
            mask[self.tok.eos_id] = True
            return mask
        if self.in_string:
            for tid, ch in enumerate(self.tok.itos):
                if tid in self.tok._special_ids:
                    continue
                if len(ch) == 1:
                    mask[tid] = True
            return mask
        # Outside string while inside object/array: allow JSON structural chars, digits, and literals.
        for ch in '{}"[],:truefalsn0123456789-':
            if ch in self.tok.stoi:
                mask[self.tok.stoi[ch]] = True
        if self.stack:
            # Only allow the matching closer.
            for closer in ("}", "]"):
                if closer != self.stack[-1] and closer in self.tok.stoi:
                    mask[self.tok.stoi[closer]] = False
        return mask


@dataclass(frozen=True)
class GenerationResult:
    raw_text: str
    valid_json: bool
    valid_schema: bool
    schema_error: str | None
    latency_ms: float
    mean_logprob: float
    min_logprob: float
    num_tokens: int


@torch.no_grad()
def generate_one(
    model: ToolTransformer,
    tokenizer: CharTokenizer,
    prompt_text: str,
    *,
    device: torch.device,
    max_new_tokens: int = 160,
    temperature: float = 0.0,
    top_k: int = 0,
    constrain_json: bool = False,
) -> GenerationResult:
    """Generate one tool-call completion for ``prompt_text``."""
    model.eval()
    prompt_ids = tokenizer.encode_prompt(prompt_text)
    max_ctx = model.cfg.max_seq_len
    if len(prompt_ids) >= max_ctx:
        prompt_ids = prompt_ids[: max_ctx - 1]
    ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)

    prefix_filter = _JsonPrefixFilter(tokenizer) if constrain_json else None
    gen_ids: list[int] = []
    logprobs: list[float] = []

    t0 = time.perf_counter()
    for _ in range(max_new_tokens):
        if ids.size(1) >= max_ctx:
            break
        logits = model(ids)[0, -1, :]
        if prefix_filter is not None:
            allowed = prefix_filter.allowed_mask(logits.size(0), device=device)
            if allowed.any():
                logits = logits.masked_fill(~allowed, float("-inf"))

        if temperature <= 0.0:
            log_p = F.log_softmax(logits.float(), dim=-1)
            next_id = int(torch.argmax(log_p).item())
            chosen_lp = float(log_p[next_id].item())
        else:
            scaled = logits.float() / temperature
            if top_k > 0:
                v, _ = torch.topk(scaled, min(top_k, scaled.size(-1)))
                scaled = scaled.masked_fill(scaled < v[-1], float("-inf"))
            log_p = F.log_softmax(scaled, dim=-1)
            probs = torch.exp(log_p)
            next_id = int(torch.multinomial(probs, num_samples=1).item())
            chosen_lp = float(log_p[next_id].item())

        logprobs.append(chosen_lp)
        if next_id == tokenizer.eos_id:
            break
        gen_ids.append(next_id)
        if prefix_filter is not None:
            prefix_filter.feed(tokenizer.itos[next_id])
        ids = torch.cat([ids, torch.tensor([[next_id]], dtype=torch.long, device=device)], dim=1)

    latency_ms = (time.perf_counter() - t0) * 1000.0
    raw = tokenizer.decode(gen_ids, skip_special=False)
    val = validate_tool_call(raw)
    mean_lp = sum(logprobs) / len(logprobs) if logprobs else 0.0
    min_lp = min(logprobs) if logprobs else 0.0
    return GenerationResult(
        raw_text=raw,
        valid_json=val.valid_json,
        valid_schema=val.valid_schema,
        schema_error=val.error,
        latency_ms=latency_ms,
        mean_logprob=mean_lp,
        min_logprob=min_lp,
        num_tokens=len(gen_ids),
    )


def load_checkpoint(ckpt_path: str | Path, device: torch.device) -> tuple[ToolTransformer, CharTokenizer, dict[str, Any]]:
    ckpt_file = Path(ckpt_path)
    ckpt = torch.load(ckpt_file, map_location=device, weights_only=False)
    cfg = ModelConfig(**ckpt["model_config"])
    tok_path = ckpt_file.parent / "tokenizer.json"
    tokenizer = CharTokenizer.load(tok_path) if tok_path.exists() else CharTokenizer(ckpt["tokenizer_tokens"])
    model = ToolTransformer(cfg).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, tokenizer, ckpt


def main() -> None:
    p = argparse.ArgumentParser(description="Generate tool calls from a trained tool_lm checkpoint.")
    p.add_argument("--checkpoint", type=str, required=True)
    p.add_argument("--prompt", type=str, default=None, help="Single prompt; omit for interactive mode.")
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--max-new-tokens", type=int, default=160)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--top-k", type=int, default=0)
    p.add_argument("--constrain-json", action="store_true", help="Enable optional JSON prefix filter (off by default).")
    args = p.parse_args()

    device = select_device(args.device)
    model, tokenizer, _ = load_checkpoint(args.checkpoint, device)

    def _run_one(text: str) -> None:
        res = generate_one(
            model,
            tokenizer,
            text,
            device=device,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            constrain_json=args.constrain_json,
        )
        print(f"raw:       {res.raw_text}")
        print(f"json_ok:   {res.valid_json} | schema_ok: {res.valid_schema}" + (f" ({res.schema_error})" if res.schema_error else ""))
        print(f"latency:   {res.latency_ms:.1f} ms | tokens: {res.num_tokens} | mean_lp: {res.mean_logprob:.3f} | min_lp: {res.min_logprob:.3f}")

    if args.prompt is not None:
        _run_one(args.prompt)
        return

    print("Interactive tool_lm CLI (empty line or Ctrl-D to exit).")
    while True:
        try:
            line = input("> ").strip()
        except EOFError:
            break
        if not line:
            break
        _run_one(line)


if __name__ == "__main__":
    main()
