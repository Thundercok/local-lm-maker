"""Inference and decoding for tool_lm (greedy default, optional JSON constraint)."""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from tool_lm.data.schema import ABSTAIN_REASONS, ACTIONS, LANES, SLASH_COMMANDS, TIERS, validate_tool_call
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


def all_valid_decisions() -> tuple[str, ...]:
    """Every canonical decision string the schema accepts (finite: 384 strings)."""
    return _valid_decisions_cached()


@lru_cache(maxsize=1)
def _valid_decisions_cached() -> tuple[str, ...]:
    out: list[str] = []
    for action in ACTIONS:
        for tier in TIERS:
            for lane in LANES:
                for command in (None, *SLASH_COMMANDS):
                    for reason in (None, *ABSTAIN_REASONS):
                        payload = {"action": action, "tier": tier, "lane": lane, "command": command, "reason": reason}
                        text = json.dumps(payload, ensure_ascii=True, separators=(",", ":"))
                        if validate_tool_call(text).valid_schema:
                            out.append(text)
    return tuple(sorted(out))


@lru_cache(maxsize=1)
def _decision_prefix_table() -> dict[str, tuple[frozenset[str], bool]]:
    """prefix -> (allowed next characters, prefix is a complete decision)."""
    nexts: dict[str, set[str]] = {}
    complete = set(_valid_decisions_cached())
    for text in complete:
        for i in range(len(text)):
            nexts.setdefault(text[:i], set()).add(text[i])
        nexts.setdefault(text, set())
    return {k: (frozenset(v), k in complete) for k, v in nexts.items()}


MAX_DECISION_CHARS: int = max(len(t) for t in _valid_decisions_cached())


class _SchemaTrieFilter:
    """Schema-constrained decoding over the finite set of valid canonical decisions.

    The output space is enumerable, so instead of a generic JSON grammar the mask only
    allows characters that keep the prefix inside the set of schema-valid canonical
    strings, and forces ``<eos>`` once a full decision is emitted. Any completed
    generation is therefore valid JSON *and* valid schema. Kept strictly optional
    (off by default) so raw model capability is still measured honestly.
    """

    def __init__(self, tokenizer: CharTokenizer) -> None:
        self.tok = tokenizer
        self.table = _decision_prefix_table()
        self.prefix = ""
        missing = {ch for ch in "".join(_valid_decisions_cached()) if ch not in tokenizer.stoi}
        if missing:
            raise ValueError(f"Tokenizer cannot express schema characters: {sorted(missing)}")

    def feed(self, ch: str) -> None:
        self.prefix += ch

    def allowed_ids(self) -> list[int]:
        allowed_chars, is_complete = self.table.get(self.prefix, (frozenset(), False))
        ids = [self.tok.stoi[ch] for ch in allowed_chars]
        if is_complete:
            ids.append(self.tok.eos_id)
        return ids

    def allowed_mask(self, vocab_size: int, device: torch.device) -> torch.Tensor:
        mask = torch.zeros(vocab_size, dtype=torch.bool, device=device)
        ids = self.allowed_ids()
        if ids:
            mask[torch.tensor(ids, dtype=torch.long, device=device)] = True
        return mask


def fit_prompt_ids(tokenizer: CharTokenizer, prompt_text: str, max_ctx: int, reserve: int) -> tuple[list[int], bool]:
    """Encode ``<bos><user>{request}<sep>`` so it always ends in ``<sep>`` and leaves ``reserve`` slots.

    Over-long requests are cut from the end of the request text (never the special tokens).
    Returns ``(ids, truncated)``.
    """
    req_ids = tokenizer.encode(prompt_text)
    budget = max_ctx - 3 - reserve
    if budget < 1:
        raise ValueError(f"max_seq_len={max_ctx} too small for reserve={reserve}")
    truncated = len(req_ids) > budget
    if truncated:
        req_ids = req_ids[:budget]
    return [tokenizer.bos_id, tokenizer.user_id, *req_ids, tokenizer.sep_id], truncated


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
    prompt_truncated: bool = False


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
    max_ctx = model.cfg.max_seq_len
    # Reserve room for a full decision + <eos> so long prompts never starve the output.
    reserve = min(max_new_tokens, MAX_DECISION_CHARS + 1)
    prompt_ids, truncated = fit_prompt_ids(tokenizer, prompt_text, max_ctx, reserve)
    ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)

    prefix_filter = _SchemaTrieFilter(tokenizer) if constrain_json else None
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
        prompt_truncated=truncated,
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
    p.add_argument("--constrain-json", action="store_true", help="Constrain decoding to schema-valid decisions (off by default).")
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
