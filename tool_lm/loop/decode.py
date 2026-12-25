"""Fast batched schema-constrained greedy decoding.

Produces exactly the same decision as ``generate_one(..., constrain_json=True)`` with
temperature 0, but skips the model call wherever the schema trie leaves a single
allowed character, and batches the remaining calls across items. Confidence is the
probability of each chosen option renormalised over the options the schema allowed
at that branch point (forced characters carry no information).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from tool_lm.generate import MAX_DECISION_CHARS, _decision_prefix_table, fit_prompt_ids
from tool_lm.model.tokenizer import CharTokenizer
from tool_lm.model.transformer import ToolTransformer


@dataclass(frozen=True)
class Decision:
    text: str
    min_prob: float  # lowest renormalised probability over branch points
    mean_logprob: float  # mean renormalised log-probability over branch points
    n_branches: int


@torch.no_grad()
def decode_batch(
    model: ToolTransformer,
    tok: CharTokenizer,
    prompts: list[str],
    *,
    device: torch.device,
    batch_size: int = 64,
) -> list[Decision]:
    model.eval()
    table = _decision_prefix_table()
    max_ctx = model.cfg.max_seq_len
    out: list[Decision] = []
    for start in range(0, len(prompts), batch_size):
        chunk = prompts[start : start + batch_size]
        seqs = [fit_prompt_ids(tok, p, max_ctx, MAX_DECISION_CHARS + 1)[0] for p in chunk]
        prefixes = [""] * len(chunk)
        lps: list[list[float]] = [[] for _ in chunk]
        done = [False] * len(chunk)
        while not all(done):
            pending: list[int] = []
            for i in range(len(chunk)):
                if done[i]:
                    continue
                # advance through forced characters without calling the model
                while True:
                    nxt, complete = table[prefixes[i]]
                    if complete:
                        done[i] = True
                        break
                    if len(nxt) == 1:
                        ch = next(iter(nxt))
                        prefixes[i] += ch
                        seqs[i].append(tok.stoi[ch])
                        continue
                    pending.append(i)
                    break
            if not pending:
                break
            max_len = max(len(seqs[i]) for i in pending)
            x = torch.full((len(pending), max_len), tok.pad_id, dtype=torch.long)
            for row, i in enumerate(pending):
                x[row, : len(seqs[i])] = torch.tensor(seqs[i], dtype=torch.long)
            logits = model(x.to(device))
            for row, i in enumerate(pending):
                last = logits[row, len(seqs[i]) - 1].float()
                options = sorted(table[prefixes[i]][0])
                opt_ids = torch.tensor([tok.stoi[c] for c in options], device=last.device)
                sub = last[opt_ids]
                k = int(torch.argmax(sub).item())  # same as argmax over masked full logits
                lps[i].append(float(F.log_softmax(sub, dim=-1)[k].item()))
                prefixes[i] += options[k]
                seqs[i].append(int(opt_ids[k].item()))
        for i in range(len(chunk)):
            lp = lps[i]
            out.append(
                Decision(
                    text=prefixes[i],
                    min_prob=math.exp(min(lp)) if lp else 1.0,
                    mean_logprob=sum(lp) / len(lp) if lp else 0.0,
                    n_branches=len(lp),
                )
            )
    return out


def exact_match(model: ToolTransformer, tok: CharTokenizer, rows: list[dict], *, device: torch.device, label_key: str = "target") -> float:
    """Exact-match % of constrained decisions against ``rows[label_key]``."""
    if not rows:
        return float("nan")
    preds = decode_batch(model, tok, [r["input"] for r in rows], device=device)
    hits = sum(p.text == r[label_key] for p, r in zip(preds, rows))
    return 100.0 * hits / len(rows)
