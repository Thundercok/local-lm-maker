# fp16 nulls (H6/H7) vs the 4-bit H3 effect: power and design check

**Exploratory, post hoc.** Written 2026-12-24 after every result below was known. Not pre-registered.
It reads only committed raw `results.json` and eval `tuned.jsonl` files; it trains and generates nothing.

Reproduce (from `archive/h1_h7_20261221`): `python audit/fp16_power_check_20261224/run.py` (stdlib only, ~1 s).
Output: [`results.json`](results.json).

## 1. Stored p-values recompute

All 8 primary tests (H3 4-bit ×2, H5 Llama fp16 ×2, H6 ×2, H7 ×2) recompute exactly from their discordant
counts with a two-sided exact McNemar test (`all_stored_p_recompute: true`).

| Run | n (shared B1) | self-only | human-only | diff | p |
|:---|---:|---:|---:|---:|---:|
| H3 Qwen3-8B 4-bit MLX, s0 | 140 | 18 | 6 | +8.6 pp | 0.0227 |
| H3 Qwen3-8B 4-bit MLX, s1 | 144 | 19 | 5 | +9.7 pp | 0.0066 |
| H6 Qwen3-8B fp16, 194 pairs, s0 | 92 | 3 | 6 | −3.3 pp | 0.508 |
| H6 Qwen3-8B fp16, 194 pairs, s1 | 79 | 4 | 5 | −1.3 pp | 1.000 |
| H7 Qwen3-8B fp16, 229 pairs, s0 | 93 | 8 | 2 | +6.5 pp | 0.109 |
| H7 Qwen3-8B fp16, 229 pairs, s1 | 78 | 2 | 4 | −2.6 pp | 0.688 |

## 2. The 4-bit and fp16 runs share no evaluation items

| Eval set | items | overlap with H3 4-bit |
|:---|---:|---:|
| H3 4-bit MLX | 500 | — |
| H5 Llama fp16 | 500 | 0 |
| H6/H7 Qwen fp16 | 319 | 0 |

So the 4-bit → fp16 contrast changes four things at once: precision, runtime (MLX on Apple Silicon vs
PyTorch/PEFT on 2×T4), evaluation items, and shared-B1 sample size (≈140 vs ≈85). "The effect is sensitive to
precision" is one possible reading; the design cannot separate it from the other three.

## 3. The fp16 tests had about a coin-flip chance to see a 4-bit-sized effect

If fp16 Qwen had the same pattern as 4-bit H3 (16.9% of shared items discordant, 77% of those favouring
`self`), an exact McNemar test at α = 0.05 would reject per seed with probability (Monte Carlo, 20,000 reps,
seed 20261224):

| shared n | 78 | 79 | 92 | 93 | 140 | 200 | 300 |
|:---|---:|---:|---:|---:|---:|---:|---:|
| power | 0.41 | 0.42 | 0.49 | 0.50 | 0.71 | 0.87 | 0.97 |

Both seeds missing a real 4-bit-sized effect would happen roughly 25% of the time. The observed fp16 discordant
rate is lower (9.9%), which would push power lower still. Reading: H6/H7 `not_distinguishable` is weak
evidence of absence; it does not show the effect disappears at fp16.

## What this changes (suggestion, not applied to any submitted manuscript)

- Word the fp16 result as "not replicated under a design that also changes runtime, items and n; per-seed
  power ≈ 0.4–0.5 for the 4-bit effect size", not as "precision-sensitive".
- Cheapest discriminating run: 4-bit MLX on the same 319 fp16 items (holdout_819[500:]) with the same 229 pairs,
  2 seeds. Same result as fp16 → items/runtime, not precision. 4-bit effect returns → precision.
- Shared-B1 n is capped by format validity (fp16 Qwen: 162–205 of 319 outputs format-valid). Raising n is
  what buys power; ≈200 shared items gives ≈0.87.
