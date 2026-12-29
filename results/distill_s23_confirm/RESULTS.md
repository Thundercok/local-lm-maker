# Stage 23: confirmation on a fresh frozen test_v3 (synthetic only)

Auto-written by `python -m tool_lm.distill.stage23 report`. Raw greedy numbers; no tuning on test_v3.

## Setup
- Pre-registration `prereg.json` written 2026-12-28T23:39:24 (sha256 `9a95777f47ab6ee6…`), before test_v3 existed.
- test_v3: 400 items, split "v3" (new verbs, templates, fillers, slot values), frozen 2026-12-28T23:42:07, sha256 `6b2d614888bceb428ad95e46025cd3be66e4853a08471a8b38e642bcefe31f10`. Disjointness from train, val, old test, val_hard, test_v2 and all teacher inputs is asserted in code (`test_v3_manifest.json`).
- Arms reuse stage 19 (unmasked) and stage 22 (masked) checkpoints; no training, no new teacher labels for training. Each arm scored once.
- Teacher (Qwen3-8B-4bit, same few-shot labeler) on test_v3: exact 70.75, 20.3 GPU min.

## Results (test_v3, 400 items)

| Arm | Exact | Tool acc | Arg exact | Valid JSON | % of teacher | Primary vs this arm (fixed/broken, p) |
|---|---|---|---|---|---|---|
| teacher | 70.75 | 79.25 | 75.95 | 98.75 | 100.0 | 58/107, p = 0.00017 |
| **primary**: masked n=2670, 3-seed `avg_prob` | 58.5 | 68.0 | 63.23 | 100.0 | 82.7 | — |
| unmasked n=2670, 3-seed `avg_prob` | 52.5 | 71.0 | 53.95 | 100.0 | 74.2 | 47/23, p = 0.0056 |
| masked n=7104, 3-seed `avg_prob` | 56.25 | 69.0 | 60.48 | 100.0 | 79.5 | 45/36, p = 0.37 |
| masked n=2670, 3-seed `vote` | 53.75 | 62.25 | 55.33 | 100.0 | 76.0 | 27/8, p = 0.0019 |
| masked n=2670, seed 42 alone | 53.5 | 63.5 | 56.01 | 100.0 | 75.6 | 44/24, p = 0.021 |
| masked n=2670, seed 1 alone | 42.75 | 52.25 | 41.92 | 100.0 | 60.4 | 76/13, p = 5.4e-12 |
| masked n=2670, seed 2 alone | 56.0 | 70.25 | 58.42 | 100.0 | 79.2 | 32/22, p = 0.22 |

- Masked n=2670 single-seed mean: 50.75 ± 7.04 (sample sd; per seed [53.5, 42.75, 56.0]), 71.7% of teacher.
- fixed = items the primary gets right and the other arm gets wrong; broken = the reverse. Exact two-sided McNemar.
- Primary − unmasked n=2670 `avg_prob`: +6.00 points, 95% paired bootstrap CI [+2.00, +10.00] (10000 resamples, seed 23).

## Pre-registered verdicts
- Primary claim (masked beats unmasked at n=2670 with `avg_prob`, p < 0.05): **holds**.
- RECIPE ensemble rule → `avg_prob` if `vote` is not better on test_v3: **switch to avg_prob**.
- No correction for multiple comparisons; only the primary test was pre-registered as confirmatory.

## Files
`prereg.json`, `test_v3.frozen.jsonl`, `test_v3_manifest.json`, `preds/`, `teacher/`, `report.json`.
