# Stage 21: task-2 pool past 2,670, bigger arms, 3-seed vote, fresh test_v2 (synthetic only)

Auto-written by `python -m tool_lm.distill.stage21 report` (numbers only; no interpretation).

## Setup
- test_v2: 400 items, split "v2" (new templates, verbs, slot values), sha256 `d164ce446cbbe3e9ca359dc7238658d6ddbf753a99dec3a22b2bc69b909e9784`, frozen before training.
- Pool: stage 19 order (2,670) + 4434 new teacher items (shuffle seed 21) = 7104. Rounds: 7.
- Teacher wall time in stage 21: 242.1 min (generation seconds 236.4 min); seconds per new item 3.199.
- Arms ≤ 2670 reuse stage 19 checkpoints; new arms train on CPU with the stage 18 config, 3 seeds, val_hard selection.
- Ensemble: stage 20 majority vote. Old-test predictions for n ≤ 2670 come from stages 19/20 (scored once there).
- Teacher: old test 87.25, test_v2 76.75 (same few-shot labeler).

## test_v2 (clean)

| n | Single mean ± sd | Ensemble | % teacher (single / ens.) | vs previous n, singles (seeds 42, 1, 2) | vs previous n, ensemble |
|---|---|---|---|---|---|
| 0 | 31.92 ± 1.53 | 33.25 | 41.6 / 43.3 | — | — |
| 170 | 46.08 ± 0.82 | 48.25 | 60.0 / 62.9 | 88/35 p=1.9e-06; 81/21 p=1.7e-09; 78/21 p=6.9e-09 | 81/21 p=1.7e-09 |
| 335 | 48.42 ± 4.52 | 51.75 | 63.1 / 67.4 | 58/62 p=0.78; 47/49 p=0.92; 73/39 p=0.0017 | 52/38 p=0.17 |
| 670 | 44.33 ± 3.66 | 48.0 | 57.8 / 62.5 | 56/72 p=0.18; 59/71 p=0.33; 42/63 p=0.05 | 50/65 p=0.19 |
| 1340 | 43.67 ± 0.77 | 49.0 | 56.9 / 63.8 | 58/54 p=0.78; 63/50 p=0.26; 41/66 p=0.02 | 50/46 p=0.76 |
| 2670 | 52.67 ± 2.36 | 58.25 | 68.6 / 75.9 | 71/39 p=0.0029; 76/31 p=1.6e-05; 69/38 p=0.0035 | 60/23 p=6e-05 |
| 5340 | 50.58 ± 2.04 | 52.0 | 65.9 / 67.8 | 58/50 p=0.5; 44/65 p=0.055; 40/52 p=0.25 | 27/52 p=0.0066 |
| 7104 | 52.5 ± 6.86 | 55.5 | 68.4 / 72.3 | 55/54 p=1; 40/68 p=0.0091; 77/27 p=9.7e-07 | 45/31 p=0.14 |

## old test (continuity)

| n | Single mean ± sd | Ensemble | % teacher (single / ens.) | vs previous n, singles (seeds 42, 1, 2) | vs previous n, ensemble |
|---|---|---|---|---|---|
| 0 | 25.0 ± 1.41 | 28.75 | 28.7 / 33.0 | — | — |
| 170 | 43.17 ± 5.19 | 47.25 | 49.5 / 54.2 | 91/42 p=2.6e-05; 121/34 p=1.2e-12; 101/19 p=1.1e-14 | 108/34 p=3.6e-10 |
| 335 | 49.67 ± 2.05 | 56.25 | 56.9 / 64.5 | 74/31 p=3.3e-05; 65/60 p=0.72; 63/33 p=0.0029 | 73/37 p=0.00077 |
| 670 | 52.92 ± 1.94 | 53.75 | 60.7 / 61.6 | 89/56 p=0.0077; 63/51 p=0.3; 43/49 p=0.6 | 47/57 p=0.38 |
| 1340 | 53.33 ± 2.54 | 58.5 | 61.1 / 67.0 | 58/58 p=1; 47/39 p=0.45; 46/49 p=0.84 | 52/33 p=0.05 |
| 2670 | 59.75 ± 4.83 | 65.0 | 68.5 / 74.5 | 49/56 p=0.56; 66/44 p=0.045; 83/21 p=6.7e-10 | 58/32 p=0.008 |
| 5340 | 62.75 ± 1.24 | 66.75 | 71.9 / 76.5 | 72/32 p=0.00011; 46/44 p=0.92; 37/43 p=0.58 | 37/30 p=0.46 |
| 7104 | 61.75 ± 0.61 | 66.75 | 70.8 / 76.5 | 36/46 p=0.32; 37/31 p=0.54; 39/47 p=0.45 | 29/29 p=1 |

## Cost (minutes)

| n | Teacher GPU (cumulative) | Student CPU per seed | Student CPU, 3 seeds |
|---|---|---|---|
| 0 | 0.0 | 1.6 | 4.8 |
| 170 | 8.5 | 1.3 | 3.9 |
| 335 | 16.8 | 1.9 | 5.7 |
| 670 | 33.6 | 1.4 | 4.2 |
| 1340 | 67.2 | 1.9 | 5.7 |
| 2670 | 133.9 | 2.3 | 6.9 |
| 5340 | 276.2 | 4.2 | 12.6 |
| 7104 | 370.3 | 5.5 | 16.5 |

## Files
`test_v2.frozen.jsonl` + `test_v2_manifest.json`, `teacher/` (rounds r00.., state.json, oom_skips.jsonl if any, test_v2_labels.jsonl), `pool.jsonl`, `manifest.json`, `arms/`, `preds/`, `report.json`, `run.log`. Plot: `docs/distill_t2_budget_curve_ext.png`.
