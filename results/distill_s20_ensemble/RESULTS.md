# Stage 20: 3-seed ensembles of the stage 19 span students (synthetic only)

Question: does ensembling the 3 seeds cut seed noise and close part of the gap to the teacher, at zero teacher cost?

## Setup
- Reused the 18 stage 19 checkpoints (`runs/distill_s19_t2budget/arms/n*_s*/best.pt`). No teacher calls, no training.
- Reloaded checkpoints reproduce the stage 19 val_hard exact of every seed (checked).
- Two methods, chosen on val_hard only (mean over 6 arms):
  - probability averaging (tool-head softmax + per-token BIO softmax, then the usual argmax, span copy, assemble): 42.11;
  - majority vote over the 3 decoded JSON outputs, no majority → the seed with the best val_hard: **45.11 → chosen**.
- Frozen test (sha256 `d81a6eac…`, checked before each arm) scored once per arm. Git `28678e22`.
- Latency: median ms per request, one request at a time, CPU, first 200 test inputs. The machine was shared with other jobs; single-model latency read 5–8 ms here vs 2.4–2.9 ms in stage 17, so compare the ratio only.

## Results (frozen test, 400)

| n teacher | Ensemble exact | Single mean | Best single | % of teacher (ens.) | McNemar ens. vs each seed (fixed/broken, p; seeds 42, 1, 2) | Latency ms single / ens. |
|---|---|---|---|---|---|---|
| 0 | 28.75 | 25.00 | 27.0 | 33.0 | 38/19 0.016; 12/5 0.14; 38/19 0.016 | 7.6 / 36.7 |
| 170 | 47.25 | 43.17 | 48.75 | 54.2 | 59/15 2.6e-7; 13/19 0.38; 53/42 0.30 | 6.2 / 19.6 |
| 335 | 56.25 | 49.67 | 52.0 | 64.5 | 58/21 3.8e-5; 33/8 1.1e-4; 55/38 0.097 | 5.3 / 13.7 |
| 670 | 53.75 | 52.92 | 55.25 | 61.6 | 36/42 0.57; 28/25 0.78; 16/3 0.0044 | 6.0 / 19.2 |
| 1340 | 58.50 | 53.33 | 55.25 | 67.0 | 24/11 0.041; 34/20 0.076; 52/17 2.9e-5 | 5.5 / 14.3 |
| 2670 | 65.00 | 59.75 | 65.25 | 74.5 | 63/17 2.3e-7; 23/5 9.1e-4; 31/32 1.0 | 7.6 / 21.7 |

- The ensemble beats the seed mean at every n (+0.8 to +6.6 points). It roughly matches the best single seed (−1.5 to +4.25), and that seed is only known after testing.
- Of 18 ensemble-vs-seed comparisons, 10 favour the ensemble at p < 0.05 and none favour the seed.
- Ensemble latency is 2.6–4.8× a single model.

## Compute: ensemble vs more teacher data

| Option | Test exact | Teacher GPU min | Student CPU min | Total min |
|---|---|---|---|---|
| single @2670 (mean of 3 seeds) | 59.75 ± 4.83 | 133.9 | 2.3 | 136.2 |
| ensemble @1340 | 58.50 | 67.2 | 5.7 | 72.9 |
| ensemble @670 | 53.75 | 33.6 | 4.2 | 37.8 |
| ensemble @335 | 56.25 | 16.8 | 5.7 | 22.5 |
| ensemble @2670 | 65.00 | 133.9 | 6.9 | 140.8 |

Ensemble @1340 vs each single seed @2670 (`vs_single_2670.json`): 60/40 p=0.057; 43/51 p=0.47; 35/62 p=0.008.

## Verdict
- **Yes, ensembling is the cheaper lever here.** Ensemble @1340 reaches about the single @2670 level (58.5 vs 59.75 ± 4.83; one seed better, one tied, one worse) for 54% of the compute (72.9 vs 136.2 min). Extra student training costs about 3–5 CPU minutes; doubling the teacher data costs about 67 GPU minutes.
- It removes the seed lottery: one ensemble number replaces a ±2–5 point spread.
- Cost: 3× serving latency and 3× model size (3 × 2.5M params).
- Both levers together are best: ensemble @2670 = 65.00 (74.5% of the teacher).
- Not monotone: ensemble @670 (53.75) < @335 (56.25). The curve is still noisy at this test size.

## Caveats
- Synthetic data only; no hand labels.
- The method was chosen on val_hard (vote won by 3 points); the test was scored once per arm with the vote.
- A single test set of 400; ensemble and single seeds share test items, so per-comparison p values only.

## Files
`choose.json` (val_hard choice), `report.json` (metrics, latency, cost, git hash, shas), `vs_single_2670.json`, `arms/n<n>/test_preds.jsonl`.
