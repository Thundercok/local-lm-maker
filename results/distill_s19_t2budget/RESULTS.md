# Stage 19: task-2 teacher-data budget curve

Git a0248b71 (+ uncommitted stage19.py). Seeds 42, 1, 2. Pool sha c7d8984a…, test sha d81a6eac…, val_hard sha 2e6f0f12…
Training finished in the child session; `stage19 report` run afterwards by the coordinating session.

**Teacher-data budget curve (stage 19).** Same span student and `val_hard` selection. Nested subsets of one shuffled pool of 2,670 teacher items (the 1,340 from stage 16 plus 1,330 new), 3 seeds each, frozen test scored once per run.

| Teacher items | Exact, mean ± sd [min–max] | % of teacher | Arg exact | vs previous n, per seed p | Cost, one seed (min) |
|---|---|---|---|---|---|
| 0 | 25.00 ± 1.41 [24.0–27.0] | 29 | 20.53 | — | 1.6 |
| 170 | 43.17 ± 5.19 [36.25–48.75] | 49 | 42.49 | ≤ 2.6e-5 (all 3) | 9.8 |
| 335 | 49.67 ± 2.05 [47.0–52.0] | 57 | 51.55 | 3e-5, 0.72, 0.003 | 18.7 |
| 670 | 52.92 ± 1.94 [50.5–55.25] | 61 | 52.87 | 0.008, 0.30, 0.60 | 35.0 |
| 1340 | 53.33 ± 2.54 [49.75–55.25] | 61 | 52.65 | 1.0, 0.45, 0.84 | 69.1 |
| 2670 | 59.75 ± 4.83 [53.5–65.25] | 68 | 58.50 | 0.56, 0.045, 7e-10 | 136.2 |

- Verdict: fast gain up to ~335 items, flat from 670 to 1,340, then a noisy rise at 2,670 (one seed of three clearly better). Not saturated, but each extra point now costs about 10 teacher-GPU minutes.
- 335 items give 83% of the 2,670-item score for 14% of the teacher cost.
- The 1,340 arm here (53.3) is below stage 18's 58.4: a different mix of items from the shuffled pool. Seed and subset noise of ±5 points is real at this size.
- `val_hard` vs test, 18 runs: r = 0.81 (arm means 0.93). It no longer ranks 2,670 above 1,340 per seed.
- Teacher cost: 3.0 s per item on the M1 (133.9 min for the full pool; 76 min new in this stage). Student training: 31.4 min CPU for all 18 runs.
- Chart: `docs/distill_t2_budget_curve.png`. Details: `runs/distill_s19_t2budget/RESULTS.md`, `report.json`.
