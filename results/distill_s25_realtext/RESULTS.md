# Stage 25: label-free fix for over-abstention on human-written requests (MASSIVE en-US)

Auto-written by `python -m tool_lm.distill.stage25 report`. Gold labels are rule proxies over MASSIVE's human annotations; they were never used for training.

## Setup
- Pre-registration: `prereg.json` (sha256 `dd1339f4a1e93cc0…`), written before any split existed.
- `massive_test2`: 213 items, sha256 `9f1615472bb73a37c0aefee1829c38c514098fda8673e1af7634369a09dada2b`, classes {'missing_volume': 45, 'missing_calendar': 73, 'out_of_scope': 53, 'create_event': 28, 'set_reminder': 14}. Each arm scored once.
- `massive_dev`: 212 items, classes {'missing_volume': 44, 'missing_calendar': 73, 'out_of_scope': 53, 'set_reminder': 14, 'create_event': 28}. Every choice was made here.
- Unlabeled pool: 1500 inputs {'qa': 119, 'audio': 87, 'transport': 43, 'calendar': 696, 'takeaway': 21, 'email': 111, 'news': 56, 'alarm': 217, 'recommendation': 34, 'weather': 66, 'cooking': 18, 'social': 32}; teacher labels kept after the verbatim-span filter: 1323.
- Sizes are ~210, not 400: en-US MASSIVE has only 84 unused tool items after stage 24 (with the pre-registered day-word extension).
- Dev choices: ab_scale {'baseline_dev': 0.75, 'A': 1.0, 'B': 1.0, 'C': 1.0}; dev label acc of arms {'A': 59.43, 'B': 52.83, 'C': 52.83}, baseline_dev 60.85; chosen arm **A**.

## Results on massive_test2 (raw greedy; ab_scale only rescales the ensemble's abstain probability)

| Predictor | ab_scale | Label acc | Macro label acc | Exact (secondary) | Day acc (tool items) | Abstain rate | create_event | set_reminder | missing_calendar | missing_volume | out_of_scope |
|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline_s24 | 1.0 | 60.56 | 60.84 | 48.83 | 50.0 | 61.97 | 64.29 | 71.43 | 78.08 | 48.89 | 41.51 |
| primary_s24 | 1.0 | 60.56 | 53.91 | 55.4 | 35.71 | 80.75 | 39.29 | 28.57 | 65.75 | 75.56 | 60.38 |
| baseline_dev | 0.75 | 59.15 | 59.64 | 47.42 | 50.0 | 60.56 | 64.29 | 71.43 | 78.08 | 46.67 | 37.74 |
| A | 1.0 | 60.56 | 53.91 | 55.4 | 35.71 | 80.75 | 39.29 | 28.57 | 65.75 | 75.56 | 60.38 |
| B | 1.0 | 58.22 | 61.59 | 50.23 | 52.38 | 82.16 | 42.86 | 78.57 | 35.62 | 62.22 | 88.68 |
| C | 1.0 | 58.22 | 61.59 | 50.23 | 52.38 | 82.16 | 42.86 | 78.57 | 35.62 | 62.22 | 88.68 |
| teacher | - | 49.3 | 60.88 | 36.15 | 83.33 | 54.93 | 75.0 | 100 | 15.07 | 20.0 | 94.34 |

## Pre-registered primary test
- A 60.56 vs baseline_dev 59.15 (diff 1.41, 95% CI [-5.63, 8.92]), McNemar 33/30, p = 0.8 → **not significant**.

## Other comparisons (McNemar fixed/broken, p; first arm vs second)
- A vs baseline_s24: 30/30, p = 1.0
- A vs primary_s24: 0/0, p = 1.0
- A vs baseline_dev: 33/30, p = 0.8
- B vs baseline_dev: 45/47, p = 0.92
- C vs baseline_dev: 45/47, p = 0.92
- primary_s24 vs baseline_s24: 30/30, p = 1.0
- teacher vs A: 45/69, p = 0.031

## Cost
- Teacher GPU: 38.4 min to label the pool (arm B/C data), 5.2 min to label test2 (scoring only).
- Student CPU: arm A 0 min (no training); arm B/C 6.9 min for 3 seeds.

## Diagnostic: chosen arm on synthetic test_v3 (already used; no claim)
- primary at ab_scale 1.0: exact 58.5, label acc 68.0 vs stage 23 primary exact 58.5, label acc 68.0; exact McNemar {'fixed': 0, 'broken': 0, 'p': 1.0}.

## Caveats
- Label-level proxy gold; MASSIVE slot conventions differ from task 2, so exact match is secondary.
- Tool items are only ~20% of test2 (data limit), vs 50% in stage 24; macro accuracy is shown for a class-balanced view.
- The pool comes from MASSIVE scenarios, so arm B/C sees human phrasing from the same corpus as the test (different items).

MASSIVE: FitzGerald et al. 2022, CC BY 4.0 (built on SLURP, Bastianelli et al. 2020).
