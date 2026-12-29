# Stage 24: task-2 recipe on human-written requests (MASSIVE en-US, label level)

Auto-written by `python -m tool_lm.distill.stage24 report`. Gold labels are rule proxies over MASSIVE's human annotations.

## Setup
- Test: 400 utterances, sha256 `3a05967d039b6707719774c610aad51b5c2efa37f040836daa3e072d9e60024c`, classes {'out_of_scope': 100, 'missing_calendar': 50, 'create_event': 100, 'missing_volume': 50, 'set_reminder': 100}, partitions {'train': 297, 'dev': 46, 'test': 57}.
- Students: existing checkpoints, no training. Teacher: stage 16 few-shot labeler. Each predictor scored once.
- Pre-registered criteria: `manifest.json` → `prereg` (written before any scoring).

## Results

| Predictor | Label acc | Exact (secondary) | Day acc (tool items) | create_event | set_reminder | missing_calendar | missing_volume | out_of_scope |
|---|---|---|---|---|---|---|---|---|
| baseline | 58.0 | 29.25 | 60.5 | 51.0 | 72.0 | 76.0 | 76.0 | 33.0 |
| primary | 47.75 | 37.5 | 33.0 | 27.0 | 33.0 | 76.0 | 86.0 | 50.0 |
| primary_single_s1 | 41.75 | 35.25 | 19.5 | 20.0 | 19.0 | 78.0 | 80.0 | 49.0 |
| primary_single_s2 | 51.25 | 36.25 | 46.0 | 36.0 | 46.0 | 68.0 | 88.0 | 45.0 |
| primary_single_s42 | 43.0 | 33.0 | 31.0 | 25.0 | 30.0 | 70.0 | 86.0 | 39.0 |
| unmasked_2670 | 46.25 | 36.25 | 24.0 | 23.0 | 31.0 | 78.0 | 78.0 | 53.0 |
| teacher | 63.25 | 31.75 | 83.0 | 65.0 | 82.0 | 20.0 | 10.0 | 91.0 |

## Pre-registered questions
- Q1 (teacher data helps on human text): primary 47.75 vs baseline 58.0, McNemar 43/84 p=0.00035 → **KILL**.
- Q2 (gap to teacher): MASSIVE ratio 75.5 vs test_v3 ratio 85.8 (diff -10.3 points) → **ITERATE**.
- primary vs unmasked n=2670: {'fixed': 31, 'broken': 25, 'p': 0.5}; teacher vs primary: {'fixed': 140, 'broken': 78, 'p': 3.2e-05}.
- primary singles: {'mean': 45.33, 'sd': 5.16, 'per_seed': [43.0, 41.75, 51.25]}.

## Caveats
- Label-level only; MASSIVE slot conventions differ from task 2, so exact match is shown but not used for claims.
- Class mix (25/25/25/25 by design) differs from the synthetic tests; per-class accuracy is reported.
- Out-of-scope items come from 9 MASSIVE scenarios chosen by rule; volume items without a number are 'missing_argument' by the task-2 spec.

MASSIVE: FitzGerald et al. 2022, CC BY 4.0 (built on SLURP, Bastianelli et al. 2020).
