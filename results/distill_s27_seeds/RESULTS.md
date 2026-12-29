# Stage 27: LoRA student without a lucky seed (dev-chosen seed, 3-seed ensemble), fresh CLINC150 test

Auto-written by `python -m tool_lm.distill.stage27 report`. Gold labels are the stage 26 rule proxies over CLINC150 intents.

- Test v2: 400 requests, groups {'out_of_scope': 366, 'tool': 10, 'missing': 24}, 396 near-duplicate clusters, sha256 `93d7a62fd86771dbcd8b1121d54a279a1e1cc79364378793a12a6225b0811300`.
- Kinds: {'out_of_scope': 366, 'set_timer': 6, 'missing_reminder': 19, 'missing_volume': 4, 'convert_units': 4, 'missing_timer': 1}.
- Dev choice (`choice.json`, written before the test was scored): seed **42**, ensemble rule **vote** (dev label acc {'avg_prob': 87.67, 'vote': 87.67}).
- **Q1 (dev-chosen seed beats scratch_teacher): GO**
- **Q2 (3-seed ensemble beats scratch_teacher, and every 3-of-5 ensemble does): GO**

| Predictor | Label acc | Tool | Missing | Out of scope | Non-OOS | Balanced | Parsed | ms/request |
|---|---|---|---|---|---|---|---|---|
| ft_teacher_s42 | 86.25 | 100 | 95.83 | 85.25 | 97.06 | 93.69 | 100 | 272.23 |
| ens_vote_42_1_2 | 80.5 | 100 | 100 | 78.69 | 100 | 92.9 | 100 | not measured (runs 3 models) |
| scratch_teacher | 61.0 | 90.0 | 91.67 | 58.2 | 91.18 | 79.96 | 100 | 6.42 |
| scratch_base | 33.5 | 80.0 | 75.0 | 29.51 | 76.47 | 61.5 | 100 | 6.56 |
| ft_teacher_s1 | 56.5 | 100 | 95.83 | 52.73 | 97.06 | 82.85 | 100 | 252.61 |
| ft_teacher_s2 | 79.25 | 100 | 100 | 77.32 | 100 | 92.44 | 100 | 258.9 |
| ft_teacher_s3 | 49.75 | 90.0 | 91.67 | 45.9 | 91.18 | 75.86 | 99.75 | 263.45 |
| ft_teacher_s4 | 75.25 | 90.0 | 91.67 | 73.77 | 91.18 | 85.15 | 100 | 274.02 |

## Seeds (dev = human-text dev set, val_hard = synthetic)

| Seed | Dev acc | val_hard exact | Test acc | Test OOS | Train min |
|---|---|---|---|---|---|
| 42 | 89.33 | 80.0 | 86.25 | 85.25 | 16.2 |
| 1 | 77.33 | 80.0 | 56.5 | 52.73 | 16.1 |
| 2 | 87.33 | 84.67 | 79.25 | 77.32 | 18.8 |
| 3 | 74.67 | 78.67 | 49.75 | 45.9 | 23.1 |
| 4 | 82.33 | 69.33 | 75.25 | 73.77 | 19.1 |

- Dev pick: seed 42; val_hard pick: seed 2; regret of dev pick: 0.0 points.
- Spearman over 5 seeds: dev vs test 1.0; val_hard vs test 0.462.

## Spread: 5 single seeds vs the 10 three-seed ensembles

- Out-of-scope acc: single sd 16.84, min 45.9; ensembles sd 6.96, min 60.93.
- Label acc: single sd 15.55, min 49.75; ensembles sd 6.5, min 63.5.
- The 10 ensembles share seeds, so their spread is not independent; the minimum is the practical number.

| Ensemble | Label acc | Out of scope | Non-OOS |
|---|---|---|---|
| ens_vote_42_1_2 | 80.5 | 78.69 | 100 |
| ens_vote_42_1_3 | 67.75 | 65.3 | 94.12 |
| ens_vote_42_1_4 | 78.0 | 76.5 | 94.12 |
| ens_vote_42_2_3 | 78.25 | 76.5 | 97.06 |
| ens_vote_42_2_4 | 84.0 | 82.79 | 97.06 |
| ens_vote_42_3_4 | 75.25 | 73.77 | 91.18 |
| ens_vote_1_2_3 | 67.0 | 64.21 | 97.06 |
| ens_vote_1_2_4 | 74.5 | 72.4 | 97.06 |
| ens_vote_1_3_4 | 63.5 | 60.93 | 91.18 |
| ens_vote_2_3_4 | 72.0 | 70.22 | 91.18 |

## Tests (McNemar fixed/broken for the first arm; 95% cluster bootstrap CI of the difference)
- ft_teacher_s42 vs scratch_teacher: {'fixed': 118, 'broken': 17, 'p': 8.6e-20, 'diff': 25.25, 'cluster_ci95': [20.15, 30.5]}
- ens_vote_42_1_2 vs scratch_teacher: {'fixed': 102, 'broken': 24, 'p': 1.2e-12, 'diff': 19.5, 'cluster_ci95': [14.39, 24.75]}
- ft_teacher_s42 vs scratch_base: {'fixed': 221, 'broken': 10, 'p': 5.9e-53, 'diff': 52.75, 'cluster_ci95': [47.49, 58.08]}
- ens_vote_42_1_2 vs scratch_base: {'fixed': 204, 'broken': 16, 'p': 1.1e-42, 'diff': 47.0, 'cluster_ci95': [41.46, 52.63]}
- ens_vote_42_1_2 vs ft_teacher_s42: {'fixed': 4, 'broken': 27, 'p': 3.4e-05, 'diff': -5.75, 'cluster_ci95': [-8.52, -3.03]}
- ft_teacher_s2 vs scratch_teacher: {'fixed': 99, 'broken': 26, 'p': 3.2e-11, 'diff': 18.25, 'cluster_ci95': [13.15, 23.44]}
- ft_teacher_s1 vs scratch_teacher: {'fixed': 59, 'broken': 77, 'p': 0.14, 'diff': -4.5, 'cluster_ci95': [-10.17, 1.24]}
- ft_teacher_s3 vs scratch_teacher: {'fixed': 50, 'broken': 95, 'p': 0.00023, 'diff': -11.25, 'cluster_ci95': [-17.04, -5.29]}
- ft_teacher_s4 vs scratch_teacher: {'fixed': 96, 'broken': 39, 'p': 1e-06, 'diff': 14.25, 'cluster_ci95': [8.89, 19.75]}

## Cost
- {'base_model_mb': 276.2, 'adapter_mb': 33.6, 'single_mb': 309.8, 'ensemble_mb': 377.0, 'train_min_per_seed_mean': 18.7}

## Rules (from `prereg.json`)
- Q1: S* = the ft_teacher seed with the highest dev label accuracy (ties: earlier in seeds). GO if S* beats scratch_teacher on test_v2 label accuracy with exact McNemar p < 0.05 AND cluster-bootstrap 95% CI lower bound > 0 AND S* non-OOS accuracy >= scratch_teacher non-OOS accuracy - 10.0; KILL if S* <= scratch_teacher on label accuracy; ITERATE otherwise.
- Q2: E = ensemble of seeds 42, 1, 2 with the rule chosen on dev. GO if E passes the same three tests as Q1 against scratch_teacher AND every one of the C(5,3) = 10 three-seed ensembles (same rule) is above scratch_teacher on label accuracy (no lucky draw needed); KILL if E <= scratch_teacher on label accuracy; ITERATE otherwise.

## Caveats
- CLINC has few non-OOS requests left after the stage 26 test: the test is mostly out_of_scope, and 6 of 11 kinds are absent. Tool-call accuracy is barely measured here.
- Dev non-OOS items are near-duplicates of stage 26 test items (allowed for dev, never for the test).
- Label level only; rule-proxy gold; one pretrained model, one LoRA config.
- Post hoc (`posthoc.txt`): the out_of_scope part of dev alone (fresh clusters, not near the stage 26 test) ranks the 5 seeds the same way as the test (Spearman 1.0), so the dev pick does not rest on the near-duplicates.
