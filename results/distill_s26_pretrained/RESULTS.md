# Stage 26: fine-tuned pretrained LM vs from-scratch student on human-written requests (CLINC150)

Auto-written by `python -m tool_lm.distill.stage26 report`. Gold labels are rule proxies over CLINC150 intents.

- Test: 386 requests (181 need a tool), sha256 `c2b8e439f11c6ec799369bc1ddce8056431fe2d3e99a366ce42e2e1487e74ae7`, kinds {'set_volume': 45, 'missing_reminder': 25, 'create_event': 32, 'set_timer': 45, 'missing_volume': 25, 'missing_convert': 9, 'out_of_scope': 100, 'missing_event': 21, 'convert_units': 45, 'missing_timer': 25, 'set_reminder': 14}.
- Primary verdict (rules in `prereg.json`): **GO**

| Predictor | Label acc | Macro | Acc on tool items | Refused tool items | Parsed | ms/request |
|---|---|---|---|---|---|---|
| ft_teacher_s42 | 90.16 | 85.84 | 93.37 | 12/181 | 99.74 | 657.35 |
| ft_teacher_s2 | 84.72 | 80.85 | 90.06 | 17/181 | 99.74 | 266.57 |
| teacher | 80.57 | 69.46 | 97.24 | 0/181 | 93.52 | 1834.78 |
| ft_teacher_s1 | 78.24 | 78.95 | 87.29 | 18/181 | 98.96 | 292.17 |
| scratch_teacher | 74.61 | 77.21 | 75.69 | 44/181 | 100 | 11.73 |
| scratch_base | 68.13 | 73.97 | 80.66 | 27/181 | 100 | 10.96 |
| ft_base_s42 | 67.88 | 71.27 | 88.95 | 4/181 | 97.15 | 419.43 |
| ft_base_s1 | 67.36 | 76.34 | 90.06 | 8/181 | 97.67 | 594.16 |
| ft_base_s2 | 66.84 | 67.69 | 86.19 | 8/181 | 96.63 | 302.18 |
| small_prompt | 51.04 | 45.86 | 88.4 | 1/181 | 89.12 | 193.17 |

| Kind | ft_base_s1 | ft_base_s2 | ft_base_s42 | ft_teacher_s1 | ft_teacher_s2 | ft_teacher_s42 | scratch_base | scratch_teacher | small_prompt | teacher |
|---|---|---|---|---|---|---|---|---|---|---|
| set_timer | 93.3 | 93.3 | 95.6 | 100 | 100 | 100 | 88.9 | 100 | 100 | 100 |
| create_event | 81.2 | 84.4 | 81.2 | 56.2 | 68.8 | 81.2 | 56.2 | 43.8 | 46.9 | 84.4 |
| set_reminder | 64.3 | 42.9 | 78.6 | 64.3 | 57.1 | 71.4 | 71.4 | 71.4 | 85.7 | 100 |
| set_volume | 100 | 97.8 | 100 | 100 | 100 | 97.8 | 82.2 | 66.7 | 100 | 100 |
| convert_units | 91.1 | 82.2 | 80.0 | 91.1 | 95.6 | 97.8 | 91.1 | 84.4 | 95.6 | 100 |
| missing_timer | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 8.0 | 52.0 |
| missing_event | 61.9 | 61.9 | 47.6 | 85.7 | 52.4 | 52.4 | 85.7 | 71.4 | 0 | 14.3 |
| missing_reminder | 68.0 | 56.0 | 80.0 | 100 | 96.0 | 100 | 100 | 100 | 4.0 | 36.0 |
| missing_volume | 76.0 | 88.0 | 100 | 100 | 100 | 100 | 92.0 | 100 | 0 | 36.0 |
| missing_convert | 88.9 | 11.1 | 0 | 22.2 | 44.4 | 55.6 | 22.2 | 55.6 | 33.3 | 44.4 |
| out_of_scope | 15.0 | 27.0 | 21.0 | 49.0 | 75.0 | 88.0 | 24.0 | 56.0 | 31.0 | 97.0 |

## Tests (McNemar fixed/broken for the first arm; 95% paired bootstrap CI)
- ft_teacher_s42 vs scratch_teacher: {'fixed': 66, 'broken': 6, 'p': 7.3e-14, 'diff': 15.55, 'ci95': [11.66, 19.69]}
- ft_teacher_s42 vs scratch_base: {'fixed': 96, 'broken': 11, 'p': 4.3e-18, 'diff': 22.03, 'ci95': [17.36, 26.94]}
- ft_teacher_s42 vs ft_base_s42: {'fixed': 90, 'broken': 4, 'p': 3.2e-22, 'diff': 22.28, 'ci95': [17.88, 26.68]}
- ft_teacher_s42 vs small_prompt: {'fixed': 161, 'broken': 10, 'p': 3.2e-36, 'diff': 39.12, 'ci95': [33.94, 44.56]}
- ft_teacher_s42 vs teacher: {'fixed': 55, 'broken': 18, 'p': 1.7e-05, 'diff': 9.59, 'ci95': [5.18, 13.99]}
- scratch_teacher vs scratch_base: {'fixed': 53, 'broken': 28, 'p': 0.0073}

## Seeds and training
- ft_base: {'mean': 67.36, 'sd': 0.52, 'per_seed': [67.88, 67.36, 66.84], 'fit_s': [490.5, 463.6, 481.8], 'val_hard_exact': [74.67, 46.67, 62.67], 'best_epoch': [2, 2, 2]}
- ft_teacher: {'mean': 84.37, 'sd': 5.97, 'per_seed': [90.16, 78.24, 84.72], 'fit_s': [970.5, 965.7, 1127.1], 'val_hard_exact': [80.0, 80.0, 84.67], 'best_epoch': [2, 2, 2]}

## Caveats
- Label level only: argument values are not scored, because CLINC has no slot labels for them.
- CLINC requests are often paraphrases of a few seed phrases (e.g. nearly every volume request asks for 4), so items are not independent and the p-values are optimistic.
- The rules drop requests they cannot label, so this is not a natural mix of traffic.
- One pretrained model, one LoRA config, one task.
