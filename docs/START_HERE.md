# Start here: what was asked, where the answer is, how to check it

The distillation study ran in numbered **stages**. Each stage asked one question, has one module in [`tool_lm/distill/`](../tool_lm/distill/), and wrote its evidence to `runs/distill_sNN_*/`. That folder is git-ignored. A copy of every finished stage's evidence is committed in [`results/`](../results/), with the same paths: `runs/X` in a doc means `results/X` here.

- **Story and numbers:** [REPORT.md](REPORT.md). **The recipe as steps:** [RECIPE.md](RECIPE.md).
- **What is in `results/`, what was left out and why** (checkpoints, raw downloads, private RAT prompts): [results/README.md](../results/README.md).
- Every stage module runs as `python -m tool_lm.distill.<module> --help`.

## Check it yourself (CPU only, no teacher, no GPU)

```bash
.venv/bin/python -m tool_lm.distill.snapshot --check         # sha256 of every committed result file
.venv/bin/python -m tool_lm.distill.reproduce --list
.venv/bin/python -m tool_lm.distill.reproduce t2-primary      # retrain the confirmed task-2 student (3 seeds), compare
.venv/bin/python -m tool_lm.distill.reproduce t2-baseline     # same, rule data only
```

`reproduce` reads the teacher's labels from `results/` (the costly part: hours of local GPU), retrains the students exactly as the stage did, rescores the frozen tests, and writes `repro/<target>/report.json` with recorded vs reproduced numbers and the count of identical predictions. Teacher stages need Qwen3-8B-4bit on Apple Silicon (MLX) and are not re-run here.

## Questions → stage → code → evidence

Task 1 = RAT router (38 decisions). Task 2 = tool call with argument slots (10 tools + 3 abstain reasons, [`t2_spec.py`](../tool_lm/distill/t2_spec.py)).

| # | Question | Answer in one line | Code | Evidence (`results/…`) |
|---|---|---|---|---|
| 1 | Do teacher paraphrases help a tiny from-scratch student? | Char Transformer too weak; linear student better | `teach.py`, `mix.py` | `distill_s1_qwen3_8b/RESULTS.md` |
| 2 | Teacher-written requests + "try" step? | Small gains, high seed variance | `explore.py`, `select.py` | `distill_s2_try/RESULTS.md` |
| 3 | Linear n-gram student on the same data? | Yes: 45.33 → 67.33, then teacher data helps | `stage3.py` | `distill_s3_linear/RESULTS.md` |
| 4 | Does more teacher data keep helping? | Flat after ~1,500 items | `stage4.py` | `distill_s4_scale/RESULTS.md` |
| 5 | Rewrite the label rules (spec v3)? | No, worse | `stage5.py`, `fresh_ood.py` | `distill_s5_spec/RESULTS.md` |
| 6 | Boundary few-shot examples for the teacher? | No change | `label.py` | `distill_s6_fewshot/RESULTS.md` |
| 7–9 | Human labels at the boundary? | Yes: 66.50 → 74.00 (held-out v2) | `stage7.py`–`stage9.py`, `boundary_set.py`, `heldout*.py` | `distill_s7_human/`, `distill_s8_heldout/`, `distill_s9_power/` |
| 10–11 | Teacher rewrites of the human labels; how many labels? | 30 labels + rewrites ≈ 90 labels; full recipe 75.00 → 87.50 on fresh v3 | `stage10*.py`, `stage11.py` | `distill_s10_amplify/`, `distill_s11_replicate/RESULTS.md` |
| 12–15 | Does it hold on real RAT traffic? | No (proxy labels); outcome score ranks only | `stage12*.py`–`stage15.py` | aggregates only, per-item data private: `distill_s12_real/` … `distill_s15_threshold/` |
| 16 | Does the recipe carry to task 2? | Teacher strong, linear student weak | `stage16.py`, `t2_*.py` | `distill_s16_task2/RESULTS.md` |
| 17 | A student that copies slot values? | Yes: 20.00 → 59.75 with teacher data | `stage17.py`, `t2_span.py` | `distill_s17_span/RESULTS.md` |
| 18 | A template-disjoint selection set? | `val_hard` tracks test (r = 0.94) | `stage18.py` | `distill_s18_valhard/RESULTS.md` |
| 19 | How much teacher data for task 2? | Most gain in first ~300 items | `stage19.py` | `distill_s19_t2budget/RESULTS.md` |
| 20 | Ensemble 3 seeds? | Matches a doubling of data | `stage20.py` | `distill_s20_ensemble/RESULTS.md` |
| 21 | Pool past 2,670, fresh `test_v2`? | No gain past 2,670 | `stage21.py` | `distill_s21_overnight/RESULTS.md` |
| 22 | Mask the BIO loss on abstain items? | Yes | `stage22_mask_tags.py` | `distill_s22_mask_tags/report.json` |
| 23 | Confirm on fresh `test_v3` (pre-registered)? | Masked 58.50 vs 52.50, p = 0.0056; 82.7% of teacher | `stage23.py` | `distill_s23_confirm/RESULTS.md`, `prereg.json` |
| 24 | Does it hold on human-written requests (MASSIVE)? | No: teacher data 47.75 vs 58.00 baseline | `stage24.py` | `distill_s24_massive/RESULTS.md` |
| 25 | Label-free fix for over-abstention? | Not significant (60.56 vs 59.15, p = 0.8) | `stage25.py` | `distill_s25_realtext/RESULTS.md`, `prereg.json` |
| 26 | Fine-tuned pretrained LM vs from-scratch student (CLINC150)? | GO (pre-registered): fine-tuned seeds 78.24–90.16 vs from-scratch 74.61 label acc, at 23–56× the latency | `stage26.py` | `distill_s26_pretrained/RESULTS.md` |

Numbers in this table are copied from the cited files; the files win if they differ. Every stage froze its test (sha256) before scoring and scored each arm once; McNemar tests are exact two-sided.

## What cannot be reproduced from this repository alone

- **Teacher outputs** need the same model (Qwen3-8B-4bit, MLX) and may differ across MLX versions; that is why they are committed.
- **Stages 12–15** used the owner's private RAT logs; only aggregate metrics are committed.
- **Raw datasets** are not committed: MASSIVE 1.1 (CC BY 4.0) and CLINC150 (CC BY 3.0); the extracts used are in `results/` with attribution.
- **Checkpoints** are rebuilt, not shipped: `reproduce` covers the task-2 span students; other stages rebuild through their own modules.
