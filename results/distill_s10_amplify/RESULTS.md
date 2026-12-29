# Stage 10: human for the label, teacher for the variety

Question: stage 9 showed that 90 hand-labelled boundary items help (p = 6e-5), but the student still keys on familiar verbs. If the teacher rewrites each of those 90 items with other verbs and the **human label is kept**, does that add over the 90 alone?

**Labels:** the 90 source labels and both held-out tests are written from the data generator's rules by Claude Code, standing in for a human annotator. The teacher never labels anything here; it only rewrites.

## Setup

- Teacher Qwen3-8B-4bit rewrites each of the 90 boundary-set inputs 6 ways (`tool_lm/distill/stage10_para.py`): the stage-1 prompt plus one fixed sentence, "Use a different main verb in each rewrite."; temperature 0.8. The teacher sees only those 90 inputs.
- Guards: file paths kept, no new paths (stage-1 guards); the named module kept verbatim, no new module or file name; exact duplicates of val, test_id, test_ood, fresh and both held-out tests dropped.
- Result: **533 rewrites kept**, 7 rejected (3 copies, 3 duplicates, 1 lost module). Kept by kind: routine-module 178, routine-file 36, complex 72, cheap 70, missing 88, ambiguous 89. In a 30-item sample every rewrite kept its label.
- Teacher cost: 622 s GPU, 5,794 generated tokens. The first attempt (batch 16) crashed with Metal out-of-memory and saved nothing (`para_oom_attempt1.log`); the rerun used batch 8 and saved after every batch.
- Arms: a0 (base), hand90 (+ 90), hand90_para (+ 90 + 533 rewrites). Base = orig + paraphrases + pools (spec-v2 labels); weight decay picked on val.
- Fixed in advance: the primary test is exact McNemar, hand90_para vs hand90, on all 200 held-out-v2 items (frozen in stage 9, sha256 `fdc16257…`, checked). Scored once per arm. a0 and hand90 reproduce stage 9 exactly.

## Results (raw exact match)

| Arm | Labels by a human | Held-out v2 (200) | Boundary part (160) | Regression part (40) | Strict boundary (131) | Held-out v1 (120) |
|---|---|---|---|---|---|---|
| a0 | 0 | 66.50 | 62.50 | 82.50 | 61.83 | 78.33 |
| hand90 | 90 | 74.00 | 71.88 | 82.50 | 70.99 | 82.50 |
| hand90_para | 90 | **82.50** | **83.12** | 80.00 | **83.21** | **85.00** |

Strict boundary = held-out-v2 boundary items whose leading verb is never a leading verb of a kept rewrite. The teacher happened to produce 14 of the 78 distinct held-out boundary leading verbs (adapt, assess, eliminate, ensure, erase, examine, extract, implement, introduce, link, pinpoint, rectify, renovate, reorganize). That is not leakage, since the teacher never saw the test, but the strict subset shows the gain does not depend on those verbs.

| Kind (correct / n) | a0 | hand90 | hand90_para |
|---|---|---|---|
| routine-module (40) | 13 | 22 | **32** |
| routine-file (24) | 11 | 13 | 15 |
| complex (36) | 33 | 34 | **36** |
| cheap (24) | 21 | 21 | 22 |
| missing_argument (18) | 12 | 13 | 15 |
| ambiguous_request (18) | 10 | 12 | 13 |
| commands (16) | 14 | 14 | 13 |
| other regression (24) | 19 | 19 | 19 |

McNemar (fixed / broken, p):

| Set | hand90_para vs hand90 | hand90_para vs a0 |
|---|---|---|
| **Held-out v2 (primary)** | **20 / 3, p = 0.00049** | 34 / 2, p = 1.9e-8 |
| boundary part | 20 / 2, p = 0.00012 | 34 / 1, p = 2.1e-9 |
| regression part | 0 / 1, p = 1.0 | 0 / 1, p = 1.0 |
| strict boundary | 18 / 2, p = 0.0004 | 29 / 1, p = 5.8e-8 |
| held-out v1 | 4 / 1, p = 0.375 | 9 / 1, p = 0.021 |

## What is still wrong (hand90_para)

- Broken vs hand90 (3): "unbreak the failing assertion in ui/dice_roll.vue" (→ ambiguous), "tolerate trailing commas in the input of tests/test_parcels.py" (→ cheap), "list the hunks I changed" (/diff → missing).
- route_routine is still the main error (17 of 35 errors): → cheap 8, → missing 4, → cloud 2. **Routine work on a named file** is now the weakest kind (15 / 24). The rewrites followed the source mix, and only 6 of the 90 sources were routine-on-file (36 rewrites), against 30 routine-on-module sources (178 rewrites).

## Reading

- Rewriting the human-labelled items multiplies their value: same 90 human labels, +8.50 points over hand90 (p = 0.0005), +16.0 over a0. Most of the gain is at the boundary (+11.25), and it holds on held-out verbs the teacher never produced (strict subset +12.2).
- Roles: the teacher fails as a **labeller** on this boundary (stages 5–6), but works as a **rewriter** once a human fixes the label. That split is the recipe: humans label a few boundary items, the teacher supplies the wording variety, a cheap student learns both.
- Gains follow what was labelled: the kind with most sources (routine-module) gained most (22 → 32 / 40); the thin one (routine-file, 6 sources) gained little. The next labels should go to thin kinds.
- Cost: 90 human labels + 10 min of teacher GPU + CPU fits. No change in student size (linear, CPU).
- Limits: one rewrite run (one seed, one prompt); labels and tests by an LLM agent following the rules, not humans; the regression part lost 1 item (n = 40, not significant); the held-out v1 gain over hand90 is not significant (4 / 1).

## Verdict

**Human labels plus teacher rewrites beat human labels alone: same 90 labels, held-out v2 74.00 → 82.50 (20 fixed / 3 broken, p = 0.0005), and the gain holds on verbs the teacher never produced; the teacher is a poor labeller here but a useful rewriter.**

## Reproduce

```bash
.venv/bin/python -m tool_lm.distill.stage10_para --out runs/distill_s10_amplify/hand_para.jsonl   # GPU, ~10 min; one job at a time
.venv/bin/python -m tool_lm.distill.stage10
```

Files: `config.json`, `git_hash.txt`, `hand_para.jsonl` (+ `.partial.jsonl`, `_rejects.jsonl`, `_progress.jsonl`, `_stats.json`), `para.log`, `para_oom_attempt1.log`, `stage10.json` (per-item correctness, errors, McNemar, verb audit), `stage10.log`.
