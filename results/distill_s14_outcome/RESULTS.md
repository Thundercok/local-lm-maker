# Stage 14: predicting the logged outcome (did the agent edit files?)

**Verdict: as a classifier it does not work; as a ranker it partly works.**
- No student beats "always predict no edit" on accuracy: 80.2% vs 80.6%, McNemar 15/16, p = 1.0.
- The context student ranks prompts by edit likelihood well above chance: AUROC 0.75, 95% CI 0.67–0.82. The stage-11 `final` student mapped to edits gets 0.58, and the keyword rule 0.56.
- The escalate threshold adds nothing. The prompts it keeps are the easy "no edit" ones, where the majority rule is just as accurate.
- **The recipe step "define the target from logs" is not added as a success.**

Targets come from logs only: no human labels, and no teacher labels as gold. This file has numbers only; the prompts stay in git-ignored `runs/`.

## Inputs and targets

- **Inputs are unchanged** from stage 13: the same time split, and the same frozen test file (sha256 `9f245b8c…109d`, checked when loaded). **Only the target is new.**
- **`edits`:**
  - `yes` if the agent's matched session row has a diff touching ≥ 1 file.
  - `no` if there is no diff and `runlog` says the turn completed with no `reject_reason`.
  - Otherwise unlabelled: a failed or killed run without a diff could have been an edit attempt.
- **`size`:** none / small / large. Large means ≥ 4 files or ≥ 100 changed lines (the stage-12 cut).
  - Checked on train only. Train diffs (n = 214) have files at q25/50/75/90 = 2 / 3 / 6 / 15 and changed lines at 20 / 68 / 257 / 814.
  - The cut is near the median: 115 large, 99 small. It is sensible.
- **Escalation is counted, not predicted:** train 0, val 0, test 19.
- **Offered-option replies are included** (49% of labelled test items). The previous RAT reply was found for 100% of items.

| | Items | Labelled | edits yes / no | size none / small / large | Left out: slash / no session / no diff & not finished |
|---|---|---|---|---|---|
| train | 852 + 20 slash | 822 | 214 / 608 | 608 / 99 / 115 | 20 / 9 / 21 |
| val | 128 | 123 | 24 / 99 | | 1 / 1 / 3 |
| test | 281 | 263 | 51 / 212 | | 0 / 6 / 12 |

- Diffs from runs that did not finish are still counted as `yes`: train 21, val 1, test 8.
- Train edit rate by stratum: offered 32%, longfull 33%, long 21%, vi 11%, short 11%.

## Results (test, n = 263, one shot)

**`edits`:**

| Model | Acc | Macro-F1 | AUROC | Recall (yes) | Precision (yes) |
|---|---|---|---|---|---|
| majority (always no) | 80.6 | 44.6 | 0.50 | 0 | n/a |
| keyword rule (offered or edit verb) | 47.1 | 45.0 | 0.56 | 70.6 | 22.5 |
| stage-11 `final` mapped (repo → yes) | 64.6 | 52.2 | 0.58 | 35.3 | 23.1 |
| student, prompt text | 80.6 | 44.6 | 0.69 | 0 | n/a |
| student, text + context | 80.2 | **62.4** | **0.75** | 29.4 | 48.4 |

The context student adds: an offered-option flag, a prompt-length bucket, and the last 40 words of RAT's previous reply.

- Best baseline by val accuracy: majority. Best student by val accuracy: context.
- Context student vs majority: 15/16, p = 1.0.
- vs `final` mapped: text student 60/18, p = 2.0e-6; context student 63/22, p = 9.8e-6.
- Context vs text student: 15/16, p = 1.0.
- AUROC 95% CI (2,000 bootstrap draws): context 0.67–0.82; text 0.61–0.77.
- The text student predicts "no" for everything. Only context makes it say "yes" (31 times, 15 correct).
- By stratum, context vs majority: offered 102/129 vs 95/129; vi 16/22 vs 20/22; long 72/83 vs 74/83.

**Escalate curve, context student** (keep the most confident x% of test prompts):

| Coverage | 100 | 80 | 60 | 50 | 40 | 30 |
|---|---|---|---|---|---|---|
| Acc | 80.2 | 88.1 | 89.2 | 91.7 | 92.4 | 93.7 |

- τ chosen on val (≥ 90% accuracy on covered val items) = 0.917: test coverage 52.9% (139), covered accuracy 90.6%.
- The majority rule is 91.4% accurate on those same 139 prompts (only 12 of them are edits). The threshold selects easy "no" prompts; it does not add skill.
- Text student: τ = 0.742, coverage 47.2%, accuracy 89.5%; majority on the same prompts is also 89.5%.

**`size`** (3-class): context student accuracy 80.2, macro-F1 36.3; majority 80.6 / 29.8. It predicts large 10 times and small 2 times.

## Reading

- **The logged target is consistent but heavily imbalanced** (19–20% edits). Accuracy rewards always saying "no", so no linear n-gram student beats that on accuracy.
- **There is real signal in the context, not in the prompt alone.** The previous reply plus the offered-option flag lift AUROC from 0.69 to 0.75 and macro-F1 from 44.6 to 62.4. The 38-label `final` student carries little of it (0.58).
- **Usable today only as a score:** for example, to rank or pre-warm an edit-capable agent. It is not yet a yes/no router: at the default cut it finds 29% of edits at 48% precision.
- **Amplification was skipped.** It would cost GPU hours, and whether a rewrite keeps the outcome label cannot be checked from logs.

## Caveats

- **"No edit" is not "didn't need an edit".** A finished turn with no diff may still have been a wrong route (for example, the agent only answered). Failed runs without a diff were left out (36 in all). Diffs from unfinished runs were kept as `yes` (30).
- **Small positive class in test** (51 edits). The AUROC interval is wide.
- **One time split, one seed;** the student family is linear n-gram only.
- The size cut-off comes from stage 12; it was checked on train but not tuned.
- The AUROC interval and majority-on-covered were computed after the one-shot scoring, from the same predictions; nothing was refit.
