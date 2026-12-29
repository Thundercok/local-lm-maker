# Stage 15: a cost-based threshold for the edit score

**Verdict: the score is useful as a pre-filter, not as a router.**
- At the val-chosen "catch about 70% of edits" threshold, the context student flags 47% of test prompts and catches 74.5% of edits, at 30.7% precision.
- The stage-11 `final` student needs to flag 73% of prompts to catch about the same share (76.5%), at 20.3% precision.
- The precision gain is +10.3 points, bootstrap 95% CI +5.6 to +15.8.
- Lift over the 19.4% base rate is only 1.6×. Most flagged prompts still do not lead to an edit.

No model was refit; thresholds were chosen on val only. This is the second use of the stage-13/14 frozen test for these models (stage 14 scored them at argmax). No prompt text appears here.

## Setup

- **Scores:**
  - stage-14 `edits_ctx` (prompt + previous reply + offered flag) and `edits_text` (prompt only): P(edit).
  - stage-11 `final`: summed P(route_cheap/routine/complex).
  - keyword rule: 0/1, so it has no threshold.
- **Threshold:** the highest one that reaches the target recall on val (24 edits in 123 prompts). Targets were 70% and 50%.
- **Test:** 263 prompts, 51 edits, base rate 19.4%. Targets are the same as stage 14.

## Results (test)

| Operating point | Score | Flags | Recall | Precision | Lift |
|---|---|---|---|---|---|
| Target recall 70% | **context student** | 47.1% (124) | 74.5 | **30.7** | 1.58 |
| | prompt-only student | 52.1% (137) | 74.5 | 27.7 | 1.43 |
| | `final` mapped | 73.0% (192) | 76.5 | 20.3 | 1.05 |
| Target recall 50% | **context student** | 30.8% (81) | 62.7 | **39.5** | 2.04 |
| | prompt-only student | 19.8% (52) | 37.3 | 36.5 | 1.88 |
| | `final` mapped | 51.3% (135) | 58.8 | 22.2 | 1.15 |
| Fixed | keyword rule | 60.8% (160) | 70.6 | 22.5 | 1.16 |
| Fixed | flag everything | 100% | 100 | 19.4 | 1.00 |

- Precision difference, context − `final` at target recall 70%: +10.3 points, 95% CI +5.6 to +15.8 (2,000 bootstrap draws).
- **Val → test drift:**
  - Context student, 70% target: val recall 70.8%, precision 32.7%; test 74.5% and 30.7%. Stable.
  - Prompt-only student, 50% target: test recall falls to 37.3%. Small val (24 edits) makes thresholds noisy.

## Reading

- **What it buys:** to catch about 3 in 4 edit turns, RAT would pre-load or route to an edit-capable agent for 47% of prompts instead of 73% (the `final` mapping) or 61% (keyword rule). That is about a third fewer flags for the same recall.
- **What it does not buy:** precision stays at 31–40%, so the flag cannot decide alone. Treat it as a cheap first pass whose misses cost little, for example warming up a worktree, not as the final route.
- **The previous turn carries the signal.** At the 50% target, context reaches 62.7% recall at 39.5% precision; prompt text alone reaches 37.3% at 36.5%.

## Caveats

- Second use of the same test. Thresholds come from val, nothing was refit, and the stage-14 one-shot numbers stay the primary result.
- Val has only 24 edits, so thresholds are noisy; the 50% target shows it.
- "No edit" includes finished turns that may still have been mis-routed (see stage 14).
- One time split, one seed, linear n-gram students only.
