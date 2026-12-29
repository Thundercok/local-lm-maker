# Stage 12: real RAT traffic, automatic signals only

**Verdict: the recipe does not carry over to real traffic.** Students, teacher and logged outcomes mostly disagree. The val-chosen escalate threshold sends 92–94% of real prompts to escalation.

All labels here are **proxy labels** from logs or from the teacher. No human labelled anything. This file has numbers only, no prompt text. The prompts are private and stay in this git-ignored folder.

## Setup

- **Test set:** 150 real prompts from `~/.local/state/rat` (2026-12-11 → 2026-12-23).
  - Sampled by `tool_lm/distill/stage12_sample.py` with seed 12.
  - Strata: offered 25, slash 5, vi 30, short 30, long 60.
  - Excluded: duplicates, the real_v1 test prompts, and exact matches with any train, pool, test or rewrite input.
  - Secrets redacted (0 hits).
  - Frozen before scoring: sha256 `aa6d1c85…2c16`.
- **Secondary set:** all 1,161 eligible prompts. Not frozen, but nothing was chosen on it.
- **Arms:**

  | Arm | Training data | Params | Val acc | Escalate threshold τ |
  |---|---|---|---|---|
  | `a0` | base only, no human labels | 2.24 M | 99.0 | 0.644 |
  | `final` | stage-11 recipe (110 human items + rewrites) | 2.48 M | 98.67 | 0.607 |
  | teacher | Qwen3-8B-4bit, `label.py` prompt, 5 samples at temperature 0.7 | | | |

  τ is the 5th percentile of the student's max-prob on val (the stage-8 rule).
- **Scoring:** each arm scored once. Code is `tool_lm/distill/stage12.py`; metrics are in `stage12.json`. Teacher GPU time: 697 s.

## 1. Outcome labels (what RAT's agent actually did)

The weak gold comes from the agent's `diff` in `sessions/*.jsonl`, joined to the prompt by text and the nearest time (≤ 6 h):
- No file touched: no label. This does not mean "not repo work".
- 1 file and ≤ 10 changed lines: `route_cheap`.
- ≥ 4 files or ≥ 100 changed lines: `route_complex`.
- Anything else: `route_routine`.

RAT's own routing fields are not used as gold. `route_agent` and `task_tier` are its router's guesses, mostly pinned by quota, and `escalated` is never set.

**Labelled:** 35 of 150 (23%): complex 20, routine 10, cheap 5. Of the rest, 106 had no diff and 9 could not be matched. 16 of the 150 turns failed.

| Frozen 150, 35 labelled | Routed to repo (any tier) | Exact tier |
|---|---|---|
| `a0` | 17.1 (6/35) | 11.4 (4/35) |
| `final` | 20.0 (7/35) | 14.3 (5/35) |
| teacher (majority of 5) | 20.0 (7/35) | 11.4 (4/35) |

- McNemar `final` vs `a0`: repo 1/0, p = 1.0; tier 1/0, p = 1.0.
- Repo-routing by stratum, `final` (`a0`):
  - long 0/10 (0/10)
  - short 1/11 (1/11)
  - vi 1/4 (1/4)
  - offered 5/9 (4/9)
  - slash 0/1

**Secondary, all 1,161 (275 labelled: complex 144, routine 96, cheap 35):**

| | Routed to repo | Exact tier |
|---|---|---|
| `a0` | 22.6 | 10.6 |
| `final` | 32.0 | 16.4 |

- McNemar `final` vs `a0`: repo 29/3, p = 2.6e-6; tier 18/2, p = 0.0004.
- **The gain is mostly a shift towards predicting repo**, not better precision. `final` predicts repo for 293/1,161 prompts and `a0` for 210/1,161. Among those predictions, the share whose turn produced a diff is the same for both, about 30% (88/293 vs 62/210). Precision cannot be measured properly, because a turn with no diff is not proof that the prompt was not repo work.

**Explicit slash commands** (`wakeup_input_history`, first token one of the 30 spec commands): 22 distinct inputs; 17 of them occur verbatim in train.

| | All 22 | 5 not in train |
|---|---|---|
| `a0` | 90.9 | 3/5 |
| `final` | 86.4 | 2/5 |

McNemar 0/1, p = 1.0.

## 2. Teacher self-consistency (agreement, not accuracy)

- **Kept:** 127/150 prompts (84.7%) where at least 4 of 5 teacher samples gave the same label. 112 were 5/5. 2 of the 750 samples did not parse.
- Teacher majority on the kept prompts:

  | Group | Kept |
  |---|---|
  | ambiguous | 32 |
  | local | 30 |
  | unsupported | 23 |
  | complex | 12 |
  | missing | 10 |
  | command | 9 |
  | needs_cloud | 7 |
  | routine | 4 |

| Agreement with teacher majority (n = 127) | Exact label | Group |
|---|---|---|
| `a0` | 33.9 (43) | 36.2 |
| `final` | 34.6 (44) | 36.2 |

- McNemar `final` vs `a0`: exact label 5/4, p = 1.0; group 5/5, p = 1.0.
- `final` agreement by stratum: long 21/55, short 12/26, vi 9/25, offered 2/18, slash 0/3.
- `final` agreement by the teacher's group:

  | Teacher group | `final` agrees |
  |---|---|
  | ambiguous | 14/32 |
  | local | 12/30 |
  | unsupported | 8/23 |
  | command | 3/9 |
  | complex | 2/12 |
  | missing | 2/10 |
  | routine | 2/4 |
  | needs_cloud | 1/7 |

- Top `final` disagreements (teacher label → student label):
  - ambiguous → local: 10
  - local → ambiguous: 8
  - local → command: 7
  - unsupported → local: 5
  - unsupported → ambiguous: 4
  - complex → routine, complex → unsupported, missing → command, missing → ambiguous, needs_cloud → ambiguous, unsupported → complex: 3 each

## 3. Escalate threshold (τ chosen on val)

| | τ | Coverage of 150 | Agreement on covered | Agreement on escalated |
|---|---|---|---|---|
| `a0` | 0.644 | 6.0% (9) | 33.3 (3/9) | 33.9 |
| `final` | 0.607 | 8.0% (12) | 36.4 (4/11) | 34.5 |

On val, τ escalates 5% of prompts by construction. On real traffic it escalates more than 90%, and the prompts it keeps agree with the teacher no more often than the ones it escalates. **The student's confidence does not predict agreement on real traffic.**

## Reading

- **There is a large shift from the synthetic data to real traffic.** On val the students score about 99% and only 5% of prompts fall below τ; on real prompts 92–94% fall below τ.
- **The teacher does not help here.** Its repo recall on the outcome-labelled items is also 20%, and its agreement with either student is about 35%. On this traffic it is not a usable stand-in for gold.
- **The human boundary labels and rewrites do not measurably help on the frozen 150** (all paired tests p = 1). On the larger pool the only significant effect is more repo predictions, at the same precision against diffs.
- **Weakest strata:** offered options (2/18 agreement) and long prompts (0/10 repo recall). Both are large in real traffic: offered options are 608 of the 1,161 eligible prompts.

## Caveats

- **Proxy labels only.**
  - The diff rule is a heuristic: tier cut-offs were set by me before scoring and never checked against a person.
  - The diff label only reaches repo work that actually changed files, so it measures recall and not precision.
  - The teacher label is the model's own view, not truth.
- **Small labelled sets.** On the frozen set only 35 prompts have an outcome label and 5 slash inputs are not in train. A null result there cannot rule out small effects.
- **Prompts are cut at 200 characters in the logs** (`SNIPPET_CHARS`), so long prompts are only partly known to every arm.
- **Offered options were capped at 25 of 150**, although they are 52% of the eligible prompts. The overall numbers are not weighted by traffic.
