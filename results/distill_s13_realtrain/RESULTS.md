# Stage 13: training on real RAT traffic with automatic labels

**Verdict: training on real logs does not win.** No arm differs from `final` on the time-split test: exact accuracy is 25–28% for every arm, and every p-value is ≥ 0.58. The two automatic label sources mostly disagree with each other (22% exact agreement), so the real training labels are noisy. **The recipe keeps the generator.**

All labels are proxies. Nobody labelled anything by hand. Prompts are private and stay in this git-ignored folder; this file has numbers only.

## Data and split

- **1,403 distinct prompts**, by source:
  - 1,361 from `routing.jsonl`, with the stage-12 filters and redaction (0 secrets found). The real_v1 prompts are included this time.
  - 21 prompts longer than RAT's 200-character snippet, recovered in full from `sessions/` (34 such rows existed).
  - 21 slash inputs from `wakeup_input_history` whose command is one of the 30 spec commands. RAT commands outside the spec were typed often but are not in the spec: `/archive` 79, `/reload` 77, `/agent` 44, `/exit` 32 and others.
- **Split by time of first occurrence:**

  | Split | Prompts | Dates (UTC) |
  |---|---|---|
  | train | 872 | 2026-12-03 → 12-18 |
  | val | 128 | 12-18 → 12-19 |
  | test | 281 | 12-19 → 12-22 |

  - The stage-12 frozen prompts were removed from train (110) and val (12); 28 of them fall in test and stay there.
  - Test sha256 `9f245b8c…109d`, frozen before any teacher run or fit.
- **Spec gaps:**
  - All slash inputs fall before the test period, so the test has **0 slash items**.
  - Escalation notes appear only in test (12 labelled items), so train has no escalation signal.

## Labels

Order of precedence:
1. Slash command (its own label).
2. Agent diff, with the stage-12 tier rule: 1 file and ≤ 10 lines is cheap; ≥ 4 files or ≥ 100 lines is complex; anything else is routine.
3. RAT escalated the turn: at least `route_routine`.
4. No outcome: the teacher's label if at least 4 of 5 samples agree (Qwen3-8B-4bit, temperature 0.7, input capped at 2,000 characters).

Offered-option replies are handled by a rule (below) and kept out of the students.

| | Slash | Diff | Escalated | Teacher | Unlabelled (teacher < 4/5) |
|---|---|---|---|---|---|
| train | 20 | 63 | 0 | 265 | 42 |
| val | 1 | 11 | 0 | 35 | 8 |
| test | 0 | 17 | 12 | 99 | 20 |

**Outcome labels vs teacher**, on the 104 items that have both:
- Exact agreement: 22.1%.
- On diff-labelled repo work the teacher said repo only 16.9% of the time. Its answers there were ambiguous 31, local 14, command 9, unsupported 9, routine 7, complex 7, missing 4, needs_cloud 2.
- So the teacher labels (76% of training labels) and the outcome labels describe different things.

Teacher GPU time was 3,057 s for 593 prompts × 5 samples. One out-of-memory crash on a 5.6k-character prompt led to the 2,000-character input cap, added before any fit or score.

## Offered-option replies (rule, reported separately)

- **Size:** 688 of 1,281 split items (53.7%).
- **What RAT did next:** 28.8% led to a diff. Tiers when a diff happened: complex 111, routine 68, cheap 19. 7 were escalated.
- The reply text alone ("2", or the option text) cannot carry the tier, so there is no clean target for a student. The rule is: route the reply as a continuation of the previous turn.
- The logs do not record a correct route for the previous turn, so the rule is not scored.

## Arms, scored once on the 128 labelled non-offered test items

| Arm | Train rows | Exact | Repo recall (n = 29) | Tier (n = 29) | Agrees with teacher (n = 99) | Exact vs `final` |
|---|---|---|---|---|---|---|
| `a0` | 11,372 | 25.0 | 10.3 | 3.4 | 31.3 | 3/3, p = 1.0 |
| `final` | 13,722 | 25.0 | 13.8 | 3.4 | 31.3 | n/a |
| `real` | 348 | 28.1 | 3.4 | 0.0 | 36.4 | 22/18, p = 0.64 |
| `real_syn` | 14,070 | 27.3 | 10.3 | 3.4 | 34.3 | 8/5, p = 0.58 |

- `real_syn` vs `real`: 16/17, p = 1.0. On the 29 outcome-labelled items, every arm vs `final` has p = 1.0.
- Slash accuracy: not measurable (0 test items).
- `real` never predicts repo or routine. Its training labels are 76% teacher labels, and the teacher rarely says repo. It wins only on teacher-labelled items: 36.4 vs 31.3, which is not significant.
- Correct answers by gold group, `final` → `real`:

  | Gold group | `final` | `real` |
  |---|---|---|
  | local | 16/34 | 17/34 |
  | unsupported | 5/24 | 14/24 |
  | routine | 1/19 | 0/19 |
  | ambiguous | 7/18 | 2/18 |
  | complex | 2/17 | 3/17 |

**Escalate threshold, chosen on real val** (the lowest τ with ≥ 90% accuracy on covered val items):

| Arm | τ | Test coverage | Accuracy on covered |
|---|---|---|---|
| `a0` | 0.800 | 2.3% | 0.0 |
| `final` | 0.813 | 1.6% | 0.0 |
| `real`, `real_syn` | none reaches 90% on val | 0% | n/a |

**Truncation:** only 5 test prompts are longer than 200 characters. `real` gets 3/5 with the full text and 2/5 with the 200-character snippet; `final` gets 1/5 and 2/5. That is too few to tell.

## Reading

- **The bottleneck is labels, not data volume.**
  - Logged outcomes cover only repo work that changed files, plus slash commands.
  - Everything else falls to a teacher that disagrees with those outcomes 78% of the time.
  - Training on that mix gives a student that copies the teacher's blind spot: it does not see repo work.
- **Real traffic shifts over time.** Escalation notes and slash inputs each appear in only one part of the time range.
- **No arm earns an escalate threshold on real val**, so none can be trusted to run without escalation on this traffic.
- **What would help next:** more outcome signals for the non-repo labels, for example whether a turn finished without tools (local) or was refused (unsupported). Also a spec that covers RAT's real commands (`/archive`, `/reload`, `/agent`, `/exit`) and offered-option replies.

## Caveats

- **Proxy labels only.** The tier cut-offs are my heuristic, fixed in stage 12. The teacher label is the model's view, not truth.
- **Small test set:** 128 labelled items, 29 with outcome labels. Small effects cannot be ruled out.
- **wd is picked on real val** for `real` and `real_syn`, on synthetic val for `a0` and `final`, as fixed before training.
- **One split and one seed.** The time split is the honest test for deployment, but it has a single draw.
