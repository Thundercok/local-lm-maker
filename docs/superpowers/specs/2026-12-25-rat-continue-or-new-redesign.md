# RAT: "continuing or new task", redesigned

Date: 2026-12-25. Status: **approved; fix made in RAT (`29814b30`).** Replaces steps 2 to 5 of `2026-12-25-rat-real-prompts-design.md`.
No model has been run.

## Decision proposed

**Fix a rule in RAT. Do not train a model for this.**

## Why not a model

1. **RAT already asks this question, twice.**
   - Old check: `prompt_overlap_score` (`rat/context_controller.py`), shared words with the last two *prompts*.
     It drives the "topic shift, consider /sub" notice.
   - Newer check: `assess_topic_shift`, which also reads replies, diffs and file names. It drives the "start fresh?" question
     and drops the kept model rung.
2. **"New task" is not "new topic".** 31 of the 200 have a task of their own, but most stay on the chat's subject. By a quick
   read, about 5 of 200 change subject. RAT only acts on a subject change.
3. **About 5 positives cannot test a model**, and the 1,162 pool prompts would hold only about 30.
4. **Little to win.** The notice is one grey line; it does not reset or move the chat.

## What was measured

Replay of all kept prompts, 11 to 22 Dec: `runs/real_v1/replay_topic_rules.py`.

| "Topic shift" notices in the log | Count |
|---|---|
| Shown | 411 |
| On an option RAT had just offered: always wrong | **258 (63%)** |
| Replayed (previous turns found) | 406 |
| Still shown if the newer check is used | **20** |

On the 200 (199 with context found):

| Group | Old check says "shift" (any chat size) | Newer check says "shift" |
|---|---|---|
| Offered option (101) | 59 | 0 |
| Typed, continuing (67) | 29 | 1 |
| Typed, own task (31) | 21 | 3 |

Limits:
- The newer check is quiet, not accurate. Many of its 20 look like the same subject, and it missed #68 ("out of topic but can
  you check... the charger").
- Prompts are the log's 200-character copies. One user, 12 days. Groups use Claude's labels.

## The change in RAT

1. `decide_context` uses the newer check for the notice, in place of `prompt_overlap < 0.08`.
2. A prompt equal to an option in the last reply's `<ask>` block is never a topic shift (`parse_ask` already reads the block).
   It adds nothing on this log (0 of 258), but guards against changes to the check.
3. Remove `prompt_overlap_score` once nothing uses it. It also zeroes the file re-reading cost in the keep-or-reset sum, so
   **that sum changes too**: compare reset decisions before and after.

Tests: an offered option gives no notice; a follow-up with new words gives none; a clear subject change still does.
It is a fix with fewer lines, so it fits the overhaul, which already plans to move `assess_topic_shift` to `health.py`.

## Alternatives

| | Trade-off |
|---|---|
| **Rule fix (picked)** | Removes about 95% of the notices, no new dependency; still misses some real changes |
| Tiny "continue or new" model | About 5 test positives, about 545 ms per request today, and nothing in RAT acts on the answer |
| Teacher labels the pool first | About 30 positives for a one-line notice |

## What this means for tool-lm

- The 200 real prompts stay as evidence that synthetic routing data did not match real use.
- RAT gives no good task for the distillation method so far. Difficulty tier is also lopsided (89 normal, 12 big, 1 tiny).
- The method still needs a task with a balanced answer and a real consequence. **Choosing it is the user's call.**

## Result of the fix

Old and new code over 1,513 logged turns with a context decision (`runs/real_v1/compare_context_decisions.py`; 260 more had no
matching earlier turns). The old-code replay matches the logged decision on 97% of them.

| | Old | New |
|---|---|---|
| "Topic shift" notices | 409 | 35 |
| Bloated-chat resets (`surgical_reset`) | 68 | 97 |
| Idle resets (`cold_reset`) | 129 | 129 |

- The notice was checked before the bloated-chat reset and hid it. **29 turns (1.9%) would now start a fresh agent thread**:
  21 for "sludge", 8 for "thrashing", with a median estimated saving of about 57k tokens each.
- 9 turns get a notice they did not get before.
- Figures assume no active files; with five, resets go 64 to 91 and the rest is the same to within a few turns.
