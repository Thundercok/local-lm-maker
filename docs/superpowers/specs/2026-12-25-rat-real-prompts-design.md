# RAT's real prompts as a test set: design

Date: 2026-12-25. **Steps 2 to 5 are replaced by `2026-12-25-rat-continue-or-new-redesign.md`.**

Status: **draft.** The 200 are labelled by Claude, at the user's request; the user's blind check of 30 is open. No model has been run.

## Why

tool-lm is trained and tested on synthetic requests. Real RAT prompts look different ("option 1", "ok next", Vietnamese,
typos), so today's scores say little about real use. RAT's routing log has 2,348 decisions and no labels.

**Question:** how well do our models, and the teacher, label what the user really types into RAT?

## Goals

- A 200-prompt test set, labelled by Claude and spot-checked blind by the user.
- The teacher's agreement with those labels, with and without the previous reply as context.
- Honest scores for the linear baseline and the tiny Transformer on the same 200.

## Not goals

- Changing RAT, or running tool-lm inside it.
- Training on real prompts. That is the next decision, made from these numbers.
- Agent P (its own session).

## Approaches

| | Trade-off |
|---|---|
| **A. RAT's log becomes tool-lm's test set (picked)** | No RAT changes; needs hand labels |
| B. Shadow mode inside RAT | Live data, but about 545 ms per request, and RAT's overhaul bars new features and dependencies |
| C. Agent P as a second case | Tests whether the method transfers; needs new labels and data |

## Data

Source: `~/.local/state/rat`, 11 to 23 Dec 2026, read-only. Tool: `tool_lm/distill/real_sample.py`, seed 42.

| Step | Count |
|---|---|
| Logged decisions | 2,348 |
| Dropped: written by RAT, pasted blocks, bare file paths | 721 |
| Dropped: over 200 characters, so cut off in the log | 34 |
| Kept / distinct | 1,593 / 1,362 |
| Test set (random) / pool | 200 / 1,162 |

- The previous reply was found for 196 of the 200.
- **101 of the 200 are, word for word, an option RAT had just offered** (an earlier count of 64 missed options with markup).
  RAT can recognise those with no model. Every score is reported with and without them.
- Results cover typed prompts up to 200 characters, from one user, over 13 days.
- Everything stays in the git-ignored `runs/real_v1/`. RAT's own redaction runs on prompts and replies. Claude read the 200 to label them, so they did reach an
  online model. The pool is for the local teacher only.

## Labels

Same as `spec.py`, with two changes:

1. **Add `continue`**: a go-ahead, choice or feedback with no task of its own.
   Output: `{"action":"route","tier":"routine","lane":"same","command":null,"reason":null}`. `same` is a new lane: stay on the
   chat's current one, like RAT's sticky routing.
2. **Drop `/review`, `/commit`, `/prdraft`, `/verify`**: RAT's overhaul plan removes them.

`splits_v2` and past runs stay as they are. The new labels go in a separate spec version.

## Steps

1. **Labels (done by Claude):** `runs/real_v1/labels_claude.csv`. The user labels a random 30 blind in `your_check_30.csv`;
   agreement is reported next to every score. These are model-made labels, not human ground truth, and Claude saw the
   previous reply while labelling.
2. **Teacher labels the same 200** twice: prompt only, then prompt plus previous reply. The spec is fixed before this and is
   not tuned on the 200.
3. **Score** the linear baseline and the tiny Transformer (the three `C_teacher` seeds), raw greedy. Neither knows `continue`,
   so also report scores without those items.
4. **Teacher labels the pool** only if step 2 reaches 80% agreement.
5. **Write `runs/real_v1/RESULTS.md`** with config, git hash, seeds, and cost in teacher time and tokens.

Also reported: the most-common-label baseline, and per-label counts. With 200 items a score is good to about ±7 points, and
labels with few examples get counts, not percentages.

## What the result decides

| Result | Next |
|---|---|
| Teacher ≥ 80% | Label the pool, then train a student on it |
| Teacher < 80% on the prompt alone, ≥ 80% with the previous reply | The student needs context as input; redesign that first |
| Teacher < 80% both ways | Check the user's agreement with Claude, then fix the label definitions |
| More than half are `continue` or offered options | A rule in RAT may be worth more than a model |

## Calls made here, not by the user

The 80% bar, the `same` lane, 200 characters as the limit, and the 30-row check.

## First finding, from the labels alone

| Group | Of 200 |
|---|---|
| Option RAT had just offered | 101 |
| Typed, and `continue` | 68 |
| **Typed, with a task of its own** | **31** (22 normal, 4 vague, 3 big, 2 web) |

- 169 of 200 (84.5%) meet the last row of the table above: a rule in RAT covers the offered half, and the rest of the 169
  needs one yes/no decision, "is this a continuation?".
- One prompt of 200 maps to a slash command, and it was an offered option. Commands typed directly are mostly not in this log.
- So the 30-command, three-tier task tool-lm trains on is rare in this log.
