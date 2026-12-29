# Stage 7: human labels at the boundary, mixed into student training

Question: both prompt levers (spec v3, 8 few-shot examples) failed to fix the teacher's weak boundaries. Does a small set of **human-labelled** boundary requests, mixed into the linear student's training data, fix them?

**Labels:** the 90 boundary items were written and labelled by Claude Code from the data generator's rules (`tool_lm/data/generate.py`), not by the teacher. They **stand in for a human annotator**; no human labelled them.

## Boundary set (`tool_lm/distill/boundary_set.py` → `boundary_set.jsonl`, sha256 `2a5b99dd…`)

| Kind | n | Label |
|---|---|---|
| routine work on a named module ("put a retry with backoff around the coupon engine") | 30 | route_routine |
| routine work on a named file | 6 | route_routine |
| complex contrast (same new modules) | 12 | route_complex |
| cheap contrast (same new files) | 12 | route_cheap |
| action + generic noun ("rename the function", "add retries to the service") | 15 | missing_argument |
| vague verb + pronoun / vague phrase | 15 | ambiguous_request |

Leak check (asserted in `stage7.py`): 0 of 27 module/file names occur in train, val, test_id, test_ood, the frozen fresh test, the paraphrases or the pools; 0 exact input duplicates. 24 of 62 slot words never occur anywhere in those corpora.

**Caveat (design was test-informed):** the set was written after the stage-6 post-hoc analysis of the teacher's errors on the fresh test. Wording and names are new, but the routine-on-module kinds of work (retries, test coverage, "why does X return nil", wiring, timeout) are the ones that analysis found. So the fresh test is not fully blind to this intervention.

## Setup

- Base train = orig + paraphrases + pools (spec-v2 labels) = 11,372 rows, the stage-5 `v2` arm.
- Arms: +0%, +25% (22 items), +50% (45), +100% (90) of the boundary set; 3 random draws at 25% and 50%.
- Weight decay picked on val (1e-5 in every arm; val 99.00 in every arm).
- Frozen fresh test sha256 checked before scoring (`cb8235833b3a36fb…`). Scored once per arm; nothing selected on it.
- The 0% arm reproduces stage-5 `v2` exactly (80.33 fresh).

## Results (raw exact match; the student is a classifier, so always valid JSON)

| Arm | Fresh (300) | Fresh strict (92) | test_id | old test_ood |
|---|---|---|---|---|
| +0% | 80.33 | 85.87 | 98.00 | 74.00 |
| +25% (mean of 3; min–max) | 81.78 (81.33–82.33) | 86.60 (85.87–86.96) | 98.00 | 74.89 |
| +50% (mean of 3; min–max) | 82.67 (82.33–83.00) | 87.32 (86.96–88.04) | 98.00 | 76.33 |
| +100% | **83.00** | 85.87 | 98.00 | 79.00 |
| teacher, spec v2 (stage 5/6, for reference) | 84.67 | — | — | — |

Per label group on the fresh test (correct / n):

| Group | +0% | +25% (d0/d1/d2) | +50% (d0/d1/d2) | +100% |
|---|---|---|---|---|
| route_routine (48) | 27 | 29 / 31 / 30 | 32 / 32 / 31 | **33** |
| missing_argument (15) | 11 | 12 / 13 / 12 | 14 / 13 / 13 | **14** |
| route_cheap (42) | 34 | 34 / 34 / 34 | 34 / 34 / 34 | 33 |
| route_complex (42) | 38 | 38 | 38 | 38 |
| ambiguous_request (15) | 13 | 13 | 13 | 13 |
| route_local (48) | 39 | 39 | 39 | 39 |
| commands (60) | 51 | 51 | 51 | 51 |
| unsupported / cloud (15 each) | 14 / 14 | same | same | same |

Paired McNemar vs +0% (exact, two-sided; fixed / broken, p):

| Arm | Fresh | Fresh strict | test_id |
|---|---|---|---|
| +25% d0 / d1 / d2 | 3/0 p=.25 · 6/0 p=.031 · 4/0 p=.125 | 1/0 · 1/0 · 0/0 (p=1) | 0/0 |
| +50% d0 / d1 / d2 | 8/0 p=.0078 · 8/1 p=.039 · 6/0 p=.031 | 1/0 · 2/0 p=.5 · 1/0 | 0/0 |
| +100% | **9/1 p=.021** | 1/1 p=1 | 0/0 |

The student fits the boundary items it trains on: 98.89% at +100% (74.44% at +0%, i.e. before seeing them).

## What flipped at +100% (fresh test)

- Fixed (9): "increase test coverage of the {webhook verifier, tile cache, notification fanout}", "find out why the tile cache returns nil sometimes", "add an optional --dry-run flag to spec/test_invoice.py", "fix the assertion that fails in scripts/backfill.sh", "move the helper", "inspect the service", "revert the script".
- Broken (1): "cat cmd/sync/main.go" (cheap → routine; the new `cmd/exporter/run.go` is a routine item).
- 8 of 9 fixes are **outside** the strict subset; the strict subset holds only 7 routine and 9 missing_argument items, so it has little room to show this effect.

## Reading

- 90 human labels move the student +2.67 points on the fresh test (80.33 → 83.00, p=0.021), with a dose curve (+0 → +25 → +50 → +100: 80.33 → 81.78 → 82.67 → 83.00) and no loss on test_id.
- The gain sits where it was aimed: route_routine 27 → 33 / 48 (the teacher gets 24–26), missing_argument 11 → 14 / 15. Other groups do not move, except one cheap item lost.
- The student is still 1.67 points under the teacher overall (83.00 vs 84.67), but now **beats the teacher on route_routine**, the boundary neither prompt lever could fix.
- Limits: one fresh test (n=300) scored eight times (no correction for multiple arms); the strict subset does not move (85.87 → 85.87); the boundary set targets error kinds found on this same test (see caveat); labels are by an LLM agent following the rules, standing in for a human.
- Cost: 90 labels (≈ 1 hour of one annotator), 0 teacher GPU, ~3 min CPU per arm.

## Verdict

**90 rule-following boundary labels fix part of the routine/missing boundary (+2.67 fresh, p=0.021, routine 27→33) where prompting the teacher failed; the gain is real on this test but concentrated on targeted phrasings and does not show on the strict subset.**

## Reproduce

```bash
.venv/bin/python -m tool_lm.distill.boundary_set --out runs/distill_s7_human/boundary_set.jsonl
.venv/bin/python -m tool_lm.distill.stage7
```

Files: `config.json`, `git_hash.txt` (HEAD + dirty files at run time), `stage7.json` (all arms, per-item correctness, McNemar, leak report), `stage7.log`, `boundary_set.jsonl`.
