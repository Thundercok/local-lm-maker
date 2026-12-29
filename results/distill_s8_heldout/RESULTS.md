# Stage 8: clean held-out re-test, and letting the student choose what to label

Stage 7 had two weaknesses: (a) the boundary set was written after seeing the fresh-test errors; (b) the fresh test was scored 8 times. Stage 8 builds a new test set that is held out at the template level and frozen before any training, re-tests stage 7 on it, then asks whether the student can choose cheaper labels.

**Labels:** every label here (held-out test, unlabeled pool) was written by Claude Code from the data generator's rules. It **stands in for a human annotator**.

## 1. Held-out test (`tool_lm/distill/heldout.py` → `test_boundary_heldout.frozen.jsonl`)

- sha256 `0d0c4f73a8cb83e8…`, frozen 2026-12-25 14:53 UTC, **before any stage-8 training**; the sha256 is checked before scoring.
- 120 items: 60 boundary (routine-module 14, routine-file 8, complex 14, cheap 10, missing 7, ambiguous 7) + 60 regression (local 14, one per command 30, unsupported 8, cloud 8).
- Template-level holdout: each boundary item has its own template, and its leading verb is never a first word in `boundary_set.py` or the fresh test (asserted). Module and file names occur in no earlier corpus (train, val, test_id, test_ood, fresh, paraphrases, pools, boundary set). No exact duplicates.
- Scored once per arm. Old fresh test reported as secondary only.

## 2. Does stage 7 generalize? (+0% vs +100% hand-written boundary set)

| Arm | Held-out (120) | Boundary part (60) | Regression part (60) | Fresh (secondary) |
|---|---|---|---|---|
| a0 (no boundary) | 78.33 | 70.00 | 86.67 | 80.33 |
| hand90 (stage 7) | **82.50** | **78.33** | 86.67 | 83.00 |

| Kind (correct / n) | a0 | hand90 |
|---|---|---|
| routine-module (14) | 6 | **9** |
| routine-file (8) | 6 | 6 |
| complex (14) | 13 | 13 |
| cheap (10) | 10 | 9 |
| missing_argument (7) | 4 | **6** |
| ambiguous_request (7) | 3 | 4 |
| regression kinds (60) | 52 | 52 |

McNemar hand90 vs a0 on the held-out: **6 fixed / 1 broken, p = 0.125**. Same direction and similar size as stage 7 (+4.17 here, +2.67 there), on phrasings it never targeted, but **not significant** at n = 120.

## 3. Cheaper recipe: student-chosen labels vs random labels

Unlabeled pool: 516 new generator-style requests (`tool_lm/distill/unlabeled_pool.py`), roughly the test_ood label mix. Its names, held-out leading verbs and inputs are disjoint from the held-out test (asserted). The a0 student is already 91.86% right on it. Uncertainty = smallest top-2 softmax margin under a0, one round. Random = 3 nested draws (k takes a prefix of one permutation, so draws are paired across k).

| Arm | Labels | Held-out | Boundary part | Δ vs a0 | Δ per label (points) | McNemar (fixed/broken, p) |
|---|---|---|---|---|---|---|
| unc30 | 30 | 80.00 | 73.33 | +1.67 | 0.056 | 2/0, 0.50 |
| unc60 | 60 | 79.17 | 71.67 | +0.83 | 0.014 | 2/1, 1.00 |
| unc90 | 90 | 78.33 | 70.00 | +0.00 | 0.000 | 2/2, 1.00 |
| rnd30 (d0/d1/d2) | 30 | 78.33 / 79.17 / 79.17 | 70.00 / 71.67 / 71.67 | +0.56 mean | 0.019 | 0/0 · 1/0 · 1/0 |
| rnd60 (d0/d1/d2) | 60 | 78.33 / 79.17 / 79.17 | 70.00 / 71.67 / 71.67 | +0.56 mean | 0.009 | 0/0 · 1/0 · 1/0 |
| rnd90 (d0/d1/d2) | 90 | 80.00 / 80.00 / 80.00 | 73.33 (all) | +1.67 | 0.019 | 2/0, 0.50 (each) |
| hand90 | 90 | **82.50** | **78.33** | **+4.17** | **0.046** | 6/1, 0.125 |

- Regression part is 86.67 in every arm (no regressions, no gains).
- What uncertainty picked: at k=90, 45 routine, 12 ambiguous, 12 local, 7 missing, 5 complex, 4 cheap, 5 commands/other. It does find the routine boundary (half the picks), but past k=30 it adds near-duplicates of the same pool templates and starts to break items (unc90: 2 fixed, 2 broken).
- Per label, unc30 (0.056) and hand90 (0.046) look best, but unc30's gain is 2 items: the arms are not distinguishable at this test size.
- Fresh (secondary): unc 81.00 / 80.67 / 81.00, rnd90 80.67–81.00, hand90 83.00.

## 4. Selective prediction (optional; tau fixed on val only)

Rule fixed in advance: tau = 5th percentile of the student's max-prob on val (≈ 95% val coverage); below tau → escalate.

| Arm | tau | Held-out coverage | Accuracy on covered | Escalated (were wrong) | Errors left in covered |
|---|---|---|---|---|---|
| a0 | 0.644 | 44.17 | 98.11 | 67 (25) | 1 |
| hand90 | 0.641 | 46.67 | 98.21 | 64 (20) | 1 |
| unc90 | 0.639 | 43.33 | 98.08 | 68 (25) | 1 |
| rnd90 d0 | 0.642 | 43.33 | 98.08 | 68 (23) | 1 |

- The student's confidence separates its errors well: escalation catches 25 of 26 a0 errors.
- But the held-out inputs look new to it, so a val-chosen tau escalates 56% of them (42 of them correct). It is safe but expensive: a fallback would handle more than half of OOD traffic.

## Reading

- (a) Stage 7's gain partly generalizes: on unseen templates the hand-written 90 still adds +4.17 (boundary part +8.33, routine-module 6→9, missing 4→6), but with p = 0.125 that is a trend, not a proof.
- Cheaper selection did not beat the hand-written set: uncertainty helps a little at k = 30 and then stalls; random from generator-style traffic adds about +1.7 at k = 90. A pool the student already gets 92% right has little boundary signal to offer, and one-round margin picks cluster on a few templates.
- The hand-written set wins because it was written to vary the boundary on purpose (module names, contrasts with complex/cheap); variety at the boundary matters more than which items the student is unsure about.
- Limits: n = 120 (60 boundary) gives low power (a 5-item swing is ±4 points); every label is an LLM agent following the rules, not a human; the unlabeled pool is generator-style, not real traffic; one uncertainty round only (no diversity term, no batch re-scoring).
- Cost: 0 teacher GPU, 14 CPU fits (≈ 15 min).

## Verdict

**On a clean held-out test the stage-7 hand labels still help (+4.17, boundary +8.33) but are not significant (p = 0.125); letting the student pick labels by uncertainty was not cheaper than 90 hand-written varied boundary items.**

## Reproduce

```bash
.venv/bin/python -m tool_lm.distill.heldout --out runs/distill_s8_heldout/test_boundary_heldout.jsonl   # already frozen; do not rebuild over the frozen copy
.venv/bin/python -m tool_lm.distill.stage8
```

Files: `config.json`, `git_hash.txt`, `frozen_at.txt`, `test_boundary_heldout.frozen.jsonl` (+ `.jsonl`, `.sha256`), `unlabeled_pool.jsonl`, `stage8.json` (all arms, per-item correctness, errors, selective, McNemar), `stage8.log`.
