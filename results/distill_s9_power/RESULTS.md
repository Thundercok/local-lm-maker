# Stage 9: more power — is the hand-labelled gain real?

Question: on held-out v1 (stage 8), the 90 hand-written boundary labels gave +4.17 with p = 0.125 (n = 120, only 60 boundary items). Is that gain real?

**Labels:** the new test is written from the data generator's rules by Claude Code, standing in for a human annotator.

## Held-out v2 (`tool_lm/distill/heldout2.py` → `test_boundary_heldout2.frozen.jsonl`)

- sha256 `fdc16257…`, frozen 2026-12-25 15:13 UTC, before any stage-9 scoring; the sha256 is checked before scoring.
- 200 items: 160 boundary (routine-module 40, routine-file 24, complex 36, cheap 24, missing 18, ambiguous 18) + 40 regression (local 12, commands 16, unsupported 6, cloud 6).
- 62 new routine/complex/cheap templates, each filled with two different names, plus 36 single missing/ambiguous items. Their leading verbs never occur as a first word in `boundary_set.py`, the fresh test or held-out v1 (asserted). The 28 module/file names occur in no earlier corpus (train, val, test_id, test_ood, paraphrases, pools, fresh, boundary set, held-out v1, unlabeled pool). No exact duplicates.
- Fixed in advance: the primary test is exact McNemar, hand90 vs a0, on all 200 items, alpha 0.05. Scored once per arm.

## Results (raw exact match)

| Arm | Held-out v2 (200) | Boundary part (160) | Regression part (40) | Held-out v1 (check) | Pooled v1+v2 (320) |
|---|---|---|---|---|---|
| a0 | 66.50 | 62.50 | 82.50 | 78.33 | 70.94 |
| hand90 | **74.00** | **71.88** | 82.50 | 82.50 | **77.19** |

The held-out v1 column reproduces stage 8 exactly (the fit is deterministic).

| Kind (correct / n) | a0 | hand90 |
|---|---|---|
| routine-module (40) | 13 | **22** |
| routine-file (24) | 11 | 13 |
| complex (36) | 33 | 34 |
| cheap (24) | 21 | 21 |
| missing_argument (18) | 12 | 13 |
| ambiguous_request (18) | 10 | 12 |
| regression kinds (40) | 33 | 33 |

McNemar hand90 vs a0:

| Set | Fixed / broken | p |
|---|---|---|
| **Held-out v2 (primary)** | **15 / 0** | **6.1e-5** |
| boundary part | 15 / 0 | 6.1e-5 |
| regression part | 0 / 0 | 1.0 |
| pooled v1 + v2 (320) | 21 / 1 | 1.1e-5 |

## What is still wrong (hand90)

- route_routine is still the weakest group: 35 / 64. Its errors spread across labels: → cheap 8, → missing 7, → complex 6, → needs_cloud 5. Before the hand labels the largest error was → complex (11), now 6.
- Typical misses use unusual verbs: "furnish the bike locator with a new config flag", "ensure the dice roller closes its file handles", "boost the test coverage of the recipe scaler". The student still keys on known verbs; an unseen verb with a module name gives an almost random label.
- Absolute accuracy here is pessimistic by design: the test uses rare leading verbs on purpose. The paired comparison is the valid result; the level is not an estimate of real traffic accuracy.

## Reading

- With power, the effect is clear: 90 rule-following boundary labels give +7.50 on unseen templates (boundary part +9.38), **15 fixes and 0 breaks**, p = 6.1e-5. No change on the regression part.
- Stage 8's p = 0.125 was low power, not a null effect. Stage 8 and stage 9 tests were both frozen before scoring and are template-disjoint from the boundary set.
- The gain sits on the named-module boundary (routine-module 13 → 22 / 40), the exact place where both prompt levers on the teacher failed.
- Limits: labels and tests are written by an LLM agent following the rules, not by humans; the test uses rare verbs, so absolute levels are low; one student family (linear n-gram); the hand set was designed after the stage-6 error analysis (the tests were not).
- Cost: 0 teacher GPU, 2 CPU fits.

## Verdict

**The hand-labelled boundary gain is real: on a 200-item test frozen before scoring and disjoint at the template level, 90 labels fix 15 items and break 0 (66.50 → 74.00, p = 6.1e-5), all on the boundary; routine work on named modules is still only about half right.**

## Reproduce

```bash
.venv/bin/python -m tool_lm.distill.heldout2 --out runs/distill_s9_power/test_boundary_heldout2.jsonl   # already frozen; do not rebuild over the frozen copy
.venv/bin/python -m tool_lm.distill.stage9
```

Files: `config.json`, `git_hash.txt`, `frozen_at.txt`, `test_boundary_heldout2.frozen.jsonl` (+ `.jsonl`, `.sha256`), `stage9.json` (per-item correctness, errors, McNemar), `stage9.log`.
