# Stage 6: show, don't tell — boundary few-shot examples for the teacher

Question: rewriting rules (spec v3) did not fix the teacher's weak boundaries. Do more **examples** at the boundary help?

Setup: `label.py --spec-file <spec> --boundary-k 8` = 8 train examples each for route_cheap, route_routine, route_complex, missing_argument, ambiguous_request (2 for other labels, as before). Examples come from train only.
Selection rule fixed in advance: pick the config with the best **val** accuracy, then score it **once** on the frozen fresh test (sha256 `cb8235833b3a36fb…`, checked before scoring).

## Val (teacher labeling accuracy, n=300)

| Config | Val |
|---|---|
| spec v2, 2 ex/label (stage 2) | 94.00 |
| spec v2 + 8 boundary ex | 93.00 |
| spec v3, 2 ex/label (stage 5) | 91.33 |
| spec v3 + 8 boundary ex | 91.00 |

Chosen: spec v2 + 8 boundary examples.

## Fresh OOD test (one shot)

| Group | spec v2 | spec v2 + 8 boundary ex |
|---|---|---|
| All (300) | 84.67 | 84.67 |
| route_routine (48) | 24 | 26 |
| missing_argument (15) | 6 | 5 |
| route_cheap (42) | 36 | 35 |
| route_local (48) | 45 | 47 |
| commands (60) | 59 | 57 |

No gain → the planned relabel + student retrain was skipped (rule: only if the teacher improves).

## Post-hoc: which routine requests does the teacher call complex? (analysis only, no tuning after this)

Per routine phrasing in the fresh test, teacher correct of 3 (`routine_errors_posthoc.txt`):
- 0/3: add retries to the {module}; find out why the {module} returns nil; hook the {module} up to {file}; raise the timeout in the {module} and patch the bug; increase test coverage of the {module}; extend {file} to support pagination
- 3/3: change the return type in {file}; add a --dry-run flag to {file}; validate inputs in {file}; get the failing test in {file} passing; run the tests for {file}; guard empty lists in {file}

Pattern: **work on a named module ("the tile cache") is read as big = complex; the same kind of work on a named file is routine.** The generator (= the company's rule) calls both routine. Neither rule text (v3 says "ONE named module") nor 8 examples moved this prior.

## Reading

- For an 8B 4-bit teacher, both prompt levers (rules, examples) fail on a boundary that conflicts with its prior.
- Remaining levers: (a) human labels for a small set of boundary requests mixed into student training, (b) a stronger teacher, (c) accept and route the boundary to a fallback (abstain/escalate).
- Cost of this stage: 3 val runs + 1 fresh run ≈ 20 min teacher GPU.

## Reproduce

```bash
.venv/bin/python -m tool_lm.distill.label --in tool_lm/data/splits_v2/val.jsonl --out runs/distill_s6_fewshot/teacher_v2_k8_val.jsonl --spec-file runs/distill_s5_spec/spec_v2.txt --boundary-k 8
.venv/bin/python -m tool_lm.distill.label --in runs/distill_s5_spec/test_ood_fresh.frozen.jsonl --out runs/distill_s6_fewshot/teacher_v2_k8_fresh.jsonl --spec-file runs/distill_s5_spec/spec_v2.txt --boundary-k 8
```
