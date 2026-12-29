# Stage 5: fresh OOD test, then spec v3

## 1. Fresh OOD test (built and frozen before any spec change)

- `tool_lm/distill/fresh_ood.py`: 300 hand-written items from the data generator's label rules, same label mix as test_ood (48 local, 42 cheap, 48 routine, 42 complex, 2 per command = 60, 15 per abstain reason).
- New slot values: files, modules, topics, languages, people, places.
- 4 items were exact duplicates of teacher-pool inputs; they were replaced before any scoring.
- Frozen: `test_ood_fresh.frozen.jsonl` (read-only), sha256 `cb8235833b3a36fb27bfd9674c0715c0b3e8b8013437e4de453820d0c73f75e0`.
- Novelty: 298 words not in train/val; 152 of them occur in teacher data. Fresh-strict subset (no novel word in any teacher data) n=92 (`audit_fresh.json`).
- Caveat: written by the same assistant that saw the old test errors, so it may be biased toward the known weak boundaries. Labels follow the generator rules, not the teacher.

## 2. Baseline on the fresh test (spec v2)

| | Fresh OOD | Fresh strict (92) |
|---|---|---|
| Linear student (orig+para+4,250 pool, spec v2) | 80.33 | 85.87 |
| Teacher, spec v2 (diagnostic labeling) | 84.67 | – |

The same two weak boundaries replicate on independent items (teacher v2): route_routine 24/48 (24 → complex), missing_argument 6/15.

## 3. Spec v3

- Written from the generator's rules only (routine = ordinary work in one named file/module; complex needs cross-cutting/risky work; generic noun → missing_argument, pronoun → ambiguous).
- Checked: v3 adds no word that occurs only in old test_ood or the fresh test (`spec_v3.txt`, sha256 in `spec_v3.sha256`).
- Revised 3 times on **val only**, then locked. The fresh test was never used to tune it.
- Teacher accuracy on val: v2 94.00 → v3 **91.33** (cheap → routine confusions rose from ~1 to 6).

## 4. Results on the fresh test (one shot per arm)

Teacher labeling (diagnostic):

| Group | spec v2 | spec v3 |
|---|---|---|
| All (300) | **84.67** | 82.67 |
| route_routine (48) | 24 | 27 |
| missing_argument (15) | 6 | 8 |
| route_cheap (42) | 36 | **25** (13 → routine) |
| route_complex / commands / others | ≈ same | ≈ same |

Linear student (pools relabeled by the v3 teacher; 4.5% of pool labels changed):

| Arm | Fresh OOD | Fresh strict | ID | old test_ood* |
|---|---|---|---|---|
| v2 labels | 80.33 | 85.87 | 98.00 | 74.00 |
| v3 relabel (target = v3 label) | **82.00** | 86.96 | 97.67 | 75.00 |
| v3 filter (keep v2 = v3 agreements, 4,057) | 80.67 | 86.96 | 98.00 | 73.67 |

\*old test_ood was used to find the weak boundaries; not a clean measure.

McNemar v2 → v3_relabel on fresh: fixed 7 / broken 2, p=0.18 (not significant). Student routine 27 → 30, missing_argument 11 → 13, complex 38 → 40.

## Reading

- **Rewriting the rules barely moves an 8B teacher.** v3 fixed a few routine/missing items but broke cheap; overall the teacher got worse (84.67 → 82.67). routine → complex is still its main error (21/48).
- The student gained +1.7 (n.s.) because relabeling touched few items (4.5%), mostly commands and cheap/routine, not the routine/complex boundary.
- Prompt rules alone are a weak lever for a small teacher on fuzzy boundaries. Likely stronger levers, none tried yet: boundary few-shot examples (show instead of tell), a stronger teacher, or a few human-labeled boundary items mixed into training.
- Fresh test confirms the stage-4 picture: student ≈ 93–97% of teacher, ceiling set by teacher-vs-spec agreement.

## Notes

- Repo state changed during this stage: a merge of origin/main (`22cba19`) appeared locally (not done in this session). The linear student and labeler do not use the merged tokenizer/metrics code; scores here are unaffected.
- `tool_lm/tests`: 45 passed after the merge.

## Reproduce

```bash
.venv/bin/python -m tool_lm.distill.fresh_ood --out runs/distill_s5_spec/test_ood_fresh.jsonl   # check sha256
.venv/bin/python -m tool_lm.distill.label --in runs/distill_s5_spec/test_ood_fresh.frozen.jsonl --out runs/distill_s5_spec/teacher_v3_fresh.jsonl
.venv/bin/python -m tool_lm.distill.label --in runs/distill_s5_spec/pools_v2.jsonl --out runs/distill_s5_spec/pools_v3_labels.jsonl
.venv/bin/python -m tool_lm.distill.stage5
```
