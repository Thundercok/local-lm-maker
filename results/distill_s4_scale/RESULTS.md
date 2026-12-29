# Stage 4: scale teacher-written requests (linear student)

Teacher Qwen3-8B-4bit wrote 2,811 more requests (target 80/label, seed 7, earlier pool excluded), double-labeled, kept on agreement.
Combined pool = 1,439 (stage 2) + 2,811 = 4,250. Student = linear (`tool_lm/distill/linear.py`), base = orig + 4,722 paraphrases.
Curve: k random pool items added, 3 draws per k (`stage4.py`), figure `scaling_curve.png`. Exact match %, linear classifier (output valid by construction).

## Teacher run

- 2,811 kept, 4,375 s GPU, 38,399 gen tokens, 3,657 label calls, agreement 80.5%.
- Labels the teacher could not fill: missing_argument 13/80, ambiguous_request 8/80, /pin 45, /rewind 46, /f 68, /clear 71.

## Scaling curve (mean ± sd over 3 draws)

| k added | ID | OOD | strict-v2 (69) | strict-v3 (51) |
|---|---|---|---|---|
| 0 | 98.00 | 67.33 | 68.12 | 66.67 |
| 750 | 98.00 | 69.33 ± 0.72 | 72.94 ± 1.37 | 73.20 ± 1.85 |
| 1,500 | 98.11 | 73.00 ± 0.82 | 74.88 ± 0.68 | 73.86 ± 0.92 |
| 2,250 | 98.22 | 73.67 ± 0.54 | 76.33 ± 0.68 | 75.16 ± 0.92 |
| 3,000 | 98.11 | 73.22 ± 0.32 | 77.29 ± 0.68 | 75.16 ± 0.92 |
| 4,250 | 98.00 | 74.00 | 78.26 | 76.47 |

strict-v3 = OOD items with no novel word in any teacher data (stage 1 + both pools).

**OOD saturates at ~1,500 (73 → 74 for 3× more data).** Strict subsets still creep up slowly (+1–2 per 750).

## Why it stops: the teacher's own ceiling (diagnostic only)

Teacher labeled test_ood / test_id with the same spec. **Used only to measure, never for training.**

| | ID | OOD |
|---|---|---|
| Teacher (labeling) | 93.33 | 79.67 |
| Student (k=4,250) | 98.00 | 74.00 |

OOD by gold label group (teacher / student, correct of n):

| Group | Teacher | Student |
|---|---|---|
| route_complex (42) | 42 | 42 |
| route_local (48) | 48 | 41 |
| route_cheap (42) | 38 | 37 |
| commands (60) | 51 | 48 |
| needs_cloud_tools (15) | 15 | 11 |
| unsupported_task (15) | 12 | 14 |
| ambiguous_request (15) | 15 | 10 |
| **route_routine (48)** | **14** | **16** |
| **missing_argument (15)** | **4** | **3** |

- Student reaches 93% of the teacher on OOD (74.0 / 79.67); it agrees with the teacher on 68% of OOD items.
- Two boundaries fail for **both** teacher and student: `route_routine` (called complex/cheap/cloud: "write test coverage for audit logger", "update return type in X") and `missing_argument` (vs ambiguous: "inspect the helper quickly", "delete that route quickly").
- These are where the spec (and the data generator's label rules) are least clear. More teacher data cannot fix a boundary the teacher itself does not know.

## Takeaway for the recipe

1. New teacher-written requests > paraphrases (stage 3).
2. ~1,500 new requests is enough for this task; beyond that, returns are small.
3. The ceiling is the **label spec**, measured by teacher accuracy. A company should check teacher-vs-spec agreement per label first, and fix the spec where the teacher fails, before buying more data.

Caveat: the routine/missing_argument boundaries were found by looking at test errors. Any spec change made from this would need a fresh test set (or rules justified from train/val only) to be reported honestly.

## Cumulative cost (Apple M1 16 GB)

| Step | Teacher GPU s |
|---|---|
| Stage 1 paraphrases | 3,365 |
| Stage 2 pool (1,439) | 2,389 |
| Stage 4 pool (2,811) | 4,375 |
| Spec check on val ×2 | ~535 |
| Total for the k=4,250 student | ~10,660 (~3.0 h) |
| Enough for ~plateau (k≈1,500) | ~6,300 (~1.75 h) |

Student fit < 1 min CPU; 7 MB model; 0.17 ms / request.

## Reproduce

```bash
.venv/bin/python -m tool_lm.distill.explore --out-dir runs/distill_s4_scale/explore --per-label 80 --n-per-call 10 --max-rounds 14 --seed 7 --exclude runs/distill_s2_try/explore/pool.jsonl
.venv/bin/python -m tool_lm.distill.audit --teacher-file runs/distill_s4_scale/teacher_all.jsonl --out runs/distill_s4_scale/audit_s3.json
.venv/bin/python -m tool_lm.distill.stage4 --ks 0,4500   # also 750,3000 and 1500,2250 in parallel
.venv/bin/python -m tool_lm.distill.stage4_plot
```
