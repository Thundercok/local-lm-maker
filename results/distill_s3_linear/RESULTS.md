# Stage 3: linear student (word/char n-gram softmax, CPU)

Student: `tool_lm/distill/linear.py` — same features as the stage-1 bar, sparse, weight decay picked on val.
It is a **classifier over the 38 training decisions**: output is valid JSON by construction. Not comparable to free generation on format; compare on exact match only.
Teacher data reused from stage 1 (4,722 paraphrases) and stage 2 (1,439 new teacher-written, teacher-labeled requests). No new teacher calls.
LBFGS fit is deterministic → variance only from random subset draws (part B, 5 draws).

## A. Data ablation (exact match %, n: ID 300, OOD 300, strict-v2 69)

| Train data | n | ID | OOD | OOD-strict (157) | OOD-strict-v2 (69) |
|---|---|---|---|---|---|
| orig | 2,400 | 98.67 | 60.67 | 70.06 | 66.67 |
| orig + para | 7,122 | 98.00 | 67.33 | 64.33 | 68.12 |
| orig + pool | 3,839 | 98.33 | 63.67 | 71.97 | **76.81** |
| orig + para + pool | 8,561 | 98.33 | **73.33** | 71.97 | 75.36 |

Strict (157) is not clean for arms with the pool (pool covers some of its words); strict-v2 is clean for all arms.

Paired McNemar (fixed / broken, exact p):
- orig → orig+para: OOD 35/15 p=0.0066; strict-v2 2/1 p=1.0
- orig → orig+pool: OOD 27/18 p=0.23; strict-v2 **8/1 p=0.039**
- orig+para → orig+para+pool: OOD **25/7 p=0.0021**; strict-v2 6/1 p=0.125
- orig → orig+para+pool: OOD **50/12 p=1.2e-6**; ID 0/1

Reading:
- Paraphrases help on words the teacher used (OOD) but not on truly unseen words (strict-v2 +1.5).
- New teacher-written requests help on unseen words: +10.1 strict-v2 with 1,439 items vs +1.5 with 4,722 paraphrases. Per item, new requests are worth far more than paraphrases.
- Both together give the best OOD (+12.7 over orig). ID unchanged (98.0–98.7).

## B. Does choosing which requests to label help? (base = orig + para, k=0: OOD 67.33, strict-v2 68.12)

Student0 (linear on orig+para) is right on 70.67% of the pool (Transformer C: 30.85%) → 422 errors.

| k added | random OOD (mean ± sd, 5 draws) | uncertain OOD | errors OOD | random strict-v2 | uncertain | errors |
|---|---|---|---|---|---|---|
| 50 | 67.53 ± 0.45 | 68.33 | 67.67 | 70.72 | 71.01 | 72.46 |
| 100 | 68.27 ± 0.43 | 69.00 | 68.33 | 71.30 | 72.46 | 73.91 |
| 200 | 68.33 ± 0.53 | 69.00 | 68.33 | 72.17 | 71.01 | 73.91 |
| 400 | 69.33 ± 1.20 | 69.33 | 69.00 | 73.62 | 71.01 | 73.91 |
| 800 | 70.40 ± 0.89 | 71.33 | – (422 max) | 73.91 | 75.36 | – |
| 1,439 | 73.33 | 73.33 | – | 75.36 | 75.36 | – |

Figure: `selection_curve.png`. (ID panel y-axis spans 1 point; 0.33 = one item.)

Reading:
- **Selection ≈ random.** Uncertainty is +0.7–1.0 OOD at k=50–200 (~1.5–2 sd of random), errors ≈ random. On strict-v2, 1 item = 1.45 points, so differences of 1–2 items are noise.
- **The curve has not flattened at 1,439** (OOD +2.9 from 800 → 1,439). More teacher-written requests should still help; that is cheaper to get than a smarter selection rule.
- "Uncertain" needs no teacher label to pick, so it would save labeling cost if it were better; here it is at best a small edge.

## Deployable student (orig + para + pool)

| | |
|---|---|
| Parameters | 1.83M (48,130 features × 38 classes) |
| Size | 7.0 MB fp32 |
| Latency | 0.17 ms / request, CPU, median of 200 |
| Fit | ~40 s CPU (2 threads) |
| ID / OOD | 98.33 / 73.33 (gates 95 / 85: ID passes, OOD fails) |

## Full recipe cost (Apple M1 16 GB)

| Step | Time |
|---|---|
| Teacher paraphrases (stage 1, 800 sources) | 3,365 s GPU |
| Teacher new requests + double label (stage 2) | 2,389 s GPU |
| Teacher label accuracy check on val | ~535 s GPU |
| Student fit | < 1 min CPU |
| Total | ~1.75 h on a laptop, no cloud, no pretrained student |

## Caveats

- One teacher (Qwen3-8B-4bit), ~94% label accuracy on val → some label noise in the pool.
- Strict-v2 n=69 → wide uncertainty; the 8/1 McNemar is the only significant strict result.
- Classifier student cannot produce decisions absent from training (fine here: 38 decisions, all seen).

## Reproduce

```bash
.venv/bin/python -m tool_lm.distill.stage3 --part A
.venv/bin/python -m tool_lm.distill.stage3 --part B --ks 50,1439   # also 100,800 and 200,400 (run in parallel)
.venv/bin/python -m tool_lm.distill.stage3_report
```
