# Distillation stage 1 ("watch"): teacher paraphrases → tiny from-scratch student

Date 2026-12-24. Data `tool_lm/data/splits_v2`. Code `tool_lm/distill/` (uncommitted on top of `d24912b`).
B and C: **3 seeds (42, 43, 44)**; A and the linear models: one seed. All Transformer numbers are raw greedy, unconstrained.

## Setup

- **Teacher:** `mlx-community/Qwen3-8B-4bit` (local, MLX, M1 16 GB). It saw only `train.jsonl`: 800 random non-slash sources, k=6 paraphrases each, temp 0.8. Labels are copied from the source.
- **Guards:** paths are kept verbatim and none may be added; the output must be ASCII and must not exactly match any val/test input.
- **Student:** `tiny` preset (1.29M params), lr 8e-4, batch 32, same as `rat_tiny_v2`.
- **Runs:**
  - A: original data, 750 steps
  - B: original data, 2230 steps (same number of steps as C)
  - C: original + teacher data (7,122 rows), 2230 steps
- **OOD-strict:** the 157 OOD items with no novel word (a word absent from train/val) that the teacher also produced. See `audit.json`.

## Teacher cost

| Item | Value |
|---|---|
| Sources → kept | 800 → 4,722 (62 rejected) |
| Teacher GPU time | 3,365 s (56 min) |
| Tokens generated / prompt | 54,008 / 93,167 |
| Held-out exact duplicates | 0 |
| Novel OOD words the teacher produced | 55 / 227 |
| Manual label spot check | 64 samples, ~1–2 meaning drifts |

The spot check is an informal read, not a scored annotation.

## Results, seed 42 (exact match %)

| Model | ID | OOD | OOD-strict | OOD cmd acc | Student train time |
|---|---|---|---|---|---|
| A: orig, 750 steps | 85.67 | 41.33 | 53.50 | 16.67 | n/a (GPU contention) |
| B: orig, 2230 steps | 86.67 | 36.33 | 54.78 | 8.33 | 730 s |
| **C: orig + teacher, 2230 steps** | **92.67** | **45.33** | 53.50 | **36.67** | 780 s |
| Linear: orig | 98.67 | 60.67 | 70.06 | 53.33 | ~1 min CPU |
| Linear: orig + teacher | 98.00 | 67.33 | 64.33 | 60.00 | ~1 min CPU |

## C vs B on OOD, seed 42 only: paired exact McNemar test

| Subset | n | C only right | B only right | p |
|---|---|---|---|---|
| All OOD | 300 | 60 | 33 | 0.0067 |
| Covered (teacher produced a novel word) | 143 | 36 | 7 | <0.0001 |
| Strict | 157 | 24 | 26 | 0.89 |

## 3 seeds: B vs C (`aggregate_BC_3seeds.json`)

Mean ± sd over seeds. The CI is a paired bootstrap over items, using each item's accuracy averaged across seeds. It does not include seed-to-seed variance, so it is too narrow; see the per-seed rows.

| Subset | n | B | C | C − B | 95% CI | p |
|---|---|---|---|---|---|---|
| ID | 300 | 90.11 ± 3.20 | 91.56 ± 1.17 | +1.44 | [−0.56, 3.56] | 0.17 |
| OOD | 300 | 34.22 ± 2.01 | 40.67 ± 8.08 | +6.44 | [2.33, 10.56] | 0.003 |
| OOD-strict | 157 | 49.68 ± 4.46 | 49.04 ± 7.72 | −0.64 | [−6.16, 4.88] | 0.80 |
| OOD-covered | 143 | 17.25 ± 2.65 | 31.47 ± 8.48 | +14.22 | [8.39, 20.05] | <0.001 |

Per-seed C − B:

| Seed | ID | OOD | OOD-strict | OOD-covered |
|---|---|---|---|---|
| 42 | +6.00 | +9.00 | −1.28 | +20.28 |
| 43 | −2.67 | +11.33 | +7.00 | +16.08 |
| 44 | +1.00 | −1.00 | −7.64 | +6.29 |

## Reading

1. **Consistent:** C beats B on OOD-covered items in all 3 seeds (+20, +16, +6). The student does pick up the teacher's vocabulary.
2. **Not consistent:** the overall OOD gain holds in 2 of 3 seeds (seed 44: −1). C's seed spread is large (sd 8.1 vs 2.0 for B).
3. **No effect:** OOD-strict (−0.6, CI crosses 0). There is no generalization beyond the words the teacher wrote. The seed-42 ID gain (+6) was seed noise; over 3 seeds it is +1.4, n.s.
4. The linear baseline still beats every Transformer run on every split. Adding teacher data to it raises OOD but *lowers* strict (70.06 → 64.33, one seed).
5. Caveats: the strict subset is defined post hoc from the teacher's output; labels are inherited without verification (spot check only); A and the linear models have one seed.

## Figures

`figs/results.png` (B and C: mean ± sd over 3 seeds) and `figs/learning_curves.png` (seed 42 bold, other seeds thin; validation uses a 32-item subset).

## Reproduce

```bash
.venv/bin/python -m tool_lm.distill.teach --out-dir runs/distill_s1_qwen3_8b/teacher --limit 800 --batch 16 --k 6 --seed 42
.venv/bin/python -m tool_lm.distill.audit --teacher-file runs/distill_s1_qwen3_8b/teacher/paraphrases.jsonl --out runs/distill_s1_qwen3_8b/audit.json
.venv/bin/python -m tool_lm.distill.mix --teacher-file runs/distill_s1_qwen3_8b/teacher/paraphrases.jsonl --out-dir runs/distill_s1_qwen3_8b/data_mix
.venv/bin/python -m tool_lm.train --data-dir runs/distill_s1_qwen3_8b/data_mix --out-dir runs/distill_s1_qwen3_8b/C_teacher --preset tiny --batch-size 32 --epochs 10 --lr 8e-4 --eval-every 150 --seed 42
.venv/bin/python -m tool_lm.distill.score --checkpoint runs/distill_s1_qwen3_8b/C_teacher/best.pt --audit runs/distill_s1_qwen3_8b/audit.json --out-dir runs/distill_s1_qwen3_8b/C_teacher/eval
```
