# Stage 2 "try": teacher writes new requests, student tries, teacher's labels fix its mistakes

All numbers: exact match %, raw greedy, unconstrained. 3 seeds (42/43/44), tiny preset (1.29M params), 2230 steps each (same compute as B/C in stage 1).
Base data for every D arm = stage-1 mix (orig train + 4,722 paraphrases). Git base: see `git_hash.txt` (code uncommitted at run time).

## Method

1. **Spec** (`tool_lm/distill/spec.py`): one-paragraph meaning per label (30 commands + 8 route/abstain), written from ID data. No word that occurs only in test_ood (3 generic words left: cloud, route, unsupported).
2. **Teacher labeler** (`label.py`): Qwen3-8B-4bit, spec + 2 train examples per label as a cached prefix. Accuracy on val (n=300): 90.67% first spec, **94.0%** after one spec revision on val (97.0% coarse group). Never run on test.
3. **Explore** (`explore.py`): teacher writes new requests per label, then labels each again independently; kept only if both agree. 1,439 kept (target 1,520; 4 labels short). Agreement 79.8%.
4. **Try** (`select.py`): student C (seed 42) answers every pool request. Accuracy **30.85%** → 995 errors.
5. Arms (each added to the stage-1 mix):
   - `try` = the 995 student errors
   - `rand` = 995 random pool items (control; 690 of them are errors anyway)
   - `all` = the whole 1,439 pool

## Results (3 seeds, mean)

| Arm | ID | OOD | OOD-strict (157) | OOD-strict-v2 (69) |
|---|---|---|---|---|
| B orig | 90.11 | 34.22 | 49.68 | – |
| C +paraphrase | 91.56 | 40.67 | 49.04 | 53.6 |
| D try | 93.00 | 41.78 | 48.0 | 51.7 |
| D rand | 92.44 | 43.78 | 51.8 | 52.2 |
| D all | 91.89 | 43.11 | 52.87 | 54.6 |
| Linear, orig | 98.67 | 60.67 | 70.06 | – |
| Linear, +paraphrase | 98.00 | 67.33 | 64.33 | 68.12 |
| Linear, +paraphrase +pool (all) | 98.33 | **73.33** | **71.97** | **75.36** |

Strict = OOD items whose novel words are absent from stage-1 teacher data. Strict-v2 = absent from all teacher data (stage 1 + pool); only 69 items, low power.

Paired bootstrap vs C (diff, 95% CI, p): none significant.
- try: OOD +1.11 [−2.4, +4.6] p=0.51; strict −1.06 [−6.4, +4.2] p=0.73
- rand: OOD +3.11 [−0.4, +6.7] p=0.08; strict +2.76 [−2.3, +7.9] p=0.29
- all: OOD +2.44 [−1.2, +6.1] p=0.17; strict +3.82 [−1.3, +8.9] p=0.14
- try vs rand: strict −3.82 [−8.1, +0.4] p=0.09 (selection slightly worse, not significant)
- Seed variance shrank: C OOD sd 8.08 → D 2.0–2.5.

Full JSON: `agg_<X>_vs_<Y>_audit.json` (stage-1 strict) and `_audit_s2.json` (strict-v2).

## Reading

- **The "try" selection gave nothing in round 1.** Student was wrong on 69% of new requests, so "errors" ≈ "random". Expected; a selection effect needs a student that is already mostly right.
- **Extra teacher data barely moves the Transformer** (+2–4 OOD, not significant), but **moves the linear model a lot** (OOD 67.3 → 73.3, strict-v2 68.1 → 75.4). Same data, different student → the bottleneck is the 1.29M char-level Transformer, not the teacher data.
- Side effect worth keeping: more teacher data made the Transformer more stable across seeds.

## Cost (Apple M1 16 GB)

| Step | Teacher GPU s | Notes |
|---|---|---|
| Label val (accuracy check) ×2 | ~535 | one-off quality gate |
| Explore pool (gen + double label) | 2,389 | 19,979 gen tokens, 2,019 label calls |
| Student try on pool | CPU, ~1 min | |
| Student train per run | 718–887 s MPS | |
| Linear fit | seconds, CPU | |

Note: to find student errors the teacher must label the whole pool, so "try" saves student data, not teacher time.

## Caveats

- Teacher labels are ~94% correct; ~6% label noise in the pool.
- Selection used student C seed 42 for all seeds.
- Spec revised once using val errors (val is not test).
- Strict-v2 n=69 → wide CIs.

## Reproduce

```bash
.venv/bin/python -m tool_lm.distill.label --in tool_lm/data/splits_v2/val.jsonl --out runs/distill_s2_try/teacher_val_labels_v2.jsonl
.venv/bin/python -m tool_lm.distill.explore --out-dir runs/distill_s2_try/explore --per-label 40 --n-per-call 10 --max-rounds 8
./runs/distill_s2_try/run_s2.sh
```
