# Distilling a small local specialist from a local teacher: a recipe and its limits on real traffic

*local-lm-maker (then `tool-lm`), distillation study, stages 1–14 (2026-12-24 → 12-26). Code: [`tool_lm/distill/`](../tool_lm/distill/). Per-stage `RESULTS.md` files and metrics stay in the git-ignored `runs/` folder; every number below is copied from them. Raw exact match unless stated.*

## 1. Problem and goal

A company wants its own small specialist model that is local, cheap and trained from scratch, without sending data to a cloud model. A large model can run locally as a teacher during training, but the deployed model must be tiny. **The deliverable is the method**: a recipe with costs and evidence for each step. The model trained here is only the test case.

## 2. Setup

| Item | Choice |
|---|---|
| Task | RAT router: one request → 1 of 38 JSON decisions (8 route/abstain + 30 slash commands), `tool_lm/distill/spec.py` |
| Seed data | ~2,400 rule-generated training examples (`tool_lm/data/generate.py`, `splits_v2`) |
| Teacher | Qwen3-8B-4bit via MLX, local. Used only in training (paraphrase, write, label, rewrite) |
| Students | Stages 1–2: char Transformer, `tiny` preset, 1.29 M params. Stage 3 on: linear word/char n-gram softmax (`linear.py`), 1.8–2.5 M params, CPU |
| Hardware | One Apple M1, 16 GB; one GPU job at a time |
| "Human" labels | Written by Claude Code from the generator's rules, standing in for an annotator (see §6) |

**Evaluation discipline:**
- Tests are frozen with sha256 before scoring. Later tests are template- and verb-disjoint and use new names.
- Every choice (weight decay, thresholds, which arm to report) is made on val.
- Each frozen test is scored once per arm.
- Arms are paired with an exact two-sided McNemar test (fixed/broken, p).
- Raw numbers are always reported, with no constrained decoding.

## 3. Results by stage

### 3.1 What worked

| Step | Test (n) | Before → after | Paired test (stage) |
|---|---|---|---|
| Teacher paraphrases (800 sources → 4,722, k = 6) | old test_ood (300) | 60.67 → 67.33 | 35/15, p = 0.0066 (3) |
| Teacher-written, double-labelled requests (+1,439) | old test_ood | 67.33 → 73.33 | 25/7, p = 0.0021 (3) |
| Same, scaled to 4,250 | old test_ood | 73.00 (1,500) → 74.00 (4,250); flat after ~1,500 | (4) |
| Linear student instead of Transformer (same data) | old test_ood | 45.33 → 67.33 | seed 42 (1) |
| 90 human boundary labels | held-out v2 (200) | 66.50 → 74.00 | 15/0, p = 6.1e-5 (9) |
| Teacher rewrites of the 90 (1 pass, mean of 4 passes) | held-out v2 | 74.00 → 82.25 (81.0–83.0) | each p ≤ 0.0013 (11) |
| 4 rewrite passes pooled + 20-item top-up | held-out v2 | 82.50 → 89.00 | 15/2, p = 0.0023 (11) |
| **Full recipe vs plain 90 labels** | **held-out v3 (80, fresh)** | **75.00 → 87.50** | **12/2, p = 0.013** (11, primary) |
| Full recipe vs no human labels | held-out v3 | 72.50 → 87.50 | 15/3, p = 0.0075 (11) |

**The teacher's ceiling.** The student at 4,250 pool items reaches 74.0 on old test_ood, while the teacher labelling the same test reaches 79.67. The student is at 93% of the teacher, so more teacher-labelled data cannot pass the teacher's own boundary errors. That is why human labels at the boundary are the next lever (stage 4).

**Label budget** (stage 11, held-out v2, mean of 3 draws):

| Human labels | 15 | 30 | 45 | 60 | 90 |
|---|---|---|---|---|---|
| plain | 67.67 | 68.67 | 70.00 | 71.50 | 74.00 |
| + teacher rewrites | 70.50 | **73.83** | 75.33 | **78.83** | 82.50 |

30 labels + rewrites ≈ 90 labels alone (73.83 vs 74.00, p ≥ 0.51 in every draw). Neither curve has flattened at 90.

![Teacher-data scaling](distill_scaling_curve.png)
![Label budget](distill_budget_curve.png)

**Final student:** 2,484,250 parameters, 0.10 ms per request on CPU, fitted in 29 s. Its output is always one of the 38 decisions: it is a classifier, not free generation.

### 3.2 What failed

| Lever | Result | Reason (one line) |
|---|---|---|
| Char Transformer student (1.29 M) | old test_ood 45.33 vs linear 67.33 on the same data (stage 1); 3-seed OOD 40.67–43.78, seed sd 8.08 (stage 2) | Too little data for a from-scratch sequence model; the n-gram classifier is stronger, stable and 0.1 ms. |
| Uncertainty selection of what to label | Stage 3: within +0.7–1.0 of random at k = 50–200 (noise). Stage 8 held-out v1: unc90 78.33 = no labels; random 90 80.00; hand-written 90 82.50 | Picks cluster on a few templates the student already gets right; variety at the boundary matters more. |
| Rewriting the label rules (spec v3) | Teacher val 94.00 → 91.33; fresh 84.67 → 82.67 (stage 5) | An 8B teacher's prior ("a named module is big work") beats written rules; fixing one boundary broke another. |
| Teacher few-shot, 8 boundary examples per label | Fresh 84.67 → 84.67; routine 24 → 26 of 48 (stage 6) | Examples did not move the same prior. |
| More teacher pool past ~1,500 | 73 → 74 for 3× the data (stage 4) | The student copies the teacher's boundary errors. |
| Training on real traffic with automatic labels | Exact 28.1 (`real`) vs 25.0 (`final`), p = 0.64 (stage 13) | Outcome and teacher labels disagree (22% agreement), so the labels are noise. |
| Outcome prediction as a classifier | 80.2 vs 80.6 for "always no", p = 1.0 (stage 14) | 19% positives; the signal is enough to rank but not to beat the majority rule. |

![Selection vs random](distill_selection_curve.png)

## 4. Real traffic (stages 12–14)

All labels in this section are automatic proxies. No human labelled anything, and no prompt text appears here.

**Stage 12: the stage-11 students on 150 real RAT prompts** (frozen, stratified):

| Signal | n | `a0` | `final` | Teacher |
|---|---|---|---|---|
| Agent changed files → routed to repo | 35 | 17.1 | 20.0 | 20.0 |
| Agreement with teacher majority (≥ 4/5 samples) | 127 | 33.9 | 34.6 | n/a |
| Coverage at the val-chosen escalate threshold | 150 | 6.0% | 8.0% | n/a |

- `final` vs `a0`: p = 1.0 on both paired comparisons.
- On val the threshold escalates 5% of prompts; on real prompts it escalates 92–94%.

**Stage 13: training on real traffic.** 1,403 prompts, split by time into train 872, val 128 and test 281 (frozen).
- **The spec does not match reality.** On the 104 items with both labels, outcome labels and teacher labels agree on 22.1%. On repo work identified by a diff, the teacher says repo only 16.9% of the time.
- Offered-option replies are 53.7% of prompts and have no target in the spec.

| Arm (128 labelled test items) | Exact | Repo recall (29) | vs `final` |
|---|---|---|---|
| `final` | 25.0 | 13.8 | n/a |
| `real` (real only) | 28.1 | 3.4 | 22/18, p = 0.64 |
| `real_syn` | 27.3 | 10.3 | 8/5, p = 0.58 |

**Stage 14: predict the logged outcome instead** (did the agent edit files?). Same inputs and test; only the target is new. Test: 263 prompts, 51 edits (19.4%).

| Model | Acc | Macro-F1 | AUROC (95% CI) |
|---|---|---|---|
| Always "no edit" | 80.6 | 44.6 | 0.50 |
| Keyword rule | 47.1 | 45.0 | 0.56 |
| Stage-11 `final`, mapped repo → edit | 64.6 | 52.2 | 0.58 |
| Linear, prompt only | 80.6 | 44.6 | 0.69 (0.61–0.77) |
| Linear, prompt + previous reply + offered flag | 80.2 | 62.4 | **0.75 (0.67–0.82)** |

- Best student vs "always no": 15/16, p = 1.0.
- vs `final` mapped: 63/22, p = 9.8e-6.
- **It ranks well but does not beat "always no"** on accuracy. The val-chosen threshold covers 52.9% at 90.6% accuracy, but "always no" is 91.4% accurate on those same prompts.

## 5. The recipe

0. **Go/no-go: check the target before distilling.** On a sample of real traffic, measure how often the teacher's labels agree with what your system logged (for example, the agent edited files, or the user typed a command). If agreement is low (here 22%), redefine the target from what the system logs, or the spec, before buying any data.
1. **Write the label rules and ~2,400 seed examples.**
2. **Teacher paraphrases** (k = 6 per source, label kept). Guards: names kept, none added, no test duplicates.
3. **Teacher-written requests per label, labelled twice;** keep only those where both labels agree. Stop at ~1,500.
4. **Measure the teacher against the rules on val, per label.** Do not fix its boundary errors with prompts or rule text.
5. **Have a human label 30–90 items at those boundaries,** with varied names and contrast pairs.
6. **Teacher rewrites each human item 6 ways** (a different main verb each time), keeping the human label. 1–4 passes.
7. **Train the linear student;** choose weight decay on val.
8. **Freeze a template-disjoint test (sha256);** score each arm once; McNemar against the previous recipe.
9. **Label ~20 items for the weakest kind,** rewrite them and retrain; check on a new frozen test.

| Step | Teacher GPU | Human labels |
|---|---|---|
| 0. Go/no-go on real logs | ~12 min per 150 prompts × 5 samples (stage 12: 697 s) | 0 |
| 2. Paraphrases | 3,365 s (56 min) | 0 |
| 3. New requests (~1,500 enough) | ≈ 40 min (6,764 s for 4,250) | 0 |
| 4. Teacher vs rules on val | ~535 s | 0 |
| 5. Boundary labels | 0 | 30–90 (≈ 1 h per 90) |
| 6. Rewrites | 420–620 s per pass | 0 |
| 7. Student fit | 0 (CPU, 25–30 s) | 0 |
| 9. Top-up | 118 s | 20 |
| **As run (steps 1–9)** | **≈ 12,700 s ≈ 3.5 h** | **110 train + 280 test** |
| Lean version | ≈ 6,700 s ≈ 1.9 h | 30 train + a test set |

## Second task (stages 16–18, synthetic only)

A tool call with argument slots: 10 tools, required and optional slots, and 3 abstain reasons (`tool_lm/distill/t2_spec.py`). Step 0 could not run: there are no Agent P tool-call logs on this machine. Test: 400 items, frozen (sha256) before training, with new verbs, templates and slot values. Student chosen on val: linear classifier + slot tagger, 77.67 exact, against 23.33 for the 1.3 M Transformer and 22.00 for the 6.0 M Transformer (raw greedy).

| Arm (frozen test, 400) | Exact | Valid JSON | Tool acc | Arg exact (302) | Per-slot (505) | vs previous | Teacher GPU min |
|---|---|---|---|---|---|---|---|
| baseline | 32.50 | 100.0 | 51.50 | 34.11 | 50.10 | — | 0 |
| + 983 paraphrases + 357 new requests | 25.00 | 100.0 | 50.50 | 19.21 | 34.46 | 23/53, p = 0.00076 | 57.8 |
| + 30 rule-labelled boundary items | 25.50 | 100.0 | 51.50 | 18.21 | 33.86 | 7/5, p = 0.77 | 0 |
| + 151 rewrites | 24.00 | 100.0 | 48.75 | 18.87 | 32.28 | 6/12, p = 0.24 | 2.2 |
| teacher (Qwen3-8B, few-shot) | 87.25 | 100.0 | 91.00 | 94.04 | 97.82 | vs baseline 237/18 | 25.8 |

- Final arm vs baseline: 24/58, p = 0.00022.
- Teacher vs rules on val: 92.33; all 23 errors are abstain-boundary items.
- Student / teacher on test: 37% (task 1: 93%).

Details: `runs/distill_s16_task2/RESULTS.md`.

**Copying student (stage 17).** The student is a char+word BiLSTM that copies slot values (2.53 M params, chosen on val: 98.33). It uses the same arms, teacher data and frozen test.

| Arm (frozen test, 400) | Exact | Valid JSON | Tool acc | Arg exact | Per-slot | vs previous | vs stage-16 linear | CPU ms/request |
|---|---|---|---|---|---|---|---|---|
| baseline | 20.00 | 100.0 | 32.75 | 17.22 | 25.94 | — | 39/89, p = 1.2e-05 | 2.45 |
| + teacher data | 59.75 | 100.0 | 73.50 | 58.61 | 65.74 | 174/15, p = 1.7e-35 | 153/14, p = 1.0e-30 | 2.85 |
| + 30 boundary items | 59.25 | 100.0 | 65.50 | 59.27 | 65.15 | 38/40, p = 0.91 | 158/23, p = 5.8e-26 | 2.54 |
| + 151 rewrites (early-stopped at epoch 3) | 49.50 | 100.0 | 65.25 | 49.01 | 64.16 | 32/71, p = 0.00015 | 123/21, p = 9.6e-19 | 2.44 |

- Best arm / teacher: 59.75 / 87.25 = 68%.
- Final arm vs baseline: 149/31, p = 1.1e-19.
- Details: `runs/distill_s17_span/RESULTS.md`.

**Template-disjoint selection set (stage 18).** Same student, with early stopping on `val_hard`: 300 items, new verbs, templates and values, frozen with sha256. Each arm was run with 3 seeds; the frozen test was scored once per run.

| Arm (frozen test, 400) | Exact, mean ± sd [min–max] | Tool acc | Arg exact | Per-slot | Valid JSON | vs previous (pooled over 3 seeds) |
|---|---|---|---|---|---|---|
| baseline | 25.00 ± 1.41 [24.0–27.0] | 41.50 | 20.53 | 32.15 | 100.0 | — |
| + teacher data | 58.42 ± 7.57 [47.75–64.5] | 66.25 | 57.39 | 59.60 | 100.0 | 463/62, p = 7e-77 (each seed p ≤ 1.3e-15) |
| + 30 boundary items | 53.00 ± 3.61 [49.0–57.75] | 62.58 | 54.41 | 61.32 | 100.0 | 131/196, p = 0.00039 |
| + 151 rewrites | 56.67 ± 3.68 [52.25–61.25] | 67.00 | 55.41 | 61.06 | 100.0 | 160/116, p = 0.0095 |

- Correlation with test over 12 runs: val_hard r = 0.94, old val r = −0.43. On arm means: 0.995 vs −0.86.
- Best arm mean / teacher: 58.42 / 87.25 = 67%.
- Pooled p sums the discordant pairs over seeds that share the same test items. The 3 seeds score the same 400 items, so the pooled pairs are not independent and the pooled p is too small; use the per-seed p values.
- sd in this table and in stage 19 is the population sd (ddof = 0) of 3 seeds; the sample sd is 1.22x larger (baseline 1.73, + teacher data 9.27, + 30 boundary 4.42, + 151 rewrites 4.50). Stage 18/19 code now writes the sample sd.
- Details: `runs/distill_s18_valhard/RESULTS.md`.

**Task 2 budget curve (stage 19).** Same student and rules as stage 18; teacher items added as nested prefixes of one shuffled pool of 2670 (stage 16 pool + a new batch made the same way). 3 seeds per arm; frozen test scored once per run.

| n teacher | Exact, mean ± sd | % of teacher | vs previous n (per seed p) | Teacher GPU min (pro-rated) | Student CPU min/seed |
|---|---|---|---|---|---|
| 0 | 25.00 ± 1.41 | 28.7 | — | 0 | 1.6 |
| 170 | 43.17 ± 5.19 | 49.5 | 2.6e-5, 1.2e-12, 1.1e-14 | 8.5 | 1.3 |
| 335 | 49.67 ± 2.05 | 56.9 | 3.3e-5, 0.72, 0.0029 | 16.8 | 1.9 |
| 670 | 52.92 ± 1.94 | 60.7 | 0.0077, 0.30, 0.60 | 33.6 | 1.4 |
| 1340 | 53.33 ± 2.54 | 61.1 | 1.0, 0.45, 0.84 | 67.2 | 1.9 |
| 2670 | 59.75 ± 4.83 | 68.5 | 0.56, 0.045, 6.7e-10 | 133.9 | 2.3 |

- Gains per doubling: +18.2, +6.5, +3.3, +0.4, +6.4 points. The last step is significant for 2 of 3 seeds.
- Seed sd did not shrink with more data (4.83 at 2670).
- Same n = 1340, other subset (stage 18, stage 16 pool only): 58.42 ± 7.57.
- 335 items reach 83% of the 2,670-item score for 14% of the teacher cost.
- `val_hard` vs test over the 18 runs: r = 0.81 (arm means 0.93), weaker than stage 18's 0.94.
- Cost: 76.0 min new teacher GPU, 31.4 min student CPU for 18 runs. Plot: `docs/distill_t2_budget_curve.png`.
- Details: `runs/distill_s19_t2budget/RESULTS.md`.

**3-seed ensemble (stage 20).** The 18 stage 19 checkpoints reused; no teacher calls, no training. Method chosen on val_hard: majority vote over the 3 decoded JSON outputs (45.11) beat probability averaging (42.11). Frozen test scored once per arm.

| n teacher | Ensemble exact | Single mean / best | % of teacher | Latency single / ens. (ms, shared CPU) |
|---|---|---|---|---|
| 0 | 28.75 | 25.00 / 27.0 | 33.0 | 7.6 / 36.7 |
| 170 | 47.25 | 43.17 / 48.75 | 54.2 | 6.2 / 19.6 |
| 335 | 56.25 | 49.67 / 52.0 | 64.5 | 5.3 / 13.7 |
| 670 | 53.75 | 52.92 / 55.25 | 61.6 | 6.0 / 19.2 |
| 1340 | 58.50 | 53.33 / 55.25 | 67.0 | 5.5 / 14.3 |
| 2670 | 65.00 | 59.75 / 65.25 | 74.5 | 7.6 / 21.7 |

- Of 18 ensemble-vs-seed McNemar tests, 10 favour the ensemble at p < 0.05; none favour the seed.
- Ensemble @1340: 58.50, for 72.9 min (67.2 teacher GPU + 5.7 student CPU). Single @2670: 59.75 ± 4.83, for 136.2 min. Against the three 2670 seeds: p = 0.057 (ensemble better), 0.47, 0.008 (seed better).
- Cost of the ensemble: 2.6–4.8× latency and 3× parameters.
- Details: `runs/distill_s20_ensemble/RESULTS.md`.

**Extended teacher pool & fresh `test_v2` (stage 21, overnight).** Pool extended from 2,670 to 7,104 (+4,434 items over 7 rounds, 242.1 min teacher GPU). Evaluated on both the old frozen test and a fresh frozen `test_v2` (400 items, disjoint templates/verbs/slot values; teacher exact 87.25 old / 76.75 `test_v2`).

| n teacher | `test_v2` single | `test_v2` ens. | old test single | old test ens. |
|---|---|---|---|---|
| 2670 | 52.67 ± 2.36 | **58.25** | 59.75 ± 4.83 | 65.00 |
| 5340 | 50.58 ± 2.04 | 52.00 (p=0.0066 ↓) | **62.75 ± 1.24** | **66.75** |
| 7104 | 52.50 ± 6.86 | 55.50 | 61.75 ± 0.61 | **66.75** (p=1) |

- sd in this table and in the stage 22 table and follow-up below is the population sd (ddof = 0) of 3 seeds; the sample sd, recomputed from the per-seed values in `results/distill_s21_overnight/report.json`, is 1.22x larger (this table, `test_v2`: 2.89, 2.50, 8.40; old test: 5.91, 1.52, 0.75). Stage 21/22 code now writes the sample sd.
- Old test saturated at 66.75%; on `test_v2`, adding 4,434 teacher items did not beat `n=2670` and raised seed variance (`sd=6.86` at 7104).
- **Post-hoc diagnostic (why `test_v2` regressed):**
  - The new `s21` pool had nearly the same tool distribution as `s16+s19` (`abstain` 26.2% vs 27.8%).
  - **Over-abstention on unseen verbs:** predicted `abstain` on `test_v2` (gold 112) rose from 142 (`2670`) → 190 (`5340`) → 203 (`7104`).
  - **Underlying tool knowledge actually improved:** among false abstains (3-seed `avg_prob`), the top non-abstain tool was correct **66.7%** (36/54) at `2670`, **71.4%** (55/77) at `5340`, and **81.2%** (56/69) at `7104`. Scaling down `abstain:*` probabilities raised peak `tool%` from 80.00 (`2670`) to **85.00** (`7104`).
  - **Coupled BIO tag collapse:** suppressing `abstain` barely moved `exact%` (`non_ab_ex%`: +0.00 at `2670`, +0.35 at `5340`, +1.74 at `7104`). On `n=7104`, **48/51** failed rescued items emitted **all `"O"` tags (`SPANS: {}`)** — missing even obvious tokens like `thursday`, `1977`, `Zed`. In `tool_lm/distill/t2_span.py`, `abstain:*` items are not masked from the BIO `tag_loss`, teaching the shared encoder to output `"O"` on uncertain/abstain-like inputs.
  - **`val_hard` checkpoint selection mismatch:** at `n=5340` and `7104`, the highest-`val_hard` seeds gave the worst `test_v2` scores (`5340 s2`: `val_hard=56.33`, `test_v2=48.00`; `7104 s1`: `55.33`, `43.75`; `7104 s2`: `46.00`, `60.50`).
- Plot: `docs/distill_t2_budget_curve_ext.png`. Details: `runs/distill_s21_overnight/RESULTS.md`.

**Masking BIO `tag_loss` on `abstain:*` items (stage 22, `n=2670`).** Single-variable controlled test of `mask_abstain_tags=True` in `tool_lm/distill/t2_span.py` (same pool, seeds, config, and `val_hard` selection as stage 19/21; zero new teacher calls).

| Metric (`n=2670`) | Unmasked | Masked (`stage 22`) | Delta |
|---|---|---|---|
| `val_hard` (`vote` / `avg_prob`) | — | 47.67 / **49.00** | `avg_prob` preferred on `val_hard` |
| old test single mean ± sd | 59.75 ± 4.83 | **64.08 ± 2.66** | +4.33 |
| old test ensemble `vote` | 65.00 | **66.50** | +1.50 (`p=0.50`) |
| `test_v2` single mean ± sd | 52.67 ± 2.36 | **56.67 ± 2.54** | +4.00 |
| `test_v2` ensemble `vote` | 58.25 | 58.75 | +0.50 (`p=0.91`) |
| `test_v2` ensemble `avg_prob` (raw, `scale=1.0`) | 57.25 | **63.75** | **+6.50** (83.1% of teacher) |
| `test_v2` false-abstain top-2 exact recovery | 0 / 36 (0.0%) | **23 / 42 (54.8%)** | fixes `SPANS: {}` collapse |
| `test_v2` `non_ab_ex%` (if `abstain` suppressed) | 57.99 | **73.26** | +15.27 |

- **Follow-up at `n=7104` (masked, 3 seeds, 15m24s CPU):**
  - `val_hard`: `vote` 55.00 vs `avg_prob` **55.67** (`avg_prob` beat `vote` at both `n=2670` and `n=7104`).
  - old test: single mean 63.58 ± 0.42 (vs 61.75 ± 0.61 unmasked); `vote` **68.75** (vs 66.75 unmasked, `p=0.40`), `avg_prob` 68.50 (diagnostic `ab_scale=0.50`: 71.50).
  - `test_v2`: single mean 54.42 ± 3.68 (vs 52.50 ± 6.86 unmasked); `vote` 59.25 (vs 55.50 unmasked, `p=0.13`), `avg_prob` 59.50 (below masked `n=2670`'s **63.75**; `non_ab_ex%` at `ab_scale=0.0`: 65.28 vs 73.26 at `n=2670`).
  - False-abstain top-2 tool accuracy rose to **52/61 (85.2%)** on `test_v2` and **59/69 (85.5%)** on old test; exact span recovery on `test_v2` was 17/52 (32.7%) vs 5/56 (8.9%) unmasked.
  - Sample sd (n−1) for the stage 22 rows above, recomputed from `results/distill_s22_mask_tags/` (per-seed `preds/` for 2670, `report.json` for 7104): old test 3.26 (2670), 0.52 (7104); `test_v2` 3.11 (2670), 4.50 (7104).
- Likely reason `n=7104` masked trailed `n=2670` masked on `test_v2`: `val_hard` early-stopping stopped seeds 1 and 2 at **`ep=2` and `ep=4`** (vs `ep=17, 13, 12` at `n=2670`).
- Details: `runs/distill_s22_mask_tags/report.json`. Code: `tool_lm/distill/stage22_mask_tags.py`.

**Confirmation on a fresh `test_v3` (stage 23).** `test_v2` was scored many times in stages 21–22, so it is now a **dev set**. Arms, primary test and decision rules were fixed in `prereg.json` before `test_v3` existed. `test_v3`: 400 items, new verbs, templates, fillers and slot values; disjointness from train, val, old test, `val_hard`, `test_v2` and all 8,679 teacher inputs is asserted in code; frozen with sha256; each arm scored once. Stage 19/22 checkpoints reused: no training, no new teacher labels. Teacher on `test_v3`: 70.75 exact (20.3 GPU min).

| Arm (`test_v3`, 400) | Exact | Tool acc | Arg exact | Valid JSON | % of teacher | Primary vs this arm |
|---|---|---|---|---|---|---|
| teacher | 70.75 | 79.25 | 75.95 | 98.75 | 100.0 | 58/107, p = 0.00017 |
| **primary**: masked n=2670, 3-seed `avg_prob` | **58.50** | 68.00 | 63.23 | 100.0 | **82.7** | — |
| unmasked n=2670, 3-seed `avg_prob` | 52.50 | 71.00 | 53.95 | 100.0 | 74.2 | 47/23, p = 0.0056 |
| masked n=7104, 3-seed `avg_prob` | 56.25 | 69.00 | 60.48 | 100.0 | 79.5 | 45/36, p = 0.37 |
| masked n=2670, 3-seed `vote` | 53.75 | 62.25 | 55.33 | 100.0 | 76.0 | 27/8, p = 0.0019 |
| masked n=2670, single seeds 42 / 1 / 2 | 53.50 / 42.75 / 56.00 | 63.50 / 52.25 / 70.25 | 56.01 / 41.92 / 58.42 | 100.0 | 71.7 (mean) | 44/24, p = 0.021; 76/13, p = 5.4e-12; 32/22, p = 0.22 |

- **Primary claim holds:** masking gives +6.00 points over unmasked at n=2670 with `avg_prob` (95% paired bootstrap CI +2.00 to +10.00; McNemar above, alpha 0.05).
- Pre-registered RECIPE rule: `avg_prob` beat `vote` on the masked n=2670 checkpoints, so the ensemble rule is now `avg_prob`.
- Masked single-seed mean: 50.75, sample sd 7.04. Seed 1 alone is 42.75; the ensemble removes most of that seed risk.
- n=7104 is not better than n=2670 (p = 0.37), as on `test_v2`.
- Unmasked keeps higher tool accuracy (71.00 vs 68.00) but loses on argument exact (53.95 vs 63.23): the gain is in the copied spans.
- Primary / teacher on `test_v3`: 82.7%, close to the stage-22 `test_v2` estimate (83.1%).
- Only the primary test was confirmatory; no correction across the other comparisons.
- Details: `runs/distill_s23_confirm/RESULTS.md`, `report.json`, `prereg.json`. Code: `tool_lm/distill/stage23.py`.

**Human-written requests (stage 24, MASSIVE en-US).** 400 crowd-written utterances (MASSIVE 1.1, CC BY 4.0), frozen with sha256; gold labels are rule proxies over MASSIVE's own intent and slot annotations (100 create_event, 100 set_reminder, 50 + 50 missing_argument, 100 out_of_scope). Existing checkpoints, no training; each predictor scored once. Primary metric: label accuracy (tool or abstain reason).

| Predictor (MASSIVE, 400) | Label acc | create_event | set_reminder | missing (cal. / vol.) | out_of_scope |
|---|---|---|---|---|---|
| baseline (n=0, 3-seed `avg_prob`) | 58.00 | 51.0 | 72.0 | 76.0 / 76.0 | 33.0 |
| primary (masked n=2670, 3-seed `avg_prob`) | 47.75 | 27.0 | 33.0 | 76.0 / 86.0 | 50.0 |
| teacher | 63.25 | 65.0 | 82.0 | 20.0 / 10.0 | 91.0 |

- **Teacher data hurts on human text:** primary vs baseline 43/84, p = 0.00035 (pre-registered KILL).
- Cause: on the 200 tool items primary abstains 130 times, baseline 49 times.
- The teacher is weak at missing_argument (20% and 10%).
- Details: `runs/distill_s24_massive/RESULTS.md`. Code: `tool_lm/distill/stage24.py`.

**Label-free fix for over-abstention (stage 25, MASSIVE en-US).** `prereg.json` was written before any split existed. en-US MASSIVE has only 84 unused tool items after stage 24 (with one pre-registered rule extension: a date slot with exactly one day word, e.g. "next sunday"). So `massive_dev` (212) and `massive_test2` (213) each hold half of every unused in-scope item, plus 25% out_of_scope: 28 create_event, 14 set_reminder, 73 + 45 missing_argument, 53 out_of_scope. `massive_test2` was frozen with sha256 and each arm scored once. Arms: A = stage 24 primary with the abstain probability scaled by `ab_scale` (chosen on dev); B = retrained on n=2670 + 1,323 teacher-labelled MASSIVE inputs (1,500-input unlabeled pool, verbatim-span filter); C = B + `ab_scale`. Baseline got its own dev-chosen `ab_scale`.

| Predictor (`massive_test2`, 213) | ab_scale | Label acc | Macro | Abstain rate | create_event | set_reminder | missing (cal. / vol.) | out_of_scope |
|---|---|---|---|---|---|---|---|---|
| baseline (stage 24, unchanged) | 1.0 | 60.56 | 60.84 | 61.97 | 64.29 | 71.43 | 78.08 / 48.89 | 41.51 |
| baseline_dev | 0.75 | 59.15 | 59.64 | 60.56 | 64.29 | 71.43 | 78.08 / 46.67 | 37.74 |
| **A** (chosen on dev) = stage 24 primary | 1.0 | 60.56 | 53.91 | 80.75 | 39.29 | 28.57 | 65.75 / 75.56 | 60.38 |
| B = C | 1.0 | 58.22 | 61.59 | 82.16 | 42.86 | 78.57 | 35.62 / 62.22 | 88.68 |
| teacher | — | 49.30 | 60.88 | 54.93 | 75.0 | 100 | 15.07 / 20.0 | 94.34 |

- **Primary test: not significant.** A vs baseline_dev: 33/30, p = 0.8; +1.41 points, 95% CI −5.63 to +8.92.
- On dev, every `ab_scale` < 1 lost more on missing_argument than it gained on tool items, so dev chose 1.0 for A and C. A is the unchanged stage 24 primary.
- B learned the teacher's labels: out_of_scope up (88.68), missing_calendar down (35.62), because the teacher rarely says missing_argument. B vs baseline_dev: 45/47, p = 0.92.
- Teacher vs A: 45/69, p = 0.031 (A better at label level; the teacher fails missing_argument).
- Cost: 38.4 min teacher GPU (pool) + 5.2 min (test2 scoring); 6.9 min student CPU (B, 3 seeds); A costs nothing.
- Diagnostic only (test_v3 already used): A on `test_v3` is unchanged (58.50 exact).
- Tool items are only 20% of `massive_test2` (data limit, vs 50% in stage 24), so it has little power on the over-abstention itself.
- Details: `runs/distill_s25_realtext/RESULTS.md`, `report.json`, `prereg.json`. Code: `tool_lm/distill/stage25.py`.

**Fine-tuned pretrained LM vs from-scratch student (stage 26, CLINC150).** Same training rows, different starting point: Qwen2.5-0.5B-Instruct-4bit + LoRA (rank 16, 2 epochs) against the from-scratch students of stages 19 and 22. Test: 386 human-written requests (CLINC150, CC BY 3.0), frozen with sha256; gold labels are rule proxies over CLINC intents (181 tool, 105 missing_argument, 100 out_of_scope). `prereg.json` was written before the test existed; each predictor scored once on raw greedy output. Primary metric: label accuracy (tool or abstain reason). The first LoRA config failed a smoke run (unstable loss, no valid JSON); scale, clipping and epochs were then set on `val_hard` only, before the test existed.

| Predictor (CLINC150, 386) | Label acc | Tool items (181) | missing_argument (105) | out_of_scope (100) | Refused tool items |
|---|---|---|---|---|---|
| **ft_teacher, seed 42** (primary; rule + n=2670 teacher rows) | 90.16 | 93.37 | 86.67 | 88.0 | 12 |
| ft_teacher, seed 2 | 84.72 | 90.06 | 84.76 | 75.0 | 17 |
| ft_teacher, seed 1 | 78.24 | 87.29 | 90.48 | 49.0 | 18 |
| ft_base, seed 42 (rule rows only) | 67.88 | 88.95 | 76.19 | 21.0 | 4 |
| scratch_teacher (masked n=2670, 3-seed `avg_prob`) | 74.61 | 75.69 | 90.48 | 56.0 | 44 |
| scratch_base (n=0, 3-seed `avg_prob`) | 68.13 | 80.66 | 88.57 | 24.0 | 27 |
| 0.5B with few-shot prompt, no training | 51.04 | 88.40 | 5.71 | 31.0 | 1 |
| teacher (Qwen3-8B-4bit) | 80.57 | 97.24 | 36.19 | 97.0 | 0 |

- **Pre-registered GO:** ft_teacher seed 42 (one model) beats both 3-model ensembles: vs scratch_teacher 66/6, p = 7.3e-14, +15.55 points; vs scratch_base 96/11, p = 4.3e-18, +22.03 points.
- **The size of the win depends on the seed.** Seed 42 is the best of three (mean 84.37, sample sd 5.97). Post hoc vs scratch_teacher: seed 2 58/19, p = 9.8e-06; seed 1 44/30, p = 0.13 (not significant).
- The seeds differ mostly on out_of_scope (49 to 88). `val_hard` did not show it: seeds 42 and 1 both scored 80.0 there.
- On tool items all three seeds beat scratch_teacher (post hoc): 33/1, p = 4.1e-09; 31/5, p = 1.3e-05; 25/4, p = 0.0001.
- Teacher data helps the pretrained student: ft_teacher vs ft_base at seed 42 90/4, p = 3.2e-22; 3-seed means 84.37 vs 67.36. Most of the gain is on out_of_scope.
- ft_teacher scores above the teacher (55/18, p = 1.7e-05), but the gold rules follow the same missing_argument convention as the training rows and the teacher does not, so this does not show a better model.
- Cost: 276 MB base model + 34 MB adapter vs about 30 MB for a 3-model scratch ensemble; 16–19 min per ft_teacher seed on an M1 16 GB; 267–657 ms per request vs about 11 ms (the latency of identical-size models varied 2.5x, so read it as an order of magnitude).
- Limits: argument values are not scored (CLINC has no labels for them). Many CLINC requests paraphrase a few seed phrases, so the p-values are optimistic: the 386 items form 196 near-duplicate clusters, and a cluster bootstrap gives 95% CI +9.6 to +22.0 for seed 42 vs scratch_teacher, −3.4 to +10.2 for seed 1. The rules drop requests they cannot label. One pretrained model, one LoRA config.
- Details: `runs/distill_s26_pretrained/RESULTS.md`, `report.json`, `prereg.json`, `posthoc.txt`. Code: `tool_lm/distill/stage26.py`.

**Removing the lucky seed (stage 27, CLINC150).** Stage 26 showed that the LoRA student's score depends on the seed, and that `val_hard` cannot see it. Two fixes, pre-registered before the new test existed: (Q1) pick the seed on a human-text dev set; (Q2) majority-vote three seeds. Dev: 300 CLINC requests not in the stage 26 test (150 non-OOS, which are near-duplicates of stage 26 test items, plus 150 out_of_scope from fresh clusters). Test v2: 400 fresh requests, cluster-disjoint from the stage 26 test and from dev (same kind, token Jaccard ≥ 0.5, single link), frozen with sha256 and scored once. Same rule-proxy labels; nothing hand-labelled. CLINC has few non-OOS requests left, so the test is 366 out_of_scope + 24 missing_argument + 10 tool. Seeds 3 and 4 were trained with the stage 26 config, giving 5 seeds. On dev, `avg_prob` decoding and vote tied (87.67), so vote was used, as pre-registered.

| Predictor (test v2, 400) | Label acc | out_of_scope (366) | Non-OOS (34) | Dev acc | val_hard exact |
|---|---|---|---|---|---|
| **seed 42** (dev pick, Q1) | 86.25 | 85.25 | 97.06 | 89.33 | 80.00 |
| seed 2 (val_hard pick) | 79.25 | 77.32 | 100 | 87.33 | 84.67 |
| seed 4 | 75.25 | 73.77 | 91.18 | 82.33 | 69.33 |
| seed 1 | 56.50 | 52.73 | 97.06 | 77.33 | 80.00 |
| seed 3 | 49.75 | 45.90 | 91.18 | 74.67 | 78.67 |
| **vote of seeds 42, 1, 2** (Q2) | 80.50 | 78.69 | 100 | 87.67 | – |
| worst of the 10 three-seed votes (1, 3, 4) | 63.50 | 60.93 | 91.18 | – | – |
| scratch_teacher (3-seed `avg_prob`) | 61.00 | 58.20 | 91.18 | 77.67 | – |
| scratch_base | 33.50 | 29.51 | 76.47 | 64.67 | – |

- **Q1 GO:** the dev-picked seed beats scratch_teacher: 118/17, p = 8.6e-20, +25.25 points, cluster-bootstrap 95% CI +20.2 to +30.5. Dev ranks the 5 seeds exactly as the test does (Spearman 1.0; `val_hard` 0.46), so the dev pick is also the best test seed. Post hoc, the out_of_scope half of dev alone (no stage 26 near-duplicates) gives the same ranking.
- **Q2 GO:** the vote of seeds 42, 1, 2 beats scratch_teacher (102/24, p = 1.2e-12, +19.5, CI +14.4 to +24.8), and all 10 three-of-five votes score above it. The worst one is only 2.5 points above (63.50 vs 61.00, not tested).
- The vote narrows the spread (label acc sd 15.6 → 6.5, minimum 49.75 → 63.50) but is below the dev-picked single seed (4/27, p = 3.4e-05) and costs 3 models per request. The better fix is to pick the seed on dev.
- The seed problem is real and larger here: on test v2 the 5 seeds range from 49.75 to 86.25, and seed 3 is below scratch_teacher (50/95, p = 0.00023). Almost all of the spread is out_of_scope; non-OOS stays at 91–100.
- Cost: 5 seeds × 16–23 min of training (18.7 mean) on an M1 16 GB; 34 MB per adapter on a 276 MB base model; about 250–275 ms per request for one LoRA model vs about 6.5 ms for the scratch ensemble.
- Limits: the test is 92% out_of_scope, so tool-call accuracy is barely measured (10 tool items, 6 of 11 kinds absent). Dev non-OOS items are near-duplicates of the stage 26 test. Rule-proxy gold, label level only, one base model and one LoRA config. A choice among 5 seeds on 300 dev items is one draw; the perfect rank correlation may not hold for other seeds.
- Details: `runs/distill_s27_seeds/RESULTS.md`, `report.json`, `prereg.json`, `choice.json`, `posthoc.txt`. Code: `tool_lm/distill/stage27.py`.

## 6. Limitations

- **Simulated annotator.** All "human" labels and synthetic tests were written by Claude Code from the generator's rules. Real annotators disagree and cost more.
- **Tests written by the same process as the training labels.** Shared blind spots would not show. The synthetic levels (75–89%) are not production estimates; only the paired differences are evidence.
- **Small real log:** 1,403 prompts over about three weeks. Only 19% of the stage-14 test prompts are edits (51 of 263), and only 29 test items have outcome labels in stage 13.
- **Truncation:** RAT logs only the first 200 characters of a prompt. Longer prompts were dropped in stage 12; 21 were recovered in full in stage 13, and only 5 of them fall in its test.
- **Proxy outcomes:** "no diff" does not mean "no edit was needed". The diff-size tiers are a heuristic fixed in stage 12.
- **One teacher** (Qwen3-8B-4bit), **one task** (RAT routing), **one student family** at the end (linear n-gram). No correction for multiple comparisons across arms. Held-out v2 was scored many times; held-out v3 (80 items) is the clean test.

## 7. Future work

- **Use the ranking score with a cost threshold.** A first check (stage 15, after this report's stages; thresholds from val, second use of the test): at about 75% recall of edits, the context score flags 47.1% of prompts at 30.7% precision, against 73.0% at 20.3% for the mapped `final` student (precision difference +10.3 points, 95% CI +5.6 to +15.8). That makes it useful as a cheap pre-filter, not a router.
- **More logs and more outcome signals:** a turn that finished without tools (local), a refusal (unsupported), and RAT's real commands outside the spec (`/archive`, `/reload`, `/agent`, `/exit`).
- **A second task,** to test whether the recipe and the step-0 diagnostic carry over beyond routing.
