# Stage 11: is amplification robust, how many human labels does it need, and a last clean check

Three questions:
1. Does the stage-10 result (teacher rewrites of 90 human-labelled items, +8.5 over the 90 alone) hold up across teacher seeds and prompt wordings?
2. How many human labels does the recipe need?
3. Does a targeted top-up fix the weakest kind? Checked once on a new frozen test.

**Labels:** every human label here (boundary set, top-up, held-out v3) was written by Claude Code from the data generator's rules. It **stands in for a human annotator**. The teacher only rewrites; it never labels.

**Test status:** held-out v2 (stages 9–10) has now been scored many times (stages 9, 10, and about 35 arms here). In this stage it is a **fixed paired yardstick for choices, not a fresh test**. Held-out v3 was frozen before anything touched it and scored once per arm.

## 1. Replication: 4 teacher rewrite runs

Each run rewrites the same 90 boundary items 6 ways (`stage10_para.py`, temp 0.8, batch 8). Arm = base + 90 + that run's rewrites. Each arm is paired against hand90 (base + 90, no rewrites).

| Rewrite run | Kept | Teacher GPU s | Held-out v2 (200) | Strict-131 | Boundary (160) | Regression (40) | Held-out v1 (120) | McNemar v2 vs hand90 |
|---|---|---|---|---|---|---|---|---|
| hand90 (no rewrites) | 0 | 0 | 74.00 | 70.99 | 71.88 | 82.50 | 82.50 | — |
| verb prompt, seed 42 (stage 10) | 533 | 622 | 82.50 | 83.21 | 83.12 | 80.00 | 85.00 | 20/3, p=0.00049 |
| verb prompt, seed 7 | 535 | 420 | 82.50 | 82.44 | 83.12 | 80.00 | 84.17 | 19/2, p=0.00022 |
| verb prompt, seed 13 | 532 | 419 | 83.00 | 83.97 | 83.75 | 80.00 | 85.00 | 20/2, p=0.00012 |
| "users" prompt, seed 42 | 521 | 470 | 81.00 | 80.92 | 81.25 | 80.00 | 84.17 | 16/2, p=0.0013 |
| **mean of 4 (min–max)** | | | **82.25 (81.0–83.0)** | **82.63 (80.9–84.0)** | 82.81 | 80.00 | 84.59 | all p ≤ 0.0013 |
| pooled, all 4 runs (exploratory) | 2,121 | 1,931 | 85.50 | 87.79 | 87.50 | 77.50 | 85.00 | 27/4, p=3.4e-5 |

- "users" prompt = the stage-1 prompt plus: *"Imagine 6 different developers typing it: change the main verb and the sentence shape every time."*
- The runs really differ. Exact rewrite overlap with seed 42: seed 7 shares 121, seed 13 shares 145, the "users" run 28.
- Strict-131 = the stage-10 subset (held-out-v2 boundary items whose leading verb no seed-42 rewrite starts with). Union-strict (128 items; no rewrite of any run starts with that verb): mean 83.01 vs hand90 71.09.
- Strict McNemar vs hand90: 18/2, 16/1, 18/1, 14/1 (p ≤ 0.001 each).
- Every run loses the same 1 regression item (40 items; vs hand90 0/1, p=1). The pooled arm loses 2 (77.5; 0/2, p=0.5).
- Held-out v1 gains are small and not significant (3–4 fixed / 1 broken).

**Verdict 1: robust.** The +8 points do not depend on the seed or the wording: 81.0–83.0 across 4 runs, every run p ≤ 0.0013 on all 200 items and on the strict subset. The second wording is 1.5 points lower but still clearly helps. Pooling the runs adds about 3 more points, at a cost of 1 more regression item.

## 2. Label-budget curve (no new teacher calls)

k human items from the 90-item boundary set. 3 draws, stratified by kind and nested (k takes a prefix of one proportional order per draw). k=90 is the whole set, so 1 draw. plain = base + k items. amp = base + k items + the stage-10 rewrites of those same items.

![budget curve](budget_curve.png)

| k human labels | plain v2, mean (min–max) | amp v2, mean (min–max) | amp strict-131, mean | amp regression, mean | amp draws vs plain hand90 (fixed/broken) |
|---|---|---|---|---|---|
| 0 | 66.50 | — | 61.83 | 82.50 | — |
| 15 | 67.67 (67.0–68.5) | 70.50 (67.5–73.0) | 66.16 | 82.50 | 3/9 · 3/5 · 0/13 |
| 30 | 68.67 (67.5–70.0) | **73.83 (73.0–75.5)** | 70.99 | 81.67 | 5/7 · 6/3 · 5/7 (p ≥ 0.51) |
| 45 | 70.00 (68.5–72.0) | 75.33 (74.0–76.5) | 73.29 | 81.67 | 8/5 · 9/4 · 6/6 |
| 60 | 71.50 (70.5–73.0) | **78.83 (77.0–80.0)** | 77.86 | 81.67 | 13/2 p=0.007 · 9/3 p=0.15 · 12/0 p=0.0005 |
| 90 | 74.00 | 82.50 | 83.21 | 80.00 | 20/3, p=0.00049 |

- **30 amplified labels ≈ 90 plain labels**: 73.83 vs 74.00. No draw differs from plain hand90 (p ≥ 0.51), and strict-131 is the same (70.99 vs 70.99).
- 60 amplified labels beat 90 plain ones: +4.8 points, significant in 2 of 3 draws.
- At every k, amplification adds 2.8–8.5 points. The gap widens with k: +2.8 at 15, +5.2 at 30, +7.3 at 60, +8.5 at 90.
- At k=15 the result depends on the draw: one draw gained nothing (67.5 = plain 67.0 + 0.5). With 1 routine-on-file source and 5 routine-on-module sources, a draw can miss whole phrasings.
- The plain curve has not flattened at 90, and the amp curve has not either: more labels would still help.
- Amplification costs about 1 regression item out of 40 from k=30 on (82.5 → 81.7 → 80.0). That is not significant, but it shows in every arm.

**Verdict 2:** with teacher rewrites, a company needs about **one third of the human labels** (30 instead of 90) for the same accuracy, or gets +8.5 points from the same 90.

## 3. Targeted top-up and the held-out v3 one-shot check

- **Top-up** (`heldout3.py` → `topup.jsonl`): 20 new rule-labelled routine-on-named-file items with 20 new leading verbs and 10 new file names, e.g. "endow svc/kiosk.py with a --quiet flag", "steady the flaky unit test in jobs/tide_sync.py". The teacher wrote 119 rewrites of them (118 s GPU, `topup_para/`).
- **Held-out v3** (`test_boundary_heldout3.frozen.jsonl`): 80 items. 64 boundary: routine-module 16, routine-file 16, complex 10, cheap 8, missing 7, ambiguous 7. 16 regression: local 4, commands 8, unsupported 2, cloud 2. One fill per template.
  - sha256 `fa7ef30e2b726d54…`, frozen 2026-12-25 19:12 UTC, **before** the top-up was amplified and before any v3 scoring.
  - Asserted (`heldout3_check.json`): its 57 boundary leading verbs are never a first word of the boundary set, fresh test, held-out v1/v2 or any rewrite run; top-up verbs are disjoint from them too.
  - Asserted: its names occur in no earlier corpus, in the top-up, or in any rewrite; no exact duplicates.
  - After scoring: the rewrites happened to produce only 1 of v3's 57 verbs ("lengthen"). Strict = 63 items, same results as the full boundary part.
- **Final arm, fixed before v3 scoring** (`config.json → final`): base + 90 + 20 top-up + the pooled rewrites of all 4 runs + the top-up rewrites. The pooled rewrites were chosen on held-out v2.

| Arm | Human labels | Added rows | v2 (200) | v2 routine-file (24) | **v3 (80)** | v3 boundary (64) | v3 regression (16) | v3 routine-file (16) | v3 routine-module (16) |
|---|---|---|---|---|---|---|---|---|---|
| a0 | 0 | 0 | 66.50 | 11 | 72.50 | 67.19 | 93.75 | 9 | 7 |
| hand90 | 90 | 90 | 74.00 | 13 | 75.00 | 70.31 | 93.75 | 10 | 7 |
| hand90_para (stage-10 recipe) | 90 | 623 | 82.50 | 15 | 83.75 | 81.25 | 93.75 | 12 | 12 |
| **final** | 110 | 2,350 | **89.00** | **22** | **87.50** | **85.94** | 93.75 | **15** | **13** |

McNemar on v3 (fixed / broken, p):

| Comparison | v3 (80) | v3 routine-file (16) |
|---|---|---|
| **final vs hand90 (primary)** | **12 / 2, p = 0.013** | 5 / 0, p = 0.063 |
| final vs hand90_para | 5 / 2, p = 0.45 | 3 / 0, p = 0.25 |
| hand90_para vs hand90 | 7 / 0, p = 0.016 | 2 / 0, p = 0.5 |
| hand90 vs a0 | 3 / 1, p = 0.63 | 1 / 0, p = 1 |
| final vs a0 | 15 / 3, p = 0.0075 | 6 / 0, p = 0.031 |

On v2 (choice set): final vs hand90_para = 15/2, p = 0.0023; routine-file 15 → 22 / 24.

- **The amplified recipe holds on a test nobody had seen.** hand90_para beats hand90 on v3 (+8.75, 7/0, p = 0.016), the same size as on v2 (+8.5).
- The full final recipe beats plain human labels on v3: 75.0 → 87.5, p = 0.013 (primary).
- The top-up's own part is a trend. Routine-file 12 → 15 / 16 on v3 (3/0) and 15 → 22 / 24 on v2. Final vs hand90_para overall on v3: 5/2, p = 0.45. n = 80 is too small to prove that step alone.
- Regression part: 93.75 in every arm on v3 (16 items). The pooled arm's v2 regression loss (80.0 → 77.5) did not show here.
- Plain hand90 barely helps on v3 (+2.5, p = 0.63), as on held-out v1 (stage 8, p = 0.125). Plain human labels alone are the weak part.
- What is still wrong (final, 10 errors on v3):
  - routine-module 3: "memoize…" → complex, "throttle…" → missing, "shore up…" → ambiguous
  - cheap 2 → routine: "normalize the quote style in …", "glance at …"
  - one each: routine-file → cheap, complex → local, missing → routine, ambiguous → routine, /cost → /quota

**Verdict 3:** the amplified recipe holds on a fresh frozen test (+8.75 from rewrites alone, p = 0.016; full recipe +12.5 over plain labels, p = 0.013). The targeted top-up fixes the named-file kind on both tests (v2 15 → 22 / 24, v3 12 → 15 / 16), but its separate gain is not significant at n = 80.

## Student size and speed (final arm)

2,484,250 parameters (linear n-gram, CPU). 0.10 ms per request, measured one at a time over 280 requests after warm-up. Fit 29 s CPU. Every output is one of the 38 decisions, so the JSON is always valid by construction: it is a classifier, not free generation.

## Reproduce

```bash
.venv/bin/python -m tool_lm.distill.stage10_para --out runs/distill_s11_replicate/para_verb_s7/hand_para.jsonl --prompt verb --seed 7      # GPU ~7 min
.venv/bin/python -m tool_lm.distill.stage10_para --out runs/distill_s11_replicate/para_verb_s13/hand_para.jsonl --prompt verb --seed 13    # GPU ~7 min
.venv/bin/python -m tool_lm.distill.stage10_para --out runs/distill_s11_replicate/para_users_s42/hand_para.jsonl --prompt users --seed 42  # GPU ~8 min
.venv/bin/python -m tool_lm.distill.stage11 replicate
.venv/bin/python -m tool_lm.distill.stage11 budget
.venv/bin/python -m tool_lm.distill.heldout3 --out-dir runs/distill_s11_replicate   # already frozen; refuses to overwrite
.venv/bin/python -m tool_lm.distill.stage10_para --out runs/distill_s11_replicate/topup_para/hand_para.jsonl --src runs/distill_s11_replicate/topup.jsonl \
  --extra-files "<TOPUP_FILES + v3 FILES>" --extra-modules "<v3 MODULES>" --also-held runs/distill_s11_replicate/test_boundary_heldout3.frozen.jsonl   # GPU ~2 min
.venv/bin/python -m tool_lm.distill.stage11 final --rewrites pooled4
```

Files:
- `config.json`: written before scoring; the `final` block was added before v3 scoring.
- `git_hash.txt`: HEAD + dirty files at the start of the run.
- `stage11_replicate.json`, `stage11_budget.json`, `stage11_final.json`: per-item correctness, errors, McNemar, by kind.
- `budget_curve.png`, the `*.log` files.
- `para_*/` and `topup_para/`: rewrites, rejects, progress and stats per teacher run.
- `topup.jsonl`, `test_boundary_heldout3.frozen.jsonl` (+ `.sha256`, `heldout3_frozen_at.txt`, `heldout3_check.json`).
