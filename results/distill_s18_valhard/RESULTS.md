# Stage 18: a template-disjoint selection set (val_hard), 4 arms × 3 seeds (task 2, synthetic only)

**Answers.**
1. **The stage-17 rewrites drop disappears.** With selection on val_hard, the rewrites arm averages 56.67 against 53.00 for the boundary arm (pooled 160/116, p = 0.0095). The stage-17 drop (49.50) came from early stopping on a saturated val.
2. **Teacher data helps robustly:** 25.00 → 58.42 mean exact. In every seed, p ≤ 1.3e-15.
3. **The 30 boundary items do not help:** 58.42 → 53.00 (pooled 131/196, p = 0.00039). One of three seeds drives most of this.
4. **val_hard tracks the test; the old val does not.**
   - Over the 12 arm×seed runs, val_hard correlates with test at Pearson r = 0.94 (Spearman 0.87). The old val gives r = −0.43.
   - On arm means: 0.995 for val_hard against −0.86 for the old val.
5. **Best arm mean / teacher:** 58.42 / 87.25 = 67%. The best single run (a1, seed 2) reaches 64.50.

Synthetic only: there are no real Agent P tool-call logs on this machine, so step 0 could not run. No new teacher calls; the arms reuse the stage-16 data.

## val_hard

`t2_spec.generate_val_hard()` builds 300 items with the same generator logic as the test, but every part is its own:
- verbs and templates;
- missing, ambiguous and out-of-scope templates;
- optional-slot fragments and filler words (e.g. "pop open", "trawl for", "slot … into my calendar", "crank the speakers");
- slot-value pools: new files and extensions, folders, titles, apps, times, units, minutes 100–180, values with one decimal over 100.

Disjointness and freezing:
- No template string or slot value is shared with train, val or test (checked in `tests/test_t2.py`).
- Leading words shared with the test: only `on` and `tomorrow`, from bare-day ambiguous items, as in the test itself.
- Exact duplicates of all splits, boundary items and teacher data were excluded.
- Frozen before training: sha256 `2e6f0f1289b3741f3a5350ef00d3e0ca2a009a5501c7217d48256084acc9960c` (`val_hard_manifest.json`).
- `generate()` output is unchanged: train and the frozen test were regenerated and compared byte for byte. Test sha256 `d81a6eac…02a35` was checked before every run.

## Rules fixed before training

- Student: stage-17 `SpanBiLSTM` (hid 256, word dropout 0.25, 2.53–2.58 M params, from scratch).
- Max 40 epochs, patience 6. Checkpoint = best val_hard exact, earliest epoch on ties.
- Seeds 42, 1, 2. val_hard is used only for this selection; the old val is only recorded.
- Git HEAD `20973342`, with stage 16–18 code uncommitted (`stage18.py`; the val_hard section of `t2_spec.py`).
- Commands: `python -m tool_lm.distill.stage18 freeze`, `run`, `report`.
- Outputs: `report.json`, `arms/<arm>_s<seed>/{result.json,test_preds.jsonl,best.pt}`.

## Results (frozen test, n = 400, scored once per arm×seed)

Mean ± sd (population, n = 3 seeds), then [min–max]:

| Arm | Train rows | Exact | Tool acc | Arg exact (302) | Per-slot (505) | Valid JSON | Valid schema | Best epochs |
|---|---|---|---|---|---|---|---|---|
| a0 baseline | 2,400 | 25.00 ± 1.41 [24.0–27.0] | 41.50 ± 3.43 | 20.53 ± 1.64 | 32.15 ± 3.48 | 100.0 | 74.25 | 4, 6, 3 |
| a1 + teacher 1,340 | 3,740 | **58.42 ± 7.57** [47.75–64.5] | 66.25 ± 5.83 | 57.39 ± 8.17 | 59.60 ± 7.25 | 100.0 | 93.42 | 8, 14, 21 |
| a2 + 30 boundary | 3,770 | 53.00 ± 3.61 [49.0–57.75] | 62.58 ± 4.71 | 54.41 ± 3.69 | 61.32 ± 5.31 | 100.0 | 91.08 | 11, 4, 6 |
| a3 + 151 rewrites | 3,921 | 56.67 ± 3.68 [52.25–61.25] | 67.00 ± 3.37 | 55.41 ± 3.31 | 61.06 ± 4.86 | 100.0 | 90.50 | 10, 8, 15 |
| *teacher (stage 16)* | — | *87.25* | *91.00* | *94.04* | *97.82* | *100.0* | *99.50* | |

Per-seed exact (seeds 42 / 1 / 2): a0 24.0 / 27.0 / 24.0; a1 47.75 / 63.0 / 64.5; a2 52.25 / 49.0 / 57.75; a3 61.25 / 52.25 / 56.5.

### McNemar on exact match (fixed / broken, p)

| Comparison | Seed 42 | Seed 1 | Seed 2 | Pooled |
|---|---|---|---|---|
| a1 vs a0 | 122/27, 1.3e-15 | 165/21, 6.5e-29 | 176/14, 7.8e-37 | 463/62, 7e-77 |
| a2 vs a1 | 56/38, 0.079 | 24/80, 3.2e-08 | 51/78, 0.022 | 131/196, 0.00039 |
| a3 vs a2 | 61/25, 0.00013 | 52/39, 0.21 | 47/52, 0.69 | 160/116, 0.0095 |
| a3 vs a0 | 159/10, 1.1e-35 | 129/28, 1.1e-16 | 148/18, 1.3e-26 | 436/56, 5.5e-74 |
| vs stage-16 linear, same arm: a0 | 45/79, 0.0029 | 50/72, 0.057 | 41/75, 0.002 | |
| a1 | 113/22, 6.1e-16 | 165/13, 1e-34 | 171/13, 2.5e-36 | |
| a2 | 129/22, 1.3e-19 | 115/21, 6.8e-17 | 143/14, 4.2e-28 | |
| a3 | 162/13, 6.7e-34 | 120/7, 1.1e-27 | 138/8, 1e-31 | |

- "Pooled" sums the discordant pairs over seeds and runs one exact binomial test. The three seeds share the same 400 test items, so they are not independent, and the pooled p overstates the evidence. Read it as a summary; the per-seed columns are the primary result.
- Seed 42 against stage 17 (same seed, selection on the old val): a0 30/14 (p = 0.023), a1 23/71 (p = 7.3e-07), a2 16/44 (p = 0.00039), a3 72/25 (p = 1.9e-06).

### Does the selection set track the test?

| | Pearson | Spearman |
|---|---|---|
| val_hard vs test, 12 arm×seed runs | **0.94** | **0.87** |
| old val vs test, 12 runs | −0.43 | −0.38 |
| val_hard vs test, 4 arm means | 0.995 | |
| old val vs test, 4 arm means | −0.86 | |

- Arm order on test: a1 > a3 > a2 > a0. On val_hard: a1 > a2 > a3 > a0 (a2 and a3 differ by 0.11 on val_hard means).
- val_hard exact per arm (mean): 29.33, 43.67, 41.89, 41.78. Old val: 96.11, 94.22, 95.34, 95.11.

**Recipe practice: yes.** The selection set must be template-disjoint, like the test. A selection set from the training templates saturates (94–97) and ranks the arms backwards here.

## Caveats

- **Seed spread is large for a1** (sd 7.57; seed 42 at 47.75 is below every a3 seed). Three seeds are few.
- **Pooled p-values treat seeds as independent;** they are not (same test items).
- **The architecture and hyperparameters were picked on the old val** in stage 17. Only epoch selection moved to val_hard.
- **Synthetic only:** the generator, val_hard and test come from one author and one set of rules. The levels are not production estimates.
- No correction for multiple comparisons.
