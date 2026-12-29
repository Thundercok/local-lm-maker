# Stage 16: does the recipe carry over to a second task? (synthetic only)

**Verdict: no.** On a tool-calling task with argument slots, the teacher-data steps of the recipe made the student worse on the frozen test: exact match 32.50 → 25.00 (23 fixed, 53 broken, p = 0.00076). The boundary labels and their rewrites did not recover this (24.00 at the end; vs baseline 24/58, p = 0.00022). The teacher itself scores 87.25 on the same test.

**All data is synthetic.** Step 0 (go/no-go on real logs) **could not run**: this machine has no Agent P tool-call logs (`~/.agent-p/feedback.db` holds 64 file-search click impressions, `rat.db` is 0 bytes, `logs/` has only `crash.log`; no tool-call surface found in `~/Documents/Github/agent-p`). So no real agreement rate could be measured, and the go/no-go rule was not applied.

## Task

`tool_lm/distill/t2_spec.py`: a local desktop assistant maps a request to one strict JSON tool call.
- 10 tools: `open_file(path)`, `search_files(query, [folder])`, `set_timer(minutes, [label])`, `create_event(title, day, [time])`, `set_reminder(text, day, [time])`, `create_note(title, [folder])`, `open_app(app)`, `set_volume(level)`, `move_file(path, folder)`, `convert_units(value, from_unit, to_unit)`.
- 3 abstain reasons: `missing_argument`, `ambiguous_request`, `out_of_scope`.
- Output: `{"tool":"set_timer","args":{"label":"tea","minutes":10}}` or `{"tool":"abstain","args":{"reason":"missing_argument"}}`. Slot values are copied verbatim; `minutes` and `level` are integers, `value` is a number.
- The original `tool_lm/data` task could not serve as task 2: it is the same 38-label RAT router as task 1 and has no argument slots.

| Split | n | Tool calls | Abstain | Templates | Slot values |
|---|---|---|---|---|---|
| train | 2,400 | 1,883 | 517 | train | train pool |
| val | 300 | 241 | 59 | train | val pool (disjoint) |
| test (frozen) | 400 | 302 | 98 (50 missing, 20 ambiguous, 28 out of scope) | new verbs and templates | test pool (disjoint) |

- The test was frozen before any training: sha256 `d81a6eac983c9a6ad1ec56259d3a2968e38ad6518e9e6eb705594c46de002a35` (`data/manifest.json`).
- Only two leading words appear in both train and test: `on` and `tomorrow`, both from bare-value ambiguous items.
- The 30 boundary items (`t2_spec.boundary_items()`) were written from the rules. They **stand in for a human annotator**, use names from no other split, and cover 9 kinds: required slot missing while an optional one is present, missing required slot, file vs app, timer vs reminder, event vs reminder, bare values, near-miss out of scope, search with folder, edge values.

## Config

- Seed 42. Git HEAD `20973342`, with stage-16 code uncommitted (`stage16.py`, `t2_spec.py`, `t2_students.py`, `t2_teacher.py`, `tests/test_t2.py`).
- `t2_spec.py` sha256 at freeze: `92ac62d1…`. Afterwards one student-side line was added: `assemble` now lowercases `day`, as the spec says. Generator and test are unchanged.
- Teacher: `mlx-community/Qwen3-8B-4bit`, batch 8, output saved after every batch, inputs capped at 2,000 characters.
- Students on CPU; the Transformer runs on MPS, after the teacher jobs finished.
- Commands:
  - `python -m tool_lm.distill.stage16 data`
  - `python -m tool_lm.distill.t2_teacher {val,para,new,rewrites,test}`
  - `python -m tool_lm.distill.stage16 choose`
  - `python -m tool_lm.distill.stage16 arms`
- Metrics JSON: `choose.json`, `arms_linear.json`, `teacher_test.json`. Predictions: `arms/<arm>/test_preds.jsonl`. Teacher data: `teacher/`.

## Student choice (val only, baseline data)

| Student | Params | Exact | Valid JSON | Valid schema | Tool acc | Arg exact | Per-slot | Fit |
|---|---|---|---|---|---|---|---|---|
| **linear: n-gram tool classifier + MEMM BIO slot tagger** | 0.39 M | **77.67** | 100.0 | 80.67 | 97.67 | 72.20 | 82.74 | 8 s CPU |
| Transformer `tiny`, char-level, raw greedy | 1.31 M | 23.33 | 99.67 | 99.33 | 95.00 | 5.39 | 18.68 | 342 s MPS (best epoch 25) |
| Transformer `small`, raw greedy | 6.04 M | 22.00 | 99.33 | 97.00 | 93.33 | 2.90 | 14.66 | 932 s MPS (best epoch 24) |

**Chosen: linear.** Both Transformers learn the tool and the JSON format, but they do not copy unseen slot values: they write slot values from the training pool (e.g. `title: "wine tasting"` for "interview prep"). From 2,400 examples, generation does not learn to copy. Span extraction copies by construction.
- No constrained decoding was used; every number here is raw.
- The linear output is assembled with no repair. A missing required slot stays missing, which is why valid schema is below 100.
- "Exact" compares parsed JSON. For Transformer epoch selection, teacher-forced all-token accuracy was used; it equals greedy exact match on the canonical string.

## Arms (frozen test, n = 400, scored once each, linear student)

| Arm | Train rows | Exact | Valid JSON | Valid schema | Tool acc | Arg exact (302 calls) | Per-slot (505) | McNemar vs previous (fixed/broken, p) | Teacher GPU min added (cumulative) | Student fit (CPU) |
|---|---|---|---|---|---|---|---|---|---|---|
| a0 baseline (seed rules) | 2,400 | **32.50** | 100.0 | 61.75 | 51.50 | 34.11 | 50.10 | — | 0 (0) | 9 s |
| a1 + teacher paraphrases 983 + new requests 357 | 3,740 | 25.00 | 100.0 | 72.75 | 50.50 | 19.21 | 34.46 | 23/53, p = 0.00076 | 57.8 (57.8) | 28 s |
| a2 + 30 rule-labelled boundary items | 3,770 | 25.50 | 100.0 | 73.50 | 51.50 | 18.21 | 33.86 | 7/5, p = 0.77 | 0 (57.8) | 23 s |
| a3 + 151 teacher rewrites of them | 3,921 | 24.00 | 100.0 | 74.75 | 48.75 | 18.87 | 32.28 | 6/12, p = 0.24 | 2.2 (60.1) | 17 s |
| a3 vs a0 | | | | | | | | 24/58, p = 0.00022 | | |
| *Teacher (labels test, few-shot)* | — | *87.25* | *100.0* | *99.50* | *91.00* | *94.04* | *97.82* | *vs a0: 237/18, p = 6.6e-50* | *25.8 (eval only)* | — |

Val exact per arm (used only for weight-decay choice): 77.67 → 68.00 → 68.33 → 66.67.

Teacher GPU time by job:

| Job | Seconds |
|---|---|
| Step 4: teacher vs rules on val | 1,157 |
| Paraphrases (220 sources, k = 6) | 1,062 |
| New requests: generation | 578 |
| New requests: two labelling passes | 1,831 |
| Rewrites (30 boundary items) | 134 |
| Teacher on test (ceiling) | 1,549 |
| **Total** | **≈ 105 min** |

## What the teacher data did

- **Kept:** 983 of 1,319 paraphrase candidates; 290 lost a slot value.
- **New requests:** 357 of 646 kept. 208 were dropped because values were not verbatim (e.g. a normalised time), 74 because the two labels disagreed, 7 unparsed.
- **Uneven coverage:** the kept new requests cover few timer, event, reminder and volume items (8, 3, 4 and 2).
- **Step 4 (teacher vs rules on val): 92.33 exact.**
  - All 23 errors are at the abstain boundary. 18 are `missing_argument` items: the teacher fills in the call anyway, or emits a schema-invalid one. 3 are bare values labelled missing instead of ambiguous.
  - On calls the teacher is near-perfect: arg exact 99.59.
- **Per kind on test (a0 → a1):**
  - Ambiguous: 6 → 14 of 20. Out of scope: 1 → 5 of 28. Missing: 20 → 23 of 50.
  - Slot-heavy tools collapse: `create_note` 21 → 8 of 25, `move_file` 25 → 10 of 32, `set_reminder` 14 → 3 of 35.
- **0 / N in every arm:** `open_app` (new verbs "fire up / boot up / switch to"), `set_volume` (no word "volume" in test), `convert_units` (unseen `to_unit` position). The teacher gets all of these right (30/30, 33/33, 27/27).
- **Val checks, exploratory:**
  - Adding only paraphrases (71.67) or only new requests (72.00) each lowers val from 77.67.
  - 1,000 LBFGS iterations give the same numbers as 200, so this is not underfitting.
  - Lowercasing and stripping quotes from teacher text does not help (70.33).
  - The harm is in the wording: more varied contexts around values confuse the linear tagger (e.g. "draft a note titled yoga class under Desktop" → `title: "class under"`).

## Caveats

- Synthetic data only; the generator, boundary items and test come from the same author and rules. Levels are not production estimates.
- The test is hard on purpose: tool accuracy is about 50% for every student arm, because whole verb families are new.
- One seed, one student family in the arms, one teacher. No correction for multiple comparisons.
- The teacher ceiling uses the test inputs once, as an evaluation arm. The teacher never saw test labels, and no test item entered any training set.
