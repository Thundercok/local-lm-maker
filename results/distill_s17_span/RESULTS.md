# Stage 17: a student that copies slot values (task 2, synthetic only)

**Answer: yes, teacher data now helps.** With a span-extraction student, adding the teacher data lifts the frozen test from 20.00 to 59.75 (174 fixed, 15 broken, p = 1.7e-35). The best arm reaches 68% of the teacher's 87.25 (stage 16's linear student reached 37%). The boundary labels changed nothing (59.25, p = 0.91). The rewrites arm fell to 49.50 (32/71, p = 0.00015), but that arm early-stopped at epoch 3, so this drop is not clean evidence (see caveats).

Same task, frozen test, teacher data and arms as stage 16 (`runs/distill_s16_task2/`). No new teacher calls. **All data is synthetic**: there are no real Agent P tool-call logs on this machine, so step 0 could not run.

## Config

- Seed 42. Git HEAD `20973342`, with stage-16/17 code uncommitted (`t2_span.py`, `stage17.py`, plus the stage-16 files).
- Test sha256 checked before each run: `d81a6eac983c9a6ad1ec56259d3a2968e38ad6518e9e6eb705594c46de002a35`.
- Students are from scratch, with no pretrained weights; training and latency are measured on CPU.
- Commands: `python -m tool_lm.distill.stage17 choose`, then `python -m tool_lm.distill.stage17 arms`.
- Outputs: `choose.json`, `arms.json`, `arms/<arm>/test_preds.jsonl`, `arms/<arm>/best.pt`.

**Student: `SpanBiLSTM`** (`tool_lm/distill/t2_span.py`).
- Word embedding (64; vocab from train, 25% word dropout to UNK) + char BiLSTM per token (2×48).
- 2-layer BiLSTM encoder.
- Heads: a tool/abstain classifier (13 labels, max+mean pool) and per-token BIO tags for 15 slots.
- Values are copied verbatim from the tagged spans; JSON is assembled with no repair.
- Adam, lr 2e-3, batch 32, up to 40 epochs, early stop on val exact (patience 6).
- Raw argmax; no constrained decoding.

A pointer-generator decoder was not built: the span student already copies by construction.

## Student choice (val only, baseline data, n = 300)

| Student | Params | Val exact | Tool acc | Arg exact | Per-slot | Fit (CPU) |
|---|---|---|---|---|---|---|
| stage-16 linear (reference) | 0.39 M | 77.67 | 97.67 | 72.20 | 82.74 | 8 s |
| linear, richer tagger context (±3 words, neighbour shapes, next-4 bag) | 0.41 M | 83.67 | 97.67 | 79.67 | 87.00 | 9 s |
| BiLSTM hid 64, word drop 0.25 | 0.29 M | 93.00 | 100.0 | 91.29 | 94.33 | 53 s |
| BiLSTM hid 128, 1 layer | 0.38 M | 90.67 | 100.0 | 88.38 | 88.18 | 42 s |
| BiLSTM hid 128, word drop 0.25 | 0.78 M | 97.00 | 99.67 | 96.68 | 98.11 | 51 s |
| BiLSTM hid 128, word drop 0.0 | 0.78 M | 98.00 | 100.0 | 97.51 | 98.58 | 88 s |
| BiLSTM hid 128, word drop 0.5 | 0.78 M | 98.33 | 100.0 | 97.93 | 98.82 | 58 s |
| **BiLSTM hid 256, word drop 0.25 (chosen)** | **2.53 M** | **98.33** | 100.0 | 97.93 | 98.82 | 80 s |

The chosen BiLSTM ties with hid 128 / word drop 0.5. The tie went to the earlier grid entry, as fixed in advance.

## Arms (frozen test, n = 400, scored once each)

| Arm | Train rows | Exact | Valid JSON | Valid schema | Tool acc | Arg exact (302) | Per-slot (505) | vs previous arm | vs stage-16 linear, same arm | Best epoch | Params | CPU latency (median) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| a0 baseline | 2,400 | 20.00 | 100.0 | 77.00 | 32.75 | 17.22 | 25.94 | — | 39/89, p = 1.2e-05 | 9 | 2.53 M | 2.45 ms |
| a1 + teacher (983 paraphrases + 357 new) | 3,740 | **59.75** | 100.0 | 88.75 | 73.50 | 58.61 | 65.74 | **174/15, p = 1.7e-35** | 153/14, p = 1.0e-30 | 17 | 2.58 M | 2.85 ms |
| a2 + 30 rule-labelled boundary items | 3,770 | 59.25 | 100.0 | 93.50 | 65.50 | 59.27 | 65.15 | 38/40, p = 0.91 | 158/23, p = 5.8e-26 | 18 | 2.58 M | 2.54 ms |
| a3 + 151 teacher rewrites | 3,921 | 49.50 | 100.0 | 87.75 | 65.25 | 49.01 | 64.16 | 32/71, p = 0.00015 | 123/21, p = 9.6e-19 | **3** | 2.58 M | 2.44 ms |
| a3 vs a0 | | | | | | | | 149/31, p = 1.1e-19 | | | | |
| *teacher, for reference (stage 16)* | — | *87.25* | *100.0* | *99.50* | *91.00* | *94.04* | *97.82* | | | | 8B | |

- Latency is per request, one request at a time, on the M1 CPU (median of 200).
- Teacher GPU minutes are unchanged from stage 16: a1 57.8, a3 2.2, total for arms 60.1. Student training adds 0 GPU.
- Val exact per arm: 98.33, 97.33, 97.00, 98.00.
- Against the teacher on test (fixed/broken), every arm is worse: a0 20/289, a1 33/143, a2 29/141, a3 29/180.

Per kind on test, correct / n:

| Kind | a0 | a1 | a2 | a3 | Teacher |
|---|---|---|---|---|---|
| ambiguous | 2/20 | 15/20 | 13/20 | 11/20 | 17/20 |
| missing argument | 19/50 | 38/50 | 29/50 | 28/50 | 20/50 |
| out of scope | 7/28 | 9/28 | 16/28 | 11/28 | 28/28 |
| convert_units | 11/27 | 19/27 | 27/27 | 6/27 | 27/27 |
| create_event | 0/30 | 3/30 | 4/30 | 4/30 | 22/30 |
| create_note | 11/25 | 20/25 | 21/25 | 18/25 | 22/25 |
| move_file | 2/32 | 25/32 | 27/32 | 18/32 | 32/32 |
| open_app | 2/30 | 7/30 | 1/30 | 2/30 | 30/30 |
| open_file | 4/34 | 26/34 | 25/34 | 32/34 | 34/34 |
| search_files | 6/21 | 8/21 | 11/21 | 11/21 | 19/21 |
| set_reminder | 3/35 | 21/35 | 20/35 | 26/35 | 30/35 |
| set_timer | 9/35 | 34/35 | 35/35 | 31/35 | 35/35 |
| set_volume | 4/33 | 14/33 | 8/33 | 0/33 | 33/33 |

## Findings

- **The student type decides whether teacher data helps.**
  - Linear student (stage 16): 32.50 → 25.00. Copying student: 20.00 → 59.75.
  - On seed data alone, the copying student is worse than the linear one: 20.00 vs 32.50, 39/89, p = 1.2e-05. It overfits the seed templates, with test tool accuracy 32.75.
- **The teacher's wording variety is what transfers to new verbs.**
  - Tool accuracy: 32.75 → 73.50.
  - Gains are largest on `move_file` (2 → 25 of 32), `open_file` (4 → 26 of 34), `set_timer` (9 → 34 of 35) and `set_reminder` (3 → 21 of 35).
- **Still far from the teacher.**
  - `open_app` (new verbs "fire up / boot up / switch to"), `set_volume` (no word "volume" in test) and `create_event` stay at or below 14 of 33.
  - The teacher gets nearly all of these right.
- **Val does not track test here.** Val is 97–98 for every arm, so it cannot rank arms or pick epochs for template-disjoint data.

## Caveats

- **a3 early-stopped at epoch 3.** Val was already 98.0 there, so the stop rule kept an undertrained model (other arms: 9–18 epochs). The per-kind swings from a2 to a3 (convert_units 27 → 6, open_file 25 → 32) look like epoch or seed noise more than a rewrite effect. A fair test of the rewrites needs a fixed epoch count or several seeds. That was not run, because the test is scored once per arm.
- **One seed per arm.** Neural students vary with the seed more than linear ones do; no seed spread is measured on test.
- **Synthetic only.** The generator, boundary items and test come from one author and one set of rules; the levels are not production estimates.
- No correction for multiple comparisons.
