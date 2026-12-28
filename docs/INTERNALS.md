# Internals: the `tool_lm` package

Technical notes for the code behind [`local-lm-maker`](../README.md). Paths and commands are relative to the repository root.

Ultra-light, verifiable, from-scratch **decoder-only Transformer** (~1M–12M params) in pure PyTorch for **Agent P and RAT**.

Maps short natural-language requests to one **strict JSON front-door decision** for RAT: `action ∈ {route, command, abstain}` plus `tier`, `lane`, `command` (30 slash commands) and `reason`, with **honest abstention** (`missing_argument`, `ambiguous_request`, `unsupported_task`, `needs_cloud_tools`).

## Research Tracks (2-Minute Map)

This repository was named `structured-multi-step-reasoning`, then `tool-lm`, and is now **`local-lm-maker`**. The research tracks are kept separate:

| Track | Location | Status | Research Question & Key Finding |
| --- | --- | --- | --- |
| **`tool-lm`** (active) | `tool_lm/`, `s5/` | Active | Can a small (~1M–12M) from-scratch Transformer emit strict JSON tool calls and abstain honestly on unanswerable inputs? Includes the $S_5$ state-tracking stress test. |
| **Counterfactual step-dependence (H1–H7)** | [`archive/h1_h7_20261221/`](../archive/h1_h7_20261221/README.md) (tags `eacl2027-srw-final`, `v0.2-h7-fp16-complete`) | **Frozen** | Do generated reasoning traces causally influence subsequent answers in `Qwen3-8B` / `Llama-3.1-Tulu-3-8B`? EACL 2027 SRW draft frozen `2026-12-01` (367/367 audited numbers); KBS manuscript `KNOSYS-D-26-29995` **submitted** `2026-12-02` (**not peer-reviewed or accepted**). |
| **State-centric reasoning (SLSC)** | Separate repo `state-centric-reasoning` | Split `2026-12-11` | Independent line of work moved out of this repository to keep scopes clean. |

### Preserved Limitations from Archived H1–H7

- **Precision sensitivity (`4-bit` MLX vs `fp16`):** Earlier H3/H4 effects were measured under 4-bit quantization and **do not generalize cleanly to `fp16`**.
- **Mixed/null `fp16` extensions (H5–H7):** H5 (`Llama-3.1-Tulu-3-8B` `fp16`, 500 GSM-Plus items) was mixed across seeds (`+9.9 pp`, `p = 0.0213` vs `-2.7 pp`, `p = 0.5078`); H6 (`Qwen3-8B` `fp16`, 194 clean pairs) and H7 (`Qwen3-8B` `fp16`, 229 original pairs) were both `not_distinguishable` (`p ≥ 0.109`).
- **Submission status:** Manuscript submission is recorded for provenance only; it is **not** acceptance or peer review.

For the full archived methodology, negative results, and audit scripts, see [`archive/h1_h7_20261221/README.md`](../archive/h1_h7_20261221/README.md).

## Layout

- `tool_lm/` — primary package:
  - `tool_lm/data/schema.py` — decision schema (`route` / `command` / `abstain`), canonical JSON, strict validator.
  - `tool_lm/data/generate.py` — deterministic synthetic dataset generator with zero train/OOD leakage (for the static splits; see the loop v0 caveat below).
  - `tool_lm/data/splits_v3/` — committed default splits (reproduced byte-exactly by the generator; checked by a test). `splits/` (v1) and `splits_v2/` are frozen for older runs.
  - `tool_lm/model/tokenizer.py` — character-level tokenizer: printable ASCII + Vietnamese letters (NFC), swappable for BPE.
  - `tool_lm/model/transformer.py` — RMSNorm + RoPE + causal SDPA + SwiGLU (`tiny`, `small`, `medium`).
  - `tool_lm/train.py` — minimal training loop with prompt loss masking, warmup/cosine, checkpointing.
  - `tool_lm/eval.py` — 9-metric evaluation harness + categorized `failures.jsonl`.
  - `tool_lm/generate.py` — greedy/sampling inference, optional `--constrain-json` (decodes only schema-valid decisions), interactive CLI.
  - `tool_lm/tests/` — unit tests for tokenizer, schema, dataset, model, and metrics.
  - `tool_lm/README.md` — exact commands to generate, test, train, and evaluate.
- `tool_lm/loop/` — learn-from-corrections loop v0 (decode, stream, correctors, run, sweep, report).
- `s5/` & `tests/test_s5_data.py` — $S_5$ state-tracking benchmark (first hard reasoning stress test).
- `archive/h1_h7_20261221/` — archived legacy H1–H7 code, docs, papers, audits, and adapters (nothing deleted).

## Learn-from-corrections loop (v0)

`tool_lm/loop/` simulates a model that improves by working and being corrected, all offline on CPU:

- Round 0: random init + a small stratified labelled seed (`--seed-size`, default 300).
- Each round: a drifting work stream (generator, growing share of new-domain requests) is decoded with schema-constrained batched decoding; three simulated correctors label the log (C1 outcome signal, C2 noisy teacher with k-vote agreement, C3 human oracle with a decaying budget plus teacher audits); a short fine-tune with replay makes a candidate; a gate (anchor = `val` drop ≤ 1pp, recent externally-labelled holdout not worse) promotes it or rolls back. `test_id`, `test_ood` (reported as `test_new_domain`) and `test_heldout` are report-only.
- Modes: `loop`, `teacher_only`, `oracle`, `static`.
- Gates: `--gate anchor` (v0 default) or `--gate work_mix`: candidate score = (1−w)·`val` + w·recent holdout, w = the round's new-domain share, with `val` allowed to drop at most `--anchor-floor-pp` (default 5); the recent holdout pools the last `--recent-window` rounds (default 3) and stays out of replay. Thresholds are untuned. Known bias in both gates: externally labelled items concentrate on the champion's own errors, so the recent holdout scores the champion low.

```bash
.venv/bin/python -m tool_lm.loop.run --out-dir runs/loop/demo --mode loop --seed 0
.venv/bin/python -m tool_lm.loop.sweep --out-root runs/loop_v0 --workers 2 --threads 2   # main grid + seed-size ablation
.venv/bin/python -m tool_lm.loop.report --out-root runs/loop_v0                          # curves.csv, summary.md, curves.tex
```

Correctors are simulated in v0 (ground truth is used only to simulate them and to score). A real local teacher (e.g. via Ollama) is planned for v1.

Reading loop v0 numbers:
- `test_ood.jsonl` is **not** out-of-distribution for any mode that trains on the stream: the stream's new-domain requests come from the same OOD templates and entity pools (`stream.py` calls the generator with `ood=True`). After the 8 default rounds, most of its prompts have a close neighbour in the stream (audit test `test_test_ood_is_new_domain_not_ood_for_the_loop`). The loop therefore reports it as `test_new_domain_exact` ("new-domain adaptation"); runs written before this change call it `test_ood_exact`, and `report.py` reads both.
- `test_heldout_exact` scores `splits_v3/test_heldout.jsonl` (300 rows, same bucket mix as `test_ood`), built by `tool_lm/data/heldout.py` from a third family of templates and word pools that neither the training split nor the stream uses. `python -m tool_lm.data.heldout --check-only` prints the disjointness check (pool overlap, exact overlap with every split and with the stream, word-Jaccard ≥ 0.5 neighbours in train and in the stream for seeds 0–2); `tool_lm/tests/test_heldout.py` fails if any of these is non-zero. A data dir without the file reports `None`.
- `loop` gets C3 human labels (gold) and `teacher_only` gets none, so `loop` vs `teacher_only` measures the value of those labels plus the routing, not the routing alone.
- `±` in `summary.md` is the sample sd over seeds; a cell with `n=1` is a single run. No loop results are committed (`runs/` is git-ignored); no loop comparison in this repo is a finding until its `rounds.jsonl` files are committed.

## Setup

```bash
python -m venv .venv
.venv/bin/python -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
```

## Quick check

```bash
.venv/bin/python -m pytest -q   # full suite: tests/ + tool_lm/tests/
```

## Quick start

Train and eval read the committed `tool_lm/data/splits_v3` by default. Regenerating data writes to `runs/data/` (git-ignored) and refuses to overwrite a non-empty directory unless `--force` is given.

```bash
.venv/bin/python -m tool_lm.train --out-dir runs/tool_lm_small --preset small --batch-size 32 --epochs 8 --lr 6e-4 --mask-prompt true --seed 42
.venv/bin/python -m tool_lm.eval --checkpoint runs/tool_lm_small/best.pt --out-dir runs/tool_lm_small/eval --compare-constrained
# optional: regenerate data elsewhere, e.g. a bigger OOD test (pool supports up to 400)
.venv/bin/python -m tool_lm.data.generate --out-dir runs/data_ood400 --n-test-ood 400
```
