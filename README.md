# `tool-lm`

Ultra-light, verifiable, from-scratch **decoder-only Transformer** (~1M–12M params) in pure PyTorch for **Agent P and RAT**.

Maps short natural-language requests to **strict JSON tool calls** with **built-in honest abstention** (`missing_argument`, `ambiguous_request`, `unsupported_task`, `conflicting_instructions`).

## Research Tracks (2-Minute Map)

This repository has been renamed from `structured-multi-step-reasoning` to **`tool-lm`**. The three research tracks are separated clearly:

| Track | Location | Status | Research Question & Key Finding |
| --- | --- | --- | --- |
| **`tool-lm`** (active) | `tool_lm/`, `s5/` | Active | Can a small (~1M–12M) from-scratch Transformer emit strict JSON tool calls and abstain honestly on unanswerable inputs? Includes the $S_5$ state-tracking stress test. |
| **Counterfactual step-dependence (H1–H7)** | [`archive/h1_h7_20261221/`](archive/h1_h7_20261221/README.md) (tags `eacl2027-srw-final`, `v0.2-h7-fp16-complete`) | **Frozen** | Do generated reasoning traces causally influence subsequent answers in `Qwen3-8B` / `Llama-3.1-Tulu-3-8B`? EACL 2027 SRW draft frozen `2026-12-01` (367/367 audited numbers); KBS manuscript `KNOSYS-D-26-29995` **submitted** `2026-12-02` (**not peer-reviewed or accepted**). |
| **State-centric reasoning (SLSC)** | Separate repo `state-centric-reasoning` | Split `2026-12-11` | Independent line of work moved out of this repository to keep scopes clean. |

### Preserved Limitations from Archived H1–H7

- **Precision sensitivity (`4-bit` MLX vs `fp16`):** Earlier H3/H4 effects were measured under 4-bit quantization and **do not generalize cleanly to `fp16`**.
- **Mixed/null `fp16` extensions (H5–H7):** H5 (`Llama-3.1-Tulu-3-8B` `fp16`, 500 GSM-Plus items) was mixed across seeds (`+9.9 pp`, `p = 0.0213` vs `-2.7 pp`, `p = 0.5078`); H6 (`Qwen3-8B` `fp16`, 194 clean pairs) and H7 (`Qwen3-8B` `fp16`, 229 original pairs) were both `not_distinguishable` (`p ≥ 0.109`).
- **Submission status:** Manuscript submission is recorded for provenance only; it is **not** acceptance or peer review.

For the full archived methodology, negative results, and audit scripts, see [`archive/h1_h7_20261221/README.md`](archive/h1_h7_20261221/README.md).

## Layout

- `tool_lm/` — primary package:
  - `tool_lm/data/schema.py` — 5 typed tools + `abstain`, canonical JSON, strict validator.
  - `tool_lm/data/generate.py` — deterministic synthetic dataset generator with zero train/OOD leakage.
  - `tool_lm/model/tokenizer.py` — character-level tokenizer (swappable for BPE).
  - `tool_lm/model/transformer.py` — RMSNorm + RoPE + causal SDPA + SwiGLU (`tiny`, `small`, `medium`).
  - `tool_lm/train.py` — minimal training loop with prompt loss masking, warmup/cosine, checkpointing.
  - `tool_lm/eval.py` — 9-metric evaluation harness + categorized `failures.jsonl`.
  - `tool_lm/generate.py` — greedy/sampling inference + optional `--constrain-json` + interactive CLI.
  - `tool_lm/tests/` — unit tests for tokenizer, schema, dataset, model, and metrics.
  - `tool_lm/README.md` — exact commands to generate, test, train, and evaluate.
- `s5/` & `tests/test_s5_data.py` — $S_5$ state-tracking benchmark (first hard reasoning stress test).
- `archive/h1_h7_20261221/` — archived legacy H1–H7 code, docs, papers, audits, and adapters (nothing deleted).

## Quick check

```bash
.venv/bin/python -m pytest -q
.venv/bin/python -m pytest tool_lm/tests -q
```

## Quick start

```bash
.venv/bin/python -m tool_lm.data.generate --out-dir tool_lm/data/splits --seed 42
.venv/bin/python -m tool_lm.train --data-dir tool_lm/data/splits --out-dir runs/tool_lm_small --preset small --batch-size 32 --epochs 8 --lr 6e-4 --mask-prompt true --seed 42
.venv/bin/python -m tool_lm.eval --checkpoint runs/tool_lm_small/best.pt --data-dir tool_lm/data/splits --out-dir runs/tool_lm_small/eval --compare-constrained
```
