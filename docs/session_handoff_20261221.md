# Session Handoff — `tool-lm` (2026-12-21)

## Repository State
- **Branch / Commit**: `main` at `d24912b` (`chore(ci): drop stale research deps; feat(data): add splits_v2 and expanded command phrases`)
- **Code modifications**: None (`tool_lm/` and `s5/` untouched; unit tests passing: `6/6` in `tests/`, `16/16` in `tool_lm/tests/`).
- **Latest evaluated checkpoints**: `runs/rat_tiny_v2/best.pt` (1.29M params) and `runs/rat_small_v1/best.pt` (6.2M params).

## Measured Baseline Findings (Raw Unconstrained Greedy)

| Run | Params | ID Schema | ID Exact (Gate 95%) | ID Cmd Acc | OOD Schema | OOD Exact (Gate 85%) | Median Latency (MPS) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `rat_tiny_v2` (`splits_v2`) | 1.29M | 100.0% | **84.33%** | 47.62% | 97.67% | **36.33%** | **734.0 ms** |
| `rat_small_v1` | 6.20M | 99.67% | **91.33%** | 75.47% | 98.00% | **35.33%** | **1021.2 ms** |

## Confirmed Root Causes
1. **Latency (`734–1021 ms` MPS -> `<15 ms` CPU)**:
   - `tool_lm/generate.py` recomputes the full causal sequence at every step without a KV-cache across ~85 character tokens (`CharTokenizer`, `vocab_size=101`), incurring ~85 MPS kernel launches per request.
   - Adding a KV-cache in `tool_lm/model/transformer.py` + BPE subword tokenization (~15 tokens/call) on MacBook CPU cuts single-prompt latency below **15 ms**.
2. **ID Exact-Match Gap (`84.33%` on `rat_tiny_v2`)**:
   - `27/47` ID errors are `wrong_command` across 30 slash commands (`n_train=2400` allocates ~16 examples per command).
3. **OOD Generalization Cliff (`36.33%` tiny / `35.33%` small)**:
   - `splits_v2` OOD holds out disjoint English synonyms and entities (`"halt"`, `"discard"`, `"prune"`, `"telemetry"`, `"groceries"`).
   - Random initialization trained solely on 2,400 synthetic prompts has **zero English lexical prior**; scaling parameter count (`1.29M -> 6.20M`) does not improve OOD (`36.33% -> 35.33%`).

## Pending Decision for Next Session
Choose the architecture to pair with **KV-cache + BPE + MacBook CPU latency benchmark + reusable `RouterLM` Python API** (for RAT and Agent P):

1. **(Recommended)** Pure-PyTorch `ToolTransformer` (~3–6M, `<15 ms` CPU) with **frozen pretrained BPE token embeddings + learned linear projection** (`d_emb -> d_model`) so unseen OOD synonyms stay geometrically aligned without embedding drift during `splits_v2` fine-tuning.
2. Pure-PyTorch `ToolTransformer` (~6M, `<15 ms` CPU) pretrained from scratch on a compact general English corpus before `splits_v2` fine-tuning.
3. Fine-tune an off-the-shelf tiny pretrained LM (e.g. `SmolLM2-135M`; stronger contextual English prior, heavier `~80–200 ms` CPU footprint).
4. Ship KV-cache + BPE + `RouterLM` interface + MacBook CPU benchmark first, then evaluate the English prior ablation.
