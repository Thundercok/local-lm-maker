# `tool_lm`

Small, verifiable decoder-only Transformer (pure PyTorch) that maps a request to one RAT front-door decision.

## 1. Run tests

```bash
.venv/bin/python -m pytest -q
```

## 2. Data

Committed default: `tool_lm/data/splits_v3` (seed 42). Regenerate to a scratch directory (never over committed data):

```bash
.venv/bin/python -m tool_lm.data.generate --out-dir runs/data --seed 42
.venv/bin/python -m tool_lm.data.generate --out-dir runs/data_no_abstain --seed 42 --no-abstain
```

## 3. Train (`small`, ~6M params)

```bash
.venv/bin/python -m tool_lm.train \
  --out-dir runs/tool_lm_small \
  --preset small \
  --batch-size 32 \
  --epochs 8 \
  --lr 6e-4 \
  --mask-prompt true \
  --seed 42
```

## 4. Evaluate (raw greedy vs `--constrain-json`)

`--constrain-json` restricts decoding to the finite set of schema-valid canonical decisions, so every completed output parses and validates. Gates are measured on raw output.

```bash
.venv/bin/python -m tool_lm.eval \
  --checkpoint runs/tool_lm_small/best.pt \
  --out-dir runs/tool_lm_small/eval \
  --compare-constrained
```

## 5. Interactive or single-prompt generation

```bash
.venv/bin/python -m tool_lm.generate --checkpoint runs/tool_lm_small/best.pt --prompt "show diff" --constrain-json
.venv/bin/python -m tool_lm.generate --checkpoint runs/tool_lm_small/best.pt
```

Prompts longer than the context are cut at the end of the request text; `<sep>` and room for a full decision are always kept.
