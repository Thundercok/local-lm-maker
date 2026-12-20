# `tool_lm`

Small, verifiable, tool-calling decoder-only Transformer built from scratch in pure PyTorch.

## 1. Run unit tests

```bash
.venv/bin/python -m pytest tool_lm/tests -q
```

## 2. Generate datasets (zero train/OOD leakage)

```bash
.venv/bin/python -m tool_lm.data.generate --out-dir tool_lm/data/splits --seed 42
```

For the no-abstention ablation:

```bash
.venv/bin/python -m tool_lm.data.generate --out-dir tool_lm/data/splits_no_abstain --seed 42 --no-abstain
```

## 3. Train (`small`, ~6M params)

```bash
.venv/bin/python -m tool_lm.train \
  --data-dir tool_lm/data/splits \
  --out-dir runs/tool_lm_small \
  --preset small \
  --batch-size 32 \
  --epochs 8 \
  --lr 6e-4 \
  --mask-prompt true \
  --seed 42
```

## 4. Evaluate (raw greedy vs optional `--constrain-json`)

```bash
.venv/bin/python -m tool_lm.eval \
  --checkpoint runs/tool_lm_small/best.pt \
  --data-dir tool_lm/data/splits \
  --out-dir runs/tool_lm_small/eval \
  --compare-constrained
```

## 5. Interactive or single-prompt generation

```bash
.venv/bin/python -m tool_lm.generate --checkpoint runs/tool_lm_small/best.pt --prompt "open src/main.py lines 1 to 20"
.venv/bin/python -m tool_lm.generate --checkpoint runs/tool_lm_small/best.pt
```
