"""Unit tests for ToolTransformer shapes, presets, causal invariance, and gradients."""

import torch
import torch.nn.functional as F

from tool_lm.model.tokenizer import CharTokenizer
from tool_lm.model.transformer import ModelConfig, ToolTransformer


def test_presets_param_ranges():
    tok = CharTokenizer()
    ranges = {
        "tiny": (800_000, 2_200_000),
        "small": (5_000_000, 7_500_000),
        "medium": (10_500_000, 14_500_000),
    }
    for name, (lo, hi) in ranges.items():
        m = ToolTransformer(ModelConfig.from_preset(name, vocab_size=tok.vocab_size))
        total = m.count_parameters()["total_params"]
        assert lo <= total <= hi, f"{name}: {total} not in [{lo}, {hi}]"


def test_causal_mask_invariance():
    """Changing future tokens must NEVER change logits at earlier positions."""
    torch.manual_seed(0)
    cfg = ModelConfig.from_preset("tiny", vocab_size=101, max_seq_len=64)
    model = ToolTransformer(cfg)
    model.eval()

    x1 = torch.randint(0, 101, (2, 16))
    x2 = x1.clone()
    x2[:, 10:] = (x2[:, 10:] + 17) % 101

    with torch.no_grad():
        logits1 = model(x1)
        logits2 = model(x2)

    assert logits1.shape == (2, 16, 101)
    assert torch.allclose(logits1[:, :10, :], logits2[:, :10, :], atol=1e-5)
    assert not torch.allclose(logits1[:, 10:, :], logits2[:, 10:, :], atol=1e-5)


def test_backward_pass_finite_grads():
    torch.manual_seed(1)
    cfg = ModelConfig.from_preset("tiny", vocab_size=101, max_seq_len=64)
    model = ToolTransformer(cfg)
    x = torch.randint(0, 101, (4, 24))
    y = torch.randint(0, 101, (4, 24))
    logits = model(x)
    loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1))
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.requires_grad]
    assert all(g is not None and torch.isfinite(g).all() for g in grads)
