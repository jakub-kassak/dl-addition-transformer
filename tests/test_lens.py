import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from addtr.lens import TunedLensTranslator  # noqa: E402


def test_tuned_lens_translator_shapes():
    """Affine projection preserves the embedding dimensionality."""
    n_embd = 16
    layer = TunedLensTranslator(n_embd)
    x = torch.randn(2, 5, n_embd)
    y = layer(x)
    assert y.shape == x.shape


def test_tuned_lens_translator_round_trip():
    """With identity weights, the translator should pass values through (within numerical error)."""
    layer = TunedLensTranslator(8)
    with torch.no_grad():
        layer.affine.weight.copy_(torch.eye(8))
        layer.affine.bias.zero_()
    x = torch.randn(3, 4, 8)
    y = layer(x)
    assert torch.allclose(x, y, atol=1e-6)