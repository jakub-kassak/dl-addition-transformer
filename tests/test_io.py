import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from addtr.io import decode_tokens, encode, load_model  # noqa: E402


CHARS = [str(i) for i in range(20)] + ["+", "=", ">", "#"]
ITOS = {i: ch for i, ch in enumerate(CHARS)}


def test_encode_decodes_tokens_format():
    arr = [1, 2, 10, 21]
    s = encode(arr)
    assert isinstance(s, str)
    assert all(part in s for part in ("1 ", "2 ", "10", "21"))


def test_decode_tokens_roundtrip():
    toks = [3, 4, 5]
    decoded = decode_tokens(toks, ITOS)
    assert decoded == ["3", "4", "5"]


def test_load_model_missing_file(tmp_path):
    """Loading a non-existent checkpoint must raise rather than silently return a model."""
    bogus = tmp_path / "missing.ckpt"
    try:
        load_model(str(bogus), device=torch.device("cpu"))
    except FileNotFoundError:
        return
    except Exception as e:
        # PyTorch Lightning surfaces missing files as various exception types.
        if "Missing" in str(e) or "not found" in str(e).lower():
            return
        raise
    raise AssertionError("load_model did not raise on missing checkpoint")