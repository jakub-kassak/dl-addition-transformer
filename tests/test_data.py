import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from addtr.data import construct_addition_batch  # noqa: E402


CHARS = [str(i) for i in range(20)] + ["+", "=", ">", "#"]
STOI = {ch: i for i, ch in enumerate(CHARS)}
ITOS = {i: ch for i, ch in enumerate(CHARS)}


def _parse_scratchpad(full_seq):
    """Decode the scratchpad segments, return list of digit-tuple partial sums."""
    toks = [ITOS[t] for t in full_seq[0].tolist()]
    eq_idx = toks.index("=")
    tail = toks[eq_idx + 1 :]
    segments = [[]]
    for t in tail:
        if t in ("+", "=", ">", "#"):
            segments.append([])
        elif t.isdigit():
            segments[-1].append(int(t) % 10)
    return [seg for seg in segments if seg]


def test_construct_addition_batch_basic():
    """12 + 34 = 46  (LSB-first scratchpad -> 64 reversed)."""
    L = 2
    a = torch.tensor([[1, 2]], dtype=torch.long)
    b = torch.tensor([[3, 4]], dtype=torch.long)
    seq, p1, p2, p3 = construct_addition_batch(
        [a, b], STOI, random_offsets=False, offset_range=0, explicit_carry=True
    )
    assert seq.shape == (1, 2 * L + 1 + (L + 1) + 1)  # input + scratchpad(S0) + # marker
    assert p1.shape[1] == seq.shape[1]
    assert p2.shape[1] == seq.shape[1]
    assert p3.shape[1] == seq.shape[1]

    segs = _parse_scratchpad(seq)
    # Last partial sum is the result; LSB-first in the segments.
    last = segs[-1]
    val = sum(d * (10 ** i) for i, d in enumerate(last))
    assert val == 46, f"expected 46, got {val} (segments={segs})"


def test_construct_addition_batch_three_operands():
    """1 + 2 + 3 = 6."""
    a = torch.tensor([[1]], dtype=torch.long)
    b = torch.tensor([[2]], dtype=torch.long)
    c = torch.tensor([[3]], dtype=torch.long)
    seq, _, _, _ = construct_addition_batch(
        [a, b, c], STOI, random_offsets=False, offset_range=0, explicit_carry=True
    )
    segs = _parse_scratchpad(seq)
    val = sum(d * (10 ** i) for i, d in enumerate(segs[-1]))
    assert val == 6, f"expected 6, got {val} (segments={segs})"


def test_construct_addition_batch_explicit_carry():
    """With explicit_carry=True, 9 + 1 = 10 must surface as 0 with a carry in scratchpad."""
    a = torch.tensor([[9]], dtype=torch.long)
    b = torch.tensor([[1]], dtype=torch.long)
    seq, _, _, _ = construct_addition_batch(
        [a, b], STOI, random_offsets=False, offset_range=0, explicit_carry=True
    )
    segs = _parse_scratchpad(seq)
    # The carry shows up as a value >= 10 somewhere in the intermediate segment.
    flat = [d for seg in segs for d in seg]
    assert any(d >= 10 for d in flat), f"expected a carry, got {flat}"