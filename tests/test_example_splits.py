"""The examples' shared split check: the size it names must hold on any sample axis."""

from __future__ import annotations

import re

import numpy as np
import pytest

from examples._splits import minimum_samples, require_drawable_splits
from insitubatch import ArrayGeometry

FRACTIONS = (0.8, 0.1, 0.1)


@pytest.mark.parametrize("horizon", [0, 24])
def test_minimum_samples_solves_the_sample_axis_not_axis_zero(horizon) -> None:
    """The IDR mask samples Z, a middle axis, 30 planes to a chunk behind a T axis chunked 1.

    The solver must lengthen and split *that* axis. The reference is the same array laid out
    Z-first, where axis 0 and the sample axis coincide -- the case the advection tests pin
    against real runs. Solving axis 0 instead reads 30 one-plane chunks where there is one
    thirty-plane chunk, and names a size whose val split is still empty.
    """
    middle = ArrayGeometry(
        "m", (1, 1, 236, 275, 271), (1, 1, 30, 69, 68), np.dtype("i8"), sample_axis=2
    )
    z_first = ArrayGeometry("m", (236, 1, 1, 275, 271), (30, 1, 1, 69, 68), np.dtype("i8"))

    expected = minimum_samples(z_first, FRACTIONS, (0, horizon))
    assert expected == 180  # six 30-plane chunks
    assert minimum_samples(middle, FRACTIONS, (0, horizon)) == expected


SERIES = ArrayGeometry("t", (1000, 4), (8, 4), np.dtype("f4"))


def _refusal(geom: ArrayGeometry, fractions=FRACTIONS, **kw) -> str:
    with pytest.raises(ValueError) as exc:
        require_drawable_splits(geom, fractions, knob="--knob", **kw)
    return str(exc.value)


def test_the_refusal_reports_the_axis_and_the_remedy() -> None:
    msg = _refusal(ArrayGeometry("t", (24, 4), (8, 4), np.dtype("f4")), offsets=(0, 4))
    assert "24 samples over chunks of 8 is 3 chunk(s)" in msg
    assert "train=2 chunk(s)/16 drawable samples, val=0 chunk(s)/0 drawable" in msg
    assert "A view read 4 samples ahead also drops the last 4 anchors" in msg
    assert "Use at least 48 samples on the sample axis (6 chunks of 8) -- --knob" in msg
    assert msg.endswith("you have 24.")


@pytest.mark.parametrize("start", [0, 80, 83])
def test_a_narrow_window_is_described_and_solved_as_a_window(start) -> None:
    """``--sample-range`` picks a window of a long array. Quoting the array ("use at least 48;
    you have 1000") would contradict itself, so the refusal names the window to pass instead --
    and passing exactly that window has to work, including from a start inside a chunk."""
    msg = _refusal(SERIES, sample_range=(start, start + 10))
    assert f"samples [{start}, {start + 10})" in msg
    assert "1000" not in msg
    lo, hi = map(int, re.search(r"at least \d+ samples, \[(\d+), (\d+)\)", msg).groups())
    assert (lo, hi) == (start, (start // 8 + 6) * 8)
    require_drawable_splits(SERIES, FRACTIONS, knob="--knob", sample_range=(lo, hi))


def test_a_window_with_no_room_left_names_no_size() -> None:
    """Three chunks from the end of the array, no ``stop`` helps; do not invent one."""
    msg = _refusal(SERIES, sample_range=(976, 1000))
    assert "at least" not in msg
    assert "Widen the sample axis (--knob) or change the split fractions." in msg


def test_a_long_lead_on_one_sample_chunks_still_gets_an_answer() -> None:
    """Chunk-1 stores need ~5x the lead, far past any fixed number of chunks."""
    geom = ArrayGeometry("t", (100, 4), (1, 4), np.dtype("f4"))
    need = minimum_samples(geom, FRACTIONS, (0, 24))
    assert f"Use at least {need} samples" in _refusal(geom, offsets=(0, 24))
    enough = ArrayGeometry("t", (need, 4), (1, 4), np.dtype("f4"))
    require_drawable_splits(enough, FRACTIONS, knob="--knob", offsets=(0, 24))


def test_an_empty_train_split_is_refused_too() -> None:
    msg = _refusal(ArrayGeometry("t", (24, 4), (8, 4), np.dtype("f4")), (0.1, 0.8, 0.1))
    assert msg.startswith("the train split has nothing to draw")
