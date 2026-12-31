"""Refuse a run whose train or val split has nothing to draw -- at setup, naming the fix.

Both facts are fixed by the arguments, so neither is worth an epoch to discover: a run with an
empty val split would train, validate, and only then fail, keeping none of it. A split can come
up empty two ways that look identical from outside -- it rounds to zero chunks, or it gets
chunks whose every anchor a windowed view drops off the end of the array -- and
:func:`~insitubatch.summary.drawable_samples` is the one number that separates them.

The remedy is *solved* against the same :func:`~insitubatch.split_by_chunk` and window
arithmetic the run uses rather than quoted as a constant, so the advice cannot drift from the
check. It is pure integer work on a stand-in geometry: no store is opened, which is also what
lets a driver (``bench.advection_sweep``) apply the child's exact rule before launching it.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace

from insitubatch import ArrayGeometry, split_by_chunk
from insitubatch.summary import drawable_samples

SCORED = ("train", "val")  # the splits a run trains on and is scored against


def _drawable(
    geom: ArrayGeometry,
    fractions: tuple[float, float, float],
    offsets: Sequence[int],
    sample_range: tuple[int, int] | None = None,
) -> tuple[dict[str, int], dict[str, int]]:
    """``(chunks, drawable samples)`` per split, for ``geom`` read at each of ``offsets``."""
    manifest = split_by_chunk(geom, fractions=fractions, sample_range=sample_range)
    views = {f"offset{k}": geom.shift(k) for k in offsets}
    chunks = {name: len(ids) for name, ids in manifest.chunks.items()}
    return chunks, drawable_samples(views, manifest)


def minimum_samples(
    geom: ArrayGeometry,
    fractions: tuple[float, float, float],
    offsets: Sequence[int] = (0,),
    sample_range: tuple[int, int] | None = None,
) -> int:
    """The fewest samples, in whole chunks, for which every scored split draws.

    Without ``sample_range`` that is the length of the sample axis. With one it is the width
    of the window: the array is fixed, so the answer is how far to move ``stop`` out from the
    ``start`` given, and a window that reaches the end of the array has nowhere further to go.
    Returns 0 when nothing works; the caller then reports what it has.
    """
    step = geom.sample_chunk_size
    # A window ``k`` ahead empties a split until val clears the last ``k`` samples, so the
    # search has to scale with the lead or it gives up on finely chunked stores.
    limit = 64 + 16 * -(-max(map(abs, offsets)) // step)
    for k in range(1, limit + 1):
        if sample_range is None:
            shape = list(geom.shape)
            shape[geom.sample_axis] = k * step
            trial, window, size = replace(geom, shape=tuple(shape)), None, k * step
        else:
            start = sample_range[0]
            stop = min((start // step + k) * step, geom.n_samples)
            trial, window, size = geom, (start, stop), stop - start
        _, drawable = _drawable(trial, fractions, offsets, window)
        if all(drawable[name] > 0 for name in SCORED):
            return size
        if window is not None and window[1] == geom.n_samples:
            return 0
    return 0


def require_drawable_splits(
    geom: ArrayGeometry,
    fractions: tuple[float, float, float],
    *,
    knob: str,
    offsets: Sequence[int] = (0,),
    sample_range: tuple[int, int] | None = None,
) -> None:
    """Raise ``ValueError`` if the train or val split of ``geom`` has nothing to draw.

    ``knob`` names what the reader changes to lengthen the sample axis (e.g. ``--n-steps``);
    ``offsets`` are the windowed views the run reads (``(0, horizon)`` for a forecast target).
    """
    chunks, drawable = _drawable(geom, fractions, offsets, sample_range)
    empty = [name for name in SCORED if not drawable[name]]
    if not empty:
        return
    counts = ", ".join(
        f"{name}={chunks[name]} chunk(s)/{drawable[name]} drawable samples" for name in SCORED
    )
    need = minimum_samples(geom, fractions, offsets, sample_range)
    start, stop = sample_range or (0, geom.n_samples)
    step = geom.sample_chunk_size
    n_chunks = -(-stop // step) - start // step
    where = f"samples [{start}, {stop})" if sample_range else f"{geom.n_samples} samples"
    if need and sample_range:
        remedy = f"Widen it to at least {need} samples, [{start}, {start + need}) -- {knob}."
    elif need:
        remedy = (
            f"Use at least {need} samples on the sample axis ({need // step} chunks of {step}) "
            f"-- {knob}; you have {geom.n_samples}."
        )
    else:
        remedy = f"Widen the sample axis ({knob}) or change the split fractions."
    ahead = max(offsets)
    window = (
        f" A view read {ahead} samples ahead also drops the last {ahead} anchors, which can "
        f"empty a split that did get chunks."
        if ahead
        else ""
    )
    raise ValueError(
        f"the {' and '.join(empty)} split has nothing to draw, so this run could train but "
        f"never be scored. {where} over chunks of {step} is "
        f"{n_chunks} chunk(s); split {fractions} gives {counts}.{window} {remedy}"
    )
