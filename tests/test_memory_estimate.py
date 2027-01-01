"""Does the memory report, and the budget it sizes, match what a pass can hold? (#115)

Two ways it can be too high: a split with fewer chunks than the window, and a chunk_transform
whose output is smaller than what it read. Too low is worse, because the pass then starves, so
every case here that lowers a number also runs the pass.
"""

from __future__ import annotations

import itertools

import numpy as np
import pytest
import zarr

from insitubatch import InSituDataset, obstore_store, open_geometries, split_by_chunk

SPC = 8
TILE = SPC * 20 * 20 * 4  # one stored chunk, bytes
CHUNK = 9 * TILE  # 45x45 in 20x20 tiles: a 3x3 grid, padding included


class Shrink:
    """Keep every 9th point, so a chunk ends up far smaller than what was read."""

    def __init__(self, *, copy: bool = True) -> None:
        self.copy = copy

    def output_inner(self, geom):
        return (5, 5), geom.dtype

    def __call__(self, chunk):
        small = chunk.data[:, ::9, ::9]
        chunk.data = small.copy() if self.copy else small
        return chunk


SMALL = SPC * 5 * 5 * 4


@pytest.fixture
def make(tmp_path):
    """``make(n_chunks, ...)``: a dataset over one 45x45 array, closed at the end of the test."""
    made = []

    def _make(n_chunks, *, fractions=(1.0, 0.0, 0.0), sample_range=None, leads=(0,), **kw):
        root = tmp_path / f"s{len(made)}.zarr"
        data = np.random.default_rng(0).standard_normal((n_chunks * SPC, 45, 45)).astype("f4")
        a = zarr.create_array(
            str(root), name="x", shape=data.shape, chunks=(SPC, 20, 20), dtype="f4"
        )
        a[:] = data
        store = obstore_store(f"file://{root}")
        base = open_geometries(store)["x"]
        manifest = split_by_chunk(base, fractions=fractions, sample_range=sample_range)
        geoms = {f"x{lead}": base.shift(lead) for lead in leads}
        ds = InSituDataset(store, manifest, geometries=geoms, batch_size=4, **kw)
        made.append(ds)
        return ds

    yield _make
    for ds in made:
        ds.close()


# -- a split with few chunks -------------------------------------------------------


def test_a_split_smaller_than_the_window_is_charged_for_the_chunks_it_has(make):
    ds = make(20, sample_range=(0, SPC), block_chunks=4)
    mem = ds.describe()["memory"]
    assert ds.cache_budget_bytes == CHUNK, "one chunk to hold, not two windows of four"
    assert mem["residency_bytes"] == CHUNK
    assert mem["inflight_bytes"] == 9 * TILE, "nine stored chunks to read, not 32"
    assert len(list(ds.train)) == 2


def test_a_split_wider_than_the_window_is_charged_for_the_window(make):
    ds = make(20, block_chunks=2)
    assert ds.cache_budget_bytes == 4 * CHUNK
    assert ds.describe()["memory"]["inflight_bytes"] == 32 * TILE


def test_a_budget_that_holds_the_whole_split_is_accepted(make):
    """It was refused, and told to lower a block_chunks that was already 1."""
    ds = make(20, sample_range=(0, SPC), block_chunks=1, cache_budget_bytes=CHUNK)
    assert len(list(ds.train)) == 2
    with pytest.raises(ValueError, match="residency floor"):
        make(20, sample_range=(0, SPC), block_chunks=1, cache_budget_bytes=CHUNK - 1)


def test_a_budget_larger_than_the_data_is_not_reported_as_memory(make):
    ds = make(3, block_chunks=1, cache_budget_bytes=100 * CHUNK)
    assert ds.describe()["memory"]["residency_bytes"] == 3 * CHUNK


def test_two_iterations_over_a_split_that_fits_are_not_refused(make):
    """Everything they could both want is already within the budget."""
    ds = make(4, fractions=(0.5, 0.5, 0.0), block_chunks=4)
    assert ds.cache_budget_bytes == 4 * CHUNK
    assert ds.describe(iterations=2)["memory"]["residency_bytes"] == 4 * CHUNK
    assert len(list(zip(ds.train, ds.val, strict=True))) == 4


@pytest.mark.parametrize("transform", [False, True])
@pytest.mark.parametrize("n_read", [1, 2, 3, 5])
@pytest.mark.parametrize("leads", [(0,), (0, 3), (0, SPC), (0, 3 * SPC), (0, 2 * SPC + 3)])
def test_the_automatic_budget_is_always_enough_to_finish(make, leads, n_read, transform):
    """A floor set too low starves the pass. Two epochs, so leftovers from one are in play."""
    for block_chunks, shuffle in itertools.product((1, 2), (False, True)):
        ds = make(
            12,
            leads=leads,
            sample_range=(0, n_read * SPC),
            block_chunks=block_chunks,
            shuffle=shuffle,
            max_inflight=3,
            chunk_transforms=[Shrink()] if transform else [],
        )
        want = ds.describe()["config"]["drawable_samples"]["train"]
        for _ in range(2):
            assert sum(len(b) for b in ds.train) == want == n_read * SPC
        assert ds._pool.max_resident_bytes <= ds.cache_budget_bytes


# -- a transform that shrinks the chunk --------------------------------------------


def _held(ds) -> int:
    """Bytes the pool's buffers really keep alive, following views to what they point into."""
    total = 0
    for slot in ds._pool._slots.values():
        for tile in slot.tiles.values():
            total += (tile if tile.base is None else tile.base).nbytes
    return total


@pytest.mark.parametrize("copy", [True, False], ids=["copies", "returns-a-view"])
def test_a_shrunk_chunk_is_charged_at_what_it_keeps(make, copy):
    """Returning a slice must not count as small while it keeps the whole chunk alive."""
    # Room for the two chunks a pass can be loading at once, and one more.
    ds = make(
        12, block_chunks=1, cache_budget_bytes=3 * CHUNK, chunk_transforms=[Shrink(copy=copy)]
    )
    assert len(list(ds.train)) == 24
    assert ds._pool.resident_bytes == _held(ds)
    assert ds._pool.resident_bytes == 12 * SMALL, "every chunk fits once it has shrunk"


def test_shrunk_chunks_stay_for_the_next_epoch(make):
    ds = make(12, block_chunks=1, cache_budget_bytes=3 * CHUNK, chunk_transforms=[Shrink()])
    for _ in range(2):
        for _ in ds.train:
            pass
    assert (ds.last_pass.cache_hits, ds.last_pass.cache_misses) == (12, 0)


def test_a_pass_reports_what_it_holds_after_the_chunk_shrinks(make):
    ds = make(12, block_chunks=1, chunk_transforms=[Shrink()])
    it = iter(ds.train)
    next(it)
    (counters,) = ds._pool._per_owner.values()
    with ds._pool._cv:
        pinned = {k for k, owners in ds._pool._pinned.items() if owners}
        assert counters.resident_bytes == sum(
            ds._pool._slots[k].nbytes for k in pinned if k in ds._pool._slots
        )
    it.close()


# -- the note ----------------------------------------------------------------------


def _ragged(ds):
    report = ds.describe()
    notes = [n["message"] for n in report["notes"] if n["code"] == "ragged-grid"]
    return report["variables"]["x0"]["ragged_multiplier"], notes


def test_the_ragged_note_measures_the_grid_and_not_the_transform(make):
    grid = pytest.approx(60 * 60 / (45 * 45))
    plain, (note,) = _ragged(make(4))
    assert plain == grid
    shrunk, (loading,) = _ragged(make(4, chunk_transforms=[Shrink()]))
    assert shrunk == grid
    assert "1.778x" in note and "1.778x" in loading
    assert "until the chunk_transform" in loading, "the padding goes once the transform has run"


# -- what the transform declared is what is held -----------------------------------


def test_an_undeclared_dtype_is_held_at_the_declared_one(make):
    """Otherwise the heap holds twice what the budget was charged."""

    def widen(chunk):
        chunk.data = chunk.data.astype("f8")
        return chunk

    ds = make(4, chunk_transforms=[widen])
    assert {b.arrays["x0"].dtype for b in ds.train} == {np.dtype("f4")}
    assert ds._pool.resident_bytes == _held(ds) == 4 * SPC * 45 * 45 * 4


def test_an_undeclared_shape_is_refused_even_where_it_would_broadcast(make):
    def mean(chunk):
        chunk.data = chunk.data.mean(axis=(1, 2), keepdims=True)
        return chunk

    with pytest.raises(ValueError, match="declared output"):
        list(make(4, chunk_transforms=[mean]).train)
