"""Can the layout follow the advice ``describe()`` gives it?

A note is worth printing only if acting on it helps. So each layout in the grid is rewritten the
way its notes ask, and described again: the note must be gone, and following it must not have
raised a different one. Geometry only, so nothing here depends on timing.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, replace

import pytest
import zarr
from zarr.storage import MemoryStore

from insitubatch import DatasetReport, InSituDataset, open_geometries, split_by_chunk


@dataclass(frozen=True)
class Layout:
    field: tuple[int, ...]  # one sample's shape
    inner: tuple[int, ...]  # the stored chunk's extent in it
    n: int = 256
    spc: int = 8
    horizon: int = 0  # a second view this many samples ahead


LAYOUTS = {
    "scalar": Layout((), ()),
    "short-vector": Layout((10,), (10,)),
    "short-vector-split": Layout((10,), (5,)),
    "long-vector": Layout((4096,), (4096,)),
    "long-vector-split": Layout((4096,), (128,)),
    "tiny-field": Layout((4, 4), (4, 4)),
    "field": Layout((64, 64), (64, 64)),
    "slabs": Layout((64, 256), (16, 256)),
    "one-row-slabs": Layout((64, 32), (1, 32)),
    "square-tiles": Layout((64, 256), (16, 64)),
    "ragged": Layout((60, 256), (16, 256)),
    "ragged-square": Layout((60, 250), (16, 64)),
    "levels": Layout((8, 64, 64), (1, 64, 64)),
    "levels-tiled": Layout((8, 64, 64), (1, 16, 16)),
    "few-chunks": Layout((64, 64), (64, 64), n=16),
    "one-chunk": Layout((64, 64), (64, 64), n=8),
    "one-sample-chunks": Layout((64, 64), (64, 64), n=64, spc=1),
    "windowed": Layout((64, 64), (64, 64), horizon=6),
    "windowed-tiles": Layout((64, 256), (16, 64), horizon=24),
}


def _dataset(layout: Layout, **kw) -> InSituDataset:
    store = MemoryStore()
    zarr.open_group(store, mode="w").create_array(
        "v",
        shape=(layout.n, *layout.field),
        chunks=(layout.spc, *layout.inner),
        dtype="f4",
        compressors=None,
    )[:] = 0
    geoms = open_geometries(store)
    if layout.horizon:
        geoms = {"v": geoms["v"], "ahead": geoms["v"].shift(layout.horizon)}
    manifest = split_by_chunk(geoms["v"], fractions=(1.0, 0.0, 0.0))
    kw = {"batch_size": 8, "block_chunks": 8, **kw}
    return InSituDataset(store, manifest, geometries=geoms, **kw)


def _describe(layout: Layout, **kw) -> DatasetReport:
    ds = _dataset(layout, **kw)
    try:
        return ds.describe()
    finally:
        ds.close()


def _codes(report: DatasetReport) -> set[str]:
    return {n["code"] for n in report["notes"]}


def _whole_field(layout: Layout) -> Layout:
    return replace(layout, inner=layout.field)


def _full_width(layout: Layout) -> Layout:
    """Fill the chunk from the last axis inward until its run is long enough."""
    inner = list(layout.inner)
    for axis in reversed(range(len(inner))):
        inner[axis] = layout.field[axis]
        if "short-gather-run" not in _codes(_describe(replace(layout, inner=tuple(inner)))):
            break
    return replace(layout, inner=tuple(inner))


def _halve_outer_axis(layout: Layout) -> Layout:
    """Inner-chunk the field along its first axis that can be split."""
    inner = list(layout.inner)
    axis = next((i for i, extent in enumerate(inner) if extent > 1), None)
    if axis is None:
        pytest.fail("told to inner-chunk a field that has nothing to split")
    inner[axis] = -(-inner[axis] // 2)
    return replace(layout, inner=tuple(inner))


FOLLOW = {
    "short-gather-run": _full_width,
    "ragged-grid": _whole_field,
    "single-inner-fat-chunk": _halve_outer_axis,
}
# Joining chunks to lengthen the run, or to divide the field, can leave one chunk per field,
# and then the trade-off that layout makes is worth stating. The reverse is not true.
TRADE_OFF = {"single-inner-fat-chunk"}


@pytest.mark.parametrize("transform", [False, True], ids=["plain", "chunk_transform"])
@pytest.mark.parametrize("name", LAYOUTS)
def test_following_a_note_settles_it(name, transform):
    layout = LAYOUTS[name]
    kw = {"chunk_transforms": [lambda c: c]} if transform else {}
    before = _codes(_describe(layout, **kw))
    for code in before:
        assert code in FOLLOW, f"{code}: say here how a layout follows this note"
        after = _codes(_describe(FOLLOW[code](layout), **kw))
        assert code not in after, f"followed {code} on {name}, and it is still there"
        new = after - before
        assert not new - TRADE_OFF, f"following {code} on {name} raised {new}"
        if code in TRADE_OFF:
            assert not new, f"following {code} on {name} raised {new}"


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("scalar", set()),
        ("short-vector", set()),
        ("short-vector-split", {"short-gather-run"}),
        ("tiny-field", set()),
        ("field", {"single-inner-fat-chunk"}),
        ("slabs", set()),
        ("one-row-slabs", {"short-gather-run"}),
        ("square-tiles", {"short-gather-run"}),
        ("ragged", {"ragged-grid"}),
        ("ragged-square", {"ragged-grid", "short-gather-run"}),
    ],
)
def test_the_notes_each_layout_gets(name, expected):
    """The control on the test above, which a report that never says anything would pass."""
    assert _codes(_describe(LAYOUTS[name])) == expected


def test_the_grid_reaches_every_layout_note():
    seen = set(itertools.chain.from_iterable(_codes(_describe(x)) for x in LAYOUTS.values()))
    assert seen == set(FOLLOW)


# -- memory in flight --------------------------------------------------------------


@pytest.mark.parametrize("name", LAYOUTS)
@pytest.mark.parametrize("max_inflight", [1, 512])
def test_a_real_pass_never_has_more_in_flight_than_described(name, max_inflight):
    """The bound holds whatever the timing: a pass reads each stored chunk at most once here."""
    ds = _dataset(LAYOUTS[name], max_inflight=max_inflight)
    try:
        for _ in ds.train:
            pass
        report = ds.describe()
        assert ds.last_pass is not None
        peak = ds.last_pass.depths.inflight_peak
        tile = report["variables"]["v"]["stored_chunk_bytes"]
        assert peak * tile <= report["memory"]["inflight_bytes"]
    finally:
        ds.close()


def test_in_flight_memory_stops_at_the_chunks_that_exist():
    ten = Layout((64, 64), (64, 64), n=80)
    chunk = 8 * 64 * 64 * 4
    assert _describe(ten, max_inflight=4)["memory"]["inflight_bytes"] == 4 * chunk
    assert _describe(ten, max_inflight=512)["memory"]["inflight_bytes"] == 10 * chunk
    # A shifted view reads the same array, so it adds no chunks.
    windowed = replace(ten, horizon=6)
    assert _describe(windowed, max_inflight=512)["memory"]["inflight_bytes"] == 10 * chunk
    # Four tiles to a chunk: forty to read, each a quarter of the size.
    tiled = replace(ten, inner=(32, 32))
    assert _describe(tiled, max_inflight=32)["memory"]["inflight_bytes"] == 32 * chunk // 4
    assert _describe(tiled, max_inflight=512)["memory"]["inflight_bytes"] == 10 * chunk


def test_permits_without_chunks_do_not_make_a_layout_material():
    """Ten chunks are under a quarter of a 41-chunk budget, however many permits there are."""
    ten = Layout((64, 64), (64, 64), n=80)
    chunk = 8 * 64 * 64 * 4
    kw = {"max_inflight": 512, "block_chunks": 2}
    assert "single-inner-fat-chunk" in _codes(_describe(ten, cache_budget_bytes=40 * chunk, **kw))
    assert not _codes(_describe(ten, cache_budget_bytes=41 * chunk, **kw))
