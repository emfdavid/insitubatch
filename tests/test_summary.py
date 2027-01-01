"""``describe()`` is a promise about what will happen before anything runs, so the tests
that matter are the ones that catch it *disagreeing with the engine*: a report that
predicts a budget the loader does not use, or stays quiet about a layout that will cost
2x, is worse than no report at all.
"""

from __future__ import annotations

import io

import numpy as np
import pytest
import zarr

from insitubatch import ensure_local_dir, obstore_store, open_geometries, split_by_chunk
from insitubatch.source import InSituDataset
from insitubatch.summary import (
    ALLOCATOR_RETENTION,
    MIN_GATHER_RUN_BYTES,
    describe,
    gather_run_bytes,
    print_summary,
    working_set_bytes,
)
from insitubatch.types import ArrayGeometry, SplitName


def _geom(shape, chunks, *, dtype="f4", sample_axis=0):
    return ArrayGeometry(
        path="v",
        shape=shape,
        chunks=chunks,
        dtype=np.dtype(dtype),
        sample_axis=sample_axis,
    )


def _write_tiled(tmp_path, *, n, spc, inner, inner_chunks, variables=("t2m",)):
    """A store whose *inner* axes are chunked too -- what the fixture cannot make, and the
    only shape in which a ragged grid or a multi-tile chunk exists at all."""
    url = f"file://{tmp_path}/tiled.zarr"
    ensure_local_dir(url)
    group = zarr.open_group(store=obstore_store(url, read_only=False), mode="w")
    for var in variables:
        arr = group.create_array(var, shape=(n, *inner), chunks=(spc, *inner_chunks), dtype="f4")
        arr[:] = np.zeros((n, *inner), dtype="f4")
    store = obstore_store(url)
    geoms = open_geometries(store, list(variables))
    return store, geoms, split_by_chunk(geoms[variables[0]])


def _dataset(write_zarr, *, variables=("t2m",), **kw):
    url, srcs = write_zarr(
        variables=variables, **{k: kw.pop(k) for k in ("n", "spc", "inner") if k in kw}
    )
    store = obstore_store(url)
    geoms = open_geometries(store, list(variables))
    manifest = split_by_chunk(geoms[variables[0]])
    return InSituDataset(store, manifest, geometries=geoms, **kw), srcs


# --- the run length is set by the innermost extent, which is the whole advice ---------


def test_gather_run_is_the_whole_tile_when_every_inner_axis_spans():
    g = _geom((8, 721, 1440), (1, 721, 1440))
    assert gather_run_bytes(g) == 721 * 1440 * 4


def test_gather_run_of_a_full_width_slab_is_the_row_block():
    # (k, W) tiles keep the last axis whole, so the run is k rows, not one.
    assert gather_run_bytes(_geom((8, 720, 1440), (1, 180, 1440))) == 180 * 1440 * 4


def test_gather_run_of_a_square_tile_is_one_row_of_the_tile():
    # The same bytes per tile as the slab above, and 1/180th the run: this is the pair
    # the short-run warning exists to separate.
    assert gather_run_bytes(_geom((8, 720, 1440), (1, 180, 360))) == 360 * 4


def test_gather_run_includes_the_first_partial_axis_when_everything_inside_it_spans():
    # 10 consecutive planes, each whole: the tile is one contiguous block of the batch,
    # so the run is the partial axis's chunk width too -- it stops *after* it, not before.
    g = _geom((8, 100, 100, 100), (1, 10, 100, 100))
    assert gather_run_bytes(g) == 10 * 100 * 100 * 4


def test_gather_run_follows_the_sample_axis_not_axis_zero():
    g = _geom((721, 1440, 8), (721, 360, 1), sample_axis=2)
    assert gather_run_bytes(g) == 360 * 4


# --- one formula, called twice: the report must not predict a budget the engine ignores


def test_report_reproduces_the_budget_the_engine_actually_chose(write_zarr):
    ds, _ = _dataset(write_zarr, n=96, spc=4, inner=(6, 6), block_chunks=2, batch_size=4)
    report = ds.describe()
    assert report["memory"]["working_set_bytes"] == ds.cache_budget_bytes
    assert report["memory"]["budget_is_automatic"] is True


def test_an_explicit_budget_is_not_reported_as_automatic(write_zarr):
    ds, _ = _dataset(
        write_zarr,
        n=96,
        spc=4,
        inner=(6, 6),
        block_chunks=2,
        batch_size=4,
        cache_budget_bytes=64 << 20,
    )
    report = ds.describe()
    assert report["config"]["cache_budget_bytes"] == 64 << 20
    assert report["memory"]["budget_is_automatic"] is False


def test_working_set_charges_the_padded_stored_chunk_not_the_logical_one():
    # 7x7 field on a 4x4 grid: four stored chunks, 64 elements held for 49 wanted.
    g = _geom((32, 7, 7), (4, 4, 4))
    manifest = split_by_chunk(g)
    padded = working_set_bytes(
        [g], [g], manifest, block_chunks=2, ref_spc=4, shuffle=True, assembles=False
    )
    assert padded == 2 * 2 * (4 * 64 * 4)


# --- the findings ---------------------------------------------------------------------


def _codes(report, subject=None):
    return [n["code"] for n in report["notes"] if subject in (None, n["subject"])]


def _tiled_dataset(tmp_path, **kw):
    """Square tiles: 8 elements per run, where the whole 16x16 field would be one of 1 KiB."""
    layout = {"n": 64, "spc": 4, "inner": (16, 16), "inner_chunks": (8, 8), **kw}
    store, geoms, manifest = _write_tiled(tmp_path, **layout)
    return InSituDataset(store, manifest, geometries=geoms, batch_size=4, block_chunks=1)


def test_short_gather_run_warns_on_a_square_tile(tmp_path):
    report = _tiled_dataset(tmp_path).describe()
    (note,) = [n for n in report["notes"] if n["code"] == "short-gather-run"]
    assert "gather costs" in note["message"]
    assert note["severity"] == "warn"
    assert note["subject"] == "t2m"
    assert report["variables"]["t2m"]["gather_run_bytes"] < MIN_GATHER_RUN_BYTES


def test_a_short_run_under_a_chunk_transform_is_charged_to_assembly(tmp_path):
    """The chunk is assembled before gather sees it, so gather copies whole fields."""
    store, geoms, manifest = _write_tiled(
        tmp_path, n=64, spc=4, inner=(16, 16), inner_chunks=(8, 8)
    )
    ds = InSituDataset(
        store, manifest, geometries=geoms, batch_size=4, chunk_transforms=[lambda c: c]
    )
    (note,) = [n for n in ds.describe()["notes"] if n["code"] == "short-gather-run"]
    assert "assembling a chunk for chunk_transform" in note["message"]
    assert "gather costs" not in note["message"]


def test_a_long_run_is_not_flagged(write_zarr):
    ds, _ = _dataset(write_zarr, n=64, spc=4, inner=(4, 512), batch_size=4, block_chunks=2)
    assert "short-gather-run" not in _codes(ds.describe())


def test_ragged_grid_is_reported_with_the_multiplier_it_costs(tmp_path):
    # 7x7 field on a 4x4 grid: four stored chunks, 64 elements held for the 49 wanted.
    store, geoms, manifest = _write_tiled(tmp_path, n=32, spc=4, inner=(7, 7), inner_chunks=(4, 4))
    ds = InSituDataset(store, manifest, geometries=geoms, batch_size=4, block_chunks=2)
    report = ds.describe()
    v = report["variables"]["t2m"]
    assert v["stored_chunks_per_chunk"] == 4
    assert v["ragged_multiplier"] == pytest.approx(64 / 49)
    assert v["slot_bytes"] == 4 * 64 * 4
    (note,) = [n for n in report["notes"] if n["code"] == "ragged-grid"]
    assert note["severity"] == "note"
    assert "1.306x" in note["message"]


def test_a_dividing_grid_is_not_called_ragged(tmp_path):
    store, geoms, manifest = _write_tiled(tmp_path, n=32, spc=4, inner=(8, 8), inner_chunks=(4, 4))
    ds = InSituDataset(store, manifest, geometries=geoms, batch_size=4, block_chunks=2)
    report = ds.describe()
    assert report["variables"]["t2m"]["ragged_multiplier"] == 1.0
    assert "ragged-grid" not in _codes(report)
    assert "single-inner-fat-chunk" not in _codes(report)


def test_variables_and_views_sharing_a_finding_get_one_note(tmp_path):
    """#96: a layout belongs to the stored array, so a shifted view has no note of its own, and
    arrays laid out alike share one rather than repeating the paragraph per variable."""
    store, geoms, _ = _write_tiled(
        tmp_path, n=160, spc=4, inner=(15, 15), inner_chunks=(8, 8), variables=("t2m", "u10")
    )
    ds = InSituDataset(
        store,
        split_by_chunk(geoms["t2m"]),
        geometries={**geoms, "target": geoms["t2m"].shift(4)},
        batch_size=4,
        block_chunks=2,
    )
    report = ds.describe()
    assert _codes(report) == ["short-gather-run", "ragged-grid"]
    assert {n["subject"] for n in report["notes"]} == {"t2m, u10, target"}
    text = _render(ds)
    assert text.count("contiguous run per write") == 1
    assert "[t2m, u10, target]" in text


def test_different_layouts_keep_their_own_notes(tmp_path):
    """Same code, different numbers: grouping them would print one array's sizes for both."""
    url = f"file://{tmp_path}/two.zarr"
    ensure_local_dir(url)
    group = zarr.open_group(store=obstore_store(url, read_only=False), mode="w")
    for name, side in (("a", 6), ("b", 8)):
        group.create_array(
            name, shape=(64, side, side), chunks=(4, side // 2, side // 2), dtype="f4"
        )
    store = obstore_store(url)
    geoms = open_geometries(store, ["a", "b"])
    ds = InSituDataset(
        store, split_by_chunk(geoms["a"]), geometries=geoms, batch_size=4, block_chunks=2
    )
    runs = [n for n in ds.describe()["notes"] if n["code"] == "short-gather-run"]
    assert [n["subject"] for n in runs] == ["a", "b"]
    assert runs[0]["message"] != runs[1]["message"]


@pytest.mark.parametrize(("chunks_of_budget", "fires"), [(128, True), (129, False)])
def test_coupled_concurrency_is_a_finding_only_when_it_is_material(
    write_zarr, chunks_of_budget, fires
):
    """32 reads in flight are a quarter of a 128-chunk budget, and just under of a 129 one."""
    chunk = 4 * 32 * 32 * 4
    ds, _ = _dataset(
        write_zarr,
        n=160,
        spc=4,
        inner=(32, 32),
        batch_size=4,
        block_chunks=2,
        max_inflight=32,
        cache_budget_bytes=chunks_of_budget * chunk,
    )
    assert ("single-inner-fat-chunk" in _codes(ds.describe())) is fires


@pytest.mark.parametrize(("width", "fires"), [(512, True), (511, False)])
def test_coupled_concurrency_is_a_finding_only_when_the_field_can_be_split(
    write_zarr, width, fires
):
    """The advice is to inner-chunk. Half of a 2 KiB field is still a 1 KiB run; half of less
    would follow this note straight into the short-gather-run one."""
    ds, _ = _dataset(write_zarr, n=64, spc=4, inner=(width,), batch_size=4, block_chunks=2)
    report = ds.describe()
    assert report["variables"]["t2m"]["stored_chunks_per_chunk"] == 1
    assert ("single-inner-fat-chunk" in _codes(report)) is fires


def test_block_chunks_widened_is_reported_against_what_was_asked_for(write_zarr):
    ds, _ = _dataset(write_zarr, n=128, spc=2, inner=(4, 4), batch_size=16, block_chunks=1)
    report = ds.describe()
    assert report["config"]["block_chunks_requested"] == 1
    assert report["config"]["block_chunks"] > 1
    assert "block-chunks-widened" in _codes(report, subject="config")


def test_variable_findings_come_before_global_ones(write_zarr):
    ds, _ = _dataset(write_zarr, n=128, spc=2, inner=(32, 32), batch_size=16, block_chunks=1)
    subjects = [n["subject"] for n in ds.describe()["notes"]]
    assert "t2m" in subjects and "config" in subjects
    assert subjects.index("config") > max(i for i, s in enumerate(subjects) if s == "t2m")


def test_the_always_true_facts_are_not_notes(write_zarr):
    # They hold for every dataset; a note that always fires trains people to skip the
    # section, so they are footnotes on the memory block instead.
    ds, _ = _dataset(write_zarr, n=64, spc=4, inner=(6, 6), batch_size=4, block_chunks=2)
    codes = _codes(ds.describe())
    assert "allocator-retention" not in codes
    assert "budget-sized-for-one-iteration" not in codes


# --- the memory block -------------------------------------------------------------------


def test_estimated_peak_applies_the_measured_retention_factor(write_zarr):
    ds, _ = _dataset(write_zarr, n=64, spc=4, inner=(6, 6), batch_size=4, block_chunks=2)
    mem = ds.describe()["memory"]
    assert mem["accounted_bytes"] == (
        mem["residency_bytes"] + mem["inflight_bytes"] + mem["queue_bytes"] + mem["scratch_bytes"]
    )
    assert mem["estimated_peak_bytes"] == int(mem["accounted_bytes"] * ALLOCATOR_RETENTION)
    assert mem["estimated_peak_bytes"] > mem["accounted_bytes"]


def test_the_in_flight_row_says_what_limits_it(write_zarr):
    small = {"n": 64, "spc": 4, "inner": (6, 6), "batch_size": 4, "block_chunks": 2}  # 16 chunks
    ds, _ = _dataset(write_zarr, **small, max_inflight=16)
    assert "max_inflight x stored chunk" in _render(ds)
    ds, _ = _dataset(write_zarr, **small, max_inflight=17)
    assert "all 16 stored chunks the splits read, fewer than max_inflight" in _render(ds)


def test_in_flight_memory_fills_the_largest_chunks_first(tmp_path):
    """Two arrays of 4 chunks, one four times the other, and permits for six of the eight."""
    url = f"file://{tmp_path}/two.zarr"
    ensure_local_dir(url)
    group = zarr.open_group(store=obstore_store(url, read_only=False), mode="w")
    for name, side in (("small", 8), ("big", 16)):
        group.create_array(name, shape=(16, side, side), chunks=(4, side, side), dtype="f4")
    store = obstore_store(url)
    geoms = open_geometries(store, ["small", "big"])
    manifest = split_by_chunk(geoms["small"], fractions=(1.0, 0.0, 0.0))
    ds = InSituDataset(store, manifest, geometries=geoms, batch_size=4, max_inflight=6)
    big, small = 4 * 16 * 16 * 4, 4 * 8 * 8 * 4
    assert ds.describe()["memory"]["inflight_bytes"] == 4 * big + 2 * small


def test_the_batch_queue_row_says_it_cannot_see_batch_transforms(write_zarr):
    ds, _ = _dataset(write_zarr, n=64, spc=4, batch_size=4)
    assert "before batch_transforms" not in _render(ds)
    ds, _ = _dataset(write_zarr, n=64, spc=4, batch_size=4, batch_transforms=[lambda b: b])
    assert "(prefetch_depth + 1) x batch, before batch_transforms" in _render(ds)


def test_concurrent_iterations_multiply_residency_only(write_zarr):
    ds, _ = _dataset(write_zarr, n=64, spc=4, inner=(6, 6), batch_size=4, block_chunks=2)
    one, two = ds.describe()["memory"], ds.describe(iterations=2)["memory"]
    assert two["residency_bytes"] == 2 * one["residency_bytes"]
    assert two["inflight_bytes"] == one["inflight_bytes"]
    assert two["queue_bytes"] == one["queue_bytes"]


def test_iterations_must_be_at_least_one(write_zarr):
    ds, _ = _dataset(write_zarr, n=64, spc=4, inner=(6, 6), batch_size=4, block_chunks=2)
    with pytest.raises(ValueError, match="iterations must be >= 1"):
        ds.describe(iterations=0)


def test_describe_opens_nothing(write_zarr, monkeypatch):
    ds, _ = _dataset(write_zarr, n=64, spc=4, inner=(6, 6), batch_size=4, block_chunks=2)

    def boom(*a, **k):
        raise AssertionError("describe() must not touch the store")

    monkeypatch.setattr(type(ds.store), "get", boom, raising=False)
    ds.describe()


# --- rendering ---------------------------------------------------------------------------


def _render(ds, **kw):
    buf = io.StringIO()
    ds.print_summary(file=buf, **kw)
    return buf.getvalue()


def test_rendering_carries_the_numbers_and_the_footnotes(tmp_path):
    text = _render(_tiled_dataset(tmp_path))
    assert "variables" in text and "t2m" in text
    assert "ESTIMATED" in text
    assert f"accounted x {ALLOCATOR_RETENTION}" in text
    assert "Sized for ONE iteration" in text
    assert "warnings" in text  # the short gather run on 8x8 tiles


def test_the_one_iteration_footnote_goes_away_when_you_asked_for_more(write_zarr):
    ds, _ = _dataset(write_zarr, n=64, spc=4, inner=(6, 6), batch_size=4, block_chunks=2)
    assert "Sized for ONE iteration" not in _render(ds, iterations=3)
    assert "3 concurrent iteration" in _render(ds, iterations=3)


def test_short_runs_render_in_bytes_and_big_ones_in_binary_units(write_zarr):
    ds, _ = _dataset(write_zarr, n=64, spc=4, inner=(6, 6), batch_size=4, block_chunks=2)
    assert "gather run 144 B" in _render(ds)
    big, _ = _dataset(write_zarr, n=64, spc=1, inner=(512, 512), batch_size=4, block_chunks=2)
    assert "gather run 1.0 MiB" in _render(big)


def test_print_summary_takes_a_report(write_zarr):
    ds, _ = _dataset(write_zarr, n=64, spc=4, inner=(6, 6), batch_size=4, block_chunks=2)
    buf = io.StringIO()
    print_summary(describe(ds), file=buf)
    assert buf.getvalue() == _render(ds)


def test_two_variables_each_get_their_own_block(write_zarr):
    ds, _ = _dataset(
        write_zarr,
        variables=("t2m", "u10"),
        n=64,
        spc=4,
        inner=(6, 6),
        batch_size=4,
        block_chunks=2,
    )
    text = _render(ds)
    assert "  t2m\n" in text and "  u10\n" in text
    assert ds.describe()["config"]["n_chunks"] == {"t2m": 16, "u10": 16}


def test_split_chunk_counts_are_reported(write_zarr):
    ds, _ = _dataset(write_zarr, n=64, spc=4, inner=(6, 6), batch_size=4, block_chunks=2)
    cfg = ds.describe()["config"]
    assert sum(cfg["split_chunks"].values()) == 16
    assert cfg["split_chunks"][SplitName.TRAIN.value] > 0


# -- ArrayGeometry.chunk_bytes ------------------------------------------------
#
# The number a user needs before choosing a budget, and the one they get wrong by hand:
# residency is whole stored *tiles*, which on a gridded inner axis exceeds the logical
# chunk. These tests exist to keep the property and the pool's charge from drifting --
# a helper that reports less than the engine charges is worse than no helper.


def test_chunk_bytes_is_the_logical_chunk_when_the_inner_axes_are_not_gridded() -> None:
    """One tile per chunk, so tiles and logical chunk agree: 8 x 4 x 5 x 4 bytes."""
    g = _geom((80, 4, 5), (8, 4, 5))
    assert g.chunk_bytes == 8 * 4 * 5 * 4


def test_chunk_bytes_counts_edge_tiles_whole() -> None:
    """A grid that does not divide the array evenly still stores full-size edge chunks.

    721 rows chunked at 180 occupy 900, and the pool does not clip them -- so the honest
    answer is bigger than ``sample_chunk_size * prod(inner_shape) * itemsize``, which is
    what a user computing this by hand writes down.
    """
    g = _geom((16, 721, 8), (8, 180, 8))
    naive = 8 * 721 * 8 * 4
    assert g.chunk_bytes == 5 * (8 * 180 * 8) * 4  # ceil(721/180) == 5 tiles, kept whole
    assert g.chunk_bytes > naive


def test_chunk_bytes_is_what_the_pool_charges() -> None:
    """The anti-drift assertion, and the reason the property is worth having.

    ``slot_charge_bytes`` is the single rule for sizing and charging; this helper must be
    the same number for the no-transform case, or documenting it teaches users to
    under-provision.
    """
    from insitubatch.pool import slot_charge_bytes

    for shape, chunks in [((80, 4, 5), (8, 4, 5)), ((16, 721, 8), (8, 180, 8)), ((9, 3), (4, 2))]:
        g = _geom(shape, chunks)
        assert g.chunk_bytes == slot_charge_bytes(g, g, assembles=False)


def test_chunk_bytes_does_not_vary_with_the_final_short_chunk() -> None:
    """A short *outer* chunk is still one axis-0 stored chunk, stored whole -- so the
    per-chunk cost is one number, which is what makes a property the right shape for it.
    """
    g = _geom((9, 3), (4, 2))  # 9 samples in chunks of 4: the last holds 1
    assert g.n_chunks == 3
    assert g.chunk_bytes == 2 * (4 * 2) * 4


# --- the residency floor is sized by the offsets, not by the distance between them ------


def test_sparse_leads_cost_what_they_read_not_the_distance_between_them():
    """Two forecast leads are two reads, however far apart they sit.

    The floor was derived from `max(offset) - min(offset)`, so `{0, 240}` on a
    one-sample-per-chunk store reserved for a 240-wide window -- against the two chunks an
    anchor genuinely needs. Sizing by the span makes the budget a function of *which*
    leads you train on rather than *how many*, and an explicit budget covering the real
    need is then rejected as below the floor (#27).
    """
    g = _geom((256, 4, 4), (1, 4, 4))
    manifest = split_by_chunk(g)

    def floor(offsets):
        geoms = [g.shift(o) for o in offsets]
        return working_set_bytes(
            geoms, geoms, manifest, block_chunks=4, ref_spc=1, shuffle=False, assembles=False
        )

    assert floor([0, 24]) == floor([0, 240]), "the span must not enter the floor"
    assert floor([0, 24, 48]) == floor([0, 24, 2400]), "nor with more leads"
    # and more leads *do* cost more -- the count is what matters
    assert floor([0, 24, 48]) > floor([0, 24])


def test_an_offset_that_straddles_a_chunk_boundary_costs_two_chunks():
    """`spc=4`: a shift of a whole chunk reads one, a shift inside one reads two.

    The control for the test above -- if the floor ignored offsets entirely it would also
    be span-independent, and would under-provision every misaligned window.
    """
    g = _geom((256, 4, 4), (4, 4, 4))
    manifest = split_by_chunk(g)

    def floor(offset):
        geoms = [g.shift(offset)]
        return working_set_bytes(
            geoms, geoms, manifest, block_chunks=4, ref_spc=4, shuffle=False, assembles=False
        )

    assert floor(4) == floor(0), "a whole-chunk shift stays within one chunk per anchor"
    assert floor(2) == 2 * floor(0), "a shift inside a chunk straddles exactly one boundary"


def test_a_variable_chunked_finer_than_the_reference_is_not_widened_by_the_span():
    """The same defect lived in the non-uniform-spc branch as `samples + span`.

    A shift moves *which* of a variable's chunks are read, not how many, so the window it
    covers is the same width wherever it starts.
    """
    coarse = _geom((256, 4, 4), (8, 4, 4))
    fine = _geom((256, 4, 4), (2, 4, 4))
    manifest = split_by_chunk(coarse)

    def floor(offset):
        geoms = [coarse, fine.shift(offset)]
        return working_set_bytes(
            geoms, geoms, manifest, block_chunks=4, ref_spc=8, shuffle=False, assembles=False
        )

    assert floor(240) == floor(8), "a distant lead costs the same as a near one"


def test_windowed_views_of_one_array_are_charged_once():
    """Three leads on one array hold one slot per chunk between them, not three.

    The pool keys slots by `(path, chunk)` and the planner collapses several windowed
    views of one array into a single fetch, so charging the whole-split clamp per view
    tripled the estimate for the case windows exist for.
    """
    g = _geom((256, 4, 4), (4, 4, 4))
    manifest = split_by_chunk(g)

    def other(path):
        return ArrayGeometry(path=path, shape=(256, 4, 4), chunks=(4, 4, 4), dtype=np.dtype("f4"))

    # Both arms are windowed with the same offsets, so both hit the whole-split clamp and
    # the only difference is how many distinct arrays those offsets read.
    aliased = [g.shift(0), g.shift(4), g.shift(8)]  # one path, three views
    distinct = [g.shift(0), other("u10").shift(4), other("v10").shift(8)]

    def floor(geoms):
        return working_set_bytes(
            geoms, geoms, manifest, block_chunks=4, ref_spc=4, shuffle=True, assembles=False
        )

    assert floor(aliased) < floor(distinct), "aliased views must not be charged three times"


def test_the_windowed_clamp_reaches_past_the_split_edges():
    """A lead reads chunks the split does not contain, so the clamp must cover them.

    Sizing the clamp to the split alone under-provisions the sparse-lead case -- measured
    at a floor of 1,638 against a live set of 1,711 -- and an under-sized floor starves
    mid-epoch, which is the failure this floor exists to prevent.
    """
    g = _geom((256, 4, 4), (1, 4, 4))
    manifest = split_by_chunk(g)
    near = [g.shift(0), g.shift(1)]
    far = [g.shift(0), g.shift(64)]

    def floor(geoms):
        return working_set_bytes(
            geoms, geoms, manifest, block_chunks=4, ref_spc=1, shuffle=True, assembles=False
        )

    assert floor(far) > floor(near), "a wider reach touches more chunks and must be sized for"


# -- a split that holds chunks and can still draw nothing --------------------


def _windowed_report(write_zarr, *, n, spc, horizon, fractions=(0.8, 0.1, 0.1)):
    url, _ = write_zarr(n=n, spc=spc, inner=(4, 4))
    base = open_geometries(obstore_store(url))["t2m"]
    geoms = {"now": base, "target": base.shift(horizon)}
    ds = InSituDataset(
        obstore_store(url),
        split_by_chunk(base, fractions=fractions),
        geometries=geoms,
        batch_size=4,
    )
    try:
        return ds.describe()
    finally:
        ds.close()


def test_drawable_samples_counts_anchors_not_chunks(write_zarr) -> None:
    """A windowed split can hold chunks and draw nothing, which chunk counts cannot show.

    The target reads `anchor + horizon`, so anchors within `horizon` of the array's end are
    dropped. A split lying entirely in that tail keeps its chunks and yields no batches --
    the same symptom as a split that rounded to zero chunks, and a different cause.
    """
    report = _windowed_report(write_zarr, n=256, spc=48, horizon=24)
    cfg = report["config"]

    assert cfg["split_chunks"]["val"] == 1, "the split does have a chunk"
    assert cfg["drawable_samples"]["val"] == 0, "and cannot draw a single anchor from it"
    assert cfg["drawable_samples"]["train"] > 0


def test_a_split_that_cannot_draw_is_a_warning(write_zarr) -> None:
    report = _windowed_report(write_zarr, n=256, spc=48, horizon=24)

    notes = [n for n in report["notes"] if n["code"] == "split-yields-nothing"]
    assert [n["subject"] for n in notes] == ["val"]
    assert notes[0]["severity"] == "warn"
    assert "dropped by the window" in notes[0]["message"]


def test_a_split_asked_to_be_empty_is_not_a_warning(write_zarr) -> None:
    """The control: `fractions=(1.0, 0.0, 0.0)` is an ordinary request, not a finding.

    Warning about it would fire on the most common configuration in the examples and teach
    everyone to skip the notes section.
    """
    report = _windowed_report(write_zarr, n=256, spc=48, horizon=24, fractions=(1.0, 0.0, 0.0))

    assert report["config"]["split_chunks"]["val"] == 0
    assert not [n for n in report["notes"] if n["code"] == "split-yields-nothing"]


def test_an_unwindowed_split_draws_every_sample_it_holds(write_zarr) -> None:
    """The other control: with no window nothing is dropped, so chunks and anchors agree."""
    url, _ = write_zarr(n=256, spc=48, inner=(4, 4))
    base = open_geometries(obstore_store(url))["t2m"]
    ds = InSituDataset(
        obstore_store(url),
        split_by_chunk(base, fractions=(0.8, 0.1, 0.1)),
        geometries={"t2m": base},
        batch_size=4,
    )
    try:
        report = ds.describe()
        cfg = report["config"]
        assert not [n for n in report["notes"] if n["code"] == "split-yields-nothing"]
    finally:
        ds.close()

    for name in cfg["split_chunks"]:
        expected = sum(len(base.samples_in_chunk(c)) for c in ds.manifest.chunks[name])
        assert cfg["drawable_samples"][name] == expected, name
