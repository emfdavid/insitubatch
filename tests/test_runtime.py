"""Runtime observability: the counters, and the stage they accuse.

The attribution rule is tested on constructed :class:`PassStats` rather than by trying to
provoke each bottleneck against a real store: a test that has to make the store slow to
assert "store-bound" is testing the fixture. The integration tests below check the wiring
-- that the numbers arrive, are attributed to the right thread, and survive teardown.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
from dataclasses import replace
from typing import get_args

import numpy as np
import pytest
from zarr.testing.store import LatencyStore

from insitubatch import (
    Depths,
    InSituDataset,
    PassStats,
    StageTimes,
    bottleneck,
    obstore_store,
    open_geometries,
    split_by_chunk,
)
from insitubatch.runtime import (
    DOMINANT,
    FULL_ENOUGH,
    PARKED_ENOUGH,
    SEPARATION,
    STARVED_ENOUGH,
    Occupancy,
    Stage,
    StatsCollector,
    format_pass,
)


def _stats(**kw) -> PassStats:
    """A PassStats with sane defaults, so each test states only what it is about."""
    depths = Depths(**kw.pop("depths", {}))
    times = _times(**kw.pop("times", {}))
    return PassStats(split="train", epoch=0, depths=depths, times=times, **kw)


def _times(**kw) -> StageTimes:
    """Stage times for a pass doing one thing at a time, from the stage costs alone.

    Then wall time equals CPU time, and the producer waited out everything upstream of it. A
    test about overlap, or about time spent waiting, states the wall-clock fields itself.
    """
    kw.setdefault("decode_busy_s", kw.get("decode_s", 0.0) + kw.get("assemble_s", 0.0))
    kw.setdefault("gather_busy_s", kw.get("gather_s", 0.0))
    kw.setdefault("batch_transform_busy_s", kw.get("batch_transform_s", 0.0))
    upstream = ("fetch_busy_s", "decode_busy_s", "admission_parked_s")
    kw.setdefault("chunk_wait_s", sum(kw.get(f, 0.0) for f in upstream))
    return StageTimes(**kw)


# -- the attribution rule ---------------------------------------------------------


def test_no_samples_is_unknown_not_a_guess():
    stage, why = bottleneck(_stats())
    assert stage == "unknown"
    assert "no consumer samples" in why


def test_a_fed_queue_blames_the_consumer():
    # The desired steady state: the loader kept up, so the training step is the constraint.
    stats = _stats(
        depths={
            "batch_queue_capacity": 2,
            "batch_queue_samples": 100,
            "batch_queue_full_enough": 90,
            "batch_queue_empty": 2,
        }
    )
    stage, why = bottleneck(stats)
    assert stage == "consumer"
    assert "desired steady state" in why


def test_a_fed_queue_does_not_blame_a_loop_body_that_does_nothing():
    """`for batch in ds.train: pass` has no training step to be the constraint.

    The fed-queue verdict reads a full queue as "the loader kept up, so your training step
    is the constraint". That is the right reading only when there *is* a training step. A
    loop with no body takes batches as fast as they are produced, and whether the queue
    still looks fed is a matter of how the producer threads happen to interleave -- on a
    free-threaded build a GIL-releasing transform runs alongside the consumer and the queue
    can stay fed with a loop body of 19 microseconds.

    Telling that caller to look at their training step sends them to tune a knob they do
    not have, and the verdict flips run to run on identical code. An idle consumer is known
    before the queue is consulted, so it is answered first.
    """
    stats = _stats(
        wall_s=0.41,
        depths={
            "batch_queue_capacity": 2,
            "batch_queue_samples": 10,
            "batch_queue_full_enough": 9,  # fed, by the accident of interleaving
            "batch_queue_empty": 1,
        },
        times={"assemble_s": 0.37, "decode_s": 0.011, "consumer_s": 0.000019},
    )
    assert stats.consumer_idle, "the fixture must be the no-training-step case"

    stage, why = bottleneck(stats)

    assert stage == "decode", why
    assert "training step is the constraint" not in why


def test_a_fed_queue_still_blames_a_consumer_that_is_doing_work():
    """The control: a real training step keeps the fed-queue verdict.

    Without this, answering the idle case first could quietly swallow the state the whole
    rule exists to recognise -- the loader keeping up with a caller who is genuinely busy.
    """
    stats = _stats(
        wall_s=1.0,
        depths={
            "batch_queue_capacity": 2,
            "batch_queue_samples": 100,
            "batch_queue_full_enough": 90,
            "batch_queue_empty": 2,
        },
        times={"assemble_s": 0.05, "consumer_s": 0.8},
    )
    assert not stats.consumer_idle

    stage, why = bottleneck(stats)

    assert stage == "consumer"
    assert "desired steady state" in why


def test_rare_starvation_is_noise_not_a_bottleneck():
    stats = _stats(
        depths={"batch_queue_capacity": 2, "batch_queue_samples": 100, "batch_queue_empty": 5},
        times={"fetch_busy_s": 99.0},
    )
    # Even with a huge fetch total, 5% starvation does not justify accusing the store.
    assert bottleneck(stats)[0] == "unknown"


@pytest.mark.parametrize(
    ("field", "expected"),
    [
        ("admission_parked_s", "residency"),
        ("fetch_busy_s", "store"),
        ("decode_s", "decode"),
        ("assemble_s", "decode"),
        ("gather_s", "gather"),
        ("batch_transform_s", "gather"),
    ],
)
def test_a_starved_queue_accuses_the_dominant_stage(field, expected):
    starved = {"batch_queue_capacity": 2, "batch_queue_samples": 100, "batch_queue_empty": 90}
    stats = _stats(depths=starved, times={field: 10.0})
    assert bottleneck(stats)[0] == expected


def test_residency_starvation_is_distinguishable_from_slow_storage():
    """The row with no counterpart in LanceDB's model, and the one we most need.

    A budget-starved loader and slow storage present identically -- an empty batch queue --
    and want opposite fixes. Only `admission_parked_s` separates them.
    """
    starved = {"batch_queue_capacity": 2, "batch_queue_samples": 100, "batch_queue_empty": 90}
    storage = _stats(depths=starved, times={"fetch_busy_s": 10.0, "admission_parked_s": 0.1})
    budget = _stats(depths=starved, times={"fetch_busy_s": 0.1, "admission_parked_s": 10.0})
    assert bottleneck(storage)[0] == "store"
    assert bottleneck(budget)[0] == "residency"
    assert "cache_budget_bytes" in bottleneck(budget)[1]


def test_a_spread_cost_admits_it_rather_than_picking_one():
    """No stage dominant -> "unknown". A confident wrong answer tunes the wrong knob."""
    starved = {"batch_queue_capacity": 2, "batch_queue_samples": 100, "batch_queue_empty": 90}
    even = dict.fromkeys(("fetch_busy_s", "decode_s", "gather_s"), 1.0)
    stage, why = bottleneck(_stats(depths=starved, times=even))
    assert stage == "unknown"
    assert "spread" in why


def test_two_near_tied_stages_are_reported_as_a_tie():
    """Both clear DOMINANT and are 2% apart, so neither is *the* answer.

    Ranking on dominance alone, the winner is decided by tie-break order -- a coin flip
    wearing a diagnosis. (Residency is the one exception, and has its own test: parking is
    backpressure, so it yields rather than ties.)
    """
    starved = {"batch_queue_capacity": 2, "batch_queue_samples": 100, "batch_queue_empty": 100}
    stats = _stats(depths=starved, times={"fetch_busy_s": 10.2, "decode_s": 10.0})
    stage, why = bottleneck(stats)
    assert stage == "unknown"
    assert "store" in why and "decode" in why
    assert "Address them together" in why


def test_a_stage_does_not_lose_to_itself():
    """decode and gather each have two timers; they must be summed before ranking."""
    starved = {"batch_queue_capacity": 2, "batch_queue_samples": 100, "batch_queue_empty": 90}
    # Split across gather's two timers, each individually below the store's single one.
    stats = _stats(
        depths=starved, times={"gather_s": 3.0, "batch_transform_s": 3.0, "fetch_busy_s": 4.0}
    )
    assert bottleneck(stats)[0] == "gather"


@pytest.mark.parametrize(
    ("fetch_wait_s", "fetch_busy_s"), [(10.36, 0.4), (7.95, 2.0)], ids=["inflight32", "inflight4"]
)
def test_concurrent_waits_do_not_outrank_the_stage_that_used_the_time(fetch_wait_s, fetch_busy_s):
    """#95: a transform-limited pass blamed the store, or not, depending on ``max_inflight``.

    ``fetch_wait_s`` adds up every read waiting at once, so it grows with concurrency and can
    exceed the whole pass. Ranking has to use the time the store was actually waited on.
    """
    starved = {"batch_queue_capacity": 2, "batch_queue_samples": 100, "batch_queue_empty": 99}
    times = {"fetch_wait_s": fetch_wait_s, "fetch_busy_s": fetch_busy_s}
    stats = _stats(depths=starved, times={**times, "gather_s": 0.3, "batch_transform_s": 3.0})
    assert bottleneck(stats)[0] == "gather"


def test_a_slow_store_is_named_through_the_parking_it_causes():
    """Both are wall time, so a store slow enough to keep the budget full nearly ties with the
    parking behind it. That is one cause and its symptom, not two stages to fix together."""
    starved = {"batch_queue_capacity": 2, "batch_queue_samples": 100, "batch_queue_empty": 99}
    busy = {"chunk_wait_s": 10.0, "fetch_busy_s": 10.0}  # parked meanwhile, not as well
    for parked in (9.5, 10.5):  # either side of the store
        stats = _stats(depths=starved, times={**busy, "admission_parked_s": parked})
        stage, why = bottleneck(stats)
        assert stage == "store"
        assert "backpressure" in why


def test_parking_does_not_hide_a_tie_between_the_stages_behind_it():
    starved = {"batch_queue_capacity": 2, "batch_queue_samples": 100, "batch_queue_empty": 99}
    times = {"admission_parked_s": 10.0, "fetch_busy_s": 5.1, "batch_transform_s": 5.0}
    times["chunk_wait_s"] = 5.1  # the parking is behind those two, so nothing waited on it
    stage, why = bottleneck(_stats(depths=starved, times=times))
    assert stage == "unknown"
    assert "store" in why and "gather" in why


def test_thresholds_are_the_documented_ones():
    # Guards the constants against a silent retune: they are load-bearing for every verdict.
    assert (FULL_ENOUGH, STARVED_ENOUGH, DOMINANT, SEPARATION) == (0.5, 0.2, 0.4, 0.1)
    assert PARKED_ENOUGH == 0.2


# -- the collector ----------------------------------------------------------------


def test_queue_sampling_classifies_empty_and_fed():
    c = StatsCollector(queue_capacity=4)
    for depth in (0, 0, 1, 2, 4):
        c.sample_queue(depth)
    assert c.queue_samples == 5
    assert c.queue_empty == 2
    assert c.queue_full_enough == 2  # 2/4 and 4/4 are both >= FULL_ENOUGH
    assert c.queue_peak == 4


def test_occupancy_tracks_its_peak_not_its_last_value():
    occ = Occupancy()
    with occ, occ, occ:
        assert occ.depth == 3
    with occ:
        pass
    assert occ.depth == 0
    assert occ.peak == 3


def test_overlapping_tasks_count_once_toward_busy_and_each_toward_the_sum(monkeypatch):
    """Busy is the union of the spans, the sum is every span, and a gap is in neither."""
    clock = iter([0.0, 1.0, 3.0, 4.0, 10.0, 11.0])
    monkeypatch.setattr("insitubatch.runtime.time.perf_counter", lambda: next(clock))
    c = StatsCollector()
    with c.fetch, c.fetch:  # 0 to 4, and 1 to 3 inside it
        pass
    assert (c.fetch.busy_s, c.fetch.summed_s) == (4.0, 6.0)
    with c.fetch:  # 10 to 11, after a gap with nothing outstanding
        pass
    assert (c.fetch.busy_s, c.fetch.summed_s) == (5.0, 7.0)
    assert (c.times().fetch_busy_s, c.times().fetch_wait_s) == (5.0, 7.0)


def test_occupancy_closes_when_its_body_raises():
    occ = Occupancy()
    with pytest.raises(OSError, match="gone"), occ:
        raise OSError("gone")
    assert occ.depth == 0


def test_collector_takes_no_lock():
    """The single-writer design is the reason there is no lock; keep it that way.

    If someone adds one, they have either introduced contention on the hot path or papered
    over a broken ownership rule -- both worth failing a test over.
    """
    slots = (*StatsCollector.__slots__, *Occupancy.__slots__)
    assert not any("lock" in s.lower() for s in slots)


# -- wiring, against a real store --------------------------------------------------


def test_a_pass_reports_itself(write_zarr):
    url, _ = write_zarr(n=80, spc=8)
    store = obstore_store(url)
    geoms = open_geometries(store)
    manifest = split_by_chunk(geoms["t2m"], fractions=(0.8, 0.1, 0.1))
    ds = InSituDataset(store, manifest, batch_size=8, block_chunks=4)

    assert ds.last_pass is None  # nothing has run yet
    batches = list(ds.train)

    st = ds.last_pass
    assert st is not None
    assert st.split == "train"
    assert st.batches == len(batches)
    assert st.wall_s > 0
    # Every tile is fetched and decoded, so both stages must have registered something.
    assert st.times.fetch_wait_s > 0
    assert st.depths.inflight_peak > 0  # previously unreachable: lived and died on Scheduler
    assert st.depths.max_inflight == ds.scheduler_config.max_inflight
    assert st.depths.batch_queue_capacity == ds.prefetch_depth
    assert st.depths.batch_queue_samples > 0
    assert st.depths.resident_peak > 0
    assert st.as_dict()["limiting_stage"] == st.limiting_stage


def test_busy_time_is_wall_time_however_many_reads_overlap(write_zarr):
    """Against a store with a known delay: the summed wait passes wall time, busy cannot."""
    url, _ = write_zarr(n=160, spc=8)
    store = obstore_store(url)
    geoms = open_geometries(store)
    manifest = split_by_chunk(geoms["t2m"], fractions=(1.0, 0.0, 0.0))
    slow = LatencyStore(store, get_latency=0.05)
    ds = InSituDataset(slow, manifest, geometries=geoms, batch_size=8, block_chunks=8)
    list(ds.train)
    assert ds.last_pass is not None
    t, wall = ds.last_pass.times, ds.last_pass.wall_s
    assert ds.last_pass.depths.inflight_peak > 1, "the fixture must overlap reads"
    assert 0.05 <= t.fetch_busy_s <= wall
    assert t.fetch_wait_s > 2 * t.fetch_busy_s


def test_a_failed_read_still_ends_its_busy_time(write_zarr):
    """A read that raises is over too; left open, every later read would look like one span."""
    url, _ = write_zarr(n=80, spc=8)
    store = obstore_store(url)
    geoms = open_geometries(store)
    manifest = split_by_chunk(geoms["t2m"], fractions=(1.0, 0.0, 0.0))

    class Broken(LatencyStore):
        async def get(self, key, prototype, byte_range=None):
            if "/c/" not in key:  # metadata still opens; only the chunks are gone
                return await super().get(key, prototype, byte_range)
            await asyncio.sleep(0.01)
            raise OSError("gone")

    ds = InSituDataset(Broken(store), manifest, geometries=geoms, batch_size=8, block_chunks=4)
    with pytest.raises(Exception, match="gone"):
        list(ds.train)
    assert ds.last_pass is not None
    assert ds.last_pass.times.fetch_busy_s >= 0.01
    assert ds.last_pass.times.fetch_wait_s >= 0.01, "a failed read was waited on too"


def test_each_pass_gets_its_own_report(write_zarr):
    url, _ = write_zarr(n=80, spc=8)
    store = obstore_store(url)
    geoms = open_geometries(store)
    manifest = split_by_chunk(geoms["t2m"], fractions=(0.8, 0.1, 0.1))
    ds = InSituDataset(store, manifest, batch_size=8, block_chunks=4)

    list(ds.train)
    train = ds.last_pass
    list(ds.val)
    val = ds.last_pass

    assert train is not None and val is not None
    assert (train.split, val.split) == ("train", "val")
    # Not accumulated across passes: val reads its own, smaller split.
    assert val.batches < train.batches


def test_gather_is_billed_to_the_producer_not_the_loop(write_zarr):
    """gather runs on the producer thread, so its cost must land in `gather_s`.

    Guards the ownership rule the collector depends on: if gather were ever moved onto the
    loop, this number would keep incrementing while the field's documented single writer
    changed underneath it.
    """
    url, _ = write_zarr(n=160, spc=8, inner=(16, 16))
    store = obstore_store(url)
    geoms = open_geometries(store)
    manifest = split_by_chunk(geoms["t2m"], fractions=(0.8, 0.1, 0.1))
    ds = InSituDataset(store, manifest, batch_size=8, block_chunks=4)
    list(ds.train)
    assert ds.last_pass is not None
    assert ds.last_pass.times.gather_s > 0


def test_the_epoch_line_names_a_stage(write_zarr, caplog):
    url, _ = write_zarr(n=80, spc=8)
    store = obstore_store(url)
    geoms = open_geometries(store)
    manifest = split_by_chunk(geoms["t2m"], fractions=(0.8, 0.1, 0.1))
    ds = InSituDataset(store, manifest, batch_size=8, block_chunks=4)
    with caplog.at_level(logging.INFO, logger="insitubatch"):
        list(ds.train)
    assert "limited by:" in caplog.text


def test_format_pass_survives_an_unbounded_budget():
    # budget_bytes is None for an unbounded pool; the formatter must not divide by it.
    line = format_pass(_stats(depths={"batch_queue_samples": 1, "budget_bytes": None}))
    assert "unbounded" in line


def test_an_abandoned_pass_still_reports(write_zarr):
    """A `break` out of the loop must still leave a report behind.

    Found by writing the tuning-guide example. The report used to be built *after* the
    `with`, and an early break throws GeneratorExit at the yield: it unwinds through the
    `with` (so the scheduler closed correctly) but skipped everything that merely followed
    it, leaving `last_pass` as None. Backwards -- a pass you abandoned is usually one you
    abandoned *because* it was slow, which is exactly when you want the diagnosis.
    """
    url, _ = write_zarr(n=160, spc=8)
    store = obstore_store(url)
    geoms = open_geometries(store)
    manifest = split_by_chunk(geoms["t2m"], fractions=(0.8, 0.1, 0.1))
    ds = InSituDataset(store, manifest, batch_size=8, block_chunks=4)

    for i, _ in enumerate(ds.train):
        if i == 1:
            break

    st = ds.last_pass
    assert st is not None
    assert st.batches == 2  # only what the consumer actually took
    assert st.depths.max_inflight == ds.scheduler_config.max_inflight


def test_residency_loses_a_near_tie_because_parking_is_backpressure():
    """Parking inflates behind ANY slow stage, so it must not win a tie.

    Measured twice on real passes: `max_inflight=1` gave residency 49% / store 45%, and a
    heavy `batch_transform` gave residency 49% / gather 45%. Both times the other stage was
    the cause and raising the budget would have fixed neither -- chunks stay pinned while a
    slow stage drains them, so the budget fills as a *consequence*.
    """
    starved = {"batch_queue_capacity": 2, "batch_queue_samples": 100, "batch_queue_empty": 100}
    stats = _stats(
        depths=starved,
        times={"chunk_wait_s": 0.0, "admission_parked_s": 0.58, "batch_transform_s": 0.52},
    )
    stage, why = bottleneck(stats)
    assert stage == "gather"
    assert "backpressure" in why


def test_residency_still_wins_outright_when_nothing_downstream_explains_it():
    starved = {"batch_queue_capacity": 2, "batch_queue_samples": 100, "batch_queue_empty": 100}
    stats = _stats(depths=starved, times={"admission_parked_s": 10.0, "fetch_busy_s": 0.5})
    assert bottleneck(stats)[0] == "residency"


def test_residency_yields_by_any_margin_not_only_in_a_near_tie():
    """Caught on 3.13t: free-threaded, the producer runs faster and parks *longer*.

    Residency led gather by well over SEPARATION, so a near-tie rule let it win -- but the
    cause was still the batch_transform holding chunks pinned. Backpressure can beat the
    stage causing it by any margin, so the bar is "is anything downstream a sufficient
    explanation", not "is this a photo finish".
    """
    starved = {"batch_queue_capacity": 2, "batch_queue_samples": 100, "batch_queue_empty": 100}
    stats = _stats(
        depths=starved,
        times={"chunk_wait_s": 0.0, "admission_parked_s": 6.0, "batch_transform_s": 2.5},
    )
    stage, why = bottleneck(stats)
    assert stage == "gather"  # 71% vs 29%, nowhere near a tie
    assert "backpressure" in why


# -- end-to-end: does the verdict actually turn up? --------------------------------


def _dataset(write_zarr, **kw):
    # 64x64 fields, not the default 2x2: a transform has to cost more than the local
    # read for the verdict to be about the transform, and 2x2 arrays are all call overhead.
    url, _ = write_zarr(n=512, spc=16, inner=(64, 64))
    store = obstore_store(url)
    geoms = open_geometries(store)
    manifest = split_by_chunk(geoms["t2m"], fractions=(0.8, 0.1, 0.1))
    return InSituDataset(store, manifest, batch_size=16, block_chunks=4, **kw)


def _burn(a):
    for _ in range(400):
        a = np.sqrt(np.abs(a)) * 1.000001
    return np.ascontiguousarray(a, dtype="f4")


def test_a_slow_consumer_is_named_as_the_bottleneck(write_zarr):
    ds = _dataset(write_zarr)
    for i, _ in enumerate(ds.train):
        time.sleep(0.02)  # a "training step": the loader gets ahead and stays ahead
        if i == 9:
            break
    assert ds.last_pass is not None
    assert ds.last_pass.limiting_stage == "consumer"
    assert ds.last_pass.depths.fed_frac > 0.5


def test_a_heavy_chunk_transform_is_billed_to_the_decode_timers(write_zarr):
    """A chunk transform's cost reaches `assemble_s`, and the pass reaches a verdict.

    Which stage `assemble_s` then names is settled deterministically by
    `test_a_starved_queue_accuses_the_dominant_stage`, which parametrizes every timer
    including this one. Asserting the verdict here too would re-test the rule through a
    measurement -- and that measurement compares the transform against the *store*, whose
    speed belongs to whoever's disk the suite runs on. In CI a read costs 0.55s where it
    costs 0.035s here, which brought the two inside `SEPARATION` and returned `unknown`:
    the rule declining a coin flip, correctly, on a fixture that had promised it would not
    have to.

    What only an end-to-end pass can show is that the time is billed to the right timer at
    all, and that is what this asserts -- against the other producer *compute*, never
    against IO.
    """
    ds = _dataset(write_zarr, chunk_transforms=(lambda c: replace(c, data=_burn(c.data)),))
    for i, _ in enumerate(ds.train):
        if i == 9:
            break
    assert ds.last_pass is not None
    t = ds.last_pass.times
    assert t.assemble_s > 0
    assert t.assemble_s > t.decode_s, f"the transform, not the codec: {t}"
    assert t.assemble_s > t.gather_s + t.batch_transform_s, f"billed to decode, not gather: {t}"
    assert ds.last_pass.limiting_stage in get_args(Stage), "the pass reaches a verdict"


def test_a_heavy_batch_transform_is_billed_to_the_gather_timers(write_zarr):
    """The mirror of the chunk-transform case: the cost reaches `batch_transform_s`.

    `test_a_starved_queue_accuses_the_dominant_stage` owns the mapping from that timer to
    `gather`; this owns only that the time gets there.
    """

    def heavy(batch):
        for k, v in batch.arrays.items():
            batch.arrays[k] = _burn(v)
        return batch

    ds = _dataset(write_zarr, batch_transforms=(heavy,))
    for i, _ in enumerate(ds.train):
        if i == 9:
            break
    assert ds.last_pass is not None
    t = ds.last_pass.times
    assert t.batch_transform_s > 0
    assert t.batch_transform_s > t.decode_s + t.assemble_s, f"billed to gather, not decode: {t}"
    assert ds.last_pass.limiting_stage in get_args(Stage), "the pass reaches a verdict"


def test_assemble_time_is_not_lost_across_the_await(write_zarr):
    """Regression: `x += await f()` loses updates between concurrent tile tasks.

    Augmented assignment loads the target *before* evaluating the right-hand side, so the
    await suspends between the load and the store and each task writes back a value read
    before the others ran. It cost ~8x of the measured cost (0.21s recorded against 1.62s
    actually spent) and it is invisible to a correctness test -- only the total is wrong.
    Single-writer means no await between load and store, not merely one thread.
    """
    spent = []

    def timed(chunk):
        t0 = time.thread_time()
        out = _burn(chunk.data)
        spent.append(time.thread_time() - t0)
        return replace(chunk, data=out)

    ds = _dataset(write_zarr, chunk_transforms=(timed,))
    for i, _ in enumerate(ds.train):
        if i == 9:
            break
    assert ds.last_pass is not None
    recorded, actual = ds.last_pass.times.assemble_s, sum(spent)
    assert actual > 0
    # Generous: assemble_s also covers the assembly memcpy, so it is >= the transform. The
    # bug made it a *fraction*, which is what this catches.
    assert recorded >= actual * 0.8, f"lost {1 - recorded / actual:.0%} of the transform"


def test_an_idle_consumer_is_reported_not_diagnosed_away():
    """`for batch in ds.train: pass` cannot keep a queue fed, however fast the loader is.

    The starvation thresholds would fire on every such loop and accuse a producer stage of
    a shortfall that is structural. Name what limits throughput, but say what the number
    means: this is a throughput measurement, not a starved pipeline.
    """
    starved = {"batch_queue_capacity": 2, "batch_queue_samples": 100, "batch_queue_empty": 100}
    stats = _stats(wall_s=10.0, depths=starved, times={"fetch_busy_s": 9.0, "consumer_s": 0.0})
    assert stats.consumer_idle
    stage, why = bottleneck(stats)
    assert stage == "store"
    assert "throughput measurement, not a starved pipeline" in why


def test_a_real_training_step_is_not_called_idle():
    stats = _stats(wall_s=10.0, times={"consumer_s": 6.0})
    assert not stats.consumer_idle


def test_a_saturated_inflight_budget_says_the_store_may_be_the_floor():
    """Raising max_inflight is only advice while it can still help.

    Reported from a real session: raising it 1 -> 8 -> 16 -> 32 went 11.9s -> 1.8s -> 1.1s
    -> 1.6s, so 16 was the knee and 32 was worse -- while the report kept saying "raise
    max_inflight". Every permit in use is the state where the network may simply be the
    floor, and the advice has to admit that rather than send someone round the loop again.
    """
    starved = {
        "batch_queue_capacity": 2,
        "batch_queue_samples": 100,
        "batch_queue_empty": 100,
        "inflight_peak": 16,
        "max_inflight": 16,
    }
    stats = _stats(wall_s=10.0, depths=starved, times={"fetch_busy_s": 9.0, "consumer_s": 6.0})
    stage, why = bottleneck(stats)
    assert stage == "store"
    assert "the store or the network is the floor" in why


# -- a pass's report is about that pass --------------------------------------


def test_concurrent_passes_report_their_own_residency(write_zarr) -> None:
    """Two iterations share a pool; neither may report the other's work as its own.

    Every counter behind `PassStats` used to live on the `ChunkPool`, which several
    iterations hold at once, and the reset that made them per-epoch ran at each pass's
    *start* -- so the second pass zeroed the first's totals mid-flight and then reported the
    union under its own split's name. Measured before the fix: a `val` pass whose true
    residency peak is 4 reported 35, the pool's.

    The interleaving is what makes it a shared pool, so the assertion is on attribution
    rather than on an exact count: a pass can never hold more than it alone touched.
    """
    url, _ = write_zarr(n=512, spc=4, inner=(8, 8))
    geometries = open_geometries(obstore_store(url))
    manifest = split_by_chunk(geometries["t2m"], fractions=(0.8, 0.1, 0.1))

    def solo(split: str) -> tuple[int, int]:
        ds = InSituDataset(
            obstore_store(url), manifest, geometries=geometries, batch_size=8, block_chunks=2
        )
        try:
            ds.set_epoch(0)
            for _batch in getattr(ds, split):
                pass
            assert ds.last_pass is not None
            return ds.last_pass.cache_misses, ds.last_pass.depths.resident_peak
        finally:
            ds.close()

    val_misses, val_peak = solo("val")

    ds = InSituDataset(
        obstore_store(url),
        manifest,
        geometries=geometries,
        batch_size=8,
        block_chunks=2,
        cache_budget_bytes=200 * geometries["t2m"].chunk_bytes,
    )
    try:
        ds.set_epoch(0)
        train, val = iter(ds.train), iter(ds.val)
        with contextlib.suppress(StopIteration):
            while True:
                next(train)
                next(val)
        train.close()
        val.close()
        assert ds.last_pass is not None
        zipped = ds.last_pass
        pool = ds._pool
    finally:
        ds.close()

    assert zipped.depths.resident_peak <= max(val_peak, 4) * 2, (
        f"a pass reporting {zipped.depths.resident_peak} where it alone holds ~{val_peak} is "
        "reporting the pool"
    )
    assert zipped.depths.resident_peak < pool.max_resident, (
        "with two passes live the pool holds more than either of them; a pass reporting the "
        "pool's peak is the defect"
    )
    assert zipped.cache_misses <= pool.misses
    assert val_misses > 0
