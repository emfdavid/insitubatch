"""Is the verdict *true*? -- without timing anything here.

``tests/test_runtime.py`` checks the rule on stats made up to suit it, which cannot notice when
real timers mislead. These replay real passes, recorded by ``bench.verdict_truth --record``
together with what halving each stage's cost saved, and hold the rule to that. Recorded numbers
do not change with the machine, so nothing in this file can be slow-runner flaky; the live
version of the same check runs weekly (``.github/workflows/verdict-truth.yml``).
"""

from __future__ import annotations

import json
import time
from dataclasses import replace
from pathlib import Path

import pytest

from bench.verdict_truth import AWKWARD, CASES, CLEAR_LEAD, CLEAR_SAVING, judge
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

ROWS = {
    row["case"]: row
    for row in json.loads((Path(__file__).parent / "data/verdict_replays.json").read_text())
}


SETTLED = [case for case in ROWS if case != "python-chunk-transform"]  # see its own test


def _replay(case: str) -> PassStats:
    raw = ROWS[case]["stats"]
    return PassStats(
        **{**raw, "times": StageTimes(**raw["times"]), "depths": Depths(**raw["depths"])}
    )


def _measured_limit(case: str) -> str:
    savings = ROWS[case]["savings"]
    return max(savings, key=savings.get)


def test_every_case_is_recorded():
    """A case added to the suite without re-recording would otherwise never be replayed."""
    assert set(ROWS) == {c.name for c in (*CASES, *AWKWARD)}
    for case in (*CASES, *AWKWARD):
        assert _measured_limit(case.name) == case.limit, f"{case.name} does not show its limit"


def test_the_recording_has_the_timers_there_are_now():
    """A timer added since would replay as zero. One that changed meaning cannot be caught here."""
    for case, row in ROWS.items():
        assert set(row["stats"]["times"]) == set(vars(StageTimes())), f"re-record {case}"
        assert set(row["stats"]["depths"]) == set(vars(Depths())), f"re-record {case}"


@pytest.mark.parametrize("case", SETTLED)
def test_the_verdict_names_what_halving_showed(case):
    stage, why = bottleneck(_replay(case))
    assert stage == _measured_limit(case), why


def test_a_chunk_transform_holding_the_gil_is_not_blamed_on_the_batch_stage():
    """The one recorded pass the timers cannot settle, so the answer has to say that.

    The batch stage's wall time is mostly its wait for the GIL. From these counters that looks
    the same as a batch_transform doing its own waiting, and naming either would be a guess.
    """
    stage, why = bottleneck(_replay("python-chunk-transform"))
    assert stage == "unknown"
    assert "holds the GIL" in why


def test_gather_must_lead_even_with_the_contested_time_handed_to_decode():
    """3 of gather's 6 seconds could be GIL wait: as decode's they would make it 3 against 4."""
    busy = {"gather_busy_s": 6.0, "gather_s": 2.0, "chunk_wait_s": 1.0, "decode_busy_s": 1.0}
    assert _bottleneck(**busy, assemble_s=3.0)[0] == "unknown"
    assert _bottleneck(**busy, assemble_s=1.0)[0] == "gather"  # 5 against 2


# -- what must not move the blame --------------------------------------------------


@pytest.mark.parametrize("case", ROWS)
@pytest.mark.parametrize("factor", [0.1, 10.0])
def test_time_summed_over_reads_does_not_change_the_verdict(case, factor):
    """#95: the same pass with more reads overlapping is the same pass."""
    stats = _replay(case)
    more = replace(stats.times, fetch_wait_s=stats.times.fetch_wait_s * factor)
    assert bottleneck(replace(stats, times=more)) == bottleneck(stats)


@pytest.mark.parametrize("case", SETTLED)
def test_cpu_summed_over_decode_threads_never_names_another_stage(case):
    """#108: more threads burning more CPU in the same wall time is not a slower decode.

    It can make the rule less sure, because decode CPU is what could have held the GIL. So the
    verdict may be withdrawn, never moved.
    """
    stats = _replay(case)
    t = stats.times
    for factor in (0.1, 2.0, 10.0):
        more = replace(t, decode_s=t.decode_s * factor, assemble_s=t.assemble_s * factor)
        assert replace(stats, times=more).limiting_stage in {stats.limiting_stage, "unknown"}


@pytest.mark.parametrize("case", ROWS)
def test_configured_concurrency_does_not_change_the_stage(case):
    """Permits and threads are what was asked for, not what happened."""
    stats = _replay(case)
    for change in ({"max_inflight": 1}, {"max_inflight": 512}, {"decode_threads": 1}):
        depths = replace(stats.depths, **change)
        assert replace(stats, depths=depths).limiting_stage == stats.limiting_stage


@pytest.mark.parametrize("case", ROWS)
def test_a_pass_on_a_slower_machine_gets_the_same_verdict(case):
    """Every threshold is a share, so scaling all the times must change nothing."""
    stats = _replay(case)
    for factor in (0.25, 8.0):
        times = StageTimes(**{k: v * factor for k, v in vars(stats.times).items()})
        slower = replace(stats, times=times, wall_s=stats.wall_s * factor)
        assert slower.limiting_stage == stats.limiting_stage


# -- time nothing explains ---------------------------------------------------------

_STARVED = Depths(batch_queue_capacity=2, batch_queue_samples=100, batch_queue_empty=99)


def _bottleneck(**times: float) -> tuple[str, str]:
    stats = PassStats("train", 0, times=StageTimes(**times), depths=_STARVED)
    return bottleneck(stats)


def test_waiting_with_nothing_outstanding_is_unknown():
    """Too little of the pass is accounted for, so the largest stage we do time is not news."""
    stage, why = _bottleneck(chunk_wait_s=10.0, fetch_busy_s=1.0, decode_busy_s=0.2)
    assert stage == "unknown"
    assert "no read or decode outstanding" in why


def test_the_same_wait_is_residency_when_admission_was_parked():
    stage, why = _bottleneck(chunk_wait_s=10.0, fetch_busy_s=1.0, admission_parked_s=9.0)
    assert stage == "residency"
    assert "backpressure" not in why, "the parking is the finding here, not a side effect"


def test_a_tie_with_unexplained_time_does_not_advise_fixing_it():
    stage, why = _bottleneck(chunk_wait_s=5.1, gather_busy_s=5.0, gather_s=5.0)
    assert stage == "unknown"
    assert "no read or decode outstanding" in why
    stage, why = _bottleneck(chunk_wait_s=5.0, gather_busy_s=5.1, gather_s=5.1)
    assert stage == "unknown"
    assert "time no stage explains" in why


def test_stage_shares_add_up_to_the_producers_time():
    from insitubatch.runtime import _shares

    for case in ROWS:
        times = _replay(case).times
        assert sum(_shares(times).values()) == pytest.approx(times.producer_s)


# -- wiring: lower bounds only, so a slow machine cannot fail them -----------------


def test_waiting_in_each_transform_is_recorded(write_zarr):
    """Sleeps burn no CPU, so a CPU-only timer records nothing for either (#108).

    A sleep never returns early and a slow runner only adds to it, so "at least" is exact.
    """
    url, _ = write_zarr(n=80, spc=8)
    store = obstore_store(url)
    geoms = open_geometries(store)

    def slow_chunk(chunk):
        time.sleep(0.05)
        return chunk

    def slow_batch(batch):
        time.sleep(0.02)
        return batch

    ds = InSituDataset(
        store,
        split_by_chunk(geoms["t2m"], fractions=(1.0, 0.0, 0.0)),
        geometries=geoms,
        batch_size=8,
        chunk_transforms=[slow_chunk],
        batch_transforms=[slow_batch],
    )
    n = len(list(ds.train))
    assert ds.last_pass is not None
    t = ds.last_pass.times
    assert t.batch_transform_busy_s >= n * 0.02
    # The ten chunks may all have overlapped, and their sum would exceed the pass.
    assert 0.05 <= t.decode_busy_s <= ds.last_pass.wall_s
    # No bound on these: a chunk can be under way before the producer starts to wait for it.
    assert t.chunk_wait_s > 0
    assert t.gather_busy_s > 0


# -- the live suite's own judgement ------------------------------------------------


@pytest.mark.parametrize(
    ("named", "savings", "expected"),
    [
        ("gather", {"store": 0.02, "gather": 0.47}, "pass"),
        ("store", {"store": 0.02, "gather": 0.47}, "fail"),
        ("unknown", {"store": 0.02, "gather": 0.47}, "fail"),
        ("gather", {"store": 0.02, "gather": 0.24}, "inconclusive"),  # saved too little
        ("store", {"store": 0.30, "gather": 0.40}, "inconclusive"),  # too close to call
        ("store", {"store": 0.47, "gather": 0.02}, "inconclusive"),  # not the case's limit
        ("gather", {"gather": 0.47}, "pass"),
    ],
)
def test_the_truth_suite_judges_only_clear_results(named, savings, expected):
    assert judge("gather", named, savings) == expected


def test_recorded_suite_cases_are_clear_on_the_machine_that_recorded_them():
    for case in CASES:
        ranked = sorted(ROWS[case.name]["savings"].values(), reverse=True)
        assert ranked[0] >= CLEAR_SAVING and ranked[0] - ranked[1] >= CLEAR_LEAD, case.name


# -- a decode verdict names the limit on decode, not always the threads -------------


def _decode_advice(**depths: int) -> str:
    times = StageTimes(chunk_wait_s=10.0, decode_busy_s=10.0, fetch_busy_s=0.5)
    stats = PassStats("train", 0, times=times, depths=replace(_STARVED, **depths))
    stage, why = bottleneck(stats)
    assert stage == "decode"
    return why


def test_decode_held_back_by_read_permits_advises_max_inflight():
    """One read at a time feeds one decode at a time, so more threads would only idle."""
    why = _decode_advice(inflight_peak=1, max_inflight=1, decode_queue_peak=1, decode_threads=12)
    assert "Raise max_inflight" in why
    assert "1 of 12 decode threads" in why
    assert "Raise decode_threads" not in why


def test_decode_threads_idle_for_lack_of_chunks_does_not_advise_more_threads():
    """Permits to spare and threads to spare: the plan offers no more chunks to work on."""
    why = _decode_advice(inflight_peak=4, max_inflight=32, decode_queue_peak=4, decode_threads=12)
    assert "Raise block_chunks" in why
    assert "Raise max_inflight" not in why and "Raise decode_threads" not in why


def test_decode_with_every_thread_busy_advises_more_threads_and_says_where():
    why = _decode_advice(inflight_peak=32, max_inflight=32, decode_queue_peak=12, decode_threads=12)
    assert "ds.scheduler_config.decode_threads" in why
