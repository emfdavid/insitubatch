"""Does ``limiting_stage`` name the stage that is really the limit?

    uv run python -m bench.verdict_truth                 # the suite; exits 1 on a wrong verdict
    uv run python -m bench.verdict_truth --case slow-store
    uv run python -m bench.verdict_truth --record tests/data/verdict_replays.json

Each case is a real pass over a small local store with one stage made expensive. To find out
what really limits it, we halve each stage's cost in turn: the stage whose halving saves the
most wall time is the limit, whatever the timers say. The verdict has to name it.

**Nothing here compares a time with a number of seconds.** Savings are fractions of the same
pass's wall time, measured on one machine in one process, so a slow runner changes both sides.
What it can do is blur them, so a case without a clear winner is *inconclusive*, not failed.

These are timing measurements all the same, so they run weekly (``verdict-truth.yml``) and not
on pull requests. PRs replay recorded passes instead: ``tests/test_verdicts.py``, whose data
``--record`` writes.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np
import zarr
from zarr.testing.store import LatencyStore

from insitubatch import (
    InSituDataset,
    PassStats,
    obstore_store,
    open_geometries,
    split_by_chunk,
)
from insitubatch.scheduler import decode_pool

Outcome = Literal["pass", "fail", "inconclusive"]

# Halving a stage that is nearly the whole pass saves close to 50%; on the development VM the
# real limit saved 38-49% and nothing else more than 10%. A winner must save CLEAR_SAVING and
# lead the next stage by CLEAR_LEAD before the verdict is held to it.
CLEAR_SAVING = 0.25
CLEAR_LEAD = 0.15
# More inconclusive cases than this and the run fails: a suite that skips everything is not a
# passing one.
MAX_INCONCLUSIVE = 2
RUNS = 3  # the fastest of this many, for every measurement
DECODE_THREADS = 8  # fixed, so the cases do not change shape with the runner's core count


@dataclass(frozen=True)
class Costs:
    """Seconds each stage is made to cost: per read, per chunk, per batch."""

    store: float = 0.0
    decode: float = 0.0
    gather: float = 0.0

    def halved(self, stage: str) -> Costs:
        return Costs(**{**asdict(self), stage: getattr(self, stage) / 2})

    def stages(self) -> list[str]:
        return [name for name, cost in asdict(self).items() if cost]


@dataclass(frozen=True)
class Case:
    """One pass with a known limit. ``limit`` is the stage the costs were chosen to expose."""

    name: str
    limit: str
    costs: Costs
    chunk_work: str = "compute"  # how chunk_transform spends its cost; a key of WORK
    batch_work: str = "compute"
    max_inflight: int = 32


def _compute(seconds: float) -> None:
    """Burn this thread's CPU in numpy, which releases the GIL."""
    x = np.random.default_rng(0).random(1 << 18)
    t0 = time.thread_time()
    while time.thread_time() - t0 < seconds:
        np.sqrt(x, out=x)


def _python(seconds: float) -> None:
    """Burn this thread's CPU in bytecode, which holds the GIL."""
    t0, n = time.thread_time(), 0
    while time.thread_time() - t0 < seconds:
        for _ in range(200):
            n += 1


WORK: dict[str, Callable[[float], None]] = {
    "compute": _compute,
    "python": _python,
    "wait": time.sleep,
}

# Waiting wherever the case allows it, because a sleep costs the same on any machine. Two cases
# need real CPU on the decode pool: what they guard against is ranking that CPU by its sum.
CASES = [
    Case("slow-store", "store", Costs(store=0.15, gather=0.002), max_inflight=4),
    Case(
        "slow-store-with-decode-work",
        "store",
        Costs(store=0.2, decode=0.04, gather=0.002),
        max_inflight=4,
    ),
    Case("waiting-batch-transform", "gather", Costs(store=0.02, gather=0.03), batch_work="wait"),
    Case("parallel-decode-serial-batch", "gather", Costs(decode=0.03, gather=0.025)),
    Case("waiting-chunk-transform", "decode", Costs(decode=0.25, gather=0.004), chunk_work="wait"),
    Case("heavy-chunk-transform", "decode", Costs(decode=0.2, gather=0.002)),
]

# Recorded for the replays but not held to a live verdict: either the margins are too thin for
# a noisy machine, or the honest answer is that the timers cannot tell.
AWKWARD = [
    Case("batch-transform", "gather", Costs(store=0.01, gather=0.03)),
    Case(
        "python-batch-transform",
        "gather",
        Costs(store=0.02, decode=0.01, gather=0.03),
        batch_work="python",
    ),
    Case(
        "python-chunk-transform",
        "decode",
        Costs(store=0.01, decode=0.04, gather=0.002),
        chunk_work="python",
    ),
    Case(
        "python-chunk-and-batch-transform",
        "gather",
        Costs(store=0.01, decode=0.02, gather=0.03),
        chunk_work="python",
    ),
    Case("store-leads-batch-transform", "store", Costs(store=0.2, gather=0.012), max_inflight=4),
    Case("batch-transform-leads-store", "gather", Costs(store=0.06, gather=0.035), max_inflight=4),
    Case(
        "decode-trickles-behind-store",
        "store",
        Costs(store=0.2, decode=0.06, gather=0.002),
        max_inflight=6,
    ),
]


def judge(limit: str, named: str, savings: dict[str, float]) -> Outcome:
    """Hold a verdict to what halving each stage showed, or decline if that was not clear."""
    ranked = sorted(savings.items(), key=lambda kv: kv[1], reverse=True)
    winner, best = ranked[0]
    runner_up = ranked[1][1] if len(ranked) > 1 else 0.0
    if winner != limit or best < CLEAR_SAVING or best - runner_up < CLEAR_LEAD:
        return "inconclusive"
    return "pass" if named == winner else "fail"


@dataclass(frozen=True)
class Result:
    case: str
    outcome: Outcome
    named: str
    wall_s: float
    savings: dict[str, float]
    stats: PassStats = field(repr=False)


def write_store(root: Path) -> str:
    """40 chunks of 16 small samples: cheap to read, so the injected costs are the pass."""
    path = root / "truth.zarr"
    arr = zarr.open_group(str(path), mode="w").create_array(
        "t2m", shape=(640, 64, 64), chunks=(16, 64, 64), dtype="f4"
    )
    arr[:] = 1.0
    return f"file://{path}"


def run_pass(url: str, case: Case, costs: Costs) -> tuple[float, PassStats]:
    """One pass: its wall time, and what the library reported about it."""
    local = obstore_store(url)
    geoms = open_geometries(local)
    store = LatencyStore(local, get_latency=costs.store) if costs.store else local

    def chunk_transform(chunk):  # type: ignore[no-untyped-def]
        WORK[case.chunk_work](costs.decode)
        return chunk

    def batch_transform(batch):  # type: ignore[no-untyped-def]
        WORK[case.batch_work](costs.gather)
        return batch

    ds = InSituDataset(
        store,
        split_by_chunk(geoms["t2m"], fractions=(1.0, 0.0, 0.0)),
        geometries=geoms,
        batch_size=16,
        block_chunks=4,
        max_inflight=case.max_inflight,
        shuffle=False,
        chunk_transforms=[chunk_transform] if costs.decode else [],
        batch_transforms=[batch_transform] if costs.gather else [],
    )
    t0 = time.perf_counter()
    for _ in ds.train:
        time.sleep(0.002)  # a short training step
    wall = time.perf_counter() - t0
    stats = ds.last_pass
    ds.close()
    assert stats is not None
    return wall, stats


def fastest(url: str, case: Case, costs: Costs) -> tuple[float, PassStats]:
    return min((run_pass(url, case, costs) for _ in range(RUNS)), key=lambda r: r[0])


def measure(url: str, case: Case) -> Result:
    wall, stats = fastest(url, case, case.costs)
    savings = {
        stage: 1 - fastest(url, case, case.costs.halved(stage))[0] / wall
        for stage in case.costs.stages()
    }
    named = stats.limiting_stage
    return Result(case.name, judge(case.limit, named, savings), named, wall, savings, stats)


def report(r: Result, suffix: str = "") -> None:
    saved = "  ".join(f"{stage} {s:+.0%}" for stage, s in r.savings.items())
    print(
        f"{r.outcome:12} {r.case:33} named {r.named:9} wall {r.wall_s:5.2f}s"
        f"  saved by halving: {saved}{suffix}",
        flush=True,
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--case", choices=[c.name for c in CASES], action="append")
    ap.add_argument("--no-retry", action="store_true", help="count a first failure as final")
    ap.add_argument("--record", type=Path, help="write every case's stats for the replay tests")
    args = ap.parse_args(argv)
    decode_pool(DECODE_THREADS)  # process-wide, and the first caller sizes it

    with tempfile.TemporaryDirectory() as d:
        url = write_store(Path(d))
        if args.record:
            results = [measure(url, c) for c in (*CASES, *AWKWARD)]
            for r in results:
                report(r)
            rows = [
                {"case": r.case, "savings": r.savings, "stats": asdict(r.stats)} for r in results
            ]
            args.record.parent.mkdir(parents=True, exist_ok=True)
            args.record.write_text(json.dumps(rows, indent=1) + "\n")
            return 0

        cases = [c for c in CASES if not args.case or c.name in args.case]
        outcomes: list[Outcome] = []
        for case in cases:
            r = measure(url, case)
            report(r)
            if r.outcome == "fail" and not args.no_retry:
                r = measure(url, case)
                report(r, "  (retry)")
            outcomes.append(r.outcome)

    failed, unclear = outcomes.count("fail"), outcomes.count("inconclusive")
    print(f"{outcomes.count('pass')} passed, {failed} failed, {unclear} inconclusive")
    return 1 if failed or unclear > MAX_INCONCLUSIVE else 0


if __name__ == "__main__":
    sys.exit(main())
