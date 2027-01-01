"""What did this pass actually do? -- runtime counters, and the stage they accuse.

:mod:`~insitubatch.summary` predicts from geometry before anything runs; this module
reports what happened after it did. The two are deliberately separate surfaces: a
prediction that had to touch the store would be useless in the situation it exists for,
and a measurement that could be computed from configuration would not be a measurement.

The payload is :class:`PassStats`, and the part worth having is :func:`bottleneck` -- a
rule mapping observed pressure to the *one* stage to go fix. Depth counters alone tell you
the batch queue was empty; they do not tell you whether that was the store, the decode
pool, or a residency budget too small to admit the next chunk. Those three want opposite
responses, and telling them apart is the whole job.

**The measurement rule, which is sharper than the obvious one.** Wall-clock around a
thread hop measures GIL wait, not work. That is how our scatter memcpy once read as 51% of
the hot path when its real share is 7.7-10.1%. So:

* in-thread **cost** uses :func:`time.thread_time` -- CPU actually burned by that thread;
* **waiting** uses :func:`time.perf_counter`, because there the waiting *is* the quantity.

A stage timer that over-attributes is worse than no timer: it sends people to optimize a
stage that was never the problem. The same rule bites inside a coroutine: ``x += await f()``
loads ``x`` *before* evaluating the right-hand side, so the await suspends between the load
and the store and concurrent tasks lose each other's updates. Bind the cost to a local
first. Single-writer means no await between load and store, not merely one thread.

**Why ``residency`` rarely wins on its own.** Admission parking is backpressure: any slow
stage downstream keeps chunks pinned, the budget fills, and admission parks behind it. So a
budget that is genuinely too small sits in a narrow band between two neighbours -- a tie
with the stage actually causing the pressure (where :func:`bottleneck` names that stage),
and the provably-terminal stall the pool raises ``residency budget exhausted`` on. The value
of ``admission_parked_s`` is mostly in telling those two apart, which nothing else can.

**The store has two timers, and only one of them ranks.** Many tiles are in flight at once,
so `fetch_wait_s`, summed over them, is task-seconds: it grows with `max_inflight` and can
exceed the whole pass. Divide it by the number of reads for a per-read latency. What competes
with the other stages is `fetch_busy_s`, the wall time with at least one read outstanding.
Ranking the sum instead blamed the store for passes a `batch_transform` was limiting (#95).
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from typing import Literal

Stage = Literal["consumer", "store", "decode", "residency", "gather", "unknown"]

# A queue sampled at or above this fraction of capacity is "full enough": the consumer is
# the constraint and every producer stage is keeping up. Not 1.0 -- a healthy pipeline
# dips as the consumer takes an item, and demanding a permanently brimming queue would
# report GPU-bound as I/O-bound on every well-tuned run.
FULL_ENOUGH = 0.5

# Below this share of samples-with-an-empty-queue we do not accuse anything. Starvation
# that rare is noise, and naming a stage for it is how a report loses its authority.
STARVED_ENOUGH = 0.2

# Below this share of wall time spent in the caller's own loop body, there is effectively no
# training step: the consumer takes batches as fast as they appear, so the batch queue is
# empty by construction and its depth answers nothing. Reported rather than diagnosed away --
# a bare `for batch in ds.train: pass` is a throughput measurement, not a starved pipeline.
IDLE_CONSUMER = 0.1

# A stage must own this share of the accounted producer time before it is named.
DOMINANT = 0.4

# ...and must beat the runner-up by this share of the total. Without it, two stages at 50%
# and 47% both clear DOMINANT and the winner is decided by tie-break order -- which is a
# coin flip wearing a diagnosis. Measured against a real under-configured pass (max_inflight=1
# on a chunk-per-sample store): parked 23.3s vs fetch 22.1s, 2.6% apart. Naming either one
# would have sent someone to turn a knob that was half the problem at most.
SEPARATION = 0.1

# Residency needs more than SEPARATION, because parking is backpressure rather than a cause:
# whatever is slow downstream holds chunks pinned, so the budget fills behind it and the
# parked total tracks that stage. A budget that is genuinely too small is the case where
# *nothing else* is slow enough to explain the pressure, so residency is named only when
# every other stage is below this share. Set to half of DOMINANT: a runner-up at 20%+ of
# accounted time is a sufficient explanation on its own.
RESIDENCY_YIELD = 0.2


@dataclass(frozen=True)
class StageTimes:
    """Cumulative seconds by stage. See the module docstring for the units rule."""

    fetch_wait_s: float = 0.0  # perf_counter, summed over tasks: awaiting the store
    fetch_busy_s: float = 0.0  # perf_counter: wall time with at least one read outstanding
    admission_parked_s: float = 0.0  # perf_counter: awaiting residency budget
    decode_s: float = 0.0  # thread_time on the decode pool: codec work
    assemble_s: float = 0.0  # thread_time: tile assembly + chunk_transform
    gather_s: float = 0.0  # thread_time in the producer: batch assembly
    batch_transform_s: float = 0.0  # thread_time in the producer: user batch stage
    consumer_s: float = 0.0  # perf_counter: what the caller did between batches

    @property
    def producer_s(self) -> float:
        """Accounted producer-side cost, the denominator for a stage's share.

        Excludes ``consumer_s``, which is the caller's own work and not a stage we can tune,
        and counts the store by ``fetch_busy_s``: the summed wait is not comparable.
        """
        return (
            self.fetch_busy_s
            + self.admission_parked_s
            + self.decode_s
            + self.assemble_s
            + self.gather_s
            + self.batch_transform_s
        )


@dataclass(frozen=True)
class Depths:
    """Sampled pressure. Depths come from the consumer thread; peaks from their owners."""

    batch_queue_capacity: int = 0
    batch_queue_peak: int = 0
    batch_queue_samples: int = 0
    batch_queue_empty: int = 0  # samples that found nothing queued
    batch_queue_full_enough: int = 0  # samples at >= FULL_ENOUGH of capacity
    inflight_peak: int = 0
    max_inflight: int = 0
    decode_queue_peak: int = 0  # tiles submitted to the decode pool but not yet done
    decode_threads: int = 0
    resident_peak: int = 0  # distinct outer chunks held at once
    resident_peak_bytes: int = 0
    budget_bytes: int | None = None

    @property
    def starved_frac(self) -> float:
        """Share of consumer samples that found the batch queue empty."""
        if not self.batch_queue_samples:
            return 0.0
        return self.batch_queue_empty / self.batch_queue_samples

    @property
    def fed_frac(self) -> float:
        """Share of consumer samples that found the queue at least half full."""
        if not self.batch_queue_samples:
            return 0.0
        return self.batch_queue_full_enough / self.batch_queue_samples


@dataclass(frozen=True)
class PassStats:
    """One pass over one split: counters, depths, times, and the stage they accuse."""

    split: str
    epoch: int
    batches: int = 0
    cache_hits: int = 0
    cache_misses: int = 0
    bad_chunks: int = 0
    wall_s: float = 0.0
    times: StageTimes = field(default_factory=StageTimes)
    depths: Depths = field(default_factory=Depths)

    @property
    def consumer_idle(self) -> bool:
        """True when the caller's loop body did essentially nothing.

        A `for batch in ds.train: pass` loop takes batches as fast as they are produced, so
        the queue is empty on every sample no matter how fast the loader is. That is a
        throughput measurement, not a starved pipeline, and saying "the queue ran empty" of
        it would be true and useless.
        """
        return self.wall_s > 0 and self.times.consumer_s / self.wall_s < IDLE_CONSUMER

    @property
    def limiting_stage(self) -> Stage:
        """The stage to go fix, by :func:`bottleneck`."""
        return bottleneck(self)[0]

    def as_dict(self) -> dict[str, object]:
        """A plain dict, for logging as JSON or asserting in a test."""
        d = asdict(self)
        d["limiting_stage"], d["advice"] = bottleneck(self)
        return d


def bottleneck(stats: PassStats) -> tuple[Stage, str]:
    """Which stage limited this pass, and what to do about it.

    A caller whose loop body does essentially nothing is answered first: with no training
    step there is no "the consumer is the constraint" to reach, whatever the queue looks
    like. Otherwise the rule reads the batch queue, because a full queue settles the
    question: every producer stage kept up and the consumer is the constraint, which is the
    state you want. Only once the queue is *repeatedly* empty is there a producer stage to
    accuse, and then the accusation comes from which one spent the time -- not from which
    one feels slow.

    Returns ``("unknown", ...)`` rather than guessing when the evidence does not separate
    the candidates: no samples, or no stage clearly dominant. A confident wrong answer here
    costs more than an admission, because it sends someone to tune the wrong knob.
    """
    d, t = stats.depths, stats.times
    if not d.batch_queue_samples:
        return "unknown", "no consumer samples: the pass ended before any batch was taken."
    saturated = d.inflight_peak >= d.max_inflight > 0
    if stats.consumer_idle:
        # Asked before the queue, because "the loader kept up, so your training step is the
        # constraint" is only an answer where a training step exists. A loop with no body
        # takes batches as fast as they are produced; whether the queue still reads as fed
        # is then a matter of how the producer threads interleave, and the starvation
        # thresholds below would fire on every such loop besides. Name what limits raw
        # throughput and say plainly what the number means.
        top, why = _dominant(t, saturated)
        share = t.consumer_s / stats.wall_s if stats.wall_s else 0.0
        return top, (
            f"your loop body took {t.consumer_s:.2f}s of {stats.wall_s:.1f}s wall "
            f"({share:.0%}), so the loader is nearly the whole program and the batch queue "
            "cannot stay fed however fast it gets -- read this as a throughput measurement, "
            f"not a starved pipeline. What limits that throughput is: {why}"
        )
    if d.fed_frac >= FULL_ENOUGH:
        return (
            "consumer",
            "the batch queue stayed fed, so the loader kept up and your training step is "
            "the constraint. This is the desired steady state -- nothing to tune here.",
        )
    if d.starved_frac < STARVED_ENOUGH:
        return (
            "unknown",
            f"the queue was empty on only {d.starved_frac:.0%} of samples, which is noise "
            "rather than a bottleneck.",
        )

    return _dominant(t, saturated)


def _dominant(t: StageTimes, saturated: bool) -> tuple[Stage, str]:
    """The stage owning the accounted producer time, or ``unknown`` if none clearly does."""
    total = t.producer_s
    if total <= 0:
        return "unknown", "no stage time was accounted."
    # Residency is settled first, because parking is backpressure: whatever is slow downstream
    # pins chunks until the budget fills, so its total tracks that stage and can beat it by any
    # margin. Measured on real passes -- max_inflight=1 gave residency 49% / store 45%, a heavy
    # batch_transform 49% / gather 45% under the GIL and wider free-threaded. Raising the budget
    # would have fixed none of them. So it is named only when no other stage is big enough to
    # explain it, and otherwise left out of the ranking rather than allowed to tie with its cause.
    work = {
        "store": t.fetch_busy_s,
        # Two timers each: ranking timers rather than stages would let a stage lose to itself.
        "decode": t.decode_s + t.assemble_s,
        "gather": t.gather_s + t.batch_transform_s,
    }
    ranked = sorted(work.items(), key=lambda kv: kv[1], reverse=True)
    (top, top_s), (runner, runner_s) = ranked[:2]
    parked = t.admission_parked_s / total
    if top_s / total < RESIDENCY_YIELD:  # so parking holds over 40%: three stages under 20%
        return "residency", advice_for("residency")
    worked = total - t.admission_parked_s
    if top_s / worked < DOMINANT:
        return (
            "unknown",
            f"the queue ran empty but no stage owned more than {top_s / worked:.0%} of "
            "accounted time: the cost is spread, so there is no single knob to turn.",
        )
    if (top_s - runner_s) / worked < SEPARATION:
        return (
            "unknown",
            f"{top} ({top_s / worked:.0%}) and {runner} ({runner_s / worked:.0%}) are within "
            f"{SEPARATION:.0%} of each other: this pass is limited by both, and fixing "
            "either alone moves it to the other. Address them together.",
        )
    advice = advice_for("store_saturated" if top == "store" and saturated else top)
    if parked >= RESIDENCY_YIELD:
        advice += (
            f" Admission also parked on the residency budget ({parked:.0%} of accounted time), "
            "but that is most likely backpressure from this stage rather than a budget that is "
            "too small: chunks stay pinned while a slow stage drains them. Fix this first and "
            "check whether the parking goes with it."
        )
    return top, advice  # type: ignore[return-value]


def advice_for(stage: str) -> str:
    """What to do about ``stage``, in one sentence the log line can carry."""
    advice = {
        "residency": (
            "admission parked on the residency budget: the pool could not allocate the "
            "next chunk. Raise cache_budget_bytes, or lower batch_size, block_chunks, or "
            "the number of concurrent iterations. This is the state that otherwise "
            "presents as slow storage."
        ),
        "store": (
            "the loader waited on the store. Raise max_inflight, and check the store is "
            "in-region and the backend is the fast one for it."
        ),
        "store_saturated": (
            "the loader waited on the store with every one of its max_inflight permits in "
            "use. Raise max_inflight and re-measure -- but if throughput stops improving, "
            "the store or the network is the floor and this is the honest answer rather "
            "than a knob left unturned. Check region and backend before concluding that."
        ),
        "decode": (
            "codec decode and chunk_transform dominated. Raise decode_threads, and check "
            "the chunk_transform is vectorized numpy that releases the GIL -- a "
            "per-element Python transform serializes the whole decode pool."
        ),
        "gather": (
            "batch assembly dominated. Check the gather run length (see describe()) and "
            "any batch_transform, which runs per batch on the producer thread."
        ),
    }
    return advice[stage]


class Occupancy:
    """How long a stage had work in it: ``with occupancy:`` around each task, loop thread only.

    Tasks overlap, so there are two different answers and they are named apart. ``busy_s`` is
    wall time with at least one task inside; ``summed_s`` adds up every task's own time, and
    grows with concurrency. Only ``busy_s`` may be ranked against another stage (#95).

    One instance is shared by every overlapping task, so it keeps nothing per task. The body may
    await: each update runs to completion on the one thread that writes here.
    """

    __slots__ = ("_last", "busy_s", "depth", "peak", "summed_s")

    def __init__(self) -> None:
        self.busy_s = 0.0
        self.summed_s = 0.0
        self.depth = 0
        self.peak = 0
        self._last = 0.0

    def _advance(self) -> None:
        """Bill the time since the last change to the tasks that were inside for it."""
        now = time.perf_counter()
        if self.depth:
            self.busy_s += now - self._last
            self.summed_s += self.depth * (now - self._last)
        self._last = now

    def __enter__(self) -> None:
        self._advance()
        self.depth += 1
        self.peak = max(self.peak, self.depth)

    def __exit__(self, *exc: object) -> None:
        self._advance()
        self.depth -= 1


class StatsCollector:
    """Mutable accumulator behind :class:`PassStats`. **Lock-free by ownership.**

    There is no lock here, and that is a design constraint rather than an omission: a
    float ``+=`` is three bytecodes and is not atomic under the GIL, let alone off it. The
    counters are safe because **every field has exactly one writing thread**:

    ==============================================  ====================================
    field                                           sole writer
    ==============================================  ====================================
    ``fetch``, ``decode`` (:class:`Occupancy`)      the event loop
    ``admission_parked_s``                          the event loop
    ``decode_s``, ``assemble_s``                    the event loop
    ``gather_s``, ``batch_transform_s``             the producer thread
    batch-queue depth samples                       the consumer thread
    ==============================================  ====================================

    Decode is the case that has to be *made* to fit: it runs on the decode pool's threads.
    So the pool thread measures its own ``thread_time`` and **returns** the delta, and the
    coroutine awaiting it does the add back on the loop. The decode threads never touch
    this object -- which is also why ``decode_s`` is honest CPU time rather than the GIL
    wait a wall clock around the hop would have recorded.

    Reads happen once, at pass teardown, behind edges that already exist: ``producer.join()``
    publishes the producer's fields and the scheduler's ``close()`` publishes the loop's.
    Snapshotting before either would be a race for the sake of a slightly shorter function.
    """

    __slots__ = (
        "admission_parked_s",
        "assemble_s",
        "batch_transform_s",
        "consumer_s",
        "decode",
        "decode_s",
        "fetch",
        "gather_s",
        "queue_capacity",
        "queue_empty",
        "queue_full_enough",
        "queue_peak",
        "queue_samples",
    )

    def __init__(self, queue_capacity: int = 0) -> None:
        self.fetch = Occupancy()  # reads outstanding at the store
        self.decode = Occupancy()  # tiles handed to the decode pool, queued or running
        self.admission_parked_s = 0.0
        self.decode_s = 0.0
        self.assemble_s = 0.0
        self.gather_s = 0.0
        self.batch_transform_s = 0.0
        self.consumer_s = 0.0
        self.queue_capacity = queue_capacity
        self.queue_samples = 0
        self.queue_empty = 0
        self.queue_full_enough = 0
        self.queue_peak = 0

    # -- consumer thread ---------------------------------------------------------

    def sample_queue(self, depth: int) -> None:
        """Record the batch queue's depth as the consumer found it. Consumer thread only.

        Sampled at the moment of the ``get``, which is the only moment whose answer means
        anything: a depth read from another thread describes a queue nobody was asking of.
        """
        self.queue_samples += 1
        if depth == 0:
            self.queue_empty += 1
        elif self.queue_capacity and depth / self.queue_capacity >= FULL_ENOUGH:
            self.queue_full_enough += 1
        if depth > self.queue_peak:
            self.queue_peak = depth

    # -- teardown ----------------------------------------------------------------

    def times(self) -> StageTimes:
        """The stage totals. Call after ``join()`` and ``close()``; see the class docstring."""
        return StageTimes(
            fetch_wait_s=self.fetch.summed_s,
            fetch_busy_s=self.fetch.busy_s,
            admission_parked_s=self.admission_parked_s,
            decode_s=self.decode_s,
            assemble_s=self.assemble_s,
            gather_s=self.gather_s,
            batch_transform_s=self.batch_transform_s,
            consumer_s=self.consumer_s,
        )


def format_pass(stats: PassStats) -> str:
    """The one-line-per-stage human view, for the per-epoch log."""
    d, t = stats.depths, stats.times
    stage, advice = bottleneck(stats)
    budget = "unbounded" if d.budget_bytes is None else f"{d.budget_bytes / 2**20:.0f} MiB"
    return (
        f"epoch {stats.epoch} ({stats.split}): {stats.batches} batches in {stats.wall_s:.1f}s"
        f" | queue {d.batch_queue_peak}/{d.batch_queue_capacity}"
        f" (empty {d.starved_frac:.0%}, fed {d.fed_frac:.0%})"
        f" | inflight peak {d.inflight_peak}/{d.max_inflight}"
        f" | decode peak {d.decode_queue_peak}/{d.decode_threads}"
        f" | resident {d.resident_peak} chunks, {d.resident_peak_bytes / 2**20:.0f} MiB"
        f" of {budget}"
        f" | consumer {t.consumer_s:.2f}s"
        f" | wait fetch {t.fetch_wait_s:.2f}s (busy {t.fetch_busy_s:.2f}s),"
        f" parked {t.admission_parked_s:.2f}s"
        f" | cpu decode {t.decode_s:.2f}s, assemble {t.assemble_s:.2f}s,"
        f" gather {t.gather_s:.2f}s, batch_tf {t.batch_transform_s:.2f}s"
        f" | limited by: {stage} -- {advice}"
    )
