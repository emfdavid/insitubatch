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

**Ranking happens on one clock: the producer thread's.** Stages overlap, so their own totals do
not add up to anything and the largest is not necessarily the limit. The producer is different:
it does one thing at a time, and every batch passes through it. Each second of it is either
waiting for chunks or assembling a batch, so that split is settled first, and the wait is then
divided between the store and the decode pool by how long each was occupied (:func:`_shares`).

**A total summed over tasks or threads never ranks.** Many tiles are in flight at once, so
``fetch_wait_s`` is task-seconds: it grows with ``max_inflight`` and can exceed the whole pass.
``decode_s`` grows the same way with ``decode_threads``. Ranking those sums blamed the store
(#95), then the decode pool (#108), for passes a ``batch_transform`` was limiting. Every field of
:class:`StageTimes` says which kind it is; the ``*_busy_s`` ones are the wall-clock ones.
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

# Parking on the residency budget for at least this share of the accounted time is worth a
# sentence beside the stage that was named, so nobody reads the large total as a second cause.
PARKED_ENOUGH = 0.2


@dataclass(frozen=True)
class StageTimes:
    """Cumulative seconds by stage. See the module docstring for the units rule.

    ``tests/data/verdict_replays.json`` holds these as recorded from real passes. Changing what a
    field measures makes that recording wrong without failing a test, so re-record it:
    ``python -m bench.verdict_truth --record tests/data/verdict_replays.json``.
    """

    # Wall time in the producer thread, which does one of these at a time. These rank.
    chunk_wait_s: float = 0.0  # blocked until the chunks a batch needs are ready
    gather_busy_s: float = 0.0  # batch assembly
    batch_transform_busy_s: float = 0.0  # the user batch stage, waiting included

    # Wall time with at least one tile in the stage. These divide up ``chunk_wait_s``.
    fetch_busy_s: float = 0.0  # a read outstanding at the store
    decode_busy_s: float = 0.0  # a tile on the decode pool, queued or running
    admission_parked_s: float = 0.0  # admission blocked on the residency budget

    # CPU seconds (thread_time). The decode pair is summed over the pool's threads.
    decode_s: float = 0.0  # codec work
    assemble_s: float = 0.0  # tile assembly + chunk_transform
    gather_s: float = 0.0  # batch assembly
    batch_transform_s: float = 0.0  # the user batch stage

    fetch_wait_s: float = 0.0  # wall time awaiting the store, summed over reads
    consumer_s: float = 0.0  # wall time the caller spent between batches

    @property
    def producer_s(self) -> float:
        """The producer thread's accounted wall time, the denominator for a stage's share.

        Excludes ``consumer_s``, which is the caller's own work and not a stage we can tune,
        and the time the producer spent blocked on a full batch queue, which is the same thing.
        """
        return self.chunk_wait_s + self.gather_busy_s + self.batch_transform_busy_s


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
    if stats.consumer_idle:
        # Asked before the queue, because "the loader kept up, so your training step is the
        # constraint" is only an answer where a training step exists. A loop with no body
        # takes batches as fast as they are produced; whether the queue still reads as fed
        # is then a matter of how the producer threads interleave, and the starvation
        # thresholds below would fire on every such loop besides. Name what limits raw
        # throughput and say plainly what the number means.
        top, why = _dominant(t, d)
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

    return _dominant(t, d)


def _shares(t: StageTimes) -> dict[Stage, float]:
    """Each stage's seconds of the producer's time. They sum to ``producer_s``.

    The wait for chunks belongs to whatever kept them from being ready. The store and the
    decode pool overlap, so they split it in proportion to how long each was occupied. What
    neither could have covered goes to ``residency`` if admission was parked, and otherwise to
    ``unknown``: something we do not time held the pass up.
    """
    occupied = t.fetch_busy_s + t.decode_busy_s
    explained = min(t.chunk_wait_s, occupied)
    idle = t.chunk_wait_s - explained
    parked = min(idle, t.admission_parked_s)
    return {
        "store": explained * t.fetch_busy_s / occupied if occupied else 0.0,
        "decode": explained * t.decode_busy_s / occupied if occupied else 0.0,
        "residency": parked,
        "gather": t.gather_busy_s + t.batch_transform_busy_s,
        "unknown": idle - parked,
    }


def _dominant(t: StageTimes, d: Depths) -> tuple[Stage, str]:
    """The stage owning the producer's time, or ``unknown`` if none clearly does."""
    total = t.producer_s
    if total <= 0:
        return "unknown", "no stage time was accounted."
    shares = _shares(t)
    ranked = sorted(shares.items(), key=lambda kv: kv[1], reverse=True)
    (top, top_s), (runner, runner_s) = ranked[:2]
    if top_s / total < DOMINANT:
        return (
            "unknown",
            f"the queue ran empty but no stage owned more than {top_s / total:.0%} of "
            "accounted time: the cost is spread, so there is no single knob to turn.",
        )
    if top == "unknown":
        return (
            "unknown",
            f"the loader waited for chunks with no read or decode outstanding for "
            f"{top_s / total:.0%} of accounted time, so none of the stages we time explains it.",
        )
    if (top_s - runner_s) / total < SEPARATION:
        other = "time no stage explains" if runner == "unknown" else runner
        return (
            "unknown",
            f"{top} ({top_s / total:.0%}) and {other} ({runner_s / total:.0%}) are within "
            f"{SEPARATION:.0%} of each other: this pass is limited by both, and fixing "
            "either alone moves it to the other. Address them together.",
        )
    if top == "gather":
        # Wall time the batch stage did not spend computing is either its own waiting (I/O,
        # threads it started) or its wait for the GIL while the decode pool's Python ran. Only
        # the second is the decode pool's doing, and it cannot exceed the CPU that pool burned.
        # Name gather only if it would still lead with all of that handed back.
        waited = max(0.0, top_s - t.gather_s - t.batch_transform_s)
        contested = min(waited, t.decode_s + t.assemble_s)
        if top_s - contested <= shares["decode"] + contested:
            return (
                "unknown",
                f"batch assembly and batch_transform took {top_s:.1f}s but computed for only "
                f"{top_s - waited:.1f}s, while the decode pool was busy. Either they wait on "
                "something of their own, or a chunk_transform holds the GIL and stalls them. "
                "Time each transform alone to tell which.",
            )
    advice = _advice(top, d)
    parked = t.admission_parked_s / total
    if top != "residency" and parked >= PARKED_ENOUGH:
        # Parking is backpressure: whatever is slow downstream pins chunks until the budget
        # fills, so its total tracks that stage and can exceed it by any margin.
        advice += (
            f" Admission also parked on the residency budget (for {parked:.0%} as long as the "
            "accounted time), but that is most likely backpressure from this stage rather than "
            "a budget that is too small: chunks stay pinned while a slow stage drains them. Fix "
            "this first and check whether the parking goes with it."
        )
    return top, advice


def _advice(stage: Stage, d: Depths) -> str:
    """The advice for ``stage``, given which limits this pass actually reached."""
    saturated = d.inflight_peak >= d.max_inflight > 0
    if stage == "store" and saturated:
        return advice_for("store_saturated")
    if stage == "decode" and 0 < d.decode_queue_peak < d.decode_threads:
        # A read holds its permit through its decode, so the permits cap the decodes too. With
        # threads left over, adding more changes nothing: say what kept them short of work.
        used = f"At most {d.decode_queue_peak} of {d.decode_threads} decode threads had work. "
        return used + advice_for("decode_few_permits" if saturated else "decode_few_chunks")
    return advice_for(stage)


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
            "codec decode and chunk_transform dominated, with every decode thread in use. "
            "Check the chunk_transform is vectorized numpy that releases the GIL -- a "
            "per-element Python transform serializes the whole decode pool. Then, if there "
            "are cores to spare, raise ds.scheduler_config.decode_threads."
        ),
        "decode_few_permits": (
            "codec decode and chunk_transform dominated, and max_inflight is what limits how "
            "many run at once: a read holds its permit until it is decoded. Raise max_inflight, "
            "and check the chunk_transform is vectorized numpy that releases the GIL."
        ),
        "decode_few_chunks": (
            "codec decode and chunk_transform dominated, but the pass reads only so far ahead "
            "and there were too few chunks in reach to go round. Raise block_chunks if memory "
            "allows, and check the chunk_transform is vectorized numpy that releases the GIL."
        ),
        "gather": (
            "batch assembly dominated. Check the gather run length (see describe()) and "
            "any batch_transform, which runs per batch on the producer thread: both what it "
            "computes and what it waits for."
        ),
    }
    return advice[stage]


class Occupancy:
    """How long a stage had work in it: ``with occupancy:`` around each task, from one thread.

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
    ``chunk_wait``, ``gather``,                     the producer thread
    ``batch_transform`` (:class:`Occupancy`)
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
        "batch_transform",
        "batch_transform_s",
        "chunk_wait",
        "consumer_s",
        "decode",
        "decode_s",
        "fetch",
        "gather",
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
        self.chunk_wait = Occupancy()  # the producer, blocked until a batch's chunks are ready
        self.gather = Occupancy()
        self.batch_transform = Occupancy()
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
            chunk_wait_s=self.chunk_wait.busy_s,
            gather_busy_s=self.gather.busy_s,
            batch_transform_busy_s=self.batch_transform.busy_s,
            fetch_busy_s=self.fetch.busy_s,
            decode_busy_s=self.decode.busy_s,
            fetch_wait_s=self.fetch.summed_s,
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
        f" | producer wait {t.chunk_wait_s:.2f}s, gather {t.gather_busy_s:.2f}s,"
        f" batch_tf {t.batch_transform_busy_s:.2f}s"
        f" | busy fetch {t.fetch_busy_s:.2f}s (summed {t.fetch_wait_s:.2f}s),"
        f" decode {t.decode_busy_s:.2f}s, parked {t.admission_parked_s:.2f}s"
        f" | cpu decode {t.decode_s:.2f}s, assemble {t.assemble_s:.2f}s,"
        f" gather {t.gather_s:.2f}s, batch_tf {t.batch_transform_s:.2f}s"
        f" | limited by: {stage} -- {advice}"
    )
