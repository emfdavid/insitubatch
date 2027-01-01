"""What will this dataset actually do? -- a static report, before anything runs.

``InSituDataset.describe()`` answers from **geometry and configuration only**: it opens no
store, fetches nothing, and runs no pass. That is the point. The facts it reports -- a
360-byte gather run, a 2x ragged residency multiplier, a budget sized for one iteration
when you meant to run two -- are exactly the ones you want *before* waiting an hour to
discover them, and a report that had to touch the store would be unusable in the situation
it exists for.

It is deliberately on demand. Construction stays quiet (bar the two warnings that already
fire), because layout advice on every dataset you build teaches people to skim our logs.

Runtime facts -- queue depths, per-stage timing, cache hits, peak residency -- are a
different surface with a different cost model, and live in #45.

:func:`working_set_bytes` is shared with :class:`~insitubatch.source.InSituDataset`, which
sizes its automatic budget with it. One formula, called twice: a report that predicted a
different number from the one the engine uses would be worse than no report.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import TYPE_CHECKING, Literal, TextIO, TypedDict

import numpy as np

from .pool import slot_charge_bytes
from .shuffle import shuffle_quality
from .split import SplitManifest, valid_anchor_range
from .transforms import transform_scope, unwrap_transform
from .types import ArrayGeometry, SplitName

if TYPE_CHECKING:  # pragma: no cover - typing only, keeps summary importable from source
    from .source import InSituDataset

# The measured cliff sits between ~1.4 KiB and ~360 B of contiguous gather run (#43): at
# 1440 B chunked gather is at parity or faster, at 360 B it costs 1.84-2.20x. 1 KiB is
# inside that band, so it flags the losing side without crying wolf at the parity point.
MIN_GATHER_RUN_BYTES = 1024

# Peak RssAnon divided by the accounted total, measured on the chunked-slot pool (#36,
# re-measured 2026-09-01 after #41: 1.22-1.27x over four runs, MALLOC_ARENA_MAX 32 and 64).
# One geometry, so it is a rule of thumb for the estimated row -- not a per-dataset model.
ALLOCATOR_RETENTION = 1.25

# With one stored chunk per outer chunk, every read in flight costs a whole chunk. That is worth
# a note only when those reads are a real share of memory: below a quarter of the residency
# budget, splitting the chunks would mean rewriting the store to save little (#96).
MATERIAL_INFLIGHT = 0.25


class VariableReport(TypedDict):
    """One variable's geometry, and the per-chunk bytes derived from it."""

    label: str
    path: str
    dtype: str
    shape: tuple[int, ...]
    chunks: tuple[int, ...]
    sample_axis: int
    sample_chunk_size: int
    n_samples: int
    n_chunks: int
    n_chunks_read: int  # of those, how many any split reads, through any view of the array
    offset: int
    inner_shape: tuple[int, ...]
    inner_chunks: tuple[int, ...]
    stored_chunks_per_chunk: int
    stored_chunk_bytes: int
    logical_chunk_bytes: int
    slot_bytes: int
    ragged_multiplier: float
    gather_run_bytes: int
    output_inner_shape: tuple[int, ...]
    output_dtype: str


class MemoryReport(TypedDict):
    """The accounted pieces of the memory model, evaluated for this configuration."""

    iterations: int
    residency_bytes: int
    inflight_bytes: int
    queue_bytes: int
    scratch_bytes: int
    accounted_bytes: int
    estimated_peak_bytes: int
    budget_is_automatic: bool
    working_set_bytes: int


class ConfigReport(TypedDict):
    """What the dataset resolved to -- derived values, not the arguments passed in."""

    batch_size: int
    block_chunks: int
    block_chunks_requested: int
    max_inflight: int
    prefetch_depth: int
    shuffle: bool
    seed: int
    cache_budget_bytes: int
    cache_dir: str | None
    persist: bool
    readonly_cache: bool
    chunk_transforms: tuple[str, ...]
    batch_transforms: tuple[str, ...]
    assembles: bool
    windowed: bool
    offsets: dict[str, int]
    samples_per_chunk: int
    n_chunks: dict[str, int]
    split_chunks: dict[str, int]
    drawable_samples: dict[str, int]
    shuffle_quality: float | None


class Note(TypedDict):
    """One finding. ``severity`` separates "this will hurt" from "worth knowing".

    ``subject`` names every variable the finding applies to, joined by ``", "``.
    """

    code: str
    severity: Literal["warn", "note"]
    subject: str
    message: str


class DatasetReport(TypedDict):
    """The whole static picture. Returned by :meth:`InSituDataset.describe`."""

    variables: dict[str, VariableReport]
    config: ConfigReport
    memory: MemoryReport
    notes: list[Note]


def gather_run_bytes(geom: ArrayGeometry) -> int:
    """Bytes written per contiguous run when ``gather`` places a stored chunk.

    A stored chunk is contiguous in itself, but it lands in a *sub-rectangle* of the batch,
    so a run breaks at the first axis where the chunk is narrower than the array. Walking
    inward from the last axis, the run extends while the chunk spans the full extent; the
    first axis that does not span ends it. When every inner axis spans (one stored chunk per
    outer chunk), the whole tile is one run.

    This is the quantity behind the short-run warning: it is set by the innermost extent,
    which is why full-width slabs ``(1, k, W)`` beat square tiles of the same byte size.
    """
    inner_shape, inner_chunks = geom.inner_shape, geom.inner_chunks
    run = geom.dtype.itemsize
    for extent, chunk in zip(reversed(inner_shape), reversed(inner_chunks), strict=True):
        run *= int(chunk)
        if chunk != extent:
            break
    return run


def chunks_read(
    geoms: Iterable[ArrayGeometry], manifest: SplitManifest, ref_spc: int
) -> dict[str, int]:
    """How many chunks of each array the splits read, by path: every split, every view of it.

    No pass can hold or fetch more than this, so it caps whatever the window asks for.
    """
    anchors = np.unique(np.concatenate([np.asarray(c, np.int64) for c in manifest.chunks.values()]))
    touched: dict[str, list[np.ndarray]] = {}
    for g in geoms:
        first = anchors * ref_spc + g.offset
        lo = first // g.sample_chunk_size
        hi = (first + ref_spc - 1) // g.sample_chunk_size
        width = int((hi - lo).max(initial=0))
        ids = np.concatenate([np.minimum(lo + k, hi) for k in range(width + 1)])
        touched.setdefault(g.path, []).append(ids[(ids >= 0) & (ids < g.n_chunks)])
    return {path: len(np.unique(np.concatenate(ids))) for path, ids in touched.items()}


def split_bytes(
    geoms: list[ArrayGeometry],
    out_geoms: list[ArrayGeometry],
    manifest: SplitManifest,
    *,
    ref_spc: int,
    assembles: bool,
) -> int:
    """What the pool is charged with every chunk of every split resident at once."""
    largest: dict[str, int] = {}
    for g, o in zip(geoms, out_geoms, strict=True):
        charge = slot_charge_bytes(g, o, assembles=assembles)
        largest[g.path] = max(largest.get(g.path, 0), charge)
    counts = chunks_read(geoms, manifest, ref_spc)
    return sum(counts[path] * charge for path, charge in largest.items())


def working_set_bytes(
    geoms: list[ArrayGeometry],
    out_geoms: list[ArrayGeometry],
    manifest: SplitManifest,
    *,
    block_chunks: int,
    ref_spc: int,
    shuffle: bool,
    assembles: bool,
    releases_spill: bool = False,
) -> int:
    """The residency floor: what must be co-resident for one iteration to make progress.

    The current block plus one read-ahead block, every variable, because a batch draws
    across a whole block. Windows widen it (a windowed read crosses chunk boundaries), and
    shuffle plus windows widen it to the whole split, because a shuffled windowed read can
    spill into a chunk owned by any other block.

    ``releases_spill`` says the pass hands each block's chunks back as that block drains
    (:attr:`InSituDataset.reread_spill`), so the floor is three blocks and the split itself
    is not charged. Three because a block is released only after the batch draining it has
    gathered, while the wait for the next block happens before: a batch on a boundary holds
    the block behind it, the one it gathers, and the one it awaits. The floor must match what
    the pass will actually hold -- under-provisioning starves it mid-epoch, which fails like
    a hang rather than like a shortage.

    Charged with :func:`~insitubatch.pool.slot_charge_bytes`, which is what the pool will
    actually charge -- sizing from the assembled shape while the pool charges stored tiles
    under-provisions the budget, and the pool then starves mid-epoch, which is a hang-shaped
    failure rather than a slow one.

    Never more than :func:`split_bytes`: once everything the splits read fits, nothing waits.

    Sized from the **output** geometry: the pool caches post-transform chunks, so a regrid
    that grows (or shrinks) the data changes the footprint the budget must hold.
    """
    offsets = [g.offset for g in geoms]
    windowed = any(o != 0 for o in offsets)
    uniform_spc = len({g.sample_chunk_size for g in geoms}) == 1

    everything = split_bytes(geoms, out_geoms, manifest, ref_spc=ref_spc, assembles=assembles)

    def bytes_per_chunk(g: ArrayGeometry, o: ArrayGeometry) -> int:
        return slot_charge_bytes(g, o, assembles=assembles)

    pairs = list(zip(geoms, out_geoms, strict=True))
    if uniform_spc:
        # Every variable's chunk aligns to the reference grid, so a block reads exactly its
        # own chunks. Each variable is charged for what *its own* offset reads: an anchor
        # chunk's `spc` consecutive samples, shifted by that offset, land in one chunk when
        # the shift is a whole number of chunks and straddle exactly one boundary otherwise.
        #
        # Per variable, deliberately. The distance between *different* variables' offsets
        # says nothing about how many chunks either of them needs: forecast leads
        # `{24h, 240h}` on a one-sample-per-chunk store are two reads, not 216.
        spc0 = geoms[0].sample_chunk_size

        def chunks_per_anchor(g: ArrayGeometry) -> int:
            return 1 if g.offset % spc0 == 0 else 2

        per_anchor_all_vars = sum(chunks_per_anchor(g) * bytes_per_chunk(g, o) for g, o in pairs)
        blocks_resident = 3 if releases_spill else 2
        working_set = blocks_resident * block_chunks * per_anchor_all_vars
        if windowed and shuffle and not releases_spill:
            # Shuffle permutes chunk order, so a windowed read can spill into chunks owned by
            # any other block: a chunk admitted early may be needed late. Holding the whole
            # split resident is decode-once, the memory cost of windows when the spill is
            # retained; `releases_spill` is the other trade and skips this clamp entirely.
            # Only `.train` shuffles (eval views are sequential and spill only locally), so
            # size to the train split.
            #
            # Counted once per *array*, not once per view. The pool keys slots by
            # `(path, chunk)` and the planner collapses several windowed views of one array
            # into a single fetch, so `t2m.shift(0/24/240)` holds one slot per chunk between
            # them -- charging three triples the estimate for the case windows exist for.
            # Where views of one array disagree on slot size (a transform on one of them),
            # the largest is what that slot must hold.
            # The reach is added once, in chunks, rather than multiplied per variable: the
            # union of chunks a windowed pass touches is the split shifted by each offset,
            # so it runs past the split's edges by the offset range and no further. Sizing
            # to the split alone under-provisions exactly the sparse-lead case (measured:
            # a floor of 1,638 against a live set of 1,711), which starves mid-epoch.
            per_path: dict[str, int] = {}
            for g, o in pairs:
                per_path[g.path] = max(per_path.get(g.path, 0), bytes_per_chunk(g, o))
            span = max(offsets) - min(offsets)
            n_train_chunks = len(manifest.chunks[SplitName.TRAIN.value])
            reach = n_train_chunks + -(-span // spc0)
            working_set = max(working_set, reach * sum(per_path.values()))
        return min(working_set, everything)

    # Non-uniform chunk size: a variable maps the reference anchor grid onto its own chunks,
    # so a block touches a variable-specific chunk count. A 2-block read-ahead window of
    # 2*block_chunks*ref_spc anchor samples covers, per variable, ceil(window/spc)+1 of its
    # chunks (the +1 for boundary misalignment).
    #
    # The window is not widened by the offset span. A shift moves *which* chunks a variable
    # reads, not how many: the same `window` consecutive samples land in the same count of
    # its chunks wherever they start, and the +1 already pays for the misalignment. Adding
    # the span charged every variable for the distance to the furthest *other* offset.
    def var_bytes(g: ArrayGeometry, o: ArrayGeometry, samples: int) -> int:
        n_chunks = -(-samples // g.sample_chunk_size) + 1
        return n_chunks * bytes_per_chunk(g, o)

    window_samples = 2 * block_chunks * ref_spc
    working_set = sum(var_bytes(g, o, window_samples) for g, o in pairs)
    if shuffle:
        # Under shuffle a variable chunk can be needed by scattered blocks (a coarse chunk
        # straddling reference-block boundaries) -- like a window spill -- so hold the train
        # split resident per variable (decode-once). A tighter bound is future work;
        # different-axis-chunking is today a modest-sized microscopy case.
        train_samples = len(manifest.chunks[SplitName.TRAIN.value]) * ref_spc
        working_set = max(working_set, sum(var_bytes(g, o, train_samples) for g, o in pairs))
    return min(working_set, everything)


def _variable_report(
    label: str, src: ArrayGeometry, out: ArrayGeometry, *, assembles: bool, n_read: int
) -> VariableReport:
    stored = int(np.prod(src.tile_shape(), dtype=np.int64)) * src.dtype.itemsize
    logical = int(np.prod(out.slot_shape(0), dtype=np.int64)) * out.dtype.itemsize
    slot = slot_charge_bytes(src, out, assembles=assembles)
    # The grid's own cost: what is read against what is in bounds, whatever a transform does next.
    in_bounds = int(np.prod(src.slot_shape(0), dtype=np.int64)) * src.dtype.itemsize
    return VariableReport(
        label=label,
        path=src.path,
        dtype=str(src.dtype),
        shape=src.shape,
        chunks=src.chunks,
        sample_axis=src.sample_axis,
        sample_chunk_size=src.sample_chunk_size,
        n_samples=src.n_samples,
        n_chunks=src.n_chunks,
        n_chunks_read=n_read,
        offset=src.offset,
        inner_shape=src.inner_shape,
        inner_chunks=src.inner_chunks,
        stored_chunks_per_chunk=src.n_inner_chunks(0),
        stored_chunk_bytes=stored,
        logical_chunk_bytes=logical,
        slot_bytes=slot,
        ragged_multiplier=(src.chunk_bytes / in_bounds) if in_bounds else 1.0,
        gather_run_bytes=gather_run_bytes(src),
        output_inner_shape=out.inner_shape,
        output_dtype=str(out.dtype),
    )


def drawable_samples(geoms: dict[str, ArrayGeometry], manifest: SplitManifest) -> dict[str, int]:
    """How many anchors each split can actually draw, per split name.

    A split's chunk count is not the answer when the views are windowed: a variable reads
    ``anchor + offset``, so anchors whose window runs off the array are dropped, and a split
    lying entirely in that tail keeps its chunks and yields nothing. The two are different
    failures with the same symptom -- an iterator that produces no batches -- and only this
    number separates them.
    """
    ref = next(iter(geoms.values()))
    lo, hi = valid_anchor_range([g.offset for g in geoms.values()], ref.n_samples)
    out: dict[str, int] = {}
    for name, ids in manifest.chunks.items():
        total = 0
        for cid in ids:
            span = ref.samples_in_chunk(cid)
            total += max(0, min(hi, span.stop) - max(lo, span.start))
        out[name] = total
    return out


def _notes(variables: dict[str, VariableReport], cfg: ConfigReport) -> list[Note]:
    """Say when a layout is a problem, and why. This is the point of the report.

    Per-variable findings come first: they name the thing you can change. Variables with the
    same finding share one note, so a dozen arrays laid out alike, or a shifted view of an
    array already listed, do not repeat the paragraph. Only findings
    live here -- the two facts that hold for every dataset (the budget covers one
    iteration, glibc retains freed slots) are footnotes on the memory block, because a
    "note" that always fires is not a finding and teaches people to skip the section.
    """
    notes: list[Note] = []
    globals_: list[Note] = []

    for label, v in variables.items():
        field_bytes = v["stored_chunk_bytes"] // v["sample_chunk_size"]  # one sample's share
        # A chunk spanning the whole field is already one run, however short: a scalar or a
        # small vector has no layout that would lengthen it.
        if v["stored_chunks_per_chunk"] > 1 and v["gather_run_bytes"] < MIN_GATHER_RUN_BYTES:
            where = (
                "assembling a chunk for chunk_transform, on the decode pool, costs more"
                if cfg["assembles"]
                else "gather costs 1.8-2.2x"
            )
            notes.append(
                Note(
                    code="short-gather-run",
                    severity="warn",
                    subject=label,
                    message=(
                        f"{_bytes(v['gather_run_bytes'])} contiguous run per write "
                        f"(inner chunks {v['inner_chunks']} of {v['inner_shape']}). Below "
                        f"~{_bytes(MIN_GATHER_RUN_BYTES)}, {where}. The run is set by the "
                        "INNERMOST extents, so chunks that span the last axis, then the one "
                        "before it, give long runs and fewer decode tasks; square tiles lose "
                        "on both."
                    ),
                )
            )
        if v["ragged_multiplier"] > 1.001:
            how_long = (
                "Each chunk is charged the padded size until the chunk_transform has run."
                if cfg["assembles"]
                else "The budget charges the padded size; this is real memory."
            )
            notes.append(
                Note(
                    code="ragged-grid",
                    severity="note",
                    subject=label,
                    message=(
                        f"residency is {v['ragged_multiplier']:.3f}x the logical chunk: the "
                        f"chunk grid {v['inner_chunks']} does not divide {v['inner_shape']}, "
                        "and stored chunks are kept whole (padding included) rather than "
                        f"clipped. {how_long}"
                    ),
                )
            )
        inflight = _inflight_bytes([v], cfg["max_inflight"])
        material = inflight >= MATERIAL_INFLIGHT * cfg["cache_budget_bytes"]
        # Halving a field smaller than this would trade the note for a short-gather-run one.
        splittable = field_bytes >= 2 * MIN_GATHER_RUN_BYTES
        if v["stored_chunks_per_chunk"] == 1 and material and splittable:
            notes.append(
                Note(
                    code="single-inner-fat-chunk",
                    severity="note",
                    subject=label,
                    message=(
                        f"one stored chunk per outer chunk at "
                        f"{_bytes(v['stored_chunk_bytes'])}: concurrency and memory are "
                        f"coupled here, so each of max_inflight={cfg['max_inflight']} slots "
                        "costs a whole chunk. Inner-chunk the field to separate them."
                    ),
                )
            )

    for name, drawable in cfg["drawable_samples"].items():
        if drawable or not cfg["split_chunks"][name]:
            continue  # a split asked to be empty is not a finding; one that cannot draw is
        globals_.append(
            Note(
                code="split-yields-nothing",
                severity="warn",
                subject=name,
                message=(
                    f"the {name} split holds {cfg['split_chunks'][name]} chunk(s) but can "
                    f"draw no samples: every anchor in it is dropped by the window "
                    f"{sorted(set(cfg['offsets'].values()))}, which reaches past the array. "
                    "Iterating it yields nothing. Widen the split, or move it away from the "
                    "array's edge."
                ),
            )
        )

    if cfg["block_chunks"] != cfg["block_chunks_requested"]:
        globals_.append(
            Note(
                code="block-chunks-widened",
                severity="note",
                subject="config",
                message=(
                    f"block_chunks widened {cfg['block_chunks_requested']} -> "
                    f"{cfg['block_chunks']} so a {cfg['batch_size']}-sample batch fits one "
                    f"shuffle block at {cfg['samples_per_chunk']} samples/chunk. Below that, "
                    "a batch spans more blocks than the budget holds and the loader stalls."
                ),
            )
        )

    return _grouped(notes) + globals_


def _inflight_bytes(variables: Iterable[VariableReport], max_inflight: int) -> int:
    """The most the reads in flight can hold: every permit on the largest stored chunks.

    The splits can read fewer chunks than permits, and views of one array read the same chunks.
    """
    arrays = {v["path"]: (v["stored_chunk_bytes"], _stored_chunks(v)) for v in variables}
    total, permits = 0, max_inflight
    for size, count in sorted(arrays.values(), reverse=True):
        taken = min(permits, count)
        total += taken * size
        permits -= taken
    return total


def _stored_chunks(v: VariableReport) -> int:
    return v["n_chunks_read"] * v["stored_chunks_per_chunk"]


def _grouped(notes: list[Note]) -> list[Note]:
    """Merge notes that say the same thing, naming every subject, in first-seen order.

    The message carries the layout's own numbers, so equal text means an equal finding and
    arrays that differ keep separate notes.
    """
    merged: dict[tuple[str, str], Note] = {}
    for n in notes:
        seen = merged.setdefault((n["code"], n["message"]), n)
        if seen is not n:
            seen["subject"] += f", {n['subject']}"
    return list(merged.values())


def describe(ds: InSituDataset, *, iterations: int = 1) -> DatasetReport:
    """The static report. ``iterations`` is how many passes will share the pool at once."""
    if iterations < 1:
        raise ValueError(f"iterations must be >= 1, got {iterations}")

    assembles = bool(ds.chunk_transforms)
    n_read = chunks_read(ds.geometries.values(), ds.manifest, ds._ref_spc)
    variables = {
        label: _variable_report(
            label,
            ds.geometries[label],
            ds._out_geometries[label],
            assembles=assembles,
            n_read=n_read[ds.geometries[label].path],
        )
        for label in ds.variables
    }

    order = ds._draw_order(SplitName.TRAIN, ds.shuffle)
    quality = shuffle_quality(order.rows, ds._ref_spc) if len(order) > 1 else None

    cfg = ConfigReport(
        batch_size=ds.batch_size,
        block_chunks=ds.block_chunks,
        block_chunks_requested=ds._block_chunks_requested,
        max_inflight=ds.scheduler_config.max_inflight,
        prefetch_depth=ds.prefetch_depth,
        shuffle=ds.shuffle,
        seed=ds.seed,
        cache_budget_bytes=ds.cache_budget_bytes,
        cache_dir=str(ds._cache_dir) if ds._cache_dir is not None else None,
        persist=ds._persist,
        readonly_cache=ds._readonly_cache,
        chunk_transforms=tuple(_name(t) for t in ds.chunk_transforms),
        batch_transforms=tuple(_name(t) for t in ds.batch_transforms),
        assembles=assembles,
        windowed=any(g.offset != 0 for g in ds.geometries.values()),
        offsets={label: g.offset for label, g in ds.geometries.items()},
        samples_per_chunk=ds._ref_spc,
        n_chunks={label: v["n_chunks"] for label, v in variables.items()},
        split_chunks={name: len(ids) for name, ids in ds.manifest.chunks.items()},
        drawable_samples=drawable_samples(ds.geometries, ds.manifest),
        shuffle_quality=quality,
    )

    geoms = [ds.geometries[label] for label in ds.variables]
    out_geoms = [ds._out_geometries[label] for label in ds.variables]
    floor = working_set_bytes(
        geoms,
        out_geoms,
        ds.manifest,
        block_chunks=ds.block_chunks,
        ref_spc=ds._ref_spc,
        shuffle=ds.shuffle,
        assembles=assembles,
        releases_spill=ds.reread_spill,
    )
    inflight = _inflight_bytes(variables.values(), cfg["max_inflight"])
    batch_bytes = sum(
        int(np.prod(ds._out_geometries[label].inner_shape, dtype=np.int64))
        * ds._out_geometries[label].dtype.itemsize
        * ds.batch_size
        for label in ds.variables
    )
    queue = (ds.prefetch_depth + 1) * batch_bytes
    scratch = (
        sum(v["stored_chunk_bytes"] * v["stored_chunks_per_chunk"] for v in variables.values())
        if assembles
        else 0
    )
    everything = split_bytes(
        geoms, out_geoms, ds.manifest, ref_spc=ds._ref_spc, assembles=assembles
    )
    residency = min(ds.cache_budget_bytes * iterations, everything)
    mem = MemoryReport(
        iterations=iterations,
        residency_bytes=residency,
        inflight_bytes=inflight,
        queue_bytes=queue,
        scratch_bytes=scratch,
        accounted_bytes=residency + inflight + queue + scratch,
        estimated_peak_bytes=int((residency + inflight + queue + scratch) * ALLOCATOR_RETENTION),
        budget_is_automatic=ds.cache_budget_bytes == floor,
        working_set_bytes=floor,
    )

    return DatasetReport(variables=variables, config=cfg, memory=mem, notes=_notes(variables, cfg))


def _name(fn: object) -> str:
    """A transform's display name, with its scope when it has one.

    ``kelvin_to_celsius[2m_temperature]`` -- the report exists to say what a configuration
    will do, and that includes which variables each transform touches."""
    scope = transform_scope(fn) if callable(fn) else None
    base = unwrap_transform(fn) if scope is not None else fn  # type: ignore[arg-type]
    label = getattr(base, "__name__", type(base).__name__)
    return label if scope is None else f"{label}[{','.join(sorted(scope))}]"


def _bytes(n: int) -> str:
    """Bytes in the unit people think in at that size -- B, KiB, MiB, GiB."""
    if n < 1024:
        return f"{n} B"
    if n < 1 << 20:
        return f"{n / 1024:.1f} KiB"
    if n < 1 << 30:
        return f"{n / (1 << 20):.1f} MiB"
    return f"{n / (1 << 30):.2f} GiB"


def _dims(t: tuple[int, ...]) -> str:
    return "x".join(str(d) for d in t)


def print_summary(report: DatasetReport, file: TextIO | None = None) -> None:
    """Format :func:`describe` for a terminal. Numbers first, then what to do about them."""
    out: list[str] = []
    cfg, mem = report["config"], report["memory"]

    out.append("insitubatch dataset")
    out.append("")
    out.append("variables")
    for label, v in report["variables"].items():
        window = f"  window +{v['offset']}" if v["offset"] else ""
        out.append(f"  {label}{window}")
        out.append(
            f"    {_dims(v['shape'])} {v['dtype']}   chunks {_dims(v['chunks'])}"
            f"   sample axis {v['sample_axis']}"
        )
        out.append(
            f"    {v['n_chunks']} chunks of {v['sample_chunk_size']} sample(s)"
            f"   field {_dims(v['inner_shape'])} in {v['stored_chunks_per_chunk']} stored"
            f" chunk(s) of {_dims(v['inner_chunks'])}"
        )
        ragged = (
            f"   ragged {v['ragged_multiplier']:.3f}x" if v["ragged_multiplier"] > 1.001 else ""
        )
        out.append(
            f"    stored chunk {_bytes(v['stored_chunk_bytes'])}"
            f"   resident per chunk {_bytes(v['slot_bytes'])}{ragged}"
            f"   gather run {_bytes(v['gather_run_bytes'])}"
        )
        if v["output_inner_shape"] != v["inner_shape"] or v["output_dtype"] != v["dtype"]:
            out.append(
                f"    after chunk_transform: field {_dims(v['output_inner_shape'])}"
                f" {v['output_dtype']}"
            )

    spc = cfg["samples_per_chunk"]
    out.append("")
    out.append("configuration (resolved)")
    widened = (
        f" (raised from {cfg['block_chunks_requested']})"
        if cfg["block_chunks"] != cfg["block_chunks_requested"]
        else ""
    )
    out.append(
        f"  batch_size {cfg['batch_size']}   block_chunks {cfg['block_chunks']}{widened}"
        f"   max_inflight {cfg['max_inflight']}   prefetch_depth {cfg['prefetch_depth']}"
    )
    quality = "n/a" if cfg["shuffle_quality"] is None else f"{cfg['shuffle_quality']:.2f}"
    out.append(
        f"  shuffle {'on' if cfg['shuffle'] else 'off'} (seed {cfg['seed']}, quality {quality})"
        f"   window {'yes' if cfg['windowed'] else 'no'}"
        f"   shuffle pool {cfg['block_chunks'] * spc} samples"
        f" for a {cfg['batch_size']}-sample batch"
    )
    splits = "  ".join(
        f"{k} {n}" + (f" ({cfg['drawable_samples'][k]} drawable)" if cfg["windowed"] else "")
        for k, n in cfg["split_chunks"].items()
    )
    out.append(f"  splits (chunks)  {splits}")
    cache = cfg["cache_dir"] or "heap"
    # read-only is worth a line of its own: it changes what the run *does* (serves only what
    # is already cached, and raises on a miss rather than fetching), which is exactly what a
    # "what will this cost" report exists to tell you before it costs it.
    mode = ", read-only" if cfg["readonly_cache"] else (", persist" if cfg["persist"] else "")
    out.append(f"  cache backing {cache}{mode}")
    if cfg["chunk_transforms"]:
        out.append(f"  chunk_transforms {', '.join(cfg['chunk_transforms'])} (slot assembles)")
    if cfg["batch_transforms"]:
        out.append(f"  batch_transforms {', '.join(cfg['batch_transforms'])}")

    auto = " (automatic: the working-set floor)" if mem["budget_is_automatic"] else ""
    out.append("")
    out.append(f"memory, accounted, for {mem['iterations']} concurrent iteration(s)")
    asked = cfg["cache_budget_bytes"] * mem["iterations"]
    held = f"budget{auto}" if asked <= mem["residency_bytes"] else "every chunk the splits read"
    out.append(f"  residency   {_bytes(mem['residency_bytes']):>12}   {held}")
    chunks = sum({v["path"]: _stored_chunks(v) for v in report["variables"].values()}.values())
    held = (
        "max_inflight x stored chunk"
        if chunks >= cfg["max_inflight"]
        else f"all {chunks} stored chunks the splits read, fewer than max_inflight"
    )
    out.append(f"  in flight   {_bytes(mem['inflight_bytes']):>12}   {held}")
    # Their output is unknown until they run, and this report runs nothing.
    sized = ", before batch_transforms" if cfg["batch_transforms"] else ""
    out.append(
        f"  batch queue {_bytes(mem['queue_bytes']):>12}   (prefetch_depth + 1) x batch{sized}"
    )
    if mem["scratch_bytes"]:
        out.append(f"  scratch     {_bytes(mem['scratch_bytes']):>12}   chunk_transform assembly")
    out.append(f"  accounted   {_bytes(mem['accounted_bytes']):>12}   sum of the rows above")
    out.append(
        f"  ESTIMATED   {_bytes(mem['estimated_peak_bytes']):>12}"
        f"   accounted x {ALLOCATOR_RETENTION} -- plan for this"
    )
    out.append("")
    footnotes = [
        f"The x{ALLOCATOR_RETENTION} is allocator retention, not slack we can spend: slot "
        "buffers are freed per chunk and glibc keeps them under its dynamic mmap threshold "
        "instead of returning them to the kernel. It is a rule of thumb measured on one "
        "geometry (#36); your own ratio can differ.",
    ]
    if mem["iterations"] == 1:
        footnotes.append(
            "Sized for ONE iteration. Every active iteration shares this pool and holds its "
            "own chunk references, so zip(ds.train, ds.val) or two DataLoaders need ~N x the "
            "residency. Pass describe(iterations=N) to size it, cache_budget_bytes to buy it."
        )
    for note in footnotes:
        out.append(f"  {_wrap(note, width=88, indent=4)}")

    warns = [n for n in report["notes"] if n["severity"] == "warn"]
    notes = [n for n in report["notes"] if n["severity"] == "note"]
    for heading, group in (("warnings", warns), ("notes", notes)):
        if not group:
            continue
        out.append("")
        out.append(heading)
        for n in group:
            body = _wrap(n["message"], width=88, indent=6)
            out.append(f"  [{n['subject']}] {body.lstrip()}")

    print("\n".join(out), file=file)


def _wrap(text: str, *, width: int, indent: int) -> str:
    words, lines, cur = text.split(), [], ""
    for w in words:
        if cur and len(cur) + 1 + len(w) > width:
            lines.append(cur)
            cur = w
        else:
            cur = f"{cur} {w}" if cur else w
    lines.append(cur)
    pad = " " * indent
    return f"\n{pad}".join(lines)


__all__ = ["DatasetReport", "describe", "print_summary", "split_bytes", "working_set_bytes"]
