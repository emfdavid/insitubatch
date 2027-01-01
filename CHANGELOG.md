# Changelog

## Unreleased

- **The memory estimate and budget were too high for small splits and shrinking transforms.
  Part of #115.**
  - Memory was charged for `2 × block_chunks` chunks and `max_inflight` reads even when the splits
    have fewer. One 12.7 GiB chunk was estimated at 570 GiB with the default settings. Both are now
    capped at what the splits read, and a budget that holds all of it is accepted, for any number of
    concurrent iterations.
  - A chunk stayed charged at its stored size after a `chunk_transform` had shrunk it, so the cache
    kept fewer chunks than it had room for. The charge now drops once the transform has run.
  - A transform that returns a slice no longer keeps the whole chunk in memory, and one that returns
    a dtype it did not declare is held at the declared one. A wrong shape now always raises; one that
    numpy could broadcast used to give wrong values.
  - The `ragged-grid` note reported the transform's ratio as the chunk grid's.

- **Docs fixes from a usability test.** The README shows a complete transform of each kind. Tuning says
  what a `chunk_transform` adds to memory, and what to lower first when a run does not fit, with a
  worked example. The README's cache rules say that an idle writer still excludes readers.

- **The `decode` verdict told you to add threads when threads were already idle.** A read holds its
  `max_inflight` permit until it is decoded, so at `max_inflight=1` one chunk decodes at a time
  however many threads there are. The advice now names `max_inflight`, or `block_chunks` when too few
  chunks were in reach, and only suggests more `decode_threads` when all of them had work.

- **The `cache_dir` lock error could blame a process that had already exited.** When readers held the
  cache, it named the last writer's PID as the live holder. It now says that readers hold it, and a
  reader refused by an idle writer is told the cache stays locked until `ds.close()`.

- **New docs page: How it works.** It follows one batch from the store to the training step, with
  figures. The docs navigation is now grouped into sections. `python -m bench.tail_latency`
  reproduces the page's measurement of what a few slow reads cost.

- **Docs pass over the other pages. Resolves #47.** Tuning now starts from how fast you need to be,
  and says when a wider `block_chunks` helps throughput: when a few reads are slow. It also documents
  that a pass reads at most two windows of chunks at once, which caps reads on stores with one sample
  per chunk, and that `decode_threads` can be set through `ds.scheduler_config`. Architecture is
  shorter and is reference only. The API page lists every public name once, and a test keeps it so.

- **`as_tf_dataset` did not work with a `batch_transform` that changes the batch. Resolves #55.**
  It declared the batch's shape to TensorFlow without running the transforms. Cropping, or adding
  or dropping a variable, failed on the first batch. A changed dtype was worse: TensorFlow cast it
  back to the stored one in silence, which undid `float16` and corrupted large integers. The shape
  is now read from one real batch, so with `batch_transforms` the `as_tf_dataset` call reads that
  batch's chunks and runs the transforms on it once. A later batch that does not match raises.

- **Breaking: `Batch.read_indices()` returns `None` for a variable a `batch_transform` added.** It
  used to assume the variable was read at offset 0, which is wrong for anything derived from a
  shifted view. A transform can record the offset in `batch.offsets`. A name that is not in the
  batch now raises `KeyError` instead of getting the same answer.

- **`describe()` gave advice some layouts could not follow. Resolves #108.**
  - The short-gather warning told a scalar or a 10-value vector to use full-width slabs. It now
    appears only when the field is split into several stored chunks. With a `chunk_transform` it
    names chunk assembly, which is where the cost lands, instead of gather.
  - The "one stored chunk per outer chunk" note told a field of any size to split. Under 2 KiB
    that only earned the short-gather warning instead, so it is no longer given there.
  - In-flight memory was `max_inflight` stored chunks even when fewer exist: 512 MiB for an
    array of ten 1 MiB chunks. It is now capped at the chunks there are, which also lowers the
    estimated peak for small stores.

- **`limiting_stage` named the wrong stage for four more kinds of pass. First half of #108.** A
  `batch_transform` that waits (I/O, or threads of its own) was not timed at all, so the store
  was blamed. A `chunk_transform` that waits was missed the same way. Decode time was summed
  over the decode threads, so decode could be blamed for a slow `batch_transform` or a slow
  store. The verdict now starts from the producer thread, which does one thing at a time:
  either it was assembling batches, or it was waiting for chunks and the store and decode pool
  share that wait.
  - New `StageTimes` fields, all wall time: `chunk_wait_s`, `gather_busy_s`,
    `batch_transform_busy_s`, `decode_busy_s`. The existing timers keep their meaning.
    `producer_s` is now the producer thread's wall time.
  - A wait that no timed stage explains gives `unknown`, as does a batch stage whose time may
    be a `chunk_transform` holding the GIL.
  - `bench/verdict_truth.py` checks verdicts against real passes by halving each stage's cost
    and seeing which one helps. It runs weekly; pull requests replay recorded passes instead.

- **`limiting_stage` blamed the store for passes a `batch_transform` was limiting. Resolves
  #95.** It ranked `fetch_wait_s`, which adds up every read waiting at once, against timers that
  cannot overlap. The store's share therefore grew with `max_inflight`, and the advice was to
  raise `max_inflight` further. The store is now ranked by a new timer, `fetch_busy_s`: the wall
  time with at least one read outstanding. `fetch_wait_s` is still reported, and now includes
  the time spent on reads that failed. Parking on the residency budget no longer ties with the
  slow stage that causes it: that stage is named, and the parking is mentioned.

- **Shrinking an example until a split came up empty gave an error that named neither the
  cause nor the knob to turn. Resolves #87.** Tuning an example down is usually the first thing
  a new user does, and three paths still failed the way #71 fixed for `examples/advection`:
  - `examples.sdss.train_torch --n-plates 3` (one plate is one chunk, so the 0.15 val
    fraction rounds to none) raised `empty dataset: cannot infer spectrum width` from a width
    probe.
  - `bench.advection_sweep --n-steps 192` passed its own precheck, which claimed to catch
    exactly this, and then died in the child with a `CalledProcessError` stacked on top of the
    real message. Three 64-step chunks round the 0.1 val fraction to none; it takes six, 384
    steps. (On the sweep's finest chunks the 24-step horizon raises the minimum further.)
  - `examples.microscopy` with fewer than 6 Z-planes (`--n-planes`, or a narrow
    `--sample-range` on the IDR image) trained a full run and only then refused in `evaluate`.

  #71's solver now lives in one place (`examples/_splits.py`). All three examples refuse at
  setup and name the smallest size that works, and the sweep applies the child's exact rule
  at argparse, before any run starts. The move also fixes a latent bug in #71's solver: its
  stand-in geometry lengthened axis 0 rather than the sample axis, so on a middle-axis layout
  like the IDR mask (Z-chunk 30 behind a T axis chunked 1) it named 30 samples where 180 are
  needed. No example hit this yet, because only advection (axis 0) called it. And a refused
  `--sample-range` is now described and solved as the window it is: it used to report the whole
  array ("use at least 6 samples; you have 236") for a three-plane window.

- **`describe()` repeated the same layout note for every variable, and again for every shifted
  view of one. Resolves #96.** Variables with the same finding now share one note, so a note's
  `subject` can name several: `"t2m, u10, target"`. The note about one stored chunk per outer
  chunk now appears only when the reads in flight come to at least a quarter of the residency
  budget. Before, it fired on every store with that layout, and its advice is to rewrite the
  store.

- **Dependency refresh: tested on zarr 3.5, numpy 2.5, torch 2.16, JAX 0.12 and TensorFlow
  2.22.** Two extras gain an upper bound because an unbounded install is broken today:
  - `tf` caps `numpy<2.6`. TensorFlow through 2.22.1 fails to import on numpy 2.6 and declares
    no bound itself (tensorflow/tensorflow#131900).
  - `astronomy` caps `virtualizarr<2.8`, whose rewritten FITS parser refuses binary tables and
    drops the `reader_options` the Hubble build uses.

- **Free-threaded testing moves from Python 3.13t to 3.14t.** zarr 3.4 and later depend on msgspec, which
  does not build on 3.13t, so a free-threaded 3.13 user must stay on zarr 3.3.

- **Removed the `gpu` extra.** It installed cupy and kvikio, which nothing in the package
  imports, and its CUDA 12 bindings cannot be installed alongside torch 2.11 or later. It comes
  back with the GPU decode path that would use it.

- **A weekly CI job installs the latest release of every dependency, as `pip install` does, and
  runs the `remote` tests against live public stores, opening an issue if it fails (#100).**
  The rest of CI installs from `uv.lock`, so neither an upstream release nor a moved bucket
  could fail it.

- **`examples/README.md` misspelled the main class as `InsituDataset` and called `microscopy/`
  "the cross-domain companion" when there are three cross-domain examples (#24).** Both were in
  the first paragraph a visitor reads on GitHub: the class name failed on import when copied
  into an editor, and the singular companion undersold the domain-general claim that
  `microscopy/`, `hubble/` and `sdss/` exist to support. The class is now `InSituDataset`, and
  the intro names all three cross-domain examples.

- **The microscopy example's `--source idr` would have stopped working when EMBL-EBI retires
  its `uk1s3.embassy.ebi.ac.uk` S3 endpoint (#97).** The IDR image has moved to
  `livingobjects.ebi.ac.uk`: same `idr` bucket, same key layout, same path-style anonymous
  access, byte-identical metadata. So the fix is the endpoint constant alone. Nothing
  exercised the real-IDR path, so the retirement would have gone unnoticed until someone ran
  the example. It now has a `remote` test that streams a batch and checks it against a
  direct zarr read.

- **`bench/probe_decode.py`'s decode-thread sweep had stopped measuring anything, and printed
  a clean scaling curve anyway.** The decode pool went process-wide in 0.2.0 — built once by
  the first dataset in the process, a later different value ignored with a warning — and the
  probe's own prewarm built it at auto *before* the sweep began. So every point ran on the
  same pool. The warnings went to stderr above the report; the table below still read as a
  result, and on an 8-vCPU box it came back `756 -> 808 -> 921 MB/s` across
  `decode_threads=1,2,8`: run-to-run noise on one 20-thread pool, arranged in the most
  convincing shape it could have taken. The documented diagnosis for a flat sweep is "decode
  isn't the limit", so the failure pointed *away* from itself. The sweep is gone.
  `--decode-threads` stays as a single value, applied to the first dataset the probe builds —
  the only one that can set it — and the section header now reports the pool's *effective*
  thread count (`decode_pool_workers()`), so a number that never applied cannot be quoted.
  Sweeping thread counts means one run per value, which the docstring says.

- **The probe's raw-GET ceiling could not be measured on a sharded or a zarr-v2 store: every
  key 404'd.** `_raw_get_mb_s` hand-built chunk keys from `metadata.chunks` in zarr-v3's
  `c/i/j/k` layout. On a sharded array `chunks` is the *inner* chunk while a key addresses the
  shard (the #56 distinction), so half the keys named nothing; on zarr-v2 the separator is `.`
  with no `c/` prefix, so none of them did. It raised rather than returning a wrong number,
  but it meant the insitu-vs-raw comparison — the probe's whole diagnosis — was unavailable on
  every dynamical.org archive (all sharded) and on WeatherBench2 ARCO (v2), which are the
  stores the module docstring offers as example invocations and the ones the engine has read
  since #56. The grid now comes from `ChunkGrid.from_metadata` and the key from the array's
  own `encode_chunk_key`: one spelling, the same one the engine plans reads with. Verified
  against all three layouts, and the sharded case now correctly charges the shard.

- **Every published "% of raw-GET ceiling" figure was computed in mixed units, and the premise
  that licensed it is false.** insitu's MB/s counts *decoded* bytes; a raw GET moves *stored*
  bytes. Dividing one by the other overstates "% kept" by exactly the **logical-to-stored
  ratio**, and `bench/benchmark_plan.md` licensed the division by asserting the synthetic
  stores are **incompressible** — `standard_normal` f32, so zstd "shrinks them ~0%" and
  bytes-moved ≈ logical size. It is not incompressible: zstd level 0 takes **~7.6% off it
  (1.082×)**. The error is small, one-directional and flattering, which is why it survived —
  a ratio of two plausible MB/s numbers has nothing visibly wrong with it. `docs/benchmarks.md`
  story 4's **81% / 84% are each inflated ~6 points** — the honest figures are ~75% / ~78% —
  as is the 25 Gb/s scaling table, which used the same method. Those pages are **not**
  corrected here.

  The quantity `bench/probe_ceiling.py` now measures per store is deliberately **not** the
  compression ratio but logical-to-stored, because that is the conversion "% kept" actually
  needs — and the two differ. Zarr stores edge chunks padded to full size (the benchmark
  geometry's 361 inner rows occupy 4×91 = 364 stored rows), so ~0.8% of every pass is padding
  the user never sees. On that geometry the two effects nearly cancel and the ratio lands at
  **1.081×**. Validated against exact known answers before being used to correct anything: a
  store with no edge padding and no codec reports **exactly 1.000000**, and a padded
  uncompressed one **exactly 361/364**, with `HEAD`-derived bytes equal to the filesystem's on
  every store.

- **The probe's residency claim was right about the mechanism and wrong about the number.**
  Residency is *pinned* — the decoupling headline — but it is `2*block_chunks` only on a plain
  pass. A windowed one sits higher, because a chunk feeds every block whose anchors reach it
  and is released at the last (measured: 6 chunks at `block_chunks=2 --window 2`).

- **The architecture page still described the pre-0.2.0 engine, and a reader sizing a budget
  would have acted on it.** Eight claims were false rather than merely dated. Admission is
  bounded by read-ahead permits and not by the byte budget, so "a full budget pauses
  admission" and "the budget (sized to ~two blocks) lets it admit the next block" both named
  the wrong mechanism. Peak co-residency was stated as two blocks unconditionally, which a
  windowed view is not. Read-once was stated as a flat guarantee, which release-and-re-read
  deliberately trades. And the persistence section said the cache log needs no compaction and
  that a stale cache is a whole-directory wipe — on a page that 40 lines earlier described
  per-array staleness correctly.

  Both diagrams were worse off than the prose, because nobody greps a mermaid block: the
  producer/consumer figure showed queue depth as the only backpressure path, omitting the
  permit that returns on `unpin_block`, and the handoff figure showed `_drive -> _admit` with
  neither the read-ahead permit nor the `pin_if_ready` hit check that now precede it, nor the
  block boundary that ends an admission run.

  The mechanisms 0.2.0 added are now documented where they were missing: the permit protocol,
  one pool with many accountable iteration owners (which is the single parent of permit
  ownership, budget-as-a-sum, per-pass counters and the own-tasks-only fetch skip), per-block
  release, the one-writer `cache_dir` contract and `readonly_cache`. The vocabulary is single
  again — "read-ahead permits" throughout, matching `read_ahead_bound` and the `read-ahead
  permits exhausted` error, where the page had used one word for both that bound and
  `max_inflight`. `scheduler.py` claimed "two bounded resources"; there are three.

  Paid for by deletion rather than growth: the xbatcher cache comparison duplicated
  `DESIGN.md`, the transform-fingerprint prose duplicated `docs/tuning.md`, and two rationale
  blocks — the per-block batch-cutting history and the in-body-gating precedents — moved to
  `DESIGN.md`, where a superseded design belongs. Net one heading fewer.

- **A worked example on a deep-chunked cloud archive, where the memory bill is the lesson
  (`examples/dynamical/`).** dynamical.org publishes ML-shaped weather Zarr with no published
  path into a training loop, and the first thing a reader tries — pointing the README
  quickstart at one — fails three ways before a byte moves: the stores are Icechunk rather
  than plain Zarr, `variables=` stops being optional at 25 to 146 arrays per store, and the
  quickstart's `block_chunks=16` is sized to a 63 MiB chunk where NOAA GFS analysis has a
  6.87 GiB one. Nothing raises; `print_summary()` truthfully reports the 860 GiB of estimated
  peak that three variables at those defaults ask for. The example is single-variable because
  the geometry prices the second one at another 13.7 GiB, and it says so rather than quietly
  picking a small store that would have hidden it.

## 0.2.0 — 2026-09-11

### Upgrading

**An existing `cache_dir` is rejected and rebuilt.** The persisted-chunk manifest format is
bumped twice in this release: to **3**, because chunks are now stored tile-major, and to **4**,
because cache identity is per array rather than per run. Either bump rejects an older cache
with the usual stale-cache error. Delete the directory or pass `reset_stale_cache=True`, and
budget for a re-warm — a version-2 file read as tile-major would be plausible-looking garbage,
so it is refused rather than reinterpreted.

**`block_shuffled_order` and `sequential_order` return a `DrawOrder`**, not a bare array. Its
`.rows` is the array they used to return, and `sequential_order` now takes `block_chunks`, so
both orders carry one definition of a block.

### Correctness and liveness

- **A released spill could unpin a chunk out from under the block that still needed it (#79).**
  The driver decides admission once per *run* of tiles naming one chunk, since reads are
  chunk-major. Under release-and-re-read the plan emits a chunk once per block that reads it --
  and when a chunk is the last read of one block and the first of the next, those two emissions
  are adjacent and the run-detection merged them. One reference was taken where the consumer
  would release two, so the first block's release dropped the refcount to zero and the second
  block's wait could never be satisfied. It presented as `read-ahead permits exhausted`, because
  the block that never drained never handed its permits back.

  It needed a lead landing exactly on the next block's opening chunk, so it was narrow but not
  rare: 4 of 96 cells in a residency matrix over GCS, including a single-iteration one. The plan
  now returns the read-index where each block begins, and crossing one ends the current run
  whatever chunk it names -- the boundaries come from whoever laid them down rather than being
  inferred from the reads, which is not possible here: two adjacent runs of one chunk are
  indistinguishable from one.

- **A windowed split could hold chunks and draw nothing, and only an empty iterator said so.**
  A windowed view reads `anchor + offset`, so anchors whose window runs off the array are
  dropped; a split lying entirely in that tail keeps its chunks and yields no batches. That is
  a different cause from a split that rounded to zero chunks, with the same symptom, and the
  chunk counts in `describe()` could not tell them apart. The report now carries
  `drawable_samples` per split, `print_summary()` shows it beside the chunk count on windowed
  runs, and a split with chunks but nothing to draw is a `split-yields-nothing` warning naming
  the offsets responsible. A split asked to be empty is not a finding and is not warned about.

- **A shuffle-block's chunks were reconstructed from the draw order, and on any windowed
  view the reconstruction was wrong (#68).** `_partition_blocks` re-derived block membership
  by repacking the surviving chunks into fresh groups of `block_chunks`, but the rows stayed
  laid out in the original grouping. Once `valid_anchor_range` dropped a whole chunk -- which
  any lead offset does -- the two shifted against each other: on a 256-sample store with a
  three-chunk lead, 77 blocks were recovered where 32 existed, and the chunks a block named
  were a different partition from the chunks its own rows drew. The information to do it
  correctly is not in the order at all, since a two-chunk block that lost a chunk is
  indistinguishable from a one-chunk block, so the order builders now return the bounds they
  lay down (`DrawOrder`) and dropping rows narrows a block instead of re-cutting them all.

  It bit nobody yet, and that is the point: the planner expands each anchor into every chunk
  that anchor reads, and retention pins a chunk to its last use, so misattribution changed no
  sample and -- measured -- delayed no fetch (0 of 77 blocks fetch-complete later than their
  own anchors, against 0 of 32 on the control). It was fatal only to the next change: per-block
  release (#66) plans from the block's chunks and releases the block's read keys, so every
  disagreement is a read-ahead permit taken and never returned. This is the third time the
  planner has disagreed with the rest of the system about what a read is (#56 was the last).

  `block_shuffled_order` and `sequential_order` now return a `DrawOrder` rather than a bare
  array; its `.rows` is the array they used to return, and `sequential_order` takes
  `block_chunks` so both orders carry one block definition.

- **The fetch-ahead permit stall judged itself by another iteration's blocked consumer, so
  `zip(ds.train, ds.val)` started raising on runs that were fine.** Bounding that wait (a
  fix earlier in this release) proved a stall terminal from two facts: nothing in flight,
  and a consumer blocked where it cannot unpin. It read the second from the pool's waiters
  across *every* owner -- which is right for an admission stall, because the byte budget is
  shared and another pass's blocked consumer is holding some of it, and wrong for a permit,
  which belongs to one scheduler and comes back only from that pass's own `unpin_block`.
  Interleaving two passes makes that overlap the ordinary case rather than a rare one, so
  the pass that was running fine reported `read-ahead permits exhausted` because the other
  one happened to be mid-wait. Measured over a 48-cell residency matrix on GCS, 8 cells
  went from `ok` to raising, every one of them a `zip` cell; no single-iteration cell was
  affected. The permit stall now asks only about its own waiters.

- **A fetch-ahead permit deficit hung the pass with nothing to read.** Bounded read-ahead
  takes one permit per chunk and gets it back from the consumer's `unpin_block`, so a
  consumer that cannot reach its next unpin never returns one. That wait was unbounded:
  every other wait in the scheduler polls and proves itself terminal before giving up, but
  this one presented as three idle threads, no log line, and no traceback -- the exact
  failure the starvation detector was built to replace, reintroduced beside it. It bit
  while developing per-block release, where a release that hands back fewer permits than
  were taken is an easy mistake to make and, until now, an undiagnosable one. The wait is
  now bounded and terminal on the same two facts as an admission stall (nothing in flight,
  a consumer blocked where it cannot unpin), and it names the bound, the chunk, and what
  the consumer is waiting on.

- **Iterating an empty split raised `ValueError: need at least one array to concatenate`.**
  `fractions=(1.0, 0.0, 0.0)` is an ordinary request -- train on everything, hold nothing
  back -- and any store small enough that 10% rounds to zero chunks produces the same shape
  by accident. Both draw orders then reached `np.concatenate([])`, and the error named
  neither the split nor the dataset, only numpy. It is what the advection and SDSS examples
  do the moment their synthetic store is shrunk, which is the first thing anyone tries. An
  empty split now yields nothing, the way an empty list does: the manifest recorded it as
  empty because it was asked to, so this is not a contract that cannot be honoured. The two
  examples that then divided by no samples say so in their own words rather than in numpy's.

- **The windowed residency clamp charged every *view* of an array, not every array.** With
  shuffle on, a windowed pass holds the split resident; that clamp multiplied the split by
  the number of variables, but `t2m.shift(0/24/240)` are three views of one array and the
  pool keys slots by `(path, chunk)` -- the planner already collapses them into one fetch.
  Three leads therefore reserved three times the memory one of them needs. Counted once per
  array, and extended by the window's reach in chunks so the clamp still covers the chunks a
  lead reads beyond the split's edges: sizing to the split alone under-provisioned the
  five-lead case (a floor of 1,638 against a measured live set of 1,711), and an under-sized
  floor starves mid-epoch, which is the failure the floor exists to prevent. With the span
  fix above, sparse forecast leads size to 1,878 chunk-equivalents where they cost 46,464 --
  1.1-1.5x the measured requirement rather than 28x the whole dataset.

  This costs no latency, and it is worth being precise about why: bounded read-ahead already
  decoupled admission from the budget, so an inflated floor no longer makes the driver fetch
  further ahead. Measured on the same store, a 9x difference in budget moved
  time-to-first-batch not at all (1372 ms at 46,464 chunks, 1373 ms at 5,040). What it buys
  is a configuration that can be *run*: an explicit budget covering the real need was
  previously rejected outright, and `describe()` reported a number up to 45x too large.

- **The residency floor was sized by the distance between offsets, so sparse forecast
  leads reserved memory nobody needed (#27).** `working_set_bytes` derived a single
  `window_factor` from `max(offset) - min(offset)` and applied it to every variable, so
  leads `{0, 24, 240}` on a one-sample-per-chunk store were charged for a 240-wide window
  rather than the three chunks an anchor reads. Measured on a 2048-chunk store: the floor
  came to 46,464 chunk-equivalents against a 1,638-chunk train split and a measured live
  set of 1,280 -- **28x the whole dataset**. It was not merely wasteful: an explicit
  `cache_budget_bytes` of twice the real need was *rejected* as below the floor, so the
  forecast-lead configuration could not be run with a sane budget at all. Each variable is
  now charged for what its own offset reads -- one chunk per anchor when the shift is a
  whole number of chunks, two when it straddles a boundary -- and the same span term is
  gone from the non-uniform-chunk-size branch, where a shift moves *which* chunks a
  variable reads rather than how many. Sparse leads now size to 4,914; the estimate no
  longer depends on which leads you train on, only how many.

- **One iteration could claim the entire chunk pool, so `zip(ds.train, ds.val)` deadlocked
  at any budget (#64).** Admission parked only when the pool's byte budget was full, never
  when a driver ran far ahead of its own consumer, so a driver walked its plan pinning
  chunks until it held the whole pool: measured on a public GCS store, one owner held 32,
  48, 64, 128 and 256 slots at 2x through 16x its 16-chunk working set, while the second
  iteration acquired *none*. Raising `cache_budget_bytes` — what the error message advised
  — enlarged the over-claim; the first budget that could have worked was one holding the
  whole 19.9 GB split for a 66 MB working set. A pass now takes one fetch-ahead permit per
  chunk, returned when its consumer releases that chunk, so it may run at most its own
  working set ahead. Concurrent iterations work at the documented floor, and a single
  iteration stops fetching the resident set before its first batch: on `era5_c8` over
  in-region GCS with a 13.3 GB budget (GCP n2-standard-8, `block_chunks=16`,
  `batch_size=32`, arms alternated three times in one session) time-to-first-batch went
  from 965–10094 ms to 621–665 ms and throughput from 400–562 MB/s to 1082–1152 MB/s.

  The bound is computed, never configured (`read_ahead_bound`), because there is no value
  a caller could choose that beats it: below it the pass deadlocks against its own limit,
  above it is the behaviour just described. `2 x block_chunks` is *not* that bound — a
  windowed variable's chunk feeds several blocks and is released only at the last of them,
  and a variable chunked finer than the reference grid contributes several chunks per
  anchor chunk. Each of those found the rule by hanging the suite, and each now has a test.

- **A healthy run could be killed with "residency budget exhausted ... this would hang".**
  `Scheduler._starvation` turns an admission stall into a raise rather than a hang, and it
  proves the stall terminal from three facts, the third being "a consumer is blocked in
  `wait_ready`, so it can never reach its next unpin and free budget". That fact was read
  off the registration in `ChunkPool._waiting` -- but a waiter registers *before* it tests
  its condition and is removed only once its thread is rescheduled, so a waiter whose chunk
  was already READY and referenced by its own owner -- one about to wake, gather and unpin,
  which is precisely the thing that frees budget -- counted as blocked. Caught in the act on
  a real store: at the instant the detector fired there were zero tile tasks outstanding and
  exactly one waiter, on a chunk in state READY pinned by its own owner. The run was
  correct, the working set was the intended two blocks, and it was aborted anyway. It
  presented as an intermittent failure of the benchmark suite (~1 pass in 20) with a second
  pass sharing the loop, and never on a quiet process -- the shape of a scheduling race, and
  unaffected by raising `cache_budget_bytes`, which is what ruled out sizing. `wait_ready`
  and `blocked_waiters` now share one definition of "can this waiter proceed", and only a
  waiter that genuinely cannot is reported. A real deadlock still raises: the detector polls,
  and an unsatisfiable waiter stays unsatisfiable.

- **The same false verdict had a second cause: a queued delivery counted as no delivery.**
  `_starvation`'s other premise -- "nothing is in flight, so no slot can become ready" --
  was read off `_inflight_now`, which counts only tiles that have *acquired* the
  `max_inflight` semaphore. A tile task that is created and waiting its turn delivers just
  as surely, and at `max_inflight=1` almost every tile is queued rather than running: on a
  public GCS store a single iteration with an automatically sized budget was killed with
  28 tile tasks outstanding and its one waiter on a chunk in state FILLING that one of
  those 28 was about to fill. The premise is now read off the tile tasks themselves, so a
  stall with deliveries outstanding is what it always was -- a slow run, not a wedged one.
  Found by sweeping loader configurations against a real store; it does not reproduce on a
  local fixture, where the fetch is too fast to leave anything queued.

- **Breaking out of a loader loop early permanently burned part of the chunk pool, and a
  later epoch then died with "residency budget exhausted ... this would hang".** A pass
  released its references *inside* the scheduler's `with` block -- before the scheduler was
  closed. Closing is what stops the driver, and on a borrowed event loop it is not
  synchronous: a cancelled-but-not-yet-unwound driver could still reach `try_admit` and
  re-pin a slot under the owner that had just been released. Nothing releases that pin, and
  the slot stays `FILLING` (its sibling tiles were cancelled) so it never becomes `READY`
  and therefore never becomes evictable. The loss was cumulative and silent -- throughput,
  shapes and memory all look normal -- until a budget sized for exactly two blocks had too
  little left to admit the chunk a consumer was waiting for. It bit hardest where a batch
  pins a whole block (one sample per chunk, `batch_size == block_chunks`), which is the
  GRIB regime and the benchmark suite's own `c1` configuration: **every `c1` run of the
  suite raised**, on S3 and GCS alike, while the published `c1` number was measured before
  the defect existed. `release_owner` now runs after the `with` has closed. Bisected to
  `5b8fae4`, which did not introduce the over-pinning: it removed the over-broad
  `unpin_all()` that had been quietly wiping it at every epoch boundary (#34).

- **A `cache_budget_bytes` too small for the run now raises instead of being silently raised
  to the floor.** Handing back ten times what was asked for is indistinguishable from
  honouring it, until the kernel intervenes. On an archive that chunks the sample axis deeply
  — 1440 steps × a full field is 5.98 GB for one chunk — that number is the difference
  between running and being OOM-killed, and the floor is computable from geometry before any
  IO. The error names the floor, the knob, and the `block_chunks` that set it. Passing no
  budget still sizes itself automatically.

- **The "O(chunks), not O(samples)" invariant is now pinned by tests, having been load-bearing
  and unguarded.** A read path that degrades to one store read per *sample* is the failure
  this project exists to avoid, and nothing would have caught it: on a fixture small enough
  for CI it is not slower, merely wrong, so no throughput test can see it. Chunk reads are
  counted through a store wrapper and asserted to depend on the plan alone — never on
  `batch_size` or shuffle. The assertion is an independence property rather than a fixed
  ratio, because a fixed ratio is false in both directions: a warm epoch legitimately reads
  *fewer* chunks than the plan names (the pool retains them), and a sharded array may take
  several byte-range calls for one key. A companion control drives a case known to amplify
  through the same counter, so that a counter which has come unwired fails loudly instead of
  reporting "no redundant reads" — which is indistinguishable from a pass.

- **The chunk pool's "safe to take away" predicate is now true, not approximately true.**
  Eviction eligibility was spread across five loosely-coupled fields, and each one could
  lie. `fail()` had to set `ready = True` to wake a waiter — the only lever available —
  which simultaneously declared a half-written slot a finished cache entry while sibling
  tile tasks were still writing into it, and left the poisoned slot resident so the *next*
  epoch re-raised the stale error forever instead of refetching (#33). `unpin_all()`
  cleared the pin map globally, so with two producers over one pool (`zip(ds.train,
  ds.val)`, a documented configuration) one iteration's epoch boundary stripped the
  other's pins and its in-use chunks became eviction candidates mid-gather (#34). And
  `claimed` was a single bool, so one iteration's claim satisfied another's `wait_ready`
  — that iteration then gathered a chunk it never referenced and its release decremented
  someone else's count (#35). All three produced *plausible* data, which throughput,
  shapes and smoke tests all pass; only byte fingerprints catch them.
  A slot now carries one explicit `SlotState` (`FILLING → ASSEMBLED → READY`, `FAILED`
  terminal) advanced in exactly one place, plus two counters that answer one question
  each: `writers` (tile tasks *running*, so eviction is never racing a live write) and
  `pending` (tiles not yet delivered, so completeness is separate from quiescence).
  References are owner-scoped, and a reference *is* that owner's claim, so `claimed` is
  gone. `Scheduler` takes the pool's obligation off the caller: every tile write happens
  inside `pool.tile_write`, whose scope releases on **every** exit path — including
  cancellation at an `await`, which no explicit call site can cover.
  `ASSEMBLED` is a real state, not a formality: the chunk transform and the persist
  write-back run outside the lock between the last tile landing and the slot being
  published, and a predicate derived only from a tile counter would call that window
  evictable.

- **Fixed: a batch wider than a shuffle-block deadlocked the loader.** A batch draws from
  every block it spans and holds them until it has gathered, so `batch_size >
  2 × block_chunks × samples-per-chunk` needed more blocks resident than the budget floor
  provides: the fetch driver parked on admission, the consumer parked waiting for a chunk that
  could never be admitted, and **no batch was delivered at all**. It bit one-sample-per-chunk
  stores at the shipped defaults (`batch_size=64`, `block_chunks=16`) — per-frame and
  per-spectrum archives — and presented as slow storage rather than an error.
  `InSituDataset` now raises `block_chunks` to `⌈batch_size / samples-per-chunk⌉` (capped at
  the array's chunk count) and logs when it does, so a block always holds a batch. Coarsely
  chunked stores are unaffected: the requested `block_chunks` is a floor, never lowered.

- **Added: admission starvation raises instead of hanging.** If a working set exceeds its
  budget anyway, the scheduler now detects the *provably* terminal state — nothing in flight,
  every resident slot pinned, and a consumer blocked in `wait_ready` — and raises with the
  residency arithmetic and the offending chunk. The test is structural, not a timeout, so a
  merely slow consumer is never mistaken for a deadlock.

### Cache, transforms, and multi-process

- **A windowed, shuffled pass held close to the whole train split resident (#66).** A windowed
  view reads `anchor + offset` and shuffle permutes chunk order, so a chunk one block reads can
  be needed again most of an epoch later; held from first use to last, residency was the split
  rather than two blocks. That is decode-once, and it is the right trade only while the split
  fits. With `persist=True` each block now hands its chunks back as it drains and a later block
  re-admits them from the on-disk cache. Measured on a 256-chunk split: the floor falls from 259
  chunks to 12 for a three-chunk lead, and 316 to 18 for leads `{0, 24, 240}`, delivering the
  same samples.

  A rule rather than a knob, and it keys on `persist` rather than on `cache_dir` -- only a
  persisted slot survives its own eviction as a revivable file. With `cache_dir` alone the
  backing is unlinked when the slot is evicted, so the same 249 re-reads were served 2% from
  cache instead of 49%, which is the opposite of the trade the policy assumes. The floor had to
  learn the policy too: a released chunk is only *evictable*, so sized for retention nothing is
  ever evicted and releasing buys nothing.

  A chunk two blocks read is admitted once per block, and the driver may run three blocks
  ahead of its consumer, so the second admission can land while the first block's tiles are
  still in flight -- which had it fetching them a second time, 2.3% of all fetches on a
  16-tile-per-chunk geometry. Never a correctness problem (a slot publishes only when
  quiescent, so the duplicate's own writer holds it open until it lands), but a duplicate
  fetch is a refetch, and avoiding refetches is the whole point of the policy. The driver
  now skips a chunk it already has tile tasks outstanding for, which removes all of them.

  Its own tasks, strictly. `ChunkPool` records how many writers a slot has and not whose
  they are, so skipping on any writer lets one pass rely on another's fetch -- and a pass
  abandoned mid-fetch unwinds without delivering, leaving the slot FILLING with nothing
  coming and the other pass waiting on it forever. Two concurrent iterations sharing a pool
  is the ordinary case, and either may be abandoned by an early `break`.

  Starting a second concurrent iteration the budget cannot hold now raises there, naming the
  budget to pass, instead of running until one of them starves. Under-sizing for concurrent
  iterations already raised (it is why `zip(ds.train, ds.val)` on an auto budget has always
  been a configuration error), but *whether* an under-sized pool reached the stall depended on
  how the two interleaved -- and releasing the spill makes the floor small enough that the
  same configuration began succeeding and failing on consecutive runs. The arithmetic is
  complete when the second iteration starts, so it is answered there. `Scheduler._starvation`
  stays as the backstop for what arithmetic cannot predict.

  The per-epoch line now reports re-reads and evictions whenever they are non-zero. A hit rate
  alone cannot show this -- a re-read served from the cache counts as a hit -- so rising
  re-reads at a steady hit rate are the signal that a budget is churning rather than holding.

- **`applies(...)` scopes a `chunk_transform` to named variables — and the in-body name test
  it replaces was silently truncating data.** `chunk_transforms` is one list run on every
  variable, so the convention was for a transform to check `chunk.read.array` and no-op on
  the rest. `output_geometry` cannot see a test inside a function body: it folded **every**
  transform's declared `output_inner` into **every** variable's geometry. So a regrid scoped
  by an `if` to `t2m` also made the engine believe `u10` was regridded — `u10` was gathered
  as a truncated prefix of itself, and its cache entry could never revive, because the file
  on disk no longer matched the declared geometry. Nothing raised. Nothing in this tree was
  affected (all four gating sites — `kelvin_to_celsius`, Hubble's `SCI`, SDSS's `flux`, and
  `StandardScaler`'s implicit `KeyError` — are shape-preserving, and the one shipped
  reshaping transform is ungated), but it is what a user's next regrid would have hit.

  Scope is now declared at the call site, where the engine can read it:
  `applies(["2m_temperature"], kelvin_to_celsius)`. "Subtract 273.15" is a fact about
  Kelvin; "`2m_temperature` is in Kelvin" is a fact about your store — and the old pattern
  welded them together, which is why one unit conversion had to enumerate two archives'
  naming conventions and silently skipped a third. A bare transform still applies to
  everything. A name matching no array raises at construction, a scoped `StandardScaler` is
  checked against its own stats dict there too, and off-scope arrays now skip the call
  entirely rather than paying a no-op pass. The four in-body gates are retired from the
  examples and docs.

- **Editing one variable's transform no longer invalidates the whole cache (manifest format
  4).** The fingerprint hashed the entire `chunk_transforms` list once and stamped that on
  every array's entries, so changing a transform that only touched `t2m` marked `u10` and
  `v10` stale as well — byte-identical chunks the user then had to `reset_stale_cache` and
  re-decode, on an NVMe cache that may have taken hours to warm. Each entry now carries the
  hash of the transforms scoped to *its own* array. The staleness error names which arrays,
  and `reset_stale_cache=True` deletes only their files.

  Three consequences of staleness becoming a partial answer, each of which used to be a
  wipe: an array with no entries is **cold, not stale**, so adding a variable is not a cache
  reset; an array a run does not read keeps its entries and files, so two configurations can
  share one `cache_dir`; and narrowing a scope invalidates the variable that *left* it and
  not the one that stayed (a transform is hashed without its scope, deliberately). The log
  is compacted — temp file, then `rename` — whenever a load drops entries, so a reset is not
  re-read and re-rejected on every subsequent open; that is safe because part 1's exclusive
  lock proves there is no second writer. A format-3 cache is still rejected whole: a log we
  cannot parse says nothing about any individual array.

- **A re-fitted `StandardScaler` could reopen a persisted cache as a *hit*, serving the old
  normalization.** Without cloudpickle the fingerprint falls back to hashing a transform's
  source plus its `repr` — and numpy summarizes any array over 1000 elements in `repr`, so
  per-gridpoint `mean`/`std` repr identically whatever their values. Re-fit the scaler, reopen
  the cache, and every chunk revives with the previous statistics: no error, no miss, wrong
  numbers, and nothing in the run that would tell you. The hole is now documented where it
  bites — on the scaler itself, in the fingerprint section and on the tuning page — and
  `StandardScaler` takes a `cache_key` you bump per fit (it is a `slots=True` dataclass, so
  setting the attribute from outside was not even possible). Installing `insitubatch[cache]`
  remains the stronger fix: cloudpickle hashes the values, not their summary.

- **Documented: two labels backed by one array cannot have different chunk transforms.** Scope
  is per zarr array *path*, so `t2m_now` / `t2m_next` — one decoded chunk read at two sample
  offsets — share one pipeline. That is the de-duplication the pool exists for rather than an
  omission (two pipelines would mean two transformed copies of the same bytes under one cache
  key), but it was nowhere on the page a reader learns about aliasing. Per-label work belongs
  in a `batch_transform`.

- **A `chunk_transform` that disagrees with its own declared output shape now raises instead of
  silently truncating.** Everything downstream of assembly — the byte budget, `gather`'s tile
  placement, the revive structural check — is sized from the transform's declared `output_inner`,
  so a `__call__` that returns a different shape is read back as a *prefix* of the real data:
  right shape, right dtype, wrong numbers, and an entry that can never revive again because the
  `.npy` on disk no longer matches what the geometry says to expect. `ChunkPool._persist` carried
  a guard for exactly this, and it could not fire — it sized the cache slot from the result's own
  shape and then compared the result against it. It is now sized from the declaration, which is
  what makes the comparison mean anything, and the error names both shapes and what would have
  happened. The check also runs before the file is allocated, so a rejected chunk leaves nothing
  on disk.

- **One writer per `cache_dir` — the silent corruption two jobs on one cache could cause is
  now an error.** Two Earth2Studio inference jobs pointed at one `cache_dir` — the obvious
  thing to do, and what the supply-chain audit on
  [NVIDIA/earth2studio#962](https://github.com/NVIDIA/earth2studio/pull/962) found the feed
  invites — could corrupt each other with nothing to show for it. The window is re-admission
  after eviction: process B revives a cached chunk and holds its mapping, process A misses
  the same chunk and re-admits it, and `open_memmap(mode="w+")` truncates the file *under
  B*, which reads zero pages as data. Right shape, right dtype, wrong numbers — throughput,
  shapes and smoke tests all pass, and only a model-free baseline like persistence RMSE
  would have noticed.

  Two changes, and the first stands on its own: a chunk file is now written under a temp
  name and `rename`d into place, so a held mapping keeps its inode and its data no matter
  who re-admits the chunk. On top of that the pool takes an advisory `flock` on the cache
  directory for its lifetime, so a second writer **fails fast** — with the holder's PID and
  host, what to do in either case, and the two commands that answer "who?" — instead of
  quietly disagreeing with the first. The lock keys on **`cache_dir` being set, not on
  `persist=True`**: `_alloc` writes the same filenames in ephemeral spill mode, so scoping
  it to persist would have left the identical hole open.

  New `readonly_cache=True` (on `InSituDataset` and `ChunkPool`) is the workload this is
  shaped around — one job warms a cache, several score against it. It takes the lock shared,
  so any number coexist; it writes nothing; and **a cache miss raises**, naming the array
  and chunk. That is what makes it a contract — *this cache is complete for what I am about
  to read* — rather than a slow path that silently re-fetches whatever the warming run's
  split or transforms left out.

  Two things the docs now have to say because users will otherwise get them wrong. There is
  no such thing as a stale `flock` — the kernel releases it when the process dies, `SIGKILL`
  and spot preemption included — so there is no cleanup procedure, and **deleting the
  lockfile is actively harmful**: it releases nothing and makes the next two processes lock
  different inodes, reintroducing the corruption. And a network `cache_dir` (where `flock`
  may be emulated per client) or a platform without POSIX locking is still unarbitrated;
  both now warn at construction saying exactly that, because it is the one configuration
  where two writers can still corrupt each other. Which also forced the project's first
  **platform-support statement** (README, contributing, classifiers): Linux supported and
  the only thing CI proves, macOS untested, Windows untested and unarbitrated — *untested*,
  not *unsupported*.

  Part 1 of #42. Per-variable cache identity (part 2) needs a manifest bump and is
  unchanged; this fixes the corruption without invalidating anybody's cache.

- **Persisted chunks are stored tile-major.** A cache entry's `.npy` now holds
  `(n_tiles, *tile_shape)` — each stored tile contiguous, in `inner_index` order — instead of
  one assembled array. File count per chunk is unchanged. This is what keeps one code path:
  a revived chunk comes back as zero-copy views of the mapping, tiled exactly like a freshly
  fetched one, so `gather` never asks "assembled or tiled?". Contiguous-on-disk tiles also
  make a future `decode(out=)` usable on the mmap tier, not just the heap.
  **Breaking:** the manifest format is bumped to 3, so an existing `cache_dir` is rejected
  with the usual stale-cache error and rebuilt (`reset_stale_cache=True`, or delete it). A
  version-2 file read as tile-major would be plausible-looking garbage, so this is refused
  rather than reinterpreted.

### Diagnostics and reporting

- **The batch-buffer figures in the epoch line were the pool's, printed under one split's name
  (#84).** One buffer pool serves every iteration open on a dataset, and its counters were reset
  at each pass's *start* -- so with `zip(ds.train, ds.val)` a pass that drew 7 batches reported
  14 lends, each pass reporting the pool's running total at its own finish. Unlike the chunk
  counters (#81) these are not per-pass quantities to begin with: four of the six fields are
  pool properties already, and `allocated` is only useful as one. So the line labels the segment
  `(pool)` and the counters run cumulatively, which is the only form that means the same thing
  however many iterations share it. The guidance changes with it -- watch `allocated` stop
  rising rather than return to zero.

- **A pass's report described the pool, not the pass (#81).** Every counter behind `PassStats`
  and the per-epoch line -- hits, misses, residency peak, re-reads, evictions -- lived on the
  `ChunkPool`, which several iterations hold at once, and `reset_epoch_counters()` ran at each
  pass's *start*. So with `zip(ds.train, ds.val)` the second pass zeroed the first's totals
  mid-flight and then reported the union under its own split's name: a `val` pass whose true
  residency peak is 4 reported 35, and a `train` split that misses 102 chunks alone reported 29.
  Those are the numbers someone sizing a budget acts on.

  Each iteration now carries its own `PassCounters`, minted with its owner and dropped with it,
  and the report reads those. The pool keeps its totals -- a genuinely different question, and
  the only one an eviction or a peak co-residency belongs to -- but they are cumulative now
  rather than reset by whichever pass started last.

- **A loop with no training step could be told its training step was the bottleneck.**
  `bottleneck()` read the batch queue before asking whether the caller's loop body did any
  work, so a `for batch in ds.train: pass` whose queue happened to look fed was answered with
  "the loader kept up and your training step is the constraint" -- advice to tune a knob that
  is not there. The `consumer_idle` branch below it was guarded by the premise that such a
  loop *cannot* keep the queue fed; on a free-threaded build it can, because a GIL-releasing
  `chunk_transform` runs alongside the consumer. It presented as a test that passed and
  failed on identical code, with a 19-microsecond loop body reported as the constraint. The
  idle case is known before the queue is consulted, so it is answered first, and the verdict
  no longer depends on how the producer threads interleave.

- **`ArrayGeometry.chunk_bytes` reports what one chunk costs — and the docs were teaching
  a formula that under-reported it by 19%.** Sizing `cache_budget_bytes` means knowing the
  per-chunk residency, and `docs/tuning.md` said to compute it as
  `sample_chunk_size × prod(inner_shape) × itemsize`. That is wrong whenever the inner axes
  are gridded, which is the ARCO/ERA5 norm: residency is the stored *tiles*, kept whole, and
  a grid that does not divide the array evenly still stores full-size edge chunks. On NOAA
  GFS analysis the hand-rolled product gives 5.98 GB against a real charge of **7.37 GB**
  (eight whole 1440×400×400 tiles), so a budget sized that way under-provisions and the pool
  starves mid-epoch — a hang-shaped failure, not an error. The property is the same
  expression `slot_charge_bytes` charges, so the two cannot drift, and the tuning page now
  documents the pattern: ask the geometry, compare against `free -h`, and use `describe()`
  once more than one variable or a `chunk_transform` is in play.

- **`InSituDataset.last_pass` — which stage was the bottleneck, and what to do about it.**
  Every producer-side problem presents the same way, as an empty batch queue: slow storage,
  a saturated decode pool, and a residency budget too small to admit the next chunk are
  indistinguishable from the consumer's seat, and they want opposite fixes. Turning the
  wrong knob is the default outcome. `last_pass` is a `PassStats` carrying sampled depths
  (batch queue, in-flight permits, decode-pool depth, residency vs budget) and cumulative
  time by stage, and `last_pass.limiting_stage` applies a rule to them and names *one*
  stage. The per-epoch INFO line ends in `limited by: <stage> -- <what to do>`.

  The counter worth having is `admission_parked_s`. A merely budget-starved loader looks
  exactly like slow storage — which is how the pre-#39 deadlock presented, "slow storage
  rather than an error" — and this is the only number that separates them. It is the
  non-terminal neighbour of the state the loader raises `residency budget exhausted` on,
  made visible before it becomes provably fatal. `inflight_peak` is also reachable at last:
  it lived on the `Scheduler`, which is created inside the pass and torn down with it, so
  nothing ever copied it out.

  **Two clocks, deliberately.** Waiting uses `perf_counter`, because there the waiting is
  the quantity; in-thread cost uses `thread_time`, because a wall clock around a thread hop
  measures GIL wait rather than work — that is how our scatter memcpy once read as 51% of
  the hot path when its real share is 7.7-10.1%. A stage timer that over-attributes is
  worse than no timer: it sends people to optimize a stage that was never the problem.
  `fetch_wait_s` is therefore summed across tiles in flight and exceeds wall time by design.

  The verdict names a stage only when one is *both* dominant and clearly ahead of the
  runner-up. Writing the tuning guide's example is what caught the difference: a real
  under-configured pass came back parked 23.3s against fetch 22.1s -- two stages 2.6% apart,
  where ranking on dominance alone picks a winner by tie-break order and sends someone to
  turn a knob that was half the problem at most. Near-ties are now reported as ties, which
  in that example is the true answer: one read in flight makes chunks sit resident longer,
  so the budget stays full and `max_inflight` is upstream of both.

  Provoking each verdict against a real store — rather than only against constructed
  stats — found two more. `assemble_s` was undercounting the `chunk_transform` by ~8x
  (0.21s recorded against 1.62s actually spent), because `x += await f()` loads the target
  *before* evaluating the right-hand side: the await suspends between the load and the
  store, and concurrent tile tasks each write back a value read before the others ran.
  Single-writer means no await between load and store, not merely one thread. And
  `residency` now yields a near-tie rather than winning it, because parking is
  backpressure: any slow stage downstream keeps chunks pinned until the budget fills.
  Measured twice — `max_inflight=1` gave residency 49% / store 45%, a heavy
  `batch_transform` gave residency 49% / gather 45% — and both times raising the budget
  would have fixed nothing.

  Two more came out of someone actually using it. Raising `max_inflight` 1 -> 8 -> 16 ->
  32 went 11.9s -> 1.8s -> 1.1s -> 1.6s, and the report said "raise max_inflight" at every
  step, including the two past the knee: when every permit is already in use the advice now
  says so, and that the network may simply be the floor rather than a knob left unturned.
  And a `for batch in ds.train: pass` loop cannot keep a queue fed however fast the loader
  is, so `consumer_s` now measures the caller's own loop body and a pass whose consumer did
  essentially nothing is reported as a throughput measurement rather than diagnosed as a
  starved pipeline. Both were the report over-claiming, which is the failure mode this
  feature exists to avoid.

  **The collector takes no lock.** Every counter has exactly one writing thread, and decode
  — the one stage that runs on the pool's threads — measures its own `thread_time` and
  *returns* it, so the add happens back on the loop. Measured cost, interleaved against
  `main` with a same-vs-same NULL control on an 8-vCPU box reading a local NVMe store: a
  null on ordinary geometry (32-sample chunks, one tile each, 128 tiles/pass), and **~2-5%
  on a deliberately tile-heavy shape** (4-sample chunks on a 4x4 inner grid, 16,384
  tiles/pass) where the NULL's own worst pair was 6%. The cost is per tile, so it is
  largest exactly where tiles are smallest — which is also where you are least likely to be
  IO-bound.

- **`InSituDataset.describe()` / `.print_summary()` — what this configuration will cost,
  before it costs it.** The layout facts that decide whether a run is fast or twice as slow
  were only discoverable by running it: a 360-byte gather run (1.8-2.2x on the placement
  path), a chunk grid that does not divide the array so residency is 1.25x what the logical
  chunk size predicts, `block_chunks` silently widened to fit a batch, a budget sized for one
  iteration when you meant to `zip(ds.train, ds.val)`. Each of those cost someone an hour to
  find out, and none of them needs a byte read to know. The report answers from geometry and
  configuration alone — it opens no store and runs no pass, which is the whole point, because
  a report that had to touch the store would be useless in exactly the situation you want it.
  It is on demand: construction stays quiet, because layout advice on every dataset you build
  teaches people to skim our logs.

  The working-set formula the report prints is now the same function the engine sizes its
  automatic budget with (`summary.working_set_bytes`) rather than a second copy — a report
  that predicted a different number from the one the loader uses would be worse than none.
  The memory block ends in an ESTIMATED row: accounted x 1.25 for glibc's retention of freed
  slot buffers, re-measured on the chunked-slot pool (#36; it was ~1.85x before that work).
  Runtime observability — queue depths, per-stage timing, cache hits, peak residency — is a
  different surface with a different cost model and is tracked separately (#45).

- **Under-sizing the budget for concurrent iterations now says so.** One `InSituDataset`
  owns one chunk pool and every active iteration shares it — `zip(ds.train, ds.val)`, or
  two `DataLoader`s — but each holds its *own* chunk references, so residency is the sum
  of their working sets, not the maximum. The auto-sized default covers one iteration and
  deliberately stays that way: the engine cannot know how many you intend to run, and
  guessing high would cost memory in the single-iteration case that is almost every case.
  What was missing was the diagnostic. Starvation previously advised "raise
  cache_budget_bytes, or lower batch_size / block_chunks" — correct but not actionable
  when *every* resident chunk is legitimately referenced and the caller has no way to see
  why. It now names how many iterations are sharing the pool, and the pattern that
  produces that. Owners count from mint to release rather than from their first pin,
  because the iteration that starves before it can pin anything is exactly the one that
  needs naming. `docs/tuning.md` gains the sizing rule.

- **Added: `insitubatch.print_debug_info()` — one paste instead of a dozen version questions.**
  Reports the storage stack (zarr / obstore / numpy / xarray), whichever framework adapter is
  actually installed, and the **free-threading state** — both the build flag and whether an
  import has since switched the GIL back on, which are not the same thing and have explained
  more than one "works for me". Nothing is imported to report on it (versions come from
  distribution metadata), because importing torch and JAX in one process crashes — a debug
  helper that took the process down while someone was reporting a bug would be worse than
  none. `debug_info()` returns the same facts as a dict. The new bug and performance issue
  forms ask for its output.

### Stores, geometry, and framework adapters

- **A JAX run on a GPU box trained on the CPU, at exact values, with nothing raised.**
  `to_jax` was `jnp.from_dlpack(array)`, which imports a *host* buffer and therefore commits
  its result to `cpu:0` — and `jax.jit` does not move a committed array. So every JAX user
  with a GPU got a pipeline that was correct, silent, and entirely on the wrong device;
  measured on an L4, `to_jax` returned `cpu:0` with `jax.devices() == [CudaDevice(id=0)]`, and
  `jit(x * 2)` on that array stayed on the CPU. Nothing in the docs said so, because the
  adapter had no device story at all: `device=` exists on `as_torch`/`to_torch` only, and
  `to_jax` took no such argument.

  The batch is now placed on `jax.devices()[0]`, which is where every other jax
  array-creation path puts one — `jnp.from_dlpack` was the anomaly, not the fix. Pass
  `device=` to choose another. On a CPU-only build the put is a **pass-through that still
  aliases** the exported buffer, so it costs nothing there, and the transfer needs no new
  machinery on GPU: JAX keeps the source referenced across an async `device_put`, so the
  pool's liveness poll already defers reclaim (DESIGN.md, "the pool is sound for every
  adapter"). This does not make JAX own its transfer the way `to_torch(device=)` does —
  JAX cannot consume pinned host memory ([jax#22346](https://github.com/jax-ml/jax/issues/22346))
  and exposes no event to gate recycling on, so pinning stays torch-only.

- **`--extra jax` on a CUDA box installed a JAX that could not see the GPU.** Bare
  `jax>=0.4.30` resolves to the CPU wheel, so the one command a GPU user would run left them
  on the CPU before `to_jax` was even reached. A new **`jax-cuda`** extra pins `jax[cuda12]`.
  It is a separate extra rather than a change to `jax` so `--extra jax` stays resolvable on
  any machine, which CI depends on; one framework per environment still applies.

- **`as_torch(view, device=...)` raised `NameError: name 'torch' is not defined` before
  drawing a batch.** The branch deciding whether to page-lock the batch buffers tests
  `torch.device(device).type == "cuda"`, but `frameworks.py` imports `torch` only under
  `TYPE_CHECKING` -- the other functions in the module each import it locally, and this one
  did not. Any non-`None` device failed, `"cpu"` included; `device=None` was unaffected,
  which is why it survived a month. Every `as_torch` call in the tests, the README and
  `docs/index.md` omits `device=`, so the one form under test was the one form that worked,
  while `docs/benchmarks.md` points at `device=` as the way to get pinned buffers. Present
  since the buffer-liveness fix in v0.1.x; found running the GPU examples on an L4.

- **Sharded zarr-v3 arrays could not be read at all, and said so with a checksum error.**
  On a sharded array zarr reports two shapes: `metadata.chunks` is the *inner* chunk (read
  granularity inside a shard) and `chunk_grid.chunk_shape` is the shard — the thing a chunk
  key actually addresses. We planned reads, sized the `ArraySpec` and built geometry from the
  former, so we asked the store for a key holding a shard and then decoded it as though it
  were one inner chunk. The `ShardingCodec` sized its index from the wrong spec, read the
  wrong trailing bytes, and raised `ValueError: Stored and computed checksum do not match` —
  which says nothing about sharding. **Every dataset in the dynamical.org catalog is sharded**
  (NOAA GFS/GEFS/HRRR/MRMS, ECMWF AIFS/IFS, DWD ICON-EU, NASA IMERG, ECCC HRDPS), so none of
  it was readable; WeatherBench2 and ARCO are not sharded, which is why every benchmark,
  example and test missed it. There is now one spelling of "the shape of one stored object",
  read through `ChunkGrid.from_metadata` so zarr-v2 keeps working without a deprecated
  accessor. ([#56](https://github.com/emfdavid/insitubatch/issues/56))

- **`open_geometries(store)` crashed on any CF store — including the form the README
  teaches.** A CF/xarray-written group holds coordinate arrays and a 0-D `spatial_ref` whose
  attributes carry the CRS, alongside the data variables. Taking every array in the group
  made the 0-D one raise `sample_axis 0 out of range for 0-D array`, and — quieter, and
  worse — returned `time`/`latitude`/`longitude` as variables to batch, with sample-axis
  lengths that cannot agree with any variable's. Coordinates and grid mappings are now
  skipped, detected from `dimension_names` (v3) or xarray's `_ARRAY_DIMENSIONS` (v2). The
  inference is deliberately narrow — only a *self-named* 1-D array is a coordinate, so a
  station series over `('time',)` is still data — and naming an array in `variables=`
  bypasses it entirely. A group with nothing batchable left raises, listing what it skipped
  and pointing at the explicit route.

- **`icechunk_store(url)` opens an Icechunk repository by URL**, public
  (`anonymous=True`) or with your own cloud credentials — `s3://`, `gs://`, `file://`.
  Icechunk is the format most new public archives are published in, and our only route to one
  was `arraylake_store`, which authenticates through Arraylake and cannot address a repo that
  is simply sitting in a bucket. The two are not alternatives: where the repository lives
  decides which you use, and the module docstring says so.

- Tests that read a live public bucket are marked `remote` and skipped unless `--remote` is
  given. The sharded-decode defect lived in an Icechunk store and no synthetic fixture would
  have found it, but a public store going away must not turn into a red build for a
  contributor who changed nothing.

### Architecture and internals

- **The pool's buffer unit is now the stored chunk, and the scheduler runs on zarr's loop.**
  Two changes that had to land together, because both rewrite `Scheduler._one`. A slot used
  to be one assembled ndarray that every decoded tile was memcpy'd into; it is now the
  decoded tiles themselves, adopted by reference, with placement deferred to `gather`. And
  orchestration moved from a private per-pass event loop onto zarr's process-global one.
  What made the second possible was `zarr.core.chunk_utils.ChunkTransform.decode_chunk`
  (new in zarr 3.3.0) being *synchronous*: the async codec pipeline dispatches to the loop's
  default executor, so keeping our own decode pool meant claiming that slot — which on a
  borrowed loop retunes zarr's concurrency process-wide and then breaks it on close. Calling
  a sync decode ourselves means we never touch it.

  Deleted: the fsspec bridge (`_io`, `_foreign_loop`, `_fsspec_io_loop`) — gcsfs and obstore
  are now the same inline `await`, because we are already on the loop an async fsspec session
  binds to; the per-pass loop, scheduler thread and decode pool (three of four execution
  contexts were rebuilt every epoch); the second executor hop; and the fill-path memcpy.
  Verified byte-identical on real GCS against both backends, on our zarr-v3 store and on
  WeatherBench2's zarr-v2.

  **Sold as simplicity, not throughput.** Wall clock is a null in every warm configuration
  measured on 4 and 16 vCPU; the deleted memcpy is 7.7–10.1% of process CPU and never
  surfaced, because it was not the bottleneck. Chunked `gather` is *faster* at coarse tile
  grids (0.83–1.02x at 1–16 tiles per chunk) and slower only at the fine end (1.84–2.20x at
  256), which restates known chunking guidance rather than indicting the design.

- **A scheduler may no longer tear down anything it shares.** `close()` used to cancel every
  task on its loop via `asyncio.all_tasks`, then stop and close the loop, then shut down the
  decode pool. All three were correct while the loop was private and destructive the moment
  it was not: cancelling the whole task set raises `CancelledError` inside unrelated `zarr`
  reads in other threads, stopping the loop hangs every later `zarr.core.sync.sync()` call in
  the process, and shutting the shared pool down makes the next scheduler raise `cannot
  schedule new futures after shutdown`. The failures are races — the same arm produced them
  2/3, 3/3 or 0/3 across runs — which is why they are pinned by tests rather than left to
  review. A scheduler now cancels only the tasks it created and tears down nothing else.

- **A ragged chunk grid is now charged for the padding it actually holds.** A stored chunk
  decodes whole, and we keep it whole rather than clipping edge tiles — one buffer unit, one
  shape, which a fixed-shape arena will later need to reuse anything. So residency is
  `n_tiles * chunk_shape`, which exceeds the assembled `slot_shape` wherever the grid does
  not divide the extent: 1.248x on ERA5 721x1440 at 180x360, 1.997x on a short final outer
  chunk. The budget charges that, including on the `chunk_transform` path, which holds the
  source tiles for its whole fill and only collapses to the assembled output at completion.
  Charging the assembled size instead — as the old design did — would let a pool told
  2048 MiB resident ~2560 MiB while reporting 2048. Invisible on a grid that divides evenly,
  which is every store our benchmarks used.

  A `chunk_transform` still receives the **logical** chunk: assembly clips every tile to its
  in-bounds region first, so user code never sees stored-chunk padding, never masks an edge,
  and never has to know the chunk grid. `DecodedChunk` now says so outright, since the pool
  holding padded tiles internally makes the distinction newly worth stating.

- **`decode_threads` is now a process-wide setting, and says so when ignored.** The decode
  pool outlives every scheduler, so it is sized by the first dataset built in the process; a
  later, different value is ignored with a warning rather than silently. Thread count is a
  property of the machine, not of a dataset, so one number per process is the honest shape —
  and two datasets in one process should not run two pools competing for the same cores.

### Docs, examples, and project

- **The README was a strong pitch and a weak manual, and a cold-agent test measured how weak.**
  Two agents with no prior context were each given an unfamiliar public store and one
  documentation surface — README alone, or README plus `docs/tuning.md` — and told to build a
  working iterator. Both got there; neither got there from the page. The README-only arm made
  **sixteen** signature and docstring inspections, every one driven by a question the page did
  not answer, and concluded that "nearly everything I needed to *operate* the library came from
  parameter signatures, docstrings and error strings". The other arm, on different docs and a
  different dataset, hit the identical wall in the identical place — which is what makes it the
  page's defect rather than one agent's bad luck.

  What the page got wrong was concentrated and consequential. The only end-to-end example was
  single-variable, because the demo store has one array, and nothing said how to select
  variables — so both agents opened **every** array in their store and were quoted residency
  budgets of 5 493 GiB and 10 935 GiB for variables they never asked for. The transforms
  section named `chunk_transform` / `batch_transform` four times in bold; the parameters are
  plural and take a sequence, and the page never showed either being passed, so the one place
  the names appeared was the place that got them wrong. `applies(...)` was absent entirely,
  and with it the warning that lives only in its docstring: gating inside a transform body
  instead makes unaffected arrays "gathered as truncated prefixes of themselves ... with no
  exception raised". `sample_range`, `readonly_cache` and `reset_stale_cache` did not appear;
  `cache_dir` appeared once, in the Windows row of the platform table. And following the page
  verbatim the loader ran in silence, because nothing mentioned `logging.basicConfig`.

  The page is rewritten around what it is for. The API now starts at 18% of the page rather
  than 54%; the quickstart is a runnable multi-variable recipe that was executed verbatim to
  confirm it (it previously could not run at all — `n_epochs` was undefined); caching and
  diagnostics get sections of their own, the first being this release's headline behaviour and
  the second — `ds.last_pass`, `limiting_stage`, `print_debug_info()` — having had no README
  coverage whatsoever. The free-threading essay and the milestone inventory are gone, the
  latter because `DESIGN.md` is the single source of truth for status and the README was
  mirroring it.

- **Status is now Beta, and all three places that state it agree for the first time.** The
  PyPI classifier said `2 - Pre-Alpha`, the README said alpha, and `DESIGN.md` — the declared
  single source of truth — said Alpha: two steps apart, on the page a new user lands on.
  Beta is claimed on instrumentation rather than on an absence of bugs: the O(chunks) invariant
  is pinned by a test with a companion control that fails loudly if the counter comes unwired,
  byte fingerprints and a model-free persistence baseline cover the silently-plausible-data
  class, and the CUDA-gated buffer-lifetime tests now run green on an L4 with the instrument
  validated first. The API is still pre-1.0 and breaking changes are still allowed.

- **`examples/advection` trained a whole epoch before finding it had nothing to score (#71).**
  `--n-steps 192` on the default 10% split gives the val split no chunks; `--n-steps 256` gives
  it a chunk whose every anchor the 24-step target drops. Either way the run built the store,
  trained, validated, and only then raised from `evaluate` -- discarding all of it to report a
  fact its arguments had already fixed. Both are now refused at setup, from the engine's own
  `drawable_samples`, and the message names the smallest sample-axis length that works, solved
  against the same split and window arithmetic rather than quoted as a constant.

- **A benchmark run whose *subject* failed exited 0 with a tidy table.** Every engine
  failure was caught and skipped so one flaky baseline could not kill an hours-long S3
  sweep -- but that made a run in which `insitu` never ran indistinguishable from a
  complete one, which is how the `c1` starvation above reached a results file as *absence*
  rather than as a failure. Skips are now summarised at the end, and a skip of the engine
  under test raises -- after every row is on disk, because re-running an S3 sweep to
  recover the configs that did work is expensive. A failing baseline stays non-fatal: that
  is a gap in the comparison, not a dead run.

- **Six documented benchmark commands could not be pasted.** The suite dropped `--storage`
  when it started deriving storage from the URL scheme, and the S3 invocations in
  `docs/benchmarks.md` and `bench/benchmark_plan.md` kept passing it -- so the runbook for
  a benchmark that costs an EC2 box and hours of reads died on `unrecognized arguments`
  before the first byte. The flag is gone from those commands, and `tests/test_bench_docs.py`
  now parses every documented `python -m bench` command against the real parser, so the
  docs and the CLI cannot drift apart silently again.

- **Project: a contributor and governance model, adopted before it is strictly needed.**
  insitubatch is maintained by one person today and that is a transitional state, so the rules
  are now written down rather than improvised at the moment they are first contested. A
  [contributing guide](https://emfdavid.github.io/insitubatch/contributing/) puts the
  load-bearing scope limits up front — the four things that will not land, and *why* — so a
  contributor can tell in a minute whether their change is compatible instead of finding out in
  review. `GOVERNANCE.md` adapts the Zarr Project's affiliated-project template: a merit-based
  core-developer group, lazy consensus with a vote as last resort, and a stated intent to seek
  Zarr Affiliated Project status. Plus Contributor Covenant 3.0, a security policy, and
  issue/PR templates — including a **performance-report form** that asks for the chunk
  geometry, loader config, hardware and a control run, because a throughput report without
  those is not actionable. AI-assisted contributions are welcome under an explicit
  *accountability* rule rather than an authorship one.

- **The contributing guide told contributors to run three commands; CI runs five.**
  `ruff format --check` and `mkdocs build --strict` were missing from
  `docs/contributing.md` and the PR checklist, so a contributor could do exactly what the
  guide said, see green locally, and still fail CI on a formatting diff that says nothing
  about their change — which is what happened on our first outside contribution (#32). The
  guide, the PR template and CLAUDE.md now list the same five commands. Pre-commit already
  ran the formatter, so anyone who installed the hooks was covered; the gap was only ever
  in the written path — where the setup step described itself as "ruff + mypy", omitting
  the formatter, and read as an optional convenience rather than the thing that keeps a
  locally-green branch green in CI.

## 0.1.0 — 2026-07-06

**The sample-geometry generalization + a stable public API.** insitubatch is no longer
weather-only: the sample axis is now a *role*, not a fixed dimension, validated cross-domain
against a real bio-imaging store — and the headline classes are exposed at the package root
so the surface is exactly `insitubatch.__all__`.

- **Arbitrary sample axis** — `open_geometries(store, sample_axis=k)` lets *any single*
  physical axis be the sample axis (e.g. sample over `Z` of an OME-NGFF `(T,C,Z,Y,X)` stack),
  by keeping `shape`/`chunks` in physical order and confining one physical↔logical permutation
  to the scheduler. The common (axis-0) path is unchanged.
- **Per-variable sample-axis chunk size** — co-registered variables may chunk the sample axis
  *differently* (the OME-NGFF raw image Z-chunk 1 + label mask Z-chunk 30 pairing) as long as
  they share its *length*. The manifest defines a reference anchor grid; each variable maps
  global anchors onto its own chunk grid. Composes with windowing and arbitrary axes; covered
  including the uneven-tail case where a coarse chunk runs out at the end of the axis.
- **Cross-domain example** — `examples/microscopy/`: OME-NGFF cell segmentation streamed from
  the public IDR store, raw + mask co-batched over `Z` with no reshard, a tiny CNN beating an
  Otsu-threshold baseline. Proves the geometry generalizes beyond weather.
- **Public API surface** — `InSituDataset` and the framework adapters (`to_torch`, `to_jax`,
  `to_tf`, `as_torch`, `as_tf_dataset`) are now re-exported from the top-level package (added
  to `__all__`); import them from `insitubatch`, not submodules. Re-exports are identity and
  the adapters still import their framework lazily, so importing `insitubatch` pulls in none.
- **Advection GPU benchmark** — a stall/ceiling sweep (`bench/advection_sweep.py`) and results:
  the loader holds 94–98% of the in-memory compute ceiling on the advection forecast, i.e. it
  keeps a GPU fed; two-regime framing and figures on the benchmarks page.
- **Docs** — the sample-geometry *axis-role contract* (architecture) and *how the ladder
  evolved* (DESIGN); cross-domain use-case tables; a radio-astronomy (xradio MSv4) mapping for
  astrophysics readers.

## 0.0.3 — 2026-06-29

First **Alpha** release. Headline: the V2 decoupled fetch scheduler + the `ChunkPool`
cache are now the engine, the **torch / JAX / TF** surfaces ship with runnable
three-framework [examples](examples/), and the first real-cloud benchmark round is
published. The pre-1.0 API changes below (the v1 reader/buffer/cache stack removed in
favor of `Scheduler` + `ChunkPool`) are also called out in the GitHub release notes.

The V2 decoupled fetch scheduler (M1.6, B1) is now the training engine; the v1
shuffle-block path is retired. **Acceptance passed** on S3 (c6id.8xlarge,
fat-spatial): **1052 MB/s at `max_inflight=32`**, beating the 930 MB/s v1 peak at
the same `block_chunks=2` memory, with residency **flat at 4 chunks across the
whole `max_inflight` sweep** (8→128) — concurrency dialed independently of memory,
no oversubscription collapse.

- **`Scheduler` + `ChunkPool` replace the v1 reader+buffer** on the training path.
  Reads are flattened to *stored chunks* (`(outer, inner)` tiles) under one
  `max_inflight` budget — no nested inner/outer concurrency caps. Decoded tiles
  scatter into pre-allocated outer-chunk slots (disjoint, lock-free copies);
  residency is decoupled at `resident_cap = 2*block_chunks`. **Read concurrency
  (`max_inflight`) and shuffle span / residency (`block_chunks`) are now
  independent dials.**
- **B2 — the pool is the cache.** `ChunkPool` gains a **byte budget + pin/unpin +
  LRU** and an optional **mmap backing** (`np.lib.format.open_memmap` direct-scatter
  on NVMe — no `np.save` copy). One machinery: a small budget is read-once; a large
  budget retains drained chunks for **cross-epoch decode-once reuse** (the scheduler
  skips fetch+decode+transform for a still-resident chunk). The pool is now
  dataset-owned (persists across epochs); `InSituDataset` gains `cache_dir` and
  `cache_budget_bytes`, and `close()`. B1's `resident_cap` admission is **unified**
  into the budget (admission evicts unpinned-LRU; consumer `unpin` replaces `evict`).
- **Free-threading-ready:** pool readiness is published through a lock (not the
  GIL), so the disjoint-scatter design is correct on 3.13t as well as the GIL build.
  Validated GIL-free incl. the new pin/LRU admission.
- **Bad/truncated chunks** (`on_bad_chunk`, default `"raise"`): real GRIB-under-zarr
  archives (HRRR) have corrupt stored chunks. `"nan"` fills a failed tile with NaN
  (float) or the fill value instead of poisoning the epoch — the caller then handles
  NaN with a `chunk_transform`. The corrupt reads are listed in `ds.bad_chunks` (the
  `(array, chunk_index, inner_coord)` tiles) for logging/quarantine. A failure
  *during scatter* still poisons (a genuine bug, not a bad chunk).
- **Sample-axis subsetting:** `split_by_chunk(..., sample_range=(start, stop))`
  restricts a split to a contiguous window of the sample (time) axis — train on a
  date range of a long archive. Chunk-aligned (snaps outward to chunk bounds; whole
  chunks only). Docs show defining the window with the xarray API (`xds.sel(time=...)`)
  and translating it — xarray stays off the hot path.
- **Scaler-over-the-loader example** (`examples/fit_scaler.py`): fit a
  `sklearn.StandardScaler` with `partial_fit` while iterating once — the pass decodes +
  **caches** the raw chunks (the fit *is* the warm-up), then the fitted scaler attaches
  as a `batch_transform`. The cache stays raw/reusable; training reads decode-once
  (~20× warm vs cold even on `file://`). The familiar, cache-friendly alternative to
  the chunk-stage scaler.
- **`__version__`** now derives from package metadata (pyproject is the single
  source of truth).
- **Breaking (pre-1.0):** `buffer.py` (`ShuffleBlockBuffer`, `BufferConfig`)
  removed; the v1 `InSituDataset(cache=...)` reader intercept removed — caching is
  now the `ChunkPool` policy (`cache_dir` / `cache_budget_bytes`). `Scheduler` takes
  a caller-owned `pool`; `SchedulerConfig.resident_cap` removed (the budget governs
  residency). Observability attr `buffer_peak` → `resident_peak`. New exports:
  `Scheduler`, `SchedulerConfig`, `ChunkPool`, `StoredChunkRead`,
  `build_stored_chunk_reads`. `cache.py` (`ChunkCache`/`MemoryCache`/`DiskCache`)
  removed — the pool subsumes it.
- **Breaking (pre-1.0): the v1 streaming-reader stack is gone.** `fit_standard_scaler`
  removed (fit over the loader with sklearn `partial_fit` instead — see above);
  `io.py` (`AsyncChunkReader`, `IOConfig`) and the v1 read-plan (`build_read_plan`,
  `ReadPlan`, `dedup_ratio`) removed — they were only used by that fitter and the v1
  reader. `StandardScaler` stays as the chunk-stage applier (pass your own stats).

## 0.0.2

First results on real cloud IO, and the tuning model behind them.

- **Benchmarked on S3** (`c6id.8xlarge`, in-region): ~8× throughput and ~10× lower
  time-to-first-batch vs a *tuned* xbatcher/worker `DataLoader` baseline (swept to
  32 workers). The ~8× ≈ `sample_chunk` — the map-style baseline re-decodes a whole
  chunk per sample; insitubatch reads each chunk once.
- **Read concurrency follows `block_chunks`** (`max_inflight` defaults to it) — the
  fix for the throughput wall (it was concurrency, not decode or bandwidth).
  Saturates ~85% of the raw-GET ceiling.
- **Bounded decode pool** (`IOConfig.decode_threads`) and a **`read_concurrency`**
  inner-fan-out knob.
- **One-block read-ahead** so block-boundary IO overlaps the per-batch compute.
- **Inner (spatial) chunking** supported end-to-end; `make_dataset --inner-chunks`.
- **Examples**: a WeatherBench2 dataloader (insitubatch) and the xbatcher stack
  with a `spawn`/`forkserver`/`forkserver-preload` startup comparison.
- **Docs site** (MkDocs → GitHub Pages): architecture, benchmarks, tuning,
  WeatherBench2 walkthrough, API reference.
- **Bench/diagnostics**: `block_chunks` axis, `--max-batches`, `--caches`, S3
  warm-up, a progress counter, an `RssAnon`/`RssFile` memory split, and the
  `probe_decode` network-vs-decode diagnostic.
- **V2 decoupled fetch scheduler** designed and de-risked (one concurrency budget
  over inner+outer chunks; buffer-as-cache) — not yet built.

## 0.0.1

Initial release — PyPI name claim; core async engine.
