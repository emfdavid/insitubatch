# Tuning

How to set up `InSituDataset` for your own store and machine. [How it works](how-it-works.md)
explains the ideas in pictures, [Architecture](architecture.md) has the details, and
[Benchmarks](benchmarks.md) has the measurements.

If you are serving inference rather than training, read
[Two operating points](#two-operating-points) early: several defaults suit training and are wrong
for a single pass where latency matters.

## How fast do you need to be?

Find out before you change anything. Time your training step on a batch already in memory, then
multiply:

```
samples per second your model can take  ×  bytes per sample
```

[How it works](how-it-works.md#how-fast-does-it-have-to-be) has worked examples. Then run a few
dozen batches through your real training step and ask which part was the limit:

```python
from insitubatch import bottleneck

stage, advice = bottleneck(ds.last_pass)
print(stage, "--", advice)
```

If the answer is `consumer`, the loader keeps up and you are finished: a faster one would only wait
longer for your model. Otherwise the answer names the part to work on, and the rest of this page is
about which setting moves it.

## Which stage is actually the bottleneck?

A knob only helps if it is the right one, and every problem shows the same symptom: **the batch
queue is empty**. Slow storage, a saturated
decode pool, and a residency budget too small to admit the next chunk all present that way,
and they want opposite fixes. `ds.last_pass` separates them.

```python
for batch in ds.train:
    ...

st = ds.last_pass
print(st.limiting_stage)                    # e.g. "residency"
print(st.times.admission_parked_s)          # the evidence behind it
```

Or read it from the per-epoch log line
(`logging.getLogger("insitubatch").setLevel(logging.INFO)`), which ends in
`limited by: <stage> -- <what to do>`.

### Try it: a misconfigured loader that diagnoses itself

This runs as written — the store is one of the public benchmark stores, no credentials and
no build step. `era5_c1` is the chunk-per-sample (GRIB-like) end of the family: 6000 full
`721x1440` fields, one per chunk.

**Keep the `sleep`.** It stands in for a training step, and without one the question is
degenerate: a `for batch in ds.train: pass` loop takes batches as fast as they appear, so
the queue is empty on every sample however fast the loader is. The report says so if you
drop it, but then all it can tell you is throughput.

```python
import logging
import time

from insitubatch import InSituDataset, obstore_store, open_geometries, split_by_chunk

logging.basicConfig(level=logging.INFO, format="%(message)s")

store = obstore_store(
    "gs://insitubatch-bench-insitubatch/era5_c1.zarr", skip_signature=True
)
geoms = open_geometries(store)
manifest = split_by_chunk(geoms["t2m"], fractions=(0.8, 0.1, 0.1))

# max_inflight=1 is the mistake. One read at a time against an object store.
ds = InSituDataset(store, manifest, batch_size=16, block_chunks=8, max_inflight=1)

for i, batch in enumerate(ds.train):
    time.sleep(0.15)  # stand in for a training step
    if i == 9:
        break
```

```
epoch 0 (train): 10 batches in 20.4s | queue 0/2 (empty 100%, fed 0%)
  | inflight peak 1/1 | decode peak 1/12 | resident 32 chunks, 127 MiB of 127 MiB
  | consumer 1.35s | producer wait 20.21s, gather 0.17s, batch_tf 0.00s
  | busy fetch 19.54s (summed 19.54s), decode 0.80s, parked 0.00s | ...
  | limited by: store -- ... the loader waited on the store with every one of its
    max_inflight permits in use. Raise max_inflight and re-measure ...
```

*Line breaks added, and two parts shortened.* The producer spent 20.21 s waiting for chunks and
0.17 s assembling batches, and a read was outstanding for 19.54 s of that. So the verdict is
`store`, and the single permit is always in use.

Raise `max_inflight`, and keep raising it:

| `max_inflight` | seconds for 10 batches | verdict |
|---:|---:|---|
| 1 | 9.6 – 20.4 | `store` |
| 2 | 3.7 – 5.0 | `store` |
| 4 | 2.1 – 2.3 | `store` |
| **8** | **1.7 – 1.9** | `consumer` |
| 16 | 1.7 | `consumer` |
| 32 | 1.7 – 1.8 | `consumer` |

*Three runs each, on an 8 vCPU VM in `us-central1`. The simulated training steps alone take 1.5 s.*

**At 8 the verdict changes to `consumer`, and that is where to stop.** The queue stays fed, and more
reads have nothing left to save. From a laptop, or another region, each read takes longer and the
change comes later or not at all.

`summed` is every read's wait added together, so it exceeds the wall time as soon as reads overlap.
At `max_inflight=32` it was about 11 s in a 1.7 s pass. The verdict uses `busy`, the time with at
least one read outstanding.

The rows are in precedence order: a loop body that does essentially nothing is answered
first, because "the loader kept up, so your training step is the constraint" is only an
answer where a training step exists.

| what the report shows | limiting stage | what to do |
|---|---|---|
| `consumer_s` is a few % of wall | *the dominant producer stage, reported not diagnosed* | your loop has no real training step, so read this as a throughput measurement rather than a starved pipeline |
| batch queue **fed** (`fed_frac` high) | `consumer` | nothing — the loader kept up and your training step is the constraint. This is the goal |
| queue empty, producer waiting for chunks, mostly with reads outstanding | `store` | raise `max_inflight`; check the store is in-region and on the fast backend; if a few reads are slow, [widen `block_chunks`](#when-a-few-reads-are-slow) |
| as above, **and `inflight_peak == max_inflight`** | `store` | same, but re-measure: if throughput stops improving the network is the floor, not a knob left unturned |
| queue empty, producer waiting for chunks, mostly with tiles on the decode pool | `decode` | check the `chunk_transform` is vectorized numpy that releases the GIL; then try more [`decode_threads`](#advanced-decode-threads), or more cores |
| as above, **and `decode_queue_peak < decode_threads`** | `decode` | more threads would sit idle. Raise `max_inflight` if `inflight_peak` reached it, because a read holds its permit until it is decoded; otherwise raise `block_chunks` |
| queue empty, producer waiting for chunks with *nothing* outstanding, admission parked | `residency` | raise `cache_budget_bytes`, or lower `batch_size` / `block_chunks` / concurrent iterations |
| queue empty, producer busy in `gather_busy_s` / `batch_transform_busy_s` | `gather` | check the gather run length in `describe()`, and any `batch_transform`: what it computes and what it waits for |

Stages overlap, so their own totals cannot be compared directly. The producer thread does one
thing at a time and every batch passes through it, so the verdict starts there: was it
assembling batches (`gather_busy_s`, `batch_transform_busy_s`) or waiting for chunks
(`chunk_wait_s`)? The wait is then divided between the store and the decode pool by how long
each was occupied (`fetch_busy_s`, `decode_busy_s`).

`residency` is only named when *nothing else* explains the wait. Parking is backpressure:
whatever is slow downstream holds chunks pinned until the budget fills, so a parked total that
merely tracks another stage is a symptom. When a stage was busy meanwhile, the report names
that stage and mentions the parking.

The **residency** row is the one worth knowing exists. A budget-starved loader is otherwise
indistinguishable from slow storage, and
`admission_parked_s` is the only counter that tells them apart. It is the non-terminal
neighbour of the state the loader raises `residency budget exhausted` on: same cause, caught
before it becomes provably fatal.

`limiting_stage` returns `"unknown"` rather than guessing when the evidence does not
separate the candidates — no samples, starvation too rare to matter, or no stage owning
enough of the accounted time. A confident wrong verdict costs more than an admission. One
case it cannot settle is a `chunk_transform` written in Python: holding the GIL, it stalls the
batch stage too, and from the timers that looks like a `batch_transform` doing its own waiting.
The report says so; time each transform alone to tell.

!!! note "Two clocks, on purpose"

    The `*_busy_s` timers, `chunk_wait_s` and `admission_parked_s` are wall time
    (`perf_counter`). They are what the verdict uses, because what a stage costs the pass
    includes its waiting.

    `decode_s`, `assemble_s`, `gather_s` and `batch_transform_s` are CPU actually burned
    (`thread_time`). Use them to ask whether a stage is worth optimizing: a wall clock around a
    thread hop also counts time spent waiting for the GIL.

    Three of these are sums and **can exceed wall time**: `decode_s` and `assemble_s` over the
    decode threads, and `fetch_wait_s` over the reads in flight. Divide `fetch_wait_s` by the
    number of reads for a per-read latency. Never compare a sum with another stage.

## The knobs you set

A **batch** draws `batch_size` shuffled samples from a **window** of `block_chunks` chunks that the
loader keeps decoded in memory. A **sample** is one slice of the sample axis: a timestep, an
observation, a microscopy `Z`-plane. Everything here is an `InSituDataset(...)` argument except the
last row, which is fixed when the store is written.

| plain name | argument | what it does | default |
|---|---|---|---|
| batch size | `batch_size` | samples per batch | 32 |
| shuffle window | `block_chunks` | chunks held decoded and shuffled together; also how far ahead reads may run | 16, raised if needed to hold one batch |
| reads in flight | `max_inflight` | concurrent stored-chunk GETs — sets **cold start**; sets throughput only while IO-bound | 32 |
| batch queue | `prefetch_depth` | assembled batches queued ahead of your training step | 2 |
| cache | `cache_budget_bytes`, `cache_dir` | decoded data retained across epochs (decode-once) | off |
| stored-chunk size | `inner_chunks` (write time) | the fetch unit — how each chunk is split for IO | — |

`batch_size` is the ordinary ML knob and barely touches IO. `block_chunks` trades shuffle
quality against RAM, and helps throughput when [a few reads are slow](#when-a-few-reads-are-slow).
`max_inflight` saturates the network *while you are IO-bound* — once
compute is the constraint it stops buying throughput and buys cold start instead, which is what the
table in [Two operating points](#two-operating-points) shows. The cache is how repeated epochs (or
repeated scoring passes) skip re-reading. `inner_chunks` is the one decision made when the
data is written, and it sets how cheap concurrency can be.

## Two operating points

The same knobs point in different directions depending on what you are optimizing, and the
difference is large enough that guidance for one is wrong for the other.

- **Training** optimizes **steady-state throughput per GB of RAM**. It runs for hours, so the
  first batch costs nothing, and it re-reads the data every epoch, so caching and shuffle
  quality matter.
- **Inference / scoring** optimizes **time to first batch**. It is single-pass (no shuffle to
  protect, nothing to cache across epochs) and often short-lived, so a cold start you could
  ignore in training is the whole latency budget.

`max_inflight` is where they diverge, and not in the way its name suggests. Sweeping it over
real WeatherBench2 ERA5 on a GPU loop:

| `max_inflight` | samples/s | stall | peak RSS | **cold TTFB** | warm TTFB |
|---|--:|--:|--:|--:|--:|
| 1 | 1332.1 | 3.7% | 1095 MB | **3462 ms** | 87 ms |
| 4 | 1330.3 | 3.6% | 1121 MB | 656 ms | 85 ms |
| 16 | 1326.9 | 3.7% | 1198 MB | 347 ms | 88 ms |
| 32 (default) | 1332.1 | 3.4% | 1246 MB | **317 ms** | 80 ms |

**Steady-state throughput does not move at all** — 1332.1 at either end, stall flat — while
cold TTFB moves **11×**. On a loop with enough compute per byte, read-ahead is a *cold-start*
dial, not a throughput dial. Dropping it to 1 buys ~150 MB (12%) for free in training, and
costs an inference service more than three seconds on its first request.

The other two settings mostly matter for training. Only `.train` shuffles, so a wide `block_chunks`
buys no shuffle quality in a scoring pass, though it still helps when
[a few reads are slow](#when-a-few-reads-are-slow). The cross-epoch cache helps only if you read the
data more than once.

## When a few reads are slow

A batch may draw from any chunk in its window, so a window isn't finished until all its chunks have
arrived. The loader reads at most one window ahead. One slow read can therefore leave the others with
nothing to do, and a wider window gives them more to get on with.

The same pass over two stores, both averaging 100 ms per read:

| `block_chunks` | every read takes 100 ms | 1 in 10 takes 550 ms, the rest 50 ms |
|---:|---:|---:|
| 2 | 306 samples/s | 109 samples/s |
| 4 | 303 samples/s | 185 samples/s |
| 8 | 305 samples/s | 237 samples/s |

*Simulated delays on a local store, 8 vCPU, 32 chunks of 16 samples in 16 stored objects each,
`batch_size=32`, `max_inflight=32`, median of 5. Run it with `python -m bench.tail_latency`.*

So widen `block_chunks` for speed when the verdict is `store` and reads are uneven. The sign is an
average number of reads in flight well below `max_inflight`:

```python
t = ds.last_pass.times
print(t.fetch_wait_s / t.fetch_busy_s)
```

If the verdict is `decode` or `gather`, or every read takes about the same time, a wider window only
holds more memory.

**The window also caps how many reads can run.** A pass holds at most two windows of chunks at once
(more if it is both windowed and shuffled). With one sample per chunk and one stored object per chunk, that is `2 × block_chunks` reads, whatever
`max_inflight` says: on `era5_c1` with `max_inflight=128`, reads peaked at 32, 64 and 128 for
`block_chunks` of 16, 32 and 64. To go past that, raise both.

## Shuffle quality

`block_chunks` is also the shuffle-quality knob. Each batch is drawn from the samples in the
current window — `block_chunks × samples-per-chunk` of them — so set the window comfortably
larger than `batch_size`; otherwise a batch is just one or two chunks' worth of correlated
samples. A window *smaller* than a batch is not merely poor shuffle, it is unschedulable (the
batch would need more blocks resident than the residency floor holds), so the loader raises
`block_chunks` to `ceil(batch_size / samples-per-chunk)` when you ask for less and logs that
it did. On finely chunked stores — one sample per chunk, like per-frame or per-spectrum
archives — that floor is what the default 16 becomes. The chunks are re-permuted every epoch,
so
which chunks share a window changes every time. [`shuffle_quality`](api.md#insitubatch.shuffle_quality)
scores an order from 0 to 1, where 1 is a global shuffle, and
[How it works](how-it-works.md#plan-the-route-before-sending-a-truck) has a table of scores by
window and chunk size.

This section is training-only: only `.train` shuffles — `.val`, `.test` and `.all` are
deterministic — so a scoring pass has no shuffle quality to protect.

## The memory model

Peak memory is the sum of four pieces, each with its own bound. None grows with epoch length:

- **Residency:** `2 × block_chunks × resident_chunk_bytes` — the current window and the next. [Windowed and
  shuffled](#windowed-and-shuffled-hold-the-split-or-release-and-re-read) passes can hold more. Never
  more than the chunks your splits read.
- **Reads in flight:** `max_inflight × stored_chunk_bytes` — the fetch pipeline.
- **Batch queue:** `(prefetch_depth + 1) × batch_bytes` — assembled batches awaiting the consumer,
  plus the one it is using.
- **Scratch:** only with a `chunk_transform`, one whole chunk for each call that is running. The
  report counts one per variable. Your function needs a single array, so the stored chunks are
  copied into one before it runs. They stay resident until it returns, so **a transform that shrinks the data does not shrink the peak** of a pass that reads
  from the store. If it also allocates a full-size result, as `chunk.data = chunk.data - 273.15`
  does, that is one more chunk, which the report does not count. `chunk.data -= 273.15` avoids it.

`InSituDataset.print_summary()` evaluates all of this for *your* geometry and configuration,
before any read happens — including the ragged multiplier below, the run length `gather` will
get, and an estimated peak. Reach for it rather than doing the arithmetic by hand:

```python
ds = InSituDataset(store, manifest, batch_size=32, block_chunks=16)
ds.print_summary()              # ds.print_summary(iterations=2) if you will zip two views
```

**Read the estimate as a ceiling**, not a forecast. It is these bounds plus 25% for memory the
allocator keeps. A pass uses less when a transform shrinks the data, because each chunk is charged at
its full size until the transform has run, and when the chunks are already in a persisted cache.

A stored chunk is `sample_chunk × ∏inner_chunk × itemsize`, and a resident chunk is
the **stored chunks that compose it**, held whole:
`n_stored_chunks × stored_chunk_bytes`. That equals the logical
`sample_chunk × ∏inner_shape × itemsize` exactly when the chunk grid divides the array
evenly, and exceeds it when it does not — see [Ragged chunk grids](#ragged-chunk-grids-cost-more-than-their-arrays)
below.

The point to internalize: **raising concurrency costs *stored-chunk*-sized memory, not
*outer-chunk*-sized** — but only when the data is inner (spatially) chunked. If each outer
chunk is a single stored chunk, those two sizes are equal and concurrency gets expensive
(the "fat, single inner" regime below).

If you set `cache_budget_bytes` above the working set, residency rises to that budget on
purpose — that extra memory *is* the cross-epoch cache. Point `cache_dir` at local NVMe to
spill it to disk instead of RAM.

### Work out what one chunk costs before setting a budget

`cache_budget_bytes` below what one pass needs co-resident **raises at construction**,
naming the floor, rather than being quietly raised to it. Ask the geometry what one chunk
costs, then check that against the memory you actually have:

```python
geom = open_geometries(store, variables=["temperature_2m"])["temperature_2m"]
geom.chunk_bytes                      # bytes one sample-axis chunk occupies once resident
2 * block_chunks * geom.chunk_bytes   # the floor: current block + one read-ahead
                                      # (3 blocks when a windowed shuffled pass
                                      #  releases its spill -- see below)
```

Compare that with `free -h` (the `available` column, not `free`) and leave room for the
model and the framework's own allocator. Across several variables the floor is the sum, and
a `chunk_transform` can make the transformed output the binding term instead of the stored
tiles — so for anything but a single-variable run, ask
[`describe()`](api.md#insitubatch.InSituDataset.describe), which reports the number the
engine will actually use rather than one you assembled by hand.

**Do not compute a chunk's cost as `sample_chunk_size × prod(inner_shape) × itemsize`.** Residency is
the array's stored *tiles*, kept whole: a grid that does not divide the array evenly still
stores full-size edge chunks and the loader does not clip them. On NOAA GFS analysis —
1440 time steps per chunk over a 721×1440 field, tiled 400×400 — that product gives 5.98 GB
while the real cost is **7.37 GB**, eight whole tiles. Sizing a budget from the smaller
number under-provisions by 19%, and the pool starves mid-epoch, which fails in the shape of
a hang rather than an error.

The difference is not a rounding detail on an archive that chunks the sample axis deeply.
One chunk of that store is 7.37 GB, so `block_chunks=4` asks for **59 GB** — and a box that
cannot supply it should say so before the first read, not be OOM-killed halfway through an
epoch. Passing no budget still sizes itself automatically.

### If it does not fit

`sample_range` and `fractions` choose which chunks are read, not how many are held at once. Lower
these instead, in this order:

1. **`block_chunks`**, usually the largest term. The cost is a narrower shuffle window, which matters
   less the more samples a chunk holds.
2. **`max_inflight`**. It also limits how many chunks decode at once, so stop before the verdict
   turns to `store` or `decode`.
3. **The number of variables** in one dataset.

Then **warm a persisted cache once**. A later pass maps finished chunks from disk, so it has no store
reads in flight and needs no scratch.

A worked example: one variable of NOAA's GEFS analysis, 2,880 timesteps per chunk, stored as 8 shards
of 1.58 GiB. One chunk is 12.7 GiB.

| settings | residency | in flight | accounted |
|---|--:|--:|--:|
| defaults (`block_chunks=16`, `max_inflight=32`) | 405 GiB | 51 GiB | 456 GiB |
| `block_chunks=1`, `max_inflight=1` | 25.3 GiB | 1.6 GiB | 27.0 GiB |

The second row peaked at 26.7 GiB over a three-chunk pass on a 31 GB machine with 8 vCPUs, so it fits,
barely. A window of one chunk is still 360 days of samples to shuffle. Reads are the other half of
the trade: loading a single chunk took 35 s at `max_inflight=1` and about 8 s at 4, for 1.3 GiB more.

Keeping every 4th grid point of two variables with a `chunk_transform`, one chunk of each, peaked at
26.6 GiB on the first pass. From the persisted cache, the same pass peaked at 1.6 GiB, most of it
file pages the kernel can take back. *One run each.*

### Several iterations at once multiply the budget

The bounds above describe **one** iteration. One `InSituDataset` owns one chunk pool,
and every active iteration shares it — `zip(ds.train, ds.val)`, or two `DataLoader`s over the
same dataset. That is supported, and chunks a windowed read pulls across a split boundary are
decoded once and reused by both. But each iteration holds its **own** references to the chunks
it is working on, so residency is the sum, not the maximum:

```
cache_budget_bytes  >=  n_concurrent_iterations x (2 x block_chunks x resident_chunk_bytes)
```

A budget that holds every chunk the splits read is always enough, however many iterations share it.

**The auto-sized default is deliberately computed for one iteration, and stays that way.**
The engine cannot know how many iterations you intend to run, so any automatic multiplier
would be a guess that silently costs memory for the single-iteration case — which is almost
every case. Running several is the explicit choice, so sizing for it is yours too.

Starting an iteration the budget cannot hold raises there, naming the number to pass:

```
cache_budget_bytes=49152 cannot hold 2 concurrent iterations: each needs 49152 bytes
co-resident, so 2 need 98304. ... Pass cache_budget_bytes=98304 or more, or iterate the
splits one after another rather than together.
```

Lowering `block_chunks` also works, because it shrinks each iteration's share. `max_inflight` does
not: it limits reads, not residency. Iterating the splits one after another, the ordinary epoch,
never has two live at once.

### Windowed and shuffled: hold the split, or release and re-read

A windowed view reads `anchor + offset`, and shuffle permutes chunk order, so a chunk one
block reads may be needed again many blocks later. Held from first use to last, that makes
the resident set close to the whole train split rather than two blocks — the cost of
decode-once when several views share one array.

Passing `persist=True` (with a `cache_dir`) changes the trade automatically: each block's
chunks are handed back as that block drains, and a chunk a later block needs is admitted
again from the on-disk cache. Residency falls to the three-block floor. Measured on a
256-chunk split with a three-chunk lead, the floor goes from 259 chunks to 12, and from 316
to 18 for leads `{0, 24, 240}` — with the same samples delivered.

It is a rule rather than a knob because it is only a good trade when the second admission is
local. `persist=True` is what makes an evicted slot revivable; with `cache_dir` alone the
backing is unlinked on eviction and the re-read pays the fetch and the decode again. Put the
cache on NVMe.

The per-epoch summary reports the churn, because a hit rate cannot show it — a re-read served
from the cache counts as a hit:

```
epoch 0 (train): chunks 246/502 hit (49%), peak resident 12,
                 249 re-read (spill released per block, revived from the cache), 479 evicted
```

Rising re-reads at a steady hit rate mean the budget is churning rather than holding, and the
floor is the number to raise.

### Ragged chunk grids cost more than their arrays

A zarr chunk grid that does not divide the array evenly still stores **full-size chunks at
the edges**. An ERA5-shaped array of 721 latitudes chunked at 180 occupies five stored
chunks — 900 rows of storage for 721 rows of data.

The pool holds stored chunks **whole**, padding included, because the buffer unit is the
stored chunk (one unit, one shape). So resident bytes per chunk are
`n_tiles × prod(chunk_shape) × itemsize`, which can exceed the logical chunk:

| geometry | logical chunk | actually resident | ratio |
|---|---|---|---|
| 720×1440 @ 45×90 (divides evenly) | 63.3 MiB | 63.3 MiB | 1.000× |
| 2048×2048 @ 256×256 (divides evenly) | 16.0 MiB | 16.0 MiB | 1.000× |
| **721×1440 @ 180×360** | 3.96 MiB | 4.94 MiB | **1.248×** |
| **as above, short final outer chunk** | 1.98 MiB | 3.96 MiB | **1.997×** |

The automatic budget accounts for this, and so does `resident_bytes` — the number you are
told is the number you are using. What it means for you is that **a ragged grid needs a
proportionally larger `cache_budget_bytes`** if you set one by hand. If your grid divides
evenly, this section costs you nothing.

Your `chunk_transform` is unaffected: it receives the **logical** chunk, clipped, as a real
contiguous array. It never sees padding, never masks an edge, and never needs to know the
chunk grid.

### The batch queue is a high-water mark

Batch buffers are pooled and held for the dataset's lifetime, so that third bound is the
largest number of batches ever simultaneously live — not the steady state. A transient burst
that holds many at once (`list(ds.val)` to materialize a split, gradient accumulation over N
steps, an exported tensor kept past its batch) permanently raises the resident floor to that
burst's size.

It cannot raise **peak** memory. The floor is exactly what was simultaneously live at the
peak, which fresh-allocation-per-batch also held at that instant; pooling only declines to
give it back afterwards. If the burst fit, the floor fits.

`close()` is the only release, and it drops the cross-epoch chunk cache and store session with
it — so size the budget for your burst rather than planning to reclaim between phases. The
per-epoch log line reports the pool directly, and `allocated` continuing to climb after the
first epoch is the signal that batches are not coming back:

```
epoch 3 (train): chunks 151/151 hit (100%), peak resident 51;
                 batch buffers (pool) 17 x pinned = 544.0 MiB, 400 lent, 17 allocated
```

The chunk figures are that pass's own; the buffer figures are the pool's running totals, marked
`(pool)` because one buffer pool serves every iteration open on the dataset. Read `allocated` as
a number that *settles* — 17 after four epochs of 100 batches each is a pool that converged
after the first — rather than one that returns to zero each epoch.

Under `pin_host_buffers` / `as_torch(..., device=...)` the floor is page-locked, which the
kernel cannot reclaim — so it is bounded separately at RAM/8 by default. Past that the loader
hands out ordinary pageable memory and warns once, rather than raising or stalling; raise
`pin_budget_bytes` if you meant to exceed it.

## The recipe

1. **At write time, pick `inner_chunks`** so a stored chunk is ~10–50 MB: small enough that
   many reads in flight stay cheap, large enough that per-request overhead doesn't dominate.
2. **Start with the defaults** (`max_inflight=32`, `block_chunks=16`). In our
   runs, 32 reads in flight was enough for in-region S3.
3. **Size `block_chunks` to your RAM budget.** Residency is `2 × block_chunks ×
   resident_chunk_bytes`, and on a ragged grid that is *more* than the chunk's logical size. Within
   that, widen it if [a few reads are slow](#when-a-few-reads-are-slow).
4. **Tune `max_inflight`** by the metric your operating point cares about — raise it until
   decoded MB/s stops climbing, *and* check TTFB, because past the IO-bound region only TTFB
   keeps responding. From the repo you can measure the knee directly:

   ```bash
   python -m bench.probe_decode --url <store> --concurrency 1,4,8,16,32
   ```

   If throughput is flat across that range you are compute-bound, and the knob is now buying
   cold start alone — see [Two operating points](#two-operating-points) before turning it down to reclaim memory.

5. **Sanity-check concurrency cost** (`max_inflight × stored_chunk_bytes`). If it's large,
   your stored chunks are too big — chunk the inner dims (step 1).

Then branch on what you are running:

**For multi-epoch training**

- Set `cache_budget_bytes` to hold the split (and `cache_dir` on NVMe to spill); epoch 0 warms
  it and later epochs read decode-once.
- Raise `block_chunks` for shuffle quality until the score levels off, which the default of 16 has
  nearly done. Past that it costs memory and helps only with slow reads.
- If RAM is tight, lower `block_chunks` first ([why](#if-it-does-not-fit)). `max_inflight` can be
  cheap to give up as well: on the GPU loop measured above, dropping it to 1 cost nothing in
  steady-state throughput and returned ~12% of peak RSS. That holds when stored chunks are small and
  the training step is the constraint. Check the verdict afterwards: with one read at a time, only
  one chunk decodes at a time.

**For inference / single-pass scoring**

- **Leave `max_inflight` high.** It is the cold-start knob, worth ~11× on time to first batch,
  and it costs about 150 MB.
- Keep `block_chunks` small unless a few slow reads are holding you up. Eval views are
  deterministic, so there is no shuffle to protect.
- Skip the cross-epoch cache unless you score the same data more than once; a single pass
  never reads a chunk twice, so the budget is pure overhead.
- If the first batch still dominates, the remaining lever is at write time: smaller
  `inner_chunks` make the first window's reads finish sooner (step 1).

## Regimes

| regime | shape | guidance |
|---|---|---|
| **GRIB** (chunk=1) | 1 sample/chunk, single inner | reads in flight are capped at `2 × block_chunks` ([why](#when-a-few-reads-are-slow)), so raise it along with `max_inflight`. There is nothing to share between samples, so a tuned worker loader is as fast or faster on a single pass; the cross-epoch cache helps on repeated ones |
| **moderate** | ~8–40 samples/chunk, single inner | the common case; `max_inflight ≈ 32`. Reading each chunk once saves more as `sample_chunk` grows |
| **fat, single inner** | huge outer chunk, single inner | the stored chunk *is* the outer chunk, so concurrency costs full-chunk memory. **Rechunk the inner dims**, or shrink `sample_chunk` |
| **fat, spatial** | huge outer chunk, inner grid | small stored chunks make a high `max_inflight` cheap; keep `block_chunks` small for low residency, unless a few reads are slow |
| **fat, sharded** | huge outer chunk, shards of a GiB or more | a shard is the stored chunk, so both reads and residency are expensive. Start at `block_chunks=1` and `max_inflight=4`, then [see what fits](#if-it-does-not-fit) |

## Sharing a `cache_dir` between processes

**One writer at a time, or any number of readers — never both.** The pool takes an advisory
lock on the directory for its lifetime, so the second opener is refused at construction
rather than corrupting the first:

| already open | second opener | |
|---|---|---|
| writer | writer | refused |
| writer | reader (`readonly_cache=True`) | refused |
| reader | writer | refused |
| reader | reader | **allowed** |

This applies whenever `cache_dir` is set — with or without `persist=True` — because the two
write the same filenames. Without it, a second process re-admitting a chunk the first has
mapped truncates the file underneath it, and the reader carries on with right-shape,
right-dtype, wrong numbers.

The workload it is shaped around — one job warms a cache, several score against it — is
spelled `readonly_cache=True`:

```python
# Run once: warm the cache.
warm = InSituDataset(store, manifest, cache_dir="/data/era5-cache", persist=True)
for batch in warm.all: ...
warm.close()

# Then, concurrently, as many readers as you like.
ds = InSituDataset(store, manifest, cache_dir="/data/era5-cache", readonly_cache=True)
```

A read-only opener writes nothing — no chunk files, no log entries — and **a cache miss
raises**, naming the array and chunk, when the pass reaches it rather than at construction. That is what makes it a contract (*this cache is
complete for what I am about to read*) rather than a performance hint; the usual cause of a
miss is a different split, `sample_range` or transform set than the run that warmed it.
`reset_stale_cache=True` is rejected in this mode. Excluding a reader from a *live* writer
follows from the same promise: a cache still being warmed is not complete, so it is better
refused at construction than failed forty batches in.

Invalidation — `reset_stale_cache` deleting entries, or a run re-admitting chunks it evicted
— is therefore something no reader is ever present for. Underneath that, a chunk file is
written to a temp name and renamed into place, so a reader holding a mapping keeps its own
inode and keeps reading real data whether that file is replaced or deleted. That second
layer is what stands where the lock cannot be taken (below): the worst a bypassed lock costs
an active reader is a *future* open — a miss — never wrong numbers.

### If you hit the lock

A writer holds the lock until `ds.close()` or exit, even when no pass is running; in a notebook,
that is easy to forget. When a writer is in the way, the error names its PID, host and start time.
Readers leave no record, so when they are in the way, find them with:

```bash
fuser -v /data/era5-cache/.insitu.lock
lsof /data/era5-cache/.insitu.lock
```

**Do not delete the lockfile.** It is the first thing people try and it is actively harmful:
the lock is held by the kernel against an open file description, not by the file, so
deleting it releases nothing — and it makes the next two processes lock *different inodes*,
reintroducing exactly the corruption the check prevents.

There is no such thing as a stale lock, and so no cleanup procedure. The kernel releases it
when the process dies — `SIGKILL`, OOM and spot preemption included. If you are seeing the
error, a live process has the cache open.

### What a transform edit invalidates

Cache identity is **per array**: each manifest entry carries the hash of the
`chunk_transforms` scoped to *its* array (see
[`applies`](architecture.md#scoping-a-transform-to-variables)). Editing a transform scoped
to `2m_temperature` therefore raises naming `['2m_temperature']`, and
`reset_stale_cache=True` deletes just that array's chunk files — `10m_u_component_of_wind`
and the rest keep theirs, because their bytes did not change.

Two cases that are deliberately *not* stale:

- **Adding a variable.** An array with no entries yet is a cold start for that array. You
  can widen a configuration without a wipe.
- **Reading a subset.** An array this run does not open is left alone entirely — entries
  and files. Two configurations can share one `cache_dir`, each warming its own arrays.
  This is what makes an **ablation / feature-importance sweep** cheap: drop a variable from
  the run and its cached chunks are neither validated nor deleted, so the run that puts it
  back reads it warm. Dropping a variable is not an edit to it.

Narrowing a scope is different, and it *is* stale: a variable that leaves
`applies([...], scale)` while the run still reads it has cached chunks holding scaled bytes
that the new configuration must not serve, so its files are deleted and re-decoded. Only that
one variable — the transform is hashed without its scope, so the variables that stayed hash
identically.

Put the two together and the rule is: **a variable is invalidated when the pipeline over it
changes, not when your configuration stops mentioning it.**

!!! warning "A changed global, closure or statistic may not invalidate"

    Without cloudpickle (`insitubatch[cache]`) the fingerprint falls back to hashing a
    transform's source plus its `repr`. A value the function reads from a global or an enclosing
    function is not in either, so changing it goes unnoticed. Statistics have the same problem: numpy summarizes any array over 1000 elements in
    `repr`. A `StandardScaler` holding per-gridpoint `mean`/`std` therefore hashes the same
    after a re-fit, and the cache reopens as a **hit** carrying the old normalization. Install
    the extra, or give the transform a `cache_key` attribute that you change with the value
    (`StandardScaler(..., cache_key=...)` takes it as an argument).

A load that drops entries rewrites the log (to a temp name, then a rename), so a reset is
not re-read and re-rejected on every subsequent open. That is safe only because one writer
holds the lock above.

### Put `cache_dir` on local NVMe, not NFS

The cache is an mmap tier, so this is what it is built for. Over a network filesystem it
is slow and — more to the point — **unarbitrated**: `flock` may be emulated per client, so
two processes on different hosts can each believe they hold the write lock. The loader warns
when it can detect one (Linux, via the mount table), but detection is not a fix. A network
`cache_dir` and a platform with no POSIX locking (Windows) are the two configurations where
two writers can still corrupt each other, and both warn saying so.

## A windowed split can hold chunks and still draw nothing

A windowed view reads `anchor + offset`, so anchors whose window runs off the array are
dropped. A split lying entirely in that tail keeps its chunks and yields no batches — the same
symptom as a split that rounded to zero chunks, and a different cause. `describe()` reports
both numbers, and `print_summary()` shows them side by side whenever the views are windowed:

```
splits (chunks)  train 5 (232 drawable)  val 1 (0 drawable)  test 0 (0 drawable)
```

A split with chunks but nothing drawable is a `split-yields-nothing` warning, naming the
offsets responsible. A split you asked to be empty — `fractions=(1.0, 0.0, 0.0)` — is not a
finding and is not warned about.

## Advanced: decode threads

The pool that decodes chunks has `min(32, cpu + 4)` threads, which rarely needs changing. On a busy
box, 8 can beat the default by leaving cores for other work. Set it before the first iteration:

```python
ds.scheduler_config.decode_threads = 8
```

**The decode pool is process-wide.** It is created once and outlives every scheduler, so
`decode_threads` takes effect on the **first** dataset built in the process; a later,
different value is ignored and logs a warning. That is deliberate rather than a limitation:
how many threads can usefully decode at once is a property of the *machine* — cores, memory
bandwidth — not of the dataset being read, and two datasets in one process should not run
two pools competing for the same cores. If you want a non-default size, set it on the first
dataset you create.
