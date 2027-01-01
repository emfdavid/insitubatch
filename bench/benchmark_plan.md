# Benchmark plan — proving the optimizations

Goal: a benchmark set that **isolates the contribution of each optimization
against good-faith baselines**, across the chunk-size spectrum. A weak baseline
makes the whole result dismissible — so the baselines below are load-bearing.

> **Win-claim gate:** no public/headline "we beat the standard loader" claim until
> **B2 (xbatcher + DataLoader)** is in the comparison and tuned. The naive/worker
> baselines are enough to develop against; B2 is the credibility bar for a claim.

The published results live on the [benchmarks page](https://emfdavid.github.io/insitubatch/benchmarks/);
the boxes to run this on are in [`ops_aws.md`](ops_aws.md) / [`ops_gcp.md`](ops_gcp.md).

## Contents

- [The four stories](#the-four-stories)
- [Comparison set](#comparison-set)
- [Axes and metrics](#axes-and-metrics)
- [Full run — datasets + commands](#full-run--datasets--commands)
    - [Make the datasets](#make-the-datasets)
    - [Story 1 — chunks, not samples](#story-1--chunks-not-samples-the-suite-vs-baselines)
    - [Story 2 — concurrency/residency](#story-2--the-v2-decoupling-max_inflight-sweep--sawtooth)
    - [Story 3 — the cache](#story-3--the-cache-decode-once-across-epochs)
    - [Story 4 — efficiency vs the ceiling](#story-4--efficiency-vs-the-raw-get-ceiling)
    - [Memory by engine](#memory-by-engine-the-g5-rebuild)
    - [Cold-start on WeatherBench2](#cold-start-on-weatherbench2-the-earthmover-demo-head-to-head)
    - [Free-threading readiness](#free-threading-readiness-panels)
    - [Windowed-sampling overhead](#windowed-sampling-overhead-m-w-refcount-no-regression)
    - [S3 Express One Zone stress](#s3-express-one-zone-stress-story-4-on-a-directory-bucket)
- [Graphs (deliverables)](#graphs-deliverables)
- [Rigor](#rigor-what-makes-it-convincing)
- [Phasing](#phasing)

## The four stories

The post-V2 architecture tells four clean results. Everything below maps to one
of these:

1. **Chunks, not samples.** insitubatch reads each stored chunk **once** and
   vector-gathers every sample inside it; the map-style `DataLoader` decodes the
   containing chunk **per sample**. → the large win vs baselines, growing as
   chunks fatten (more samples amortized per decode). *(suite, story-1 run)*
2. **The V2 decoupling.** Read concurrency (`max_inflight`) is decoupled from
   residency/shuffle (`block_chunks`). Throughput climbs to the knee then stays
   flat, and **memory stays flat**, as `max_inflight` rises at fixed
   `block_chunks`. The zero-compute case shows the **sawtooth**: peaks where
   `max_inflight` evenly divides the tiles-per-batch. *(probe_decode 1b)*
3. **The cache.** Decode-once across epochs: with a large `cache_budget_bytes`,
   epoch-2 reads come from the pool (heap or mmap'd `.npy`), so warm ≫ cold.
   *(probe_decode 1c, suite epochs≥2)*
4. **Efficiency vs the ceiling.** insitu decoded MB/s as a **% of the raw-GET
   ceiling** (obstore reading the same bytes, no decode/gather). This is the
   honest "how much of the NIC are we keeping" number. *(probe_decode 2)*

Plus two framing sections, not headline claims:
- **Free-threading readiness** — throughput is **GIL-independent by design**: the heavy
  work already runs outside the GIL (Rust IO, C zstd, vectorized numpy), so 3.13t
  performs the same as the GIL build. The FT work bought **correctness** (disjoint
  scatter, publish under the lock) and future-proofing, **not** a speedup. Run the FT
  panels as a **no-regression** check, not to chase a win. *(probe_decode under `PYTHON_GIL=0`)*
- **S3 Express One Zone** — the IO-ceiling stress test: single-digit-ms GETs push
  the loader, not the network. Re-run story 4 on a directory bucket. *(`--s3-express`)*

## Comparison set

Engines (`bench/engines.py`):
- **naive** — `IterableDataset`, `num_workers=0`. Synchronous per-chunk zarr reads,
  single thread. The floor / default base case.
- **workers** — map-style `Dataset` + `DataLoader(num_workers=N, prefetch_factor=k)`.
  The DIY pattern: `__getitem__` returns one sample, so the containing chunk is
  decoded once **per sample** with no shared cache. **Must be tuned** (sweep `N`,
  report best) or the comparison isn't fair. This is *not* the xbatcher stack.
- **xbatcher** — xbatcher + `DataLoader` (the **domain-standard** worker stack,
  as showcased in [Earthmover's blog post](https://earthmover.io/blog/cloud-native-dataloader)).
  **Required before claiming a win.** Match *their* tuning, not our
  defaults: the post used `num_workers=32`, `prefetch_factor=3` — so sweep
  `num_workers` and report the best. Our xbatcher feeds the **obstore** store
  (storage held constant vs insitu → a stronger, conservative baseline than their
  gcsfs path). The post's headline ~15× is **internal** (tuned vs untuned xbatcher),
  not xbatcher-vs-another-loader — so beating that result means insitu vs a
  well-tuned xbatcher. We run it **without** xbatcher's opt-in batch cache
  (`BatchGenerator(cache=...)`); the story-3 warm-epoch numbers are therefore insitu's
  chunk cache vs the uncached path. A cache-vs-cache comparison (xbatcher's materialized
  batch store, which persists across runs, vs insitu's in-process chunk cache) is future work.
- **insitu** — the engine under test.
- **memory** — whole dataset preloaded into RAM, then iterate with the same compute
  step. The **compute-bound ceiling** (zero IO), drawn as a reference line, not a
  loader to beat. It **preloads the whole array (ignores `--max-batches`)**, so run
  it **on its own** on a moderate set — keep it out of the spectrum sweep.

> **Tune the baselines.** Find the best `num_workers` once (`--num-workers 8,16,32`
> on a single `--chunk-sizes`), then run the spectrum at that single tuned value —
> sweeping low worker counts across the whole grid just times the baseline being
> slow.

## Axes and metrics

| Axis | Values | Why |
|---|---|---|
| sample-chunk size | 1, 2, 4, 8, 16, 32 | the GRIB→fat spectrum; inner dims chosen so chunk bytes stay ~1–64 MB (obstore's flat band) |
| storage | local `file://`, **S3**, **S3 Express** | the async win is latency-bound — only real on S3; Express stresses it hardest |
| engine | naive, workers, xbatcher, insitu, memory | the comparison set |
| `max_inflight` | 1 … 256 | story 2 (probe only) |
| `block_chunks` | residency/shuffle window | story 2 memory-flatness (suite `--block-chunks`) |
| compute step | `compute_ms` ∈ {0, realistic} | 0 = pure IO; >0 exposes prefetch overlap |

Metrics (per JSONL row, self-describing): **samples/s**, **MB/s (decoded)**,
**time-to-first-batch (ms)**, **peak RSS** with anon/file split, plus `% of the
raw-GET ceiling` (story 4) and `% of the in-memory ceiling` (vs the `memory`
engine). Provenance in every row: instance type, region, vCPU, codec, date.

---

## Full run — datasets + commands

Run from the bench VM (see [ops_aws.md](ops_aws.md)). Set once:

```bash
# regular S3, same region as the VM
export BUCKET=insitubatch-bench
# S3 Express directory bucket, AZ-matched
export XBUCKET=insitubatch-bench--use1-az4--x-s3
export AWS_REGION=us-east-1
```

All datasets are a coarsened ERA5 single-level field, **inner = (361, 720)**
(~1.04 MB/sample, f4, zstd `auto`). That keeps a single-inner stored chunk in
obstore's flat band across the whole `sample_chunk` sweep (c1 ≈ 1 MB … c32 ≈ 33 MB).

Sizing: N≈3000 at `batch_size=32` is ~96 batches/epoch, so timed runs cap at
**`--max-batches 64`** — comfortably inside one epoch (no wrap) and plenty for a
stable median. Each family member is ~3.2 GB; the fat grids ~3.3 GB each.

> **What the `make_dataset` print reports — and what we measure.** The
> `~N MB uncompressed` line is the *logical* size (`n_samples × inner × 4`),
> printed for a quick sanity check — not a `stat` of the written store. The values
> are `standard_normal` f32, which zstd still compresses by **~7.6%** (`compress=auto`),
> and zarr pads edge chunks to full size, which adds **~0.8%** back whenever the inner
> dims are not a multiple of `inner_chunks` (the `361 → 4×91` grids here). What matters
> downstream is neither of those alone but their product, the **logical-to-stored ratio**
> — ≈**1.08×** on these grids, measured per store, never assumed. It is load-bearing for
> exactly one metric: insitu's MB/s counts *decoded* bytes while a raw GET moves *stored*
> bytes, so any "% of raw-GET ceiling" must divide by that ratio before the two are
> comparable. `bench/probe_ceiling.py` measures it via `HEAD` on the objects the raw sweep
> fetches and reports the corrected figure; take it from there rather than from this line.
> The codec runs on the decode path either way (zstd decompress
> per chunk), so the decode-cost story is real. Caveat: real ERA5 compresses ~2–4×, so this synthetic
> data moves *more* bytes/sample than production (conservative for the network
> ceiling) — see the `make_dataset` docstring ("synthetic-but-realistic").

### Make the datasets

**1 — chunk-size family** (story 1; single var, single inner chunk, N≈3000):

```bash
for spc in 1 2 4 8 16 32; do
  uv run python bench/make_dataset.py \
    --url s3://$BUCKET/era5_c${spc}.zarr \
    --n-samples 3072 --inner 361,720 --sample-chunk $spc --variables t2m
done
```

**2 — fat, single inner chunk** (story 2 contrast: fat sample chunk, no spatial
fan-out → concurrency collapses to one giant chunk/batch):

```bash
uv run python bench/make_dataset.py \
  --url s3://$BUCKET/era5_fat.zarr \
  --n-samples 3200 --inner 361,720 --sample-chunk 200 --variables t2m
```

**3 — fat + spatial grid** (story 2 main: same fat sample chunk, inner-chunked so
one sample fans out into a *grid* of tiles → restores read concurrency). Three
tile densities:

```bash
# ~4 tiles/sample  (2x2),  tile ≈ 52 MB
uv run python bench/make_dataset.py --url s3://$BUCKET/era5_fat_g4.zarr \
  --n-samples 3200 --inner 361,720 --sample-chunk 200 --inner-chunks 181,360 --variables t2m
# ~16 tiles/sample (4x4),  tile ≈ 13 MB
uv run python bench/make_dataset.py --url s3://$BUCKET/era5_fat_g16.zarr \
  --n-samples 3200 --inner 361,720 --sample-chunk 200 --inner-chunks 91,180 --variables t2m
# ~36 tiles/sample (6x6),  tile ≈ 5.8 MB
uv run python bench/make_dataset.py --url s3://$BUCKET/era5_fat_g36.zarr \
  --n-samples 3200 --inner 361,720 --sample-chunk 200 --inner-chunks 61,120 --variables t2m
```

**4 — multi-variable** (cross-variable gather; 6 surface vars, sc=8, spatial,
N≈2000):

```bash
uv run python bench/make_dataset.py \
  --url s3://$BUCKET/era5_multi.zarr \
  --n-samples 2048 --inner 361,720 --sample-chunk 8 --inner-chunks 181,360 \
  --variables t2m,u10,v10,msl,tp,d2m
```

**5 — S3 Express copies** (story 4 stress; mirror the c1 GRIB end + the g16 grid
onto the directory bucket — add `--s3-express`):

```bash
uv run python bench/make_dataset.py --s3-express \
  --url s3://$XBUCKET/era5_c1.zarr \
  --n-samples 3072 --inner 361,720 --sample-chunk 1 --variables t2m
uv run python bench/make_dataset.py --s3-express \
  --url s3://$XBUCKET/era5_fat_g16.zarr \
  --n-samples 3200 --inner 361,720 --sample-chunk 200 --inner-chunks 91,180 --variables t2m
```

### Story 1 — chunks-not-samples (the suite, vs baselines)

Tune workers once, then run the spectrum at the best value:

Each suite run gets its own `--out` — rows are **appended**, so sharing a file
across stories piles duplicates into one JSONL and muddles `--plot`.

```bash
# (a) find best num_workers on one chunk size
uv run python -m bench --url-prefix s3://$BUCKET/era5 \
  --out bench/results/story1_tune.jsonl \
  --engines workers,xbatcher --chunk-sizes 8 \
  --num-workers 8,16,32 --max-batches 64 --repeats 3 --warmup-batches 32

# (b) the spectrum at the tuned best (drop `memory` here; it ignores --max-batches)
uv run python -m bench --url-prefix s3://$BUCKET/era5 \
  --out bench/results/story1_spectrum.jsonl --fig-dir bench/figures/story1 \
  --engines naive,workers,xbatcher,insitu \
  --chunk-sizes 1,2,4,8,16,32 --num-workers 32 \
  --max-batches 64 --repeats 3 --warmup-batches 32 --plot

# (c) the in-memory ceiling, on its own, on a moderate set (whole array preloaded)
uv run python -m bench --url-prefix s3://$BUCKET/era5 \
  --out bench/results/story1_ceiling.jsonl \
  --engines memory,insitu --chunk-sizes 8 --repeats 3
```

### Story 2 — the V2 decoupling (max_inflight sweep / sawtooth)

The probe sweeps `max_inflight` at fixed residency; run it on the GRIB end and on
each spatial grid (different tiles-per-batch → different sawtooth period). Zero
compute = pure IO so the sawtooth is visible:

```bash
for ds in era5_c1 era5_fat era5_fat_g4 era5_fat_g16 era5_fat_g36; do
  uv run python -m bench.probe_decode --url s3://$BUCKET/$ds.zarr \
    --max-inflight 1,2,4,8,16,32,64,128,256 --block-chunks 32 \
    --max-chunks 256 --repeats 5 --no-raw --no-decode-sweep \
    | tee bench/results/story2_sawtooth_$ds.log
done
```

Memory-flatness (story 2, the `block_chunks` axis stays flat in RSS while
`max_inflight` rises) comes from the suite with an explicit `--block-chunks` sweep:

```bash
uv run python -m bench --url-prefix s3://$BUCKET/era5 \
  --out bench/results/story2_mem.jsonl \
  --engines insitu --chunk-sizes 8 --block-chunks 8,32,128 \
  --max-batches 64 --repeats 3
```

### Story 3 — the cache (decode-once across epochs)

Point the cache dir at instance-store NVMe (`c6id`/`i4i`/`c7gd`):

```bash
uv run python -m bench.probe_decode --url s3://$BUCKET/era5_fat_g16.zarr \
  --max-inflight 64 --block-chunks 32 \
  --max-chunks 256 --repeats 3 --cache-dir /mnt/nvme/insitu-cache \
  | tee bench/results/story3_cache_probe.log
```

Epoch-over-epoch via the suite (cold epoch-1 vs warm epoch-2). Two essentials, or the
warm epoch shows no benefit: **`--caches resident`** sizes the pool to hold the whole
train split (read-once "none" re-reads each epoch), and **full epochs** (no
`--max-batches`) so epoch 0 caches the entire split and any epoch-1 draw order hits:

```bash
uv run python -m bench --url-prefix s3://$BUCKET/era5 \
  --out bench/results/story3_cache.jsonl --fig-dir bench/figures/story3 \
  --engines insitu --caches resident --chunk-sizes 1,8,32 --epochs 2 \
  --repeats 3 --cache-dir /mnt/nvme/insitu-cache --plot
```

#### Cache-vs-cache (xbatcher `cache=` enabled) — future work, not yet wired

The story-3 run above is insitu's chunk cache vs xbatcher's *uncached* path: the
xbatcher engine (`bench/engines.py:_run_xbatcher`) builds
`BatchGenerator(da, input_dims=...)` with **no `cache=`**. A fair cache-vs-cache
comparison needs two changes first:

1. **Wire xbatcher's batch cache** into `_run_xbatcher`: pass
   `BatchGenerator(..., cache=zarr.storage.DirectoryStore("/mnt/nvme/xb-cache"))`
   behind a new `--caches` value (e.g. `xb-disk`) so the harness can select it.
2. **Match shuffle semantics.** xbatcher's cache freezes batch composition (only
   batch *order* reshuffles via the DataLoader); insitu re-draws membership each
   epoch. Either disable shuffle on both for the throughput number, or report the
   shuffle asymmetry alongside it — don't quietly compare a frozen-composition warm
   read against insitu's full reshuffle. See the caching-continuum table in
   [architecture.md](../docs/architecture.md).

Run it on the **`c6id.8xlarge`** bench box (32 vCPU + NVMe), not a small instance —
both caches want the instance-store NVMe and enough cores to keep the warm path
loader-bound, not CPU-bound.

### Story 4 — efficiency vs the raw-GET ceiling

The probe's sec-2 raw-GET section (on by default) reads the same bytes with no
decode/gather; compare insitu's decoded MB/s (sec 1b) against it:

```bash
uv run python -m bench.probe_decode --url s3://$BUCKET/era5_fat_g16.zarr \
  --max-inflight 64 --concurrency 8,16,32,64 --max-chunks 256 --repeats 5 \
  | tee bench/results/story4_ceiling.log
```

**Flamegraph — the native hot path (supports story 4 + the FT framing).** `--profile`
wraps the sec-1b sweep in `py-spy --native`, which sees obstore (Rust) and numcodecs (C);
the picture is time in **Rust IO + C decode + numpy**, with only a thin Python sliver —
*why* we're IO/decode-bound and *why* free-threading has no GIL-held work to accelerate.
Run it on the regular env (py-spy is in `--extra bench`) at one steady-state concurrency:

```bash
# once; py-spy --native needs ptrace
sudo sysctl -w kernel.yama.ptrace_scope=0
uv run python -m bench.probe_decode --url s3://$BUCKET/era5_fat_g16.zarr \
  --max-inflight 64 --max-chunks 256 --repeats 3 --no-decode-sweep --no-raw \
  --profile bench/results/profile_fat_g16.svg
```

### Memory by engine (the G5 rebuild)

`probe_memory` runs **each engine in its own subprocess** and samples peak RSS over the
whole **process tree** (so the 32 DataLoader workers of `workers`/`xbatcher` are counted
— the suite's `peak_rss_mb` saw only the main process). It also runs **two epochs** and
reports **TTFB cold (ep0, worker-spawn cost) and warm (ep1)** plus warm MB/s. Read-once
(no `--cache-dir`), so RSS is the anon working set, apples to apples. Prewarm is automatic
(stable run-over-run). Two runs, each a *different* memory mechanism:

**GRIB end (c1) — the fan-out.** The baselines pay the per-worker interpreter floor 32×;
insitu is one process. This is where cold-start TTFB also wins biggest.

```bash
uv run python -m bench.probe_memory --url s3://$BUCKET/era5_c1.zarr --storage s3 \
  --engines insitu,workers,xbatcher --sample-chunk 1 \
  --num-workers 32 --batch-size 32 --max-batches 64 | tee bench/results/g5_memory_c1.log
```

**Fat chunk (c16) — insitu wins *both* memory and throughput.** The baselines re-decode
the 16-sample chunk per sample across 32 workers and pay the interpreter floor 32× → still
~20 GB; insitu reads each chunk once with bounded residency (`2 × 16 × 16.6 MB ≈ 0.5 GB`,
default `block_chunks` is fine) → ~1 GB. Unlike c1, at c16 insitu **also wins throughput**
(story 1: ~11×), so this is the clean "wins on both axes" point.

```bash
uv run python -m bench.probe_memory --url s3://$BUCKET/era5_c16.zarr --storage s3 \
  --engines insitu,workers,xbatcher --sample-chunk 16 \
  --num-workers 32 --batch-size 32 --max-batches 64 | tee bench/results/g5_memory_c16.log
```

(The genuinely fat `era5_fat`, sc=200, is the most dramatic *memory* contrast — each of 32
workers materializes the full 208 MB field per sample — but the per-sample decode of a
208 MB chunk makes the baselines impractically slow to run; c16 proves the same memory
win and pairs it with a throughput win, fast.)

This folds in **G6 (TTFB)**: insitu's TTFB is clean (~210 ms, flat cold/warm — no worker
pool to spawn) **and** a bounded single-process footprint vs the 33-process fan-out.

> **Reading the columns — two caveats.**
> - **`warmMB/s` is read-once (no insitu cache), deliberately.** Caching here would size
>   the pool to the whole split and balloon insitu's RSS, defeating the memory
>   measurement. So at c1 insitu *loses* throughput (read-once, GRIB end — consistent
>   with story 1); the cache-warm throughput win is **story 3** (4.5×), measured
>   separately. Don't mix them.
> - **Cross-engine TTFB from this probe is confounded** — engines run sequentially over
>   one S3 prefix (cumulative warming) and each subprocess has its own cold TLS pool, so
>   `workers` (2nd) vs `xbatcher` (3rd) cold TTFB isn't a clean spawn-cost comparison, and
>   xbatcher's per-batch xarray cost can make its warm ≥ cold. Use insitu's TTFB from
>   here, but take the **clean cold-start comparison from `examples/wb2_xbatcher.py`**
>   (fresh loader per epoch, isolated). The memory + procs columns are the solid deliverable.

### Cold-start on WeatherBench2 (the Earthmover demo, head-to-head)

The bench engines run synthetic ERA5-shaped data; these two examples run the **public
WeatherBench2 ARCO store** (gs://, anonymous) through the *actual* xbatcher worker stack and
the insitu equivalent — a recognizable, reproducible cold-start comparison. This is the
clean TTFB story the G5 probe's cross-engine column can't give. Needs the `bench` extra
(xbatcher, gcsfs) + torch; drop `--wb2` for a network-free synthetic sanity run.

```bash
# xbatcher worker stack (xbatcher + torch DataLoader): the worker-process model. --compare
# sweeps the worker start methods -- spawn re-imports per worker (slow), forkserver/preload
# amortize it -- and prints the mp-mode TTFB table.
uv run python -m examples.wb2_xbatcher --wb2 --compare --subregion 48,48 --max-batches 100 \
  | tee bench/results/wb2_xbatcher.log

# insitu equivalent: one in-process event loop, num_workers=0 -- no spawn, reads each
# time-chunk once. Add --num-epochs 2 --cache-resident to also show the cross-epoch cache.
uv run python -m examples.wb2_dataloader --wb2 --subregion 48,48 --max-batches 100 \
  | tee bench/results/wb2_dataloader.log
```

The contrast **on the real WeatherBench2 store** (8 workers): xbatcher manages **~40–60
samples/s** at **~1.9–3.3 s** to first batch (`forkserver-preload` lowest TTFB, as
designed), while insitu runs **~2250 samples/s** at **~320 ms** — **~40× the throughput**,
because WB2's fat time-chunks make the per-sample decode brutal for the worker stack and
insitu reads each chunk once. That is the framing — xbatcher is the domain-standard
*batch definition*, but its **engine is worker-process based** (many procs, heavier
memory, slower cold start); insitu keeps the ndim batch semantics with one async loop,
**batteries-included across the chunk spectrum** — its edge grows with samples-per-chunk
and needs enough chunks in flight to saturate IO (it only gives ground in the pathological
few-giant-single-inner-chunk case, which spatial chunking fixes).

### Free-threading readiness panels

**What these show (and don't).** insitubatch's throughput is **GIL-independent**: fetch
(obstore/Rust), decode (numcodecs zstd, C), and scatter/gather (vectorized numpy) all
release the GIL, and scheduling is a single asyncio loop — so there is no GIL-held hot
path for free-threading to speed up. Empirically, decode already parallelizes *under
the GIL* (the `fat_g16` `decode_threads` sweep scales 1→2 even on the GIL build, because
zstd releases it). So these panels are a **no-regression / correctness** check on 3.13t,
not a speedup demo; do not expect (or report) an FT win. The remaining GIL-held slice is
thin per-chunk Python bookkeeping, kept small by the O(chunks)-not-O(samples) rule.

Operationally: free-threading is **3.13t only** — there is no free-threaded 3.12, so
`PYTHON_GIL=0` on the default env is a silent no-op (you get GIL numbers). Use a separate 3.13t env
and **pin the interpreter on `uv run`**, exactly as the README's "Free-threaded
(3.13t)" section (numcodecs re-enables the GIL on import — see the
[numcodecs GIL gate] note — so the GIL must be forced off):

These 3.13t commands need a lock with zarr < 3.4 (see `ops_aws.md` §7b); they have not been
rerun on 3.14t.

```bash
# once: build the FT env on the free-threaded interpreter
uv python install 3.13t
UV_PROJECT_ENVIRONMENT=.venv-ft uv sync --python 3.13t --extra bench
# always assert the GIL is actually off before trusting any FT number
PYTHON_GIL=0 UV_PROJECT_ENVIRONMENT=.venv-ft uv run --python 3.13t \
  python -c "import sys, zarr, numcodecs; assert not sys._is_gil_enabled(); print('GIL-free OK')"
```

`decode_threads` controlled (≤ n_cores) and swept. The env vars must be **inline on
each command** — a `VAR=val …` prefix stashed in a shell variable and run as `$VAR …`
is parsed as a command name, not an assignment (`PYTHON_GIL=0: command not found`):

```bash
# decode_threads panel (this is the sec-1 sweep -- keep it here)
PYTHON_GIL=0 UV_PROJECT_ENVIRONMENT=.venv-ft uv run --python 3.13t \
  python -m bench.probe_decode --url s3://$BUCKET/era5_c1.zarr \
  --decode-threads 1,2,4,8,16,32 --max-inflight 64 --max-chunks 256 --repeats 5 \
  | tee bench/results/ft_decode_threads.log

# max_inflight sweep (decode_threads panel already covered above). No --profile here:
# the native-hot-path flamegraph is the regular-env story-4 artifact, env-agnostic.
PYTHON_GIL=0 UV_PROJECT_ENVIRONMENT=.venv-ft uv run --python 3.13t \
  python -m bench.probe_decode --url s3://$BUCKET/era5_fat_g16.zarr \
  --max-inflight 1,2,4,8,16,32,64,128 --max-chunks 256 --repeats 5 --no-decode-sweep \
  | tee bench/results/ft_inflight.log
```

> The output banner must read a **3.13 free-threaded** interpreter — if it says
> `CPython 3.12.x`, the pin didn't take and you're measuring the GIL. Expect the FT
> numbers to **match** the GIL build (that is the result: GIL-independence), not beat
> it. numcodecs re-enabling the GIL on import only matters for Python-level
> parallelism, which our GIL-releasing hot path doesn't rely on.

### Windowed-sampling overhead (M-W refcount no-regression)

Windowed sampling (a variable read at `anchor + offset`) added a *refcounted* residency
(`pool._pinned: dict[key,int]` + a per-epoch `claimed` flag) in place of the boolean pin
set. That bookkeeping runs **under `pool._cv`** and is **O(chunks), not O(samples)** — so
any added lock-held work is largest where chunk-rate is highest (the **GRIB end, `c1`,
one sample/chunk**) and most exposed under **free-threading**, where there is no GIL
incidentally serialising and `pool._cv` is the only contention point. That is the config
to watch for a regression.

`probe_decode --window N` builds a forecast view-set (anchor input + `N` shifted targets,
`geom.shift(1..N)`) and routes the sec-1 (`decode_threads`) and sec-1b (`max_inflight`)
sweeps through it. `--window 0` is the exact plain-single-variable baseline. MB/s counts
the anchor-input bytes either way, so the machinery's per-anchor overhead shows as a drop
at equal anchor rate. Two reads:

- **No-regression of the baseline.** `--window 0` on `c1` should match the pre-M-W
  numbers (the refcount must not slow plain reads). Compare GIL vs FT — FT must still
  *match* the GIL build (the project's GIL-independence result), not regress.
- **What windowing costs.** `--window 1` (and higher) vs `--window 0`: the offset
  gather + larger per-block read-union + cross-block refcount. Expect a small per-anchor
  drop and a wider `resident=` (windowed working set), **flat across `max_inflight`** —
  the V2 residency-decoupling must survive windowing.

```bash
# GRIB end, max chunk-rate: baseline vs forecast, GIL build
uv run python -m bench.probe_decode --url s3://$BUCKET/era5_c1.zarr \
  --decode-threads 1,2,4,8,16,32 --max-inflight 64 --max-chunks 256 --repeats 5 \
  --window 0 | tee bench/results/window_c1_w0.log
uv run python -m bench.probe_decode --url s3://$BUCKET/era5_c1.zarr \
  --decode-threads 1,2,4,8,16,32 --max-inflight 64 --max-chunks 256 --repeats 5 \
  --window 1 | tee bench/results/window_c1_w1.log

# the lock-serialisation check: same on free-threaded 3.13t (GIL forced off). If the
# refcount serialises, the decode_threads sweep will not scale (or w1 << w0) under FT.
PYTHON_GIL=0 UV_PROJECT_ENVIRONMENT=.venv-ft uv run --python 3.13t \
  python -m bench.probe_decode --url s3://$BUCKET/era5_c1.zarr \
  --decode-threads 1,2,4,8,16,32 --max-inflight 64 --max-chunks 256 --repeats 5 \
  --window 1 | tee bench/results/window_c1_w1_ft.log
```

**Local lock-stress harness (the deliberate microscope).** A *tiny* local store with
**negligible decode** is the right tool to stress the pool's locking, precisely because
it is unrealistic: with ~36 KB blobs at `sample_chunk=1`, fetch+decode is ≈ free, so the
per-chunk Python bookkeeping under `pool._cv` (admit / pin / unpin / `claimed` / gather)
becomes the *dominant* cost — the opposite of a blob-store dataset, where IO+decode bury
it. Build it once and probe `--window 0` (plain) vs `--window 1` (forecast), on the GIL
build and again under free-threading:

```bash
uv run python bench/make_dataset.py --url file:///tmp/probe_c1.zarr \
  --n-samples 512 --inner 96,96 --sample-chunk 1 --variables t2m
# GIL build: baseline vs forecast (median of 9; resident must stay flat across max_inflight)
uv run python -m bench.probe_decode --url file:///tmp/probe_c1.zarr \
  --max-chunks 256 --repeats 9 --no-raw --no-warm --max-inflight 32 --window 0
uv run python -m bench.probe_decode --url file:///tmp/probe_c1.zarr \
  --max-chunks 256 --repeats 9 --no-raw --no-warm --max-inflight 32 --window 1
# free-threaded 3.13t: PYTHON_GIL=0 makes pool._cv the only contention point -- the real
# locking test (the GIL otherwise serializes incidentally and hides _cv contention).
PYTHON_GIL=0 UV_PROJECT_ENVIRONMENT=.venv-ft uv run --python 3.13t \
  python -m bench.probe_decode --url file:///tmp/probe_c1.zarr \
  --max-chunks 256 --repeats 9 --no-raw --no-warm --max-inflight 32 --window 1
```

Baseline reading (recorded for future work; **accepted, not fixed** — correctness was the
M-W PR's bar): vs `main` (boolean pin set) on this store, the refcounted branch's
`--window 0` ran ~**3.5%** slower (`137.5` → `132.6` MB/s, median of 9 over several
interleaved passes; `resident=4` unchanged). It is **not** the per-block read-union setup
(a fast-path there moved nothing) and **not** residency — it is the per-batch offset-aware
`gather` plus per-chunk `dict`/`claimed` ops. On real `c1`-on-S3 (1 MB chunks) decode/IO
dominate and this shrinks toward noise; the lever, if it ever matters there, is a
non-windowed `gather` fast-path (old concatenate when every offset is 0). Compare this
harness's `main`-vs-branch and GIL-vs-FT deltas before touching the lock.

> **Known follow-up (not a regression, a sizing slack).** The residency budget sums
> bytes *per label*; aliased views share one decoded slot, so an `N+1`-view window
> over-allocates the working set ~`(N+1)×`. Safe (conservative, never deadlocks) but
> bigger than needed — summing per *path* would tighten it. Visible as `resident=` higher
> than the non-windowed run at the same `block_chunks`.

### S3 Express One Zone stress (story 4 on a directory bucket)

```bash
# raw-GET ceiling + insitu on Express
uv run python -m bench.probe_decode --s3-express \
  --url s3://$XBUCKET/era5_fat_g16.zarr \
  --max-inflight 64 --concurrency 8,16,32,64 --max-chunks 256 --repeats 5 \
  | tee bench/results/express_ceiling.log
# the GRIB-end suite on Express (vs the same engines on regular S3)
uv run python -m bench --s3-express \
  --url-prefix s3://$XBUCKET/era5 \
  --out bench/results/express_suite.jsonl \
  --engines naive,workers,xbatcher,insitu --chunk-sizes 1 \
  --num-workers 32 --max-batches 64 --repeats 3 --warmup-batches 32
```

---

## Graphs (deliverables)

`bench/plot.py` renders JSONL → interactive Plotly HTML; `--plot` on the runner
renders after a run.

- **G1 — throughput vs sample-chunk size** (lines per engine; local + S3 panels),
  with the `memory` ceiling dashed. Story 1: the async advantage grows as chunks
  shrink toward GRIB, and how close streaming gets to the ceiling.
- **G2 — throughput vs `max_inflight`** at fixed `block_chunks`, per grid density
  (the sawtooth). Story 2.
- **G3 — peak RSS (anon) vs `block_chunks`** while `max_inflight` rises: insitu's
  working set flat (bounded by block + inflight) vs `workers` growing with
  `num_workers × prefetch_factor`. Story 2 memory.
  > **Blocked on a valid measurement (the G5/memory rebuild — do first).** Today
  > `peak_rss_mb` reads `/proc/self/status` of the **single suite process**, so (a) it's
  > a monotonic high-water shared by every engine run in that process (all engines
  > report the same number) and (b) it **excludes the 32 worker child processes** — so
  > `workers`/`xbatcher`, whose whole memory cost is the fan-out, look *lighter* than
  > insitu. The fix: run **each engine config in its own subprocess** (clean per-engine
  > high-water) and sample **peak RSS over the whole process tree** (main + children,
  > e.g. `psutil` polled on a timer, since workers hold chunks transiently). Report
  > total peak + the anon/file split. Until then, **do not cite RSS** in any comparison.
- **G4 — epoch-1 cold vs epoch-2 warm** with a large cache budget. Story 3.
- **G5 — decoded MB/s as % of raw-GET ceiling** per chunk size, S3 vs Express.
  Story 4.
- **G6 — time-to-first-batch**: worker-fork startup vs insitu.

## Rigor (what makes it convincing)

- **Tune the baselines** (`num_workers`, xbatcher batch dims) to their best; report
  the tuning.
- **Cold vs warm** controlled. The runner warms **every** prefix before timing
  (each `_c<spc>.zarr` is its own S3 key prefix with a separate request-rate ramp);
  the probe does one throwaway prewarm burst at the top (`--no-warm` to disable).
  The prewarm primes obstore's TLS pool **and** the per-prefix ramp — not the data
  cache, so read-once/cold-vs-warm comparisons stay honest (the cache test's epoch-0
  becomes S3-warm/pool-cold, isolating decode+pool reuse from the S3 ramp).
- **≥3 repeats** (5 for the noisy probe sweeps), report median + min/max; exclude
  warmup batches (`--warmup-batches`).
- **Provenance** in every row: instance type, region, NIC, vCPU, codec, date.
- **Show where we lose / draw** (fat chunks on local disk; insitu below the baselines
  at the GRIB end `c1`; FT matching — not beating — the GIL build) — honesty earns the
  wins. The FT median swing is oversubscription noise (`decode_threads ≈ cpu+4 > cores`),
  not signal; control `decode_threads ≤ cores` and report p50/p95.

## Phasing

- **Local (free):** validate the whole grid on small data (`uv run python -m bench`
  / `--full`) — correct *shapes* for G1/G2/G3/G6. Absolute async wins won't show
  locally; expected.
- **EC2 / S3:** run the matrix above → the real numbers; G1/G4/G5 come alive.
  Cache runs use a local-NVMe instance, cache dir on the instance store.
- **GPU (M2):** real compute step + GPU-native path; GPU-utilization graphs.

[numcodecs GIL gate]: ../../.claude/projects/-Users-davidstuebe-projects-insitubatch/memory/numcodecs-gil-gate.md
