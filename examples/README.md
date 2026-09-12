# insitubatch examples

Runnable examples (not shipped in the wheel). Run from the repo root, e.g.
`python -m examples.advection.train_torch`.

The InSituDataset is a general purpose, batteries included, tool for batching zarr compatible
data into the python ML ecosystem. Most examples are forecasting focused because there are large
public zarr datasets available and the time shifting on insitu data is an added challenge that
shows the generalization; [`microscopy/`](#microscopy--ome-ngff-cell-segmentation-over-z) is one
of three cross-domain examples — a different geometry (sample over Z, two variables chunked
differently) on a real bio-imaging store — alongside
[`hubble/`](#hubble--denoising-real-telescope-frames-from-fits-no-reshard) (FITS telescope
frames) and [`sdss/`](#sdss--reconstructing-sdss-spectra-streamed-in-place-no-reshard) (SDSS
spectra), to show the engine is not weather-specific.

## advection/ — a 24-hour forecast, one dataset, three frameworks

The M-W showcase: **multi-variable, windowed, train-in-place** sampling driving a real
forecast — and the framework-neutral payoff. One [`InSituDataset`](advection/data.py)
reads three fields at time *t* (temperature `t2m` and the 10 m wind `u10`, `v10`) and the
target `t2m` 24 h later (`g.shift(horizon)`) — input and target are **offset views of the
same in-place array**, the inputs are arrays gathered at the **same anchor**, and *nothing
is resharded*. The same numpy `Batch` then trains the **same tiny CNN** in three frameworks
via the zero-copy DLPack adapters — the files differ only in framework calls:
```bash
uv sync --extra bench --extra torch               # PyTorch   (torch.nn)
uv run python -m examples.advection.train_torch   #

uv sync --extra bench --extra jax                 # JAX       (flax + optax)
uv run python -m examples.advection.train_jax     #

uv sync --extra bench --extra tf                  # TensorFlow (Keras)
uv run python -m examples.advection.train_tf      #
```

Each prints the 24-hour forecast skill on held-out data — the model (which *reads the wind*
to predict the advection) vs the persistence baseline. All three share one CLI
([`data.py`](advection/data.py)); the files differ only in framework calls.

Make sure only one ML toolkit is installed at a time when running the models. Having multiple
present in the uv venv can cause segfaults.

### Data sources (`--source`)

| `--source` | store | extra | notes |
| --- | --- | --- | --- |
| `synthetic` *(default)* | a fast offline **advected field** written to a temp zarr | — | beats persistence by construction; `--n-steps` sets the trajectory length |
| `wb2` | public **WeatherBench2** ERA5, `gs://` (anonymous) | `--extra bench` (gcsfs) | the *same code* on real cloud data, no reshard |
| `arraylake` | the same ERA5 as an **Arraylake/Icechunk** repo | `--extra arraylake` | needs `al auth login` / `ARRAYLAKE_TOKEN`; `--repo` / `--group` select it |

On real ERA5 the claim is "same pipeline, real data", **not** SOTA skill — 24 h persistence
of temperature is a strong baseline.

### Flags

- `--device cpu|cuda` — where the **training loop** moves each batch. The dataset stays
  numpy (placement is the loop's job, not the loader's); torch does an explicit `.to(device)`,
  JAX/TF auto-place on the accelerator and `--device cpu` forces/hides it.
- `--sample-range START,STOP` — a **finite training window** on the time axis, so you can
  subset a multi-decade real store (e.g. `0,2920` ≈ 2 years at 6-hourly).
- `--cache-dir DIR` — spill the decoded-chunk cache to fast local disk (NVMe) for
  **cross-epoch reuse** over a high-latency network.
- `--max-inflight N` — throttle read-ahead depth (lower ⇒ lower cold time-to-first-batch
  when the network is the bottleneck).
- `--epochs`, `--batch-size`, `--repo`, `--group`, `--url` round out the CLI (`--help`).

Running the examples on a GPU box against real ERA5 (G6 + NVMe, the Deep Learning Base AMI,
CUDA torch via `--torch-backend`, Arraylake auth) is documented in
[`bench/ops_aws.md`](../bench/ops_aws.md) §10.

**The pattern to take away:** point insitu at an existing cloud zarr, declare your inputs
and a shifted target as `(label, path, offset)` views, and train in your framework — the
windowing (`Batch.offsets`, `Batch.stack`, `Batch.read_indices`) and the no-reshard,
chunk-once IO are the engine's job.

## microscopy/ — OME-NGFF cell segmentation over Z

The cross-domain showcase: **the same engine, a different geometry.** Where advection samples
the *outer* time axis and windows it, [`microscopy/`](microscopy/data.py) samples a *middle*
axis — one Z-plane of an OME-NGFF `(T,C,Z,Y,X)` confocal stack (`sample_axis=2`) — and gathers
two co-registered variables at each anchor: the 2-channel `raw` image (chunked **one plane
deep** on Z) and its `mask` label (chunked **30 planes deep**, tiled in Y/X). Different physical
chunking, different channel count, one sample grid, **no reshard** — the arbitrary-sample-axis +
per-variable-chunking unlock, on a real store.

```bash
uv sync --extra torch
uv run python -m examples.microscopy.train_torch                    # synthetic cells (offline)
uv run python -m examples.microscopy.train_torch --source idr       # the real IDR image (streamed)
```

The task is per-plane **foreground segmentation**, and the baseline is a global intensity
threshold (**Otsu**) — the segmentation analog of persistence. Otsu reads each pixel's intensity
alone, so a smooth autofluorescence *haze* gradient defeats it (a bright-background pixel
outshines a dim cell elsewhere; no single threshold separates them). A tiny CNN that reads the
neighborhood — sharp cells vs low-frequency haze — beats it: on the synthetic store by
construction, on the real IDR image the claim is "same pipeline, real data, no reshard" (not
SOTA Dice — the label is expert instance annotation and the model is four conv layers). Each run
prints the held-out foreground IoU, model vs Otsu.

### Data sources (`--source`)

| `--source` | store | notes |
| --- | --- | --- |
| `synthetic` *(default)* | offline **cell stack** written to a temp zarr | Gaussian cells + a haze gradient noise Otsu can't beat; `--n-planes` / `--size` / `--mask-chunk` size it |
| `idr` | the public **IDR** OME-NGFF image `s3://idr/...` (EMBL-EBI) | streamed anonymously; `--sample-range` subsets the 236-plane stack |

Only `train_torch.py` ships here — framework-neutrality is the advection example's job; this
example's job is to prove the *geometry* generalizes.

## dynamical/ — downscaling on a deep-chunked archive (1440 samples per chunk)

The **deep-chunk** showcase: the geometry where decode-once is worth the most.
[`dynamical/`](dynamical/data.py) reads surface solar irradiance from
[dynamical.org](https://dynamical.org)'s public NOAA GFS analysis — an Icechunk repository whose
stored chunk holds **1440 consecutive hourly fields**. One fetch and one decode serve every one
of them; a per-sample `__getitem__` would re-read the same object 1440 times.

```bash
uv sync --extra torch
uv run python -m examples.dynamical.train_torch                     # synthetic irradiance (offline)
uv sync --extra torch --extra icechunk
uv run python -m examples.dynamical.train_torch --source gfs        # the real GFS archive (streamed)
```

The task is **spatial downscaling** over a European window: the field is block-averaged to a
coarse grid and the model must put the fine structure back. The baseline is **bilinear
upsampling** — everything the coarse field gives you for free — and it doubles as a data
fingerprint, since its RMSE depends only on the data the loader handed over. On the synthetic
store the sub-grid structure is a deterministic function of the smooth field, so a CNN beats
bilinear by construction; on the real archive the claim is "same pipeline, real data, no
reshard", not SOTA downscaling. Each run prints held-out RMSE in W/m², model vs bilinear.

**The example is single-variable by necessity, and that is the lesson.** A stored chunk here is
878.9 MiB and assembles to **6.87 GiB resident**; the residency floor is two blocks of them, so
each variable costs ~13.7 GiB however small the batch. A *shrinking* `chunk_transform` does not
help — the pool holds the source tiles until the fill completes, so the charge is the larger of
the two and peak goes up. `--print-summary` reports all of it before a byte moves, which is the
only reason the archive is approachable at all; `--source gfs` estimates **19.78 GiB** of peak on
the defaults, so check before you commit a box to it.

### Data sources (`--source`)

| `--source` | store | notes |
| --- | --- | --- |
| `synthetic` *(default)* | offline **irradiance archive** written to a temp zarr | a clear-sky diurnal cycle under an advecting cloud field, shaped like the real one: deep sample chunks, a tiled field, and a tile grid that does not divide it; `--n-steps` / `--nlat` / `--nlon` / `--sample-chunk` size it |
| `gfs` | dynamical.org's **NOAA GFS analysis** Icechunk repo on `s3://dynamical-noaa-gfs` | streamed anonymously (needs `--extra icechunk`); `--sample-range` defaults to 4 chunks = 5760 hourly analyses. **~20 GiB of RAM** |

`dynamical_catalog.get_store("noaa-gfs-analysis")` returns the same zarr Store if you would
rather address the archive by catalog id than by URL — the engine reads either. Note that the
catalog's `*-virtual` datasets carry GRIB2 byte references and need the `gribberish` codec, which
this example does not pull in.

Only `train_torch.py` ships here — framework-neutrality is the advection example's job.

## hubble/ — denoising real telescope frames from FITS (no reshard)

The **archival-format** showcase: the data never was zarr. [`hubble/`](hubble/data.py) indexes
real Hubble WFC3/IR frames of **M16 (the Eagle Nebula)** on MAST's public AWS bucket
(`s3://stpubdata`, anonymous) as **virtual references** — [VirtualiZarr](https://github.com/zarr-developers/VirtualiZarr)
parses each `_flt.fits` header (`kerchunk.fits`) and commits byte-range references to a local
Icechunk repo. No pixels are copied or resharded; the store is a few kB pointing at the original
FITS objects. insitubatch then streams the frames straight from S3, `sample_axis=0` making each
frame one sample. The build-time index libraries (`virtualizarr`/`kerchunk`/`astropy`) are needed
*only* to build the store — the training hot path is `icechunk` + numpy, never kerchunk.

```bash
uv sync --extra torch
uv run python -m examples.hubble.train_torch                      # offline synthetic frames (default)

# real Hubble frames on S3 -- indexes them into a virtual-reference store first (needs the
# `astronomy` build-time stack), then streams and trains:
uv sync --extra torch --extra astronomy
uv run python -m examples.hubble.train_torch --source hubble --build
```

The task is per-frame **Gaussian-noise removal** (a deliberately didactic stand-in — the point is
training on the real archive, not a SOTA denoiser), and the baseline is a **median filter** (the
no-training reference). Two chunk stages run vectorized on the decode pool — a robust
per-frame normalization (`clean_normalize`) then a block-mean `Coarsen` (1014→253, keeping the CPU
demo light while still reading whole frames) — and the per-sample noise lives in the `AddNoise`
batch stage, per the transform-cost contract. A short run beats the baseline (real ≈26.4 vs ≈24.7 dB
PSNR; synthetic sharp-star frames similar). Because a FITS image is one chunk, this is the
*streaming-in-place* value (no reshard over a giant archive), not the many-samples-per-chunk
decode-amortization of the chunked-zarr examples. `--source synthetic` (the default) needs no
network or FITS stack — it also backs the drift test in `tests/test_hubble.py`.

> Note: MAST's *anonymous* bucket throttles (HTTP 503) under heavy concurrent read-ahead, so
> `max_inflight` is capped low by default; an authenticated/retrying path on AWS would raise it.

## sdss/ — reconstructing SDSS spectra streamed in place (no reshard)

The **decode-amortization** companion to Hubble, and an [astroML](https://github.com/astroML/astroML)
mirror. astroML's spectral-PCA workflow (`fetch_sdss_corrected_spectra` → `compute_sdss_pca`) first
downloads the raw archive and resamples every spectrum onto a common grid into one `spec4000.npz`
file — the exact download-and-reshard step insitubatch argues against. [`sdss/`](sdss/data.py)
instead indexes a real **`spPlate`** frame on `data.sdss.org` (over HTTPS) as virtual references:
one plate holds all ~640 fibers on a *common* log-wavelength grid as a single `(fiber, wave)` image,
which [`_rechunk_fibers`](sdss/data.py) splits along the fiber axis into contiguous virtual chunks
by **pure byte arithmetic** — no pixels moved. `sample_axis=0` makes each fiber one sample, and
because a chunk is many fibers this lands in the **O(chunks) decode-amortization** regime (contrast
Hubble's one image per chunk).

```bash
uv sync --extra torch
uv run python -m examples.sdss.train_torch                       # offline synthetic spectra (default)

# the PRE-BUILT public reference stores -- no build, no credentials, no FITS stack:
uv sync --extra torch --extra astronomy
uv run python -m examples.sdss.train_torch --source published                     # 6 plates, 1 fiber/chunk
uv run python -m examples.sdss.train_torch --source published --published 1plate  # 1 plate, 64 fibers/chunk

# or index the archive yourself (needs the `astronomy` build-time stack):
uv run python -m examples.sdss.train_torch --source sdss --build             # 1 plate
uv run python -m examples.sdss.train_torch --source sdss --build --plates 8  # 8 plates, aligned
```

`build_store` is the scan-once half; `--source published` is use-many. The same Icechunk repos
are published read-anonymous in `gs://insitubatch-bench-insitubatch/astronomy/`
([README](https://storage.googleapis.com/insitubatch-bench-insitubatch/astronomy/README.md)) —
[`open_published`](sdss/data.py) opens one in a dozen lines of `icechunk`, and the `6plate-mirror`
default resolves its pixels from our FITS mirror in the same bucket rather than from
`data.sdss.org`.

One plate (~640 spectra, ~10 MB) fits in memory, so `--plates` scales the real story. The two
modes trade off along the FITS byte layout, and **both move no pixels — only the chunk manifest is
rewritten:** a **single** plate is re-chunked along the fiber axis at full wave width (many fibers
per chunk — the *decode-amortization* regime); **several** plates are cropped to their shared
log-wavelength window and folded into one flat fiber axis (one fiber per chunk — the *streaming*
regime). The crop is exact — every SDSS plate uses the same `dloglam` and their `COEFF0` start
wavelengths differ by whole bins, so the windows align onto one grid with no resampling — which is
the only no-reshard way to concatenate the ragged-width plates. That is the corpus-scale path: the
full archive is thousands of plates (tens of GB) you would otherwise download and reshard.

The task mirrors astroML's **spectral reconstruction**: recover the clean spectrum through a
low-dimensional bottleneck. The baseline is **PCA** at the same latent dim — the optimal *linear*
reconstruction; a small **1-D convolutional autoencoder**, trained by SGD over the streamed
mini-batches, beats it because galaxy spectra are translation-structured (varying redshift shifts
the lines, which a fixed-dim linear basis reconstructs poorly). A per-fiber robust normalization
(`normalize`) runs vectorized on the decode pool; the per-sample reconstruction noise lives in the
`Corrupt` batch stage, per the transform-cost contract. `--source synthetic` (the default) needs no
network or FITS stack — redshift-shifted synthetic spectra on which the conv AE clearly beats PCA —
and backs the drift test in `tests/test_sdss.py`. The real run is a *same-pipeline, real-archive*
demonstration (one plate = ~640 spectra); the synthetic default carries the beats-PCA claim.

> Multi-plate is one-fiber-per-chunk by construction: cropping to the common window breaks the
> multi-fiber contiguity the single-plate mode relies on, so decode-amortization and corpus scale
> are mutually exclusive here — an honest boundary of the FITS byte layout. SDSS spectra also ship
> as FITS **binary tables** (structured big-endian dtypes); `tests/test_fits_bintable.py` validates
> that path end-to-end through insitubatch. It needs the fixes released in
> [VirtualiZarr 2.7.2](https://github.com/zarr-developers/VirtualiZarr/releases/tag/v2.7.2)
> ([#1037](https://github.com/zarr-developers/VirtualiZarr/pull/1037),
> [#1047](https://github.com/zarr-developers/VirtualiZarr/pull/1047),
> [#1048](https://github.com/zarr-developers/VirtualiZarr/pull/1048)) and
> [zarr 3.3](https://github.com/zarr-developers/zarr-python/pull/4142), which the `astronomy`
> extra floors.

## The WeatherBench2 cold-start pair (with xbatcher)

The same task two ways — complementary engines for the same ndim-batch problem — so you
can see the cold-start trade-off and pick what fits your workload:

- [`wb2_dataloader.py`](wb2_dataloader.py) — the insitu single-event-loop loader.
  `--backend fsspec` (needs `--extra gcsfs`) reads the same store through `fsspec_store`
  (gcsfs) instead of obstore — the A/B for GCS Rapid/zonal + Requester-Pays.
- [`wb2_xbatcher.py`](wb2_xbatcher.py) — the xbatcher + torch `DataLoader` worker stack
  (xbatcher defines the batches, the `DataLoader` runs them), the pattern from Earthmover's
  `dataloader-demo`, with a focus on cold-start latency and how `forkserver-preload` cuts it
  (useful whichever loader you ship).

## Transforms

- [`transforms.py`](transforms.py) — the two user transform stages side by side on a tiny
  offline store: a Kelvin→Celsius `chunk_transform` (per chunk, one variable, cached) and a
  cross-variable windspeed `batch_transform` (needs the assembled batch, uncached). The
  clearest illustration of *why there are two*; see docs/architecture.md "Transforms" for
  the placement model. Runs with no network: `uv run python -m examples.transforms`.

## Normalization

- [`fit_scaler.py`](fit_scaler.py) — fit a `StandardScaler` over the loader with sklearn
  `partial_fit` (warms the cache), the recommended pattern vs caching scaled chunks.
