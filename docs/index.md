# insitubatch

**Train in place on n-dimensional cloud tensors.**

`insitubatch` is a data loader for PyTorch, JAX and TensorFlow. It turns an existing Zarr archive
into a shuffled stream of training batches, split into train, validation and test, without copying
or rewriting the archive. It builds on the async cloud IO in obstore, zarr v3 and Icechunk.

It reads each stored chunk once and takes every sample it needs from it, in one process. In
[our benchmarks](benchmarks.md) it kept pace with a tuned pool of worker processes on a much smaller
memory footprint, and did less work than the pool where a chunk holds many samples. Where a chunk
holds one sample there is nothing to share, and the pool was faster on a single pass.

**[How it works](how-it-works.md)** follows one batch from the store to your training step, in
pictures. Then:

- [WeatherBench2 walkthrough](walkthrough.md): a complete run on public data.
- [Tuning](tuning.md): choose settings for your store and machine, and find out what is slow.
- [API reference](api.md): every public name.
- [Architecture](architecture.md): the details, including
  [what is and isn't supported](architecture.md#use-case-support).

## Cross-domain examples

Five runnable showcases, each a *different* geometry on a real public store — and each with
an offline synthetic mode so it runs with no network or credentials. Details and commands:
[Examples](examples.md).

| | Domain & store | The geometry it exercises |
|---|---|---|
| **advection** | WeatherBench2 ERA5 (`gs://`, anonymous) | Input at *t*, target at *t+24 h* as offset views of one array — then the *same* CNN trained in **torch, JAX and TF** |
| **microscopy** | IDR OME-NGFF `(T,C,Z,Y,X)` on `s3://idr` | Samples a **middle** axis (`Z`); raw image and label mask chunked 1 vs 30 planes deep, co-batched |
| **hubble** | Hubble WFC3/IR frames on MAST's `s3://stpubdata` | **FITS, not zarr** — virtual byte-range references, streamed and trained in place |
| **sdss** | SDSS DR17 spectra, or the [public reference stores](sdss-dataset.md) | One archive, **two chunk layouts** by byte arithmetic alone: 64 spectra per chunk, or one per chunk at archive scale |
| **wb2 pair** | WeatherBench2 ERA5 | The same task on insitu and on an xbatcher worker stack, for the cold-start trade-off |

## Shape of the API

`InSituDataset` yields numpy `Batch` objects. Torch, JAX and TensorFlow are optional adapters, and
importing `insitubatch` imports none of them.

```python
from insitubatch import (
    InSituDataset,
    as_tf_dataset,
    as_torch,
    obstore_store,
    open_geometries,
    split_by_chunk,
    to_jax,
)
from torch.utils.data import DataLoader

# The engine reads a zarr Store; obstore_store builds one for file://, s3://, gs://.
# (fsspec_store for GCS Rapid/requester-pays; arraylake_store for Icechunk sessions.)
store = obstore_store("file:///data/era5.zarr")  # or "s3://bucket/era5.zarr"
geoms = open_geometries(store)           # {var: ArrayGeometry} from zarr metadata
manifest = split_by_chunk(geoms["t2m"], fractions=(0.8, 0.1, 0.1))

ds = InSituDataset(store, manifest, batch_size=32, block_chunks=16)

for epoch in range(n_epochs):
    ds.set_epoch(epoch)
    for batch in ds.train:               # numpy Batch: {var: np.ndarray} + sample_indices
        ...
    for batch in ds.val:                 # deterministic; shares the pool with train
        ...

# Framework handoff (DLPack, zero-copy on CPU for torch/JAX; TF copies once):
loader = DataLoader(as_torch(ds.train), batch_size=None, num_workers=0)  # torch
jbatch = to_jax(next(iter(ds.train)))                                    # JAX:   {var: jax.Array}
tfds = as_tf_dataset(ds.val)                                             # TF:    tf.data.Dataset
```

[`examples/wb2_dataloader.py`](https://github.com/emfdavid/insitubatch/blob/main/examples/wb2_dataloader.py)
is a runnable version that needs no network:

```bash
uv run python -m examples.wb2_dataloader
```

## Install

```bash
pip install "insitubatch[torch]"
```

Swap `torch` for `jax`, `jax-cuda` or `tf`, and install only one of them per environment. The
[README](https://github.com/emfdavid/insitubatch#install) lists the other extras, and
[Contributing](contributing.md) covers a development setup.

## Status

**Beta.** The documented scope is complete and has been run on S3, GCS and an L4 GPU. Breaking
changes are still possible before 1.0.
[DESIGN.md](https://github.com/emfdavid/insitubatch/blob/main/DESIGN.md#status) tracks what is built
and what is planned. Contributions are welcome: see [Contributing](contributing.md).
