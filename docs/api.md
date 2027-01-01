# API reference

Everything in `insitubatch.__all__`, grouped by what you would use it for. Import from the
package root (`from insitubatch import InSituDataset, to_torch`), not from submodules.
Importing `insitubatch` never imports torch, JAX or TensorFlow; the adapters do that when called.

## The dataset

::: insitubatch.InSituDataset

::: insitubatch.Batch

## Opening a store

::: insitubatch.obstore_store

::: insitubatch.fsspec_store

::: insitubatch.icechunk_store

::: insitubatch.arraylake_store

::: insitubatch.close_store

::: insitubatch.ensure_local_dir

::: insitubatch.open_geometries

::: insitubatch.ArrayGeometry

## Splitting

::: insitubatch.split_by_chunk

::: insitubatch.SplitManifest

::: insitubatch.SplitName

::: insitubatch.valid_anchor_range

## Transforms

::: insitubatch.applies

::: insitubatch.StandardScaler

::: insitubatch.ChunkTransform

::: insitubatch.BatchTransform

::: insitubatch.DecodedChunk

::: insitubatch.ChunkRead

## Framework adapters

::: insitubatch.to_torch

::: insitubatch.as_torch

::: insitubatch.to_jax

::: insitubatch.to_tf

::: insitubatch.as_tf_dataset

## The report before a pass

[`describe()`](#insitubatch.InSituDataset.describe) returns a `DatasetReport`, and
[`print_summary()`](#insitubatch.InSituDataset.print_summary) prints it.

::: insitubatch.DatasetReport

::: insitubatch.summary.VariableReport

::: insitubatch.summary.ConfigReport

::: insitubatch.summary.MemoryReport

::: insitubatch.summary.Note

## The report after a pass

`ds.last_pass` is a `PassStats`. [Tuning](tuning.md#which-stage-is-actually-the-bottleneck)
explains how to read it.

::: insitubatch.PassStats

::: insitubatch.bottleneck

::: insitubatch.StageTimes

::: insitubatch.Depths

::: insitubatch.runtime.format_pass

## Shuffling

`InSituDataset` calls these for you. Use them to inspect or score an order.

::: insitubatch.shuffle_quality

::: insitubatch.DrawOrder

::: insitubatch.block_shuffled_order

::: insitubatch.sequential_order

::: insitubatch.chunk_permutation

## Engine internals

What `InSituDataset` is built from, for driving the engine directly.

::: insitubatch.Scheduler

::: insitubatch.SchedulerConfig

::: insitubatch.ChunkPool

::: insitubatch.StoredChunkRead

::: insitubatch.build_stored_chunk_reads

## Bug reports

::: insitubatch.print_debug_info

::: insitubatch.debug_info
