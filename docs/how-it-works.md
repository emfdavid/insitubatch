# How it works

Training from a cloud archive is a logistics problem. The data is in a warehouse you can't
rearrange. Your model is a customer who wants mixed orders, delivered continuously, and the
expensive thing is letting that customer wait.

This page follows one batch from the store to the training step. It explains why the loader
works in whole chunks, what each setting limits, and how to tell which part is holding you up.

| In the warehouse | In insitubatch |
|---|---|
| A warehouse you can't rearrange | the Zarr store |
| A pallet, packed with many items | a **chunk**, holding many samples |
| An item | a **sample**: one timestep, image plane or spectrum |
| The day's route | the **read plan** |
| Trucks on the road | reads in flight, `max_inflight` |
| The floor where pallets are opened | the **chunk pool**, `cache_budget_bytes` |
| A packed order | a **batch** |
| The customer | your training step |

## How fast does it have to be?

Start with the customer. The loader has to deliver

```
samples per second your model can take  ×  bytes per sample
```

and anything beyond that buys nothing. One full-resolution global field (721 × 1440, `float32`)
is 4.2 MB. A model that takes 100 of those a second needs about 415 MB/s, which is within reach
of one machine reading from a bucket in its own region. A model that takes 10 a second needs 42.

Time your training step on a batch already in memory to get the first number. In
[our GPU runs](benchmarks.md#keeping-the-accelerator-fed-stall-vs-the-compute-ceiling), three of
the four workloads ran at 94–98% of the speed they reached with all the data in memory. The fourth,
with the smallest fields and so the least work per byte, ran at 88%.

## Move pallets, not items

You can't fetch one sample from the middle of a compressed chunk. You fetch the chunk, decode it,
and take the sample out. So what matters is how many times you make that trip.

<figure class="fig" markdown="0">
--8<-- "docs/figures/hiw_trips.svg"
<figcaption>The same batch of eight samples, fetched two ways. Each box is a chunk of four samples, and the coloured rows are the ones this batch uses.</figcaption>
</figure>

A loader that asks for one sample at a time, and shares nothing between requests, hauls the whole
pallet for every item. The waste is the number of samples in a chunk: with 16 fields per chunk, it
reads and decodes 66 MB to deliver each 4 MB field.

insitubatch works out which chunks a batch needs, fetches each one once, and by default keeps it
until every sample in it has been used. The fatter the chunks, the more this saves. With one sample per chunk
it saves nothing.

Parallel worker processes are the usual way to go faster, but each has its own memory, so each
makes its own trips to the same pallets. insitubatch runs its reads on one event loop in one
process, where a chunk fetched for one sample is there for all of them.
[Architecture](architecture.md#classic-worker-based-loader) compares the two designs in detail.

## Plan the route before sending a truck

No data is read until the whole epoch is planned. The plan is a list of chunks in the order they
will be fetched, and a list of which samples go in which batch.

<figure class="fig" markdown="0">
--8<-- "docs/figures/hiw_route.svg"
<figcaption>Shuffling the chunks and then the samples inside a window gives mixed batches without extra reads. Numbers are chunk ids.</figcaption>
</figure>

**Splits are made of whole chunks.** By default they are also contiguous, so neighbouring
timesteps, which look alike, don't end up on both sides of the train/validation line.

**The shuffle has two steps.** The order of the chunks is shuffled every epoch. Then the samples in
each window of `block_chunks` chunks are shuffled together, and batches are drawn from the result.

This isn't a perfect global shuffle: two samples rarely share a batch unless their chunks share
a window. What you give up is small at the default of 16 chunks. `shuffle_quality` scores how far
apart consecutive samples were in the store, where 1 is a global shuffle. By `block_chunks`:

| samples per chunk | 1 | 2 | 4 | 8 | **16** | 32 |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1.00 | 1.00 | 1.00 | 0.97 | **1.00** | 1.00 |
| 8 | 0.13 | 0.55 | 0.79 | 0.92 | **0.97** | 0.98 |
| 16 | 0.06 | 0.56 | 0.75 | 0.89 | **0.95** | 0.98 |
| 200 | 0.01 | 0.51 | 0.74 | 0.88 | **0.94** | 0.98 |

*One epoch over 512 chunks, `seed=0`.*

The score levels off while the memory keeps growing in step with the window. It measures how well
the order is mixed, not whether any two samples *could* meet. If your loss compares the samples in a
batch with each other, as contrastive losses do, that second question matters more.

## Three limits, three different questions

Once trucks are moving, three things can run out: trucks, floor space, and room for finished orders.
Each has its own limit, so you can raise one without paying for the others.

<figure class="fig" markdown="0">
--8<-- "docs/figures/hiw_limits.svg"
<figcaption>Each stage has its own limit. When one fills up, the stage before it waits, so memory stays bounded however large the store is.</figcaption>
</figure>

- **`max_inflight`: how many reads at once?** More reads hide the delay of each one. Past the point
  where the network or the decoder is full, more reads only use more memory.
- **`cache_budget_bytes`: how many decoded chunks fit on the floor?** By default, just enough for
  the current window and the next. Give it more, and chunks stay after they are used, so the next
  epoch can skip the trip. The floor and the cache are the same place.
- **`prefetch_depth`: how many finished batches wait for the customer?** They cover a short delay
  while your training step is busy.

A fourth limit needs no setting. A chunk needs a **permit** before it is fetched, and gives it back
when the last batch that uses it is done. The loader works out how many permits a pass needs. That stops
the trucks from filling the floor with pallets nobody has ordered yet. It also means that with one
sample per chunk, and each chunk a single object, at most `2 × block_chunks` reads run at once.

## Unpack, then pick

A chunk that arrives is decoded on a pool of threads. Decompression releases Python's global lock,
so the threads really do run in parallel. Any `chunk_transforms` run here too, once per chunk, which
makes this the cheap place for scaling or unit conversion.

Then batches are picked from the chunks on the floor. This step is called **gather**. It
copies in runs along the last axis of each stored chunk, so chunks
that are wide on that axis assemble faster than narrow ones. `ds.describe()` tells you the run length
before you read anything.

## One slow truck

Object stores are usually quick and occasionally slow. That matters more than the average suggests,
because a window can't be finished until all its chunks have arrived.

<figure class="fig" markdown="0">
--8<-- "docs/figures/hiw_slow.svg"
<figcaption>An illustration with six reads at a time. One read takes seven times as long as the rest. Dashed space is a lane with nothing to do.</figcaption>
</figure>

The loader may read one window ahead, and then it has to stop. A wider window gives the other reads
something to do in the meantime. Here is the same pass measured over two stores with the same average
delay, 100 ms:

| | `block_chunks` | samples/s | reads in flight, of 32 |
|---|---:|---:|---:|
| Every read takes 100 ms | 2 | 306 | 31.6 |
| | 8 | 305 | 31.6 |
| 9 in 10 take 50 ms, 1 in 10 takes 550 ms | 2 | 109 | 11.8 |
| | 8 | 237 | 25.6 |

*Simulated delays on a local store: 32 chunks of 16 samples, 16 stored objects each, median of 5.
Run it with `python -m bench.tail_latency`.*

With steady reads, the wider window does nothing. With a few slow ones, it more than doubles the
throughput. So `block_chunks` can be a speed setting as well as a shuffle setting, but only if slow
reads are your problem. If the processor is already busy decoding, a wider window just holds more
memory.

## Why is the customer waiting?

When the loader falls behind, your training step always sees the same thing: no batch is ready. But
there are several possible reasons, and a fix for one does nothing for another. What tells them apart
is where the work is stuck.

<figure class="fig" markdown="0">
--8<-- "docs/figures/hiw_waiting.svg"
<figcaption>Five pictures of the same warehouse. The outlined stage is where things are stuck, and the word on the right is what the loader calls it. In the first, the customer is the slow one, which is what you want.</figcaption>
</figure>

You don't have to work this out from counters. After a pass, the loader tells you:

```python
from insitubatch import bottleneck

for batch in ds.train:
    train_step(batch)

stage, advice = bottleneck(ds.last_pass)
print(stage, "--", advice)
```

| answer | what to do |
|---|---|
| `consumer` | Nothing. The loader keeps up, and your model sets the pace. |
| `store` | Raise `max_inflight`. Check that the bucket is in your region. If a few reads are slow, widen `block_chunks`. |
| `decode` | Check that your `chunk_transforms` are vectorized. If decode threads sat idle, raise `max_inflight`. Otherwise you need more cores. |
| `gather` | Check the run length in `ds.describe()`, and the cost of any `batch_transforms`. |
| `residency` | Raise `cache_budget_bytes`, or lower `block_chunks`. |

It answers `unknown` when no single stage stands out. [Tuning](tuning.md) covers each of these in
full.

## What this design costs

Working in whole chunks has a price, and it is worth knowing before you start.

| You give up | Because | It matters when |
|---|---|---|
| A perfect global shuffle | batches come from a window of chunks | the samples in a batch are compared with each other |
| Cheap small crops | the whole field is read, then cropped | you want small patches of very large fields |
| Any savings at one sample per chunk | there is nothing to share | your store is laid out like GRIB, one field per object |
| Slow Python in the pipeline | there are no worker processes to hide it in | a transform loops over elements instead of using arrays |

If your data fits in memory, load it and skip all of this. If you will train on the same samples
hundreds of times, rewriting the archive in the order you read it may pay for itself. insitubatch is
for what lies between: too big to load, not yours to rewrite, or read a different way each month.

## Where next

- [Tuning](tuning.md): choose values for your store and machine.
- [WeatherBench2 walkthrough](walkthrough.md): a complete run on public data.
- [Architecture](architecture.md): threads, the event loop, caching and windowed sampling.

*The stage-by-stage approach of this page owes a lot to Weston Pace's
[Data Loading for AI/ML](https://www.lancedb.com/blog/data-loading-guide), which covers the same
problem for tables, where each row can be fetched on its own.*
