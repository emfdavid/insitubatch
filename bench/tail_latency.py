"""What a wider shuffle window buys when a few reads are slow.

    uv run python -m bench.tail_latency

Two stores with the same mean read time. In one every read takes that long; in the other 90%
take half of it and 10% take 5.5 times it. The same pass runs over both, at each window width.

A batch may draw from any chunk in its window, so the whole window has to land before the next
one can be used up. One slow read therefore idles the others, and a wider window gives them
something else to do. With no variation there is nothing to ride out, and width does nothing.

The data behind the slow-truck figure in ``docs/how-it-works.md``. It measures time, so it is
run by hand and not in CI.
"""

from __future__ import annotations

import argparse
import asyncio
import random
import statistics
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import zarr
from zarr.storage import WrapperStore

from insitubatch import InSituDataset, obstore_store, open_geometries, split_by_chunk

CHUNKS, SAMPLES, TILES = 32, 16, 16  # 32 chunks of 16 samples, each stored as 16 objects
FIELD = (64, 64)
IN_FLIGHT = 32
WIDTHS = (2, 4, 8)


class SlowStore(WrapperStore[Any]):
    """Delays each data read by ``mean`` seconds on average, evenly or with a long tail."""

    def __init__(self, store: Any, mean: float, tailed: bool, seed: int) -> None:
        super().__init__(store)
        self._mean, self._tailed, self._rng = mean, tailed, random.Random(seed)

    async def get(self, key: str, prototype: Any, byte_range: Any = None) -> Any:
        if not key.endswith(("zarr.json", ".zarray", ".zattrs", ".zgroup", ".zmetadata")):
            scale = (0.5 if self._rng.random() < 0.9 else 5.5) if self._tailed else 1.0
            await asyncio.sleep(self._mean * scale)
        return await self._store.get(key, prototype, byte_range)


def build(root: Path) -> str:
    side = int(TILES**0.5)
    array = zarr.create_array(
        str(root / "s.zarr"),
        name="x",
        shape=(CHUNKS * SAMPLES, *FIELD),
        chunks=(SAMPLES, FIELD[0] // side, FIELD[1] // side),
        dtype="f4",
        compressors=None,
    )
    array[:] = np.random.default_rng(0).random(array.shape, dtype="f4")
    return f"file://{root / 's.zarr'}"


def one_pass(url: str, mean: float, tailed: bool, width: int, seed: int) -> tuple[float, float]:
    """Samples per second, and the mean number of reads in flight."""
    store = SlowStore(obstore_store(url), mean, tailed, seed)
    geoms = open_geometries(store)
    manifest = split_by_chunk(geoms["x"], fractions=(1.0, 0.0, 0.0))
    ds = InSituDataset(
        store,
        manifest,
        geometries=geoms,
        batch_size=32,
        block_chunks=width,
        max_inflight=IN_FLIGHT,
    )
    started = time.perf_counter()
    n = sum(len(batch) for batch in ds.train)
    wall = time.perf_counter() - started
    assert ds.last_pass is not None
    times = ds.last_pass.times
    ds.close()
    return n / wall, times.fetch_wait_s / times.fetch_busy_s


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--mean-ms", type=float, default=100.0)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        url = build(Path(tmp))
        got: dict[tuple[bool, int], list[tuple[float, float]]] = {}
        for repeat in range(args.repeats):  # interleaved, so drift hits every case alike
            for tailed in (False, True):
                for width in WIDTHS:
                    result = one_pass(url, args.mean_ms / 1e3, tailed, width, repeat)
                    got.setdefault((tailed, width), []).append(result)
    print(f"mean read {args.mean_ms:.0f} ms, max_inflight={IN_FLIGHT}, median of {args.repeats}")
    print(f"{'reads':8} {'block_chunks':>12} {'samples/s':>10} {'in flight':>10} {'vs 2':>7}")
    for tailed in (False, True):
        base = statistics.median(rate for rate, _ in got[tailed, WIDTHS[0]])
        for width in WIDTHS:
            rate = statistics.median(r for r, _ in got[tailed, width])
            inflight = statistics.median(f for _, f in got[tailed, width])
            name = "tailed" if tailed else "steady"
            print(f"{name:8} {width:>12} {rate:>10.0f} {inflight:>10.1f} {rate / base:>6.2f}x")


if __name__ == "__main__":
    main()
