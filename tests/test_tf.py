"""TensorFlow handoff: frameworks.to_tf + as_tf_dataset. Skips if tensorflow is absent.

TF has no base class to inherit -- :func:`insitubatch.frameworks.as_tf_dataset` adapts
the stream via ``tf.data.Dataset.from_generator``; :func:`to_tf` is the per-batch path
(a copy -- TF's experimental DLPack mishandles buffer ownership; torch/JAX stay zero-copy).
"""

from __future__ import annotations

import numpy as np
import pytest

tf = pytest.importorskip("tensorflow")

from insitubatch import obstore_store, open_geometries, split_by_chunk  # noqa: E402
from insitubatch.frameworks import as_tf_dataset, to_tf  # noqa: E402
from insitubatch.source import InSituDataset  # noqa: E402


def _ds(write_zarr):
    url, srcs = write_zarr(n=40, spc=8)
    geom = open_geometries(obstore_store(url))["t2m"]
    manifest = split_by_chunk(geom, fractions=(1.0, 0.0, 0.0))
    ds = InSituDataset(obstore_store(url), manifest, shuffle=False, batch_size=8, block_chunks=2)
    ds.set_epoch(0)
    return ds, srcs


def test_to_tf_roundtrip(write_zarr) -> None:
    ds, srcs = _ds(write_zarr)
    seen = []
    for batch in ds.train:
        tensors = to_tf(batch)
        assert isinstance(tensors["t2m"], tf.Tensor)
        seen.append(tensors["t2m"].numpy())
    np.testing.assert_array_equal(np.concatenate(seen, axis=0), srcs["t2m"])


def test_as_tf_dataset_roundtrip(write_zarr) -> None:
    ds, srcs = _ds(write_zarr)
    tfds = as_tf_dataset(ds.train, prefetch=2)
    seen = [b["t2m"].numpy() for b in tfds]
    np.testing.assert_array_equal(np.concatenate(seen, axis=0), srcs["t2m"])


# -- the declared shape is the delivered one, whatever a batch_transform does (#55) --


def _transformed(write_zarr, edit, *, fractions=(1.0, 0.0, 0.0)):
    """A dataset whose batch_transform is ``edit(arrays)``, mutating the batch's dict."""

    def transform(batch):
        edit(batch.arrays)
        return batch

    url, _ = write_zarr(n=40, spc=8, inner=(6, 6), variables=("t2m", "u10"))
    store = obstore_store(url)
    geoms = open_geometries(store)
    manifest = split_by_chunk(geoms["t2m"], fractions=fractions)
    return InSituDataset(
        store,
        manifest,
        geometries=geoms,
        shuffle=False,
        batch_size=12,  # the last batch is short
        block_chunks=2,
        batch_transforms=[transform],
    )


@pytest.mark.parametrize(
    "edit",
    [
        pytest.param(lambda a: a.update(t2m=a["t2m"][:, 1:4, 2:5]), id="crop"),
        pytest.param(lambda a: a.update(t2m=a["t2m"].mean(axis=(1, 2))), id="drop-axes"),
        pytest.param(lambda a: a.update(wind=a["t2m"] - a["u10"]), id="add-variable"),
        pytest.param(lambda a: a.pop("u10"), id="drop-variable"),
        pytest.param(lambda a: a.update(t2m=a["t2m"].astype("f2")), id="float16"),
        pytest.param(lambda a: a.update(t2m=a["t2m"].astype("f8") / 3), id="float64"),
        # Not representable in the stored float32, so a cast back would show in the values.
        pytest.param(
            lambda a: a.update(t2m=np.full_like(a["t2m"], 2**25 + 1, dtype="i8")), id="int64"
        ),
    ],
)
def test_as_tf_dataset_delivers_what_the_batch_transform_made(write_zarr, edit) -> None:
    ds = _transformed(write_zarr, edit)
    tfds = as_tf_dataset(ds.train)
    got = [{k: v.numpy() for k, v in b.items()} for b in tfds]
    want = [b.arrays for b in ds.train]
    assert [len(next(iter(b.values()))) for b in got] == [12, 12, 12, 4]
    for g, w in zip(got, want, strict=True):
        assert g.keys() == w.keys()
        for name in w:
            assert g[name].dtype == w[name].dtype
            np.testing.assert_array_equal(g[name], w[name])
    # Static inner shapes, which is what Keras builds a model from.
    for name, spec in tfds.element_spec.items():
        assert spec.shape.as_list() == [None, *want[0][name].shape[1:]]


@pytest.mark.parametrize(
    ("change", "says"),
    [
        (lambda a: a.update(t2m=a["t2m"][:, :3]), "t2m"),
        (lambda a: a.update(t2m=a["t2m"].astype("f8")), "float64"),
        (lambda a: a.pop("u10"), "u10"),
    ],
    ids=["shape", "dtype", "names"],
)
def test_a_batch_that_stops_matching_says_so(write_zarr, change, says) -> None:
    """tf.data fixes the spec up front, and casts a dtype that differs from it silently."""
    calls = []

    def edit(arrays):
        calls.append(1)
        if len(calls) > 2:  # the one the shape is read from, then the epoch's first
            change(arrays)

    tfds = as_tf_dataset(_transformed(write_zarr, edit).train)
    with pytest.raises(tf.errors.InvalidArgumentError, match="batch_transform") as err:
        list(tfds)
    assert says in str(err.value) and "to_tf" in str(err.value)


def test_nothing_is_read_early_without_a_batch_transform(write_zarr) -> None:
    ds, _ = _ds(write_zarr)
    as_tf_dataset(ds.train)
    assert ds.last_pass is None


def test_the_shape_costs_one_batch_and_its_chunks_serve_the_next_pass(write_zarr) -> None:
    """Exactly one: a seeded random crop must not depend on how far ahead the loader ran."""
    seen = []
    ds = _transformed(write_zarr, lambda a: seen.append(a["t2m"].copy()))
    tfds = as_tf_dataset(ds.train)
    assert len(seen) == 1
    assert ds.cache_misses == 2 * 2  # two variables, and the two chunks twelve rows reach into
    list(tfds)
    assert (ds.cache_hits, ds.cache_misses) == (2 * 2, 2 * 3)


def test_the_shape_is_read_from_the_view_it_wraps(write_zarr) -> None:
    seen = []
    ds = _transformed(write_zarr, lambda a: seen.append(a["t2m"].copy()), fractions=(0.6, 0.4, 0.0))
    as_tf_dataset(ds.val)
    np.testing.assert_array_equal(seen[0], next(iter(ds.val)).arrays["t2m"])


def test_an_empty_split_is_an_empty_tf_dataset(write_zarr) -> None:
    ds = _transformed(write_zarr, lambda a: a.pop("u10"))
    assert list(as_tf_dataset(ds.val)) == []
