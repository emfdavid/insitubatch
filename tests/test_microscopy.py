"""OME-NGFF segmentation example: per-variable-chunked, over-Z sampling + the model learns.

One fixture builds a small synthetic cell stack whose two variables are chunked *differently*
along the Z (sample) axis -- ``raw`` one plane deep, ``mask`` many planes deep. The tests
assert the engine co-batches them off one sample grid with no reshard, and that the torch
model beats the Otsu (global-threshold) baseline it can only beat by reading spatial context.
"""

from __future__ import annotations

import numpy as np
import pytest
import zarr

from examples.microscopy.data import (
    IDR_MASK,
    IDR_RAW,
    SAMPLE_AXIS,
    _idr_store,
    inputs_and_targets,
    iou,
    make_cells_store,
    otsu_foreground,
    segmentation_dataset,
)
from insitubatch import obstore_store, open_geometries

MASK_CHUNK = 12


@pytest.fixture
def cells_store(tmp_path) -> str:
    """A small two-channel cell stack (fast: shallow, small planes)."""
    url = f"file://{tmp_path}/cells.zarr"
    make_cells_store(url, n_planes=48, size=48, mask_chunk=MASK_CHUNK, seed=0)
    return url


def test_dataset_is_per_variable_chunked_over_z(cells_store) -> None:
    geoms = open_geometries(
        obstore_store(cells_store), variables=[IDR_RAW, IDR_MASK], sample_axis=SAMPLE_AXIS
    )
    # Same Z (sample) length, different chunking along it -- the per-variable-chunking case.
    assert geoms[IDR_RAW].n_samples == geoms[IDR_MASK].n_samples == 48
    assert geoms[IDR_RAW].sample_chunk_size == 1
    assert geoms[IDR_MASK].sample_chunk_size == MASK_CHUNK

    ds = segmentation_dataset(obstore_store(cells_store), batch_size=8, shuffle=False)
    ds.set_epoch(0)
    batch = next(iter(ds.train))

    assert set(batch.arrays) == {"raw", "mask"}
    assert batch.arrays["raw"].shape[1:] == (1, 2, 48, 48)  # (T=1, C=2, Y, X) carried whole
    assert batch.arrays["mask"].shape[1:] == (1, 1, 48, 48)
    x, target = inputs_and_targets(batch)
    assert x.shape[1] == 2  # two input channels (T squeezed)
    assert target.shape[1] == 1
    assert set(target.ravel().tolist()) <= {0.0, 1.0}  # binarized foreground


def test_otsu_baseline_is_beatable(cells_store) -> None:
    # The synthetic haze defeats a global threshold, so Otsu leaves real headroom to beat.
    ds = segmentation_dataset(obstore_store(cells_store), batch_size=8, shuffle=False)
    ds.set_epoch(0)
    batch = next(iter(ds.train))
    _x, target = inputs_and_targets(batch)
    assert iou(otsu_foreground(batch), target) < 0.9


def test_torch_beats_otsu(cells_store) -> None:
    pytest.importorskip("torch")
    from examples.microscopy.train_torch import train

    model_iou, otsu_iou = train(segmentation_dataset(obstore_store(cells_store)), epochs=12)
    assert model_iou > otsu_iou


@pytest.mark.remote
def test_idr_store_streams_the_real_image() -> None:
    """The ``--source idr`` path reads the live public IDR image, and a batch matches zarr."""
    store = _idr_store()
    geoms = open_geometries(store, variables=[IDR_RAW, IDR_MASK], sample_axis=SAMPLE_AXIS)
    assert geoms[IDR_RAW].n_samples == geoms[IDR_MASK].n_samples == 236
    assert geoms[IDR_RAW].sample_chunk_size == 1
    assert geoms[IDR_MASK].sample_chunk_size == 30

    ds = segmentation_dataset(store, sample_range=(0, 30), batch_size=4, shuffle=False)
    batch = next(iter(ds.all))
    z = batch.sample_indices
    group = zarr.open_group(store=store, mode="r")
    np.testing.assert_array_equal(batch.arrays["raw"], np.moveaxis(group[IDR_RAW][:, :, z], 2, 0))
    np.testing.assert_array_equal(batch.arrays["mask"], np.moveaxis(group[IDR_MASK][:, :, z], 2, 0))


@pytest.mark.parametrize("n_planes", [2, 5])
def test_a_stack_too_shallow_to_score_is_refused_at_setup(tmp_path, n_planes) -> None:
    """Below six one-plane chunks the 0.1 val fraction rounds to none, and the run would only
    find out in ``evaluate``, after training. Refused at setup instead, naming 6: the boundary
    measured by draining val on stores of 2-12 planes, not one this code worked out itself."""
    url = f"file://{tmp_path}/shallow.zarr"
    make_cells_store(url, n_planes=n_planes, size=16, mask_chunk=4, seed=0)

    with pytest.raises(ValueError, match="the val split has nothing to draw") as exc:
        segmentation_dataset(obstore_store(url), batch_size=4)
    assert "Use at least 6 samples" in str(exc.value)
    assert "--n-planes" in str(exc.value), "the refusal names the knob to turn"


def test_the_depth_the_refusal_names_actually_works(tmp_path) -> None:
    """The control: a stack at the named depth drains a non-empty val split."""
    url = f"file://{tmp_path}/six.zarr"
    make_cells_store(url, n_planes=6, size=16, mask_chunk=4, seed=0)
    ds = segmentation_dataset(obstore_store(url), batch_size=4, shuffle=False)
    try:
        ds.set_epoch(0)
        assert sum(int(b.arrays["raw"].shape[0]) for b in ds.val) > 0
    finally:
        ds.close()


def test_a_narrow_sample_range_is_refused_and_a_workable_one_is_honoured(tmp_path) -> None:
    """The real image is deep enough; it is ``--sample-range`` that a reader narrows too far."""
    url = f"file://{tmp_path}/deep.zarr"
    make_cells_store(url, n_planes=20, size=16, mask_chunk=4, seed=0)
    store = obstore_store(url)
    with pytest.raises(ValueError, match=r"at least 6 samples, \[10, 16\)"):
        segmentation_dataset(store, batch_size=4, sample_range=(10, 13))
    ds = segmentation_dataset(store, batch_size=4, sample_range=(10, 16), shuffle=False)
    try:
        ds.set_epoch(0)
        assert {int(i) for b in ds.all for i in b.sample_indices} == set(range(10, 16))
    finally:
        ds.close()
