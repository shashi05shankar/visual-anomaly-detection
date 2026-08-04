"""Preprocessing: shapes, normalisation, and image/mask geometry agreement."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from visual_anomaly.config import DEFAULT_CONFIG
from visual_anomaly.data.dataset import load_test_split
from visual_anomaly.data.transforms import (
    build_image_transform,
    load_image,
    load_mask,
    to_display_array,
)

pytestmark = pytest.mark.unit


def test_transform_produces_expected_shape(synthetic_root: Path, synthetic_category: str):
    records = load_test_split(synthetic_root, synthetic_category)
    tensor = build_image_transform()(load_image(records[0].path))
    assert tensor.shape == (3, DEFAULT_CONFIG.crop_size, DEFAULT_CONFIG.crop_size)
    assert tensor.dtype == torch.float32


def test_transform_actually_normalises(synthetic_root: Path, synthetic_category: str):
    """A [0,1] tensor would sit inside [0,1]; a normalised one must not."""
    records = load_test_split(synthetic_root, synthetic_category)
    tensor = build_image_transform()(load_image(records[0].path))
    assert tensor.min() < 0.0
    assert tensor.abs().max() > 1.0


def test_greyscale_images_become_three_channel(tmp_path: Path):
    from PIL import Image

    path = tmp_path / "gray.png"
    Image.fromarray(np.full((64, 64), 128, dtype=np.uint8), mode="L").save(path)
    assert load_image(path).mode == "RGB"


def test_mask_matches_image_geometry(synthetic_root: Path, synthetic_category: str):
    """The heatmap is compared against the mask pixel-for-pixel, so these must agree."""
    anomalies = [r for r in load_test_split(synthetic_root, synthetic_category) if r.is_anomalous]
    record = anomalies[0]

    image = build_image_transform()(load_image(record.path))
    mask = load_mask(record.mask_path)

    assert mask.shape == image.shape[1:]
    assert mask.dtype == np.uint8


def test_mask_is_binary_and_non_empty(synthetic_root: Path, synthetic_category: str):
    anomalies = [r for r in load_test_split(synthetic_root, synthetic_category) if r.is_anomalous]
    mask = load_mask(anomalies[0].mask_path)
    assert set(np.unique(mask)).issubset({0, 1})
    assert mask.sum() > 0


def test_missing_mask_is_all_zero():
    mask = load_mask(None)
    assert mask.shape == (DEFAULT_CONFIG.crop_size, DEFAULT_CONFIG.crop_size)
    assert mask.sum() == 0


def test_display_array_round_trips(synthetic_root: Path, synthetic_category: str):
    """Denormalising must recover something close to the original pixels."""
    records = load_test_split(synthetic_root, synthetic_category)
    original = np.asarray(
        load_image(records[0].path).resize((DEFAULT_CONFIG.crop_size, DEFAULT_CONFIG.crop_size))
    )
    tensor = build_image_transform()(load_image(records[0].path))
    recovered = to_display_array(tensor)

    assert recovered.shape == (DEFAULT_CONFIG.crop_size, DEFAULT_CONFIG.crop_size, 3)
    assert recovered.dtype == np.uint8
    # Resampling differs, so compare means rather than exact pixels.
    assert abs(float(recovered.mean()) - float(original.mean())) < 5.0
