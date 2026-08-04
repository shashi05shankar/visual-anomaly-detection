"""Heatmap rendering."""

from __future__ import annotations

import numpy as np
import pytest

from visual_anomaly.viz import colormap, normalize_map, overlay_heatmap, side_by_side

pytestmark = pytest.mark.unit


def test_colormap_shape_and_range():
    colors = colormap(np.linspace(0, 1, 32))
    assert colors.shape == (32, 3)
    assert colors.dtype == np.uint8


def test_colormap_is_monotone_in_red():
    """Hotter must look hotter -- a non-monotone red channel would mislead."""
    colors = colormap(np.linspace(0.4, 0.9, 16))
    assert colors[-1, 0] > colors[0, 0]


def test_colormap_clips_out_of_range_input():
    assert np.array_equal(colormap(np.array([-5.0])), colormap(np.array([0.0])))
    assert np.array_equal(colormap(np.array([5.0])), colormap(np.array([1.0])))


def test_normalisation_puts_the_threshold_at_a_half():
    values = np.array([[0.0, 5.0, 10.0, 20.0]])
    normalized = normalize_map(values, threshold=5.0)
    assert normalized[0, 1] == pytest.approx(0.5)
    assert normalized[0, 3] == pytest.approx(1.0)


def test_normalisation_is_absolute_not_per_image():
    """A clean image must not be rescaled until its noise looks like a defect."""
    calm = normalize_map(np.full((4, 4), 0.2), threshold=5.0)
    assert calm.max() < 0.1


def test_normalisation_falls_back_when_uncalibrated():
    values = np.array([[1.0, 3.0]])
    normalized = normalize_map(values, threshold=float("nan"))
    assert normalized.min() == 0.0
    assert normalized.max() == 1.0
    assert np.all(normalize_map(np.ones((2, 2)), threshold=float("nan")) == 0.0)


def test_overlay_shape_and_dtype():
    image = np.full((16, 16, 3), 120, dtype=np.uint8)
    anomaly_map = np.zeros((16, 16))
    anomaly_map[4:8, 4:8] = 10.0
    result = overlay_heatmap(image, anomaly_map, threshold=5.0)

    assert result.shape == image.shape
    assert result.dtype == np.uint8


def test_overlay_leaves_calm_regions_close_to_the_original():
    image = np.full((16, 16, 3), 120, dtype=np.uint8)
    anomaly_map = np.zeros((16, 16))
    anomaly_map[4:8, 4:8] = 10.0
    result = overlay_heatmap(image, anomaly_map, threshold=5.0, outline=False)

    assert np.abs(result[0, 0].astype(int) - 120).max() <= 2
    assert np.abs(result[6, 6].astype(int) - 120).max() > 20


def test_overlay_rejects_mismatched_shapes():
    with pytest.raises(ValueError, match="disagree"):
        overlay_heatmap(np.zeros((8, 8, 3), np.uint8), np.zeros((4, 4)), threshold=1.0)


def test_outline_marks_the_threshold_boundary():
    image = np.zeros((16, 16, 3), dtype=np.uint8)
    anomaly_map = np.zeros((16, 16))
    anomaly_map[4:8, 4:8] = 10.0

    without = overlay_heatmap(image, anomaly_map, threshold=5.0, outline=False)
    with_outline = overlay_heatmap(image, anomaly_map, threshold=5.0, outline=True)
    assert (with_outline == 255).sum() > (without == 255).sum()


def test_side_by_side_concatenates_with_a_gutter():
    left = np.zeros((8, 5, 3), dtype=np.uint8)
    right = np.zeros((8, 7, 3), dtype=np.uint8)
    joined = side_by_side(left, right, gap=3)
    assert joined.shape == (8, 5 + 3 + 7, 3)


def test_side_by_side_rejects_height_mismatch():
    with pytest.raises(ValueError, match="height"):
        side_by_side(np.zeros((8, 4, 3), np.uint8), np.zeros((9, 4, 3), np.uint8))
