"""Metric correctness, including the degenerate cases a real run will hit."""

from __future__ import annotations

import numpy as np
import pytest

from visual_anomaly.eval.metrics import (
    classification_at_threshold,
    image_auroc,
    image_average_precision,
    macro_average,
    pixel_auroc,
)

pytestmark = pytest.mark.unit


def test_perfect_ranking_scores_one():
    labels = np.array([0, 0, 1, 1])
    scores = np.array([0.1, 0.2, 0.8, 0.9])
    assert image_auroc(labels, scores) == 1.0
    assert image_average_precision(labels, scores) == 1.0


def test_inverted_ranking_scores_zero():
    labels = np.array([0, 0, 1, 1])
    scores = np.array([0.9, 0.8, 0.2, 0.1])
    assert image_auroc(labels, scores) == 0.0


def test_single_class_returns_none_rather_than_raising():
    """A category whose test split has no normals must degrade, not crash the run."""
    assert image_auroc(np.array([1, 1, 1]), np.array([0.1, 0.5, 0.9])) is None
    assert image_average_precision(np.array([0, 0]), np.array([0.1, 0.5])) is None
    assert pixel_auroc(np.zeros((2, 4, 4)), np.random.rand(2, 4, 4)) is None


def test_pixel_auroc_rewards_maps_that_light_up_on_the_mask():
    masks = np.zeros((2, 8, 8), dtype=np.uint8)
    masks[:, 2:5, 2:5] = 1
    maps = np.random.default_rng(0).uniform(0.0, 0.1, size=(2, 8, 8))
    maps[:, 2:5, 2:5] += 1.0
    assert pixel_auroc(masks, maps) == 1.0


def test_pixel_auroc_rejects_shape_mismatch():
    with pytest.raises(ValueError, match="shape mismatch"):
        pixel_auroc(np.zeros((2, 4, 4)), np.zeros((2, 8, 8)))


def test_classification_counts_are_exact():
    labels = np.array([0, 0, 1, 1, 1])
    scores = np.array([0.1, 0.9, 0.9, 0.9, 0.1])
    result = classification_at_threshold(labels, scores, threshold=0.5)

    assert result["true_positives"] == 2
    assert result["false_positives"] == 1
    assert result["false_negatives"] == 1
    assert result["true_negatives"] == 1
    assert result["precision"] == pytest.approx(2 / 3)
    assert result["recall"] == pytest.approx(2 / 3)
    assert result["f1"] == pytest.approx(2 / 3)
    assert result["accuracy"] == pytest.approx(3 / 5)


def test_threshold_is_strictly_greater_than():
    """Must match PadimModel.is_anomalous, which uses `>` not `>=`."""
    result = classification_at_threshold(np.array([1]), np.array([0.5]), threshold=0.5)
    assert result["true_positives"] == 0


def test_no_predictions_gives_zero_precision_not_nan():
    result = classification_at_threshold(np.array([0, 1]), np.array([0.1, 0.2]), threshold=10.0)
    assert result["precision"] == 0.0
    assert result["f1"] == 0.0


def test_macro_average_skips_missing_values():
    rows = [{"a": 1.0}, {"a": None}, {"a": 3.0}]
    assert macro_average(rows, "a") == pytest.approx(2.0)
    assert macro_average([{"a": None}], "a") is None
    assert macro_average([], "a") is None
