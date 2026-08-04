"""Per-category evaluation and aggregation."""

from __future__ import annotations

import pytest

from visual_anomaly.eval.evaluate import aggregate, category_group, evaluate_category
from visual_anomaly.models.baseline import fit_baseline
from visual_anomaly.models.padim import fit

pytestmark = pytest.mark.unit


@pytest.fixture(scope="module")
def row(synthetic_embeddings, small_config):
    train = synthetic_embeddings["train"]
    model = fit(train[:18], small_config)
    model.calibrate(train[18:])
    baseline = fit_baseline(train[:18], small_config)
    baseline.calibrate(train[18:])
    return evaluate_category(
        "widget",
        model,
        synthetic_embeddings["test"],
        synthetic_embeddings["test_records"],
        small_config,
        baseline,
    )


def test_category_group_classification():
    assert category_group("carpet") == "texture"
    assert category_group("bottle") == "object"
    assert category_group("widget") == "unknown"


def test_row_contains_every_reported_metric(row):
    for key in (
        "image_auroc",
        "image_ap",
        "pixel_auroc",
        "precision",
        "recall",
        "f1",
        "threshold",
        "baseline_image_auroc",
        "n_fit_images",
        "n_calib_images",
        "n_test_images",
    ):
        assert key in row, f"missing {key}"


def test_row_reports_perfect_detection_on_the_synthetic_case(row):
    assert row["image_auroc"] == 1.0
    assert row["recall"] == 1.0
    assert row["n_test_images"] == 12


def test_pixel_auroc_is_computed_when_masks_exist(row):
    assert row["pixel_auroc"] is not None
    assert row["pixel_auroc"] > 0.9
    assert 0.0 < row["defect_pixel_fraction"] < 1.0


def test_calibration_count_is_recorded(row):
    """The README needs this to be honest about thinly-calibrated categories."""
    assert row["n_fit_images"] == 18
    assert row["n_calib_images"] == 6


def test_baseline_gain_is_reported(row):
    assert "auroc_gain_over_baseline" in row
    assert row["auroc_gain_over_baseline"] == pytest.approx(
        row["image_auroc"] - row["baseline_image_auroc"]
    )


def test_evaluate_without_baseline_omits_its_keys(synthetic_embeddings, small_config):
    train = synthetic_embeddings["train"]
    model = fit(train[:18], small_config)
    model.calibrate(train[18:])
    plain = evaluate_category(
        "widget",
        model,
        synthetic_embeddings["test"],
        synthetic_embeddings["test_records"],
        small_config,
    )
    assert "baseline_image_auroc" not in plain


def test_aggregate_macro_averages_and_grouping():
    rows = [
        {"category": "carpet", "group": "texture", "image_auroc": 0.8, "pixel_auroc": 0.9},
        {"category": "bottle", "group": "object", "image_auroc": 1.0, "pixel_auroc": 0.95},
        {"category": "screw", "group": "object", "image_auroc": 0.6, "pixel_auroc": None},
    ]
    summary = aggregate(rows)

    assert summary["n_categories"] == 3
    assert summary["macro_image_auroc"] == pytest.approx(0.8)
    assert summary["texture_macro_image_auroc"] == pytest.approx(0.8)
    assert summary["object_macro_image_auroc"] == pytest.approx(0.8)
    assert summary["object_n_categories"] == 2
    # screw has no pixel AUROC; the object macro must average the one value present.
    assert summary["object_macro_pixel_auroc"] == pytest.approx(0.95)
    assert summary["worst_category"] == "screw"
    assert summary["best_category"] == "bottle"


def test_aggregate_survives_empty_input():
    assert aggregate([])["n_categories"] == 0
