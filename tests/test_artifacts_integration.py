"""Validate the real artifact bundle produced by the Kaggle fitting run.

Everything here skips when `artifacts/` is empty, so the suite stays green before the
run. Once artifacts exist these are the tests that matter most: they check that the
235 MB bundle sitting on disk is internally consistent, loadable by the serving config,
and that `metrics.json` -- the file every README number is copied from -- actually
describes the models shipped alongside it.

The unit suite proves the *method* works. This proves the *delivered artifacts* work.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from visual_anomaly.api.service import AnomalyService
from visual_anomaly.config import DEFAULT_CONFIG, MVTEC_CATEGORIES, Paths
from visual_anomaly.models.padim import COMPAT_FIELDS, PadimModel

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def fitted_categories(artifacts_dir: Path) -> list[str]:
    return sorted(d.name for d in artifacts_dir.iterdir() if (d / "model.npz").is_file())


# -- bundle completeness -------------------------------------------------------


def test_every_mvtec_category_was_fitted(fitted_categories):
    missing = [c for c in MVTEC_CATEGORIES if c not in fitted_categories]
    assert not missing, f"no model.npz for: {', '.join(missing)}"


def test_each_category_has_a_baseline_too(artifacts_dir: Path, fitted_categories):
    for category in fitted_categories:
        assert (artifacts_dir / category / "baseline.npz").is_file(), category


def test_manifest_matches_the_serving_config(artifacts_dir: Path):
    """A manifest that disagrees with the running config means the scores are lies."""
    manifest = json.loads((artifacts_dir / "manifest.json").read_text(encoding="utf-8"))
    stored = manifest["config"]
    current = DEFAULT_CONFIG.to_dict()

    for field in COMPAT_FIELDS:
        expected = current[field]
        actual = tuple(stored[field]) if isinstance(expected, tuple) else stored[field]
        assert actual == expected, f"{field}: artifact {actual!r} vs config {expected!r}"


def test_fitting_actually_used_a_gpu(artifacts_dir: Path):
    """Not correctness, but it catches a CPU fallback that would mean a truncated run."""
    manifest = json.loads((artifacts_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["device"].startswith("cuda"), manifest["device"]


# -- every model loads and is well formed --------------------------------------


def test_every_model_loads_under_the_serving_config(artifacts_dir: Path, fitted_categories):
    """The hand-off contract, applied to all 15: load must not raise."""
    for category in fitted_categories:
        model = PadimModel.load(artifacts_dir / category / "model.npz", DEFAULT_CONFIG)
        assert model.n_positions == DEFAULT_CONFIG.n_positions()
        assert model.n_components == DEFAULT_CONFIG.n_components
        assert model.grid_size == DEFAULT_CONFIG.grid_size()


def test_every_threshold_is_usable(artifacts_dir: Path, fitted_categories):
    for category in fitted_categories:
        model = PadimModel.load(artifacts_dir / category / "model.npz", DEFAULT_CONFIG)
        assert np.isfinite(model.threshold), category
        assert model.threshold > 0, category
        assert model.n_fit_images > 0, category
        assert model.n_calib_images > 0, category


def test_covariances_are_positive_definite(artifacts_dir: Path, fitted_categories):
    """A zero on a Cholesky diagonal means a singular covariance and infinite scores."""
    for category in fitted_categories:
        model = PadimModel.load(artifacts_dir / category / "model.npz", DEFAULT_CONFIG)
        diagonals = np.diagonal(model.chol, axis1=1, axis2=2)
        assert np.all(np.isfinite(model.chol)), category
        assert diagonals.min() > 0, f"{category}: min chol diagonal {diagonals.min()}"


def test_calibration_split_is_about_ten_percent(artifacts_dir: Path, fitted_categories):
    for category in fitted_categories:
        model = PadimModel.load(artifacts_dir / category / "model.npz", DEFAULT_CONFIG)
        total = model.n_fit_images + model.n_calib_images
        fraction = model.n_calib_images / total
        assert 0.05 <= fraction <= 0.15, f"{category}: {fraction:.3f}"


# -- metrics.json describes the shipped models ---------------------------------


def test_metrics_cover_every_fitted_category(real_metrics, fitted_categories):
    reported = {row["category"] for row in real_metrics["per_category"]}
    assert reported == set(fitted_categories)


def test_metrics_thresholds_match_the_saved_models(artifacts_dir: Path, real_metrics):
    """If these drift, the README quotes numbers the shipped model cannot reproduce."""
    for row in real_metrics["per_category"]:
        model = PadimModel.load(artifacts_dir / row["category"] / "model.npz", DEFAULT_CONFIG)
        assert model.threshold == pytest.approx(row["threshold"]), row["category"]
        assert model.n_fit_images == row["n_fit_images"], row["category"]
        assert model.n_calib_images == row["n_calib_images"], row["category"]


def test_reported_metrics_are_in_range(real_metrics):
    for row in real_metrics["per_category"]:
        for key in ("image_auroc", "image_ap", "pixel_auroc", "precision", "recall", "f1"):
            value = row.get(key)
            assert value is None or 0.0 <= value <= 1.0, f"{row['category']}.{key}={value}"


def test_summary_macro_average_recomputes_from_the_rows(real_metrics):
    """Guards against a stale summary written before the last category finished."""
    rows = real_metrics["per_category"]
    for key in ("image_auroc", "pixel_auroc"):
        values = [r[key] for r in rows if r.get(key) is not None]
        assert real_metrics["summary"][f"macro_{key}"] == pytest.approx(float(np.mean(values)))


def test_run_was_not_truncated(real_metrics):
    """metrics.json is rewritten per category, so a partial run looks valid otherwise."""
    assert real_metrics["summary"]["n_categories"] == len(MVTEC_CATEGORIES)


def test_padim_beats_the_global_baseline(real_metrics):
    """The headline claim of the README, asserted rather than asserted-in-prose."""
    summary = real_metrics["summary"]
    assert summary["macro_image_auroc"] > summary["macro_baseline_image_auroc"]


def test_sample_overlays_exist_for_every_category(artifacts_dir: Path, fitted_categories):
    samples = list((artifacts_dir / "samples").glob("*.png"))
    assert samples
    covered = {path.name.split("_")[0] for path in samples}
    # metal_nut splits on the underscore; check the prefix match instead.
    for category in fitted_categories:
        assert any(path.name.startswith(category) for path in samples), category
    assert covered


# -- end to end through the service --------------------------------------------


def test_service_serves_every_category_from_the_real_artifacts(artifacts_dir: Path):
    """CPU-only inference against the real bundle, which is how this actually ships."""
    from PIL import Image

    service = AnomalyService(paths=Paths(artifacts_dir=artifacts_dir), config=DEFAULT_CONFIG)
    try:
        categories = service.available_categories()
        assert len(categories) == len(MVTEC_CATEGORIES)

        rng = np.random.default_rng(0)
        image = Image.fromarray(rng.integers(0, 255, (256, 256, 3), dtype=np.uint8))

        for category in categories:
            result = service.predict(image, category, include_heatmap=False)
            assert np.isfinite(result["anomaly_score"]), category
            assert result["anomaly_score"] > 0, category
            assert isinstance(result["is_anomalous"], bool)
    finally:
        service.close()


def test_noise_is_flagged_as_anomalous(artifacts_dir: Path):
    """Uniform random noise is not a valid industrial part; it must clear the threshold.

    A weak sanity check by design -- it only proves the scorer responds to gross
    out-of-distribution input. The AUROC in metrics.json is the real evidence.
    """
    from PIL import Image

    service = AnomalyService(paths=Paths(artifacts_dir=artifacts_dir), config=DEFAULT_CONFIG)
    try:
        rng = np.random.default_rng(1)
        image = Image.fromarray(rng.integers(0, 255, (256, 256, 3), dtype=np.uint8))
        flagged = [
            category
            for category in service.available_categories()
            if service.predict(image, category, include_heatmap=False)["is_anomalous"]
        ]
        assert len(flagged) == len(MVTEC_CATEGORIES), f"not flagged by: {flagged}"
    finally:
        service.close()
