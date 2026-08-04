"""End-to-end fit/evaluate/persist run against the synthetic category."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from visual_anomaly.config import Paths
from visual_anomaly.train import resolve_categories

pytestmark = pytest.mark.unit


@pytest.fixture(scope="module")
def completed_run(local_artifacts):
    paths, payload = local_artifacts
    return payload, paths


def test_run_writes_every_expected_artifact(completed_run):
    _, paths = completed_run
    assert paths.metrics_path().exists()
    assert paths.manifest_path().exists()
    assert paths.model_path("widget").exists()
    assert (paths.artifacts_dir / "widget" / "baseline.npz").exists()


def test_metrics_json_is_plain_readable_json(completed_run):
    _, paths = completed_run
    payload = json.loads(paths.metrics_path().read_text(encoding="utf-8"))
    assert set(payload) == {"manifest", "per_category", "summary"}
    assert payload["per_category"][0]["category"] == "widget"


def test_manifest_records_what_was_run(completed_run):
    payload, _ = completed_run
    manifest = payload["manifest"]
    assert manifest["categories"] == ["widget"]
    assert manifest["config"]["backbone"] == "resnet18"
    assert manifest["config"]["layers"] == ["layer1", "layer2", "layer3"]
    assert "torch" in manifest and "created_utc" in manifest


def test_run_detects_the_synthetic_defects(completed_run):
    payload, _ = completed_run
    row = payload["per_category"][0]
    assert row["image_auroc"] == 1.0
    assert row["recall"] == 1.0
    assert row["fit_seconds"] > 0


def test_sample_overlays_are_written(completed_run):
    payload, paths = completed_run
    samples = payload["per_category"][0]["samples"]
    assert samples
    for name in samples:
        assert (paths.samples_dir() / name).exists()


def test_saved_artifacts_alone_reproduce_the_reported_metrics(completed_run, small_config):
    """The hand-off contract, stated as the thing that actually matters.

    A fresh extractor and the saved ``model.npz`` -- nothing else from the fitting
    session -- must reproduce the exact AUROC, threshold and recall that landed in
    ``metrics.json``. If this drifts, every number in the README is unverifiable.
    """
    from visual_anomaly.data.dataset import load_test_split
    from visual_anomaly.eval.evaluate import evaluate_category
    from visual_anomaly.features import FeatureExtractor
    from visual_anomaly.models.padim import PadimModel

    payload, paths = completed_run
    recorded = payload["per_category"][0]

    model = PadimModel.load(paths.model_path("widget"), small_config)
    assert model.threshold == recorded["threshold"]
    assert model.n_fit_images == recorded["n_fit_images"]

    with FeatureExtractor(small_config, device="cpu", pretrained=False) as extractor:
        records = load_test_split(paths.mvtec_root(), "widget")
        embeddings = extractor.embed_records(records)

    replayed = evaluate_category("widget", model, embeddings, records, small_config)
    assert replayed["image_auroc"] == recorded["image_auroc"]
    assert replayed["pixel_auroc"] == pytest.approx(recorded["pixel_auroc"])
    assert replayed["recall"] == recorded["recall"]
    assert replayed["precision"] == recorded["precision"]


def test_resolve_categories_expands_all(synthetic_root, tmp_path: Path):
    paths = Paths(data_dir=synthetic_root, artifacts_dir=tmp_path)
    # `widget` is not an MVTec name, so the `all` filter falls back to what is present.
    assert resolve_categories(["all"], paths) == ["widget"]


def test_resolve_categories_rejects_unknown_names(synthetic_root, tmp_path: Path):
    paths = Paths(data_dir=synthetic_root, artifacts_dir=tmp_path)
    with pytest.raises(SystemExit, match="Not found"):
        resolve_categories(["bottle"], paths)


def test_resolve_categories_errors_on_empty_dataset(tmp_path: Path):
    paths = Paths(data_dir=tmp_path / "nothing", artifacts_dir=tmp_path)
    with pytest.raises(SystemExit, match="No MVTec categories"):
        resolve_categories(["all"], paths)
