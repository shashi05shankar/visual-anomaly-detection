"""The inference service, independent of HTTP."""

from __future__ import annotations

import base64
from pathlib import Path

import pytest
from PIL import Image

from visual_anomaly.api.service import (
    AnomalyService,
    ArtifactsMissingError,
    UnknownCategoryError,
)
from visual_anomaly.config import Paths
from visual_anomaly.data.dataset import load_test_split

pytestmark = pytest.mark.unit


@pytest.fixture(scope="module")
def service(local_artifacts, small_config):
    paths, _ = local_artifacts
    svc = AnomalyService(paths=paths, config=small_config, pretrained=False)
    yield svc
    svc.close()


@pytest.fixture(scope="module")
def images(local_artifacts):
    paths, _ = local_artifacts
    records = load_test_split(paths.mvtec_root(), "widget")
    normal = next(r for r in records if not r.is_anomalous)
    defect = next(r for r in records if r.is_anomalous)
    return {"normal": normal.path, "defect": defect.path}


def test_discovers_fitted_categories(service):
    assert service.available_categories() == ["widget"]
    assert service.ready


def test_reports_not_ready_without_artifacts(tmp_path: Path, small_config):
    empty = AnomalyService(Paths(data_dir=tmp_path, artifacts_dir=tmp_path / "none"))
    assert empty.available_categories() == []
    assert not empty.ready


def test_missing_artifacts_raise_a_distinct_error(tmp_path: Path):
    empty = AnomalyService(Paths(data_dir=tmp_path, artifacts_dir=tmp_path / "none"))
    with pytest.raises(ArtifactsMissingError):
        empty.model_for("bottle")


def test_unknown_category_raises(service):
    with pytest.raises(UnknownCategoryError, match="available: widget"):
        service.model_for("bottle")


def test_category_info_includes_metrics_from_the_run(service):
    info = service.category_info("widget")
    assert info["n_fit_images"] > 0
    assert info["image_auroc"] == 1.0


def test_models_are_cached_not_reloaded(service):
    assert service.model_for("widget") is service.model_for("widget")


def test_predicts_defect_as_anomalous(service, images):
    with Image.open(images["defect"]) as image:
        result = service.predict(image, "widget")

    assert result["is_anomalous"] is True
    assert result["anomaly_score"] > result["threshold"]
    assert result["score_ratio"] > 1.0
    assert len(result["peak_location"]) == 2


def test_predicts_normal_as_normal(service, images):
    with Image.open(images["normal"]) as image:
        result = service.predict(image, "widget")
    assert result["is_anomalous"] is False


def test_heatmap_is_a_decodable_png_of_the_right_size(service, images, small_config):
    with Image.open(images["defect"]) as image:
        result = service.predict(image, "widget")

    import io

    decoded = Image.open(io.BytesIO(base64.b64decode(result["heatmap_png_base64"])))
    assert decoded.size == (small_config.crop_size, small_config.crop_size)
    assert decoded.mode == "RGB"


def test_heatmap_can_be_suppressed(service, images):
    with Image.open(images["defect"]) as image:
        result = service.predict(image, "widget", include_heatmap=False)
    assert "heatmap_png_base64" not in result


def test_predict_bytes_matches_predict(service, images):
    with Image.open(images["defect"]) as image:
        from_image = service.predict(image, "widget", include_heatmap=False)
    from_bytes = service.predict_bytes(
        images["defect"].read_bytes(), "widget", include_heatmap=False
    )
    assert from_bytes["anomaly_score"] == from_image["anomaly_score"]


def test_greyscale_upload_is_accepted(service, tmp_path: Path):
    """Several MVTec categories are greyscale; the API must not choke on mode 'L'."""
    import numpy as np

    path = tmp_path / "gray.png"
    Image.fromarray(np.full((160, 160), 100, dtype=np.uint8), mode="L").save(path)
    result = service.predict_bytes(path.read_bytes(), "widget", include_heatmap=False)
    assert "anomaly_score" in result


def test_service_runs_on_cpu(service):
    assert str(service.device) == "cpu"
