"""HTTP contract: status codes, payload shape, and the failure modes that matter."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from visual_anomaly.api.main import app, get_service
from visual_anomaly.api.service import AnomalyService
from visual_anomaly.config import Paths
from visual_anomaly.data.dataset import load_test_split

pytestmark = pytest.mark.unit


@pytest.fixture(scope="module")
def client(local_artifacts, small_config):
    paths, _ = local_artifacts
    service = AnomalyService(paths=paths, config=small_config, pretrained=False)
    app.dependency_overrides[get_service] = lambda: service
    with TestClient(app) as test_client:
        yield test_client
    app.dependency_overrides.clear()
    service.close()


@pytest.fixture(scope="module")
def sample_images(local_artifacts):
    paths, _ = local_artifacts
    records = load_test_split(paths.mvtec_root(), "widget")
    return {
        "normal": next(r for r in records if not r.is_anomalous).path,
        "defect": next(r for r in records if r.is_anomalous).path,
    }


def test_health_reports_ready(client):
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["ready"] is True
    assert body["n_categories"] == 1
    assert body["device"] == "cpu"
    assert body["has_metrics"] is True


def test_categories_lists_fitted_models(client):
    body = client.get("/categories").json()
    assert [c["category"] for c in body["categories"]] == ["widget"]
    entry = body["categories"][0]
    assert entry["threshold"] > 0
    assert entry["image_auroc"] == 1.0


def test_metrics_endpoint_returns_the_run_report(client):
    body = client.get("/metrics").json()
    assert body["per_category"][0]["category"] == "widget"
    assert "manifest" in body


def test_predict_flags_a_defect(client, sample_images):
    with open(sample_images["defect"], "rb") as handle:
        response = client.post(
            "/predict",
            files={"file": ("defect.png", handle, "image/png")},
            data={"category": "widget"},
        )
    assert response.status_code == 200
    body = response.json()
    assert body["is_anomalous"] is True
    assert body["anomaly_score"] > body["threshold"]
    assert body["heatmap_png_base64"]
    assert body["input_png_base64"]


def test_predict_passes_a_normal_image(client, sample_images):
    with open(sample_images["normal"], "rb") as handle:
        response = client.post(
            "/predict",
            files={"file": ("good.png", handle, "image/png")},
            data={"category": "widget"},
        )
    assert response.status_code == 200
    assert response.json()["is_anomalous"] is False


def test_predict_can_omit_the_heatmap(client, sample_images):
    with open(sample_images["defect"], "rb") as handle:
        response = client.post(
            "/predict",
            files={"file": ("defect.png", handle, "image/png")},
            data={"category": "widget", "include_heatmap": "false"},
        )
    assert response.json()["heatmap_png_base64"] is None


def test_unknown_category_is_404(client, sample_images):
    with open(sample_images["defect"], "rb") as handle:
        response = client.post(
            "/predict",
            files={"file": ("x.png", handle, "image/png")},
            data={"category": "not_a_category"},
        )
    assert response.status_code == 404
    assert "available" in response.json()["detail"]


def test_empty_upload_is_400(client):
    response = client.post(
        "/predict",
        files={"file": ("empty.png", b"", "image/png")},
        data={"category": "widget"},
    )
    assert response.status_code == 400


def test_non_image_upload_is_400_not_500(client):
    response = client.post(
        "/predict",
        files={"file": ("notes.txt", b"this is not an image at all", "text/plain")},
        data={"category": "widget"},
    )
    assert response.status_code == 400
    assert "could not decode" in response.json()["detail"]


def test_missing_category_field_is_422(client, sample_images):
    with open(sample_images["defect"], "rb") as handle:
        response = client.post("/predict", files={"file": ("x.png", handle, "image/png")})
    assert response.status_code == 422


def test_service_without_artifacts_degrades_gracefully(tmp_path: Path):
    """The API must boot and explain itself, not crash, when artifacts are absent."""
    empty = AnomalyService(paths=Paths(data_dir=tmp_path, artifacts_dir=tmp_path / "none"))
    app.dependency_overrides[get_service] = lambda: empty
    try:
        with TestClient(app) as test_client:
            health = test_client.get("/health").json()
            assert health["status"] == "no_artifacts"
            assert health["ready"] is False

            assert test_client.get("/categories").status_code == 503
            assert test_client.get("/metrics").status_code == 404
    finally:
        app.dependency_overrides.clear()
        empty.close()


def test_openapi_schema_is_generated(client):
    schema = client.get("/openapi.json").json()
    assert "/predict" in schema["paths"]
    assert "/health" in schema["paths"]
