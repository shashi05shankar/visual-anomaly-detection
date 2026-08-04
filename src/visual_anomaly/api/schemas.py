"""Request/response models for the inference API."""

from __future__ import annotations

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str = Field(description="'ok' when at least one fitted model is loadable")
    ready: bool
    device: str
    n_categories: int
    artifacts_dir: str
    has_metrics: bool
    version: str


class CategoryInfo(BaseModel):
    category: str
    threshold: float
    n_fit_images: int
    n_calib_images: int
    image_auroc: float | None = None
    pixel_auroc: float | None = None


class CategoriesResponse(BaseModel):
    categories: list[CategoryInfo]


class PredictionResponse(BaseModel):
    category: str
    anomaly_score: float = Field(description="Peak Mahalanobis distance over the patch grid")
    threshold: float = Field(
        description="Calibrated on held-out normal images only; never on test data"
    )
    is_anomalous: bool
    score_ratio: float | None = Field(
        default=None, description="anomaly_score / threshold; 1.0 sits exactly on the boundary"
    )
    peak_location: list[int] = Field(description="(row, col) of the hottest pixel")
    heatmap_png_base64: str | None = None
    input_png_base64: str | None = None


class ErrorResponse(BaseModel):
    detail: str
