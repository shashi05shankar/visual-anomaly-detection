"""CPU-only inference service."""

from visual_anomaly.api.service import (
    AnomalyService,
    ArtifactsMissingError,
    UnknownCategoryError,
)

__all__ = ["AnomalyService", "ArtifactsMissingError", "UnknownCategoryError"]
