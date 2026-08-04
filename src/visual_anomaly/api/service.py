"""Inference service: artifacts in, verdict and heatmap out.

Deliberately CPU-only and stateless past model loading. The Gaussians were fitted on a
Kaggle GPU; scoring one image is a triangular solve over 784 positions, which is
milliseconds of CPU work. Nothing here needs or benefits from a GPU, which is the
whole point of the train/serve split.

Models are loaded lazily and cached per category: all 15 at ~16 MB each would be
240 MB of resident memory to serve a demo that looks at one product line at a time.
"""

from __future__ import annotations

import base64
import io
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from visual_anomaly.config import DEFAULT_CONFIG, PadimConfig, Paths
from visual_anomaly.data.transforms import to_display_array
from visual_anomaly.features.extractor import FeatureExtractor
from visual_anomaly.models.padim import PadimModel
from visual_anomaly.viz import overlay_heatmap


class ArtifactsMissingError(RuntimeError):
    """No fitted artifacts on disk. The service can start, but cannot predict."""


class UnknownCategoryError(KeyError):
    """Asked for a category with no fitted model."""


def encode_png(array: np.ndarray) -> str:
    buffer = io.BytesIO()
    Image.fromarray(array).save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("ascii")


class AnomalyService:
    """Loads fitted artifacts and scores images against them."""

    def __init__(
        self,
        paths: Paths | None = None,
        config: PadimConfig = DEFAULT_CONFIG,
        eager: bool = False,
        pretrained: bool = True,
    ) -> None:
        self.paths = paths or Paths()
        self.config = config
        self.device = torch.device("cpu")
        # Only tests set this to False; it keeps the suite offline. A real service
        # must use the same ImageNet weights the artifacts were fitted against.
        self.pretrained = pretrained
        self._models: dict[str, PadimModel] = {}
        self._extractor: FeatureExtractor | None = None

        if eager:
            for category in self.available_categories():
                self.model_for(category)

    # -- discovery -------------------------------------------------------------

    def available_categories(self) -> list[str]:
        """Categories with a `model.npz` on disk, sorted."""
        root = self.paths.artifacts_dir
        if not root.is_dir():
            return []
        return sorted(d.name for d in root.iterdir() if (d / "model.npz").is_file())

    @property
    def ready(self) -> bool:
        return bool(self.available_categories())

    def metrics(self) -> dict | None:
        path = self.paths.metrics_path()
        if not path.exists():
            return None
        return json.loads(path.read_text(encoding="utf-8"))

    def category_info(self, category: str) -> dict:
        model = self.model_for(category)
        info = {
            "category": category,
            "threshold": model.threshold,
            "n_fit_images": model.n_fit_images,
            "n_calib_images": model.n_calib_images,
        }
        payload = self.metrics()
        if payload:
            for row in payload.get("per_category", []):
                if row.get("category") == category:
                    info["image_auroc"] = row.get("image_auroc")
                    info["pixel_auroc"] = row.get("pixel_auroc")
                    break
        return info

    # -- lazy loading ----------------------------------------------------------

    @property
    def extractor(self) -> FeatureExtractor:
        if self._extractor is None:
            self._extractor = FeatureExtractor(
                self.config, device=self.device, pretrained=self.pretrained
            )
        return self._extractor

    def model_for(self, category: str) -> PadimModel:
        if category not in self._models:
            path = self.paths.model_path(category)
            if not path.exists():
                available = self.available_categories()
                if not available:
                    raise ArtifactsMissingError(
                        f"no fitted models under {self.paths.artifacts_dir}; see docs/kaggle.md"
                    )
                raise UnknownCategoryError(
                    f"no model for {category!r}; available: {', '.join(available)}"
                )
            self._models[category] = PadimModel.load(path, self.config)
        return self._models[category]

    def close(self) -> None:
        if self._extractor is not None:
            self._extractor.close()
            self._extractor = None
        self._models.clear()

    # -- prediction ------------------------------------------------------------

    def predict(self, image: Image.Image, category: str, include_heatmap: bool = True) -> dict:
        """Score one image against one category's fitted Gaussians."""
        model = self.model_for(category)
        extractor = self.extractor

        tensor = extractor.transform(image.convert("RGB"))
        embeddings = extractor.embed_batch(tensor.unsqueeze(0))
        scores, maps = model.predict(embeddings)

        score = float(scores[0])
        anomaly_map = maps[0].detach().cpu().numpy()

        result = {
            "category": category,
            "anomaly_score": score,
            "threshold": model.threshold,
            "is_anomalous": bool(score > model.threshold),
            # How far over the line, in units of the threshold. A bare distance is
            # uninterpretable across categories; this is comparable.
            "score_ratio": float(score / model.threshold) if model.threshold else None,
            "peak_location": [
                int(v) for v in np.unravel_index(anomaly_map.argmax(), anomaly_map.shape)
            ],
        }

        if include_heatmap:
            base = to_display_array(tensor)
            result["heatmap_png_base64"] = encode_png(
                overlay_heatmap(base, anomaly_map, model.threshold)
            )
            result["input_png_base64"] = encode_png(base)

        return result

    def predict_bytes(self, data: bytes, category: str, include_heatmap: bool = True) -> dict:
        with Image.open(io.BytesIO(data)) as image:
            return self.predict(image, category, include_heatmap)


def default_service() -> AnomalyService:
    return AnomalyService(Paths())


def artifacts_summary(paths: Paths) -> dict:
    """Small health payload describing what is on disk."""
    return {
        "artifacts_dir": str(paths.artifacts_dir),
        "exists": Path(paths.artifacts_dir).is_dir(),
        "has_metrics": paths.metrics_path().exists(),
    }
