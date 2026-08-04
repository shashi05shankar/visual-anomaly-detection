"""Turn a fitted model plus a test split into the numbers that go in the README."""

from __future__ import annotations

import numpy as np
import torch

from visual_anomaly.config import OBJECT_CATEGORIES, TEXTURE_CATEGORIES, PadimConfig
from visual_anomaly.data.dataset import ImageRecord, summarise
from visual_anomaly.data.transforms import load_mask
from visual_anomaly.eval.metrics import (
    classification_at_threshold,
    image_auroc,
    image_average_precision,
    macro_average,
    pixel_auroc,
)
from visual_anomaly.models.baseline import GlobalMahalanobis
from visual_anomaly.models.padim import PadimModel


def category_group(category: str) -> str:
    if category in TEXTURE_CATEGORIES:
        return "texture"
    if category in OBJECT_CATEGORIES:
        return "object"
    return "unknown"


def evaluate_category(
    category: str,
    model: PadimModel,
    test_embeddings: torch.Tensor,
    test_records: list[ImageRecord],
    config: PadimConfig,
    baseline: GlobalMahalanobis | None = None,
) -> dict:
    """All metrics for one category, plus the counts needed to interpret them."""
    labels = np.array([r.label for r in test_records], dtype=int)

    scores, maps = model.predict(test_embeddings)
    scores_np = scores.detach().cpu().numpy()
    maps_np = maps.detach().cpu().numpy()

    row: dict = {
        "category": category,
        "group": category_group(category),
        "n_fit_images": model.n_fit_images,
        "n_calib_images": model.n_calib_images,
        "n_test_images": len(test_records),
        "test_counts": summarise(test_records),
        "threshold": model.threshold,
        "image_auroc": image_auroc(labels, scores_np),
        "image_ap": image_average_precision(labels, scores_np),
    }
    row.update(classification_at_threshold(labels, scores_np, model.threshold))

    # Pixel metrics need ground-truth masks. Some Kaggle mirrors ship without them,
    # so their absence degrades the report rather than crashing the run.
    have_masks = any(r.mask_path is not None for r in test_records)
    if have_masks:
        masks = np.stack([load_mask(r.mask_path, config) for r in test_records])
        row["pixel_auroc"] = pixel_auroc(masks, maps_np)
        row["defect_pixel_fraction"] = float(masks.mean())
    else:
        row["pixel_auroc"] = None
        row["defect_pixel_fraction"] = None

    if baseline is not None:
        baseline_scores = baseline.image_scores(test_embeddings).detach().cpu().numpy()
        row["baseline_image_auroc"] = image_auroc(labels, baseline_scores)
        row["baseline_image_ap"] = image_average_precision(labels, baseline_scores)
        if row["image_auroc"] is not None and row["baseline_image_auroc"] is not None:
            row["auroc_gain_over_baseline"] = row["image_auroc"] - row["baseline_image_auroc"]

    return row


def aggregate(rows: list[dict]) -> dict:
    """Macro-averages overall and split by texture/object.

    Split out because textures and objects fail differently -- a single average hides
    that a method is strong on one and weak on the other, which is exactly the thing
    an interviewer will probe.
    """
    keys = (
        "image_auroc",
        "image_ap",
        "pixel_auroc",
        "precision",
        "recall",
        "f1",
        "baseline_image_auroc",
    )
    summary: dict = {"n_categories": len(rows)}
    for key in keys:
        summary[f"macro_{key}"] = macro_average(rows, key)

    for group in ("texture", "object"):
        subset = [r for r in rows if r["group"] == group]
        if subset:
            summary[f"{group}_macro_image_auroc"] = macro_average(subset, "image_auroc")
            summary[f"{group}_macro_pixel_auroc"] = macro_average(subset, "pixel_auroc")
            summary[f"{group}_n_categories"] = len(subset)

    if summary.get("macro_image_auroc") is not None and (
        summary.get("macro_baseline_image_auroc") is not None
    ):
        summary["macro_auroc_gain_over_baseline"] = (
            summary["macro_image_auroc"] - summary["macro_baseline_image_auroc"]
        )

    worst = [r for r in rows if r.get("image_auroc") is not None]
    if worst:
        summary["worst_category"] = min(worst, key=lambda r: r["image_auroc"])["category"]
        summary["best_category"] = max(worst, key=lambda r: r["image_auroc"])["category"]

    return summary
