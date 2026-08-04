"""Metric definitions.

Two families, and the distinction matters when reading the results table:

* **Threshold-free** (AUROC, average precision) -- measure how well the score *ranks*
  defective images above normal ones. Independent of where the operating point sits.
* **Threshold-dependent** (precision, recall, F1) -- measure the deployed decision at
  the calibrated operating point, which was set from normal images alone.

A model can have excellent AUROC and mediocre F1 if the threshold is badly placed.
Reporting both is the point: AUROC says whether the signal exists, F1 says whether a
factory could act on it without labels.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def _both_classes_present(labels: np.ndarray) -> bool:
    """AUROC and AP are undefined when every sample shares a label."""
    return len(np.unique(labels)) == 2


def image_auroc(labels: np.ndarray, scores: np.ndarray) -> float | None:
    """Area under the ROC curve for image-level detection. ``None`` if degenerate."""
    labels = np.asarray(labels).ravel()
    if not _both_classes_present(labels):
        return None
    return float(roc_auc_score(labels, np.asarray(scores).ravel()))


def image_average_precision(labels: np.ndarray, scores: np.ndarray) -> float | None:
    """Area under the precision-recall curve.

    More informative than AUROC when the classes are imbalanced, which they are here:
    MVTec test splits are majority-defective, the mirror image of production.
    """
    labels = np.asarray(labels).ravel()
    if not _both_classes_present(labels):
        return None
    return float(average_precision_score(labels, np.asarray(scores).ravel()))


def pixel_auroc(masks: np.ndarray, maps: np.ndarray) -> float | None:
    """Pixel-level AUROC over every pixel of every test image.

    This is what turns the heatmap from a picture into a measurement. Normal images
    contribute all-zero masks and are included, exactly as the MVTec protocol
    specifies -- dropping them would ignore false positives on good parts.
    """
    masks = np.asarray(masks).ravel()
    maps = np.asarray(maps).ravel()
    if masks.shape != maps.shape:
        raise ValueError(f"mask/map shape mismatch: {masks.shape} vs {maps.shape}")
    if not _both_classes_present(masks):
        return None
    return float(roc_auc_score(masks, maps))


def classification_at_threshold(
    labels: np.ndarray,
    scores: np.ndarray,
    threshold: float,
) -> dict[str, float]:
    """Precision / recall / F1 / accuracy at the calibrated operating point.

    ``> threshold`` flags an anomaly, matching :meth:`PadimModel.is_anomalous`.
    """
    labels = np.asarray(labels).ravel().astype(int)
    predictions = (np.asarray(scores).ravel() > threshold).astype(int)

    tp = int(np.sum((predictions == 1) & (labels == 1)))
    fp = int(np.sum((predictions == 1) & (labels == 0)))
    fn = int(np.sum((predictions == 0) & (labels == 1)))
    tn = int(np.sum((predictions == 0) & (labels == 0)))

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0

    return {
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "accuracy": float((tp + tn) / len(labels)) if len(labels) else 0.0,
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "true_negatives": tn,
    }


def macro_average(rows: list[dict], key: str) -> float | None:
    """Unweighted mean of ``key`` across categories, skipping missing values.

    Unweighted on purpose: every category is one product line, and a category with
    more test images is not more important than one with fewer.
    """
    values = [row[key] for row in rows if row.get(key) is not None]
    if not values:
        return None
    return float(np.mean(values))
