"""Unsupervised visual anomaly detection on MVTec AD.

Fit on normal images only; score by patch-level Mahalanobis distance to a per-position
Gaussian over frozen ImageNet features.
"""

from visual_anomaly.config import DEFAULT_CONFIG, DEFAULT_PATHS, MVTEC_CATEGORIES, PadimConfig

__version__ = "0.1.0"

__all__ = ["DEFAULT_CONFIG", "DEFAULT_PATHS", "MVTEC_CATEGORIES", "PadimConfig", "__version__"]
