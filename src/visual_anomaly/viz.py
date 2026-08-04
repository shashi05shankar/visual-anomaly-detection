"""Heatmap rendering for the demo, the API response and the README samples.

Colour scaling is anchored to the model's calibrated threshold rather than to each
image's own min/max. Per-image normalisation would make a flawless part look just as
alarming as a cracked one -- the hottest pixel is always full red when you rescale to
the image's own range. Anchoring to the threshold means the colours mean the same
thing on every image: green is comfortably normal, the yellow band is the decision
boundary, red is over it.
"""

from __future__ import annotations

import numpy as np

# Jet-like control points. Hand-rolled to keep matplotlib out of the serving image --
# it would pull in a large dependency tree for one colour lookup.
_CONTROL_POINTS = np.array([0.0, 0.125, 0.375, 0.625, 0.875, 1.0])
_CONTROL_COLORS = np.array(
    [
        [0, 0, 131],
        [0, 60, 170],
        [5, 255, 255],
        [255, 255, 0],
        [250, 0, 0],
        [128, 0, 0],
    ],
    dtype=np.float64,
)


def colormap(values: np.ndarray) -> np.ndarray:
    """Map ``[0, 1]`` floats to RGB uint8 via piecewise-linear interpolation."""
    clipped = np.clip(np.asarray(values, dtype=np.float64), 0.0, 1.0)
    channels = [
        np.interp(clipped, _CONTROL_POINTS, _CONTROL_COLORS[:, channel]) for channel in range(3)
    ]
    return np.stack(channels, axis=-1).round().astype(np.uint8)


def normalize_map(anomaly_map: np.ndarray, threshold: float) -> np.ndarray:
    """Scale so the threshold sits at 0.5 and 2x threshold saturates.

    Falls back to per-image scaling only when no threshold is available, which should
    not happen for a calibrated model.
    """
    anomaly_map = np.asarray(anomaly_map, dtype=np.float64)
    if not np.isfinite(threshold) or threshold <= 0:
        span = float(anomaly_map.max() - anomaly_map.min())
        if span == 0:
            return np.zeros_like(anomaly_map)
        return (anomaly_map - anomaly_map.min()) / span
    return np.clip(anomaly_map / (2.0 * threshold), 0.0, 1.0)


def overlay_heatmap(
    image: np.ndarray,
    anomaly_map: np.ndarray,
    threshold: float,
    alpha: float = 0.55,
    outline: bool = True,
) -> np.ndarray:
    """Blend a colourised anomaly map over an RGB image.

    Opacity rises with the anomaly value, so normal regions stay visible instead of
    being flooded with blue. When ``outline`` is set, pixels over the threshold get a
    white boundary -- the same decision the API reports, drawn on the picture.
    """
    image = np.asarray(image)
    if image.shape[:2] != anomaly_map.shape[:2]:
        raise ValueError(f"image {image.shape[:2]} and map {anomaly_map.shape[:2]} disagree")

    normalized = normalize_map(anomaly_map, threshold)
    colored = colormap(normalized).astype(np.float64)

    weight = (alpha * normalized)[..., None]
    blended = image.astype(np.float64) * (1.0 - weight) + colored * weight

    if outline and np.isfinite(threshold):
        blended = _draw_outline(blended, np.asarray(anomaly_map) > threshold)

    return np.clip(blended, 0, 255).astype(np.uint8)


def _draw_outline(image: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """One-pixel white boundary around a binary region, no scipy needed."""
    if not mask.any():
        return image
    padded = np.pad(mask, 1, mode="edge")
    eroded = padded[:-2, 1:-1] & padded[2:, 1:-1] & padded[1:-1, :-2] & padded[1:-1, 2:] & mask
    boundary = mask & ~eroded
    image = image.copy()
    image[boundary] = 255.0
    return image


def side_by_side(*images: np.ndarray, gap: int = 8) -> np.ndarray:
    """Horizontally concatenate equal-height RGB images with a white gutter."""
    if not images:
        raise ValueError("nothing to concatenate")
    height = images[0].shape[0]
    if any(img.shape[0] != height for img in images):
        raise ValueError("all images must share a height")

    spacer = np.full((height, gap, 3), 255, dtype=np.uint8)
    panels: list[np.ndarray] = []
    for index, image in enumerate(images):
        if index:
            panels.append(spacer)
        panels.append(image.astype(np.uint8))
    return np.concatenate(panels, axis=1)
