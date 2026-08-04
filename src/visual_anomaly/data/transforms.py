"""Image and mask preprocessing.

Masks must go through the *same geometry* as images (same resize, same crop) or the
pixel-level AUROC compares a heatmap against a differently-framed ground truth and
silently reports nonsense. That is why the mask path lives here next to the image
path rather than in the evaluation code.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision import transforms

from visual_anomaly.config import DEFAULT_CONFIG, IMAGENET_MEAN, IMAGENET_STD, PadimConfig


def build_image_transform(config: PadimConfig = DEFAULT_CONFIG) -> transforms.Compose:
    """Resize -> centre crop -> tensor -> ImageNet normalisation.

    ImageNet statistics are not optional here: the backbone is frozen at its
    pretrained weights, so feeding it differently-normalised inputs shifts every
    activation and invalidates the fitted Gaussians.
    """
    return transforms.Compose(
        [
            transforms.Resize(config.resize, interpolation=transforms.InterpolationMode.BILINEAR),
            transforms.CenterCrop(config.crop_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


def _build_mask_transform(config: PadimConfig) -> transforms.Compose:
    # Nearest neighbour: a mask is a label map, and interpolating labels invents
    # fractional defect pixels that were never annotated.
    return transforms.Compose(
        [
            transforms.Resize(config.resize, interpolation=transforms.InterpolationMode.NEAREST),
            transforms.CenterCrop(config.crop_size),
        ]
    )


def load_image(path: str | Path) -> Image.Image:
    """Open as RGB. MVTec mixes greyscale and colour categories; the backbone wants 3."""
    with Image.open(path) as img:
        return img.convert("RGB")


def load_mask(
    path: str | Path | None,
    config: PadimConfig = DEFAULT_CONFIG,
) -> np.ndarray:
    """Binary ground-truth mask as ``(crop_size, crop_size)`` uint8, 1 = defect.

    ``None`` means a normal image, whose mask is all-zero by definition -- MVTec does
    not ship files for those.
    """
    if path is None:
        return np.zeros((config.crop_size, config.crop_size), dtype=np.uint8)

    with Image.open(path) as img:
        mask = img.convert("L")
        mask = _build_mask_transform(config)(mask)
    return (np.asarray(mask) > 127).astype(np.uint8)


def to_display_array(tensor: torch.Tensor) -> np.ndarray:
    """Undo normalisation on a ``(3, H, W)`` tensor for overlay rendering.

    Returns ``(H, W, 3)`` uint8. Used only for visualisation, never for scoring.
    """
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    array = (tensor.detach().cpu() * std + mean).clamp(0, 1)
    return (array.permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
