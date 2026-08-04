"""Frozen ImageNet ResNet as a patch-embedding function.

No gradients are ever taken here and no weight is ever updated -- the backbone is a
fixed feature map, and *all* of the modelling happens downstream in the per-position
Gaussians. That is the whole reason this project can be "trained" on a few hundred
images without overfitting: there is nothing to overfit, only a mean and a covariance
to estimate.

Output is ``(N, P, C)``: N images, P = 784 patch positions on a 28x28 grid, C = 448
concatenated channels from layer1/layer2/layer3.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from pathlib import Path

import torch
import torch.nn.functional as F  # noqa: N812
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18

from visual_anomaly.config import DEFAULT_CONFIG, PadimConfig
from visual_anomaly.data.dataset import ImageRecord
from visual_anomaly.data.transforms import build_image_transform, load_image


def resolve_device(device: str | torch.device | None = None) -> torch.device:
    """Explicit request, else CUDA when present, else CPU."""
    if device is not None:
        return torch.device(device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class FeatureExtractor:
    """Hooks ResNet stages and returns concatenated patch embeddings.

    Parameters
    ----------
    pretrained:
        ``False`` uses random weights. Only tests do that -- it keeps the suite
        offline and fast, and PaDiM's machinery is testable without ImageNet
        semantics. Every real fit uses ``True``.
    """

    def __init__(
        self,
        config: PadimConfig = DEFAULT_CONFIG,
        device: str | torch.device | None = None,
        pretrained: bool = True,
    ) -> None:
        if config.backbone != "resnet18":
            raise ValueError(f"only resnet18 is wired up, got {config.backbone!r}")

        self.config = config
        self.device = resolve_device(device)

        self.model: nn.Module = self._build_backbone(pretrained, config.seed)
        self.model.eval().to(self.device)
        self.model.requires_grad_(False)

        self._captured: dict[str, torch.Tensor] = {}
        self._handles = [
            getattr(self.model, name).register_forward_hook(self._make_hook(name))
            for name in config.layers
        ]
        self.transform = build_image_transform(config)

    @staticmethod
    def _build_backbone(pretrained: bool, seed: int) -> nn.Module:
        """Pretrained weights, or *reproducible* random ones.

        Random init is seeded from the config so a ``--random-weights`` smoke run can
        be replayed and its artifacts reloaded into a fresh process and still score
        identically. Without this, two extractors in one session produce different
        features and the artifact hand-off silently breaks -- exactly the failure the
        real pretrained path must never have. The global RNG state is saved and
        restored so seeding here cannot perturb anything else.
        """
        if pretrained:
            return resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)

        state = torch.get_rng_state()
        try:
            torch.manual_seed(seed)
            return resnet18(weights=None)
        finally:
            torch.set_rng_state(state)

    def _make_hook(self, name: str):
        def hook(_module, _inputs, output: torch.Tensor) -> None:
            self._captured[name] = output

        return hook

    def close(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles = []

    def __enter__(self) -> FeatureExtractor:
        return self

    def __exit__(self, *_exc) -> None:
        self.close()

    def _resample(self, feature: torch.Tensor, grid: int) -> torch.Tensor:
        """Bring one stage onto the common patch grid.

        Downsampling (layer1: 56 -> 28) uses average pooling, which is the correct
        aggregation for "what is in this region". Upsampling (layer3: 14 -> 28) uses
        bilinear interpolation. Using bilinear in both directions would alias the
        high-resolution stage by point-sampling it.
        """
        current = feature.shape[-1]
        if current == grid:
            return feature
        if current > grid:
            return F.adaptive_avg_pool2d(feature, output_size=(grid, grid))
        return F.interpolate(feature, size=(grid, grid), mode="bilinear", align_corners=False)

    @torch.inference_mode()
    def embed_batch(self, batch: torch.Tensor) -> torch.Tensor:
        """``(B, 3, H, W)`` -> ``(B, P, C)``."""
        self._captured.clear()
        self.model(batch.to(self.device))

        grid = self.config.grid_size()
        parts = [self._resample(self._captured[name], grid) for name in self.config.layers]
        stacked = torch.cat(parts, dim=1)  # (B, C, grid, grid)

        b, c, _, _ = stacked.shape
        # (B, C, g, g) -> (B, P, C); flatten spatial last so position index is stable.
        return stacked.reshape(b, c, grid * grid).permute(0, 2, 1).contiguous()

    def embed_paths(
        self,
        paths: Iterable[str | Path],
        batch_size: int | None = None,
        progress: bool = False,
    ) -> torch.Tensor:
        """Embed images from disk. Returns ``(N, P, C)`` on the extractor's device."""
        batch_size = batch_size or self.config.batch_size
        paths = list(paths)
        outputs: list[torch.Tensor] = []

        for start in range(0, len(paths), batch_size):
            chunk = paths[start : start + batch_size]
            batch = torch.stack([self.transform(load_image(p)) for p in chunk])
            outputs.append(self.embed_batch(batch))
            if progress:
                done = min(start + batch_size, len(paths))
                print(f"    embedded {done}/{len(paths)}", flush=True)

        if not outputs:
            raise ValueError("no images to embed")
        return torch.cat(outputs, dim=0)

    def embed_records(
        self,
        records: Iterable[ImageRecord],
        batch_size: int | None = None,
        progress: bool = False,
    ) -> torch.Tensor:
        return self.embed_paths((r.path for r in records), batch_size, progress)

    def embed_pil(self, image) -> torch.Tensor:
        """Single already-loaded PIL image -> ``(1, P, C)``. Used by the API."""
        return self.embed_batch(self.transform(image).unsqueeze(0))


def iter_batches(items: list, size: int) -> Iterator[list]:
    for start in range(0, len(items), size):
        yield items[start : start + size]
