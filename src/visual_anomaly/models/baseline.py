"""Baseline: one Gaussian for the whole image, not one per patch position.

This exists to answer the obvious interview question -- "does the patch-level
modelling actually buy anything, or would plain deep-feature distance do?" It uses
the identical backbone, identical channel subsample and identical Mahalanobis
machinery, and differs *only* in average-pooling the 784 positions away before
fitting. Any AUROC gap between this and PaDiM is therefore attributable to spatial
modelling and nothing else.

It is deliberately a fair baseline, not a strawman: global deep-feature Mahalanobis
is a real anomaly-detection method and it does well on texture categories.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from visual_anomaly.config import DEFAULT_CONFIG, PadimConfig
from visual_anomaly.models.padim import ARTIFACT_FORMAT, select_channels


@dataclass
class GlobalMahalanobis:
    """A single ``d``-dimensional Gaussian over globally pooled features."""

    mu: np.ndarray  # (d,)
    chol: np.ndarray  # (d, d) lower triangular
    channel_idx: np.ndarray  # (d,)
    config: PadimConfig
    threshold: float = float("nan")

    @staticmethod
    def pool(embeddings: torch.Tensor) -> torch.Tensor:
        """``(N, P, C)`` -> ``(N, C)``: average over patch positions."""
        return embeddings.mean(dim=1)

    def image_scores(self, embeddings: torch.Tensor) -> torch.Tensor:
        device = embeddings.device
        idx = torch.as_tensor(self.channel_idx, device=device)
        mu = torch.as_tensor(self.mu, device=device, dtype=torch.float32)
        chol = torch.as_tensor(self.chol, device=device, dtype=torch.float32)

        pooled = self.pool(embeddings).index_select(1, idx).to(torch.float32)
        centered = (pooled - mu.unsqueeze(0)).T  # (d, N)
        solved = torch.linalg.solve_triangular(chol, centered, upper=False)
        return solved.norm(dim=0).contiguous()

    def calibrate(self, calib_embeddings: torch.Tensor) -> float:
        scores = self.image_scores(calib_embeddings).detach().cpu().numpy()
        self.threshold = float(np.percentile(scores, self.config.threshold_percentile))
        return self.threshold

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            path,
            format_version=np.int64(ARTIFACT_FORMAT),
            mu=self.mu.astype(np.float32),
            chol=self.chol.astype(np.float32),
            channel_idx=self.channel_idx.astype(np.int64),
            threshold=np.float64(self.threshold),
            config_json=json.dumps(self.config.to_dict()),
        )
        return path

    @classmethod
    def load(cls, path: str | Path, config: PadimConfig = DEFAULT_CONFIG) -> GlobalMahalanobis:
        with np.load(Path(path), allow_pickle=False) as data:
            return cls(
                mu=data["mu"],
                chol=data["chol"],
                channel_idx=data["channel_idx"],
                config=config,
                threshold=float(data["threshold"]),
            )


def fit_baseline(
    embeddings: torch.Tensor,
    config: PadimConfig = DEFAULT_CONFIG,
    channel_idx: np.ndarray | None = None,
) -> GlobalMahalanobis:
    """Fit the global Gaussian. Same channel subsample as PaDiM by default."""
    if embeddings.ndim != 3:
        raise ValueError(f"expected (N, P, C) embeddings, got shape {tuple(embeddings.shape)}")

    n_images, _, n_channels = embeddings.shape
    if n_images < 2:
        raise ValueError("need at least 2 images to estimate a covariance")

    if channel_idx is None:
        channel_idx = select_channels(n_channels, config.n_components, config.seed)

    idx = torch.as_tensor(channel_idx, device=embeddings.device)
    pooled = GlobalMahalanobis.pool(embeddings).index_select(1, idx).to(torch.float32)

    mu = pooled.mean(dim=0)
    centered = pooled - mu.unsqueeze(0)
    cov = (centered.T @ centered) / (n_images - 1)

    cov = cov.detach().to("cpu", torch.float64)
    cov += config.cov_epsilon * torch.eye(cov.shape[-1], dtype=torch.float64)
    chol = torch.linalg.cholesky(cov)

    return GlobalMahalanobis(
        mu=mu.detach().cpu().numpy().astype(np.float32),
        chol=chol.numpy().astype(np.float32),
        channel_idx=np.asarray(channel_idx, dtype=np.int64),
        config=config,
    )
