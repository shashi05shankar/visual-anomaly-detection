"""PaDiM: one multivariate Gaussian per patch position, scored by Mahalanobis distance.

Fitting is closed form -- a mean and a covariance per position. There is no gradient
descent, no learning rate, no epoch count and no early stopping, so there is also no
opportunity to accidentally tune on the test set.

Two implementation choices worth knowing about:

**Cholesky, not the inverse.** The artifact stores the lower-triangular Cholesky
factor L of each covariance, and scoring does a triangular solve rather than
multiplying by an explicitly inverted matrix. Inverting a near-singular covariance
amplifies error; a triangular solve does not. It also halves the artifact, because
only the lower triangle is stored.

**Regularised covariance.** With ~250 training images and d=100 dimensions the sample
covariance is close to rank-deficient, so ``eps * I`` is added before factorising.
This is the standard PaDiM treatment, not a fudge for this repo.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F  # noqa: N812

from visual_anomaly.config import DEFAULT_CONFIG, PadimConfig

#: Config fields that change the meaning of an embedding. If any of these differ
#: between fitting and serving, the stored Gaussians describe a different feature
#: space and every score is meaningless -- so loading refuses.
COMPAT_FIELDS = (
    "backbone",
    "layers",
    "grid_layer",
    "n_components",
    "crop_size",
    "resize",
    "seed",
)

ARTIFACT_FORMAT = 1


class ArtifactMismatchError(ValueError):
    """Stored artifact was fitted under a configuration that inference cannot honour."""


def select_channels(n_total: int, n_components: int, seed: int) -> np.ndarray:
    """Deterministic random channel subset.

    PaDiM shows random channel selection matches PCA here at a fraction of the cost.
    The chosen indices are stored in the artifact, so inference never re-draws them --
    a different numpy version with a different permutation algorithm would otherwise
    silently pick different channels.
    """
    if n_components > n_total:
        raise ValueError(f"cannot select {n_components} of {n_total} channels")
    rng = np.random.default_rng(seed)
    return np.sort(rng.permutation(n_total)[:n_components]).astype(np.int64)


def _gaussian_kernel1d(sigma: float, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    radius = max(1, round(3.0 * sigma))
    x = torch.arange(-radius, radius + 1, device=device, dtype=dtype)
    kernel = torch.exp(-(x**2) / (2.0 * sigma**2))
    return kernel / kernel.sum()


def gaussian_blur(maps: torch.Tensor, sigma: float) -> torch.Tensor:
    """Separable Gaussian blur over ``(N, H, W)``.

    Done as two 1-D convolutions rather than one 2-D pass: same result, O(k) instead
    of O(k^2) per pixel, and it keeps everything on whatever device the maps are on.
    """
    if sigma <= 0:
        return maps
    kernel = _gaussian_kernel1d(sigma, maps.device, maps.dtype)
    radius = kernel.numel() // 2

    x = maps.unsqueeze(1)  # (N, 1, H, W)
    x = F.conv2d(
        F.pad(x, (radius, radius, 0, 0), mode="reflect"),
        kernel.view(1, 1, 1, -1),
    )
    x = F.conv2d(
        F.pad(x, (0, 0, radius, radius), mode="reflect"),
        kernel.view(1, 1, -1, 1),
    )
    return x.squeeze(1)


@dataclass
class PadimModel:
    """A fitted per-position Gaussian bank plus its operating threshold."""

    mu: np.ndarray  # (P, d) float32
    chol: np.ndarray  # (P, d, d) float32, lower triangular
    channel_idx: np.ndarray  # (d,) int64
    grid_size: int
    config: PadimConfig
    threshold: float = float("nan")
    n_fit_images: int = 0
    n_calib_images: int = 0

    @property
    def n_positions(self) -> int:
        return self.mu.shape[0]

    @property
    def n_components(self) -> int:
        return self.mu.shape[1]

    # -- scoring ---------------------------------------------------------------

    def _distance_grid(self, embeddings: torch.Tensor) -> torch.Tensor:
        """``(N, P, C)`` -> ``(N, P)`` Mahalanobis distances."""
        if embeddings.shape[1] != self.n_positions:
            raise ValueError(
                f"expected {self.n_positions} patch positions, got {embeddings.shape[1]}"
            )

        device = embeddings.device
        idx = torch.as_tensor(self.channel_idx, device=device)
        mu = torch.as_tensor(self.mu, device=device, dtype=torch.float32)
        chol = torch.as_tensor(self.chol, device=device, dtype=torch.float32)

        selected = embeddings.index_select(2, idx).to(torch.float32)  # (N, P, d)
        centered = (selected - mu.unsqueeze(0)).permute(1, 2, 0)  # (P, d, N)

        # L z = (x - mu)  =>  z, and ||z|| is exactly sqrt((x-mu)' S^-1 (x-mu)).
        solved = torch.linalg.solve_triangular(chol, centered, upper=False)
        return solved.norm(dim=1).permute(1, 0).contiguous()  # (N, P)

    def anomaly_maps(self, embeddings: torch.Tensor) -> torch.Tensor:
        """``(N, P, C)`` -> ``(N, crop, crop)`` smoothed, upsampled distance maps."""
        distances = self._distance_grid(embeddings)
        n = distances.shape[0]
        grid = distances.reshape(n, 1, self.grid_size, self.grid_size)
        upsampled = F.interpolate(
            grid,
            size=(self.config.crop_size, self.config.crop_size),
            mode="bilinear",
            align_corners=False,
        ).squeeze(1)
        return gaussian_blur(upsampled, self.config.smoothing_sigma)

    def image_scores(self, embeddings: torch.Tensor) -> torch.Tensor:
        """One score per image: the peak of its anomaly map.

        Max rather than mean, because a small defect on an otherwise perfect part is
        still a defect -- averaging would let a large clean area dilute it away.
        """
        return self.anomaly_maps(embeddings).amax(dim=(1, 2))

    def predict(self, embeddings: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns ``(scores, maps)``."""
        maps = self.anomaly_maps(embeddings)
        return maps.amax(dim=(1, 2)), maps

    def is_anomalous(self, scores: torch.Tensor) -> torch.Tensor:
        if not np.isfinite(self.threshold):
            raise ValueError("model has no calibrated threshold; call calibrate() first")
        return scores > self.threshold

    # -- calibration -----------------------------------------------------------

    def calibrate(self, calib_embeddings: torch.Tensor) -> float:
        """Set the operating threshold from held-out *normal* images.

        These images were excluded from the fit, so their scores reflect what a
        genuinely unseen good part looks like. Calibrating on the fit images instead
        would put the threshold too low and quietly trade precision for recall.
        """
        scores = self.image_scores(calib_embeddings).detach().cpu().numpy()
        self.threshold = float(np.percentile(scores, self.config.threshold_percentile))
        self.n_calib_images = int(scores.shape[0])
        return self.threshold

    # -- persistence -----------------------------------------------------------

    def save(self, path: str | Path) -> Path:
        """Write ``model.npz``: plain numpy, no pickle, no torch version coupling."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        rows, cols = np.tril_indices(self.n_components)
        packed = self.chol[:, rows, cols].astype(np.float32)  # (P, d(d+1)/2)

        np.savez(
            path,
            format_version=np.int64(ARTIFACT_FORMAT),
            mu=self.mu.astype(np.float32),
            chol_packed=packed,
            channel_idx=self.channel_idx.astype(np.int64),
            grid_size=np.int64(self.grid_size),
            n_components=np.int64(self.n_components),
            threshold=np.float64(self.threshold),
            n_fit_images=np.int64(self.n_fit_images),
            n_calib_images=np.int64(self.n_calib_images),
            config_json=json.dumps(self.config.to_dict()),
        )
        return path

    @classmethod
    def load(cls, path: str | Path, config: PadimConfig = DEFAULT_CONFIG) -> PadimModel:
        path = Path(path)
        with np.load(path, allow_pickle=False) as data:
            if int(data["format_version"]) != ARTIFACT_FORMAT:
                raise ArtifactMismatchError(
                    f"{path} is artifact format v{int(data['format_version'])}, "
                    f"this code reads v{ARTIFACT_FORMAT}"
                )

            stored_config = json.loads(str(data["config_json"]))
            _assert_compatible(stored_config, config, path)

            d = int(data["n_components"])
            packed = data["chol_packed"]
            rows, cols = np.tril_indices(d)
            chol = np.zeros((packed.shape[0], d, d), dtype=np.float32)
            chol[:, rows, cols] = packed

            return cls(
                mu=data["mu"],
                chol=chol,
                channel_idx=data["channel_idx"],
                grid_size=int(data["grid_size"]),
                config=config,
                threshold=float(data["threshold"]),
                n_fit_images=int(data["n_fit_images"]),
                n_calib_images=int(data["n_calib_images"]),
            )


def _assert_compatible(stored: dict, config: PadimConfig, path: Path) -> None:
    current = config.to_dict()
    for field_name in COMPAT_FIELDS:
        stored_value = stored.get(field_name)
        current_value = current.get(field_name)
        # JSON has no tuples; `layers` round-trips as a list.
        if isinstance(current_value, tuple):
            stored_value = tuple(stored_value) if stored_value is not None else None
        if stored_value != current_value:
            raise ArtifactMismatchError(
                f"{path} was fitted with {field_name}={stored_value!r} but this "
                f"process is configured for {field_name}={current_value!r}; the stored "
                f"Gaussians describe a different feature space"
            )


def fit(
    embeddings: torch.Tensor,
    config: PadimConfig = DEFAULT_CONFIG,
    channel_idx: np.ndarray | None = None,
) -> PadimModel:
    """Fit one Gaussian per patch position from normal-image embeddings.

    Parameters
    ----------
    embeddings:
        ``(N, P, C)`` from :class:`~visual_anomaly.features.FeatureExtractor`, with
        the *full* channel count -- subsampling happens here so the chosen indices
        end up in the artifact.
    """
    if embeddings.ndim != 3:
        raise ValueError(f"expected (N, P, C) embeddings, got shape {tuple(embeddings.shape)}")

    n_images, n_positions, n_channels = embeddings.shape
    if n_images < 2:
        raise ValueError("need at least 2 images to estimate a covariance")

    if channel_idx is None:
        channel_idx = select_channels(n_channels, config.n_components, config.seed)

    device = embeddings.device
    idx = torch.as_tensor(channel_idx, device=device)
    selected = embeddings.index_select(2, idx).to(torch.float32)  # (N, P, d)

    mu = selected.mean(dim=0)  # (P, d)
    centered = selected - mu.unsqueeze(0)

    # (P, d, d) scatter matrix. Unbiased estimator, matching np.cov's default.
    cov = torch.einsum("npi,npj->pij", centered, centered) / (n_images - 1)

    # Factorise in float64 on CPU: batched Cholesky is cheap here, and float64 avoids
    # a spurious "not positive definite" failure on a marginal covariance.
    cov = cov.detach().to("cpu", torch.float64)
    cov += config.cov_epsilon * torch.eye(cov.shape[-1], dtype=torch.float64)
    chol = torch.linalg.cholesky(cov)

    return PadimModel(
        mu=mu.detach().cpu().numpy().astype(np.float32),
        chol=chol.numpy().astype(np.float32),
        channel_idx=np.asarray(channel_idx, dtype=np.int64),
        grid_size=round(n_positions**0.5),
        config=config,
        n_fit_images=int(n_images),
    )
