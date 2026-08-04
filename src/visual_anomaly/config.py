"""Single source of truth for paths and model hyper-parameters.

Everything that has to agree between the Kaggle fitting run and local CPU serving
lives here. The values are also written into ``artifacts/manifest.json`` at fit time,
and inference refuses to load an artifact whose manifest disagrees with this module --
a silent mismatch (different backbone, different channel subsample) would produce
plausible-looking but meaningless anomaly scores.
"""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

#: Dataset root. Override with ``VA_DATA_DIR`` -- on Kaggle this points at
#: ``/kaggle/input/<dataset-slug>``.
DATA_DIR = Path(os.environ.get("VA_DATA_DIR", PROJECT_ROOT / "data"))

#: Where fitted models and metrics land. Override with ``VA_ARTIFACTS_DIR`` --
#: on Kaggle this is ``/kaggle/working/artifacts``.
ARTIFACTS_DIR = Path(os.environ.get("VA_ARTIFACTS_DIR", PROJECT_ROOT / "artifacts"))

MVTEC_DIRNAME = "mvtec_anomaly_detection"

#: The 15 MVTec AD categories, grouped as the dataset paper groups them. Textures
#: fail differently from objects (diffuse vs localised defects), so results are
#: reported split by group rather than as one average.
TEXTURE_CATEGORIES = ("carpet", "grid", "leather", "tile", "wood")
OBJECT_CATEGORIES = (
    "bottle",
    "cable",
    "capsule",
    "hazelnut",
    "metal_nut",
    "pill",
    "screw",
    "toothbrush",
    "transistor",
    "zipper",
)
MVTEC_CATEGORIES = TEXTURE_CATEGORIES + OBJECT_CATEGORIES

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


@dataclass(frozen=True)
class PadimConfig:
    """Hyper-parameters for the PaDiM scorer.

    The defaults are the ones the project actually ships; see README for why the
    28x28 grid is used instead of PaDiM's 56x56.
    """

    backbone: str = "resnet18"

    #: ResNet stages to concatenate. layer1/2/3 have strides 4/8/16, so at a 224px
    #: input they are 56x56, 28x28 and 14x14 with 64, 128 and 256 channels.
    layers: tuple[str, ...] = ("layer1", "layer2", "layer3")

    #: All stages are resampled onto this stage's grid before concatenation.
    #: layer2 -> 28x28 = 784 patch positions.
    grid_layer: str = "layer2"

    #: Random channel subsample size. PaDiM shows random selection beats PCA here.
    n_components: int = 100

    #: Seed for the channel subsample. Stored in the artifact; inference reuses the
    #: stored indices rather than re-drawing them.
    seed: int = 42

    resize: int = 256
    crop_size: int = 224

    #: Ridge added to each covariance so it is positive-definite and Cholesky-able.
    cov_epsilon: float = 0.01

    #: Fraction of train/good held out to calibrate the operating threshold. The
    #: Gaussians never see these images, so their scores are not optimistically low.
    calib_fraction: float = 0.1

    #: Operating threshold = this percentile of calibration-split image scores.
    threshold_percentile: float = 99.0

    #: Gaussian blur sigma in *output* pixels, applied after upsampling the distance
    #: grid to crop_size. Suppresses single-patch spikes. 4.0 is the PaDiM paper value.
    smoothing_sigma: float = 4.0

    batch_size: int = 32

    def total_channels(self) -> int:
        """Concatenated channel count before subsampling (448 for resnet18 l1-l3)."""
        return sum(_RESNET18_CHANNELS[name] for name in self.layers)

    def grid_size(self) -> int:
        """Side length of the patch grid (28 for layer2 at 224px)."""
        return self.crop_size // _RESNET18_STRIDES[self.grid_layer]

    def n_positions(self) -> int:
        return self.grid_size() ** 2

    def to_dict(self) -> dict:
        return asdict(self)


_RESNET18_CHANNELS = {"layer1": 64, "layer2": 128, "layer3": 256, "layer4": 512}
_RESNET18_STRIDES = {"layer1": 4, "layer2": 8, "layer3": 16, "layer4": 32}


@dataclass(frozen=True)
class Paths:
    """Resolved filesystem locations for one run."""

    data_dir: Path = field(default_factory=lambda: DATA_DIR)
    artifacts_dir: Path = field(default_factory=lambda: ARTIFACTS_DIR)

    def mvtec_root(self) -> Path:
        """MVTec root, tolerating both ``data/`` and ``data/mvtec_anomaly_detection/``.

        Kaggle mirrors unpack inconsistently: some put the categories at the dataset
        root, others nest them one level down. Rather than making the caller care,
        probe for a known category directory.
        """
        nested = self.data_dir / MVTEC_DIRNAME
        if (nested / "bottle").is_dir():
            return nested
        return self.data_dir

    def category_dir(self, category: str) -> Path:
        return self.mvtec_root() / category

    def model_path(self, category: str) -> Path:
        return self.artifacts_dir / category / "model.npz"

    def metrics_path(self) -> Path:
        return self.artifacts_dir / "metrics.json"

    def manifest_path(self) -> Path:
        return self.artifacts_dir / "manifest.json"

    def samples_dir(self) -> Path:
        return self.artifacts_dir / "samples"


DEFAULT_CONFIG = PadimConfig()
DEFAULT_PATHS = Paths()
