"""Shared fixtures.

Two tiers, deliberately:

* **unit** -- everything runs against a synthetic MVTec-shaped directory built in a
  tmpdir. No dataset, no GPU, no network. These must always pass.
* **integration** -- needs artifacts from the real Kaggle run. These *skip* rather
  than fail when ``artifacts/`` is empty, so ``pytest`` is green before the Kaggle
  run and strictly more informative after it.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = PROJECT_ROOT / "artifacts"

SYNTH_SIZE = 160
N_TRAIN = 24
N_TEST_GOOD = 6
N_TEST_DEFECT = 6
DEFECT_TYPE = "scratch"


def make_normal_image(seed: int, size: int = SYNTH_SIZE) -> np.ndarray:
    """A deterministic 'normal' texture: smooth gradient + fixed-variance speckle.

    The gradient gives the image spatial structure, which matters -- PaDiM models each
    patch position separately, so a spatially uniform noise image would make every
    position's Gaussian identical and the test would not distinguish patch-level
    modelling from global modelling.
    """
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:size, 0:size]
    base = (0.4 + 0.3 * (xx / size) + 0.2 * (yy / size)) * 255.0
    speckle = rng.normal(0.0, 6.0, size=(size, size))
    gray = np.clip(base + speckle, 0, 255)
    return np.stack([gray, gray * 0.95, gray * 0.9], axis=-1).astype(np.uint8)


def add_defect(image: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Paint a bright rectangular 'scratch' and return (image, binary mask)."""
    rng = np.random.default_rng(seed)
    size = image.shape[0]
    out = image.copy()
    mask = np.zeros((size, size), dtype=np.uint8)

    h = size // 8
    w = size // 3
    top = int(rng.integers(size // 4, size // 2))
    left = int(rng.integers(size // 6, size // 2))

    out[top : top + h, left : left + w] = 255
    mask[top : top + h, left : left + w] = 255
    return out, mask


def _save(array: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    mode = "L" if array.ndim == 2 else "RGB"
    Image.fromarray(array, mode=mode).save(path)


def build_synthetic_category(root: Path, category: str = "widget") -> Path:
    """Write a miniature but structurally exact MVTec category tree."""
    cat = root / category
    for i in range(N_TRAIN):
        _save(make_normal_image(seed=i), cat / "train" / "good" / f"{i:03d}.png")
    for i in range(N_TEST_GOOD):
        _save(make_normal_image(seed=1000 + i), cat / "test" / "good" / f"{i:03d}.png")
    for i in range(N_TEST_DEFECT):
        image, mask = add_defect(make_normal_image(seed=2000 + i), seed=2000 + i)
        _save(image, cat / "test" / DEFECT_TYPE / f"{i:03d}.png")
        _save(mask, cat / "ground_truth" / DEFECT_TYPE / f"{i:03d}_mask.png")
    return cat


@pytest.fixture(scope="session")
def synthetic_root(tmp_path_factory) -> Path:
    """Root containing a single synthetic category named ``widget``."""
    root = tmp_path_factory.mktemp("mvtec_synth")
    build_synthetic_category(root)
    return root


@pytest.fixture(scope="session")
def synthetic_category() -> str:
    return "widget"


@pytest.fixture(scope="session")
def small_config():
    """A cheap PaDiM config for tests: 16 channels instead of 100.

    24 synthetic training images cannot support a well-conditioned 100x100
    covariance. Shrinking d keeps the estimator honest rather than leaning on the
    epsilon ridge to paper over a rank-deficient fit.
    """
    from dataclasses import replace

    from visual_anomaly.config import DEFAULT_CONFIG

    return replace(DEFAULT_CONFIG, n_components=16, batch_size=8)


@pytest.fixture(scope="session")
def extractor(small_config):
    """Random-weight ResNet-18: keeps the suite offline and fast.

    PaDiM's machinery is fully exercisable without ImageNet semantics -- a bright
    rectangle perturbs random convolutional features just as it perturbs pretrained
    ones. The pretrained path is covered by a separate integration test.
    """
    from visual_anomaly.features import FeatureExtractor

    ext = FeatureExtractor(small_config, device="cpu", pretrained=False)
    yield ext
    ext.close()


@pytest.fixture(scope="session")
def synthetic_embeddings(extractor, synthetic_root, synthetic_category):
    """Embeddings for the synthetic category, computed once for the whole session."""
    from visual_anomaly.data.dataset import load_test_split, load_train_split

    train = load_train_split(synthetic_root, synthetic_category)
    test = load_test_split(synthetic_root, synthetic_category)
    return {
        "train_records": train,
        "test_records": test,
        "train": extractor.embed_records(train),
        "test": extractor.embed_records(test),
    }


@pytest.fixture(scope="session")
def local_artifacts(tmp_path_factory, synthetic_root, small_config):
    """A complete end-to-end run on the synthetic category.

    Produces a real artifacts tree -- model.npz, baseline.npz, metrics.json, manifest,
    sample overlays -- so the API and hand-off contracts can be tested without the
    Kaggle run. Random backbone weights, so the metrics inside are *not* reportable.
    """
    from visual_anomaly.config import Paths
    from visual_anomaly.train import run

    artifacts = tmp_path_factory.mktemp("artifacts")
    paths = Paths(data_dir=synthetic_root, artifacts_dir=artifacts)
    payload = run(
        categories=["widget"],
        config=small_config,
        paths=paths,
        device="cpu",
        pretrained=False,
    )
    return paths, payload


@pytest.fixture(scope="session")
def artifacts_dir() -> Path:
    """Real artifact directory, or skip. Populated by the Kaggle run."""
    if not (ARTIFACTS / "metrics.json").exists():
        pytest.skip("no artifacts/metrics.json; run the Kaggle notebook and unpack it first")
    return ARTIFACTS


@pytest.fixture(scope="session")
def real_metrics(artifacts_dir: Path) -> dict:
    import json

    return json.loads((artifacts_dir / "metrics.json").read_text(encoding="utf-8"))
