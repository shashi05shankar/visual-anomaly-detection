"""Config invariants that the rest of the pipeline silently depends on."""

from __future__ import annotations

from pathlib import Path

import pytest

from visual_anomaly.config import (
    MVTEC_CATEGORIES,
    OBJECT_CATEGORIES,
    TEXTURE_CATEGORIES,
    PadimConfig,
    Paths,
)

pytestmark = pytest.mark.unit


def test_fifteen_distinct_categories():
    assert len(MVTEC_CATEGORIES) == 15
    assert len(set(MVTEC_CATEGORIES)) == 15
    assert set(TEXTURE_CATEGORIES).isdisjoint(OBJECT_CATEGORIES)


def test_default_geometry_is_the_28x28_grid():
    config = PadimConfig()
    assert config.grid_size() == 28
    assert config.n_positions() == 784
    assert config.total_channels() == 448  # 64 + 128 + 256


def test_grid_layer_must_be_one_of_the_hooked_layers():
    config = PadimConfig()
    assert config.grid_layer in config.layers


def test_config_is_frozen_and_serialisable():
    config = PadimConfig()
    with pytest.raises(AttributeError):
        config.n_components = 7  # type: ignore[misc]
    assert config.to_dict()["backbone"] == "resnet18"
    assert config.to_dict()["layers"] == ("layer1", "layer2", "layer3")


def test_paths_detect_nested_mvtec_layout(tmp_path: Path):
    """Kaggle mirrors nest categories one level down; both layouts must resolve."""
    flat = Paths(data_dir=tmp_path / "flat", artifacts_dir=tmp_path / "a")
    (flat.data_dir / "bottle").mkdir(parents=True)
    assert flat.mvtec_root() == flat.data_dir

    nested = Paths(data_dir=tmp_path / "nested", artifacts_dir=tmp_path / "a")
    (nested.data_dir / "mvtec_anomaly_detection" / "bottle").mkdir(parents=True)
    assert nested.mvtec_root() == nested.data_dir / "mvtec_anomaly_detection"


def test_artifact_paths(tmp_path: Path):
    paths = Paths(data_dir=tmp_path / "d", artifacts_dir=tmp_path / "a")
    assert paths.model_path("bottle") == tmp_path / "a" / "bottle" / "model.npz"
    assert paths.metrics_path() == tmp_path / "a" / "metrics.json"
    assert paths.manifest_path() == tmp_path / "a" / "manifest.json"
