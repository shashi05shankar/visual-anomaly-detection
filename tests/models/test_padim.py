"""PaDiM: does it actually detect, does it localise, does it survive a round trip."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from sklearn.metrics import roc_auc_score

from visual_anomaly.data.transforms import load_mask
from visual_anomaly.models.padim import (
    ArtifactMismatchError,
    PadimModel,
    fit,
    gaussian_blur,
    select_channels,
)

pytestmark = pytest.mark.unit


@pytest.fixture(scope="module")
def fitted(synthetic_embeddings, small_config):
    return fit(synthetic_embeddings["train"], small_config)


# -- channel selection ---------------------------------------------------------


def test_channel_selection_is_deterministic():
    a = select_channels(448, 100, seed=42)
    b = select_channels(448, 100, seed=42)
    assert np.array_equal(a, b)
    assert not np.array_equal(a, select_channels(448, 100, seed=43))


def test_channel_selection_is_sorted_and_unique():
    idx = select_channels(448, 100, seed=0)
    assert idx.shape == (100,)
    assert len(set(idx.tolist())) == 100
    assert np.array_equal(idx, np.sort(idx))
    assert idx.max() < 448


def test_channel_selection_rejects_oversized_request():
    with pytest.raises(ValueError):
        select_channels(64, 100, seed=0)


# -- fitting -------------------------------------------------------------------


def test_fit_produces_expected_shapes(fitted, small_config):
    assert fitted.mu.shape == (small_config.n_positions(), small_config.n_components)
    assert fitted.chol.shape == (
        small_config.n_positions(),
        small_config.n_components,
        small_config.n_components,
    )
    assert fitted.grid_size == small_config.grid_size()
    assert fitted.n_fit_images == 24


def test_cholesky_factors_are_lower_triangular_with_positive_diagonal(fitted):
    upper = np.triu(fitted.chol, k=1)
    assert np.all(upper == 0.0)
    diagonals = np.diagonal(fitted.chol, axis1=1, axis2=2)
    assert np.all(diagonals > 0.0)


def test_cholesky_reconstructs_the_covariance(synthetic_embeddings, small_config, fitted):
    """L @ L.T must equal the regularised sample covariance at position 0."""
    embeddings = synthetic_embeddings["train"]
    selected = embeddings.index_select(2, torch.as_tensor(fitted.channel_idx))[:, 0, :].numpy()
    expected = np.cov(selected, rowvar=False) + small_config.cov_epsilon * np.eye(
        small_config.n_components
    )
    reconstructed = fitted.chol[0] @ fitted.chol[0].T
    assert np.allclose(reconstructed, expected, atol=1e-3)


def test_fit_rejects_bad_input(small_config):
    with pytest.raises(ValueError):
        fit(torch.randn(4, 784), small_config)
    with pytest.raises(ValueError):
        fit(torch.randn(1, 784, 448), small_config)


# -- detection (the behavioural test that matters) -----------------------------


def test_defective_images_score_higher_than_normal_ones(fitted, synthetic_embeddings):
    records = synthetic_embeddings["test_records"]
    scores = fitted.image_scores(synthetic_embeddings["test"]).numpy()
    labels = np.array([r.label for r in records])

    assert roc_auc_score(labels, scores) == 1.0
    assert scores[labels == 1].min() > scores[labels == 0].max()


def test_training_images_score_lower_than_defects(fitted, synthetic_embeddings):
    """Sanity floor: the images the Gaussians were fitted on must look normal."""
    train_scores = fitted.image_scores(synthetic_embeddings["train"]).numpy()
    test_scores = fitted.image_scores(synthetic_embeddings["test"]).numpy()
    labels = np.array([r.label for r in synthetic_embeddings["test_records"]])
    assert train_scores.max() < test_scores[labels == 1].min()


def test_anomaly_map_is_hotter_inside_the_defect(fitted, synthetic_embeddings):
    """Localisation, not just detection: the map must light up on the defect region."""
    records = synthetic_embeddings["test_records"]
    maps = fitted.anomaly_maps(synthetic_embeddings["test"]).numpy()

    for index, record in enumerate(records):
        if not record.is_anomalous:
            continue
        mask = load_mask(record.mask_path, fitted.config)
        inside = maps[index][mask == 1].mean()
        outside = maps[index][mask == 0].mean()
        assert inside > 3.0 * outside, f"{record.path.name}: in={inside:.2f} out={outside:.2f}"


def test_anomaly_map_peak_lands_on_or_beside_the_defect(fitted, synthetic_embeddings):
    """The peak may sit just outside the mask edge -- the map is blurred by design.

    Tolerance is exactly the smoothing sigma: a Gaussian of that width can pull the
    argmax off a hard mask boundary by about that much, and demanding pixel-exact
    containment would be testing the blur radius rather than the localisation.
    """
    from scipy import ndimage

    tolerance = fitted.config.smoothing_sigma
    records = synthetic_embeddings["test_records"]
    maps = fitted.anomaly_maps(synthetic_embeddings["test"]).numpy()

    for index, record in enumerate(records):
        if not record.is_anomalous:
            continue
        mask = load_mask(record.mask_path, fitted.config)
        distance_to_defect = ndimage.distance_transform_edt(1 - mask)
        peak = np.unravel_index(int(maps[index].argmax()), maps[index].shape)
        assert distance_to_defect[peak] <= tolerance, (
            f"{record.path.name}: peak is {distance_to_defect[peak]:.1f}px from the defect"
        )


def test_anomaly_map_shape_and_finiteness(fitted, synthetic_embeddings, small_config):
    maps = fitted.anomaly_maps(synthetic_embeddings["test"])
    n = synthetic_embeddings["test"].shape[0]
    assert maps.shape == (n, small_config.crop_size, small_config.crop_size)
    assert torch.isfinite(maps).all()
    assert (maps >= 0).all()


def test_score_is_the_map_maximum(fitted, synthetic_embeddings):
    scores, maps = fitted.predict(synthetic_embeddings["test"])
    assert torch.allclose(scores, maps.amax(dim=(1, 2)))


def test_position_count_mismatch_is_rejected(fitted):
    with pytest.raises(ValueError, match="patch positions"):
        fitted.image_scores(torch.randn(2, 100, 448))


# -- calibration ---------------------------------------------------------------


def test_calibration_sets_a_threshold_that_separates(fitted, synthetic_embeddings, small_config):
    from dataclasses import replace

    model = fit(synthetic_embeddings["train"][:18], small_config)
    model.calibrate(synthetic_embeddings["train"][18:])

    assert np.isfinite(model.threshold)
    assert model.n_calib_images == 6

    labels = np.array([r.label for r in synthetic_embeddings["test_records"]])
    scores = model.image_scores(synthetic_embeddings["test"])
    flags = model.is_anomalous(scores).numpy()
    assert flags[labels == 1].all()

    assert replace(small_config, threshold_percentile=99.0).threshold_percentile == 99.0


def test_scoring_without_calibration_raises(fitted, synthetic_embeddings):
    model = PadimModel(
        mu=fitted.mu,
        chol=fitted.chol,
        channel_idx=fitted.channel_idx,
        grid_size=fitted.grid_size,
        config=fitted.config,
    )
    with pytest.raises(ValueError, match="threshold"):
        model.is_anomalous(model.image_scores(synthetic_embeddings["test"]))


# -- persistence ---------------------------------------------------------------


def test_save_load_round_trip_is_exact(fitted, synthetic_embeddings, small_config, tmp_path: Path):
    fitted.calibrate(synthetic_embeddings["train"])
    path = fitted.save(tmp_path / "model.npz")
    reloaded = PadimModel.load(path, small_config)

    assert np.array_equal(reloaded.mu, fitted.mu)
    assert np.array_equal(reloaded.chol, fitted.chol)
    assert np.array_equal(reloaded.channel_idx, fitted.channel_idx)
    assert reloaded.threshold == fitted.threshold
    assert reloaded.n_fit_images == fitted.n_fit_images

    before = fitted.image_scores(synthetic_embeddings["test"])
    after = reloaded.image_scores(synthetic_embeddings["test"])
    assert torch.equal(before, after)


def test_packed_artifact_is_smaller_than_a_dense_one(fitted, tmp_path: Path):
    """Storing only the lower triangle must actually halve the file."""
    path = fitted.save(tmp_path / "model.npz")
    d = fitted.n_components
    dense_bytes = fitted.n_positions * d * d * 4
    assert path.stat().st_size < dense_bytes * 0.75


def test_load_rejects_a_config_mismatch(fitted, small_config, tmp_path: Path):
    from dataclasses import replace

    path = fitted.save(tmp_path / "model.npz")
    with pytest.raises(ArtifactMismatchError, match="n_components"):
        PadimModel.load(path, replace(small_config, n_components=32))
    with pytest.raises(ArtifactMismatchError, match="crop_size"):
        PadimModel.load(path, replace(small_config, crop_size=128))


def test_artifact_contains_no_pickle(fitted, tmp_path: Path):
    """allow_pickle=False must be sufficient to read it back."""
    path = fitted.save(tmp_path / "model.npz")
    with np.load(path, allow_pickle=False) as data:
        assert "chol_packed" in data


# -- smoothing -----------------------------------------------------------------


def test_gaussian_blur_preserves_shape_and_reduces_spikes():
    maps = torch.zeros(1, 32, 32)
    maps[0, 16, 16] = 100.0
    blurred = gaussian_blur(maps, sigma=2.0)

    assert blurred.shape == maps.shape
    assert blurred[0, 16, 16] < 100.0
    assert blurred[0, 16, 17] > 0.0
    assert blurred.sum() == pytest.approx(maps.sum(), rel=1e-3)


def test_zero_sigma_is_a_no_op():
    maps = torch.randn(2, 8, 8)
    assert torch.equal(gaussian_blur(maps, sigma=0.0), maps)
