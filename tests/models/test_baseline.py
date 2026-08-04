"""The global-pooled baseline, and the comparison that justifies PaDiM."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from visual_anomaly.models.baseline import GlobalMahalanobis, fit_baseline
from visual_anomaly.models.padim import fit

pytestmark = pytest.mark.unit


@pytest.fixture(scope="module")
def baseline(synthetic_embeddings, small_config):
    return fit_baseline(synthetic_embeddings["train"], small_config)


def test_pooling_collapses_positions(synthetic_embeddings):
    embeddings = synthetic_embeddings["train"]
    pooled = GlobalMahalanobis.pool(embeddings)
    assert pooled.shape == (embeddings.shape[0], embeddings.shape[2])


def test_baseline_shapes(baseline, small_config):
    assert baseline.mu.shape == (small_config.n_components,)
    assert baseline.chol.shape == (small_config.n_components, small_config.n_components)


def test_baseline_produces_one_score_per_image(baseline, synthetic_embeddings):
    scores = baseline.image_scores(synthetic_embeddings["test"])
    assert scores.shape == (synthetic_embeddings["test"].shape[0],)
    assert torch.isfinite(scores).all()
    assert (scores >= 0).all()


def test_baseline_uses_the_same_channels_as_padim(synthetic_embeddings, small_config, baseline):
    """Identical subsample, so any AUROC gap is spatial modelling and nothing else."""
    padim = fit(synthetic_embeddings["train"], small_config)
    assert np.array_equal(baseline.channel_idx, padim.channel_idx)


def test_baseline_is_not_a_strawman(baseline, synthetic_embeddings):
    """It must at least rank defects above normals on an easy synthetic case.

    If the baseline scored at chance, the PaDiM-vs-baseline comparison in the README
    would be meaningless -- a broken baseline makes anything look good.
    """
    from sklearn.metrics import roc_auc_score

    labels = np.array([r.label for r in synthetic_embeddings["test_records"]])
    scores = baseline.image_scores(synthetic_embeddings["test"]).numpy()
    assert roc_auc_score(labels, scores) > 0.5


def test_baseline_has_no_spatial_map(baseline):
    assert not hasattr(baseline, "anomaly_maps")


def test_baseline_round_trip(baseline, synthetic_embeddings, small_config, tmp_path: Path):
    baseline.calibrate(synthetic_embeddings["train"])
    path = baseline.save(tmp_path / "baseline.npz")
    reloaded = GlobalMahalanobis.load(path, small_config)

    assert np.array_equal(reloaded.mu, baseline.mu)
    assert np.array_equal(reloaded.chol, baseline.chol)
    assert reloaded.threshold == baseline.threshold
    assert torch.equal(
        reloaded.image_scores(synthetic_embeddings["test"]),
        baseline.image_scores(synthetic_embeddings["test"]),
    )


def test_baseline_rejects_bad_input(small_config):
    with pytest.raises(ValueError):
        fit_baseline(torch.randn(4, 448), small_config)
    with pytest.raises(ValueError):
        fit_baseline(torch.randn(1, 784, 448), small_config)
