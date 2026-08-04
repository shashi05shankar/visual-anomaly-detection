"""Two extractors built the same way must produce the same features.

This is the property the whole train-on-Kaggle / serve-on-CPU split rests on: the
artifact is fitted in one process and scored in another, so anything non-deterministic
in the backbone silently invalidates every stored Gaussian.
"""

from __future__ import annotations

import pytest
import torch

from visual_anomaly.features import FeatureExtractor

pytestmark = pytest.mark.unit


def test_random_backbones_are_reproducible_across_instances(small_config):
    batch = torch.randn(2, 3, small_config.crop_size, small_config.crop_size)

    with FeatureExtractor(small_config, device="cpu", pretrained=False) as first:
        a = first.embed_batch(batch)
    with FeatureExtractor(small_config, device="cpu", pretrained=False) as second:
        b = second.embed_batch(batch)

    assert torch.equal(a, b)


def test_a_different_seed_gives_a_different_random_backbone(small_config):
    from dataclasses import replace

    batch = torch.randn(2, 3, small_config.crop_size, small_config.crop_size)
    with FeatureExtractor(small_config, device="cpu", pretrained=False) as first:
        a = first.embed_batch(batch)
    with FeatureExtractor(replace(small_config, seed=999), device="cpu", pretrained=False) as other:
        b = other.embed_batch(batch)

    assert not torch.equal(a, b)


def test_building_an_extractor_does_not_disturb_global_rng(small_config):
    """Seeding the random backbone must not silently reseed the caller's RNG."""
    torch.manual_seed(1234)
    expected = torch.randn(4)

    torch.manual_seed(1234)
    FeatureExtractor(small_config, device="cpu", pretrained=False).close()
    actual = torch.randn(4)

    assert torch.equal(expected, actual)
