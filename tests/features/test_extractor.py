"""Backbone wrapper: shapes, freezing, resampling, determinism."""

from __future__ import annotations

import pytest
import torch

from visual_anomaly.features import FeatureExtractor, resolve_device

pytestmark = pytest.mark.unit


def test_embedding_shape_matches_config(extractor, small_config):
    batch = torch.randn(3, 3, small_config.crop_size, small_config.crop_size)
    embeddings = extractor.embed_batch(batch)
    assert embeddings.shape == (3, small_config.n_positions(), small_config.total_channels())


def test_backbone_is_frozen_and_in_eval_mode(extractor):
    assert not extractor.model.training
    assert all(not p.requires_grad for p in extractor.model.parameters())


def test_embeddings_carry_no_grad(extractor, small_config):
    batch = torch.randn(2, 3, small_config.crop_size, small_config.crop_size)
    assert not extractor.embed_batch(batch).requires_grad


def test_embedding_is_deterministic(extractor, small_config):
    batch = torch.randn(2, 3, small_config.crop_size, small_config.crop_size)
    first = extractor.embed_batch(batch)
    second = extractor.embed_batch(batch)
    assert torch.equal(first, second)


def test_batching_does_not_change_results(extractor, synthetic_embeddings):
    """Embedding in one batch or several must give identical numbers."""
    records = synthetic_embeddings["test_records"][:6]
    one_batch = extractor.embed_records(records, batch_size=64)
    many_batches = extractor.embed_records(records, batch_size=2)
    assert torch.allclose(one_batch, many_batches, atol=1e-5)


def test_channel_order_follows_config_layer_order(extractor, small_config):
    """Channels are concatenated layer1|layer2|layer3, in that order.

    The stored channel indices are meaningless if this order ever shifts, so pin it.
    """
    batch = torch.randn(1, 3, small_config.crop_size, small_config.crop_size)
    embeddings = extractor.embed_batch(batch)

    extractor._captured.clear()
    with torch.inference_mode():
        extractor.model(batch)
    layer1 = extractor._captured["layer1"]

    pooled = torch.nn.functional.adaptive_avg_pool2d(layer1, (28, 28))
    expected = pooled.reshape(1, 64, 784).permute(0, 2, 1)
    assert torch.allclose(embeddings[:, :, :64], expected, atol=1e-5)


def test_rejects_unknown_backbone(small_config):
    from dataclasses import replace

    with pytest.raises(ValueError, match="resnet18"):
        FeatureExtractor(replace(small_config, backbone="resnet50"), pretrained=False)


def test_resolve_device_honours_explicit_request():
    assert resolve_device("cpu") == torch.device("cpu")


def test_close_removes_hooks(small_config):
    ext = FeatureExtractor(small_config, device="cpu", pretrained=False)
    assert ext._handles
    ext.close()
    assert not ext._handles
