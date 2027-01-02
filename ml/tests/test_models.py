"""Unit tests for LogSentinel v2 Stage 1 detector and Stage 2 categorizer."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from src.categorizer import (
    CANONICAL_CATEGORIES,
    DEFAULT_NOVELTY_THRESHOLD,
    NOVELTY_CATEGORY,
    CategorizerConfig,
    FaultCategorizer,
)
from src.detector import DetectorConfig, HybridAttentionLSTMAutoencoder


def test_detector_forward_shapes_and_non_negative_errors() -> None:
    torch.manual_seed(0)
    cfg = DetectorConfig(input_dim=386, seq_len=12, lstm_hidden_dim=32, num_heads=4)
    model = HybridAttentionLSTMAutoencoder(cfg).eval()
    x = torch.randn(5, 12, 386)

    out = model(x)

    assert out["recon_point"].shape == (5, 386)
    assert out["recon_seq"].shape == (5, 12, 386)
    assert out["recon_fused"].shape == (5, 386)
    assert out["point_error"].shape == (5,)
    assert out["seq_error"].shape == (5,)
    assert out["fused_error"].shape == (5,)
    assert out["anomaly_score"].shape == (5,)
    assert out["attn_weights"].shape == (5, 12)

    assert torch.all(out["point_error"] >= 0)
    assert torch.all(out["seq_error"] >= 0)
    assert torch.all(out["fused_error"] >= 0)
    assert torch.all(out["anomaly_score"] >= 0)
    assert torch.allclose(out["attn_weights"].sum(dim=-1), torch.ones(5), atol=1e-5)


def test_detector_exposes_distinct_point_and_seq_errors() -> None:
    torch.manual_seed(7)
    cfg = DetectorConfig(input_dim=16, seq_len=6, point_hidden_dim=32, point_latent_dim=8, lstm_hidden_dim=16, num_heads=4, seq_latent_dim=8)
    model = HybridAttentionLSTMAutoencoder(cfg).eval()
    base = torch.randn(2, 6, 16)

    # Perturb only the earlier sequence event: seq_error changes, point_error stays identical.
    perturbed_early = base.clone()
    perturbed_early[:, 0, :] += 10.0

    out_base = model(base)
    out_early = model(perturbed_early)

    assert torch.allclose(out_base["point_error"], out_early["point_error"], atol=1e-6)
    assert not torch.allclose(out_base["seq_error"], out_early["seq_error"])
    assert not torch.allclose(out_base["anomaly_score"], out_early["anomaly_score"])


def test_detector_compute_loss_backprops() -> None:
    cfg = DetectorConfig(input_dim=16, seq_len=5, point_hidden_dim=16, point_latent_dim=8, lstm_hidden_dim=8, num_heads=4, seq_latent_dim=8)
    model = HybridAttentionLSTMAutoencoder(cfg)
    x = torch.randn(4, 5, 16)

    loss, _ = model.compute_loss(x)
    assert loss.ndim == 0
    assert torch.isfinite(loss)
    loss.backward()
    assert any(p.grad is not None for p in model.parameters())


def test_detector_service_threshold_override() -> None:
    cfg = DetectorConfig(
        input_dim=16,
        seq_len=4,
        point_hidden_dim=16,
        point_latent_dim=8,
        lstm_hidden_dim=8,
        num_heads=4,
        seq_latent_dim=8,
        threshold=100.0,
        service_thresholds={"nova-compute": 0.0},
    )
    model = HybridAttentionLSTMAutoencoder(cfg).eval()
    x = torch.randn(2, 4, 16)

    default_res = model.score(x, service="unknown-service")
    svc_res = model.score(x, service="nova-compute")

    assert default_res["is_anomaly"] == [False, False]
    assert svc_res["is_anomaly"] == [True, True]


def test_detector_config_validation() -> None:
    with pytest.raises(ValueError, match="divisible by num_heads"):
        DetectorConfig(lstm_hidden_dim=15, num_heads=4)
    with pytest.raises(ValueError, match="positive"):
        DetectorConfig(
            point_weight=0.0,
            seq_weight=0.0,
            fused_weight=0.0,
            next_event_weight=0.0,
        )


def test_detector_save_load_round_trip_weights_only(tmp_path: Path) -> None:
    torch.manual_seed(42)
    cfg = DetectorConfig(input_dim=16, seq_len=5, point_hidden_dim=16, point_latent_dim=8, lstm_hidden_dim=8, num_heads=4, seq_latent_dim=8)
    model = HybridAttentionLSTMAutoencoder(cfg).eval()

    weights_path = tmp_path / "detector.pt"
    config_path = tmp_path / "detector_config.json"
    model.save(weights_path, config_path)

    # Confirm raw weights load safely with weights_only=True.
    raw_state = torch.load(weights_path, map_location="cpu", weights_only=True)
    assert isinstance(raw_state, dict)

    restored = HybridAttentionLSTMAutoencoder.load(weights_path, config_path, map_location="cpu")
    x = torch.randn(3, 5, 16)
    with torch.no_grad():
        orig_out = model(x)
        rest_out = restored(x)

    assert torch.allclose(orig_out["point_error"], rest_out["point_error"], atol=1e-6)
    assert torch.allclose(orig_out["seq_error"], rest_out["seq_error"], atol=1e-6)
    assert torch.allclose(orig_out["anomaly_score"], rest_out["anomaly_score"], atol=1e-6)


def test_categorizer_canonical_categories_and_novelty_fallback() -> None:
    assert len(CANONICAL_CATEGORIES) == 6
    assert DEFAULT_NOVELTY_THRESHOLD == 0.55

    cfg = CategorizerConfig(input_dim=384, hidden_dim=64, novelty_threshold=0.55)
    model = FaultCategorizer(cfg).eval()

    # Zero out final layer so softmax is uniform (1/6 ~= 0.167 < 0.55) -> novel_unknown.
    with torch.no_grad():
        model.network[-1].weight.zero_()
        model.network[-1].bias.zero_()

    emb = torch.randn(2, 384)
    novel_preds = model.predict(emb)
    assert len(novel_preds) == 2
    for pred in novel_preds:
        assert pred["category"] == NOVELTY_CATEGORY
        assert pred["is_novel"] is True
        assert pred["category_confidence"] == pytest.approx(1.0 / 6.0, abs=1e-5)

    # Bias strongly toward storage_io -> high confidence -> storage_io.
    storage_idx = CANONICAL_CATEGORIES.index("storage_io")
    with torch.no_grad():
        model.network[-1].bias[storage_idx] = 10.0

    confident_preds = model.predict(emb)
    for pred in confident_preds:
        assert pred["category"] == "storage_io"
        assert pred["is_novel"] is False
        assert pred["category_confidence"] > 0.99


def test_categorizer_save_load_round_trip_weights_only(tmp_path: Path) -> None:
    torch.manual_seed(99)
    cfg = CategorizerConfig(input_dim=384, hidden_dim=64, temperature=1.2, novelty_threshold=0.55)
    model = FaultCategorizer(cfg).eval()

    weights_path = tmp_path / "categorizer.pt"
    config_path = tmp_path / "categorizer_config.json"
    model.save(weights_path, config_path)

    raw_state = torch.load(weights_path, map_location="cpu", weights_only=True)
    assert isinstance(raw_state, dict)

    restored = FaultCategorizer.load(weights_path, config_path, map_location="cpu")
    emb = torch.randn(4, 384)
    with torch.no_grad():
        assert torch.allclose(model(emb), restored(emb), atol=1e-6)
        assert torch.allclose(model.predict_proba(emb), restored.predict_proba(emb), atol=1e-6)
