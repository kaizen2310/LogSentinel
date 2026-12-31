"""Stage 1 anomaly detector: HybridAttentionLSTMAutoencoder.

Combines a single-log MLP autoencoder (point anomalies) with a bidirectional
LSTM + MultiheadAttention sequence autoencoder (contextual/sequence anomalies)
and a fusion head. Persists strictly via ``state_dict`` and JSON config using
``torch.load(..., weights_only=True)``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from pydantic import BaseModel, Field, model_validator


class DetectorConfig(BaseModel):
    """JSON-serializable architecture and scoring configuration."""

    input_dim: int = Field(default=386, ge=1, description="384 MiniLM + log1p(delta_t) + level")
    seq_len: int = Field(default=20, ge=1)
    point_hidden_dim: int = Field(default=128, ge=1)
    point_latent_dim: int = Field(default=32, ge=1)
    lstm_hidden_dim: int = Field(default=64, ge=1)
    lstm_num_layers: int = Field(default=1, ge=1)
    num_heads: int = Field(default=4, ge=1)
    seq_latent_dim: int = Field(default=64, ge=1)
    dropout: float = Field(default=0.1, ge=0.0, lt=1.0)
    point_weight: float = Field(default=0.35, ge=0.0)
    seq_weight: float = Field(default=0.35, ge=0.0)
    fused_weight: float = Field(default=0.30, ge=0.0)
    threshold: float = Field(default=0.5, ge=0.0)
    service_thresholds: dict[str, float] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _validate_heads_and_weights(self) -> DetectorConfig:
        bidir_dim = 2 * self.lstm_hidden_dim
        if bidir_dim % self.num_heads != 0:
            raise ValueError(
                f"2 * lstm_hidden_dim ({bidir_dim}) must be divisible by num_heads ({self.num_heads})"
            )
        if self.point_weight + self.seq_weight + self.fused_weight <= 0.0:
            raise ValueError("At least one score weight must be positive")
        return self

    def threshold_for_service(self, service: str | None = None) -> float:
        if service and service in self.service_thresholds:
            return self.service_thresholds[service]
        return self.threshold


class HybridAttentionLSTMAutoencoder(nn.Module):
    """Dual-branch autoencoder exposing point, sequence, and fused anomaly scores."""

    def __init__(self, config: DetectorConfig | None = None) -> None:
        super().__init__()
        self.config = config or DetectorConfig()
        c = self.config
        bidir_dim = 2 * c.lstm_hidden_dim
        lstm_dropout = c.dropout if c.lstm_num_layers > 1 else 0.0

        # Branch 1: Single-log MLP autoencoder (point anomaly branch).
        self.point_encoder = nn.Sequential(
            nn.Linear(c.input_dim, c.point_hidden_dim),
            nn.LayerNorm(c.point_hidden_dim),
            nn.GELU(),
            nn.Dropout(c.dropout),
            nn.Linear(c.point_hidden_dim, c.point_latent_dim),
            nn.LayerNorm(c.point_latent_dim),
            nn.GELU(),
        )
        self.point_decoder = nn.Sequential(
            nn.Linear(c.point_latent_dim, c.point_hidden_dim),
            nn.LayerNorm(c.point_hidden_dim),
            nn.GELU(),
            nn.Dropout(c.dropout),
            nn.Linear(c.point_hidden_dim, c.input_dim),
        )

        # Branch 2: BiLSTM + MultiheadAttention autoencoder (sequence anomaly branch).
        self.seq_encoder_lstm = nn.LSTM(
            input_size=c.input_dim,
            hidden_size=c.lstm_hidden_dim,
            num_layers=c.lstm_num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=lstm_dropout,
        )
        self.seq_attention = nn.MultiheadAttention(
            embed_dim=bidir_dim,
            num_heads=c.num_heads,
            dropout=c.dropout,
            batch_first=True,
        )
        self.seq_attn_norm = nn.LayerNorm(bidir_dim)
        self.attn_pool = nn.Linear(bidir_dim, 1)
        self.seq_bottleneck = nn.Sequential(
            nn.Linear(bidir_dim, c.seq_latent_dim),
            nn.LayerNorm(c.seq_latent_dim),
            nn.GELU(),
        )
        self.seq_decoder_lstm = nn.LSTM(
            input_size=c.seq_latent_dim,
            hidden_size=c.lstm_hidden_dim,
            num_layers=c.lstm_num_layers,
            batch_first=True,
            bidirectional=False,
            dropout=lstm_dropout,
        )
        self.seq_decoder_head = nn.Linear(c.lstm_hidden_dim, c.input_dim)

        # Fusion branch: joint reconstruction of the target (latest) event.
        fusion_in_dim = c.point_latent_dim + c.seq_latent_dim
        self.fusion_head = nn.Sequential(
            nn.Linear(fusion_in_dim, c.point_hidden_dim),
            nn.LayerNorm(c.point_hidden_dim),
            nn.GELU(),
            nn.Dropout(c.dropout),
            nn.Linear(c.point_hidden_dim, c.input_dim),
        )

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """Run both branches and return reconstructions, errors, and attention weights.

        Args:
            x: Tensor of shape ``(batch_size, seq_len, input_dim)``.

        Returns:
            Dictionary containing:
                - ``recon_point``: ``(B, input_dim)``
                - ``recon_seq``: ``(B, seq_len, input_dim)``
                - ``recon_fused``: ``(B, input_dim)``
                - ``point_error``: ``(B,)`` non-negative MSE for the latest event
                - ``seq_error``: ``(B,)`` non-negative MSE across the full sequence
                - ``fused_error``: ``(B,)`` non-negative MSE from fused latent
                - ``anomaly_score``: ``(B,)`` weighted combination of the three errors
                - ``attn_weights``: ``(B, seq_len)`` softmax weights summing to 1
        """
        if x.ndim != 3:
            raise ValueError(f"Expected 3D tensor (batch, seq_len, input_dim), got {tuple(x.shape)}")
        if x.size(-1) != self.config.input_dim:
            raise ValueError(
                f"Expected input_dim={self.config.input_dim}, got {x.size(-1)}"
            )

        target_event = x[:, -1, :]

        # Point branch.
        z_point = self.point_encoder(target_event)
        recon_point = self.point_decoder(z_point)

        # Sequence branch.
        lstm_out, _ = self.seq_encoder_lstm(x)
        attn_out, _ = self.seq_attention(lstm_out, lstm_out, lstm_out, need_weights=False)
        h_seq = self.seq_attn_norm(lstm_out + attn_out)

        attn_logits = self.attn_pool(h_seq).squeeze(-1)
        attn_weights = torch.softmax(attn_logits, dim=-1)
        context = torch.bmm(attn_weights.unsqueeze(1), h_seq).squeeze(1)

        z_seq = self.seq_bottleneck(context)
        seq_len = x.size(1)
        repeated_latent = z_seq.unsqueeze(1).expand(-1, seq_len, -1)
        dec_out, _ = self.seq_decoder_lstm(repeated_latent)
        recon_seq = self.seq_decoder_head(dec_out)

        # Fusion branch.
        z_fused = torch.cat([z_point, z_seq], dim=-1)
        recon_fused = self.fusion_head(z_fused)

        # Separate non-negative reconstruction errors.
        point_error = F.mse_loss(recon_point, target_event, reduction="none").mean(dim=-1)
        seq_error = F.mse_loss(recon_seq, x, reduction="none").mean(dim=(1, 2))
        fused_error = F.mse_loss(recon_fused, target_event, reduction="none").mean(dim=-1)

        c = self.config
        weight_sum = c.point_weight + c.seq_weight + c.fused_weight
        anomaly_score = (
            c.point_weight * point_error
            + c.seq_weight * seq_error
            + c.fused_weight * fused_error
        ) / weight_sum

        return {
            "recon_point": recon_point,
            "recon_seq": recon_seq,
            "recon_fused": recon_fused,
            "point_error": point_error,
            "seq_error": seq_error,
            "fused_error": fused_error,
            "anomaly_score": anomaly_score,
            "attn_weights": attn_weights,
        }

    def compute_loss(self, x: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Compute scalar reconstruction training loss alongside forward outputs."""
        outputs = self.forward(x)
        loss = (
            outputs["point_error"].mean()
            + outputs["seq_error"].mean()
            + outputs["fused_error"].mean()
        ) / 3.0
        return loss, outputs

    @torch.no_grad()
    def score(self, x: torch.Tensor, service: str | None = None) -> dict[str, Any]:
        """CPU-friendly inference helper returning Python scalars for a batch or single window."""
        was_training = self.training
        self.eval()
        try:
            outputs = self.forward(x)
            threshold = self.config.threshold_for_service(service)
            scores = outputs["anomaly_score"].detach().cpu()
            return {
                "point_error": outputs["point_error"].detach().cpu().tolist(),
                "seq_error": outputs["seq_error"].detach().cpu().tolist(),
                "fused_error": outputs["fused_error"].detach().cpu().tolist(),
                "anomaly_score": scores.tolist(),
                "is_anomaly": (scores >= threshold).tolist(),
                "threshold": threshold,
                "attn_weights": outputs["attn_weights"].detach().cpu().tolist(),
            }
        finally:
            if was_training:
                self.train()

    def save(self, weights_path: str | Path, config_path: str | Path) -> None:
        """Persist weights as ``state_dict`` and architecture/thresholds as JSON."""
        weights_file = Path(weights_path)
        config_file = Path(config_path)
        weights_file.parent.mkdir(parents=True, exist_ok=True)
        config_file.parent.mkdir(parents=True, exist_ok=True)

        torch.save(self.state_dict(), weights_file)
        config_file.write_text(self.config.model_dump_json(indent=2), encoding="utf-8")

    @classmethod
    def load(
        cls,
        weights_path: str | Path,
        config_path: str | Path,
        map_location: str | torch.device = "cpu",
    ) -> HybridAttentionLSTMAutoencoder:
        """Safely restore model from JSON config + ``state_dict`` with ``weights_only=True``."""
        raw_config = json.loads(Path(config_path).read_text(encoding="utf-8"))
        config = DetectorConfig.model_validate(raw_config)
        model = cls(config)
        state_dict = torch.load(weights_path, map_location=map_location, weights_only=True)
        model.load_state_dict(state_dict)
        model.eval()
        return model
