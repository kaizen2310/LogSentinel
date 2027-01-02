"""Stage 1 anomaly detector: HybridAttentionLSTMAutoencoder (v3).

Drop-in, backward-compatible upgrade for ``ml/src/detector.py``.
Combines:
1. Single-log MLP autoencoder (point anomaly branch).
2. BiLSTM + MultiheadAttention autoencoder with **padding masking** (sequence branch).
3. Fusion head combining point + sequence latents.
4. **NEW v3 Next-Event Prediction Head** (DeepLog/LogAnomaly-style, vocabulary-free):
   Encodes only causal history ``x[:, :-1, :]`` and predicts the L2-normalized MiniLM
   embedding of the latest event ``x[:, -1, :-2]``. Measures ``1 - cos(pred, actual)``
   (non-negative, bounded ``[0, 2]``). Catches missing/reordered normal ``INFO`` steps
   on HDFS blocks without requiring any fixed template vocabulary.

Persists strictly via ``state_dict`` and JSON config using ``torch.load(..., weights_only=True)``.
Zero changes needed to ``sessionizer.py``.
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

    input_dim: int = Field(default=386, ge=1, description="384 MiniLM + scaled delta_t + level")
    seq_len: int = Field(default=20, ge=1)
    point_hidden_dim: int = Field(default=128, ge=1)
    point_latent_dim: int = Field(default=32, ge=1)
    lstm_hidden_dim: int = Field(default=64, ge=1)
    lstm_num_layers: int = Field(default=1, ge=1)
    num_heads: int = Field(default=4, ge=1)
    seq_latent_dim: int = Field(default=64, ge=1)
    dropout: float = Field(default=0.1, ge=0.0, lt=1.0)
    # Branch score weights
    point_weight: float = Field(default=0.25, ge=0.0)
    seq_weight: float = Field(default=0.20, ge=0.0)
    fused_weight: float = Field(default=0.25, ge=0.0)
    next_event_weight: float = Field(
        default=0.30,
        ge=0.0,
        description="Weight for causal next-event cosine prediction error (v3).",
    )
    # v2/v3 training upgrades
    mask_padding: bool = Field(default=True)
    use_balanced_loss: bool = Field(default=True)
    emb_mse_weight: float = Field(default=0.80, ge=0.0)
    dt_mse_weight: float = Field(default=0.10, ge=0.0)
    level_mse_weight: float = Field(default=0.10, ge=0.0)
    denoise_std: float = Field(default=0.05, ge=0.0)
    use_next_event_head: bool = Field(default=True)
    next_event_loss_scale: float = Field(
        default=0.05,
        gt=0.0,
        description="Balances cosine distance (~0.1-1.0) against MSE (~0.001) during training.",
    )
    threshold: float = Field(default=0.5, ge=0.0)
    service_thresholds: dict[str, float] = Field(default_factory=dict)
    dataset_thresholds: dict[str, float] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _validate_heads_and_weights(self) -> DetectorConfig:
        bidir_dim = 2 * self.lstm_hidden_dim
        if bidir_dim % self.num_heads != 0:
            raise ValueError(
                f"2 * lstm_hidden_dim ({bidir_dim}) must be divisible by num_heads ({self.num_heads})"
            )
        total_w = self.point_weight + self.seq_weight + self.fused_weight + self.next_event_weight
        if total_w <= 0.0:
            raise ValueError("At least one score weight must be positive")
        return self

    def threshold_for_service(self, service: str | None = None, dataset: str | None = None) -> float:
        if service and service in self.service_thresholds:
            return self.service_thresholds[service]
        if dataset and dataset in self.dataset_thresholds:
            return self.dataset_thresholds[dataset]
        # Prefix-based fallback for Loghub services when dataset isn't passed explicitly
        if service:
            if service.startswith("bgl.") and "bgl" in self.dataset_thresholds:
                return self.dataset_thresholds["bgl"]
            if service.startswith("dfs.") and "hdfs_v1" in self.dataset_thresholds:
                return self.dataset_thresholds["hdfs_v1"]
            if service.startswith(("nova.", "keystone", "oslo_", "neutron.", "cinder.")) and "openstack" in self.dataset_thresholds:
                return self.dataset_thresholds["openstack"]
        return self.threshold


class HybridAttentionLSTMAutoencoder(nn.Module):
    """Dual-branch autoencoder + causal next-event embedding predictor (v3)."""

    def __init__(self, config: DetectorConfig | None = None) -> None:
        super().__init__()
        self.config = config or DetectorConfig()
        c = self.config
        bidir_dim = 2 * c.lstm_hidden_dim
        lstm_dropout = c.dropout if c.lstm_num_layers > 1 else 0.0
        self.embed_dim = max(1, c.input_dim - 2) if c.input_dim > 2 else c.input_dim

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

        # Branch 3 (v3): Causal next-event embedding predictor (strictly uses x[:, :-1, :]).
        if c.use_next_event_head:
            self.next_event_lstm = nn.LSTM(
                input_size=c.input_dim,
                hidden_size=c.lstm_hidden_dim,
                num_layers=c.lstm_num_layers,
                batch_first=True,
                bidirectional=False,
                dropout=lstm_dropout,
            )
            self.next_event_head = nn.Sequential(
                nn.Linear(c.lstm_hidden_dim, c.point_hidden_dim),
                nn.LayerNorm(c.point_hidden_dim),
                nn.GELU(),
                nn.Dropout(c.dropout),
                nn.Linear(c.point_hidden_dim, self.embed_dim),
            )
        else:
            self.next_event_lstm = None
            self.next_event_head = None

    def _compute_feature_mse_2d(self, recon: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        sq = (recon - target) ** 2
        c = self.config
        if not c.use_balanced_loss or c.input_dim <= 2:
            return sq.mean(dim=-1)
        emb_mse = sq[:, :-2].mean(dim=-1)
        dt_mse = sq[:, -2]
        lvl_mse = sq[:, -1]
        w_sum = c.emb_mse_weight + c.dt_mse_weight + c.level_mse_weight
        return (
            c.emb_mse_weight * emb_mse
            + c.dt_mse_weight * dt_mse
            + c.level_mse_weight * lvl_mse
        ) / w_sum

    def _compute_feature_mse_3d(
        self,
        recon: torch.Tensor,
        target: torch.Tensor,
        valid_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        sq = (recon - target) ** 2
        c = self.config
        if not c.use_balanced_loss or c.input_dim <= 2:
            step_mse = sq.mean(dim=-1)
        else:
            emb_mse = sq[:, :, :-2].mean(dim=-1)
            dt_mse = sq[:, :, -2]
            lvl_mse = sq[:, :, -1]
            w_sum = c.emb_mse_weight + c.dt_mse_weight + c.level_mse_weight
            step_mse = (
                c.emb_mse_weight * emb_mse
                + c.dt_mse_weight * dt_mse
                + c.level_mse_weight * lvl_mse
            ) / w_sum

        if valid_mask is None:
            return step_mse.mean(dim=1)
        mask_f = valid_mask.to(dtype=step_mse.dtype)
        return (step_mse * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp(min=1.0)

    def forward(
        self,
        x: torch.Tensor,
        *,
        _noisy_input: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        if x.ndim != 3:
            raise ValueError(f"Expected 3D tensor (batch, seq_len, input_dim), got {tuple(x.shape)}")
        if x.size(-1) != self.config.input_dim:
            raise ValueError(f"Expected input_dim={self.config.input_dim}, got {x.size(-1)}")

        c = self.config
        x_in = x if _noisy_input is None else _noisy_input

        valid_mask: torch.Tensor | None = None
        if c.mask_padding:
            vm = x.abs().sum(dim=-1) > 1e-8
            all_empty = ~vm.any(dim=1)
            if all_empty.any():
                vm = vm.clone()
                vm[all_empty, -1] = True
            valid_mask = vm

        target_event = x[:, -1, :]
        input_event = x_in[:, -1, :]

        # Point branch.
        z_point = self.point_encoder(input_event)
        recon_point = self.point_decoder(z_point)

        # Sequence branch.
        lstm_out, _ = self.seq_encoder_lstm(x_in)
        kpm = (~valid_mask) if valid_mask is not None else None
        attn_out, _ = self.seq_attention(
            lstm_out, lstm_out, lstm_out,
            key_padding_mask=kpm,
            need_weights=False,
        )
        h_seq = self.seq_attn_norm(lstm_out + attn_out)

        attn_logits = self.attn_pool(h_seq).squeeze(-1)
        if valid_mask is not None:
            attn_logits = attn_logits.masked_fill(~valid_mask, torch.finfo(attn_logits.dtype).min)
        attn_weights = torch.softmax(attn_logits.float(), dim=-1).to(dtype=h_seq.dtype)
        context = torch.bmm(attn_weights.unsqueeze(1), h_seq).squeeze(1)

        z_seq = self.seq_bottleneck(context)
        repeated_latent = z_seq.unsqueeze(1).expand(-1, x.size(1), -1)
        dec_out, _ = self.seq_decoder_lstm(repeated_latent)
        recon_seq = self.seq_decoder_head(dec_out)

        # Fusion branch.
        z_fused = torch.cat([z_point, z_seq], dim=-1)
        recon_fused = self.fusion_head(z_fused)

        # Reconstruction errors.
        point_error = self._compute_feature_mse_2d(recon_point, target_event)
        seq_error = self._compute_feature_mse_3d(recon_seq, x, valid_mask)
        fused_error = self._compute_feature_mse_2d(recon_fused, target_event)

        # Causal next-event embedding prediction error (0 if window has no history or head disabled).
        if self.next_event_lstm is not None and self.next_event_head is not None and x.size(1) > 1:
            hist = x_in[:, :-1, :]
            _, (h_n, _) = self.next_event_lstm(hist)
            pred_emb = self.next_event_head(h_n[-1])
            true_emb = target_event[:, :self.embed_dim]
            cos_sim = F.cosine_similarity(pred_emb, true_emb, dim=-1, eps=1e-8)
            next_err_raw = (1.0 - cos_sim).clamp(min=0.0, max=2.0)
            # Only score steps that actually have >= 1 non-padded history event.
            has_hist = (x[:, :-1, :].abs().sum(dim=(1, 2)) > 1e-8).to(dtype=next_err_raw.dtype)
            next_event_error = next_err_raw * has_hist
        else:
            next_event_error = torch.zeros_like(point_error)

        w_next = c.next_event_weight if c.use_next_event_head else 0.0
        w_sum = c.point_weight + c.seq_weight + c.fused_weight + w_next
        anomaly_score = (
            c.point_weight * point_error
            + c.seq_weight * seq_error
            + c.fused_weight * fused_error
            + w_next * (next_event_error * c.next_event_loss_scale)
        ) / max(1e-8, w_sum)

        return {
            "recon_point": recon_point,
            "recon_seq": recon_seq,
            "recon_fused": recon_fused,
            "point_error": point_error,
            "seq_error": seq_error,
            "fused_error": fused_error,
            "next_event_error": next_event_error,
            "anomaly_score": anomaly_score,
            "attn_weights": attn_weights,
        }

    def compute_loss(self, x: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        noisy_x: torch.Tensor | None = None
        if self.training and self.config.denoise_std > 0.0:
            noise = torch.randn_like(x) * self.config.denoise_std
            if self.config.mask_padding:
                valid = (x.abs().sum(dim=-1, keepdim=True) > 1e-8).to(dtype=x.dtype)
                noise = noise * valid
            noisy_x = x + noise
        outputs = self.forward(x, _noisy_input=noisy_x)
        recon_loss = (
            outputs["point_error"].mean()
            + outputs["seq_error"].mean()
            + outputs["fused_error"].mean()
        ) / 3.0
        if self.config.use_next_event_head and self.next_event_lstm is not None:
            loss = recon_loss + self.config.next_event_loss_scale * outputs["next_event_error"].mean()
        else:
            loss = recon_loss
        return loss, outputs

    @torch.no_grad()
    def score(self, x: torch.Tensor, service: str | None = None, dataset: str | None = None) -> dict[str, Any]:
        was_training = self.training
        self.eval()
        try:
            outputs = self.forward(x)
            threshold = self.config.threshold_for_service(service, dataset=dataset)
            scores = outputs["anomaly_score"].detach().cpu()
            return {
                "point_error": outputs["point_error"].detach().cpu().tolist(),
                "seq_error": outputs["seq_error"].detach().cpu().tolist(),
                "fused_error": outputs["fused_error"].detach().cpu().tolist(),
                "next_event_error": outputs["next_event_error"].detach().cpu().tolist(),
                "anomaly_score": scores.tolist(),
                "is_anomaly": (scores >= threshold).tolist(),
                "threshold": threshold,
                "attn_weights": outputs["attn_weights"].detach().cpu().tolist(),
            }
        finally:
            if was_training:
                self.train()

    def save(self, weights_path: str | Path, config_path: str | Path) -> None:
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
        raw_config = json.loads(Path(config_path).read_text(encoding="utf-8"))
        config = DetectorConfig.model_validate(raw_config)
        model = cls(config)
        state_dict = torch.load(weights_path, map_location=map_location, weights_only=True)
        model.load_state_dict(state_dict)
        model.eval()
        return model