"""Stage 2 fault categorizer: lightweight PyTorch 2-layer MLP.

Classifies MiniLM embeddings across the 6 canonical fault categories defined in
``AGENTS.md`` and ``contracts/alert.schema.json``. Applies temperature-scaled
softmax and falls back to ``novel_unknown`` when ``max_prob < novelty_threshold``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from pydantic import BaseModel, Field, field_validator

CANONICAL_CATEGORIES: tuple[str, ...] = (
    "security_auth",
    "resource_exhaustion",
    "network_connectivity",
    "storage_io",
    "service_crash",
    "novel_unknown",
)
NOVELTY_CATEGORY = "novel_unknown"
DEFAULT_NOVELTY_THRESHOLD = 0.55


class CategorizerConfig(BaseModel):
    """JSON-serializable configuration for the Stage 2 MLP categorizer."""

    input_dim: int = Field(default=384, ge=1, description="Embedding dimension (all-MiniLM-L6-v2)")
    hidden_dim: int = Field(default=128, ge=1)
    dropout: float = Field(default=0.15, ge=0.0, lt=1.0)
    temperature: float = Field(default=1.0, gt=0.0)
    novelty_threshold: float = Field(default=DEFAULT_NOVELTY_THRESHOLD, ge=0.0, le=1.0)
    categories: list[str] = Field(default_factory=lambda: list(CANONICAL_CATEGORIES))

    @field_validator("categories")
    @classmethod
    def _validate_categories(cls, value: list[str]) -> list[str]:
        if len(value) != len(CANONICAL_CATEGORIES):
            raise ValueError(
                f"Expected {len(CANONICAL_CATEGORIES)} canonical categories, got {len(value)}"
            )
        if set(value) != set(CANONICAL_CATEGORIES):
            raise ValueError(
                f"Categories must exactly match {list(CANONICAL_CATEGORIES)}, got {value}"
            )
        return value


class FaultCategorizer(nn.Module):
    """2-layer MLP over MiniLM embeddings with temperature scaling and novelty fallback."""

    def __init__(self, config: CategorizerConfig | None = None) -> None:
        super().__init__()
        self.config = config or CategorizerConfig()
        c = self.config
        self.network = nn.Sequential(
            nn.Linear(c.input_dim, c.hidden_dim),
            nn.LayerNorm(c.hidden_dim),
            nn.GELU(),
            nn.Dropout(c.dropout),
            nn.Linear(c.hidden_dim, len(c.categories)),
        )

    def forward(self, embeddings: torch.Tensor) -> torch.Tensor:
        """Return raw class logits of shape ``(batch_size, num_categories)``."""
        if embeddings.ndim == 1:
            embeddings = embeddings.unsqueeze(0)
        if embeddings.ndim != 2 or embeddings.size(-1) != self.config.input_dim:
            raise ValueError(
                f"Expected shape (batch, {self.config.input_dim}), got {tuple(embeddings.shape)}"
            )
        return self.network(embeddings)

    def predict_proba(
        self,
        embeddings: torch.Tensor,
        temperature: float | None = None,
    ) -> torch.Tensor:
        """Compute temperature-scaled softmax probabilities."""
        temp = self.config.temperature if temperature is None else temperature
        if temp <= 0.0:
            raise ValueError(f"temperature must be > 0, got {temp}")
        logits = self.forward(embeddings)
        return torch.softmax(logits / temp, dim=-1)

    @torch.no_grad()
    def predict(
        self,
        embeddings: torch.Tensor,
        novelty_threshold: float | None = None,
        temperature: float | None = None,
    ) -> list[dict[str, Any]]:
        """Predict canonical category with ``novel_unknown`` fallback below threshold."""
        threshold = (
            self.config.novelty_threshold if novelty_threshold is None else novelty_threshold
        )
        was_training = self.training
        self.eval()
        try:
            probs = self.predict_proba(embeddings, temperature=temperature).detach().cpu()
            max_probs, pred_indices = probs.max(dim=-1)
            categories = self.config.categories

            results: list[dict[str, Any]] = []
            for row_idx in range(probs.size(0)):
                confidence = float(max_probs[row_idx].item())
                predicted_label = categories[int(pred_indices[row_idx].item())]
                is_novel = confidence < threshold
                final_category = NOVELTY_CATEGORY if is_novel else predicted_label
                results.append(
                    {
                        "category": final_category,
                        "category_confidence": confidence,
                        "raw_category": predicted_label,
                        "is_novel": is_novel,
                        "probs": {
                            cat: float(probs[row_idx, cat_idx].item())
                            for cat_idx, cat in enumerate(categories)
                        },
                    }
                )
            return results
        finally:
            if was_training:
                self.train()

    def save(self, weights_path: str | Path, config_path: str | Path) -> None:
        """Persist weights as ``state_dict`` and hyperparameters/labels as JSON."""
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
    ) -> FaultCategorizer:
        """Safely restore categorizer from JSON config + ``state_dict`` with ``weights_only=True``."""
        raw_config = json.loads(Path(config_path).read_text(encoding="utf-8"))
        config = CategorizerConfig.model_validate(raw_config)
        model = cls(config)
        state_dict = torch.load(weights_path, map_location=map_location, weights_only=True)
        model.load_state_dict(state_dict)
        model.eval()
        return model
