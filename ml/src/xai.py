"""Explainability module: attention weights + Captum Integrated Gradients.

Formats outputs strictly according to ``contracts/alert.schema.json``'s ``xai``
object: ``{"method", "top_tokens", "recommendation"}``.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn

from src.detector import HybridAttentionLSTMAutoencoder
from src.parser import tokenize_template
from src.sessionizer import SessionStep

CATEGORY_RECOMMENDATIONS: dict[str, str] = {
    "security_auth": "Inspect authentication logs, revoke suspicious sessions/tokens, and verify source IP allowlists.",
    "resource_exhaustion": "Check CPU, memory, and descriptor usage; scale capacity or investigate leaking processes.",
    "network_connectivity": "Verify upstream reachability, DNS resolution, TLS handshakes, and firewall rules.",
    "storage_io": "Inspect disk utilization, IOPS latency, mount health, and filesystem error counters.",
    "service_crash": "Capture stack traces/core dumps, review recent deployments, and confirm restart stability.",
    "novel_unknown": "Review the raw log sequence manually and label the alert to improve Stage 2 categorization.",
}


class _AnomalyScoreWrapper(nn.Module):
    """Wraps detector forward pass to return a scalar anomaly score per batch item."""

    def __init__(self, detector: HybridAttentionLSTMAutoencoder) -> None:
        super().__init__()
        self.detector = detector

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.detector(x)["anomaly_score"]


def _aggregate_tokens(
    window_steps: list[SessionStep],
    step_weights: list[float],
    max_tokens: int = 8,
) -> list[dict[str, float | str]]:
    """Attribute step importance scores across informative template tokens."""
    token_scores: dict[str, float] = {}
    for step, weight in zip(window_steps, step_weights, strict=False):
        tokens = tokenize_template(step.template)
        if not tokens:
            continue
        share = float(weight) / len(tokens)
        for token in tokens:
            token_scores[token] = token_scores.get(token, 0.0) + share

    ranked = sorted(token_scores.items(), key=lambda item: item[1], reverse=True)[:max_tokens]
    return [{"token": token, "weight": round(float(score), 6)} for token, score in ranked]


def _run_integrated_gradients(
    detector: HybridAttentionLSTMAutoencoder,
    window_tensor: torch.Tensor,
    n_steps: int = 8,
) -> list[float]:
    """Run Captum Integrated Gradients over detector input and reduce per timestep."""
    from captum.attr import IntegratedGradients

    wrapper = _AnomalyScoreWrapper(detector).eval()
    ig = IntegratedGradients(wrapper)
    baseline = torch.zeros_like(window_tensor)
    attributions = ig.attribute(
        window_tensor.detach().clone().requires_grad_(True),
        baselines=baseline,
        n_steps=n_steps,
    )
    step_importance = attributions.abs().sum(dim=-1).squeeze(0).detach().cpu()
    total = float(step_importance.sum().item())
    if total > 0.0:
        step_importance = step_importance / total
    return [float(v) for v in step_importance.tolist()]


def explain_alert(
    detector: HybridAttentionLSTMAutoencoder,
    window_tensor: torch.Tensor,
    window_steps: list[SessionStep],
    attn_weights: list[float],
    category: str,
    severity: str,
    use_captum: bool = True,
    ig_steps: int = 8,
    max_tokens: int = 8,
) -> dict[str, Any]:
    """Generate schema-conformant XAI metadata for a detected alert."""
    seq_len = window_tensor.size(1)
    start_idx = max(0, seq_len - len(window_steps))
    recommendation = CATEGORY_RECOMMENDATIONS.get(
        category,
        CATEGORY_RECOMMENDATIONS["novel_unknown"],
    )

    # Low-severity alerts use fast attention/heuristic attribution.
    method = "attention"
    full_step_weights = attn_weights

    if use_captum and severity in {"Medium", "High", "Critical"}:
        try:
            full_step_weights = _run_integrated_gradients(
                detector=detector,
                window_tensor=window_tensor,
                n_steps=ig_steps,
            )
            method = "captum_ig"
        except Exception:
            method = "attention"
            full_step_weights = attn_weights

    aligned_weights = full_step_weights[start_idx:]
    if not aligned_weights or sum(aligned_weights) <= 0.0:
        method = "heuristic"
        count = max(1, len(window_steps))
        aligned_weights = [1.0 / count] * len(window_steps)

    top_tokens = _aggregate_tokens(window_steps, aligned_weights, max_tokens=max_tokens)
    if not top_tokens and window_steps:
        fallback_tokens = tokenize_template(window_steps[-1].raw_message)[:max_tokens]
        weight = round(1.0 / max(1, len(fallback_tokens)), 6)
        top_tokens = [{"token": tok, "weight": weight} for tok in fallback_tokens]
        method = "heuristic"

    return {
        "method": method,
        "top_tokens": top_tokens,
        "recommendation": recommendation,
    }
