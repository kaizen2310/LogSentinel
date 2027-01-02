"""CLI script to fine-tune the legacy v4 Stage 2 FaultCategorizer MLP from analyst feedback.

NOTE: This updates ``categorizer.pt`` (legacy v4 PyTorch MLP), NOT v5.1's
``stage2_logreg.joblib``. Includes verdict-filtered fetching (bypasses the
50-newest default cap), automatic ``.bak`` backup, and a single-class
collapse guard.
"""

from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path
from typing import Any

import requests
import torch
import torch.nn as nn
from dotenv import load_dotenv

from src.categorizer import (
    CANONICAL_CATEGORIES,
    DEFAULT_NOVELTY_THRESHOLD,
    NOVELTY_CATEGORY,
    CategorizerConfig,
    FaultCategorizer,
)
from src.encoder import TemplateEncoder
from src.parser import hash_template

# Load root .env first (shared monorepo config), then optional ml/.env
_ML_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(_ML_ROOT.parent / ".env", override=False)
load_dotenv(_ML_ROOT / ".env", override=False)


def fetch_labeled_alerts(
    backend_url: str,
    api_key: str,
    timeout_sec: float = 15.0,
    limit_per_verdict: int = 200,
) -> list[dict[str, Any]]:
    """Fetch analyst-labeled alerts directly via ``verdict`` queries."""
    url = f"{backend_url.rstrip('/')}/api/logs"
    headers = {"X-API-Key": api_key}
    records: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    for verdict in ("confirmed", "false_positive"):
        response = requests.get(
            url,
            headers=headers,
            params={"verdict": verdict, "limit": limit_per_verdict},
            timeout=timeout_sec,
        )
        response.raise_for_status()
        payload = response.json()

        if isinstance(payload, list):
            batch = payload
        elif isinstance(payload, dict):
            batch = []
            for key in ("alerts", "logs", "data", "items"):
                candidate = payload.get(key)
                if isinstance(candidate, list):
                    batch = candidate
                    break
        else:
            batch = []

        for rec in batch:
            if not isinstance(rec, dict) or rec.get("analyst_verdict") is None:
                continue
            rec_id = str(rec.get("_id") or rec.get("id") or "")
            if rec_id and rec_id in seen_ids:
                continue
            if rec_id:
                seen_ids.add(rec_id)
            records.append(rec)

    return records


def prepare_training_samples(
    alerts: list[dict[str, Any]],
    encoder: TemplateEncoder,
    categories: list[str],
    corrected_weight: float = 2.0,
    false_positive_weight: float = 1.5,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Convert analyst-labeled alert dicts into weighted ``(X, y, w)`` tensors."""
    cat_to_idx = {cat: idx for idx, cat in enumerate(categories)}
    embeddings: list[torch.Tensor] = []
    labels: list[int] = []
    weights: list[float] = []

    for alert in alerts:
        verdict = alert.get("analyst_verdict")
        if verdict is None:
            continue

        corrected = alert.get("corrected_category")
        predicted = alert.get("category")

        if isinstance(corrected, str) and corrected in cat_to_idx:
            target = corrected
            weight = corrected_weight
        elif verdict == "false_positive":
            target = NOVELTY_CATEGORY
            weight = false_positive_weight
        elif isinstance(predicted, str) and predicted in cat_to_idx:
            target = predicted
            weight = 1.0
        else:
            continue

        text = str(alert.get("event_template") or alert.get("raw_message") or "").strip()
        if not text:
            continue

        emb = encoder.encode_template(hash_template(text), text)
        embeddings.append(torch.from_numpy(emb))
        labels.append(cat_to_idx[target])
        weights.append(float(weight))

    if not embeddings:
        raise ValueError("No valid analyst-labeled alerts available for retraining.")

    return (
        torch.stack(embeddings, dim=0),
        torch.tensor(labels, dtype=torch.long),
        torch.tensor(weights, dtype=torch.float32),
    )


def fine_tune_categorizer(
    model: FaultCategorizer,
    features: torch.Tensor,
    labels: torch.Tensor,
    sample_weights: torch.Tensor,
    epochs: int = 10,
    lr: float = 1e-3,
) -> list[float]:
    """Fine-tune the Stage 2 MLP with sample-weighted cross-entropy loss."""
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss(reduction="none")
    history: list[float] = []

    for _ in range(epochs):
        optimizer.zero_grad()
        logits = model(features)
        per_sample_loss = criterion(logits, labels)
        loss = (per_sample_loss * sample_weights).sum() / sample_weights.sum().clamp_min(1e-6)
        loss.backward()
        optimizer.step()
        history.append(float(loss.detach().item()))

    model.eval()
    return history


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Fine-tune legacy v4 Stage 2 FaultCategorizer MLP from analyst feedback."
    )
    parser.add_argument(
        "--backend-url",
        default=os.getenv("BACKEND_URL", "http://localhost:5000"),
        help="Backend base URL hosting /api/logs.",
    )
    parser.add_argument(
        "--api-key",
        default=os.getenv("API_KEY", ""),
        help="Shared X-API-Key for backend authentication.",
    )
    parser.add_argument(
        "--weights-path",
        default=os.getenv("CATEGORIZER_WEIGHTS_PATH", "artifacts/categorizer.pt"),
        help="Path to load/save categorizer.pt.",
    )
    parser.add_argument(
        "--config-path",
        default=os.getenv("CATEGORIZER_CONFIG_PATH", "artifacts/categorizer_config.json"),
        help="Path to load/save categorizer_config.json.",
    )
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument(
        "--min-classes",
        type=int,
        default=2,
        help="Minimum distinct target classes required before overwriting weights.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Override the minimum-class safety guard.",
    )
    parser.add_argument(
        "--no-backup",
        action="store_true",
        help="Skip creating .bak backup files before saving.",
    )
    parser.add_argument(
        "--use-fallback-encoder",
        action="store_true",
        help="Use deterministic hash fallback encoder instead of downloading MiniLM.",
    )
    args = parser.parse_args()

    print(
        "[warn] retrain_categorizer.py updates legacy v4 categorizer.pt (PyTorch MLP), "
        "not v5.1 stage2_logreg.joblib."
    )

    if not args.api_key:
        raise SystemExit("API_KEY must be set via environment or --api-key.")

    weights_path = Path(args.weights_path)
    config_path = Path(args.config_path)

    if weights_path.is_file() and config_path.is_file():
        model = FaultCategorizer.load(weights_path, config_path, map_location="cpu")
    else:
        cfg = CategorizerConfig(
            novelty_threshold=float(os.getenv("NOVELTY_THRESHOLD", str(DEFAULT_NOVELTY_THRESHOLD))),
            categories=list(CANONICAL_CATEGORIES),
        )
        model = FaultCategorizer(cfg)

    alerts = fetch_labeled_alerts(args.backend_url, args.api_key)
    if not alerts:
        print("No analyst-labeled alerts found; nothing to retrain.")
        return 0

    encoder = TemplateEncoder(
        embedding_dim=model.config.input_dim,
        use_fallback=args.use_fallback_encoder,
    )
    features, labels, sample_weights = prepare_training_samples(
        alerts=alerts,
        encoder=encoder,
        categories=model.config.categories,
    )

    unique_classes = sorted({model.config.categories[i] for i in labels.tolist()})
    if len(unique_classes) < args.min_classes and not args.force:
        raise SystemExit(
            f"Safety guard aborted retrain: found only {len(unique_classes)} target class(es) "
            f"({unique_classes}); need at least {args.min_classes} (use --force to override)."
        )

    if not args.no_backup:
        if weights_path.is_file():
            shutil.copy2(weights_path, weights_path.with_suffix(weights_path.suffix + ".bak"))
        if config_path.is_file():
            shutil.copy2(config_path, config_path.with_suffix(config_path.suffix + ".bak"))

    loss_history = fine_tune_categorizer(
        model=model,
        features=features,
        labels=labels,
        sample_weights=sample_weights,
        epochs=args.epochs,
        lr=args.lr,
    )
    model.save(weights_path, config_path)
    print(
        f"Retrained categorizer on {len(labels)} labeled alert(s) across classes={unique_classes}. "
        f"Loss: {loss_history[0]:.4f} -> {loss_history[-1]:.4f}. "
        f"Saved {weights_path} and {config_path}."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
