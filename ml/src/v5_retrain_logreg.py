"""Safe, versioned retrain script for LogSentinel v5.1 Stage 2 LogisticRegression.

Fetches analyst-labeled alerts via ``?verdict=confirmed`` and
``?verdict=false_positive``, enforces minimum class & sample guards, evaluates
stratified CV Macro-F1, and writes a NEW versioned artifact directory
(default: ``artifacts_v5_2/``) — never overwrites ``artifacts_v5_1/`` in place.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import requests
from dotenv import load_dotenv
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold

from src.v5_masking import mask_log

_ML_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(_ML_ROOT.parent / ".env", override=False)
load_dotenv(_ML_ROOT / ".env", override=False)


def fetch_labeled_alerts(
    backend_url: str,
    api_key: str,
    *,
    timeout_sec: float = 15.0,
    limit_per_verdict: int = 200,
) -> list[dict[str, Any]]:
    url = f"{backend_url.rstrip('/')}/api/logs"
    headers = {"X-API-Key": api_key}
    records: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    for verdict in ("confirmed", "false_positive"):
        resp = requests.get(
            url,
            headers=headers,
            params={"verdict": verdict, "limit": limit_per_verdict},
            timeout=timeout_sec,
        )
        resp.raise_for_status()
        payload = resp.json()
        batch = payload.get("logs", []) if isinstance(payload, dict) else payload
        for rec in batch:
            if not isinstance(rec, dict) or rec.get("analyst_verdict") is None:
                continue
            rid = str(rec.get("_id") or rec.get("id") or "")
            if rid and rid in seen_ids:
                continue
            if rid:
                seen_ids.add(rid)
            records.append(rec)
    return records


def build_labeled_texts_and_targets(
    alerts: list[dict[str, Any]],
) -> tuple[list[str], list[str]]:
    texts: list[str] = []
    targets: list[str] = []
    for alert in alerts:
        verdict = alert.get("analyst_verdict")
        if verdict is None:
            continue
        corrected = alert.get("corrected_category")
        predicted = alert.get("category")

        if isinstance(corrected, str) and corrected and corrected != "novel_unknown":
            target = corrected
        elif verdict == "confirmed" and isinstance(predicted, str) and predicted != "novel_unknown":
            target = predicted
        else:
            continue

        raw = str(alert.get("event_template") or alert.get("raw_message") or "").strip()
        if not raw:
            continue
        texts.append(mask_log(raw))
        targets.append(target)
    return texts, targets


def encode_texts(texts: list[str], *, model_name: str, use_fallback: bool) -> np.ndarray:
    if use_fallback:
        vecs = []
        for t in texts:
            seed = abs(hash(t)) % (2**32)
            v = np.random.default_rng(seed).standard_normal(384).astype(np.float32)
            v /= (np.linalg.norm(v) + 1e-8)
            vecs.append(v)
        return np.vstack(vecs)
    from sentence_transformers import SentenceTransformer

    embedder = SentenceTransformer(model_name, device="cpu")
    return np.asarray(
        embedder.encode(
            texts,
            batch_size=64,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        ),
        dtype=np.float32,
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Safe versioned Stage 2 LogisticRegression retrain for LogSentinel v5.1."
    )
    parser.add_argument("--backend-url", default=os.getenv("BACKEND_URL", "http://localhost:5000"))
    parser.add_argument("--api-key", default=os.getenv("API_KEY", ""))
    parser.add_argument("--base-artifacts", default=str(_ML_ROOT / "artifacts_v5_1"))
    parser.add_argument("--out-dir", default=str(_ML_ROOT / "artifacts_v5_2"))
    parser.add_argument("--min-classes", type=int, default=2)
    parser.add_argument("--min-samples", type=int, default=10)
    parser.add_argument("--min-macro-f1", type=float, default=0.70)
    parser.add_argument("--embed-model", default="sentence-transformers/all-MiniLM-L6-v2")
    parser.add_argument("--use-fallback-encoder", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    if not args.api_key:
        raise SystemExit("API_KEY must be set via environment or --api-key.")

    base_dir = Path(args.base_artifacts).resolve()
    out_dir = Path(args.out_dir).resolve()
    if out_dir == base_dir and not args.force:
        raise SystemExit(
            f"Refusing to overwrite base artifacts dir ({base_dir}). Pass a new --out-dir (e.g. artifacts_v5_2)."
        )

    alerts = fetch_labeled_alerts(args.backend_url, args.api_key)
    texts, targets = build_labeled_texts_and_targets(alerts)
    counts = Counter(targets)
    print(f"Found {len(targets)} usable non-novel labeled alert(s): {dict(counts)}")

    if (len(targets) < args.min_samples or len(counts) < args.min_classes) and not args.force:
        raise SystemExit(
            f"Safety gate aborted: need >= {args.min_samples} samples and >= {args.min_classes} classes "
            f"(got {len(targets)} samples, {len(counts)} classes). Use --force to override."
        )

    X = encode_texts(texts, model_name=args.embed_model, use_fallback=args.use_fallback_encoder)
    y = np.asarray(targets)

    min_per_class = min(counts.values())
    n_splits = min(4, min_per_class)
    cv_macro_f1: float | None = None
    if n_splits >= 2:
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
        oof_preds = np.empty_like(y)
        for tr, va in skf.split(X, y):
            clf_fold = LogisticRegression(max_iter=1000, class_weight="balanced")
            clf_fold.fit(X[tr], y[tr])
            oof_preds[va] = clf_fold.predict(X[va])
        cv_macro_f1 = float(f1_score(y, oof_preds, average="macro"))
        print(f"{n_splits}-fold CV Macro-F1: {cv_macro_f1:.4f}")
        if cv_macro_f1 < args.min_macro_f1 and not args.force:
            raise SystemExit(
                f"Safety gate aborted: CV Macro-F1 {cv_macro_f1:.4f} < threshold {args.min_macro_f1:.4f}."
            )

    clf = LogisticRegression(max_iter=1000, class_weight="balanced")
    clf.fit(X, y)

    out_dir.mkdir(parents=True, exist_ok=True)
    for fname in (
        "gru_next_event.pt",
        "hdfs_block_iforest.joblib",
        "hdfs_normal_centroid.npy",
        "hdfs_vocab.json",
        "calibrators.json",
    ):
        src = base_dir / fname
        if src.is_file():
            shutil.copy2(src, out_dir / fname)

    joblib.dump(clf, out_dir / "stage2_logreg.joblib")
    report = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "base_artifacts": str(base_dir),
        "n_samples": len(targets),
        "class_counts": dict(counts),
        "cv_splits": n_splits if n_splits >= 2 else 0,
        "cv_macro_f1": round(cv_macro_f1, 4) if cv_macro_f1 is not None else None,
    }
    (out_dir / "retrain_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved gated v5.2 candidate artifacts to {out_dir}")
    print("To activate, set V5_ARTIFACTS_DIR to the new directory and restart v5_service.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
