"""Drop-in FastAPI service for LogSentinel v5.1 (includes POST /api/audit)."""

from __future__ import annotations

import hmac
import json
import os
import re
import time
from collections import defaultdict, deque
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, File, Header, HTTPException, Request, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from src.v5_engine import LogSentinelV51Engine

# Load root .env first (shared monorepo config), then optional ml/.env
_ML_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(_ML_ROOT.parent / ".env", override=False)
load_dotenv(_ML_ROOT / ".env", override=False)

_ALLOWED_EXTENSIONS = frozenset({".log", ".txt"})
_UPLOAD_CHUNK_BYTES = 1024 * 1024
_PLAIN_TS_RE = re.compile(r"(\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:\.\d+)?Z?)")
_PLAIN_LEVEL_RE = re.compile(r"\b(DEBUG|INFO|WARN|WARNING|ERROR|CRITICAL|FATAL)\b", re.I)


class EventIn(BaseModel):
    timestamp: str
    node_id: str
    service: str
    trace_id: str | None = None
    level: str = "INFO"
    message: str
    source_dataset: str | None = None


def _parse_allowed_origins(raw: str) -> list[str]:
    origins = [o.strip() for o in raw.split(",") if o.strip()]
    if not origins:
        raise ValueError("ALLOWED_ORIGINS must contain at least one origin.")
    if "*" in origins:
        raise ValueError("ALLOWED_ORIGINS must not contain wildcard '*'.")
    return origins


def _normalize_plain_level(raw: str | None) -> str:
    if not raw:
        return "INFO"
    up = raw.upper()
    if up == "WARNING":
        return "WARN"
    if up == "FATAL":
        return "CRITICAL"
    return up


def _validate_upload_filename(filename: str | None) -> str:
    if not filename:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Missing upload filename.",
        )
    if ".." in filename or "/" in filename or "\\" in filename:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid filename: path traversal characters are not allowed.",
        )
    ext = Path(filename).suffix.lower()
    if ext not in _ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported file extension '{ext}'. Allowed: {sorted(_ALLOWED_EXTENSIONS)}.",
        )
    return ext


def _infer_audit_dataset(filename: str) -> str:
    low = filename.lower()
    if "bgl" in low:
        return "bgl"
    if "ssh" in low or "linux" in low:
        return "ssh"
    if "hdfs" in low:
        return "hdfs_v1"
    return "openstack"


def _parse_audit_line(
    line: str,
    *,
    fallback_dataset: str,
    fallback_service: str = "audit-log",
) -> dict[str, Any] | None:
    stripped = line.strip()
    if not stripped:
        return None
    if stripped.startswith("{") and stripped.endswith("}"):
        try:
            payload = json.loads(stripped)
            if isinstance(payload, dict) and "message" in payload:
                payload.setdefault("timestamp", datetime.now(timezone.utc).isoformat())
                payload.setdefault("node_id", "audit-host")
                payload.setdefault("service", fallback_service)
                payload.setdefault("level", "INFO")
                payload.setdefault("source_dataset", fallback_dataset)
                return payload
        except Exception:
            pass

    ts_match = _PLAIN_TS_RE.search(stripped)
    timestamp = (
        ts_match.group(1).replace(" ", "T")
        if ts_match
        else datetime.now(timezone.utc).isoformat()
    )
    level_match = _PLAIN_LEVEL_RE.search(stripped)
    level = _normalize_plain_level(level_match.group(1) if level_match else None)
    return {
        "timestamp": timestamp,
        "node_id": "audit-host",
        "service": fallback_service,
        "trace_id": None,
        "level": level,
        "message": stripped,
        "source_dataset": fallback_dataset,
    }


def create_v5_app(engine: LogSentinelV51Engine | None = None) -> FastAPI:
    api_key = os.getenv("API_KEY", "")
    max_upload_mb = float(os.getenv("MAX_UPLOAD_MB", "10"))
    allowed_origins = _parse_allowed_origins(
        os.getenv("ALLOWED_ORIGINS", "http://localhost:3000")
    )
    art_dir = Path(os.getenv("V5_ARTIFACTS_DIR", _ML_ROOT / "artifacts_v5_1"))
    use_fallback = os.getenv("ML_OFFLINE_FALLBACK", "0").lower() in {"1", "true", "yes"}
    resolved_engine = engine or LogSentinelV51Engine(art_dir, use_fallback_encoder=use_fallback)

    app = FastAPI(title="LogSentinel v5.1 ML Inference Service", version="5.1.0")
    app.state.engine = resolved_engine
    app.add_middleware(
        CORSMiddleware,
        allow_origins=allowed_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Content-Type", "X-API-Key"],
    )

    def require_api_key(x_api_key: str | None = Header(default=None, alias="X-API-Key")) -> None:
        if not api_key or not x_api_key or not hmac.compare_digest(x_api_key, api_key):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid or missing X-API-Key.",
            )


    rl_window_sec = float(os.getenv("ML_RATE_LIMIT_WINDOW_MS", "60000")) / 1000.0
    rl_max_req = int(os.getenv("ML_RATE_LIMIT_MAX_REQ", "120"))
    rl_hits: dict[str, deque[float]] = defaultdict(deque)

    def check_rate_limit(request: Request) -> None:
        if rl_max_req <= 0:
            return
        client_ip = request.client.host if request.client else "unknown"
        now = time.monotonic()
        cutoff = now - rl_window_sec
        dq = rl_hits[client_ip]
        while dq and dq[0] < cutoff:
            dq.popleft()
        if len(dq) >= rl_max_req:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="Rate limit exceeded. Please slow down.",
            )
        dq.append(now)

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "model_version": "v5.1",
            "artifacts_dir": str(resolved_engine.artifacts_dir),
            "using_fallback_encoder": resolved_engine.use_fallback_encoder,
            "hdfs_vocab_size": len(resolved_engine.hdfs_vocab_tpls),
        }

    @app.post("/predict", dependencies=[Depends(require_api_key), Depends(check_rate_limit)])
    def predict_legacy(events: list[EventIn]) -> dict[str, Any]:
        results = resolved_engine.score_batch([ev.model_dump() for ev in events])
        alerts = [resolved_engine.to_legacy_alert(r) for r in results if r["is_anomaly"] and not r["suppressed_by_cooldown"]]
        return {"processed": len(events), "anomalies": len(alerts), "alerts": alerts}

    @app.post("/predict/v5", dependencies=[Depends(require_api_key), Depends(check_rate_limit)])
    def predict_rich(events: list[EventIn]) -> dict[str, Any]:
        results = resolved_engine.score_batch([ev.model_dump() for ev in events])
        alerts = [r for r in results if r["is_anomaly"] and not r["suppressed_by_cooldown"]]
        return {"processed": len(events), "anomalies": len(alerts), "alerts": alerts}

    @app.post("/predict/hdfs-block", dependencies=[Depends(require_api_key), Depends(check_rate_limit)])
    def predict_hdfs_block(events: list[EventIn]) -> dict[str, Any]:
        return resolved_engine.score_hdfs_block([ev.model_dump() for ev in events])

    @app.post("/api/audit", dependencies=[Depends(require_api_key), Depends(check_rate_limit)])
    def audit(file: UploadFile = File(...)) -> dict[str, Any]:
        ext = _validate_upload_filename(file.filename)
        max_bytes = int(max_upload_mb * 1024 * 1024)
        temp_path = Path(tempfile.gettempdir()) / f"{uuid.uuid4().hex}{ext}"
        total_bytes = 0
        fallback_dataset = _infer_audit_dataset(file.filename or "")

        try:
            with temp_path.open("wb") as out_fh:
                while True:
                    chunk = file.file.read(_UPLOAD_CHUNK_BYTES)
                    if not chunk:
                        break
                    total_bytes += len(chunk)
                    if total_bytes > max_bytes:
                        raise HTTPException(
                            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                            detail=f"Upload exceeds MAX_UPLOAD_MB ({max_upload_mb} MB).",
                        )
                    out_fh.write(chunk)

            raw_text = temp_path.read_text(encoding="utf-8", errors="replace")
            events: list[dict[str, Any]] = []
            for line in raw_text.splitlines():
                parsed_event = _parse_audit_line(line, fallback_dataset=fallback_dataset)
                if parsed_event is not None:
                    events.append(parsed_event)

            results = resolved_engine.score_batch(events)
            alerts = [resolved_engine.to_legacy_alert(r) for r in results if r["is_anomaly"] and not r["suppressed_by_cooldown"]]

            return {
                "report_id": uuid.uuid4().hex,
                "lines_processed": len(events),
                "anomalies_detected": len(alerts),
                "bytes_processed": total_bytes,
                "alerts": alerts,
            }
        finally:
            try:
                file.file.close()
            except Exception:
                pass
            if temp_path.exists():
                temp_path.unlink(missing_ok=True)

    return app


app = create_v5_app()
