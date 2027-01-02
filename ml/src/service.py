"""LogSentinel v2 FastAPI local CPU inference & XAI service.

Exposes:
- ``GET /health``: unauthenticated status and artifact load report
- ``POST /predict``: sync CPU batch inference (``X-API-Key`` required)
- ``POST /api/audit``: sync file upload audit pipeline (``X-API-Key`` required)
"""

from __future__ import annotations

import hmac
import json
import os
import re
import tempfile
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

import torch
from dotenv import load_dotenv
from fastapi import Depends, FastAPI, File, Header, HTTPException, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, ConfigDict, Field

from src.categorizer import (
    DEFAULT_NOVELTY_THRESHOLD,
    CategorizerConfig,
    FaultCategorizer,
)
from src.detector import DetectorConfig, HybridAttentionLSTMAutoencoder
from src.encoder import DEFAULT_EMBEDDING_DIM, TemplateEncoder
from src.parser import LogTemplateParser
from src.sessionizer import SessionWindowManager
from src.xai import explain_alert

load_dotenv()

ALLOWED_EXTENSIONS: frozenset[str] = frozenset({".log", ".txt"})
_UPLOAD_CHUNK_BYTES = 256 * 1024
_PLAIN_LEVEL_RE = re.compile(r"\b(DEBUG|INFO|WARN|WARNING|ERROR|CRITICAL|FATAL)\b", re.IGNORECASE)
_PLAIN_TS_RE = re.compile(
    r"\b(\d{4}-\d{2}-\d{2}[T\s]\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:?\d{2})?)\b"
)

LogLevel = Literal["DEBUG", "INFO", "WARN", "ERROR", "CRITICAL", "UNKNOWN"]
Severity = Literal["Low", "Medium", "High", "Critical"]
Category = Literal[
    "security_auth",
    "resource_exhaustion",
    "network_connectivity",
    "storage_io",
    "service_crash",
    "novel_unknown",
]


class LogEvent(BaseModel):
    """Pydantic mirror of ``contracts/log_event.schema.json``."""

    model_config = ConfigDict(extra="forbid")

    timestamp: str
    node_id: str = Field(min_length=1)
    service: str = Field(min_length=1)
    trace_id: str | None = None
    level: LogLevel
    message: str = Field(min_length=1)
    source_dataset: str | None = None


class XAIToken(BaseModel):
    """Single token attribution entry."""

    model_config = ConfigDict(extra="forbid")

    token: str
    weight: float


class XAIExplanation(BaseModel):
    """Pydantic mirror of the ``xai`` field in ``contracts/alert.schema.json``."""

    model_config = ConfigDict(extra="forbid")

    method: Literal["attention", "captum_ig", "lime", "heuristic"]
    top_tokens: list[XAIToken]
    recommendation: str


class LogAlert(BaseModel):
    """Pydantic mirror of ``contracts/alert.schema.json``."""

    model_config = ConfigDict(extra="forbid")

    timestamp: str
    node_id: str
    service: str
    trace_id: str | None = None
    event_template: str
    raw_message: str
    severity: Severity
    category: Category
    category_confidence: float = Field(ge=0.0, le=1.0)
    point_error: float = Field(ge=0.0)
    seq_error: float = Field(ge=0.0)
    anomaly_score: float = Field(ge=0.0)
    delta_t_sec: float = Field(ge=0.0)
    xai: XAIExplanation
    analyst_verdict: Literal["confirmed", "false_positive"] | None = None
    corrected_category: Category | None = None


def _parse_allowed_origins(raw: str | None) -> list[str]:
    if not raw:
        return ["http://localhost:3000"]
    origins = [item.strip() for item in raw.split(",") if item.strip()]
    filtered = [origin for origin in origins if origin != "*"]
    return filtered or ["http://localhost:3000"]


@dataclass(frozen=True)
class ServiceSettings:
    """Environment-driven runtime settings for the ML inference service."""

    api_key: str
    allowed_origins: list[str]
    novelty_threshold: float
    max_upload_mb: float
    port: int
    detector_weights_path: Path
    detector_config_path: Path
    categorizer_weights_path: Path
    categorizer_config_path: Path
    use_fallback_encoder: bool = False
    use_captum: bool = True

    @classmethod
    def from_env(cls) -> ServiceSettings:
        base_dir = Path(__file__).resolve().parent.parent / "artifacts"
        return cls(
            api_key=os.getenv("API_KEY", ""),
            allowed_origins=_parse_allowed_origins(os.getenv("ALLOWED_ORIGINS")),
            novelty_threshold=float(os.getenv("NOVELTY_THRESHOLD", str(DEFAULT_NOVELTY_THRESHOLD))),
            max_upload_mb=float(os.getenv("MAX_UPLOAD_MB", "10")),
            port=int(os.getenv("ML_SERVICE_PORT", "8000")),
            detector_weights_path=Path(
                os.getenv("DETECTOR_WEIGHTS_PATH", str(base_dir / "detector.pt"))
            ),
            detector_config_path=Path(
                os.getenv("DETECTOR_CONFIG_PATH", str(base_dir / "detector_config.json"))
            ),
            categorizer_weights_path=Path(
                os.getenv("CATEGORIZER_WEIGHTS_PATH", str(base_dir / "categorizer.pt"))
            ),
            categorizer_config_path=Path(
                os.getenv("CATEGORIZER_CONFIG_PATH", str(base_dir / "categorizer_config.json"))
            ),
            use_fallback_encoder=os.getenv("ML_OFFLINE_FALLBACK", "0").lower() in {"1", "true", "yes"},
            use_captum=os.getenv("ML_USE_CAPTUM", "1").lower() not in {"0", "false", "no"},
        )


def _score_to_severity(score: float, threshold: float) -> Severity:
    """Map anomaly score relative to threshold onto canonical severity bands."""
    denom = threshold if threshold > 0.0 else 1.0
    ratio = score / denom
    if ratio >= 3.0:
        return "Critical"
    if ratio >= 2.0:
        return "High"
    if ratio >= 1.25:
        return "Medium"
    return "Low"


def _normalize_plain_level(raw: str | None) -> LogLevel:
    if not raw:
        return "UNKNOWN"
    upper = raw.upper()
    if upper == "WARNING":
        return "WARN"
    if upper == "FATAL":
        return "CRITICAL"
    if upper in {"DEBUG", "INFO", "WARN", "ERROR", "CRITICAL", "UNKNOWN"}:
        return upper  # type: ignore[return-value]
    return "UNKNOWN"


def _parse_audit_line(line: str, fallback_service: str = "audit-upload") -> LogEvent | None:
    stripped = line.strip()
    if not stripped:
        return None
    if stripped.startswith("{"):
        try:
            payload = json.loads(stripped)
            if isinstance(payload, dict):
                return LogEvent.model_validate(payload)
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
    return LogEvent(
        timestamp=timestamp,
        node_id="audit-host",
        service=fallback_service,
        trace_id=None,
        level=level,
        message=stripped,
        source_dataset="audit_upload",
    )


class InferenceEngine:
    """Holds parser, encoder, sessionizer, detector, and categorizer for CPU inference."""

    def __init__(
        self,
        settings: ServiceSettings,
        detector: HybridAttentionLSTMAutoencoder | None = None,
        categorizer: FaultCategorizer | None = None,
        encoder: TemplateEncoder | None = None,
        parser: LogTemplateParser | None = None,
        sessionizer: SessionWindowManager | None = None,
        detector_loaded: bool | None = None,
        categorizer_loaded: bool | None = None,
    ) -> None:
        self.settings = settings
        self.parser = parser or LogTemplateParser()

        if detector is not None:
            self.detector = detector
            self.detector_loaded = True if detector_loaded is None else detector_loaded
        else:
            self.detector, self.detector_loaded = self._load_detector(settings)

        if categorizer is not None:
            self.categorizer = categorizer
            self.categorizer_loaded = True if categorizer_loaded is None else categorizer_loaded
        else:
            self.categorizer, self.categorizer_loaded = self._load_categorizer(settings)

        emb_dim = self.categorizer.config.input_dim if self.categorizer else DEFAULT_EMBEDDING_DIM
        self.encoder = encoder or TemplateEncoder(
            embedding_dim=emb_dim,
            use_fallback=settings.use_fallback_encoder,
        )
        self.sessionizer = sessionizer or SessionWindowManager(
            window_size=self.detector.config.seq_len,
            feature_dim=self.detector.config.input_dim,
        )

    @staticmethod
    def _load_detector(
        settings: ServiceSettings,
    ) -> tuple[HybridAttentionLSTMAutoencoder, bool]:
        if settings.detector_weights_path.is_file() and settings.detector_config_path.is_file():
            model = HybridAttentionLSTMAutoencoder.load(
                settings.detector_weights_path,
                settings.detector_config_path,
                map_location="cpu",
            )
            return model, True
        model = HybridAttentionLSTMAutoencoder(DetectorConfig()).eval()
        return model, False

    @staticmethod
    def _load_categorizer(
        settings: ServiceSettings,
    ) -> tuple[FaultCategorizer, bool]:
        if settings.categorizer_weights_path.is_file() and settings.categorizer_config_path.is_file():
            model = FaultCategorizer.load(
                settings.categorizer_weights_path,
                settings.categorizer_config_path,
                map_location="cpu",
            )
            return model, True
        cfg = CategorizerConfig(novelty_threshold=settings.novelty_threshold)
        model = FaultCategorizer(cfg).eval()
        return model, False

    def process_events(
        self,
        events: list[LogEvent],
        force_alerts: bool = False,
    ) -> list[dict[str, Any]]:
        """Run parse -> encode -> sessionize -> detect -> categorize -> XAI for a batch."""
        alerts: list[dict[str, Any]] = []
        for event in events:
            parsed = self.parser.parse(event.message)
            session_key, epoch, delta_t_sec = self.sessionizer.compute_delta_t(
                node_id=event.node_id,
                service=event.service,
                timestamp=event.timestamp,
                trace_id=event.trace_id,
            )
            embedding, step_vec = self.encoder.encode_step(
                template_hash=parsed.template_hash,
                template=parsed.template,
                level=event.level,
                delta_t_sec=delta_t_sec,
            )
            window_tensor, window_steps = self.sessionizer.push(
                session_key=session_key,
                timestamp_epoch=epoch,
                delta_t_sec=delta_t_sec,
                template=parsed.template,
                raw_message=event.message,
                feature_vector=step_vec,
            )

            score_out = self.detector.score(window_tensor, service=event.service, dataset=event.source_dataset)
            point_error = float(score_out["point_error"][0])
            seq_error = float(score_out["seq_error"][0])
            anomaly_score = float(score_out["anomaly_score"][0])
            is_anomaly = bool(score_out["is_anomaly"][0])
            threshold = float(score_out["threshold"])
            attn_weights = [float(w) for w in score_out["attn_weights"][0]]

            if not is_anomaly and not force_alerts:
                continue

            severity = _score_to_severity(anomaly_score, threshold)
            emb_tensor = torch.from_numpy(embedding).unsqueeze(0)
            cat_pred = self.categorizer.predict(
                emb_tensor,
                novelty_threshold=self.settings.novelty_threshold,
            )[0]
            category = str(cat_pred["category"])
            confidence = float(cat_pred["category_confidence"])

            xai_payload = explain_alert(
                detector=self.detector,
                window_tensor=window_tensor,
                window_steps=window_steps,
                attn_weights=attn_weights,
                category=category,
                severity=severity,
                use_captum=self.settings.use_captum,
            )

            alert = LogAlert(
                timestamp=event.timestamp,
                node_id=event.node_id,
                service=event.service,
                trace_id=event.trace_id,
                event_template=parsed.template,
                raw_message=event.message,
                severity=severity,
                category=category,  # type: ignore[arg-type]
                category_confidence=confidence,
                point_error=point_error,
                seq_error=seq_error,
                anomaly_score=anomaly_score,
                delta_t_sec=delta_t_sec,
                xai=XAIExplanation.model_validate(xai_payload),
                analyst_verdict=None,
                corrected_category=None,
            )
            alerts.append(alert.model_dump())

        return alerts

    def health_report(self) -> dict[str, Any]:
        return {
            "status": "ok",
            "detector_loaded": self.detector_loaded,
            "categorizer_loaded": self.categorizer_loaded,
            "using_fallback_encoder": self.encoder.use_fallback,
            "novelty_threshold": self.settings.novelty_threshold,
            "active_sessions": self.sessionizer.active_sessions,
            "template_clusters": self.parser.cluster_count,
            "embedding_cache": self.encoder.cache_stats(),
        }


def _validate_upload_filename(filename: str | None) -> str:
    """Validate upload extension and reject path traversal attempts."""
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
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported file extension '{ext}'. Allowed: {sorted(ALLOWED_EXTENSIONS)}.",
        )
    return ext


def create_app(
    settings: ServiceSettings | None = None,
    engine: InferenceEngine | None = None,
) -> FastAPI:
    """Create and configure the FastAPI application instance."""
    resolved_settings = settings or ServiceSettings.from_env()
    resolved_engine = engine or InferenceEngine(resolved_settings)

    app = FastAPI(title="LogSentinel v2 ML Inference Service", version="0.1.0")
    app.state.settings = resolved_settings
    app.state.engine = resolved_engine

    app.add_middleware(
        CORSMiddleware,
        allow_origins=resolved_settings.allowed_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Content-Type", "X-API-Key"],
    )

    def require_api_key(x_api_key: str | None = Header(default=None, alias="X-API-Key")) -> None:
        expected = resolved_settings.api_key
        if not expected or not x_api_key or not hmac.compare_digest(x_api_key, expected):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid or missing X-API-Key header.",
            )

    @app.get("/health")
    def health() -> dict[str, Any]:
        return resolved_engine.health_report()

    @app.post("/predict", dependencies=[Depends(require_api_key)])
    def predict(events: list[LogEvent]) -> dict[str, Any]:
        alerts = resolved_engine.process_events(events)
        return {
            "processed": len(events),
            "anomalies": len(alerts),
            "alerts": alerts,
        }

    @app.post("/api/audit", dependencies=[Depends(require_api_key)])
    def audit(file: UploadFile = File(...)) -> dict[str, Any]:
        ext = _validate_upload_filename(file.filename)
        max_bytes = int(resolved_settings.max_upload_mb * 1024 * 1024)
        temp_name = f"{uuid.uuid4().hex}{ext}"
        temp_path = Path(tempfile.gettempdir()) / temp_name
        total_bytes = 0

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
                            detail=f"Upload exceeds MAX_UPLOAD_MB ({resolved_settings.max_upload_mb} MB).",
                        )
                    out_fh.write(chunk)

            raw_text = temp_path.read_text(encoding="utf-8", errors="replace")
            events: list[LogEvent] = []
            for line in raw_text.splitlines():
                parsed_event = _parse_audit_line(line)
                if parsed_event is not None:
                    events.append(parsed_event)

            alerts = resolved_engine.process_events(events)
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


app = create_app()


if __name__ == "__main__":
    import uvicorn

    cfg = ServiceSettings.from_env()
    uvicorn.run("src.service:app", host="0.0.0.0", port=cfg.port, reload=False)
