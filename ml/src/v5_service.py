"""Drop-in FastAPI service for LogSentinel v5.1."""

from __future__ import annotations

import hmac
import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, Header, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from src.v5_engine import LogSentinelV51Engine

load_dotenv()


class EventIn(BaseModel):
    timestamp: str
    node_id: str
    service: str
    trace_id: str | None = None
    level: str = "INFO"
    message: str
    source_dataset: str | None = None


def create_v5_app(engine: LogSentinelV51Engine | None = None) -> FastAPI:
    api_key = os.getenv("API_KEY", "")
    art_dir = Path(os.getenv("V5_ARTIFACTS_DIR", Path(__file__).resolve().parent.parent / "artifacts_v5_1"))
    use_fallback = os.getenv("ML_OFFLINE_FALLBACK", "0").lower() in {"1", "true", "yes"}
    resolved_engine = engine or LogSentinelV51Engine(art_dir, use_fallback_encoder=use_fallback)

    app = FastAPI(title="LogSentinel v5.1 ML Inference Service", version="5.1.0")
    app.state.engine = resolved_engine
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["http://localhost:3000"],
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Content-Type", "X-API-Key"],
    )

    def require_api_key(x_api_key: str | None = Header(default=None, alias="X-API-Key")) -> None:
        if not api_key or not x_api_key or not hmac.compare_digest(x_api_key, api_key):
            raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid or missing X-API-Key.")

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "model_version": "v5.1",
            "artifacts_dir": str(resolved_engine.artifacts_dir),
            "using_fallback_encoder": resolved_engine.use_fallback_encoder,
            "hdfs_vocab_size": len(resolved_engine.hdfs_vocab_tpls),
        }

    @app.post("/predict", dependencies=[Depends(require_api_key)])
    def predict_legacy(events: list[EventIn]) -> dict[str, Any]:
        alerts = []
        for ev in events:
            res = resolved_engine.score_event(ev.model_dump())
            if res["is_anomaly"] and not res["suppressed_by_cooldown"]:
                alerts.append(resolved_engine.to_legacy_alert(res))
        return {"processed": len(events), "anomalies": len(alerts), "alerts": alerts}

    @app.post("/predict/v5", dependencies=[Depends(require_api_key)])
    def predict_rich(events: list[EventIn]) -> dict[str, Any]:
        results = [resolved_engine.score_event(ev.model_dump()) for ev in events]
        alerts = [r for r in results if r["is_anomaly"] and not r["suppressed_by_cooldown"]]
        return {"processed": len(events), "anomalies": len(alerts), "alerts": alerts}

    @app.post("/predict/hdfs-block", dependencies=[Depends(require_api_key)])
    def predict_hdfs_block(events: list[EventIn]) -> dict[str, Any]:
        return resolved_engine.score_hdfs_block([ev.model_dump() for ev in events])

    return app


app = create_v5_app()
