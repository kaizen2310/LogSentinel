# LogSentinel v5.1 — P2 Production Hardening Patch

Extract this zip directly into the root of `LogSentinel-main/` (overwrite existing files).
Intentionally excludes real user auth (JWT/roles) and cursor pagination (UI remains at `50`).

## Included Fixes
1. **Express Rate Limiting** (`backend/src/middleware/rateLimit.js`, `backend/src/server.js`)
   - Zero-dependency sliding-window limiter mounted on `/api` (`RATE_LIMIT_WINDOW_MS=60000`, `RATE_LIMIT_MAX_REQ=120`).
   - Returns `429` with `Retry-After`.
2. **FastAPI Rate Limiting + Batched Embeddings** (`ml/src/v5_engine.py`, `ml/src/v5_service.py`)
   - Adds `encode_batch()` and `score_batch()` so cold unseen templates encode in one vectorized MiniLM batch call instead of one-by-one.
   - Adds in-memory rate limiting on `/predict*` and `/api/audit` (`ML_RATE_LIMIT_MAX_REQ=120`, `ML_RATE_LIMIT_WINDOW_MS=60000`).
   - Preserves all P0 rule guards (`OOM`, `SSH`, `HTTP 5xx`, `HTTP 200` cap, `cooldown_sec=300.0`) and `POST /api/audit`.
3. **Consumer `XAUTOCLAIM` Recovery** (`ingestion/consumer.py`)
   - Periodically reclaims stuck pending messages from crashed workers (`CLAIM_IDLE_MS=60000`).
   - Preserves all P1 fixes (idle tail logging, `:dlq` stream, optional `--enable-hdfs-blocks`).
4. **Safe Versioned `v5.1` Stage 2 Retrain Script** (`ml/src/v5_retrain_logreg.py`)
   - Fetches via `?verdict=confirmed&limit=200` and `?verdict=false_positive&limit=200`.
   - Enforces minimum sample/class and CV `Macro-F1` gates.
   - Writes to a new directory (`artifacts_v5_2/`) — never overwrites `artifacts_v5_1/`.
5. **Docs Updated** (`README.md`, `docs/runbook.md`)
   - Fixes `requirements.txt` → `uv sync --locked`, removes nonexistent `frontend/.env.local.example`, documents `v5.1` startup, env vars, and reverse-proxy HTTPS termination.

## Verify
```powershell
cd C:\Users\shree\projects\LogSentinel\ml
uv run pytest tests/test_v5_1.py tests/test_v5_1_p0.py

cd ..\ingestion
uv run pytest

cd ..\backend
pnpm test

cd ..\frontend
pnpm build
```

Then restart `backend`, `ml` (`uv run uvicorn src.v5_service:app --host 0.0.0.0 --port 8000`), and `ingestion/consumer.py`, and run `python scripts/smoke_test.py`.
