# LogSentinel

Two-path log anomaly detection and fault categorization service (`v5.1`) with deterministic Stage 1 rule guards, cooldown deduplication, explainable alerts, human-in-the-loop feedback, and a Next.js monitoring dashboard.

## Architecture (`v5.1`)

- **Path A — HDFS Block Detector (`ml/src/v5_engine.py`)**: IsolationForest block-level scorer (`hdfs_block_iforest.joblib`, `hdfs_normal_centroid.npy`, `hdfs_vocab.json`) exposed at `POST /predict/hdfs-block`.
- **Path B — Event Detector (`ml/src/v5_engine.py`)**: `DomainCausalGRU` (`gru_next_event.pt`) + per-domain empirical CDF calibrators (`calibrators.json`) for `openstack`, `bgl`, and `ssh`, plus batched MiniLM encoding with LRU caching.
- **Stage 1 Rule Guards**: Immediate `OOM` (`Critical`), windowed `SSH` brute-force (`>= 5` in `60s`), windowed `HTTP 5xx` burst (`>= 3` in `60s`), `HTTP 200` severity cap (`Low` max), and `300s` cooldown deduplication.
- **Stage 2 Categorizer**: Hybrid regex rules + `stage2_logreg.joblib` across 6 canonical categories (`security_auth`, `resource_exhaustion`, `network_connectivity`, `storage_io`, `service_crash`, `novel_unknown`).
- **ML API (`ml/src/v5_service.py`)**: FastAPI CPU inference service exposing `GET /health`, `POST /predict`, `POST /predict/v5`, `POST /predict/hdfs-block`, and `POST /api/audit` (with in-memory rate limiting).
- **Backend (`backend/`) & Frontend (`frontend/`)**: Express + MongoDB + Socket.IO API (with rate limiting and opt-in TTL retention) and Next.js dashboard with server-side `API_KEY` proxy routes for feedback and audits.

## Quick Start

Tooling policy: **`uv`** for Python (`ml/`, `ingestion/`) and **`pnpm`** for Node/JS (`backend/`, `frontend/`).

1. **Install dependencies:**
   ```bash
   cd ml && uv sync --locked && cd ..
   cd ingestion && uv sync && cd ..
   cd backend && pnpm install --frozen-lockfile && cd ..
   cd frontend && pnpm install && cd ..
   ```

2. **Start services (separate terminals):**
   ```bash
   cd backend && pnpm start
   cd ml && uv run uvicorn src.v5_service:app --host 0.0.0.0 --port 8000
   cd frontend && pnpm dev
   ```

3. **Run tests & smoke test:**
   ```bash
   cd ml && uv run pytest tests/test_v5_1.py tests/test_v5_1_p0.py
   cd ingestion && uv run pytest
   cd backend && pnpm test
   python scripts/smoke_test.py
   ```
   Verify `GET http://localhost:8000/health` returns `"model_version": "v5.1"`.

See [`docs/runbook.md`](docs/runbook.md) for `.env` configuration, Redis replay, and safe retraining. See [`docs/benchmarks.md`](docs/benchmarks.md) for full `v4` / `v5` / `v5.1` evaluation metrics.
