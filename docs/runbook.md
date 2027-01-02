# LogSentinel v5.1 — End-to-End Runbook

Strict tooling policy:
- **Python (`ml/`, `ingestion/`):** `uv` only (never `pip`, `conda`, or `poetry`).
- **Node/JS (`backend/`, `frontend/`):** `pnpm` only (never `npm` or `yarn`).

Canonical fault categories:
`security_auth`, `resource_exhaustion`, `network_connectivity`, `storage_io`, `service_crash`, `novel_unknown`.

## 1. Configure `.env` and `frontend/.env.local`

1. Copy the root template:
   ```bash
   cp .env.example .env
   ```
   Fill in `MONGO_URI`, `REDIS_URL`, `API_KEY`, and `ALLOWED_ORIGINS` (never `*`).

2. Optional production tuning variables in root `.env`:
   ```env
   ALERT_TTL_DAYS=30
   RATE_LIMIT_WINDOW_MS=60000
   RATE_LIMIT_MAX_REQ=120
   REDIS_DLQ_KEY=logsentinel:events:dlq
   ENABLE_HDFS_BLOCK_ROUTING=false
   CLAIM_IDLE_MS=60000
   ```

3. Create `frontend/.env.local` manually (no `NEXT_PUBLIC_API_KEY` — keep `API_KEY` server-side only):
   ```env
   NEXT_PUBLIC_API_URL=http://localhost:5000
   NEXT_PUBLIC_ML_API_URL=http://localhost:8000
   NEXT_PUBLIC_USE_MOCKS=false
   BACKEND_URL=http://localhost:5000
   ML_SERVICE_URL=http://localhost:8000
   API_KEY=<same-value-as-root-.env>
   ```

4. Install dependencies:
   ```bash
   cd ml && uv sync --locked && cd ..
   cd ingestion && uv sync && cd ..
   cd backend && pnpm install --frozen-lockfile && cd ..
   cd frontend && pnpm install && cd ..
   ```

## 2. Start Services Locally

1. **Backend (Express + Socket.IO + MongoDB):**
   ```bash
   cd backend && pnpm start
   ```
   Health: `http://localhost:5000/health` (`{"status":"ok","db":"connected"}`).

2. **ML Service (`v5.1` FastAPI CPU):**
   ```bash
   cd ml && uv run uvicorn src.v5_service:app --host 0.0.0.0 --port 8000
   ```
   Health: `http://localhost:8000/health` (`"model_version": "v5.1"`).

3. **Frontend (Next.js):**
   ```bash
   cd frontend && pnpm dev
   ```
   Dashboard: `http://localhost:3000` (`/alerts`, `/audit`, `/feedback`).

4. **Redis Streams Consumer:**
   ```bash
   cd ingestion && uv run python consumer.py --batch-size 50
   ```
   Add `--enable-hdfs-blocks` to route HDFS `blk_*` events to `POST /predict/hdfs-block`.

5. **Replay a Loghub Dataset:**
   ```bash
   cd ingestion && uv run python replay_loghub.py /path/to/OpenStack_2k.log --batch-size 50 --max-lines 500 --rate-limit 100
   ```

## 3. Smoke Test & Safe Versioned Retraining

```bash
python scripts/smoke_test.py
```

When you have collected balanced analyst labels (`>= 50` per class recommended) via `/feedback`:
```bash
cd ml && uv run python -m src.v5_retrain_logreg --out-dir artifacts_v5_2
```
This **never** overwrites `artifacts_v5_1/`. Review `artifacts_v5_2/retrain_report.json`, then activate by setting `V5_ARTIFACTS_DIR=artifacts_v5_2` and restarting `v5_service`.

## 4. Production TLS / HTTPS Note
Terminate HTTPS at a reverse proxy (Caddy, Nginx, Cloudflare, or cloud ingress) in front of `frontend`, `backend`, and `v5_service`, and keep `ml` and `redis` on a private network.
