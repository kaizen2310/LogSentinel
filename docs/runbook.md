# LogSentinel v2 — End-to-End Runbook

Strict tooling policy:
- **Python (`ml/`, `ingestion/`):** `uv` only (never `pip`, `conda`, or `poetry`).
- **Node/JS (`backend/`, `frontend/`):** `pnpm` only (never `npm` or `yarn`).

All cross-service payloads conform to `contracts/log_event.schema.json` and `contracts/alert.schema.json`. Canonical fault categories:
`security_auth`, `resource_exhaustion`, `network_connectivity`, `storage_io`, `service_crash`, `novel_unknown`.

---

## 1. Configure `.env` (MongoDB Atlas M0 & Upstash Redis)

1. Copy the template environment files:
   ```bash
   cp .env.example .env
   cp frontend/.env.local.example frontend/.env.local
   ```
   (Windows PowerShell: `Copy-Item .env.example .env` and `Copy-Item frontend/.env.local.example frontend/.env.local`.)

2. Provision free-tier cloud services:
   - **MongoDB Atlas M0:** Create a free M0 cluster, add a database user, allowlist your local IP under *Network Access*, and copy the `mongodb+srv://...` connection string.
     - Only **anomalies, explanations, and analyst feedback** are stored here—never raw normal logs.
   - **Upstash Redis:** Create a free Redis database and copy the TLS `rediss://default:<token>@<endpoint>.upstash.io:6379` URI. (For local dev without Upstash, `redis://localhost:6379` works too.)

3. Edit `.env` with your real values:
   ```env
   MONGO_URI=mongodb+srv://<user>:<password>@<cluster>.mongodb.net/logsentinel?retryWrites=true&w=majority
   REDIS_URL=rediss://default:<token>@<endpoint>.upstash.io:6379
   REDIS_STREAM_KEY=logsentinel:events

   API_KEY=<generate-a-long-random-secret>

   BACKEND_PORT=5000
   BACKEND_URL=http://localhost:5000
   ML_SERVICE_PORT=8000
   ML_SERVICE_URL=http://localhost:8000
   ALLOWED_ORIGINS=http://localhost:3000

   NEXT_PUBLIC_API_URL=http://localhost:5000
   NEXT_PUBLIC_ML_API_URL=http://localhost:8000

   NOVELTY_THRESHOLD=0.55
   MAX_UPLOAD_MB=10
   ```
   Never commit `.env` or `frontend/.env.local`.

4. Install workspace dependencies locally:
   ```bash
   cd ml && uv sync --locked && cd ..
   cd ingestion && uv sync && cd ..
   cd backend && pnpm install --frozen-lockfile && cd ..
   cd frontend && pnpm install && cd ..
   ```

---

## 2. Train & Export Artifacts on Google Colab Free GPU

Do **not** run heavy model training locally. Use `ml/colab/train_and_benchmark.ipynb`:

1. Upload your preprocessed Loghub CSVs (`openstack_preprocessed.csv` and/or `hdfs_v1_preprocessed.csv`) to Google Drive (default path: `/content/drive/MyDrive/logsentinel_data`).
2. Open `ml/colab/train_and_benchmark.ipynb` in Google Colab and switch runtime to **GPU** (`Runtime -> Change runtime type -> T4 GPU`).
3. Clone this repo inside Colab (optional, recommended so training imports `ml/src/` directly):
   ```python
   !git clone https://github.com/<your-org>/LogSentinel.git /content/LogSentinel
   ```
4. Mount Google Drive, set `LOGSENTINEL_DATA_DIR` / `LOGSENTINEL_ARTIFACT_DIR` if using custom paths, and run all cells.
   - Splits are strictly **chronological** (OpenStack) and **block-ID** (HDFS_v1) with zero random leakage.
   - Stage 1 trains on normal-only sequences (`HybridAttentionLSTMAutoencoder`).
   - Stage 2 trains the lightweight `FaultCategorizer` MLP with confidence cutoff `0.55` -> `novel_unknown`.
5. Download the 4 exported artifact files from `/content/artifacts` and place them in `ml/artifacts/` locally:
   - `ml/artifacts/detector.pt`
   - `ml/artifacts/detector_config.json`
   - `ml/artifacts/categorizer.pt`
   - `ml/artifacts/categorizer_config.json`

   `ml/artifacts/*.pt` files are gitignored—never commit model binaries.

6. Record your benchmark numbers in [docs/benchmarks.md](benchmarks.md).

---

## 3. Start Services Locally

Open separate terminals for each process:

### Terminal 1 — Backend (Express + Socket.IO + MongoDB)
```bash
cd backend
pnpm start
```
Health check: `http://localhost:5000/health` (expects `{"status":"ok","db":"connected"}`).

### Terminal 2 — ML Inference Service (FastAPI CPU)
```bash
cd ml
uv run uvicorn src.service:app --host 0.0.0.0 --port 8000
```
Health check: `http://localhost:8000/health` (verify `detector_loaded` and `categorizer_loaded` are `true` once artifacts are placed in `ml/artifacts/`).

### Terminal 3 — Frontend (Next.js)
```bash
cd frontend
pnpm dev
```
Dashboard: `http://localhost:3000`.

### Terminal 4 — Redis Streams Consumer
```bash
cd ingestion
uv run python consumer.py --batch-size 50
```
Reads `XREADGROUP` batches from `REDIS_STREAM_KEY`, calls `POST ${ML_SERVICE_URL}/predict`, and forwards **only returned alerts** to `POST ${BACKEND_URL}/api/logs`.

### Terminal 5 — Replay a Loghub Dataset
Dry-run first to verify normalization without touching Redis:
```bash
cd ingestion
uv run python replay_loghub.py /path/to/OpenStack_2k.log --dry-run
```
Publish to Redis Streams in pipelined batches (friendly to Upstash free-tier quotas):
```bash
cd ingestion
uv run python replay_loghub.py /path/to/OpenStack_2k.log --batch-size 50 --max-lines 500 --rate-limit 100
```
Supported formats: `--format auto|openstack|hdfs|bgl|plain`.

---

## 4. Smoke Test & Stage 2 Retraining

### Run the end-to-end smoke test (stdlib only)
```bash
python scripts/smoke_test.py
```
Optional flags:
```bash
python scripts/smoke_test.py --backend-url http://localhost:5000 --ml-service-url http://localhost:8000 --timeout 15
```
Expected output: `[PASS]` for backend health, ML health, `POST /predict`, and `GET /api/logs` (plus `POST /api/logs` when anomalies are returned).

### Retrain Stage 2 from analyst feedback
After analysts confirm/reject alerts or assign `corrected_category` in the UI (`PATCH /api/logs/:id/feedback`):
```bash
cd ml
uv run python -m src.retrain_categorizer --epochs 12 --lr 0.001
```
To test locally without downloading `all-MiniLM-L6-v2`:
```bash
cd ml
uv run python -m src.retrain_categorizer --use-fallback-encoder
```
The script fetches labeled alerts from `${BACKEND_URL}/api/logs` using `X-API-Key`, fine-tunes the CPU MLP head, and updates `ml/artifacts/categorizer.pt` and `ml/artifacts/categorizer_config.json`. Restart the ML service to load the updated weights.

---

## Troubleshooting

| Symptom | Likely Cause & Fix |
|---|---|
| Backend `/health` returns `503` | MongoDB not connected. Check `MONGO_URI`, credentials, and Atlas Network Access IP allowlist. |
| `401 Unauthorized` on `/predict` or `/api/logs` | `API_KEY` mismatch between `.env`, caller, or running service. Restart after updating `.env`. |
| `detector_loaded: false` in ML `/health` | Missing `ml/artifacts/detector.pt` or `detector_config.json`. Export from Colab and place both in `ml/artifacts/`. |
| CORS error in browser | Ensure `ALLOWED_ORIGINS` includes the exact frontend origin (e.g. `http://localhost:3000`), never `*`. |
| Upload rejected on `POST /api/audit` | Only `.log` and `.txt` files up to `MAX_UPLOAD_MB` (default `10`) are allowed. |
