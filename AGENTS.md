# LogSentinel v2 — Agent Rules

## Tooling (Strict)
- **Python (`ml/`, `ingestion/`):** Always use `uv` (`uv init`, `uv add`, `uv run`, `uv sync`). Never use `pip`, `conda`, or `poetry`. Commit `uv.lock`.
- **Node/JS (`backend/`, `frontend/`):** Always use `pnpm` (`pnpm install`, `pnpm add`, `pnpm dev`). Never use `npm` or `yarn`, and never create `package-lock.json`. Commit `pnpm-lock.yaml`.

## Architecture & Compute Constraints
- **Target stack:** Lightweight local dev + free cloud tiers.
  - Broker: **Upstash Redis** (or optional local Redis). Batch writes where possible.
  - Database: **MongoDB Atlas M0** (store **anomalies, explanations, and analyst feedback only**—never raw normal logs).
  - Parsing & Encoding: `drain3` online parser + cached `all-MiniLM-L6-v2` embeddings + `log1p(delta_t)` + log level.
  - Stage 1 (Detection): `HybridAttentionLSTMAutoencoder` (PyTorch `state_dict` + JSON config). Exposes separate `point_error` and `seq_error` scores.
  - Stage 2 (Categorization): `SetFit` or lightweight MLP head with confidence cutoff (`< 0.55` -> `novel_unknown`).
  - XAI: Attention weights + `captum` Integrated Gradients (template-cached LIME optional only).
  - UI: Express + Socket.IO + Next.js (React + Chart.js).
- **Do NOT add:** Kafka, Elasticsearch, Logstash, Kibana, or Grafana unless explicitly requested.
- **No heavy local training:** Put training/benchmark scripts in `ml/colab/` for Google Colab/Kaggle free GPU. Local machine runs CPU inference only.

## Canonical Fault Categories
Every service, schema, model, and UI view must use these exact IDs:
- `security_auth`
- `resource_exhaustion`
- `network_connectivity`
- `storage_io`
- `service_crash`
- `novel_unknown`

## Security & Hygiene Rules
- Read all URLs, DB URIs, Redis URLs, and API keys from environment variables (`.env`). Never hardcode hosts, IPs, or secrets.
- Restrict CORS to `ALLOWED_ORIGINS` (never `*`).
- Protect write/audit routes (`POST /api/logs`, `PATCH /api/logs/:id/feedback`, `POST /api/audit`, `POST /predict`) with `X-API-Key` header validation.
- File uploads in `POST /api/audit` must use UUID filenames, enforce extension allowlist (`.log`, `.txt`) and size limits, and delete temp files in `finally`.
- FastAPI inference/audit endpoints must use synchronous `def` (threadpool) or background jobs—never block the async event loop with PyTorch/XAI calls.
- Never load arbitrary pickle files or patch `sys.modules['__main__']`. Use `torch.load(..., weights_only=True)` + JSON configs.
- Never commit `.env`, `data/`, raw Loghub files, or large model binaries (`.pt`, `.pth`, `.pkl`).

## Contracts First
All cross-service payloads must conform to:
- `contracts/log_event.schema.json`
- `contracts/alert.schema.json`