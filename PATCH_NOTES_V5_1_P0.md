# LogSentinel v5.1 — P0 Production Patch

Extract this zip directly into the root of `LogSentinel-main/` (overwrite existing files).

## Included P0 Fixes
1. **`ml/pyproject.toml`** — pins `scikit-learn==1.6.1` (matches `v5.1` `.joblib` artifacts, removes `InconsistentVersionWarning`) and declares `joblib>=1.4.2`.
2. **`ml/src/v5_engine.py`** — adds Stage 1 pre-checks (no retraining required):
   - Immediate `OOM` / heap exhaustion → `Critical` (`resource_exhaustion`).
   - Windowed `SSH` brute-force per `(node_id, src_ip)` (`>= 5` in `60s` → `High`, `>= 10` → `Critical`; suppresses isolated typos).
   - Windowed `HTTP 5xx` burst per `(node_id, service)` (`>= 3` in `60s` → `High`, `>= 10` → `Critical`).
   - Routine `HTTP 200` severity cap (never `High`/`Critical`).
   - Default `cooldown_sec` raised from `60.0` to `300.0`.
3. **`ml/src/v5_service.py`** — loads root `../../.env` then `../.env`, validates `ALLOWED_ORIGINS` (no wildcard `*`), and adds standalone `POST /api/audit`.
4. **`backend/src/validation.js`** — allows `analyst_verdict: null` in `feedbackSchema` for **Revert Review** (keeps default query limit at `50`).
5. **`frontend/app/api/logs/[id]/feedback/route.js`**, **`frontend/app/api/audit/route.js`**, **`frontend/lib/api.js`** — removes `NEXT_PUBLIC_API_KEY` from client bundles by proxying feedback and audit requests through server-side Next.js Route Handlers.
6. **`frontend/app/feedback/page.js`** — adds **Pending / Reviewed** tabs at the top and a **Revert Review** button on reviewed alerts (errors and toasts stay in view).
7. **`ml/tests/test_v5_1_p0.py`** — unit tests for all P0 rule guards, `HTTP 200` capping, cooldown, and `POST /api/audit`.

## Required `frontend/.env.local` Update
Remove `NEXT_PUBLIC_API_KEY` and set **server-side** `API_KEY` instead:
```env
NEXT_PUBLIC_API_URL=http://localhost:5000
NEXT_PUBLIC_ML_API_URL=http://localhost:8000
NEXT_PUBLIC_USE_MOCKS=false
BACKEND_URL=http://localhost:5000
ML_SERVICE_URL=http://localhost:8000
API_KEY=<same-value-as-root-.env>
```

## Install & Verify
```powershell
cd ml && uv lock && uv sync && uv run pytest tests/test_v5_1.py tests/test_v5_1_p0.py && cd ..
cd backend && pnpm test && cd ..
cd frontend && pnpm build && cd ..
```

Restart all three services (`backend`, `ml` via `uv run uvicorn src.v5_service:app --host 0.0.0.0 --port 8000`, and `frontend` via `pnpm dev`), then run:
```powershell
python scripts/smoke_test.py
```
