# LogSentinel v5.1 Drop-In Integration Patch

Extract this zip directly into `LogSentinel-main/`. It leaves `ml/src/service.py` and `ml/artifacts/` (v4) untouched so you can switch safely whenever ready.

## Files Added / Updated
- `ml/artifacts_v5_1/*` — all 7 winning v5.1 artifacts (`gru_next_event.pt`, `hdfs_block_iforest.joblib`, `hdfs_normal_centroid.npy`, `hdfs_vocab.json`, `stage2_logreg.joblib`, `calibrators.json`, `v5_1_report.json`).
- `ml/src/v5_masking.py` — stateless `mask_log()` with exact training parity.
- `ml/src/v5_engine.py` — `LogSentinelV51Engine` (Path A HDFS block IForest, Path B template-memory + GRU + CDF calibrator + severity guard + alert cooldown, Stage 2 hybrid rules + LogReg, legacy `alert.schema.json` adapter).
- `ml/src/v5_service.py` — FastAPI service exposing `/health`, `/predict` (legacy schema), `/predict/v5` (rich payload), and `/predict/hdfs-block`.
- `ml/tests/test_v5_1.py` — unit & smoke tests for v5.1.
- `docs/benchmarks.md` — updated v4 → v5 → v5.1 benchmark comparison.

## Run & Verify Locally
```powershell
cd ml
uv run pytest tests/test_v5_1.py
uv run uvicorn src.v5_service:app --host 0.0.0.0 --port 8000
```
Check `GET http://localhost:8000/health` → `"model_version": "v5.1"`.
