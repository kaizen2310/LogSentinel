# LogSentinel v5.1 — P1 Reliability & Scaling Patch

Extract this zip directly into the root of `LogSentinel-main/` (overwrite existing files).

## Included P1 Fixes
1. **`ml/src/retrain_categorizer.py`**
   - Loads root `../.env` first (then `ml/.env`).
   - Fetches labeled alerts via `?verdict=confirmed&limit=200` and `?verdict=false_positive&limit=200` instead of the default 50-newest slice.
   - Adds a **minimum-class safety guard** (`--min-classes 2`, override with `--force`) to prevent single-class collapse.
   - Creates `.bak` backups before overwriting `categorizer.pt` / `categorizer_config.json` (`--no-backup` to skip).
   - Prints a clear warning that this script updates the **legacy `v4` MLP**, not `v5.1`’s `stage2_logreg.joblib`.

2. **`ingestion/consumer.py`**
   - Prints tail-batch progress when the stream goes idle (`[consumer] (idle) batches=... events=...`), so partial final batches are always visible.
   - Routes malformed stream entries to a dead-letter stream (`REDIS_DLQ_KEY` or `<stream_key>:dlq`).
   - Adds optional **HDFS Path A block routing** (`--enable-hdfs-blocks` or `ENABLE_HDFS_BLOCK_ROUTING=true`) to group `blk_*` events and score them via `POST /predict/hdfs-block`.

3. **`backend/src/models/Alert.js`**
   - Adds an opt-in partial **MongoDB TTL index** (`ALERT_TTL_DAYS`) that auto-expires `Low` and `Medium` alerts while keeping `High` and `Critical` alerts permanently. Disabled by default (`0`).

## Optional `.env` Variables
```env
# Retention (days) for Low/Medium alerts in MongoDB (0 = keep forever)
ALERT_TTL_DAYS=30

# Dead-letter stream key (default: <REDIS_STREAM_KEY>:dlq)
REDIS_DLQ_KEY=logsentinel:events:dlq

# Route HDFS blk_* events to POST /predict/hdfs-block (v5.1 Path A)
ENABLE_HDFS_BLOCK_ROUTING=false
```

## Verify
```powershell
cd C:\Users\shree\projects\LogSentinel\ingestion
uv run pytest

cd ..\backend
pnpm test

cd ..\ml
uv run pytest tests/test_v5_1.py tests/test_v5_1_p0.py
```
