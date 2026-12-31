# LogSentinel v2 — Benchmark Results Template

Fill these tables after running `ml/colab/train_and_benchmark.ipynb` on Google Colab/Kaggle free GPU and measuring local CPU inference latency.

## Evaluation Protocol
- **OpenStack:** Strict chronological split (`60%` train / `20%` val / `20%` test).
- **HDFS_v1:** Strict block-ID ordered split (`60%` train / `20%` val / `20%` test).
- **Stage 1 training:** Normal-only sequences with per-service percentile threshold (`q = 0.99`).
- **Feature vector:** `384 (all-MiniLM-L6-v2) + 1 (log1p(delta_t)) + 1 (normalized level) = 386`, `seq_len = 20`.
- **Stage 2 novelty cutoff:** `confidence < 0.55 -> novel_unknown`.
- **Run date:** `<YYYY-MM-DD>`
- **Colab GPU / Local CPU:** `<e.g. T4 GPU (train) / Intel i7-xxxx (CPU inference)>`

---

## 1. Stage 1 Anomaly Detection (OpenStack & HDFS_v1)

| Dataset | Model Variant | Precision | Recall | F1 | PR-AUC | False Positive Rate | Threshold (`q=0.99`) | Notes |
|---|---|---|---|---|---|---|---|---|
| OpenStack | `IsolationForest` (baseline) | — | — | — | — | — | — | Pointwise feature baseline |
| OpenStack | `HybridAttentionLSTMAutoencoder` (point-only) | — | — | — | — | — | — | `point_error` only |
| OpenStack | `HybridAttentionLSTMAutoencoder` (seq-only) | — | — | — | — | — | — | `seq_error` only |
| OpenStack | `HybridAttentionLSTMAutoencoder` (hybrid) | — | — | — | — | — | — | Combined `anomaly_score` |
| HDFS_v1 | `IsolationForest` (baseline) | — | — | — | — | — | — | Pointwise feature baseline |
| HDFS_v1 | `HybridAttentionLSTMAutoencoder` (point-only) | — | — | — | — | — | — | `point_error` only |
| HDFS_v1 | `HybridAttentionLSTMAutoencoder` (seq-only) | — | — | — | — | — | — | `seq_error` only |
| HDFS_v1 | `HybridAttentionLSTMAutoencoder` (hybrid) | — | — | — | — | — | — | Combined `anomaly_score` |

---

## 2. Stage 2 Fault Categorization & Novelty Routing

| Dataset | Model | Macro-F1 | Weighted-F1 | `novel_unknown` Routing Rate (`< 0.55`) | Known-Class Accuracy (above cutoff) | Notes |
|---|---|---|---|---|---|---|
| OpenStack | `FaultCategorizer` MLP | — | — | — | — | Seed rules + Colab training |
| HDFS_v1 | `FaultCategorizer` MLP | — | — | — | — | Seed rules + Colab training |
| Combined | `FaultCategorizer` MLP (post-feedback) | — | — | — | — | After `retrain_categorizer.py` |

### Per-Category Breakdown (Optional)

| Category | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| `security_auth` | — | — | — | — |
| `resource_exhaustion` | — | — | — | — |
| `network_connectivity` | — | — | — | — |
| `storage_io` | — | — | — | — |
| `service_crash` | — | — | — | — |
| `novel_unknown` | — | — | — | — |

---

## 3. Local CPU Inference Latency

Measured locally on CPU (no GPU) with warm `all-MiniLM-L6-v2` template cache and loaded `ml/artifacts/*.pt`:

| Workload | Batch Size | p50 Latency (ms) | p95 Latency (ms) | Throughput (events/sec) | Notes |
|---|---|---|---|---|---|
| `POST /predict` (no XAI / normal batch) | 50 | — | — | — | `drain3` + cache + Stage 1 |
| `POST /predict` (with anomaly + XAI) | 50 | — | — | — | Includes attention + `captum` IG |
| `POST /api/audit` (`.log` upload) | 500 lines | — | — | — | End-to-end upload pipeline |
