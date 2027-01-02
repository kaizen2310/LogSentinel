# LogSentinel

Two-stage log anomaly detection and fault categorization service with explainable alerts, human-in-the-loop feedback retraining, and a Next.js monitoring dashboard.

## Architecture

- **Stage 1 (`ml/src/detector.py`)**: `HybridAttentionLSTMAutoencoder` (point MLP autoencoder + BiLSTM-Attention autoencoder with padding masking + fusion head + causal next-event cosine prediction head). Trained on normal-only sequences (`seq_len = 20`, `input_dim = 386`).
- **Parsing & Encoding (`ml/src/parser.py`, `ml/src/encoder.py`)**: Drain3 online template mining with HTTP status code preservation (`HTTP_200`, `HTTP_401`, `HTTP_500`, etc.) + `all-MiniLM-L6-v2` embeddings (`384`-d) + bounded `log1p(delta_t)` + normalized log level.
- **Stage 2 (`ml/src/categorizer.py`)**: Temperature-scaled MLP fault categorizer routing low-confidence predictions (`< 0.55`) to `novel_unknown` across 6 canonical categories (`security_auth`, `resource_exhaustion`, `network_connectivity`, `storage_io`, `service_crash`, `novel_unknown`).
- **XAI (`ml/src/xai.py`)**: Attention weights and Captum Integrated Gradients mapped to template tokens with actionable recommendations.
- **ML API (`ml/src/service.py`)**: FastAPI CPU inference service exposing `GET /health`, `POST /predict`, and `POST /api/audit`.
- **Backend (`backend/`) & Frontend (`frontend/`)**: Express API (`POST/GET /api/logs`) and Next.js dashboard for alerts, file audits, and analyst feedback.

## Production Release (`v4`)

| Metric | Value |
|---|---|
| Stage 1 Pooled Test (`svc+ds th`, `[th-guard]`) | `F1 = 0.9388`, `P = 0.9198`, `R = 0.9587`, `ROC-AUC = 0.9668` |
| BGL Test (`dataset th = 0.005381`) | `F1 = 0.9986`, `R = 1.0000`, `ROC-AUC = 0.9965` |
| OpenStack Test (`dataset th = 0.000642`) | `ROC-AUC = 0.8844`, `R = 0.4821`, `FPR = 0.1105` |
| HDFS_v1 Block-Level (`mean`, Ensemble `a=0.50`) | `F1 = 0.6430`, `PR-AUC = 0.5239`, `ROC-AUC = 0.7623` |
| Stage 2 4-Fold CV (`n = 45`, singleton excluded) | `Macro-F1 = 0.9402 ± 0.1037`, `mean_conf = 0.9564` |
| CPU p95 Latency | Detector `4.148 ms` · Categorizer `0.448 ms` |

See [`docs/benchmarks.md`](docs/benchmarks.md) for the full breakdown, including branch diagnostics and the honest note on class imbalance (`BGL` dominates pooled test counts).

## Quick Start

1. **Install & start the ML service:**
   ```bash
   cd ml
   pip install -r requirements.txt
   uvicorn src.service:app --host 0.0.0.0 --port 8000
   ```
   Verify artifacts loaded at `GET http://localhost:8000/health` (`detector_loaded: true`, `categorizer_loaded: true`).

2. **Run tests & smoke test:**
   ```bash
   cd ml && pytest
   python scripts/smoke_test.py --api-key "$API_KEY"
   ```

3. **Artifact format:** Weights are stored strictly as `state_dict` (`.pt`) + JSON config loaded via `torch.load(..., weights_only=True)`.
