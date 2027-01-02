# LogSentinel v4 — Benchmark Results

Results from the winning **v4** Kaggle run (`logsentinel_v4_run_20270102_041037.zip`) trained on **1,707,812** Loghub rows across **OpenStack**, **HDFS_v1**, and **BGL**.

## Evaluation Protocol
- **Datasets:** BGL (`500,000` rows, `206,847` anomalies / `41.37%`), HDFS_v1 (`1,000,000` rows, `32,140` anomalies / `3.21%`), OpenStack (`207,812` rows, `112` anomalies / `0.054%`).
- **Stage 1 training:** Normal-only sequences (`seq_len = 20`, `input_dim = 386`: `384` `all-MiniLM-L6-v2` + bounded `log1p(delta_t)` + normalized level) with `WeightedRandomSampler` dataset balancing, padding masking, denoising (`denoise_std = 0.05`), balanced feature-group MSE (`0.80 / 0.10 / 0.10`), and causal next-event cosine prediction head (`next_event_weight = 0.30`).
- **Thresholding:** Per-service `q = 0.99` threshold guarded by validation F1 (`[th-guard]`), falling back to dataset-aware thresholds (`bgl: 0.005381`, `hdfs_v1: 0.004265`, `openstack: 0.000642`).
- **Stage 2 novelty cutoff:** `confidence < 0.55 -> novel_unknown`.
- **Run date:** `2027-01-02` (UTC `03:46:51`)
- **Environment:** Kaggle `Tesla T4` (`14.56 GB` VRAM, AMP `float16`), `4` CPU cores, `31.35 GB` RAM, PyTorch `2.11.0+cu130`, Python `3.13.16`.
- **Wall-clock time:** `725.37s` Stage 1 LSTM training (early stop epoch `12`, best epoch `8`, `val_normal_loss = 0.000886`), `1255.72s` total run.

## 1. Stage 1 Anomaly Detection (Event-Level Test Set)

> **Reporting note:** BGL accounts for the vast majority of test anomalies, so pooled metrics are dominated by BGL. Per-dataset rows below reflect true behavior on each source system.

| Scope | Threshold Policy | Precision | Recall | F1 | PR-AUC | ROC-AUC | FPR | TP / FP / FN |
|---|---|---|---|---|---|---|---|---|
| Pooled (all 3) | `svc+ds th` (`[th-guard]`) | 0.9198 | 0.9587 | 0.9388 | 0.9121 | 0.9668 | 0.0344 | 103,785 / 9,046 / 4,475 |
| Pooled (all 3) | `dataset th` | 0.9197 | 0.9587 | 0.9388 | 0.9121 | 0.9668 | 0.0345 | 103,788 / 9,060 / 4,472 |
| Pooled (all 3) | `global th` (`0.007446`) | 0.9807 | 0.9485 | 0.9643 | 0.9121 | 0.9668 | 0.0077 | 102,682 / 2,020 / 5,578 |
| **BGL** | `dataset th` (`0.005381`) | 0.9973 | 1.0000 | 0.9986 | 0.9898 | 0.9965 | 0.0048 | 103,423 / 283 / 1 |
| **HDFS_v1** (event) | `dataset th` (`0.004265`) | 0.0747 | 0.0707 | 0.0726 | 0.0681 | 0.4799 | 0.0257 | 338 / 4,189 / 4,442 |
| **OpenStack** | `dataset th` (`0.000642`) | 0.0059 | 0.4821 | 0.0116 | 0.0062 | 0.8844 | 0.1105 | 27 / 4,588 / 29 |

### Stage 1 Branch Diagnostics (Test Set)

| Branch | Cohen's *d* | Precision | Recall | F1 | PR-AUC | ROC-AUC | FPR |
|---|---|---|---|---|---|---|---|
| `point_error` | 3.4176 | 0.8478 | 0.9572 | 0.8992 | 0.9688 | 0.9731 | 0.0708 |
| `seq_error` | 2.5189 | 0.9174 | 0.4865 | 0.6358 | 0.9263 | 0.9624 | 0.0180 |
| `fused_error` | 3.5637 | 0.9988 | 0.4874 | 0.6551 | 0.9716 | 0.9744 | 0.0002 |
| `next_event_error` | 4.3249 | 0.8879 | 0.9584 | 0.9218 | 0.8953 | 0.9657 | 0.0498 |
| `anomaly_score` (combined) | 4.5255 | 0.9807 | 0.9485 | 0.9643 | 0.9121 | 0.9668 | 0.0077 |

Attention entropy (max uniform `2.996`): `normal = 1.450` | `anomaly = 2.808`.

## 2. HDFS_v1 Block-Level Test Metrics

| Aggregation | Model | Quantile / Alpha | Precision | Recall | F1 | PR-AUC | ROC-AUC | FPR |
|---|---|---|---|---|---|---|---|---|
| `max` | LSTM v4 | `q=0.999` | 0.9430 | 0.3085 | 0.4649 | 0.3401 | 0.5626 | 0.0009 |
| `max` | IForest | `q=0.900` | 0.0452 | 0.9729 | 0.0864 | 0.2484 | 0.6388 | 0.9590 |
| `mean` | LSTM v4 | `q=0.990` | 0.4162 | 0.3492 | 0.3797 | 0.3268 | 0.5610 | 0.0229 |
| `mean` | **IForest** | `q=0.999` | 0.9601 | 0.4898 | **0.6487** | 0.5036 | 0.7148 | 0.0009 |
| `mean` | **Ensemble** | `a=0.50` | 0.9295 | 0.4915 | 0.6430 | **0.5239** | 0.7623 | 0.0017 |
| `p95` | Ensemble | `a=0.35` | 0.7197 | 0.5525 | 0.6251 | 0.5083 | 0.7536 | 0.0100 |

## 3. Stage 2 Fault Categorization & Novelty Routing

- **Real template seed matches (OpenStack + HDFS_v1 + BGL):** `46` total (`network_connectivity: 25`, `service_crash: 12`, `resource_exhaustion: 4`, `storage_io: 4`, `security_auth: 1`).
- **4-fold Cross-Validation:** **`Macro-F1 = 0.9402 ± 0.1037`** (`n = 45`; singleton class `security_auth` with 1 real sample was excluded from CV folds).
- **Test-set distribution** (`n_flagged = 112,831` events; `5,000` sampled for Stage 2 reporting): `service_crash: 4,536`, `network_connectivity: 237`, `novel_unknown: 195`, `resource_exhaustion: 26`, `storage_io: 6`.
- **Novelty & confidence:** `novel_rate = 0.039`, `raw_novel_logit_rate = 0.0`, `mean_confidence = 0.9564`.

## 4. CPU Inference Latency

Measured on CPU (single-threaded/standard container CPU, loaded `ml/artifacts/*.pt`, `weights_only=True`):

| Component | p95 Latency (ms) | Target |
|---|---|---|
| Stage 1 `HybridAttentionLSTMAutoencoder` | **4.148 ms** | `< 5 ms` |
| Stage 2 `FaultCategorizer` | **0.448 ms** | `< 5 ms` |
