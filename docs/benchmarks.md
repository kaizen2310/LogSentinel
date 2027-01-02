# LogSentinel — Benchmark Results (v4 → v5 → v5.1)

**Current recommended release:** **`v5.1`** (`ml/artifacts_v5_1/`, ~`3.1 MB` total, stateless regex masking, 4 real Loghub domains including `SSH`).

## Head-to-Head Comparison (Verified Per-Dataset Metrics)

| Metric | v4 | v5 | **v5.1** |
|---|---|---|---|
| **OpenStack `HTTP_200` Critical FPs** | Flagged in replay | `0` | **`0`** (`0 High`, `0 Critical` on `41,540` normal) |
| **OpenStack `ROC-AUC`** | `0.8844` (`56` pos) | `0.4302` (`3,687` mislabeled lines) | `0.6992` row / **`0.8562` tpl-dedup** (`23` real pos) |
| **HDFS_v1 Block `ROC-AUC`** | `0.7623` (ensemble) | `0.7752` | **`0.7927`** |
| **HDFS_v1 Block `F1` / `PR-AUC`** | `0.6430` / `0.5239` | `0.4762` / `0.2905` | **`0.6230`** / **`0.4589`** (`P = 0.8504`, `FPR = 0.0040`, `4.03 FP/1k`) |
| **BGL `F1` / Normal `High`+`Crit` FPs** | `0.9986` / — | `0.9460` / `8,192 High` | **`0.9461`** / **`0 High`, `0 Critical`** on `65,520` normal |
| **SSH `PR-AUC` / `ROC-AUC`** | *Not included* | `0.9171` / `0.9070` | **`0.9067` / `0.8988`** (`P @ 1% FPR = 0.9702`) |
| **Stage 2 CV `Macro-F1`** | `0.9402` (`security_auth` excluded) | `0.5586 ± 0.0195` (`n=41`) | **`0.7214 ± 0.0155`** (`n=39`, `security_auth: 17` included; `resource_exhaustion: 1` excluded) |

## v5.1 Path A — HDFS_v1 Block-Level (`13,234` test blocks, `590` positive)
- **At `1%` FPR (`th = 0.53323`):** `P = 0.6927`, `R = 0.4966`, `F1 = 0.5785`, `PR-AUC = 0.4589`, `ROC-AUC = 0.7927`, `FPR = 0.0103`, `TP/FP/FN = 293/130/297`.
- **At val-tuned F1 threshold (`th = 0.53960`):** `P = 0.8504`, `R = 0.4915`, `F1 = 0.6230`, `FPR = 0.0040` (`4.03 FP / 1k` normal blocks), `TP/FP/FN = 290/51/300`.
- **Recall @ `5%` FPR:** `0.5780`.

## v5.1 Honest Remaining Trade-Offs
- `SSH` still produced `375 / 45,069` (`0.83%`) normal `Critical` FPs in the test split.
- `Stage 2` rare real templates (`network_connectivity: 2`, `service_crash: 2`, singleton `resource_exhaustion: 1`) remain thin on Loghub and should be grown through analyst feedback (`retrain_categorizer.py`).
