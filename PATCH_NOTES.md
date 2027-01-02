# LogSentinel v4 Repo Drop-In Patch

Copy the contents of this archive directly into the root of `LogSentinel-main/` (overwrite existing files):

1. `ml/artifacts/detector.pt` + `detector_config.json` + `categorizer.pt` + `categorizer_config.json` — winning v4 weights and configs (replaces stale v1 `detector_config.json` and adds missing `.pt` weights).
2. `ml/src/detector.py` — adds `bgl.` prefix fallback to `dataset_thresholds["bgl"]` inside `threshold_for_service()`.
3. `ml/src/service.py` — passes `dataset=event.source_dataset` into `self.detector.score(...)`.
4. `ml/tests/test_service.py` — updates `delta_t` assertion to match `normalize_delta_t(2.0, DEFAULT_MAX_DELTA_T_SEC)` and verifies `scale_delta_t=False`.
5. `docs/benchmarks.md` & `README.md` — updated with verified v4 benchmark metrics.

Verify after applying:
```bash
pytest ml/tests
python scripts/smoke_test.py --api-key "$API_KEY"
```
