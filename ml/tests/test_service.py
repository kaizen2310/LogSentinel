"""Unit and integration tests for M2 inference service, pipeline, and retrain script."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient

from src.categorizer import CANONICAL_CATEGORIES, CategorizerConfig, FaultCategorizer
from src.detector import DetectorConfig, HybridAttentionLSTMAutoencoder
from src.encoder import DEFAULT_MAX_DELTA_T_SEC, TemplateEncoder, normalize_delta_t
from src.parser import LogTemplateParser
from src.retrain_categorizer import fine_tune_categorizer, prepare_training_samples
from src.service import InferenceEngine, ServiceSettings, create_app
from src.sessionizer import SessionWindowManager

ALERT_SCHEMA_PATH = Path(__file__).resolve().parents[2] / "contracts" / "alert.schema.json"
ALERT_SCHEMA = json.loads(ALERT_SCHEMA_PATH.read_text(encoding="utf-8"))
TEST_API_KEY = "test-secret-api-key-123"


def _assert_alert_matches_contract(alert: dict) -> None:
    required = set(ALERT_SCHEMA["required"])
    allowed = set(ALERT_SCHEMA["properties"].keys())

    assert required.issubset(alert.keys())
    assert set(alert.keys()).issubset(allowed)
    assert alert["severity"] in ALERT_SCHEMA["properties"]["severity"]["enum"]
    assert alert["category"] in ALERT_SCHEMA["properties"]["category"]["enum"]
    assert 0.0 <= alert["category_confidence"] <= 1.0
    assert alert["point_error"] >= 0.0
    assert alert["seq_error"] >= 0.0
    assert alert["anomaly_score"] >= 0.0
    assert alert["delta_t_sec"] >= 0.0
    assert alert["analyst_verdict"] in ALERT_SCHEMA["properties"]["analyst_verdict"]["enum"]
    assert alert["corrected_category"] in ALERT_SCHEMA["properties"]["corrected_category"]["enum"]

    xai = alert["xai"]
    assert xai["method"] in ALERT_SCHEMA["properties"]["xai"]["properties"]["method"]["enum"]
    assert isinstance(xai["recommendation"], str) and xai["recommendation"]
    assert isinstance(xai["top_tokens"], list)
    for item in xai["top_tokens"]:
        assert set(item.keys()) == {"token", "weight"}
        assert isinstance(item["token"], str)
        assert isinstance(item["weight"], (int, float))


def _build_test_client(
    tmp_path: Path,
    threshold: float = 0.0,
    use_captum: bool = True,
) -> tuple[TestClient, InferenceEngine]:
    torch.manual_seed(0)
    emb_dim = 16
    det_cfg = DetectorConfig(
        input_dim=emb_dim + 2,
        seq_len=4,
        point_hidden_dim=16,
        point_latent_dim=8,
        lstm_hidden_dim=8,
        num_heads=4,
        seq_latent_dim=8,
        threshold=threshold,
    )
    cat_cfg = CategorizerConfig(input_dim=emb_dim, hidden_dim=16, novelty_threshold=0.55)
    detector = HybridAttentionLSTMAutoencoder(det_cfg).eval()
    categorizer = FaultCategorizer(cat_cfg).eval()
    encoder = TemplateEncoder(embedding_dim=emb_dim, cache_size=32, use_fallback=True)
    sessionizer = SessionWindowManager(window_size=det_cfg.seq_len, feature_dim=det_cfg.input_dim)

    settings = ServiceSettings(
        api_key=TEST_API_KEY,
        allowed_origins=["http://localhost:3000"],
        novelty_threshold=0.55,
        max_upload_mb=1.0,
        port=8000,
        detector_weights_path=tmp_path / "detector.pt",
        detector_config_path=tmp_path / "detector_config.json",
        categorizer_weights_path=tmp_path / "categorizer.pt",
        categorizer_config_path=tmp_path / "categorizer_config.json",
        use_fallback_encoder=True,
        use_captum=use_captum,
    )
    engine = InferenceEngine(
        settings=settings,
        detector=detector,
        categorizer=categorizer,
        encoder=encoder,
        sessionizer=sessionizer,
        detector_loaded=True,
        categorizer_loaded=True,
    )
    app = create_app(settings=settings, engine=engine)
    return TestClient(app), engine


def test_parser_masks_volatile_tokens_consistently() -> None:
    parser = LogTemplateParser()
    p1 = parser.parse(
        "2026-01-01T10:00:00Z Failed login from 10.0.0.1 trace 550e8400-e29b-41d4-a716-446655440000 code 0x1a2b pid 42"
    )
    p2 = parser.parse(
        "2026-01-02T11:30:15Z Failed login from 192.168.1.9 trace 123e4567-e89b-12d3-a456-426614174000 code 0xff01 pid 99"
    )
    assert p1.template_hash == p2.template_hash
    assert "<IP>" in p1.template
    assert "<UUID>" in p1.template
    assert "<TS>" in p1.template
    assert "<HEX>" in p1.template
    assert "<NUM>" in p1.template


def test_encoder_caches_repeated_templates_and_appends_features() -> None:
    calls = 0

    def fake_embed(text: str) -> np.ndarray:
        nonlocal calls
        calls += 1
        return np.ones(8, dtype=np.float32) * 0.25

    encoder = TemplateEncoder(embedding_dim=8, cache_size=4, embed_fn=fake_embed)
    emb1, step1 = encoder.encode_step("hash-a", "disk full on <NUM>", "CRITICAL", 2.0)
    emb2, step2 = encoder.encode_step("hash-a", "disk full on <NUM>", "INFO", 0.0)

    assert calls == 1
    assert np.allclose(emb1, emb2)
    assert step1.shape == (10,)
    assert step2.shape == (10,)
    assert step1[8] == pytest.approx(normalize_delta_t(2.0, DEFAULT_MAX_DELTA_T_SEC), abs=1e-5)
    raw_encoder = TemplateEncoder(embedding_dim=8, cache_size=4, embed_fn=fake_embed, scale_delta_t=False)
    _, raw_step = raw_encoder.encode_step("hash-a", "disk full on <NUM>", "CRITICAL", 2.0)
    assert raw_step[8] == pytest.approx(np.log1p(2.0), abs=1e-5)
    assert step1[9] == pytest.approx(1.0, abs=1e-5)
    assert step2[8] == pytest.approx(0.0, abs=1e-5)
    assert step2[9] == pytest.approx(0.2, abs=1e-5)
    stats = encoder.cache_stats()
    assert stats["hits"] == 1
    assert stats["misses"] == 1


def test_sessionizer_isolates_entities_and_computes_delta_t() -> None:
    mgr = SessionWindowManager(window_size=3, feature_dim=4)
    vec = np.ones(4, dtype=np.float32)

    k1, t1, dt1 = mgr.compute_delta_t("host-1", "auth", "2026-01-01T00:00:00Z")
    mgr.push(k1, t1, dt1, "tpl-a", "msg-1", vec)

    # Different service should start fresh with delta_t == 0.
    k2, t2, dt2 = mgr.compute_delta_t("host-1", "db", "2026-01-01T00:00:10Z")
    assert k1 != k2
    assert dt2 == pytest.approx(0.0)
    mgr.push(k2, t2, dt2, "tpl-b", "msg-2", vec)

    # Same host-1:auth sees 15s gap.
    k3, t3, dt3 = mgr.compute_delta_t("host-1", "auth", "2026-01-01T00:00:15Z")
    assert k3 == k1
    assert dt3 == pytest.approx(15.0)
    tensor, steps = mgr.push(k3, t3, dt3, "tpl-c", "msg-3", vec)
    assert tensor.shape == (1, 3, 4)
    assert len(steps) == 2

    # trace_id overrides host:service keying.
    kt, _, dtt = mgr.compute_delta_t("host-9", "api", "2026-01-01T00:00:20Z", trace_id="trace-xyz")
    assert kt == "trace-xyz"
    assert dtt == pytest.approx(0.0)


def test_health_is_unauthenticated(tmp_path: Path) -> None:
    client, _ = _build_test_client(tmp_path)
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["detector_loaded"] is True
    assert body["categorizer_loaded"] is True
    assert body["using_fallback_encoder"] is True


def test_auth_rejects_missing_or_wrong_api_key(tmp_path: Path) -> None:
    client, _ = _build_test_client(tmp_path)
    payload = [
        {
            "timestamp": "2026-01-01T00:00:00Z",
            "node_id": "node-1",
            "service": "auth",
            "level": "ERROR",
            "message": "Auth failure for user 123",
        }
    ]

    assert client.post("/predict", json=payload).status_code == 401
    assert (
        client.post("/predict", json=payload, headers={"X-API-Key": "wrong"}).status_code == 401
    )

    files = {"file": ("sample.log", b"ERROR boom\n", "text/plain")}
    assert client.post("/api/audit", files=files).status_code == 401
    assert (
        client.post("/api/audit", files=files, headers={"X-API-Key": "wrong"}).status_code == 401
    )


@pytest.mark.parametrize(
    "bad_filename",
    ["malware.exe", "script.sh", "../../evil.log", "..\\evil.txt", "nested/evil.log"],
)
def test_audit_rejects_disallowed_extensions_and_path_traversal(
    tmp_path: Path, bad_filename: str
) -> None:
    client, _ = _build_test_client(tmp_path)
    resp = client.post(
        "/api/audit",
        headers={"X-API-Key": TEST_API_KEY},
        files={"file": (bad_filename, b"ERROR test line\n", "text/plain")},
    )
    assert resp.status_code == 400


def test_predict_returns_schema_valid_alerts_with_captum(tmp_path: Path) -> None:
    # threshold=0.01 guarantees score / threshold >= 3.0 -> Critical -> exercises Captum IG.
    client, _ = _build_test_client(tmp_path, threshold=0.01, use_captum=True)
    events = [
        {
            "timestamp": "2026-01-01T00:00:00Z",
            "node_id": "node-1",
            "service": "auth",
            "trace_id": "tr-1",
            "level": "WARN",
            "message": "Retrying token verification from 10.0.0.2",
        },
        {
            "timestamp": "2026-01-01T00:00:03Z",
            "node_id": "node-1",
            "service": "auth",
            "trace_id": "tr-1",
            "level": "ERROR",
            "message": "Unauthorized access attempt from 10.0.0.2",
        },
    ]

    resp = client.post("/predict", json=events, headers={"X-API-Key": TEST_API_KEY})
    assert resp.status_code == 200
    body = resp.json()
    assert body["processed"] == 2
    assert body["anomalies"] == 2
    assert len(body["alerts"]) == 2
    for alert in body["alerts"]:
        _assert_alert_matches_contract(alert)
    assert body["alerts"][1]["delta_t_sec"] == pytest.approx(3.0)
    assert body["alerts"][1]["xai"]["method"] == "captum_ig"


def test_audit_valid_file_returns_schema_valid_report(tmp_path: Path) -> None:
    client, _ = _build_test_client(tmp_path, threshold=0.0, use_captum=False)
    content = (
        "2026-01-01T12:00:00Z ERROR Disk write timeout on /dev/sda1\n"
        '{"timestamp":"2026-01-01T12:00:05Z","node_id":"db-1","service":"postgres","level":"CRITICAL","message":"OOM killer terminated worker"}\n'
    ).encode("utf-8")

    resp = client.post(
        "/api/audit",
        headers={"X-API-Key": TEST_API_KEY},
        files={"file": ("service.log", content, "text/plain")},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["lines_processed"] == 2
    assert body["anomalies_detected"] == 2
    assert len(body["alerts"]) == 2
    for alert in body["alerts"]:
        _assert_alert_matches_contract(alert)


def test_retrain_categorizer_weights_corrections_and_saves(tmp_path: Path) -> None:
    torch.manual_seed(3)
    emb_dim = 16
    cfg = CategorizerConfig(input_dim=emb_dim, hidden_dim=16, categories=list(CANONICAL_CATEGORIES))
    model = FaultCategorizer(cfg)
    encoder = TemplateEncoder(embedding_dim=emb_dim, use_fallback=True)

    alerts = [
        {
            "event_template": "Failed password for <NUM>",
            "category": "network_connectivity",
            "analyst_verdict": "confirmed",
            "corrected_category": "security_auth",
        },
        {
            "event_template": "Routine heartbeat ok",
            "category": "service_crash",
            "analyst_verdict": "false_positive",
            "corrected_category": None,
        },
        {
            "event_template": "Disk latency spike <NUM> ms",
            "category": "storage_io",
            "analyst_verdict": "confirmed",
            "corrected_category": None,
        },
        {
            "event_template": "Unlabeled alert ignored",
            "category": "storage_io",
            "analyst_verdict": None,
            "corrected_category": None,
        },
    ]

    features, labels, weights = prepare_training_samples(
        alerts=alerts,
        encoder=encoder,
        categories=cfg.categories,
    )
    assert features.shape == (3, emb_dim)
    assert labels[0].item() == CANONICAL_CATEGORIES.index("security_auth")
    assert weights[0].item() == pytest.approx(2.0)
    assert labels[1].item() == CANONICAL_CATEGORIES.index("novel_unknown")
    assert weights[1].item() == pytest.approx(1.5)
    assert weights[2].item() == pytest.approx(1.0)

    losses = fine_tune_categorizer(model, features, labels, weights, epochs=8, lr=1e-2)
    assert losses[-1] < losses[0]

    w_path = tmp_path / "categorizer.pt"
    c_path = tmp_path / "categorizer_config.json"
    model.save(w_path, c_path)
    restored = FaultCategorizer.load(w_path, c_path, map_location="cpu")
    assert isinstance(restored, FaultCategorizer)
