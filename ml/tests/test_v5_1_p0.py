"""Unit tests for LogSentinel v5.1 P0 rule guards and /api/audit."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

from src.v5_engine import LogSentinelV51Engine

ARTIFACTS_DIR = Path(__file__).resolve().parent.parent / "artifacts_v5_1"


def _ev(ts: datetime, *, service: str, message: str, source_dataset: str = "ssh", node_id: str = "node-1") -> dict:
    return {
        "timestamp": ts.isoformat().replace("+00:00", "Z"),
        "node_id": node_id,
        "service": service,
        "trace_id": None,
        "level": "ERROR",
        "message": message,
        "source_dataset": source_dataset,
    }


def test_oom_rule_triggers_critical_and_cools_down() -> None:
    eng = LogSentinelV51Engine(ARTIFACTS_DIR, use_fallback_encoder=True, cooldown_sec=300.0)
    t0 = datetime(2027, 1, 2, 12, 0, 0, tzinfo=timezone.utc)

    r1 = eng.score_event(
        _ev(
            t0,
            service="hdfs-datanode",
            source_dataset="openstack",
            message="OutOfMemoryError: Java heap space exhausted during block replication.",
        )
    )
    assert r1["is_anomaly"] is True
    assert r1["suppressed_by_cooldown"] is False
    assert r1["severity"] == "Critical"
    assert r1["category"] == "resource_exhaustion"
    assert r1["triggered_by"] == ["rule_oom"]

    # Repeat within 300s cooldown is suppressed
    r2 = eng.score_event(
        _ev(
            t0 + timedelta(seconds=10),
            service="hdfs-datanode",
            source_dataset="openstack",
            message="OutOfMemoryError: Java heap space exhausted during block replication.",
        )
    )
    assert r2["is_anomaly"] is True
    assert r2["suppressed_by_cooldown"] is True
    assert r2["occurrence_count"] == 2

    # Legacy adapter matches alert.schema.json required keys
    legacy = eng.to_legacy_alert(r1)
    assert legacy["xai"]["method"] == "heuristic"
    assert legacy["category"] == "resource_exhaustion"
    assert legacy["severity"] == "Critical"


def test_ssh_bruteforce_window_suppresses_isolated_failures() -> None:
    eng = LogSentinelV51Engine(ARTIFACTS_DIR, use_fallback_encoder=True, cooldown_sec=300.0)
    t0 = datetime(2027, 1, 2, 12, 0, 0, tzinfo=timezone.utc)

    # First 4 failures within 60s are absorbed
    for i in range(4):
        res = eng.score_event(
            _ev(
                t0 + timedelta(seconds=i * 5),
                service="sshd",
                source_dataset="ssh",
                message="Failed password for invalid user admin from 10.0.0.99 port 22 ssh2",
            )
        )
        assert res["is_anomaly"] is False
        assert res["category_source"] == "rule_suppressed"

    # 5th failure triggers High security_auth
    res5 = eng.score_event(
        _ev(
            t0 + timedelta(seconds=25),
            service="sshd",
            source_dataset="ssh",
            message="Failed password for invalid user admin from 10.0.0.99 port 22 ssh2",
        )
    )
    assert res5["is_anomaly"] is True
    assert res5["suppressed_by_cooldown"] is False
    assert res5["severity"] == "High"
    assert res5["category"] == "security_auth"
    assert res5["triggered_by"] == ["rule_ssh_bruteforce"]


def test_http_5xx_burst_triggers_high() -> None:
    eng = LogSentinelV51Engine(ARTIFACTS_DIR, use_fallback_encoder=True, cooldown_sec=300.0)
    t0 = datetime(2027, 1, 2, 12, 0, 0, tzinfo=timezone.utc)

    for i in range(2):
        eng.score_event(
            _ev(
                t0 + timedelta(seconds=i * 5),
                service="nova-api",
                source_dataset="openstack",
                message='10.0.0.1 "GET /v2/servers HTTP/1.1" status: 500 len: 120',
            )
        )

    res3 = eng.score_event(
        _ev(
            t0 + timedelta(seconds=12),
            service="nova-api",
            source_dataset="openstack",
            message='10.0.0.1 "GET /v2/servers HTTP/1.1" status: 500 len: 120',
        )
    )
    assert res3["is_anomaly"] is True
    assert res3["severity"] == "High"
    assert res3["category"] == "service_crash"
    assert res3["triggered_by"] == ["rule_http_500_burst"]


def test_v5_audit_endpoint_contract(monkeypatch) -> None:
    from fastapi.testclient import TestClient

    from src.v5_service import create_v5_app

    monkeypatch.setenv("API_KEY", "test-secret")
    monkeypatch.setenv("ALLOWED_ORIGINS", "http://localhost:3000")
    eng = LogSentinelV51Engine(ARTIFACTS_DIR, use_fallback_encoder=True)
    app = create_v5_app(engine=eng)
    client = TestClient(app)

    log_bytes = (
        b"2027-01-02T12:00:00Z ERROR OutOfMemoryError: Java heap space exhausted\n"
        b"2027-01-02T12:00:01Z INFO Health check ok\n"
    )
    resp = client.post(
        "/api/audit",
        headers={"X-API-Key": "test-secret"},
        files={"file": ("OpenStack_test.log", log_bytes, "text/plain")},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["lines_processed"] == 2
    assert body["anomalies_detected"] >= 1
    assert "report_id" in body and "alerts" in body
