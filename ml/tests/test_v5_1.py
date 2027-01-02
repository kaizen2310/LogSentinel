"""Smoke & parity tests for LogSentinel v5.1 drop-in engine."""

from __future__ import annotations

from pathlib import Path

from src.v5_engine import LogSentinelV51Engine, match_stage2_rule
from src.v5_masking import mask_log, template_hash

ART_DIR = Path(__file__).resolve().parent.parent / "artifacts_v5_1"


def test_mask_log_preserves_http_and_collapses_ssh_users() -> None:
    m1 = mask_log('10.0.0.1 "POST /v2/servers HTTP/1.1" status: 200 len: 1234')
    m2 = mask_log('10.0.0.9 "POST /v2/servers HTTP/1.1" status: 200 len: 9876')
    assert "HTTP_200" in m1
    assert template_hash(m1) == template_hash(m2)

    s1 = mask_log("Failed password for invalid user alice from 10.0.0.1 port 22 ssh2")
    s2 = mask_log("Failed password for invalid user bob from 192.168.1.9 port 4444 ssh2")
    assert s1 == s2
    assert match_stage2_rule(s1) == "security_auth"


def test_v5_1_engine_loads_and_scores() -> None:
    engine = LogSentinelV51Engine(ART_DIR, use_fallback_encoder=True)
    res = engine.score_event(
        {
            "timestamp": "2027-01-02T10:00:00Z",
            "node_id": "node-1",
            "service": "nova.osapi_compute.wsgi.server",
            "level": "INFO",
            "message": '10.0.0.1 "POST /v2/servers HTTP/1.1" status: 200 len: 512',
            "source_dataset": "openstack",
        }
    )
    assert res["severity"] != "Critical"
    blk = engine.score_hdfs_block(
        [
            {
                "timestamp": "2027-01-02T10:00:00Z",
                "node_id": "hdfs",
                "service": "dfs.DataNode",
                "level": "INFO",
                "message": "Receiving block blk_123 src: /10.0.0.1:50010 dest: /10.0.0.2:50010",
            }
        ]
    )
    assert "score" in blk and "is_anomaly" in blk
