from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import httpx
import pytest
import redis
from jsonschema import Draft202012Validator, FormatChecker

INGESTION_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = INGESTION_DIR.parent
SCHEMA_PATH = REPO_ROOT / "contracts" / "log_event.schema.json"

if str(INGESTION_DIR) not in sys.path:
    sys.path.insert(0, str(INGESTION_DIR))

import consumer  # noqa: E402
import replay_loghub  # noqa: E402


def _make_log_event_validator() -> Draft202012Validator:
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    checker = FormatChecker()

    @checker.checks("date-time")
    def _is_datetime(value: object) -> bool:
        if not isinstance(value, str):
            return True
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        return parsed.tzinfo is not None

    return Draft202012Validator(schema, format_checker=checker)


VALIDATOR = _make_log_event_validator()


class FakePipeline:
    def __init__(self, store: list[tuple[str, dict[str, str]]]) -> None:
        self._store = store
        self._pending: list[tuple[str, dict[str, str]]] = []
        self.executed = False

    def xadd(self, stream_key: str, fields: dict[str, str]) -> FakePipeline:
        self._pending.append((stream_key, fields))
        return self

    def execute(self) -> list[str]:
        self.executed = True
        self._store.extend(self._pending)
        ids = [f"1-{i}" for i in range(len(self._pending))]
        self._pending = []
        return ids


class FakeRedisProducer:
    def __init__(self) -> None:
        self.entries: list[tuple[str, dict[str, str]]] = []
        self.pipelines: list[FakePipeline] = []

    def pipeline(self, transaction: bool = False) -> FakePipeline:
        assert transaction is False
        pipe = FakePipeline(self.entries)
        self.pipelines.append(pipe)
        return pipe


class FakeResponse:
    def __init__(self, status_code: int, payload: Any, url: str = "http://test") -> None:
        self.status_code = status_code
        self._payload = payload
        self._request = httpx.Request("POST", url)

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise httpx.HTTPStatusError(
                f"HTTP {self.status_code}",
                request=self._request,
                response=httpx.Response(self.status_code, request=self._request),
            )

    def json(self) -> Any:
        return self._payload


class FakeHttpClient:
    def __init__(self, handler: Any) -> None:
        self.handler = handler
        self.calls: list[dict[str, Any]] = []
        self.closed = False

    def post(self, url: str, json: Any = None, headers: dict[str, str] | None = None, timeout: float = 30.0) -> Any:
        call = {"url": url, "json": json, "headers": headers or {}, "timeout": timeout}
        self.calls.append(call)
        return self.handler(call)

    def close(self) -> None:
        self.closed = True


class FakeRedisConsumer:
    def __init__(self, batches: list[Any], busygroup: bool = False) -> None:
        self._batches = list(batches)
        self._busygroup = busygroup
        self.group_created = False
        self.acked: list[tuple[str, str, tuple[str, ...]]] = []

    def xgroup_create(self, stream_key: str, group_name: str, id: str = "0", mkstream: bool = True) -> None:
        self.group_created = True
        if self._busygroup:
            raise redis.ResponseError("BUSYGROUP Consumer Group name already exists")

    def xreadgroup(self, group: str, consumer_name: str, streams: dict[str, str], count: int, block: int) -> Any:
        if not self._batches:
            return []
        item = self._batches.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    def xack(self, stream_key: str, group_name: str, *ids: str) -> int:
        self.acked.append((stream_key, group_name, ids))
        return len(ids)


def _sample_config() -> consumer.ConsumerConfig:
    return consumer.ConsumerConfig(
        redis_url="redis://localhost:6379",
        stream_key="logsentinel:events",
        group_name="logsentinel-ml",
        consumer_name="test-worker",
        ml_service_url="http://ml.local:8000",
        backend_url="http://backend.local:5000",
        api_key="test-secret-key",
        batch_size=50,
        block_ms=10,
        report_every=1,
        max_retries=3,
        base_backoff_sec=0.1,
        reconnect_backoff_sec=0.01,
    )


def _sample_alert(index: int = 0) -> dict[str, Any]:
    return {
        "timestamp": "2026-01-01T12:00:00Z",
        "node_id": f"node-{index}",
        "service": "nova.compute",
        "trace_id": None,
        "event_template": "Failed to connect to <*>",
        "raw_message": f"Failed to connect to host-{index}",
        "severity": "High",
        "category": "network_connectivity",
        "category_confidence": 0.91,
        "point_error": 0.82,
        "seq_error": 0.64,
        "anomaly_score": 0.77,
    }


def test_normalize_raw_loghub_formats_match_schema() -> None:
    samples = [
        (
            "openstack",
            "nova-compute.log.1.2017-05-16_13:55:31 2017-05-16 00:00:00.008 2931 INFO nova.compute.manager [req-abc12345-6789] Instance started",
            "openstack",
            "req-abc12345-6789",
            "INFO",
        ),
        (
            "hdfs",
            "081109 203518 148 WARN dfs.DataNode$DataXceiver: Receiving block blk_-1608999687919862906 src: /10.250.19.102:54106",
            "hdfs",
            "blk_-1608999687919862906",
            "WARN",
        ),
        (
            "bgl",
            "- 1117838570 2005.06.03 R02-M1-N0-C:J12-U11 2005-06-03-15.42.50.363779 R02-M1-N0-C:J12-U11 RAS KERNEL FATAL instruction cache parity error",
            "bgl",
            None,
            "CRITICAL",
        ),
        (
            "plain",
            "2026-06-01T10:15:30Z ERROR Database connection refused",
            "plain",
            None,
            "ERROR",
        ),
    ]

    for fmt, line, expected_dataset, expected_trace, expected_level in samples:
        event = replay_loghub.normalize_log_line(line, fmt=fmt)
        assert event is not None
        VALIDATOR.validate(event)
        assert event["source_dataset"] == expected_dataset
        assert event["trace_id"] == expected_trace
        assert event["level"] == expected_level


def test_normalize_csv_loghub_formats_match_schema(tmp_path: Path) -> None:
    openstack_csv = tmp_path / "OpenStack_structured.csv"
    openstack_csv.write_text(
        "LineId,Logrecord,Date,Time,Pid,Level,Component,ADDR,Content,EventId,EventTemplate\n"
        "1,nova-api.log.1,2017-05-16,00:00:01.000,123,WARNING,nova.api,10.0.0.1,Timeout for req-1111-aaaa,E1,Timeout\n",
        encoding="utf-8",
    )
    hdfs_csv = tmp_path / "HDFS_structured.csv"
    hdfs_csv.write_text(
        "LineId,Date,Time,Pid,Level,Component,Content,EventId,EventTemplate\n"
        "1,081109,203518,148,INFO,dfs.FSNamesystem,BLOCK* NameSystem.addStoredBlock blk_12345 10.250.1.2,E2,addStoredBlock\n",
        encoding="utf-8",
    )
    bgl_csv = tmp_path / "BGL_structured.csv"
    bgl_csv.write_text(
        "LineId,Label,Timestamp,Date,Node,Time,NodeRepeat,Type,Component,Level,Content,EventId,EventTemplate\n"
        "1,-,1117838570,2005.06.03,R02-M1-N0,2005-06-03-15.42.50.363779,R02-M1-N0,RAS,KERNEL,SEVERE,double-hummer alignment exception,E3,exception\n",
        encoding="utf-8",
    )

    for path, expected_dataset in ((openstack_csv, "openstack"), (hdfs_csv, "hdfs"), (bgl_csv, "bgl")):
        events = list(replay_loghub.iter_log_events(path, fmt="auto"))
        assert len(events) == 1
        VALIDATOR.validate(events[0])
        assert events[0]["source_dataset"] == expected_dataset


def test_iter_log_events_auto_raw_log_and_max_lines(tmp_path: Path) -> None:
    raw_file = tmp_path / "sample.log"
    raw_file.write_text(
        "081109 203518 148 INFO dfs.DataNode: Receiving block blk_1 src: /10.0.0.1:50010\n"
        "081109 203519 148 INFO dfs.DataNode: Receiving block blk_2 src: /10.0.0.2:50010\n"
        "081109 203520 148 INFO dfs.DataNode: Receiving block blk_3 src: /10.0.0.3:50010\n",
        encoding="utf-8",
    )

    events = list(replay_loghub.iter_log_events(raw_file, fmt="auto", max_lines=2))
    assert len(events) == 2
    assert events[0]["source_dataset"] == "hdfs"
    assert events[1]["trace_id"] == "blk_2"
    for event in events:
        VALIDATOR.validate(event)


def test_publish_events_batches_and_rate_limits() -> None:
    client = FakeRedisProducer()
    sleeps: list[float] = []
    clock = {"now": 0.0}

    events = (
        {
            "timestamp": "2026-01-01T00:00:00Z",
            "node_id": f"node-{i}",
            "service": "svc",
            "trace_id": None,
            "level": "INFO",
            "message": f"event {i}",
            "source_dataset": "plain",
        }
        for i in range(5)
    )

    count = replay_loghub.publish_events(
        client,
        "logsentinel:events",
        events,
        batch_size=2,
        rate_limit=2.0,
        sleep_fn=sleeps.append,
        monotonic_fn=lambda: clock["now"],
    )

    assert count == 5
    assert len(client.pipelines) == 3  # batches of 2, 2, 1
    assert all(p.executed for p in client.pipelines)
    assert len(client.entries) == 5
    assert sleeps == [1.0, 2.0, 2.5]
    decoded = json.loads(client.entries[0][1]["payload"])
    VALIDATOR.validate(decoded)


def test_consumer_forwards_only_alerts_and_acks() -> None:
    cfg = _sample_config()
    event_normal = {
        "timestamp": "2026-01-01T12:00:00Z",
        "node_id": "node-1",
        "service": "auth",
        "trace_id": None,
        "level": "INFO",
        "message": "login ok",
        "source_dataset": "plain",
    }
    event_alert = {**event_normal, "level": "ERROR", "message": "connection refused"}

    batch_1 = [("1-0", {"payload": json.dumps(event_normal)})]
    batch_2 = [("1-1", {"payload": json.dumps(event_alert)})]
    redis_mock = FakeRedisConsumer(
        [
            [("logsentinel:events", batch_1)],
            [("logsentinel:events", batch_2)],
        ],
        busygroup=True,
    )

    def handler(call: dict[str, Any]) -> FakeResponse:
        if call["url"].endswith("/predict"):
            if call["json"][0]["message"] == "login ok":
                return FakeResponse(200, {"processed": 1, "anomalies": 0, "alerts": []})
            return FakeResponse(200, {"processed": 1, "anomalies": 1, "alerts": [_sample_alert(1)]})
        if call["url"].endswith("/api/logs"):
            return FakeResponse(201, {"inserted": len(call["json"])})
        raise AssertionError(f"Unexpected URL: {call['url']}")

    http_mock = FakeHttpClient(handler)
    stats = consumer.run_consumer(
        cfg,
        redis_factory=lambda: redis_mock,
        http_client=http_mock,
        max_batches=2,
        sleep_fn=lambda _s: None,
    )

    assert stats == {"batches": 2, "events": 2, "alerts": 1}
    assert redis_mock.group_created is True
    assert redis_mock.acked == [
        ("logsentinel:events", "logsentinel-ml", ("1-0",)),
        ("logsentinel:events", "logsentinel-ml", ("1-1",)),
    ]

    predict_calls = [c for c in http_mock.calls if c["url"].endswith("/predict")]
    backend_calls = [c for c in http_mock.calls if c["url"].endswith("/api/logs")]
    assert len(predict_calls) == 2
    assert len(backend_calls) == 1  # Normal batch must NEVER be sent to /api/logs
    assert backend_calls[0]["headers"]["X-API-Key"] == "test-secret-key"
    assert predict_calls[0]["headers"]["X-API-Key"] == "test-secret-key"


def test_post_json_with_retry_exponential_backoff() -> None:
    sleeps: list[float] = []
    attempts = {"count": 0}

    def handler(call: dict[str, Any]) -> FakeResponse:
        attempts["count"] += 1
        if attempts["count"] == 1:
            raise httpx.ConnectError("transient network error")
        if attempts["count"] == 2:
            return FakeResponse(503, {"error": "temporarily unavailable"})
        return FakeResponse(201, {"inserted": 1})

    http_mock = FakeHttpClient(handler)
    result = consumer.post_json_with_retry(
        http_mock,
        "http://backend.local:5000/api/logs",
        [_sample_alert(0)],
        api_key="test-key",
        max_retries=3,
        base_backoff_sec=0.25,
        sleep_fn=sleeps.append,
    )

    assert result == {"inserted": 1}
    assert attempts["count"] == 3
    assert sleeps == [0.25, 0.5]


def test_post_json_with_retry_does_not_retry_400() -> None:
    sleeps: list[float] = []
    http_mock = FakeHttpClient(lambda _c: FakeResponse(400, {"error": "bad request"}))

    with pytest.raises(httpx.HTTPStatusError):
        consumer.post_json_with_retry(
            http_mock,
            "http://backend.local:5000/api/logs",
            [_sample_alert(0)],
            api_key="test-key",
            max_retries=3,
            base_backoff_sec=0.25,
            sleep_fn=sleeps.append,
        )

    assert len(http_mock.calls) == 1
    assert sleeps == []


def test_consumer_reconnects_after_redis_error() -> None:
    cfg = _sample_config()
    event = {
        "timestamp": "2026-01-01T12:00:00Z",
        "node_id": "node-1",
        "service": "svc",
        "trace_id": None,
        "level": "INFO",
        "message": "ok",
        "source_dataset": "plain",
    }

    first_client = FakeRedisConsumer([redis.ConnectionError("connection dropped")])
    second_client = FakeRedisConsumer([[("logsentinel:events", [("2-0", {"payload": json.dumps(event)})])]])
    clients = [first_client, second_client]

    http_mock = FakeHttpClient(
        lambda _c: FakeResponse(200, {"processed": 1, "anomalies": 0, "alerts": []})
    )
    sleeps: list[float] = []
    stats = consumer.run_consumer(
        cfg,
        redis_factory=lambda: clients.pop(0),
        http_client=http_mock,
        max_batches=1,
        sleep_fn=sleeps.append,
    )

    assert stats == {"batches": 1, "events": 1, "alerts": 0}
    assert sleeps == [cfg.reconnect_backoff_sec]
    assert second_client.acked == [("logsentinel:events", "logsentinel-ml", ("2-0",))]
