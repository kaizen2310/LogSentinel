"""Redis Streams consumer for LogSentinel v2 / v5.1.

Reads event batches from ``REDIS_STREAM_KEY`` using Redis consumer groups
(``XREADGROUP`` + ``XACK``), sends them to ``${ML_SERVICE_URL}/predict`` (and
optionally routes HDFS ``blk_*`` events to ``/predict/hdfs-block``), forwards
ONLY returned alerts to ``${BACKEND_URL}/api/logs`` with exponential retry,
writes malformed/poison records to a dead-letter stream (``:dlq``), and logs
tail batches whenever the stream goes idle.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import signal
import sys
import time
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import httpx
import redis
from dotenv import load_dotenv

MAX_BACKEND_ALERT_BATCH = 200
_RETRYABLE_STATUS_CODES = frozenset({408, 429, 500, 502, 503, 504})
_HDFS_BLOCK_RE = re.compile(r"\b(blk_-?\d+)\b")


def load_env() -> None:
    """Load environment variables from CWD or repository root ``.env``."""
    load_dotenv()
    root_env = Path(__file__).resolve().parent.parent / ".env"
    if root_env.exists():
        load_dotenv(root_env, override=False)


@dataclass(frozen=True)
class ConsumerConfig:
    redis_url: str
    stream_key: str
    group_name: str
    consumer_name: str
    ml_service_url: str
    backend_url: str
    api_key: str
    batch_size: int = 50
    block_ms: int = 2000
    report_every: int = 10
    max_retries: int = 4
    base_backoff_sec: float = 0.5
    reconnect_backoff_sec: float = 1.0
    http_timeout_sec: float = 30.0
    dlq_stream_key: str | None = None
    enable_hdfs_blocks: bool = False
    claim_idle_ms: int = 60000

    @property
    def resolved_dlq_key(self) -> str:
        return self.dlq_stream_key or f"{self.stream_key}:dlq"

    @classmethod
    def from_env(
        cls,
        *,
        group_name: str = "logsentinel-ml",
        consumer_name: str | None = None,
        batch_size: int = 50,
        block_ms: int = 2000,
        report_every: int = 10,
        max_retries: int = 4,
        enable_hdfs_blocks: bool | None = None,
    ) -> ConsumerConfig:
        redis_url = os.getenv("REDIS_URL", "")
        stream_key = os.getenv("REDIS_STREAM_KEY", "logsentinel:events")
        ml_service_url = os.getenv("ML_SERVICE_URL", "").rstrip("/")
        backend_url = os.getenv("BACKEND_URL", "").rstrip("/")
        api_key = os.getenv("API_KEY", "")
        dlq_key = os.getenv("REDIS_DLQ_KEY") or None
        hdfs_env = os.getenv("ENABLE_HDFS_BLOCK_ROUTING", "0").lower() in {"1", "true", "yes"}
        claim_idle_ms = int(os.getenv("CLAIM_IDLE_MS", "60000"))

        missing = [
            name
            for name, val in (
                ("REDIS_URL", redis_url),
                ("ML_SERVICE_URL", ml_service_url),
                ("BACKEND_URL", backend_url),
                ("API_KEY", api_key),
            )
            if not val
        ]
        if missing:
            raise ValueError(f"Missing required environment variables: {', '.join(missing)}")

        resolved_consumer = consumer_name or os.getenv("CONSUMER_NAME") or f"worker-{os.getpid()}"
        return cls(
            redis_url=redis_url,
            stream_key=stream_key,
            group_name=group_name,
            consumer_name=resolved_consumer,
            ml_service_url=ml_service_url,
            backend_url=backend_url,
            api_key=api_key,
            batch_size=batch_size,
            block_ms=block_ms,
            report_every=report_every,
            max_retries=max_retries,
            dlq_stream_key=dlq_key,
            enable_hdfs_blocks=hdfs_env if enable_hdfs_blocks is None else enable_hdfs_blocks,
            claim_idle_ms=claim_idle_ms,
        )


def ensure_consumer_group(client: Any, stream_key: str, group_name: str) -> None:
    """Create the consumer group if it does not already exist."""
    try:
        client.xgroup_create(stream_key, group_name, id="0", mkstream=True)
    except redis.ResponseError as exc:
        if "BUSYGROUP" not in str(exc):
            raise


def decode_stream_entry(fields: dict[Any, Any]) -> dict[str, Any] | None:
    """Decode a Redis Stream entry dictionary into a LogEvent dict."""
    if not fields:
        return None
    raw_payload = fields.get("payload")
    if raw_payload is None:
        raw_payload = fields.get(b"payload")
    if raw_payload is not None:
        if isinstance(raw_payload, bytes):
            raw_payload = raw_payload.decode("utf-8", errors="replace")
        try:
            parsed = json.loads(raw_payload)
            return parsed if isinstance(parsed, dict) else None
        except json.JSONDecodeError:
            return None

    decoded: dict[str, Any] = {}
    for k, v in fields.items():
        key = k.decode("utf-8", errors="replace") if isinstance(k, bytes) else str(k)
        val = v.decode("utf-8", errors="replace") if isinstance(v, bytes) else v
        decoded[key] = val
    return decoded if decoded else None


def _send_to_dlq(redis_client: Any, config: ConsumerConfig, msg_id: str, reason: str, raw: Any) -> None:
    """Best-effort write of malformed/poison entries to the dead-letter stream."""
    xadd = getattr(redis_client, "xadd", None)
    if xadd is None:
        return
    try:
        xadd(
            config.resolved_dlq_key,
            {
                "original_id": str(msg_id),
                "reason": reason[:200],
                "payload": json.dumps(raw, default=str)[:4000],
                "failed_at": datetime.now(timezone.utc).isoformat(),
            },
            maxlen=5000,
            approximate=True,
        )
    except Exception:
        pass


def post_json_with_retry(
    http_client: Any,
    url: str,
    payload: Any,
    *,
    api_key: str,
    max_retries: int = 4,
    base_backoff_sec: float = 0.5,
    timeout_sec: float = 30.0,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> Any:
    """POST JSON payload with ``X-API-Key`` and simple exponential backoff."""
    headers = {
        "Content-Type": "application/json",
        "X-API-Key": api_key,
    }
    last_exc: Exception | None = None

    for attempt in range(max_retries + 1):
        try:
            response = http_client.post(
                url,
                json=payload,
                headers=headers,
                timeout=timeout_sec,
            )
            if response.status_code in _RETRYABLE_STATUS_CODES and attempt < max_retries:
                sleep_fn(base_backoff_sec * (2**attempt))
                continue
            response.raise_for_status()
            return response.json()
        except (httpx.RequestError, httpx.HTTPStatusError) as exc:
            last_exc = exc
            if isinstance(exc, httpx.HTTPStatusError):
                status_code = exc.response.status_code
                if status_code not in _RETRYABLE_STATUS_CODES:
                    raise
            if attempt >= max_retries:
                break
            sleep_fn(base_backoff_sec * (2**attempt))

    assert last_exc is not None
    raise last_exc


def forward_alerts(
    http_client: Any,
    config: ConsumerConfig,
    alerts: list[dict[str, Any]],
    *,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> int:
    """Send alerts (and only alerts) to the backend in chunks <= 200."""
    if not alerts:
        return 0

    forwarded = 0
    url = f"{config.backend_url}/api/logs"
    for idx in range(0, len(alerts), MAX_BACKEND_ALERT_BATCH):
        chunk = alerts[idx : idx + MAX_BACKEND_ALERT_BATCH]
        post_json_with_retry(
            http_client,
            url,
            chunk,
            api_key=config.api_key,
            max_retries=config.max_retries,
            base_backoff_sec=config.base_backoff_sec,
            timeout_sec=config.http_timeout_sec,
            sleep_fn=sleep_fn,
        )
        forwarded += len(chunk)
    return forwarded


def _extract_hdfs_block_id(event: dict[str, Any]) -> str | None:
    ds = str(event.get("source_dataset") or "").lower()
    svc = str(event.get("service") or "").lower()
    if "hdfs" not in ds and "hdfs" not in svc:
        return None
    msg = str(event.get("message") or "")
    match = _HDFS_BLOCK_RE.search(msg)
    return match.group(1) if match else None


def _hdfs_result_to_alert(block_id: str, block_events: list[dict[str, Any]], result: dict[str, Any]) -> dict[str, Any]:
    last = block_events[-1]
    score = float(result.get("score", 0.0))
    threshold = float(result.get("threshold", 0.54))
    severity = "High" if score >= threshold * 1.15 else "Medium"
    return {
        "timestamp": str(last.get("timestamp") or datetime.now(timezone.utc).isoformat()),
        "node_id": str(last.get("node_id") or "hdfs-cluster"),
        "service": str(last.get("service") or "hdfs-datanode"),
        "trace_id": block_id,
        "event_template": f"HDFS block anomaly {block_id} ({len(block_events)} events)",
        "raw_message": str(last.get("message") or f"HDFS block {block_id} flagged"),
        "severity": severity,
        "category": "storage_io",
        "category_confidence": 0.85,
        "point_error": max(0.0, score),
        "seq_error": 0.0,
        "anomaly_score": max(0.0, score),
        "delta_t_sec": 0.0,
        "xai": {
            "method": "heuristic",
            "top_tokens": [{"token": block_id, "weight": 1.0}],
            "recommendation": f"Inspect HDFS block {block_id} replication health and datanode logs [v5.1 Path A iforest score={score:.4f} >= {threshold:.4f}].",
        },
        "analyst_verdict": None,
        "corrected_category": None,
    }


def process_batch(
    redis_client: Any,
    http_client: Any,
    config: ConsumerConfig,
    entries: list[tuple[str, dict[Any, Any]]],
    *,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> tuple[int, int]:
    """Process one Redis Stream batch: predict, optional HDFS block route, forward alerts, XACK."""
    message_ids: list[str] = []
    events: list[dict[str, Any]] = []
    hdfs_blocks: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for msg_id, fields in entries:
        message_ids.append(msg_id)
        decoded = decode_stream_entry(fields)
        if decoded is None:
            _send_to_dlq(redis_client, config, msg_id, "malformed_entry", fields)
            continue
        if config.enable_hdfs_blocks:
            blk_id = _extract_hdfs_block_id(decoded)
            if blk_id is not None:
                hdfs_blocks[blk_id].append(decoded)
                continue
        events.append(decoded)

    alerts: list[dict[str, Any]] = []
    if events:
        predict_url = f"{config.ml_service_url}/predict"
        result = post_json_with_retry(
            http_client,
            predict_url,
            events,
            api_key=config.api_key,
            max_retries=config.max_retries,
            base_backoff_sec=config.base_backoff_sec,
            timeout_sec=config.http_timeout_sec,
            sleep_fn=sleep_fn,
        )
        batch_alerts = result.get("alerts") if isinstance(result, dict) else []
        if isinstance(batch_alerts, list):
            alerts.extend(batch_alerts)

    if config.enable_hdfs_blocks and hdfs_blocks:
        block_url = f"{config.ml_service_url}/predict/hdfs-block"
        for blk_id, blk_events in hdfs_blocks.items():
            blk_res = post_json_with_retry(
                http_client,
                block_url,
                blk_events,
                api_key=config.api_key,
                max_retries=config.max_retries,
                base_backoff_sec=config.base_backoff_sec,
                timeout_sec=config.http_timeout_sec,
                sleep_fn=sleep_fn,
            )
            if isinstance(blk_res, dict) and blk_res.get("is_anomaly"):
                alerts.append(_hdfs_result_to_alert(blk_id, blk_events, blk_res))

    alerts_forwarded = 0
    if alerts:
        alerts_forwarded = forward_alerts(http_client, config, alerts, sleep_fn=sleep_fn)

    if message_ids:
        redis_client.xack(config.stream_key, config.group_name, *message_ids)

    total_processed = len(events) + sum(len(v) for v in hdfs_blocks.values())
    return total_processed, alerts_forwarded



def _reclaim_stuck_messages(redis_client: Any, config: ConsumerConfig) -> list[tuple[str, dict[Any, Any]]]:
    """Best-effort XAUTOCLAIM recovery for pending messages left by crashed workers."""
    if config.claim_idle_ms <= 0:
        return []
    xautoclaim = getattr(redis_client, "xautoclaim", None)
    if xautoclaim is None:
        return []
    try:
        res = xautoclaim(
            config.stream_key,
            config.group_name,
            config.consumer_name,
            min_idle_time=config.claim_idle_ms,
            start_id="0-0",
            count=config.batch_size,
        )
        # redis-py returns (next_start_id, messages[, deleted_ids])
        if isinstance(res, (tuple, list)) and len(res) >= 2 and isinstance(res[1], list):
            return res[1]
    except Exception:
        return []
    return []


def run_consumer(
    config: ConsumerConfig,
    *,
    redis_factory: Callable[[], Any] | None = None,
    http_client: Any | None = None,
    max_batches: int | None = None,
    stop_event: dict[str, bool] | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
    monotonic_fn: Callable[[], float] = time.monotonic,
) -> dict[str, int]:
    """Main consumer loop with automatic Redis reconnect, DLQ, and idle tail reporting."""
    make_redis = redis_factory or (lambda: redis.from_url(config.redis_url, decode_responses=True))
    owns_http = http_client is None
    client_http = http_client if http_client is not None else httpx.Client()
    state = stop_event if stop_event is not None else {"stop": False}

    redis_client: Any = None
    batches = 0
    last_reported_batches = 0
    total_events = 0
    total_alerts = 0
    start_time = monotonic_fn()

    def _print_stats(label: str = "") -> None:
        nonlocal last_reported_batches
        elapsed = max(monotonic_fn() - start_time, 1e-6)
        eps = total_events / elapsed
        prefix = f"[consumer]{label}"
        print(
            f"{prefix} batches={batches} events={total_events} "
            f"alerts={total_alerts} throughput={eps:.1f} ev/s"
        )
        last_reported_batches = batches

    try:
        while not state["stop"]:
            if max_batches is not None and batches >= max_batches:
                break

            if redis_client is None:
                try:
                    redis_client = make_redis()
                    ensure_consumer_group(redis_client, config.stream_key, config.group_name)
                except redis.RedisError as exc:
                    print(f"[consumer] Redis connect error: {exc}; retrying...", file=sys.stderr)
                    redis_client = None
                    sleep_fn(config.reconnect_backoff_sec)
                    continue

            try:
                response = redis_client.xreadgroup(
                    config.group_name,
                    config.consumer_name,
                    {config.stream_key: ">"},
                    count=config.batch_size,
                    block=config.block_ms,
                )
            except redis.RedisError as exc:
                print(f"[consumer] Redis read error: {exc}; reconnecting...", file=sys.stderr)
                redis_client = None
                sleep_fn(config.reconnect_backoff_sec)
                continue

            if not response:
                reclaimed = _reclaim_stuck_messages(redis_client, config)
                if reclaimed:
                    response = [(config.stream_key, reclaimed)]
                else:
                    if batches > last_reported_batches:
                        _print_stats(" (idle)")
                    continue

            for _stream_name, entries in response:
                if not entries:
                    continue
                processed, alerts = process_batch(
                    redis_client,
                    client_http,
                    config,
                    entries,
                    sleep_fn=sleep_fn,
                )
                batches += 1
                total_events += processed
                total_alerts += alerts

                if config.report_every > 0 and batches % config.report_every == 0:
                    _print_stats()

                if max_batches is not None and batches >= max_batches:
                    break
    finally:
        if owns_http:
            client_http.close()

    return {
        "batches": batches,
        "events": total_events,
        "alerts": total_alerts,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Consume LogSentinel events from Redis Streams and forward alerts only."
    )
    parser.add_argument("--group", default="logsentinel-ml", help="Redis consumer group name")
    parser.add_argument("--consumer", default=None, help="Redis consumer name")
    parser.add_argument("--batch-size", type=int, default=50, help="Events per XREADGROUP batch")
    parser.add_argument("--block-ms", type=int, default=2000, help="XREADGROUP block timeout (ms)")
    parser.add_argument(
        "--report-every",
        type=int,
        default=10,
        help="Print throughput/alert counters every N batches",
    )
    parser.add_argument(
        "--max-batches",
        type=int,
        default=None,
        help="Stop after processing N non-empty batches (default: run forever)",
    )
    parser.add_argument(
        "--enable-hdfs-blocks",
        action="store_true",
        help="Route HDFS blk_* events to POST /predict/hdfs-block (v5.1 Path A)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    load_env()
    args = build_parser().parse_args(argv)
    config = ConsumerConfig.from_env(
        group_name=args.group,
        consumer_name=args.consumer,
        batch_size=args.batch_size,
        block_ms=args.block_ms,
        report_every=args.report_every,
        enable_hdfs_blocks=True if args.enable_hdfs_blocks else None,
    )

    stop_state = {"stop": False}

    def _handle_signal(_signum: int, _frame: Any) -> None:
        stop_state["stop"] = True

    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)

    print(
        f"[consumer] Starting group='{config.group_name}' consumer='{config.consumer_name}' "
        f"stream='{config.stream_key}' dlq='{config.resolved_dlq_key}' "
        f"batch_size={config.batch_size} hdfs_blocks={config.enable_hdfs_blocks}"
    )
    stats = run_consumer(config, max_batches=args.max_batches, stop_event=stop_state)
    print(
        f"[consumer] Stopped: batches={stats['batches']} "
        f"events={stats['events']} alerts={stats['alerts']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
