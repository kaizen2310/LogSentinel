"""Lightweight Loghub replay producer for LogSentinel v2.

Reads local Loghub CSV or raw ``.log`` files (OpenStack, HDFS, BGL, or plain),
normalizes each record to ``contracts/log_event.schema.json``, and publishes
events to a Redis Stream in pipelined batches to stay within Upstash Redis
free-tier command limits.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

import redis
from dotenv import load_dotenv

VALID_LEVELS = frozenset({"DEBUG", "INFO", "WARN", "ERROR", "CRITICAL", "UNKNOWN"})

_LEVEL_MAP = {
    "TRACE": "DEBUG",
    "DEBUG": "DEBUG",
    "INFO": "INFO",
    "NOTICE": "INFO",
    "WARN": "WARN",
    "WARNING": "WARN",
    "ERROR": "ERROR",
    "ERR": "ERROR",
    "SEVERE": "ERROR",
    "CRITICAL": "CRITICAL",
    "CRIT": "CRITICAL",
    "FATAL": "CRITICAL",
    "ALERT": "CRITICAL",
    "EMERG": "CRITICAL",
    "EMERGENCY": "CRITICAL",
}

_OPENSTACK_RAW_RE = re.compile(
    r"^(?P<log_file>\S+)\s+"
    r"(?P<date>\d{4}-\d{2}-\d{2})\s+"
    r"(?P<time>\d{2}:\d{2}:\d{2}(?:\.\d+)?)\s+"
    r"(?P<pid>\d+)\s+"
    r"(?P<level>[A-Za-z]+)\s+"
    r"(?P<component>\S+)\s+"
    r"(?:\[(?P<bracket>[^\]]*)\]\s+)?"
    r"(?P<message>.+)$"
)
_OPENSTACK_REQ_RE = re.compile(r"\b(req-[0-9a-fA-F-]+)\b")
_OPENSTACK_NODE_RE = re.compile(r"([a-zA-Z0-9_-]+)\.log")

_HDFS_RAW_RE = re.compile(
    r"^(?P<date>\d{6})\s+"
    r"(?P<time>\d{6})\s+"
    r"(?P<pid>\d+)\s+"
    r"(?P<level>[A-Za-z]+)\s+"
    r"(?P<component>[^:\s]+):\s*"
    r"(?P<message>.+)$"
)
_HDFS_BLK_RE = re.compile(r"\b(blk_-?\d+)\b")
_HDFS_IP_RE = re.compile(r"\b(\d{1,3}(?:\.\d{1,3}){3})\b")

_BGL_RAW_RE = re.compile(
    r"^(?P<label>\S+)\s+"
    r"(?P<epoch>\d+)\s+"
    r"(?P<date>\d{4}\.\d{2}\.\d{2})\s+"
    r"(?P<node>\S+)\s+"
    r"(?P<time>\d{4}-\d{2}-\d{2}-\d{2}\.\d{2}\.\d{2}(?:\.\d+)?)\s+"
    r"(?P<node_repeat>\S+)\s+"
    r"(?P<type>\S+)\s+"
    r"(?P<component>\S+)\s+"
    r"(?P<level>[A-Za-z]+)\s+"
    r"(?P<message>.+)$"
)

_PLAIN_ISO_RE = re.compile(
    r"^(?P<ts>\d{4}-\d{2}-\d{2}[T\s]\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:?\d{2})?)\s+"
    r"(?P<rest>.+)$"
)
_PLAIN_LEVEL_RE = re.compile(r"\b(TRACE|DEBUG|INFO|NOTICE|WARN|WARNING|ERROR|ERR|CRITICAL|FATAL)\b", re.IGNORECASE)


def load_env() -> None:
    """Load environment variables from CWD or repository root ``.env``."""
    load_dotenv()
    root_env = Path(__file__).resolve().parent.parent / ".env"
    if root_env.exists():
        load_dotenv(root_env, override=False)


def normalize_level(raw: str | None) -> str:
    if not raw:
        return "UNKNOWN"
    return _LEVEL_MAP.get(raw.strip().upper(), "UNKNOWN")


def _to_iso_utc(dt: datetime) -> str:
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    else:
        dt = dt.astimezone(timezone.utc)
    return dt.isoformat().replace("+00:00", "Z")


def _parse_iso_or_now(raw: str | None) -> str:
    if raw:
        text = raw.strip().replace("Z", "+00:00")
        try:
            return _to_iso_utc(datetime.fromisoformat(text))
        except ValueError:
            pass
    return _to_iso_utc(datetime.now(timezone.utc))


def _parse_hdfs_datetime(date_str: str, time_str: str) -> str:
    try:
        dt = datetime.strptime(f"{date_str}{time_str}", "%y%m%d%H%M%S")
        return _to_iso_utc(dt)
    except ValueError:
        return _to_iso_utc(datetime.now(timezone.utc))


def _parse_bgl_datetime(time_str: str, epoch_str: str | None = None) -> str:
    if time_str:
        parts = time_str.strip().split(".")
        if len(parts) >= 6:
            try:
                base = "-".join(parts[:3]) + " " + ":".join(parts[3:6])
                dt = datetime.strptime(base, "%Y-%m-%d %H:%M:%S")
                if len(parts) > 6 and parts[6].isdigit():
                    micro = int(parts[6][:6].ljust(6, "0"))
                    dt = dt.replace(microsecond=micro)
                return _to_iso_utc(dt)
            except ValueError:
                pass
    if epoch_str and epoch_str.isdigit():
        return _to_iso_utc(datetime.fromtimestamp(int(epoch_str), tz=timezone.utc))
    return _to_iso_utc(datetime.now(timezone.utc))


def _make_event(
    *,
    timestamp: str,
    node_id: str,
    service: str,
    level: str,
    message: str,
    trace_id: str | None = None,
    source_dataset: str | None = None,
) -> dict[str, Any]:
    clean_message = message.strip()
    if not clean_message:
        raise ValueError("Log message must be non-empty")
    return {
        "timestamp": timestamp,
        "node_id": (node_id or "unknown-node").strip() or "unknown-node",
        "service": (service or "unknown-service").strip() or "unknown-service",
        "trace_id": trace_id.strip() if trace_id and trace_id.strip() else None,
        "level": normalize_level(level),
        "message": clean_message,
        "source_dataset": source_dataset,
    }


def detect_dataset_format(file_path: Path, sample_header: str = "") -> str:
    """Detect dataset format from filename or first line/header."""
    name = file_path.name.lower()
    if "openstack" in name:
        return "openstack"
    if "hdfs" in name:
        return "hdfs"
    if "bgl" in name:
        return "bgl"

    header = sample_header.lower()
    if "logrecord" in header and "component" in header:
        return "openstack"
    if "noderepeat" in header and "label" in header:
        return "bgl"
    if "pid" in header and "component" in header and "content" in header:
        return "hdfs"
    return "plain"


def normalize_csv_row(row: dict[str, str], fmt: str) -> dict[str, Any] | None:
    """Normalize a single Loghub structured CSV row to a LogEvent dict."""
    content = (row.get("Content") or row.get("content") or row.get("message") or "").strip()
    if not content:
        return None

    if fmt == "openstack":
        date_val = (row.get("Date") or "").strip()
        time_val = (row.get("Time") or "").strip()
        timestamp = _parse_iso_or_now(f"{date_val}T{time_val}" if date_val and time_val else None)
        log_record = (row.get("Logrecord") or "").strip()
        node_match = _OPENSTACK_NODE_RE.search(log_record)
        node_id = node_match.group(1) if node_match else (row.get("ADDR") or "openstack-node")
        component = (row.get("Component") or "openstack").strip()
        req_match = _OPENSTACK_REQ_RE.search(content) or _OPENSTACK_REQ_RE.search(
            row.get("ADDR") or ""
        )
        return _make_event(
            timestamp=timestamp,
            node_id=node_id,
            service=component,
            level=row.get("Level") or "UNKNOWN",
            message=content,
            trace_id=req_match.group(1) if req_match else None,
            source_dataset="openstack",
        )

    if fmt == "hdfs":
        date_val = (row.get("Date") or "").strip()
        time_val = (row.get("Time") or "").strip()
        timestamp = _parse_hdfs_datetime(date_val, time_val) if date_val and time_val else _parse_iso_or_now(None)
        ip_match = _HDFS_IP_RE.search(content)
        blk_match = _HDFS_BLK_RE.search(content)
        return _make_event(
            timestamp=timestamp,
            node_id=ip_match.group(1) if ip_match else "hdfs-node",
            service=(row.get("Component") or "hdfs").strip(),
            level=row.get("Level") or "UNKNOWN",
            message=content,
            trace_id=blk_match.group(1) if blk_match else None,
            source_dataset="hdfs",
        )

    if fmt == "bgl":
        timestamp = _parse_bgl_datetime(row.get("Time") or "", row.get("Timestamp"))
        node_id = (row.get("Node") or row.get("NodeRepeat") or "bgl-node").strip()
        component = (row.get("Component") or "KERNEL").strip()
        return _make_event(
            timestamp=timestamp,
            node_id=node_id,
            service=component,
            level=row.get("Level") or "UNKNOWN",
            message=content,
            trace_id=None,
            source_dataset="bgl",
        )

    return _make_event(
        timestamp=_parse_iso_or_now(row.get("timestamp") or row.get("Timestamp")),
        node_id=row.get("node_id") or row.get("Node") or "local-node",
        service=row.get("service") or row.get("Component") or "application",
        level=row.get("level") or row.get("Level") or "UNKNOWN",
        message=content,
        trace_id=row.get("trace_id") or None,
        source_dataset="plain",
    )


def normalize_log_line(line: str, fmt: str = "plain") -> dict[str, Any] | None:
    """Normalize a single raw log line (OpenStack, HDFS, BGL, or plain)."""
    raw = line.strip()
    if not raw:
        return None

    if fmt in {"openstack", "auto"}:
        match = _OPENSTACK_RAW_RE.match(raw)
        if match:
            node_match = _OPENSTACK_NODE_RE.search(match.group("log_file"))
            node_id = node_match.group(1) if node_match else "openstack-node"
            bracket = match.group("bracket") or ""
            req_match = _OPENSTACK_REQ_RE.search(bracket) or _OPENSTACK_REQ_RE.search(
                match.group("message")
            )
            return _make_event(
                timestamp=_parse_iso_or_now(f"{match.group('date')}T{match.group('time')}"),
                node_id=node_id,
                service=match.group("component"),
                level=match.group("level"),
                message=match.group("message"),
                trace_id=req_match.group(1) if req_match else None,
                source_dataset="openstack",
            )

    if fmt in {"hdfs", "auto"}:
        match = _HDFS_RAW_RE.match(raw)
        if match:
            msg = match.group("message")
            ip_match = _HDFS_IP_RE.search(msg)
            blk_match = _HDFS_BLK_RE.search(msg)
            return _make_event(
                timestamp=_parse_hdfs_datetime(match.group("date"), match.group("time")),
                node_id=ip_match.group(1) if ip_match else "hdfs-node",
                service=match.group("component"),
                level=match.group("level"),
                message=msg,
                trace_id=blk_match.group(1) if blk_match else None,
                source_dataset="hdfs",
            )

    if fmt in {"bgl", "auto"}:
        match = _BGL_RAW_RE.match(raw)
        if match:
            return _make_event(
                timestamp=_parse_bgl_datetime(match.group("time"), match.group("epoch")),
                node_id=match.group("node"),
                service=match.group("component"),
                level=match.group("level"),
                message=match.group("message"),
                trace_id=None,
                source_dataset="bgl",
            )

    # Plain log fallback
    iso_match = _PLAIN_ISO_RE.match(raw)
    if iso_match:
        timestamp = _parse_iso_or_now(iso_match.group("ts"))
        rest = iso_match.group("rest")
    else:
        timestamp = _parse_iso_or_now(None)
        rest = raw

    level_match = _PLAIN_LEVEL_RE.search(rest)
    level = level_match.group(1) if level_match else "UNKNOWN"

    return _make_event(
        timestamp=timestamp,
        node_id="local-node",
        service="application",
        level=level,
        message=raw,
        trace_id=None,
        source_dataset="plain" if fmt == "auto" else fmt,
    )


def iter_log_events(
    file_path: Path,
    fmt: str = "auto",
    max_lines: int | None = None,
) -> Iterator[dict[str, Any]]:
    """Yield normalized LogEvent dicts from a local CSV or raw log file."""
    is_csv = file_path.suffix.lower() == ".csv"
    emitted = 0

    with file_path.open("r", encoding="utf-8", errors="replace", newline="") as fh:
        if is_csv:
            first_line = fh.readline()
            if not first_line:
                return
            resolved_fmt = detect_dataset_format(file_path, first_line) if fmt == "auto" else fmt
            fh.seek(0)
            reader = csv.DictReader(fh)
            for row in reader:
                if max_lines is not None and emitted >= max_lines:
                    break
                event = normalize_csv_row(row, resolved_fmt)
                if event is not None:
                    emitted += 1
                    yield event
        else:
            first_line = fh.readline()
            if not first_line:
                return
            if fmt == "auto":
                detected = detect_dataset_format(file_path, first_line)
                resolved_fmt = detected if detected != "plain" else "auto"
            else:
                resolved_fmt = fmt
            fh.seek(0)
            for line in fh:
                if max_lines is not None and emitted >= max_lines:
                    break
                event = normalize_log_line(line, resolved_fmt)
                if event is not None:
                    emitted += 1
                    yield event


def publish_events(
    client: Any,
    stream_key: str,
    events: Iterator[dict[str, Any]],
    *,
    batch_size: int = 50,
    rate_limit: float | None = None,
    sleep_fn: Any = time.sleep,
    monotonic_fn: Any = time.monotonic,
) -> int:
    """Publish normalized events to Redis Streams using pipelined batches."""
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1")
    if rate_limit is not None and rate_limit <= 0:
        raise ValueError("rate_limit must be > 0")

    published = 0
    batch: list[dict[str, Any]] = []
    start_time = monotonic_fn()

    def flush(items: list[dict[str, Any]]) -> None:
        nonlocal published
        pipe = client.pipeline(transaction=False)
        for item in items:
            pipe.xadd(stream_key, {"payload": json.dumps(item)})
        pipe.execute()
        published += len(items)
        if rate_limit is not None:
            expected_elapsed = published / rate_limit
            actual_elapsed = monotonic_fn() - start_time
            if expected_elapsed > actual_elapsed:
                sleep_fn(expected_elapsed - actual_elapsed)

    for event in events:
        batch.append(event)
        if len(batch) >= batch_size:
            flush(batch)
            batch = []

    if batch:
        flush(batch)

    return published


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Replay a local Loghub CSV/log file into a Redis Stream using pipelined batches."
    )
    parser.add_argument("input_file", type=Path, help="Path to local Loghub CSV or .log file")
    parser.add_argument(
        "--format",
        dest="fmt",
        choices=("auto", "openstack", "hdfs", "bgl", "plain"),
        default="auto",
        help="Input log format (default: auto)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=50,
        help="Number of events per pipelined Redis batch (default: 50)",
    )
    parser.add_argument(
        "--max-lines",
        type=int,
        default=None,
        help="Maximum number of valid log events to emit (default: unlimited)",
    )
    parser.add_argument(
        "--rate-limit",
        type=float,
        default=None,
        help="Maximum publish rate in events per second (default: unlimited)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Normalize and print event count without connecting to Redis",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    load_env()
    args = build_parser().parse_args(argv)

    if not args.input_file.exists():
        print(f"Error: input file not found: {args.input_file}", file=sys.stderr)
        return 1

    events = iter_log_events(args.input_file, fmt=args.fmt, max_lines=args.max_lines)

    if args.dry_run:
        count = sum(1 for _ in events)
        print(f"[dry-run] Normalized {count} events from {args.input_file}")
        return 0

    redis_url = os.getenv("REDIS_URL")
    stream_key = os.getenv("REDIS_STREAM_KEY", "logsentinel:events")
    if not redis_url:
        print("Error: REDIS_URL environment variable is required.", file=sys.stderr)
        return 1

    client = redis.from_url(redis_url, decode_responses=True)
    published = publish_events(
        client,
        stream_key,
        events,
        batch_size=args.batch_size,
        rate_limit=args.rate_limit,
    )
    print(f"Published {published} events to '{stream_key}' (batch_size={args.batch_size})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
