#!/usr/bin/env python3
"""End-to-end smoke test for LogSentinel v2 (stdlib only).

Verifies:
1. GET ${BACKEND_URL}/health
2. GET ${ML_SERVICE_URL}/health
3. POST ${ML_SERVICE_URL}/predict with a small synthetic batch of LogEvents
   (authenticated via X-API-Key)
4. POST returned alerts (if any) to ${BACKEND_URL}/api/logs and verify
   GET ${BACKEND_URL}/api/logs returns them.

Zero third-party dependencies required.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any


def _load_dotenv_file(env_path: Path) -> None:
    """Populate os.environ from a simple KEY=VALUE .env file without overriding."""
    if not env_path.is_file():
        return
    for raw_line in env_path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        if not key or key in os.environ:
            continue
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {'"', "'"}:
            value = value[1:-1]
        os.environ[key] = value


def _http_json(
    method: str,
    url: str,
    *,
    payload: Any | None = None,
    headers: dict[str, str] | None = None,
    timeout: float = 15.0,
) -> tuple[int, Any, str]:
    """Perform an HTTP request and return (status_code, parsed_json_or_None, raw_text)."""
    req_headers = {"Accept": "application/json"}
    if headers:
        req_headers.update(headers)

    data: bytes | None = None
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        req_headers["Content-Type"] = "application/json"

    req = urllib.request.Request(url=url, data=data, headers=req_headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            try:
                parsed = json.loads(raw) if raw else None
            except json.JSONDecodeError:
                parsed = None
            return resp.status, parsed, raw
    except urllib.error.HTTPError as err:
        raw = err.read().decode("utf-8", errors="replace")
        try:
            parsed = json.loads(raw) if raw else None
        except json.JSONDecodeError:
            parsed = None
        return err.code, parsed, raw


def build_synthetic_events() -> list[dict[str, Any]]:
    """Build a small batch of synthetic LogEvents matching contracts/log_event.schema.json."""
    base = datetime.now(timezone.utc) - timedelta(seconds=10)
    trace_id = f"smoke-{int(base.timestamp())}"
    rows = [
        (0, "nova-compute", "INFO", "Instance spawned successfully for tenant demo."),
        (1, "nova-compute", "INFO", "VM status updated to ACTIVE."),
        (3, "keystone-auth", "WARN", "Invalid password attempt for user admin from 10.0.0.42."),
        (4, "keystone-auth", "ERROR", "Authentication failed repeatedly; account temporarily locked."),
        (5, "hdfs-datanode", "CRITICAL", "OutOfMemoryError: Java heap space exhausted during block replication."),
    ]
    events: list[dict[str, Any]] = []
    for offset_sec, service, level, message in rows:
        ts = (base + timedelta(seconds=offset_sec)).isoformat().replace("+00:00", "Z")
        events.append(
            {
                "timestamp": ts,
                "node_id": "smoke-test-node",
                "service": service,
                "trace_id": trace_id,
                "level": level,
                "message": message,
                "source_dataset": "smoke_test",
            }
        )
    return events


def _print_result(status_label: str, step: str, detail: str) -> None:
    print(f"[{status_label}] {step}: {detail}")


def _extract_logs_list(payload: Any) -> list[dict[str, Any]]:
    if isinstance(payload, list):
        return [item for item in payload if isinstance(item, dict)]
    if isinstance(payload, dict):
        for key in ("logs", "alerts", "data", "items"):
            candidate = payload.get(key)
            if isinstance(candidate, list):
                return [item for item in candidate if isinstance(item, dict)]
    return []


def check_health(name: str, base_url: str, timeout: float) -> bool:
    url = f"{base_url.rstrip('/')}/health"
    try:
        code, body, raw = _http_json("GET", url, timeout=timeout)
    except urllib.error.URLError as exc:
        _print_result(
            "FAIL",
            f"{name} health",
            f"Could not connect to {url} ({exc.reason}). Is the service running?",
        )
        return False

    if code == 200:
        summary = json.dumps(body) if body is not None else raw.strip()
        _print_result("PASS", f"{name} health", f"HTTP 200 from {url} -> {summary}")
        return True

    hint = ""
    if name == "Backend" and code == 503:
        hint = " Hint: check MONGO_URI connectivity and MongoDB Atlas IP allowlist."
    _print_result(
        "FAIL",
        f"{name} health",
        f"HTTP {code} from {url} -> {raw.strip()}.{hint}",
    )
    return False


def run_smoke_test(
    *,
    backend_url: str,
    ml_service_url: str,
    api_key: str,
    timeout: float,
) -> int:
    failures = 0

    backend_ok = check_health("Backend", backend_url, timeout)
    ml_ok = check_health("ML service", ml_service_url, timeout)
    if not backend_ok:
        failures += 1
    if not ml_ok:
        failures += 1

    if not api_key:
        _print_result(
            "FAIL",
            "API key check",
            "API_KEY is empty. Set API_KEY in .env or pass --api-key before calling protected routes.",
        )
        return 1

    # Step 3: POST /predict
    events = build_synthetic_events()
    predict_url = f"{ml_service_url.rstrip('/')}/predict"
    alerts: list[dict[str, Any]] = []
    if ml_ok:
        try:
            code, body, raw = _http_json(
                "POST",
                predict_url,
                payload=events,
                headers={"X-API-Key": api_key},
                timeout=timeout,
            )
            if code == 200 and isinstance(body, dict) and isinstance(body.get("alerts"), list):
                alerts = body["alerts"]
                processed = body.get("processed", len(events))
                _print_result(
                    "PASS",
                    "ML /predict",
                    f"HTTP 200 processed={processed}, alerts_returned={len(alerts)}.",
                )
            else:
                hint = (
                    " Hint: verify API_KEY matches the ML service .env."
                    if code == 401
                    else ""
                )
                _print_result(
                    "FAIL",
                    "ML /predict",
                    f"HTTP {code} from {predict_url} -> {raw.strip()}.{hint}",
                )
                failures += 1
        except urllib.error.URLError as exc:
            _print_result("FAIL", "ML /predict", f"Request failed for {predict_url}: {exc.reason}")
            failures += 1
    else:
        _print_result("SKIP", "ML /predict", "Skipped because ML service health check failed.")

    # Step 4: POST alerts to backend (if any) and verify GET /api/logs
    logs_url = f"{backend_url.rstrip('/')}/api/logs"
    if not backend_ok:
        _print_result("SKIP", "Backend /api/logs", "Skipped because backend health check failed.")
        return 1

    inserted_trace_ids: set[str] = set()
    if alerts:
        try:
            code, body, raw = _http_json(
                "POST",
                logs_url,
                payload=alerts,
                headers={"X-API-Key": api_key},
                timeout=timeout,
            )
            if code in {200, 201}:
                inserted_count = body.get("inserted", len(alerts)) if isinstance(body, dict) else len(alerts)
                for alert in alerts:
                    if isinstance(alert, dict) and alert.get("trace_id"):
                        inserted_trace_ids.add(str(alert["trace_id"]))
                _print_result(
                    "PASS",
                    "Backend POST /api/logs",
                    f"HTTP {code} inserted={inserted_count} alert(s).",
                )
            else:
                hint = (
                    " Hint: verify API_KEY matches the backend .env."
                    if code == 401
                    else " Hint: verify ML alert payload conforms to contracts/alert.schema.json."
                )
                _print_result(
                    "FAIL",
                    "Backend POST /api/logs",
                    f"HTTP {code} from {logs_url} -> {raw.strip()}.{hint}",
                )
                failures += 1
        except urllib.error.URLError as exc:
            _print_result(
                "FAIL",
                "Backend POST /api/logs",
                f"Request failed for {logs_url}: {exc.reason}",
            )
            failures += 1
    else:
        _print_result(
            "SKIP",
            "Backend POST /api/logs",
            "No alerts returned by /predict (normal logs are not stored in MongoDB).",
        )

    # Verify GET /api/logs
    query = urllib.parse.urlencode({"limit": 50})
    get_url = f"{logs_url}?{query}"
    try:
        code, body, raw = _http_json("GET", get_url, timeout=timeout)
        if code != 200:
            _print_result(
                "FAIL",
                "Backend GET /api/logs",
                f"HTTP {code} from {get_url} -> {raw.strip()}.",
            )
            failures += 1
        else:
            fetched = _extract_logs_list(body)
            if inserted_trace_ids:
                fetched_traces = {str(item.get("trace_id")) for item in fetched if item.get("trace_id")}
                if inserted_trace_ids.issubset(fetched_traces):
                    _print_result(
                        "PASS",
                        "Backend GET /api/logs",
                        f"HTTP 200 fetched={len(fetched)} log(s); posted alert(s) verified.",
                    )
                else:
                    _print_result(
                        "FAIL",
                        "Backend GET /api/logs",
                        f"HTTP 200 fetched={len(fetched)} log(s), but expected trace_id(s) "
                        f"{sorted(inserted_trace_ids)} were not found.",
                    )
                    failures += 1
            else:
                _print_result(
                    "PASS",
                    "Backend GET /api/logs",
                    f"HTTP 200 reachable; fetched={len(fetched)} existing alert(s).",
                )
    except urllib.error.URLError as exc:
        _print_result("FAIL", "Backend GET /api/logs", f"Request failed for {get_url}: {exc.reason}")
        failures += 1

    if failures:
        print(f"\nSmoke test FAILED with {failures} error(s).")
        return 1
    print("\nSmoke test PASSED.")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run an end-to-end LogSentinel v2 smoke test (stdlib only)."
    )
    parser.add_argument(
        "--backend-url",
        default=None,
        help="Backend base URL (defaults to BACKEND_URL env var or http://localhost:5000).",
    )
    parser.add_argument(
        "--ml-service-url",
        default=None,
        help="ML service base URL (defaults to ML_SERVICE_URL env var or http://localhost:8000).",
    )
    parser.add_argument(
        "--api-key",
        default=None,
        help="Shared X-API-Key header value (defaults to API_KEY env var).",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=15.0,
        help="Per-request HTTP timeout in seconds (default: 15.0).",
    )
    parser.add_argument(
        "--env-file",
        type=Path,
        default=Path(__file__).resolve().parent.parent / ".env",
        help="Optional path to .env file for default URLs/API_KEY.",
    )
    parser.add_argument(
        "--skip-env-file",
        action="store_true",
        help="Do not read defaults from .env.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if not args.skip_env_file:
        _load_dotenv_file(args.env_file)

    backend_url = args.backend_url or os.getenv("BACKEND_URL", "http://localhost:5000")
    ml_service_url = args.ml_service_url or os.getenv("ML_SERVICE_URL", "http://localhost:8000")
    api_key = args.api_key if args.api_key is not None else os.getenv("API_KEY", "")

    return run_smoke_test(
        backend_url=backend_url,
        ml_service_url=ml_service_url,
        api_key=api_key,
        timeout=args.timeout,
    )


if __name__ == "__main__":
    raise SystemExit(main())
