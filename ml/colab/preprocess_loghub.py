"""Preprocess raw Loghub logs into CSVs for LogSentinel Colab training.

Reads extracted Loghub Zenodo (Record 3227177) files from ``--raw-dir`` and
writes streaming CSVs into ``--output-dir`` matching the schema expected by
``ml/colab/train_and_benchmark.ipynb``:

    timestamp,service,level,message,label,block_id

Self-contained (Python stdlib only) so it runs in Google Colab without extra
packages. Regexes and level normalization mirror ``ingestion/replay_loghub.py``.
"""

from __future__ import annotations

import argparse
import csv
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

OUTPUT_COLUMNS = ("timestamp", "service", "level", "message", "label", "block_id")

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
_OPENSTACK_INSTANCE_ID_RE = re.compile(
    r"\b([0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12})\b"
)

_HDFS_RAW_RE = re.compile(
    r"^(?P<date>\d{6})\s+"
    r"(?P<time>\d{6})\s+"
    r"(?P<pid>\d+)\s+"
    r"(?P<level>[A-Za-z]+)\s+"
    r"(?P<component>[^:\s]+):\s*"
    r"(?P<message>.+)$"
)
_HDFS_BLK_RE = re.compile(r"\b(blk_-?\d+)\b")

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


def _parse_iso_utc(date_str: str, time_str: str) -> str | None:
    try:
        return _to_iso_utc(datetime.fromisoformat(f"{date_str}T{time_str}"))
    except ValueError:
        return None


def _parse_hdfs_datetime(date_str: str, time_str: str) -> str | None:
    try:
        dt = datetime.strptime(f"{date_str}{time_str}", "%y%m%d%H%M%S")
        return _to_iso_utc(dt)
    except ValueError:
        return None


def _parse_bgl_datetime(time_str: str, epoch_str: str | None = None) -> str | None:
    if time_str:
        parts = time_str.strip().split(".")
        if len(parts) >= 6:
            try:
                base = "-".join(parts[:3]) + " " + ":".join(parts[3:6])
                dt = datetime.strptime(base, "%Y-%m-%d %H:%M:%S")
                if len(parts) > 6 and parts[6].isdigit():
                    dt = dt.replace(microsecond=int(parts[6][:6].ljust(6, "0")))
                return _to_iso_utc(dt)
            except ValueError:
                pass
    if epoch_str and epoch_str.isdigit():
        return _to_iso_utc(datetime.fromtimestamp(int(epoch_str), tz=timezone.utc))
    return None


def load_openstack_abnormal_ids(labels_path: Path) -> set[str]:
    """Extract abnormal VM/instance UUIDs from OpenStack ``anomaly_labels.txt``."""
    if not labels_path.exists():
        return set()
    text = labels_path.read_text(encoding="utf-8", errors="replace")
    return {m.lower() for m in _OPENSTACK_INSTANCE_ID_RE.findall(text)}


def load_hdfs_anomaly_labels(labels_csv: Path) -> dict[str, int]:
    """Load HDFS_v1 ``anomaly_label.csv`` into ``{block_id: 0|1}``."""
    labels: dict[str, int] = {}
    with labels_csv.open("r", encoding="utf-8", errors="replace", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            block_id = (row.get("BlockId") or row.get("block_id") or "").strip()
            raw_label = (row.get("Label") or row.get("label") or "").strip().lower()
            if not block_id:
                continue
            labels[block_id] = 1 if raw_label in {"anomaly", "abnormal", "1"} else 0
    return labels


def _write_csv_atomic(output_path: Path, rows: Iterable[tuple[str, str, str, str, int, str]]) -> tuple[int, int]:
    """Stream rows to a temp file and atomically replace ``output_path``."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_suffix(output_path.suffix + ".tmp")
    total = 0
    anomalies = 0
    try:
        with tmp_path.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.writer(fh)
            writer.writerow(OUTPUT_COLUMNS)
            for row in rows:
                writer.writerow(row)
                total += 1
                if row[4] == 1:
                    anomalies += 1
        os.replace(tmp_path, output_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
    return total, anomalies


def preprocess_openstack(
    openstack_dir: Path,
    output_path: Path,
    *,
    max_rows: int | None = None,
) -> dict[str, int]:
    """Convert raw OpenStack logs into ``openstack_preprocessed.csv``."""
    normal_files = [
        p for p in (openstack_dir / "openstack_normal1.log", openstack_dir / "openstack_normal2.log") if p.exists()
    ]
    abnormal_file = openstack_dir / "openstack_abnormal.log"
    if not normal_files and not abnormal_file.exists():
        raise FileNotFoundError(f"No OpenStack .log files found in {openstack_dir}")

    abnormal_ids = load_openstack_abnormal_ids(openstack_dir / "anomaly_labels.txt")
    use_id_matching = len(abnormal_ids) > 0
    stats = {"rows": 0, "anomalies": 0, "skipped": 0, "matched_ids": 0}

    def iter_rows() -> Iterable[tuple[str, str, str, str, int, str]]:
        emitted = 0
        sources: list[tuple[Path, bool]] = [(p, False) for p in normal_files]
        if abnormal_file.exists():
            sources.append((abnormal_file, True))

        for log_path, is_abnormal_file in sources:
            with log_path.open("r", encoding="utf-8", errors="replace") as fh:
                for line in fh:
                    if max_rows is not None and emitted >= max_rows:
                        return
                    raw = line.strip()
                    if not raw:
                        continue
                    match = _OPENSTACK_RAW_RE.match(raw)
                    if not match:
                        stats["skipped"] += 1
                        continue
                    ts = _parse_iso_utc(match.group("date"), match.group("time"))
                    if ts is None:
                        stats["skipped"] += 1
                        continue
                    msg = match.group("message").strip()
                    if not msg:
                        stats["skipped"] += 1
                        continue
                    label = 0
                    if is_abnormal_file:
                        if use_id_matching:
                            bracket = (match.group("bracket") or "").lower()
                            haystack = f"{bracket} {msg.lower()}"
                            if any(aid in haystack for aid in abnormal_ids):
                                label = 1
                                stats["matched_ids"] += 1
                        else:
                            label = 1
                    emitted += 1
                    yield (ts, match.group("component").strip(), normalize_level(match.group("level")), msg, label, "")

    total, anomalies = _write_csv_atomic(output_path, iter_rows())
    stats["rows"] = total
    stats["anomalies"] = anomalies
    return stats


def preprocess_hdfs(
    hdfs_dir: Path,
    output_path: Path,
    *,
    max_rows: int | None = None,
) -> dict[str, int]:
    """Stream raw HDFS_v1 ``HDFS.log`` joined with ``anomaly_label.csv``."""
    log_path = hdfs_dir / "HDFS.log"
    labels_csv = hdfs_dir / "anomaly_label.csv"
    if not log_path.exists():
        raise FileNotFoundError(f"HDFS.log not found at {log_path}")
    if not labels_csv.exists():
        raise FileNotFoundError(f"anomaly_label.csv not found at {labels_csv}")

    label_map = load_hdfs_anomaly_labels(labels_csv)
    stats = {"rows": 0, "anomalies": 0, "skipped": 0, "unlabeled_blocks": 0}

    def iter_rows() -> Iterable[tuple[str, str, str, str, int, str]]:
        emitted = 0
        with log_path.open("r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                if max_rows is not None and emitted >= max_rows:
                    return
                raw = line.strip()
                if not raw:
                    continue
                match = _HDFS_RAW_RE.match(raw)
                if not match:
                    stats["skipped"] += 1
                    continue
                ts = _parse_hdfs_datetime(match.group("date"), match.group("time"))
                if ts is None:
                    stats["skipped"] += 1
                    continue
                msg = match.group("message").strip()
                if not msg:
                    stats["skipped"] += 1
                    continue
                blk_match = _HDFS_BLK_RE.search(msg)
                block_id = blk_match.group(1) if blk_match else ""
                if block_id and block_id in label_map:
                    label = label_map[block_id]
                else:
                    label = 0
                    stats["unlabeled_blocks"] += 1
                emitted += 1
                yield (
                    ts,
                    match.group("component").strip(),
                    normalize_level(match.group("level")),
                    msg,
                    label,
                    block_id,
                )

    total, anomalies = _write_csv_atomic(output_path, iter_rows())
    stats["rows"] = total
    stats["anomalies"] = anomalies
    return stats


def preprocess_bgl(
    bgl_dir: Path,
    output_path: Path,
    *,
    max_rows: int | None = None,
) -> dict[str, int]:
    """Stream raw BGL ``BGL.log`` into ``bgl_preprocessed.csv``."""
    log_path = bgl_dir / "BGL.log"
    if not log_path.exists():
        raise FileNotFoundError(f"BGL.log not found at {log_path}")

    stats = {"rows": 0, "anomalies": 0, "skipped": 0}

    def iter_rows() -> Iterable[tuple[str, str, str, str, int, str]]:
        emitted = 0
        with log_path.open("r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                if max_rows is not None and emitted >= max_rows:
                    return
                raw = line.strip()
                if not raw:
                    continue
                match = _BGL_RAW_RE.match(raw)
                if not match:
                    stats["skipped"] += 1
                    continue
                ts = _parse_bgl_datetime(match.group("time"), match.group("epoch"))
                if ts is None:
                    stats["skipped"] += 1
                    continue
                msg = match.group("message").strip()
                if not msg:
                    stats["skipped"] += 1
                    continue
                label = 0 if match.group("label") == "-" else 1
                emitted += 1
                yield (ts, match.group("component").strip(), normalize_level(match.group("level")), msg, label, "")

    total, anomalies = _write_csv_atomic(output_path, iter_rows())
    stats["rows"] = total
    stats["anomalies"] = anomalies
    return stats


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Convert extracted raw Loghub logs into preprocessed CSVs for Colab training."
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=Path("/content/data"),
        help="Root directory containing OpenStack/, HDFS_v1/, and/or BGL/ (default: /content/data)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("/content/processed_data"),
        help="Output directory for *_preprocessed.csv files (default: /content/processed_data)",
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=("openstack", "hdfs_v1", "bgl"),
        default=["openstack", "hdfs_v1"],
        help="Datasets to preprocess (default: openstack hdfs_v1)",
    )
    parser.add_argument(
        "--max-rows",
        type=int,
        default=None,
        help="Optional per-dataset row cap for quick smoke runs (default: unlimited)",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Regenerate CSVs even if the target output file already exists",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    handlers = {
        "openstack": (args.raw_dir / "OpenStack", args.output_dir / "openstack_preprocessed.csv", preprocess_openstack),
        "hdfs_v1": (args.raw_dir / "HDFS_v1", args.output_dir / "hdfs_v1_preprocessed.csv", preprocess_hdfs),
        "bgl": (args.raw_dir / "BGL", args.output_dir / "bgl_preprocessed.csv", preprocess_bgl),
    }

    processed_any = False
    for name in args.datasets:
        in_dir, out_path, fn = handlers[name]
        if out_path.exists() and not args.overwrite:
            print(f"[skip] {name}: {out_path} already exists (use --overwrite to regenerate)")
            processed_any = True
            continue
        if not in_dir.exists():
            print(f"[skip] {name}: raw directory not found at {in_dir}")
            continue
        print(f"[run]  {name}: {in_dir} -> {out_path}")
        stats = fn(in_dir, out_path, max_rows=args.max_rows)
        rate = (stats["anomalies"] / stats["rows"] * 100.0) if stats["rows"] else 0.0
        print(
            f"[done] {name}: {stats['rows']:,} rows, {stats['anomalies']:,} anomalies ({rate:.3f}%), "
            f"{stats['skipped']:,} skipped"
        )
        processed_any = True

    if not processed_any:
        print(f"Error: no datasets found under {args.raw_dir}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
