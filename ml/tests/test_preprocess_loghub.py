from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

ML_DIR = Path(__file__).resolve().parent.parent
COLAB_DIR = ML_DIR / "colab"

if str(COLAB_DIR) not in sys.path:
    sys.path.insert(0, str(COLAB_DIR))

import preprocess_loghub  # noqa: E402

EXPECTED_COLUMNS = ["timestamp", "service", "level", "message", "label", "block_id"]


def _read_rows(csv_path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        return list(reader.fieldnames or []), list(reader)


def test_preprocess_openstack_with_and_without_anomaly_ids(tmp_path: Path) -> None:
    raw_dir = tmp_path / "OpenStack"
    raw_dir.mkdir()
    (raw_dir / "openstack_normal1.log").write_text(
        "nova-compute.log.1 2017-05-16 00:00:00.008 2931 INFO nova.compute.manager "
        "[req-11111111-1111-1111-1111-111111111111] Instance started\n",
        encoding="utf-8",
    )
    (raw_dir / "openstack_normal2.log").write_text(
        "nova-api.log.1 2017-05-16 00:00:01.000 2932 INFO nova.osapi_compute.wsgi.server "
        "GET /v2/servers 200 OK\n",
        encoding="utf-8",
    )
    abnormal_uuid = "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"
    (raw_dir / "openstack_abnormal.log").write_text(
        f"nova-compute.log.1 2017-05-16 00:00:02.000 2931 ERROR nova.compute.manager "
        f"[req-22222222-2222-2222-2222-222222222222] [instance: {abnormal_uuid}] Crash\n"
        "nova-compute.log.1 2017-05-16 00:00:03.000 2931 INFO nova.compute.manager "
        "[req-33333333-3333-3333-3333-333333333333] Heartbeat ok\n",
        encoding="utf-8",
    )
    (raw_dir / "anomaly_labels.txt").write_text(f"instance={abnormal_uuid}\n", encoding="utf-8")

    out_csv = tmp_path / "openstack_preprocessed.csv"
    stats = preprocess_loghub.preprocess_openstack(raw_dir, out_csv)
    header, rows = _read_rows(out_csv)

    assert header == EXPECTED_COLUMNS
    assert stats["rows"] == 4
    assert stats["anomalies"] == 1
    assert stats["matched_ids"] == 1
    assert [int(r["label"]) for r in rows] == [0, 0, 1, 0]
    assert all(r["block_id"] == "" for r in rows)
    assert rows[2]["level"] == "ERROR"
    assert rows[2]["timestamp"].endswith("Z")

    # Fallback when anomaly_labels.txt is absent: entire abnormal file labeled 1.
    (raw_dir / "anomaly_labels.txt").unlink()
    out_csv_fallback = tmp_path / "openstack_fallback.csv"
    stats_fb = preprocess_loghub.preprocess_openstack(raw_dir, out_csv_fallback)
    _, rows_fb = _read_rows(out_csv_fallback)
    assert stats_fb["anomalies"] == 2
    assert [int(r["label"]) for r in rows_fb] == [0, 0, 1, 1]


def test_preprocess_hdfs_joins_block_labels(tmp_path: Path) -> None:
    raw_dir = tmp_path / "HDFS_v1"
    raw_dir.mkdir()
    (raw_dir / "anomaly_label.csv").write_text(
        "BlockId,Label\n"
        "blk_-1608999687919862906,Normal\n"
        "blk_999999999999,Anomaly\n",
        encoding="utf-8",
    )
    (raw_dir / "HDFS.log").write_text(
        "081109 203518 148 INFO dfs.DataNode$DataXceiver: Receiving block blk_-1608999687919862906 src: /10.0.0.1:50010\n"
        "081109 203519 148 WARN dfs.FSNamesystem: Failed block blk_999999999999 on /10.0.0.2:50010\n"
        "081109 203520 148 INFO dfs.DataNode: Startup complete without block id\n",
        encoding="utf-8",
    )

    out_csv = tmp_path / "hdfs_v1_preprocessed.csv"
    stats = preprocess_loghub.preprocess_hdfs(raw_dir, out_csv)
    header, rows = _read_rows(out_csv)

    assert header == EXPECTED_COLUMNS
    assert stats["rows"] == 3
    assert stats["anomalies"] == 1
    assert stats["unlabeled_blocks"] == 1
    assert rows[0]["block_id"] == "blk_-1608999687919862906"
    assert rows[0]["label"] == "0"
    assert rows[1]["block_id"] == "blk_999999999999"
    assert rows[1]["label"] == "1"
    assert rows[1]["level"] == "WARN"
    assert rows[2]["block_id"] == ""
    assert rows[2]["label"] == "0"
    assert rows[0]["timestamp"] == "2008-11-09T20:35:18Z"


def test_preprocess_bgl_and_cli_idempotency(tmp_path: Path, capsys) -> None:
    raw_root = tmp_path / "raw"
    bgl_dir = raw_root / "BGL"
    bgl_dir.mkdir(parents=True)
    (bgl_dir / "BGL.log").write_text(
        "- 1117838570 2005.06.03 R02-M1-N0-C:J12-U11 2005-06-03-15.42.50.363779 "
        "R02-M1-N0-C:J12-U11 RAS KERNEL INFO normal boot\n"
        "KERNMNTF 1117838571 2005.06.03 R02-M1-N0-C:J12-U11 2005-06-03-15.42.51.123456 "
        "R02-M1-N0-C:J12-U11 RAS KERNEL FATAL instruction cache parity error\n",
        encoding="utf-8",
    )

    out_dir = tmp_path / "processed"
    rc1 = preprocess_loghub.main(
        ["--raw-dir", str(raw_root), "--output-dir", str(out_dir), "--datasets", "bgl"]
    )
    assert rc1 == 0
    header, rows = _read_rows(out_dir / "bgl_preprocessed.csv")
    assert header == EXPECTED_COLUMNS
    assert [int(r["label"]) for r in rows] == [0, 1]
    assert rows[1]["level"] == "CRITICAL"

    # Second run skips existing file.
    rc2 = preprocess_loghub.main(
        ["--raw-dir", str(raw_root), "--output-dir", str(out_dir), "--datasets", "bgl"]
    )
    assert rc2 == 0
    assert "[skip] bgl:" in capsys.readouterr().out


def test_colab_notebook_valid_and_uses_local_processed_dir() -> None:
    nb_path = COLAB_DIR / "train_and_benchmark_colab_free.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert "cells" in nb and isinstance(nb["cells"], list)
    all_source = "\n".join("".join(cell.get("source", [])) for cell in nb["cells"])
    assert "/content/processed_data" in all_source
    assert "preprocess_loghub.py" in all_source
    assert "WindowDataset" in all_source
    assert "/content/drive/MyDrive/logsentinel_data" not in all_source
