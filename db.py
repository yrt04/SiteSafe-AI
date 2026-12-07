"""SQLite persistence and CSV export helpers for PPE violation auditing."""

import base64
from contextlib import closing
import csv
import io
import sqlite3
import threading
from datetime import datetime
from pathlib import Path

import cv2

DB_PATH = Path("sitesafe_audit.db")
EXPORTS_DIR = Path("exports")

_db_lock = threading.Lock()


def _connect(db_path: Path | None = None) -> sqlite3.Connection:
    target = db_path or DB_PATH
    conn = sqlite3.connect(str(target), timeout=10.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    return conn


def init_db(db_path: Path | None = None) -> None:
    """Create the violations audit table if it does not already exist."""
    with _db_lock, closing(_connect(db_path)) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS violations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                camera_id TEXT NOT NULL,
                violation_type TEXT NOT NULL,
                confidence REAL NOT NULL,
                worker_count INTEGER NOT NULL,
                snapshot_path TEXT NOT NULL,
                acknowledged INTEGER DEFAULT 0
            )
            """
        )
        conn.commit()


def insert_violation(
    timestamp: str,
    camera_id: str,
    violation_type: str,
    confidence: float,
    worker_count: int,
    snapshot_path: str,
    db_path: Path | None = None,
) -> int:
    """Insert a triggered violation record and return its integer primary key."""
    with _db_lock, closing(_connect(db_path)) as conn:
        cursor = conn.execute(
            """
            INSERT INTO violations (
                timestamp, camera_id, violation_type, confidence, worker_count, snapshot_path, acknowledged
            )
            VALUES (?, ?, ?, ?, ?, ?, 0)
            """,
            (
                timestamp,
                camera_id,
                violation_type,
                round(float(confidence), 4),
                int(worker_count),
                snapshot_path,
            ),
        )
        conn.commit()
        return int(cursor.lastrowid)


def _encode_snapshot_assets(snapshot_path: str) -> tuple[str, str]:
    """Return (thumbnail_b64, snapshot_b64) for an evidence JPEG if present on disk."""
    path = Path(snapshot_path)
    if not path.is_file():
        return "", ""

    img = cv2.imread(str(path))
    if img is None:
        return "", ""

    h, w = img.shape[:2]
    thumb_w = 320
    thumb_h = max(1, int(round(h * (thumb_w / max(w, 1)))))
    thumb = cv2.resize(img, (thumb_w, thumb_h), interpolation=cv2.INTER_AREA)

    ok_thumb, thumb_buf = cv2.imencode(".jpg", thumb, [cv2.IMWRITE_JPEG_QUALITY, 75])
    ok_full, full_buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 82])

    thumb_b64 = base64.b64encode(thumb_buf).decode("utf-8") if ok_thumb else ""
    full_b64 = base64.b64encode(full_buf).decode("utf-8") if ok_full else ""
    return thumb_b64, full_b64


def get_violation_counts(db_path: Path | None = None) -> dict[str, int]:
    """Return total and unacknowledged violation counts across the audit database."""
    with _db_lock, closing(_connect(db_path)) as conn:
        row = conn.execute(
            """
            SELECT
                COUNT(*) AS total_count,
                COALESCE(SUM(CASE WHEN acknowledged = 0 THEN 1 ELSE 0 END), 0) AS unack_count
            FROM violations
            """
        ).fetchone()
        return {
            "total": int(row["total_count"]) if row else 0,
            "unacknowledged": int(row["unack_count"]) if row else 0,
        }


def get_violation_analytics(db_path: Path | None = None) -> dict:
    """Return full-table violation type breakdown and triage status counts."""
    with _db_lock, closing(_connect(db_path)) as conn:
        totals_row = conn.execute(
            """
            SELECT
                COUNT(*) AS total_count,
                COALESCE(SUM(CASE WHEN acknowledged = 1 THEN 1 ELSE 0 END), 0) AS ack_count,
                COALESCE(SUM(CASE WHEN acknowledged = 0 THEN 1 ELSE 0 END), 0) AS unack_count
            FROM violations
            """
        ).fetchone()
        type_rows = conn.execute(
            """
            SELECT violation_type, COUNT(*) AS cnt
            FROM violations
            GROUP BY violation_type
            """
        ).fetchall()

    by_type = {
        "NO_HELMET": 0,
        "NO_VEST": 0,
        "RED_ZONE_BREACH": 0,
        "NO_GOGGLES": 0,
        "NO_GLOVES": 0,
        "NO_BOOTS": 0,
    }
    for r in type_rows:
        vtype = str(r["violation_type"])
        by_type[vtype] = int(r["cnt"])

    return {
        "total": int(totals_row["total_count"]) if totals_row else 0,
        "acknowledged": int(totals_row["ack_count"]) if totals_row else 0,
        "unacknowledged": int(totals_row["unack_count"]) if totals_row else 0,
        "by_type": by_type,
    }


def get_violations(
    limit: int = 50,
    filter_type: str = "ALL",
    db_path: Path | None = None,
) -> list[dict]:
    """Fetch persisted violation records with optional type/acknowledgement filtering and JPEG previews."""
    safe_limit = max(1, min(int(limit), 250))
    normalized_filter = (filter_type or "ALL").upper()

    query = """
        SELECT id, timestamp, camera_id, violation_type, confidence, worker_count, snapshot_path, acknowledged
        FROM violations
    """
    params: list = []

    if normalized_filter in (
        "NO_HELMET",
        "NO_VEST",
        "RED_ZONE_BREACH",
        "NO_GOGGLES",
        "NO_GLOVES",
        "NO_BOOTS",
    ):
        query += " WHERE violation_type = ?"
        params.append(normalized_filter)
    elif normalized_filter == "UNACKNOWLEDGED":
        query += " WHERE acknowledged = 0"

    query += " ORDER BY id DESC LIMIT ?"
    params.append(safe_limit)

    with _db_lock, closing(_connect(db_path)) as conn:
        rows = conn.execute(query, params).fetchall()

    records: list[dict] = []
    for row in rows:
        snap_path = row["snapshot_path"] or ""
        thumb_b64, full_b64 = _encode_snapshot_assets(snap_path)
        records.append({
            "id": int(row["id"]),
            "timestamp": row["timestamp"],
            "camera_id": row["camera_id"],
            "violation_type": row["violation_type"],
            "confidence": round(float(row["confidence"]), 3),
            "worker_count": int(row["worker_count"]),
            "snapshot_path": snap_path,
            "acknowledged": int(row["acknowledged"]),
            "thumbnail_b64": thumb_b64,
            "snapshot_b64": full_b64,
        })
    return records


def acknowledge_violation(violation_id: int, db_path: Path | None = None) -> bool:
    """Mark a violation row as acknowledged (acknowledged = 1)."""
    with _db_lock, closing(_connect(db_path)) as conn:
        cursor = conn.execute(
            "UPDATE violations SET acknowledged = 1 WHERE id = ?",
            (int(violation_id),),
        )
        conn.commit()
        return cursor.rowcount > 0


def acknowledge_all_violations(db_path: Path | None = None) -> int:
    """Mark all pending violations as acknowledged and return the updated row count."""
    with _db_lock, closing(_connect(db_path)) as conn:
        cursor = conn.execute(
            "UPDATE violations SET acknowledged = 1 WHERE acknowledged = 0"
        )
        conn.commit()
        return int(cursor.rowcount)


def export_violations_csv(
    db_path: Path | None = None,
    exports_dir: Path | None = None,
) -> dict:
    """Write all violation rows to a timestamped CSV file and return its contents."""
    out_dir = exports_dir or EXPORTS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"violations_report_{ts}.csv"
    filepath = out_dir / filename

    columns = [
        "id",
        "timestamp",
        "camera_id",
        "violation_type",
        "confidence",
        "worker_count",
        "snapshot_path",
        "acknowledged",
    ]

    with _db_lock, closing(_connect(db_path)) as conn:
        rows = conn.execute(
            """
            SELECT id, timestamp, camera_id, violation_type, confidence, worker_count, snapshot_path, acknowledged
            FROM violations
            ORDER BY id DESC
            """
        ).fetchall()

    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(columns)
    for row in rows:
        writer.writerow([row[col] for col in columns])

    csv_content = buf.getvalue()
    filepath.write_text(csv_content, encoding="utf-8", newline="\n")

    return {
        "filename": filename,
        "filepath": str(filepath).replace("\\", "/"),
        "row_count": len(rows),
        "csv_content": csv_content,
    }
