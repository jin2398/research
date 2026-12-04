"""Durable API events; Redis is a serving cache, not the training log."""
from __future__ import annotations

import csv
import json
import os
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[2]


def database_path() -> Path:
    return Path(os.getenv("API_EVENT_DB", str(ROOT / "data/api_events.sqlite3")))


def connect(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path, timeout=30)
    db.execute("""CREATE TABLE IF NOT EXISTS events (
        event_id TEXT PRIMARY KEY, timestamp TEXT NOT NULL, payload TEXT NOT NULL,
        delivered INTEGER NOT NULL DEFAULT 0, rewarded INTEGER NOT NULL DEFAULT 0)""")
    db.commit()
    return db


def reserve(payload: dict, event_id: str | None = None) -> dict:
    event_id = event_id or "API" + uuid4().hex
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
    with closing(connect(database_path())) as db, db:
        db.execute("INSERT OR IGNORE INTO events(event_id,timestamp,payload) VALUES(?,?,?)",
                   (event_id, timestamp, encoded))
        row = db.execute("SELECT payload,delivered,rewarded FROM events WHERE event_id=?",
                         (event_id,)).fetchone()
        if row[0] != encoded:
            raise ValueError("event_id already belongs to a different event")
    return {"event_id": event_id, "delivered": bool(row[1]), "rewarded": bool(row[2])}


def mark_delivered(event_id: str, rewarded: bool):
    with closing(connect(database_path())) as db, db:
        db.execute("UPDATE events SET delivered=1,rewarded=? WHERE event_id=?",
                   (int(rewarded), event_id))


def export_snapshot(destination: Path, columns: list[str]) -> int:
    """Consistent read transaction. CT deduplicates exported event IDs on every cycle.

    Simulator events already have their own CSV; do not count them twice.
    The existing training contract calls product clicks 'view'. Raw click events
    are preserved in SQLite and Redis; only the training projection maps them.
    """
    path = database_path()
    count = 0
    with destination.open("w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=columns)
        writer.writeheader()
        if not path.exists():
            return 0
        with closing(connect(path)) as db:
            for event_id, timestamp, encoded in db.execute(
                    "SELECT event_id,timestamp,payload FROM events ORDER BY timestamp,event_id"):
                payload = json.loads(encoded)
                if payload["source"] == "simulator":
                    continue
                row = {key: "" for key in columns}
                row.update({"event_id": event_id, "timestamp": timestamp,
                            "user_id": payload["user_id"], "session_id": payload["session_id"],
                            "product_id": payload["product_id"],
                            "event_type": "view" if payload["event_type"] == "click" else payload["event_type"]})
                writer.writerow(row)
                count += 1
    return count
