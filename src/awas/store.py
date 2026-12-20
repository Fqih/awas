"""SQLite log of confirmed drone alerts."""

from __future__ import annotations

import sqlite3
import threading
from datetime import UTC, datetime
from pathlib import Path

_SCHEMA = """
CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL,
    camera TEXT NOT NULL,
    track_id INTEGER NOT NULL,
    class_name TEXT NOT NULL,
    conf REAL NOT NULL
)
"""


class EventStore:
    def __init__(self, path: str | Path) -> None:
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(str(path), check_same_thread=False)
        self._lock = threading.Lock()
        with self._lock:
            self._db.execute(_SCHEMA)
            self._db.commit()

    def add(
        self,
        cam_id: str,
        track_id: int,
        class_name: str,
        conf: float,
        when: datetime | None = None,
    ) -> None:
        ts = (when or datetime.now(UTC)).isoformat(timespec="seconds")
        with self._lock:
            self._db.execute(
                "INSERT INTO events (ts, camera, track_id, class_name, conf) VALUES (?,?,?,?,?)",
                (ts, cam_id, track_id, class_name, conf),
            )
            self._db.commit()

    def recent(self, limit: int = 50) -> list[dict]:
        limit = max(1, min(int(limit), 500))
        with self._lock:
            rows = self._db.execute(
                "SELECT id, ts, camera, track_id, class_name, conf "
                "FROM events ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
        keys = ("id", "ts", "camera", "track_id", "class_name", "conf")
        return [dict(zip(keys, r, strict=True)) for r in rows]

    def close(self) -> None:
        with self._lock:
            self._db.close()
