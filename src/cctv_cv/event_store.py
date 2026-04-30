from __future__ import annotations

import json
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path

from cctv_cv.domain import TrackState


class EventStore:
    def __init__(self, db_path: Path) -> None:
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._connection = sqlite3.connect(db_path, check_same_thread=False)
        self._connection.row_factory = sqlite3.Row
        self._initialize()

    def _initialize(self) -> None:
        with self._connection:
            self._connection.execute(
                """
                CREATE TABLE IF NOT EXISTS events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    track_id INTEGER NOT NULL,
                    label TEXT NOT NULL,
                    score REAL NOT NULL,
                    duration_s REAL NOT NULL,
                    speed_px_s REAL NOT NULL,
                    distance_px REAL NOT NULL,
                    x1 REAL NOT NULL,
                    y1 REAL NOT NULL,
                    x2 REAL NOT NULL,
                    y2 REAL NOT NULL,
                    snapshot_path TEXT,
                    metadata_json TEXT NOT NULL
                )
                """
            )

    def insert_event(
        self,
        event_type: str,
        track: TrackState,
        snapshot_path: str | None = None,
        metadata: dict[str, object] | None = None,
    ) -> None:
        if metadata is None:
            metadata = {}
        x1, y1, x2, y2 = track.bbox
        payload = (
            datetime.now(timezone.utc).isoformat(),
            event_type,
            track.track_id,
            track.label,
            track.score,
            track.duration_s,
            track.speed_px_s,
            track.distance_px,
            x1,
            y1,
            x2,
            y2,
            snapshot_path,
            json.dumps(metadata, separators=(",", ":"), sort_keys=True),
        )
        with self._lock, self._connection:
            self._connection.execute(
                """
                INSERT INTO events (
                    created_at,
                    event_type,
                    track_id,
                    label,
                    score,
                    duration_s,
                    speed_px_s,
                    distance_px,
                    x1,
                    y1,
                    x2,
                    y2,
                    snapshot_path,
                    metadata_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                payload,
            )

    def recent_events(self, limit: int = 50) -> list[dict[str, object]]:
        with self._lock:
            rows = self._connection.execute(
                """
                SELECT
                    id,
                    created_at,
                    event_type,
                    track_id,
                    label,
                    score,
                    duration_s,
                    speed_px_s,
                    distance_px,
                    x1,
                    y1,
                    x2,
                    y2,
                    snapshot_path,
                    metadata_json
                FROM events
                ORDER BY id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        results = []
        for row in rows:
            results.append(
                {
                    "id": row["id"],
                    "created_at": row["created_at"],
                    "event_type": row["event_type"],
                    "track_id": row["track_id"],
                    "label": row["label"],
                    "score": round(row["score"], 4),
                    "duration_s": round(row["duration_s"], 2),
                    "speed_px_s": round(row["speed_px_s"], 2),
                    "distance_px": round(row["distance_px"], 2),
                    "bbox": {
                        "x1": round(row["x1"], 2),
                        "y1": round(row["y1"], 2),
                        "x2": round(row["x2"], 2),
                        "y2": round(row["y2"], 2),
                    },
                    "snapshot_path": row["snapshot_path"],
                    "metadata": json.loads(row["metadata_json"]),
                }
            )
        return results

    def trim_recent(self, max_rows: int) -> int:
        with self._lock:
            rows = self._connection.execute(
                """
                SELECT id
                FROM events
                ORDER BY id DESC
                LIMIT -1 OFFSET ?
                """,
                (max_rows,),
            ).fetchall()
            if not rows:
                return 0
            self._connection.executemany(
                "DELETE FROM events WHERE id = ?",
                [(row["id"],) for row in rows],
            )
            self._connection.commit()
        return len(rows)
