"""SQLite storage for sources and timestamped counts."""
from __future__ import annotations

import json
import os
import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DB = os.environ.get("OCC_DB", str(ROOT / "data" / "occupancy.db"))

SCHEMA = """
CREATE TABLE IF NOT EXISTS sources (
    id         TEXT PRIMARY KEY,
    name       TEXT NOT NULL,
    kind       TEXT NOT NULL DEFAULT 'crowd' CHECK (kind IN ('crowd', 'parking')),
    capacity   INTEGER,
    created_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS counts (
    id        INTEGER PRIMARY KEY AUTOINCREMENT,
    source_id TEXT NOT NULL REFERENCES sources(id) ON DELETE CASCADE,
    ts        REAL NOT NULL,              -- unix epoch seconds (UTC)
    count     INTEGER NOT NULL CHECK (count >= 0),
    slots     TEXT                        -- JSON {"A1": true, ...} for parking
);
CREATE INDEX IF NOT EXISTS idx_counts_source_ts ON counts(source_id, ts);
"""


class Database:
    def __init__(self, path: str = DEFAULT_DB):
        self.path = path
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as c:
            c.execute("PRAGMA journal_mode=WAL")
            c.executescript(SCHEMA)

    @contextmanager
    def connect(self):
        conn = sqlite3.connect(self.path, timeout=10)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys=ON")
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    # -- sources -------------------------------------------------------------
    def upsert_source(self, id: str, name: str, kind: str = "crowd", capacity: int | None = None) -> dict:
        with self.connect() as c:
            c.execute(
                """INSERT INTO sources (id, name, kind, capacity, created_at) VALUES (?, ?, ?, ?, ?)
                   ON CONFLICT(id) DO UPDATE SET name=excluded.name, kind=excluded.kind,
                   capacity=COALESCE(excluded.capacity, sources.capacity)""",
                (id, name, kind, capacity, time.time()),
            )
        return self.get_source(id)

    def get_source(self, id: str) -> dict | None:
        with self.connect() as c:
            row = c.execute("SELECT * FROM sources WHERE id=?", (id,)).fetchone()
        return dict(row) if row else None

    def list_sources(self) -> list[dict]:
        with self.connect() as c:
            return [dict(r) for r in c.execute("SELECT * FROM sources ORDER BY name")]

    def delete_source(self, id: str) -> bool:
        with self.connect() as c:
            return c.execute("DELETE FROM sources WHERE id=?", (id,)).rowcount > 0

    # -- counts --------------------------------------------------------------
    def add_counts(self, rows: list[tuple[str, float, int, dict | None]]) -> int:
        with self.connect() as c:
            c.executemany(
                "INSERT INTO counts (source_id, ts, count, slots) VALUES (?, ?, ?, ?)",
                [(sid, ts, n, json.dumps(slots) if slots else None) for sid, ts, n, slots in rows],
            )
        return len(rows)

    def latest(self, source_id: str) -> dict | None:
        with self.connect() as c:
            row = c.execute(
                "SELECT ts, count, slots FROM counts WHERE source_id=? ORDER BY ts DESC LIMIT 1", (source_id,)
            ).fetchone()
        if not row:
            return None
        return {"ts": row["ts"], "count": row["count"], "slots": json.loads(row["slots"]) if row["slots"] else None}

    def series(self, source_id: str, start: float, end: float | None = None) -> list[tuple[float, int]]:
        end = end if end is not None else time.time() + 1
        with self.connect() as c:
            return [
                (r[0], r[1])
                for r in c.execute(
                    "SELECT ts, count FROM counts WHERE source_id=? AND ts>=? AND ts<? ORDER BY ts",
                    (source_id, start, end),
                )
            ]
