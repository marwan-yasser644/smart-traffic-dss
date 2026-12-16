"""SQLite persistence for operator actions on recommendations (standard library only).

One row per (demo_time, sensor_id). Rows are created when recommendations are served; an
operator can then acknowledge or dismiss them. A new connection is opened per operation,
which keeps the repository safe to use from FastAPI's worker threads.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

STATUSES = ("new", "acknowledged", "dismissed")

SCHEMA = """
CREATE TABLE IF NOT EXISTS recommendation_log (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    demo_time      TEXT NOT NULL,
    sensor_id      TEXT NOT NULL,
    severity       TEXT NOT NULL,
    recommendation TEXT NOT NULL,
    why_json       TEXT NOT NULL,
    status         TEXT NOT NULL DEFAULT 'new'
                   CHECK (status IN ('new', 'acknowledged', 'dismissed')),
    operator_note  TEXT,
    created_at     TEXT NOT NULL,
    updated_at     TEXT NOT NULL,
    UNIQUE (demo_time, sensor_id)
);
CREATE INDEX IF NOT EXISTS idx_log_status ON recommendation_log (status);
"""

COLUMNS = (
    "id",
    "demo_time",
    "sensor_id",
    "severity",
    "recommendation",
    "why_json",
    "status",
    "operator_note",
    "created_at",
    "updated_at",
)


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


class LogEntryNotFoundError(KeyError):
    """No log entry with the requested id."""


class RecommendationLog:
    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as con:
            con.executescript(SCHEMA)

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        con = sqlite3.connect(self.path, timeout=10)
        con.row_factory = sqlite3.Row
        try:
            yield con
            con.commit()
        finally:
            con.close()

    @staticmethod
    def _row(row: sqlite3.Row) -> dict:
        d = dict(row)
        d["why"] = json.loads(d.pop("why_json"))
        return d

    def record(self, demo_time: str, items: Iterable[dict]) -> dict[str, dict]:
        """Insert unseen (demo_time, sensor_id) rows; return {sensor_id: {id, status, note}}.

        Existing rows keep their status, so operator actions survive repeated requests.
        """
        items = list(items)
        now = _now()
        with self._connect() as con:
            con.executemany(
                "INSERT OR IGNORE INTO recommendation_log (demo_time, sensor_id, severity, "
                "recommendation, why_json, created_at, updated_at) VALUES (?,?,?,?,?,?,?)",
                [
                    (
                        demo_time,
                        it["sensor_id"],
                        it["severity"],
                        it["recommendation"],
                        json.dumps({"reasons": it["reasons"], "rules": it["rules"]}),
                        now,
                        now,
                    )
                    for it in items
                ],
            )
            rows = con.execute(
                "SELECT id, sensor_id, status, operator_note FROM recommendation_log "
                "WHERE demo_time = ?",
                (demo_time,),
            ).fetchall()
        return {
            r["sensor_id"]: {
                "id": r["id"],
                "status": r["status"],
                "operator_note": r["operator_note"],
            }
            for r in rows
        }

    def set_status(self, entry_id: int, status: str, note: str | None = None) -> dict:
        if status not in STATUSES:
            raise ValueError(f"Invalid status {status!r}")
        with self._connect() as con:
            cur = con.execute(
                "UPDATE recommendation_log SET status = ?, "
                "operator_note = COALESCE(?, operator_note), updated_at = ? WHERE id = ?",
                (status, note, _now(), entry_id),
            )
            if cur.rowcount == 0:
                raise LogEntryNotFoundError(entry_id)
            row = con.execute(
                "SELECT * FROM recommendation_log WHERE id = ?", (entry_id,)
            ).fetchone()
        return self._row(row)

    def list(self, status: str | None = None, limit: int = 200) -> list[dict]:
        """Entries newest-updated first; by default only those an operator acted on."""
        query = "SELECT * FROM recommendation_log"
        args: list = []
        if status:
            query += " WHERE status = ?"
            args.append(status)
        query += " ORDER BY updated_at DESC, id DESC LIMIT ?"
        args.append(limit)
        with self._connect() as con:
            return [self._row(r) for r in con.execute(query, args).fetchall()]
