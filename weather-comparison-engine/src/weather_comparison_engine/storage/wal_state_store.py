"""P1.3 SQLite WAL core state store for weather-comparison-engine.

Stores core governance/monitoring snapshots transactionally in SQLite WAL mode,
retaining JSON files strictly as read-only frontend snapshots exported atomically.
"""
from __future__ import annotations

import json
import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class WalStateStore:
    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute("PRAGMA busy_timeout=5000;")
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS state_snapshots (
                    state_key TEXT PRIMARY KEY,
                    schema_version TEXT,
                    updated_at_utc TEXT NOT NULL,
                    payload_json TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS state_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    state_key TEXT NOT NULL,
                    updated_at_utc TEXT NOT NULL,
                    payload_json TEXT NOT NULL
                )
                """
            )

    def journal_mode(self) -> str:
        with self._connect() as conn:
            row = conn.execute("PRAGMA journal_mode;").fetchone()
            return str(row[0]).lower() if row else ""

    def put_state(
        self,
        state_key: str,
        payload: dict[str, Any],
        *,
        record_history: bool = False,
        updated_at_utc: str | None = None,
    ) -> dict[str, Any]:
        ts = updated_at_utc or datetime.now(timezone.utc).isoformat()
        schema_version = str(payload.get("schema_version") or "")
        serialized = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO state_snapshots (state_key, schema_version, updated_at_utc, payload_json)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(state_key) DO UPDATE SET
                    schema_version=excluded.schema_version,
                    updated_at_utc=excluded.updated_at_utc,
                    payload_json=excluded.payload_json
                """,
                (state_key, schema_version, ts, serialized),
            )
            if record_history:
                conn.execute(
                    """
                    INSERT INTO state_history (state_key, updated_at_utc, payload_json)
                    VALUES (?, ?, ?)
                    """,
                    (state_key, ts, serialized),
                )
        return {"state_key": state_key, "updated_at_utc": ts, "schema_version": schema_version}

    def get_state(self, state_key: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT payload_json FROM state_snapshots WHERE state_key = ?",
                (state_key,),
            ).fetchone()
        if not row:
            return None
        return json.loads(row[0])

    def export_readonly_json_snapshot(self, state_key: str, output_path: str | Path) -> Path | None:
        """Atomically export a stored WAL state as a read-only frontend JSON snapshot."""
        payload = self.get_state(state_key)
        if payload is None:
            return None
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_name(f".{out.name}.{os.getpid()}.tmp")
        tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, out)
        return out
