"""SQLite persistence and schema migrations for analysis and site metadata."""

import json
import logging
import sqlite3
import threading
from pathlib import Path
from typing import Any

LOGGER = logging.getLogger(__name__)

MIGRATIONS: list[tuple[int, str]] = [
    (
        1,
        """
        CREATE TABLE IF NOT EXISTS analyses (
            analysis_id TEXT PRIMARY KEY,
            idempotency_key TEXT UNIQUE NOT NULL,
            external_ref TEXT,
            created_at TEXT NOT NULL,
            sensor_type TEXT NOT NULL,
            method_label TEXT NOT NULL,
            model_version TEXT,
            is_true_ndvi INTEGER NOT NULL,
            coverage_pct REAL NOT NULL,
            score_value INTEGER NOT NULL,
            score_label TEXT NOT NULL,
            instance_count INTEGER NOT NULL DEFAULT 0,
            processing_ms REAL NOT NULL DEFAULT 0,
            ward TEXT,
            latitude REAL,
            longitude REAL,
            status TEXT NOT NULL DEFAULT 'completed',
            result_path TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_analyses_created_at ON analyses(created_at DESC);
        CREATE INDEX IF NOT EXISTS idx_analyses_idempotency ON analyses(idempotency_key);

        CREATE TABLE IF NOT EXISTS sites (
            site_id TEXT PRIMARY KEY,
            created_at TEXT NOT NULL,
            aggregates_json TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS site_analyses (
            site_id TEXT NOT NULL REFERENCES sites(site_id) ON DELETE CASCADE,
            analysis_id TEXT NOT NULL REFERENCES analyses(analysis_id) ON DELETE CASCADE,
            sensor_type TEXT NOT NULL,
            PRIMARY KEY (site_id, analysis_id)
        );
        """,
    ),
]


class AnalysisDatabase:
    """Thread-safe SQLite store for analysis records, idempotency keys, and site relations."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._migrate()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.execute("PRAGMA journal_mode = WAL;")
        return conn

    def _migrate(self) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS schema_migrations (
                    version INTEGER PRIMARY KEY,
                    applied_at TEXT NOT NULL DEFAULT (datetime('now'))
                );
                """
            )
            applied = {
                int(row["version"])
                for row in conn.execute("SELECT version FROM schema_migrations").fetchall()
            }
            for version, sql in MIGRATIONS:
                if version in applied:
                    continue
                conn.executescript(sql)
                conn.execute("INSERT INTO schema_migrations(version) VALUES (?)", (version,))
                LOGGER.info("Applied SQLite migration version %d to %s", version, self.db_path)

    def get_schema_version(self) -> int:
        """Return the highest applied migration version."""
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT COALESCE(MAX(version), 0) AS v FROM schema_migrations").fetchone()
            return int(row["v"]) if row else 0

    def get_analysis_by_idempotency(self, key: str) -> str | None:
        """Look up an existing analysis_id by idempotency key."""
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT analysis_id FROM analyses WHERE idempotency_key = ?",
                (key,),
            ).fetchone()
            return str(row["analysis_id"]) if row else None

    def save_analysis(self, record: dict[str, Any], idempotency_key: str, result_path: str) -> None:
        """Persist analysis summary metadata without storing large pixel arrays."""
        method = record["method"]
        location = record.get("location", {})
        metrics = record["metrics"]
        score = record["score"]
        structure = record.get("structure", {})
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO analyses (
                    analysis_id, idempotency_key, external_ref, created_at, sensor_type,
                    method_label, model_version, is_true_ndvi, coverage_pct,
                    score_value, score_label, instance_count, processing_ms,
                    ward, latitude, longitude, status, result_path
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(analysis_id) DO NOTHING
                """,
                (
                    record["analysis_id"],
                    idempotency_key,
                    record.get("external_ref"),
                    record["created_at"],
                    method["sensor_type"],
                    method["label"],
                    method.get("model_version"),
                    1 if method.get("is_true_ndvi") else 0,
                    float(metrics["coverage_pct"]),
                    int(score["value"]),
                    str(score["label"]),
                    int(structure.get("instance_count", 0)),
                    float(record.get("processing_time_ms", 0.0)),
                    location.get("ward"),
                    location.get("latitude"),
                    location.get("longitude"),
                    str(record.get("status", "completed")),
                    result_path,
                ),
            )

    def get_analysis_record(self, analysis_id: str) -> dict[str, Any] | None:
        """Fetch an indexed analysis row if present."""
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM analyses WHERE analysis_id = ?", (analysis_id,)).fetchone()
            return dict(row) if row else None

    def list_analyses(self, limit: int = 25, offset: int = 0) -> list[dict[str, Any]]:
        """List recent analyses ordered newest first."""
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                """
                SELECT analysis_id, external_ref, created_at, sensor_type, method_label,
                       model_version, is_true_ndvi, coverage_pct, score_value, score_label,
                       instance_count, processing_ms, ward, latitude, longitude, status
                FROM analyses
                ORDER BY created_at DESC, rowid DESC
                LIMIT ? OFFSET ?
                """,
                (limit, offset),
            ).fetchall()
            return [dict(row) for row in rows]

    def save_site(
        self,
        site_id: str,
        created_at: str,
        aggregates: dict[str, Any],
        members: list[tuple[str, str]],
    ) -> None:
        """Persist a site aggregate and its analysis links in a transaction."""
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO sites (site_id, created_at, aggregates_json)
                VALUES (?, ?, ?)
                ON CONFLICT(site_id) DO UPDATE SET
                    created_at = excluded.created_at,
                    aggregates_json = excluded.aggregates_json
                """,
                (site_id, created_at, json.dumps(aggregates)),
            )
            conn.execute("DELETE FROM site_analyses WHERE site_id = ?", (site_id,))
            for analysis_id, sensor_type in members:
                conn.execute(
                    """
                    INSERT OR IGNORE INTO site_analyses (site_id, analysis_id, sensor_type)
                    VALUES (?, ?, ?)
                    """,
                    (site_id, analysis_id, sensor_type),
                )

    def get_site(self, site_id: str) -> dict[str, Any] | None:
        """Load a stored site aggregate from SQLite."""
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT site_id, aggregates_json FROM sites WHERE site_id = ?", (site_id,)).fetchone()
            if not row:
                return None
            return {"site_id": row["site_id"], "aggregates": json.loads(row["aggregates_json"])}
