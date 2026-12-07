"""Migration tests for the v1 -> v2 local-memory schema."""

from __future__ import annotations

import sqlite3
import tempfile
import unittest
from pathlib import Path

from core.sessions import SessionRecall
from core.store import MemoryStore, SchemaVersionError

V1_SCHEMA = """
CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
INSERT INTO meta (key, value) VALUES ('schema_version', '1');
CREATE TABLE events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL,
    turn_id TEXT NOT NULL,
    role TEXT NOT NULL,
    content TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE facts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    category TEXT NOT NULL DEFAULT 'general',
    text TEXT NOT NULL,
    keywords TEXT NOT NULL DEFAULT '',
    importance REAL NOT NULL DEFAULT 0.6,
    confidence REAL NOT NULL DEFAULT 0.7,
    trust REAL NOT NULL DEFAULT 0.7,
    valid_from TEXT NOT NULL,
    valid_to TEXT,
    superseded_by INTEGER,
    source_event_id INTEGER,
    source TEXT NOT NULL DEFAULT 'agent',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    last_recalled_at TEXT,
    recall_count INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE session_summaries (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL UNIQUE,
    title TEXT NOT NULL DEFAULT '',
    summary TEXT NOT NULL,
    topics TEXT NOT NULL DEFAULT '',
    message_count INTEGER NOT NULL DEFAULT 0,
    started_at TEXT,
    ended_at TEXT,
    updated_at TEXT NOT NULL,
    source TEXT NOT NULL DEFAULT 'auto'
);
"""


class MigrationTests(unittest.TestCase):
    def test_v1_database_is_migrated_idempotently(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            db_path = Path(temp) / "memory.db"
            conn = sqlite3.connect(db_path)
            conn.executescript(V1_SCHEMA)
            conn.execute(
                "INSERT INTO facts (category, text, valid_from, created_at, updated_at) "
                "VALUES ('general', 'old fact', '2026-01-01', '2026-01-01', '2026-01-01')"
            )
            conn.execute(
                "INSERT INTO events (session_id, turn_id, role, content, content_hash, created_at) "
                "VALUES ('s1', 't1', 'user', 'old event', 'h', '2026-01-01')"
            )
            conn.commit()
            conn.close()

            store = MemoryStore(db_path)
            try:
                columns = {
                    row["name"] for row in store._conn.execute("PRAGMA table_info(facts)")
                }
                self.assertIn("peer_id", columns)
                self.assertIn("occurred_at", columns)
                self.assertIn("learned_at", columns)
                event_columns = {
                    row["name"] for row in store._conn.execute("PRAGMA table_info(events)")
                }
                self.assertIn("peer_id", event_columns)
                self.assertIn("occurred_at", event_columns)
                self.assertIn("learned_at", event_columns)
                self.assertEqual(
                    store._conn.execute("PRAGMA user_version").fetchone()[0], 21
                )
                self.assertEqual(
                    store._conn.execute(
                        "SELECT value FROM meta WHERE key='schema_version'"
                    ).fetchone()[0],
                    "21",
                )
                job_columns = {
                    row["name"] for row in store._conn.execute("PRAGMA table_info(jobs)")
                }
                self.assertIn("lease_until", job_columns)
                self.assertIn("lease_token", job_columns)
                metric_columns = {
                    row["name"]
                    for row in store._conn.execute("PRAGMA table_info(recall_metrics)")
                }
                self.assertIn("cold", metric_columns)
                index_row = store._conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='index' "
                    "AND name='idx_jobs_singleton_active'"
                ).fetchone()
                self.assertIsNotNone(index_row)
                self.assertEqual(
                    store._conn.execute(
                        "SELECT peer_id FROM facts WHERE text='old fact'"
                    ).fetchone()[0],
                    "local-user",
                )
                self.assertEqual(
                    store._conn.execute(
                        "SELECT COUNT(*) FROM embeddings"
                    ).fetchone()[0],
                    0,
                )
                self.assertEqual(
                    store._conn.execute(
                        "SELECT COUNT(*) FROM jobs"
                    ).fetchone()[0],
                    0,
                )
                self.assertEqual(
                    store._conn.execute(
                        "SELECT COUNT(*) FROM observations"
                    ).fetchone()[0],
                    0,
                )
                self.assertEqual(
                    store._conn.execute(
                        "SELECT COUNT(*) FROM consolidation_runs"
                    ).fetchone()[0],
                    0,
                )
                self.assertEqual(
                    store._conn.execute(
                        "SELECT COUNT(*) FROM representations"
                    ).fetchone()[0],
                    0,
                )
                self.assertEqual(
                    store._conn.execute(
                        "SELECT COUNT(*) FROM workspaces"
                    ).fetchone()[0],
                    1,
                )
            finally:
                store.close()

            # Reopening must not fail or duplicate the migration row.
            store = MemoryStore(db_path)
            try:
                self.assertEqual(
                    store._conn.execute(
                        "SELECT COUNT(*) FROM schema_migrations WHERE version=12"
                    ).fetchone()[0],
                    1,
                )
                self.assertEqual(
                    store._conn.execute(
                        "SELECT COUNT(*) FROM schema_migrations WHERE version=11"
                    ).fetchone()[0],
                    1,
                )
                self.assertEqual(
                    store._conn.execute(
                        "SELECT COUNT(*) FROM schema_migrations WHERE version=12"
                    ).fetchone()[0],
                    1,
                )
                self.assertEqual(
                    store._conn.execute(
                        "SELECT COUNT(*) FROM schema_migrations WHERE version=13"
                    ).fetchone()[0],
                    1,
                )
                self.assertEqual(
                    store._conn.execute(
                        "SELECT COUNT(*) FROM schema_migrations WHERE version=14"
                    ).fetchone()[0],
                    1,
                )
                self.assertEqual(
                    store._conn.execute(
                        "SELECT COUNT(*) FROM schema_migrations WHERE version=17"
                    ).fetchone()[0],
                    1,
                )
                self.assertTrue(
                    store._table_exists("deleted_sessions")
                )
                representation_columns = {
                    row["name"]
                    for row in store._conn.execute(
                        "PRAGMA table_info(representations)"
                    )
                }
                self.assertIn("scope_id", representation_columns)
                self.assertEqual(
                    store._conn.execute(
                        "SELECT COUNT(*) FROM schema_migrations WHERE version=17"
                    ).fetchone()[0],
                    1,
                )
                session_columns = {
                    row["name"]
                    for row in store._conn.execute(
                        "PRAGMA table_info(session_summaries)"
                    )
                }
                self.assertIn("deleted_at", session_columns)
            finally:
                store.close()

    def test_v9_prunes_duplicate_active_jobs(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            db_path = Path(temp) / "memory.db"
            store = MemoryStore(db_path)
            try:
                store._conn.execute("DROP INDEX idx_jobs_singleton_active")
                with store._conn:
                    for _ in range(2):
                        store._conn.execute(
                            "INSERT INTO jobs (kind, payload, status, attempts, "
                            "max_attempts, run_after, created_at) "
                            "VALUES ('maintenance', '{}', 'queued', 0, 3, "
                            "'2026-01-01T00:00:00+00:00', '2026-01-01T00:00:00+00:00')"
                        )
                    # Force the migration path; a current v17 database takes
                    # the fast path and intentionally skips repair DDL.
                    store._conn.execute("PRAGMA user_version=14")
                    store._conn.execute(
                        "UPDATE meta SET value='14' WHERE key='schema_version'"
                    )
            finally:
                store.close()

            store = MemoryStore(db_path)
            try:
                rows = store._conn.execute(
                    "SELECT id, status FROM jobs WHERE kind='maintenance' "
                    "ORDER BY id"
                ).fetchall()
                self.assertEqual(len(rows), 2)
                self.assertEqual(
                    sum(1 for row in rows if row["status"] == "queued"), 1
                )
                self.assertEqual(
                    sum(1 for row in rows if row["status"] == "failed"), 1
                )
                active_id = next(
                    int(row["id"]) for row in rows if row["status"] == "queued"
                )
                self.assertEqual(store.enqueue_job("maintenance"), active_id)
                self.assertEqual(
                    store._conn.execute(
                        "SELECT COUNT(*) FROM jobs WHERE kind='maintenance' "
                        "AND status IN ('queued','running')"
                    ).fetchone()[0],
                    1,
                )
            finally:
                store.close()

    def test_sessions_migrates_old_summary_table(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            db_path = Path(temp) / "memory.db"
            conn = sqlite3.connect(db_path)
            conn.executescript(V1_SCHEMA)
            conn.commit()
            conn.close()

            store = MemoryStore(db_path)
            sessions = SessionRecall(db_path)
            try:
                columns = {
                    row["name"]
                    for row in sessions._conn.execute(
                        "PRAGMA table_info(session_summaries)"
                    )
                }
                self.assertIn("peer_id", columns)
                self.assertIn("card", columns)
                self.assertTrue(store._table_exists("event_chunks"))
            finally:
                sessions.close()
                store.close()



    def test_v15_representation_migrates_scope_column_before_index(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            db_path = Path(temp) / "memory.db"
            store = MemoryStore(db_path)
            store.save_representation("local-user", "legacy profile")
            store.close()
            conn = sqlite3.connect(db_path)
            conn.execute("DROP INDEX IF EXISTS idx_representations_scope")
            conn.execute("ALTER TABLE representations DROP COLUMN scope_id")
            conn.execute("PRAGMA user_version=15")
            conn.execute("UPDATE meta SET value='15' WHERE key='schema_version'")
            conn.execute("DELETE FROM schema_migrations WHERE version=17")
            conn.commit()
            conn.close()

            reopened = MemoryStore(db_path)
            try:
                self.assertEqual(reopened.schema_version(), 21)
                columns = {
                    row["name"]
                    for row in reopened._conn.execute(
                        "PRAGMA table_info(representations)"
                    )
                }
                self.assertIn("scope_id", columns)
                self.assertEqual(
                    reopened._conn.execute(
                        "SELECT COUNT(*) FROM representations WHERE scope_id=''"
                    ).fetchone()[0],
                    1,
                )
            finally:
                reopened.close()


    def test_v16_to_v17_backfills_trust_and_bitemporal_provenance(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            db_path = Path(temp) / "memory.db"
            store = MemoryStore(db_path)
            store.archive_turn("s1", "user text", "assistant text", turn_id="t1")
            event_id = store.find_event_id("s1", "t1")
            old = store.add_fact(
                "old fact", category="project", source_event_id=event_id
            )
            store.add_fact(
                "new fact",
                category="project",
                source_event_id=event_id,
                supersedes_id=int(old["id"]),
            )
            store.close()
            conn = sqlite3.connect(db_path)
            conn.execute("DROP TRIGGER IF EXISTS facts_ai")
            conn.execute("DROP TRIGGER IF EXISTS facts_ad")
            conn.execute("DROP TRIGGER IF EXISTS facts_au")
            conn.execute("DROP TABLE IF EXISTS facts_fts")
            conn.execute("DROP INDEX IF EXISTS idx_facts_temporal")
            conn.execute("DROP INDEX IF EXISTS idx_facts_pinned")
            for column in (
                "trust_tier",
                "pinned",
                "quarantine_reason",
                "source_session_id",
                "recorded_at",
                "superseded_at",
            ):
                conn.execute(f"ALTER TABLE facts DROP COLUMN {column}")
            conn.execute(
                "ALTER TABLE observations DROP COLUMN quarantine_reason"
            )
            conn.execute("PRAGMA user_version=16")
            conn.execute("UPDATE meta SET value='16' WHERE key='schema_version'")
            conn.execute("DELETE FROM schema_migrations WHERE version=17")
            conn.commit()
            conn.close()

            reopened = MemoryStore(db_path)
            try:
                self.assertEqual(reopened.schema_version(), 21)
                columns = {
                    row["name"]
                    for row in reopened._conn.execute(
                        "PRAGMA table_info(facts)"
                    )
                }
                for column in (
                    "trust_tier",
                    "pinned",
                    "quarantine_reason",
                    "source_session_id",
                    "recorded_at",
                    "superseded_at",
                ):
                    self.assertIn(column, columns)
                rows = reopened._conn.execute(
                    "SELECT id, created_at, recorded_at, source_session_id, "
                    "valid_to, superseded_by, superseded_at FROM facts ORDER BY id"
                ).fetchall()
                self.assertEqual(rows[0]["source_session_id"], "s1")
                self.assertEqual(rows[0]["recorded_at"], rows[0]["created_at"])
                self.assertIsNotNone(rows[0]["superseded_at"])
                self.assertEqual(
                    rows[0]["superseded_at"], rows[0]["valid_to"]
                )
                observation_columns = {
                    row["name"]
                    for row in reopened._conn.execute(
                        "PRAGMA table_info(observations)"
                    )
                }
                self.assertIn("quarantine_reason", observation_columns)
                reopened._conn.execute("PRAGMA user_version=22")
                reopened._conn.execute(
                    "UPDATE meta SET value='22' WHERE key='schema_version'"
                )
                reopened._conn.commit()
                reopened.close()
                with self.assertRaisesRegex(SchemaVersionError, "newer"):
                    MemoryStore(db_path)
            finally:
                if reopened._conn is not None:
                    try:
                        reopened.close()
                    except Exception:
                        pass

if __name__ == "__main__":
    unittest.main()
