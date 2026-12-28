"""v1.19.0 schema v21: v20 -> v21 migration and the full v18 -> v21 chain."""

from __future__ import annotations

import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.store import SCHEMA_VERSION, MemoryStore, SchemaVersionError, utc_now

V20_TABLES = (
    "pipeline_runs",
    "session_learnings",
    "session_learning_watermarks",
    "conflict_resolutions",
)
V21_TABLES = ("retrieval_feedback",)
V19_LEGACY_LINK_SQL = (
    "CREATE TABLE fact_links (id INTEGER PRIMARY KEY, "
    "source_fact_id INTEGER NOT NULL, target_fact_id INTEGER NOT NULL, "
    "relation TEXT NOT NULL, weight REAL DEFAULT 0.5, "
    "confidence REAL DEFAULT 0.5, origin TEXT DEFAULT 'manual', "
    "peer_id TEXT, workspace_id TEXT, scope_id TEXT, valid_from TEXT, "
    "valid_to TEXT, recorded_at TEXT, superseded_at TEXT, "
    "created_at TEXT, updated_at TEXT, last_reinforced_at TEXT, "
    "reinforcement_count INTEGER DEFAULT 0, reason TEXT, "
    "UNIQUE(source_fact_id, target_fact_id, relation))"
)


def _downgrade_to_v20(db_path: Path) -> None:
    conn = sqlite3.connect(db_path)
    try:
        conn.execute("DROP TABLE IF EXISTS retrieval_feedback")
        conn.execute("ALTER TABLE observations DROP COLUMN valid_to")
        conn.execute(
            "DELETE FROM schema_migrations WHERE version IN (21, 22, 23, 24)"
        )
        conn.execute("PRAGMA user_version=20")
        conn.execute("UPDATE meta SET value='20' WHERE key='schema_version'")
        conn.commit()
    finally:
        conn.close()


class SchemaV21MigrationTests(unittest.TestCase):
    def test_v20_to_v21_adds_feedback_table_and_preserves_rows(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-v119-mig-") as tmp:
            db = Path(tmp) / "memory.db"
            store = MemoryStore(db)
            fact = store.add_fact(
                "v20 fact survives v21", category="project", scope_id="git:alpha"
            )
            event = store.archive_turn("s1", "user", "assistant", turn_id="t1")
            store.close()
            self.assertIsNotNone(event)

            _downgrade_to_v20(db)
            reopened = MemoryStore(db)
            try:
                self.assertEqual(reopened.schema_version(), 24)
                self.assertEqual(SCHEMA_VERSION, 24)
                self.assertTrue(reopened._table_exists("retrieval_feedback"))
                self.assertEqual(
                    reopened._conn.execute("PRAGMA user_version").fetchone()[0],
                    24,
                )
                self.assertEqual(
                    reopened._conn.execute(
                        "SELECT value FROM meta WHERE key='schema_version'"
                    ).fetchone()[0],
                    "24",
                )
                migrations = {
                    int(row["version"])
                    for row in reopened._conn.execute(
                        "SELECT version FROM schema_migrations"
                    )
                }
                self.assertTrue({18, 19, 20, 21, 22, 23, 24} <= migrations)
                self.assertEqual(
                    int(reopened.get_fact(int(fact["id"]))["id"]),
                    int(fact["id"]),
                )
                self.assertEqual(reopened.quick_check(), "ok")
                # The new table is immediately usable after migration.
                recorded = reopened.record_feedback(
                    int(fact["id"]), "helpful", query="v20 fact"
                )
                self.assertEqual(recorded["signal"], "helpful")
                self.assertEqual(
                    reopened.feedback_summary([int(fact["id"])])[
                        int(fact["id"])
                    ]["helpful"],
                    1,
                )
            finally:
                reopened.close()

    def test_v21_migration_is_idempotent_across_reopens(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-v119-mig-idem-") as tmp:
            db = Path(tmp) / "memory.db"
            MemoryStore(db).close()
            for _ in range(3):
                store = MemoryStore(db)
                try:
                    self.assertEqual(store.schema_version(), 24)
                    for version in (21, 22, 23, 24):
                        count = store._conn.execute(
                            "SELECT COUNT(*) FROM schema_migrations "
                            "WHERE version = ?",
                            (version,),
                        ).fetchone()[0]
                        self.assertEqual(count, 1)
                    self.assertEqual(store.quick_check(), "ok")
                finally:
                    store.close()

    def test_forward_version_is_refused_without_mutation(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-v119-mig-fwd-") as tmp:
            db = Path(tmp) / "memory.db"
            MemoryStore(db).close()
            conn = sqlite3.connect(db)
            conn.execute("PRAGMA user_version=25")
            conn.execute("UPDATE meta SET value='25' WHERE key='schema_version'")
            conn.commit()
            conn.close()
            with self.assertRaisesRegex(SchemaVersionError, "newer"):
                MemoryStore(db)
            conn = sqlite3.connect(db)
            try:
                self.assertEqual(
                    conn.execute("PRAGMA user_version").fetchone()[0], 25
                )
            finally:
                conn.close()


class SchemaChainV18ToV21Tests(unittest.TestCase):
    def _downgrade_to_v18(self, db_path: Path, fact_id: int) -> None:
        conn = sqlite3.connect(db_path)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA foreign_keys=OFF")
            # v19: legacy fact_links reconstruction without the partial index.
            # Carry existing links across so the rebuild has real v18 rows.
            link_columns = (
                "id, source_fact_id, target_fact_id, relation, weight, "
                "confidence, origin, peer_id, workspace_id, scope_id, "
                "valid_from, valid_to, recorded_at, superseded_at, created_at, "
                "updated_at, last_reinforced_at, reinforcement_count, reason"
            )
            link_rows = [
                {key: row[key] for key in link_columns.split(", ")}
                for row in conn.execute(
                    f"SELECT {link_columns} FROM fact_links"
                ).fetchall()
            ]
            conn.execute("DROP INDEX IF EXISTS idx_fact_links_active_unique")
            conn.execute("DROP TABLE IF EXISTS fact_links")
            conn.execute(V19_LEGACY_LINK_SQL)
            placeholders = ",".join("?" for _ in link_columns.split(", "))
            for row in link_rows:
                conn.execute(
                    f"INSERT INTO fact_links ({link_columns}) VALUES "
                    f"({placeholders})",
                    tuple(row[key] for key in link_columns.split(", ")),
                )
            # v20 artifacts.
            for table in V20_TABLES:
                conn.execute(f"DROP TABLE IF EXISTS {table}")
            for column in (
                "resolved_at",
                "resolved_by",
                "resolution_reason",
                "valid_to",
                "memory_kind",
            ):
                try:
                    conn.execute(
                        f"ALTER TABLE observations DROP COLUMN {column}"
                    )
                except sqlite3.OperationalError:
                    pass
            conn.execute("DROP INDEX IF EXISTS idx_facts_kind")
            for column in (
                "memory_kind",
                "provenance_kind",
                "source_span_start",
                "source_span_end",
                "derived_from",
            ):
                try:
                    conn.execute(
                        f"ALTER TABLE facts DROP COLUMN {column}"
                    )
                except sqlite3.OperationalError:
                    pass
            # v21 artifacts.
            for table in V21_TABLES:
                conn.execute(f"DROP TABLE IF EXISTS {table}")
            conn.execute(
                "DELETE FROM schema_migrations "
                "WHERE version IN (19, 20, 21, 22, 23, 24)"
            )
            conn.execute("PRAGMA user_version=18")
            conn.execute("UPDATE meta SET value='18' WHERE key='schema_version'")
            conn.commit()
        finally:
            conn.close()

    def test_v18_database_migrates_through_v19_v20_to_v21(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-v119-chain-") as tmp:
            db = Path(tmp) / "memory.db"
            store = MemoryStore(db)
            fact = store.add_fact(
                "v18 fact survives the chain", category="decision", scope_id=""
            )
            target = store.add_fact("v18 second fact", category="project")
            store.add_link(int(fact["id"]), int(target["id"]), relation="related")
            store._conn.execute(
                "INSERT INTO embeddings (owner_type, owner_id, model, dim, "
                "vector, norm, created_at) VALUES ('fact', ?, 'test-model', 2, "
                "?, 1.0, ?)",
                (str(int(fact["id"])), b"\x00\x00\x80?\x00\x00\x80?", utc_now()),
            )
            store._conn.commit()
            store.close()

            self._downgrade_to_v18(db, int(fact["id"]))
            reopened = MemoryStore(db)
            try:
                self.assertEqual(reopened.schema_version(), 24)
                migrations = {
                    int(row["version"])
                    for row in reopened._conn.execute(
                        "SELECT version FROM schema_migrations"
                    )
                }
                self.assertTrue({18, 19, 20, 21, 22, 23, 24} <= migrations)
                self.assertEqual(
                    int(reopened.get_fact(int(fact["id"]))["id"]),
                    int(fact["id"]),
                )
                for table in (*V20_TABLES, *V21_TABLES):
                    self.assertTrue(reopened._table_exists(table), table)
                self.assertIsNotNone(
                    reopened._conn.execute(
                        "SELECT 1 FROM sqlite_master WHERE type='index' "
                        "AND name='idx_fact_links_active_unique'"
                    ).fetchone()
                )
                self.assertEqual(
                    reopened._conn.execute(
                        "SELECT COUNT(*) FROM fact_links WHERE valid_to IS NULL"
                    ).fetchone()[0],
                    1,
                )
                columns = {
                    row["name"]
                    for row in reopened._conn.execute(
                        "PRAGMA table_info(observations)"
                    )
                }
                for column in (
                    "resolved_at",
                    "resolved_by",
                    "resolution_reason",
                    "valid_to",
                ):
                    self.assertIn(column, columns)
                # Existing vectors and fingerprint metadata are untouched.
                self.assertEqual(
                    reopened._conn.execute(
                        "SELECT COUNT(*) FROM embeddings"
                    ).fetchone()[0],
                    1,
                )
                self.assertEqual(reopened.quick_check(), "ok")
                # The full chain leaves a usable feedback path.
                reopened.record_feedback(int(fact["id"]), "stale", reason="old")
                self.assertEqual(
                    reopened.feedback_stats()["flagged_stale_count"], 1
                )
            finally:
                reopened.close()


if __name__ == "__main__":
    unittest.main()
