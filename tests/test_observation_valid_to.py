"""Regression tests for observation valid_to persistence (schema v23 and later)."""

from __future__ import annotations

import sqlite3
import sys
import tempfile
import threading
import types
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.config import DEFAULT_CONFIG
from core.doctor import EXPECTED_SCHEMA_VERSION
from core.extraction import ObservationResolver, approve_observation
from core.preview import _provider_class
from core.store import SCHEMA_VERSION, MemoryStore

FUTURE = "2030-01-01T00:00:00+00:00"
OTHER_FUTURE = "2031-06-15T12:30:00+00:00"
TARGET_FUTURE = "2032-03-04T05:06:07+00:00"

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
V20_TABLES = (
    "pipeline_runs",
    "session_learnings",
    "session_learning_watermarks",
    "conflict_resolutions",
)
V21_TABLES = ("retrieval_feedback",)


def _columns(store: MemoryStore, table: str) -> set[str]:
    return {
        row["name"]
        for row in store._conn.execute(f"PRAGMA table_info({table})")
    }


def _downgrade_to_v18(db_path: Path) -> None:
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("PRAGMA foreign_keys=OFF")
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
                f"INSERT INTO fact_links ({link_columns}) "
                f"VALUES ({placeholders})",
                tuple(row[key] for key in link_columns.split(", ")),
            )
        for table in V20_TABLES:
            conn.execute(f"DROP TABLE IF EXISTS {table}")
        for column in (
            "resolved_at",
            "resolved_by",
            "resolution_reason",
            "valid_to",
        ):
            try:
                conn.execute(
                    f"ALTER TABLE observations DROP COLUMN {column}"
                )
            except sqlite3.OperationalError:
                pass
        for table in V21_TABLES:
            conn.execute(f"DROP TABLE IF EXISTS {table}")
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
        try:
            conn.execute("ALTER TABLE observations DROP COLUMN memory_kind")
        except sqlite3.OperationalError:
            pass
        conn.execute(
            "DELETE FROM schema_migrations "
            "WHERE version IN (19, 20, 21, 22, 23, 24)"
        )
        conn.execute("PRAGMA user_version=18")
        conn.execute("UPDATE meta SET value='18' WHERE key='schema_version'")
        conn.commit()
    finally:
        conn.close()


def _make_provider(store: MemoryStore):
    module = _provider_class()
    provider = object.__new__(module)
    provider._store = store
    provider._sessions = None
    provider._home = store.db_path.parent
    provider._peer_id = "local-user"
    provider._workspace_id = "hermes"
    provider._scope_id = ""
    provider._active_scope = ""
    provider._scope_auto_resolved = False
    provider._config = dict(DEFAULT_CONFIG)
    provider._session_id = "s1"
    provider._embedding_index = None
    provider._embedder = None
    provider._embedding_lock = threading.Lock()
    provider._embedding_failures = 0
    provider._embedding_circuit_open_until = 0.0
    provider._embedding_last_error = ""
    provider._last_recall_count = 0
    provider._llm = types.SimpleNamespace(model="fake-model")
    provider._resolver = ObservationResolver(store)
    provider._stopping = threading.Event()
    provider._embedding_workers = set()
    provider._embedding_workers_lock = threading.Lock()
    provider._embedding_slots = None
    return provider


class ObservationValidToSchemaTests(unittest.TestCase):
    def test_fresh_database_is_v24_with_observation_valid_to(self) -> None:
        self.assertEqual(SCHEMA_VERSION, 24)
        self.assertEqual(EXPECTED_SCHEMA_VERSION, 24)
        with tempfile.TemporaryDirectory(prefix="lm-obs-v24-") as tmp:
            store = MemoryStore(Path(tmp) / "memory.db")
            try:
                self.assertEqual(store.schema_version(), 24)
                self.assertEqual(
                    store._conn.execute("PRAGMA user_version").fetchone()[0],
                    24,
                )
                self.assertEqual(
                    store._conn.execute(
                        "SELECT value FROM meta WHERE key='schema_version'"
                    ).fetchone()[0],
                    "24",
                )
                self.assertIn("valid_to", _columns(store, "observations"))
                self.assertEqual(
                    store._conn.execute(
                        "SELECT COUNT(*) FROM schema_migrations "
                        "WHERE version = 23"
                    ).fetchone()[0],
                    1,
                )
            finally:
                store.close()

    def test_v22_database_migrates_additively_and_preserves_rows(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-obs-v22-") as tmp:
            db_path = Path(tmp) / "memory.db"
            store = MemoryStore(db_path)
            observation = store.add_observation(
                "s1", "Existing observation keeps its row"
            )
            store.close()

            conn = sqlite3.connect(db_path)
            try:
                conn.execute("ALTER TABLE observations DROP COLUMN valid_to")
                conn.execute("DELETE FROM schema_migrations WHERE version = 23")
                conn.execute("PRAGMA user_version=22")
                conn.execute(
                    "UPDATE meta SET value='22' WHERE key='schema_version'"
                )
                conn.commit()
                columns = {
                    row[1]
                    for row in conn.execute("PRAGMA table_info(observations)")
                }
                self.assertNotIn("valid_to", columns)
            finally:
                conn.close()

            reopened = MemoryStore(db_path)
            try:
                self.assertEqual(reopened.schema_version(), 24)
                self.assertIn("valid_to", _columns(reopened, "observations"))
                row = reopened.get_observation(int(observation["id"]))
                self.assertIsNotNone(row)
                self.assertEqual(
                    row["text"], "Existing observation keeps its row"
                )
                self.assertIsNone(row["valid_to"])
                self.assertEqual(
                    reopened._conn.execute(
                        "SELECT COUNT(*) FROM schema_migrations "
                        "WHERE version = 23"
                    ).fetchone()[0],
                    1,
                )
                self.assertEqual(reopened.quick_check(), "ok")
            finally:
                reopened.close()

            second = MemoryStore(db_path)
            try:
                self.assertEqual(second.schema_version(), 24)
                self.assertEqual(
                    second._conn.execute(
                        "SELECT COUNT(*) FROM schema_migrations "
                        "WHERE version = 23"
                    ).fetchone()[0],
                    1,
                )
                self.assertIsNone(
                    second.get_observation(int(observation["id"]))["valid_to"]
                )
            finally:
                second.close()

    def test_full_v18_to_v24_chain_preserves_rows_and_keeps_old_null(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-obs-chain-") as tmp:
            db_path = Path(tmp) / "memory.db"
            store = MemoryStore(db_path)
            fact = store.add_fact("v18 fact survives", category="project")
            observation = store.add_observation(
                "s1", "v18 observation survives", valid_to=FUTURE
            )
            store.close()

            _downgrade_to_v18(db_path)
            conn = sqlite3.connect(db_path)
            try:
                self.assertEqual(
                    conn.execute("PRAGMA user_version").fetchone()[0], 18
                )
                columns = {
                    row[1]
                    for row in conn.execute("PRAGMA table_info(observations)")
                }
                self.assertNotIn("valid_to", columns)
            finally:
                conn.close()

            reopened = MemoryStore(db_path)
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
                    [int(row["id"]) for row in reopened.search("survives")],
                    [int(fact["id"])],
                )
                row = reopened.get_observation(int(observation["id"]))
                self.assertIsNotNone(row)
                self.assertEqual(row["text"], "v18 observation survives")
                self.assertIsNone(row["valid_to"])
                self.assertEqual(reopened.quick_check(), "ok")
            finally:
                reopened.close()


class ObservationValidToStoreTests(unittest.TestCase):
    def test_add_observation_round_trips_normalized_valid_to(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-obs-store-") as tmp:
            store = MemoryStore(Path(tmp) / "memory.db")
            try:
                observation = store.add_observation(
                    "s1",
                    "Conference talk on 2030-01-02",
                    type="event",
                    valid_to=FUTURE,
                )
                self.assertEqual(observation["valid_to"], FUTURE)
                row = store.get_observation(int(observation["id"]))
                self.assertIsNotNone(row)
                self.assertEqual(row["valid_to"], FUTURE)
                stored = store._conn.execute(
                    "SELECT valid_to FROM observations WHERE id = ?",
                    (int(observation["id"]),),
                ).fetchone()[0]
                self.assertEqual(stored, FUTURE)

                date_only = store.add_observation(
                    "s1", "Date-only expiry", valid_to="2030-01-01"
                )
                self.assertEqual(date_only["valid_to"], FUTURE)

                offset = store.add_observation(
                    "s1",
                    "Offset expiry",
                    valid_to="2030-01-01T07:00:00+07:00",
                )
                self.assertEqual(offset["valid_to"], FUTURE)

                empty = store.add_observation(
                    "s1", "Empty expiry", valid_to="   "
                )
                self.assertIsNone(empty["valid_to"])
                none_value = store.add_observation(
                    "s1", "None expiry", valid_to=None
                )
                self.assertIsNone(none_value["valid_to"])
                rows = store.list_observations(limit=10)
                by_text = {row["text"]: row for row in rows}
                self.assertIsNone(by_text["Empty expiry"]["valid_to"])
                self.assertIsNone(by_text["None expiry"]["valid_to"])
            finally:
                store.close()

    def test_invalid_valid_to_raises_and_does_not_insert(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-obs-invalid-") as tmp:
            store = MemoryStore(Path(tmp) / "memory.db")
            try:
                with self.assertRaisesRegex(
                    ValueError, "invalid ISO-8601 timestamp: 'not-a-date'"
                ):
                    store.add_observation(
                        "s1", "Invalid expiry observation", valid_to="not-a-date"
                    )
                with self.assertRaisesRegex(
                    ValueError, "invalid ISO-8601 timestamp: 'not-a-date'"
                ):
                    store.add_fact("Invalid expiry fact", valid_to="not-a-date")
                self.assertEqual(store.count_observations(), 0)
                self.assertEqual(store.stats()["facts_active"], 0)
            finally:
                store.close()

    def test_pending_observation_approval_creates_fact_with_valid_to(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-obs-approve-") as tmp:
            store = MemoryStore(Path(tmp) / "memory.db")
            try:
                observation = store.add_observation(
                    "s1",
                    "Conference talk on 2030-01-02",
                    type="event",
                    confidence=0.95,
                    valid_to=FUTURE,
                )
                pending = store.get_observation(int(observation["id"]))
                self.assertIsNotNone(pending)
                self.assertEqual(pending["valid_to"], FUTURE)

                result = approve_observation(
                    store, pending, actor="tester"
                )
                self.assertEqual(result["status"], "created")
                fact = store.get_fact(int(result["fact_id"]))
                self.assertIsNotNone(fact)
                self.assertEqual(fact["valid_to"], FUTURE)
                row = store.get_observation(int(observation["id"]))
                self.assertEqual(row["status"], "accepted")
                self.assertEqual(
                    int(row["resolved_fact_id"]), int(result["fact_id"])
                )
            finally:
                store.close()

    def test_in_request_auto_accept_creates_fact_with_valid_to(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-obs-auto-") as tmp:
            store = MemoryStore(Path(tmp) / "memory.db")
            try:
                provider = _make_provider(store)
                observations = [
                    {
                        "text": "Auto-accepted event on 2030-01-02",
                        "type": "event",
                        "confidence": 0.95,
                        "evidence": "I have a talk on 2030-01-02",
                        "valid_to": FUTURE,
                    }
                ]
                with mock.patch.object(
                    provider,
                    "_extract_observations",
                    return_value=observations,
                ):
                    provider._handle_extract_job(
                        {
                            "session_id": "s1",
                            "user": "I have a talk on 2030-01-02",
                        },
                        {"attempts": 0, "max_attempts": 3},
                    )

                rows = store.list_observations(status="accepted")
                self.assertEqual(len(rows), 1)
                self.assertEqual(rows[0]["valid_to"], FUTURE)
                fact_id = int(rows[0]["resolved_fact_id"])
                fact = store.get_fact(fact_id)
                self.assertIsNotNone(fact)
                self.assertEqual(fact["valid_to"], FUTURE)
            finally:
                store.close()

    def test_merge_prefers_observation_valid_to_and_falls_back(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-obs-merge-") as tmp:
            store = MemoryStore(Path(tmp) / "memory.db")
            try:
                target = store.add_fact(
                    "Deployment target uses port 8080",
                    category="project",
                    valid_to=TARGET_FUTURE,
                )
                with_observation_expiry = store.add_observation(
                    "s1",
                    "Deployment target uses port 9090",
                    type="project",
                    conflicts_with=int(target["id"]),
                    conflict_reason="similar",
                    valid_to=OTHER_FUTURE,
                )
                dry = store.merge_pending_observation(
                    int(with_observation_expiry["id"]),
                    "Deployment target uses port 9090, verified",
                    actor="tester",
                    dry_run=True,
                )
                self.assertTrue(dry["ok"])
                self.assertEqual(dry["merged_fact"]["valid_to"], OTHER_FUTURE)

                merged = store.merge_pending_observation(
                    int(with_observation_expiry["id"]),
                    "Deployment target uses port 9090, verified",
                    actor="tester",
                )
                self.assertTrue(merged["ok"])
                merged_fact = store.get_fact(int(merged["fact_id"]))
                self.assertIsNotNone(merged_fact)
                self.assertEqual(merged_fact["valid_to"], OTHER_FUTURE)

                target_two = store.add_fact(
                    "Primary database is PostgreSQL",
                    category="project",
                    valid_to=TARGET_FUTURE,
                )
                without_observation_expiry = store.add_observation(
                    "s1",
                    "Primary database is PostgreSQL 16",
                    type="project",
                    conflicts_with=int(target_two["id"]),
                    conflict_reason="similar",
                )
                merged_two = store.merge_pending_observation(
                    int(without_observation_expiry["id"]),
                    "Primary database is PostgreSQL 16, verified",
                    actor="tester",
                )
                self.assertTrue(merged_two["ok"])
                merged_two_fact = store.get_fact(int(merged_two["fact_id"]))
                self.assertIsNotNone(merged_two_fact)
                self.assertEqual(
                    merged_two_fact["valid_to"], TARGET_FUTURE
                )
            finally:
                store.close()


if __name__ == "__main__":
    unittest.main()
