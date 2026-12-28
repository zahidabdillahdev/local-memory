"""Schema v24 provenance and memory-kind columns."""

from __future__ import annotations

import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.choices import (
    FACT_MEMORY_KINDS,
    MEMORY_KINDS,
    PROVENANCE_KINDS,
    memory_kind_for_category,
    normalize_memory_kind,
    normalize_provenance_kind,
    provenance_kind_for_source,
)
from core.doctor import EXPECTED_SCHEMA_VERSION
from core.portability import import_export, write_export
from core.retrieval import fact_evidence_metadata
from core.store import SCHEMA_VERSION, MemoryStore

PROVENANCE_COLUMNS = (
    "memory_kind",
    "provenance_kind",
    "source_span_start",
    "source_span_end",
    "derived_from",
)


def _columns(store: MemoryStore, table: str) -> set[str]:
    return {
        row["name"]
        for row in store._conn.execute(f"PRAGMA table_info({table})")
    }


def _downgrade_to_v23(db_path: Path) -> None:
    conn = sqlite3.connect(db_path)
    try:
        conn.execute("DROP INDEX IF EXISTS idx_facts_kind")
        for column in PROVENANCE_COLUMNS:
            conn.execute(f"ALTER TABLE facts DROP COLUMN {column}")
        conn.execute("ALTER TABLE observations DROP COLUMN memory_kind")
        conn.execute("DELETE FROM schema_migrations WHERE version = 24")
        conn.execute("PRAGMA user_version=23")
        conn.execute("UPDATE meta SET value='23' WHERE key='schema_version'")
        conn.commit()
    finally:
        conn.close()


class VocabularyTests(unittest.TestCase):
    def test_vocabularies_are_closed_and_normalised(self) -> None:
        self.assertEqual(
            MEMORY_KINDS,
            ("identity", "knowledge", "context", "instruction", "uncertainty"),
        )
        self.assertEqual(
            FACT_MEMORY_KINDS,
            ("identity", "knowledge", "context", "instruction"),
        )
        self.assertIn("document", PROVENANCE_KINDS)
        self.assertEqual(normalize_memory_kind(" IDENTITY "), "identity")
        self.assertEqual(normalize_memory_kind("unknown"), "knowledge")
        self.assertEqual(normalize_memory_kind("", default="context"), "context")
        self.assertEqual(normalize_provenance_kind("document"), "document")
        self.assertEqual(normalize_provenance_kind("unknown"), "")
        self.assertEqual(memory_kind_for_category("user_pref"), "instruction")
        self.assertEqual(memory_kind_for_category("project"), "knowledge")
        self.assertEqual(
            provenance_kind_for_source("builtin-memory"), "document"
        )
        self.assertEqual(provenance_kind_for_source("builtin-import"), "document")
        self.assertEqual(provenance_kind_for_source("cli"), "upsert")
        self.assertEqual(provenance_kind_for_source("llm-extraction"), "turn")
        self.assertEqual(provenance_kind_for_source("something-else"), "turn")


class ProvenanceSchemaTests(unittest.TestCase):
    def test_fresh_database_is_v24_with_provenance_columns(self) -> None:
        self.assertEqual(SCHEMA_VERSION, 24)
        self.assertEqual(EXPECTED_SCHEMA_VERSION, 24)
        with tempfile.TemporaryDirectory(prefix="lm-prov-v24-") as tmp:
            store = MemoryStore(Path(tmp) / "memory.db")
            try:
                self.assertEqual(store.schema_version(), 24)
                facts_columns = _columns(store, "facts")
                for column in PROVENANCE_COLUMNS:
                    self.assertIn(column, facts_columns)
                self.assertIn("memory_kind", _columns(store, "observations"))
                index = store._conn.execute(
                    "SELECT name FROM sqlite_master WHERE type = 'index' "
                    "AND name = 'idx_facts_kind'"
                ).fetchone()
                self.assertIsNotNone(index)
            finally:
                store.close()

    def test_v23_database_backfills_provenance_and_memory_kind(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-prov-v23-") as tmp:
            db_path = Path(tmp) / "memory.db"
            store = MemoryStore(db_path)
            pref = store.add_fact(
                "User prefers terse answers",
                category="user_pref",
                source="llm-extraction",
            )
            doc = store.add_fact(
                "Deploy runbook lives in the ops repo",
                category="project",
                source="builtin-memory",
            )
            cli = store.add_fact(
                "Rollback is one command",
                category="decision",
                source="cli",
                trust_tier="human_direct",
            )
            event = store.add_fact(
                "Standup moved to Tuesday",
                category="event",
                source="agent",
            )
            observation = store.add_observation("s1", "Pending observation")
            store.close()

            _downgrade_to_v23(db_path)
            conn = sqlite3.connect(db_path)
            try:
                self.assertEqual(
                    conn.execute("PRAGMA user_version").fetchone()[0], 23
                )
                self.assertNotIn("memory_kind", _columns_conn(conn, "facts"))
                self.assertNotIn(
                    "memory_kind", _columns_conn(conn, "observations")
                )
            finally:
                conn.close()

            reopened = MemoryStore(db_path)
            try:
                self.assertEqual(reopened.schema_version(), 24)
                expected = {
                    int(pref["id"]): ("instruction", "turn"),
                    int(doc["id"]): ("knowledge", "document"),
                    int(cli["id"]): ("knowledge", "upsert"),
                    int(event["id"]): ("knowledge", "turn"),
                }
                for fact_id, (kind, provenance) in expected.items():
                    row = reopened.get_fact(fact_id)
                    self.assertIsNotNone(row)
                    self.assertEqual(row["memory_kind"], kind, fact_id)
                    self.assertEqual(row["provenance_kind"], provenance, fact_id)
                    self.assertIsNone(row["source_span_start"], fact_id)
                    self.assertIsNone(row["source_span_end"], fact_id)
                    self.assertEqual(row["derived_from"], "[]", fact_id)
                stored_observation = reopened.get_observation(
                    int(observation["id"])
                )
                self.assertIsNotNone(stored_observation)
                self.assertEqual(stored_observation["memory_kind"], "")
                self.assertEqual(
                    reopened._conn.execute(
                        "SELECT COUNT(*) FROM schema_migrations "
                        "WHERE version = 24"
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
                        "WHERE version = 24"
                    ).fetchone()[0],
                    1,
                )
                self.assertEqual(
                    second.get_fact(int(pref["id"]))["memory_kind"],
                    "instruction",
                )
            finally:
                second.close()

    def test_add_fact_stores_explicit_provenance_fields(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-prov-explicit-") as tmp:
            store = MemoryStore(Path(tmp) / "memory.db")
            try:
                explicit = store.add_fact(
                    "Explicit provenance fact",
                    category="project",
                    source="llm-extraction",
                    memory_kind="context",
                    provenance_kind="document",
                    source_span_start=10,
                    source_span_end=25,
                    derived_from=[3, 4, 3],
                )
                row = store.get_fact(int(explicit["id"]))
                self.assertEqual(row["memory_kind"], "context")
                self.assertEqual(row["provenance_kind"], "document")
                self.assertEqual(row["source_span_start"], 10)
                self.assertEqual(row["source_span_end"], 25)
                self.assertEqual(row["derived_from"], "[3, 4]")

                derived = store.add_fact(
                    "Default provenance fact",
                    category="user_pref",
                    source="llm-extraction",
                )
                row = store.get_fact(int(derived["id"]))
                self.assertEqual(row["memory_kind"], "instruction")
                self.assertEqual(row["provenance_kind"], "turn")
                self.assertIsNone(row["source_span_start"])
                self.assertIsNone(row["source_span_end"])
                self.assertEqual(row["derived_from"], "[]")

                normalised = store.add_fact(
                    "Invalid values fall back",
                    category="project",
                    source="cli",
                    memory_kind="not-a-kind",
                    provenance_kind="not-a-provenance",
                    source_span_start=20,
                    source_span_end=5,
                )
                row = store.get_fact(int(normalised["id"]))
                self.assertEqual(row["memory_kind"], "knowledge")
                self.assertEqual(row["provenance_kind"], "turn")
                self.assertIsNone(row["source_span_start"])
                self.assertIsNone(row["source_span_end"])
            finally:
                store.close()

    def test_add_observation_keeps_memory_kind(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-prov-obs-") as tmp:
            store = MemoryStore(Path(tmp) / "memory.db")
            try:
                observation = store.add_observation(
                    "s1", "Temporary working context", memory_kind="context"
                )
                self.assertEqual(observation["memory_kind"], "context")
                row = store.get_observation(int(observation["id"]))
                self.assertEqual(row["memory_kind"], "context")
                plain = store.add_observation("s1", "Plain observation")
                self.assertEqual(plain["memory_kind"], "")
            finally:
                store.close()

    def test_evidence_metadata_exposes_provenance_fields(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-prov-evidence-") as tmp:
            store = MemoryStore(Path(tmp) / "memory.db")
            try:
                created = store.add_fact(
                    "Evidence metadata fact",
                    category="project",
                    source="llm-extraction",
                    memory_kind="context",
                    provenance_kind="document",
                    source_span_start=4,
                    source_span_end=12,
                )
                row = store.get_fact(int(created["id"]))
                evidence = fact_evidence_metadata(row)
                self.assertEqual(evidence["memory_kind"], "context")
                self.assertEqual(evidence["provenance_kind"], "document")
                self.assertEqual(evidence["source_span_start"], 4)
                self.assertEqual(evidence["source_span_end"], 12)
            finally:
                store.close()

    def test_export_import_round_trip_keeps_provenance(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-prov-port-") as tmp:
            home = Path(tmp)
            store = MemoryStore(home / "source.db")
            try:
                store.add_fact(
                    "Portable provenance fact",
                    category="decision",
                    source="llm-extraction",
                    memory_kind="context",
                    provenance_kind="document",
                    source_span_start=7,
                    source_span_end=19,
                    derived_from=[1, 2],
                )
                export_path = home / "export.jsonl"
                write_export(
                    store,
                    export_path,
                    output_format="jsonl",
                    include_deleted=True,
                    include_learnings=False,
                )
            finally:
                store.close()

            target = MemoryStore(home / "target.db")
            try:
                summary = import_export(target, export_path)
                self.assertTrue(summary.get("ok"), summary)
                rows = target.list_active_facts(limit=50)
                self.assertEqual(len(rows), 1)
                row = rows[0]
                self.assertEqual(row["text"], "Portable provenance fact")
                self.assertEqual(row["memory_kind"], "context")
                self.assertEqual(row["provenance_kind"], "document")
                self.assertEqual(row["source_span_start"], 7)
                self.assertEqual(row["source_span_end"], 19)
                self.assertEqual(row["derived_from"], "[1, 2]")
            finally:
                target.close()


def _columns_conn(conn: sqlite3.Connection, table: str) -> set[str]:
    return {row[1] for row in conn.execute(f"PRAGMA table_info({table})")}


if __name__ == "__main__":
    unittest.main()
