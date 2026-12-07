"""QC: SQL identifier validation and malformed FTS5 query resilience."""

from __future__ import annotations

import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.sessions import SessionRecall  # noqa: E402
from core.store import (  # noqa: E402
    MemoryStore,
    _safe_sql_identifier,
    _scope_predicate,
)


class SqlIdentifierSafetyTests(unittest.TestCase):
    def test_safe_identifier_rejects_injection_shapes(self) -> None:
        for value in (
            "facts; DROP TABLE facts",
            "facts--",
            "../facts",
            "facts name",
            "",
            "facts)",
            "f.scope_id",
        ):
            with self.assertRaises(ValueError, msg=value):
                _safe_sql_identifier(value)

    def test_scope_predicate_rejects_malicious_column(self) -> None:
        for column in ("scope_id; DROP TABLE facts", "scope_id--", "a.b.c"):
            with self.assertRaises(ValueError, msg=column):
                _scope_predicate(column, scope_ids=[""])

    def test_ensure_column_rejects_malicious_identifiers(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-qc-sql-") as tmp:
            store = MemoryStore(Path(tmp) / "memory.db")
            try:
                with self.assertRaises(ValueError):
                    store._ensure_column("facts; DROP TABLE facts", "x", "TEXT")
                with self.assertRaises(ValueError):
                    store._ensure_column("facts", "x; DROP TABLE facts", "TEXT")
            finally:
                store.close()

    def test_ensure_fts_rejects_unknown_table(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-qc-ftsid-") as tmp:
            db = Path(tmp) / "memory.db"
            store = MemoryStore(db)
            sessions = SessionRecall(db, store=store)
            try:
                with self.assertRaises(ValueError):
                    sessions._ensure_fts("events_fts; DROP TABLE facts", "m")
            finally:
                sessions.close()
                store.close()

    def test_user_values_are_parameterized(self) -> None:
        payload = "'; DROP TABLE facts; --"
        with tempfile.TemporaryDirectory(prefix="lm-qc-param-") as tmp:
            db = Path(tmp) / "memory.db"
            store = MemoryStore(db)
            try:
                fact = store.add_fact(payload, category="general")
                self.assertEqual(store.get_fact(int(fact["id"]))["text"], payload)
                hits = store.search("DROP TABLE facts", limit=5)
                self.assertTrue(any(int(row["id"]) == int(fact["id"]) for row in hits))
                self.assertTrue(store._table_exists("facts"))
            finally:
                store.close()

class FtsQueryResilienceTests(unittest.TestCase):
    NASTY_QUERIES = (
        '"unmatched quote',
        "AND OR NOT NEAR",
        "NEAR(foo bar)",
        "NEAR(deploy backup, 5)",
        "!!! ??? ...",
        '""',
        '"',
        "'",
        "deploy AND",
        'deploy OR "',
        "deploy NOT backup",
        "deploy^2",
        "title:deploy",
        "deploy:",
        "*",
        "%",
        "_",
        "\\",
        "deploy\\",
        "\x00deploy",
        "deploy\x00rollback",
        "😀🚀",
        "🚀 deploy 😀",
        "- + * ( ) { } [ ]",
        "deploy\u2028backup",
        "a" * 5000,
    )

    def test_malformed_queries_never_raise_sqlite_operational_error(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-qc-fts-") as tmp:
            db = Path(tmp) / "memory.db"
            store = MemoryStore(db)
            sessions = SessionRecall(db, store=store)
            try:
                store.add_fact(
                    "Deploy rollback uses blue-green", category="project"
                )
                store.add_fact(
                    "Never run destructive migrations without backup",
                    category="decision",
                )
                store.archive_turn(
                    "s1", "how should we deploy?", "use blue-green", turn_id="t1"
                )
                sessions.upsert_summary(
                    "s1", "Deploy discussion summary", title="Deploy", topics="deploy"
                )
                for query in self.NASTY_QUERIES:
                    calls = (
                        lambda q=query: store.search(q, limit=5),
                        lambda q=query: store.search_hybrid(q, limit=5),
                        lambda q=query: store.search_turn_chunks(q, limit=5),
                        lambda q=query: sessions.search_events(q, limit=5),
                        lambda q=query: sessions.search_summaries(q, limit=5),
                    )
                    for call in calls:
                        try:
                            call()
                        except sqlite3.OperationalError as exc:  # pragma: no cover
                            self.fail(f"query {query!r} raised {exc}")
            finally:
                sessions.close()
                store.close()

if __name__ == "__main__":
    unittest.main()
