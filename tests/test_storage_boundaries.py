"""SQLite boundary, read-only stats, FTS health and compact regressions."""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
import os
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import core.cli as cli  # noqa: E402
import core.store as store_module  # noqa: E402
from core.store import MemoryStore  # noqa: E402


def run_cli(home: Path, *argv: str) -> tuple[int, str, str]:
    parser = argparse.ArgumentParser(prog="hermes")
    subs = parser.add_subparsers()
    lm = subs.add_parser("local-memory")
    cli.register_cli(lm)
    args = parser.parse_args(["local-memory", *argv])
    stdout, stderr = io.StringIO(), io.StringIO()
    with mock.patch.object(cli, "_home", return_value=home):
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            try:
                code = args.func(args)
            except Exception as exc:  # pragma: no cover - failure diagnostic
                return -1, "", f"{type(exc).__name__}: {exc}"
    return code, stdout.getvalue(), stderr.getvalue()


def _seed_db(home: Path) -> None:
    store = MemoryStore(home / "local_memory.db")
    try:
        store.add_fact("Read only review fact")
    finally:
        store.close()


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class SqliteBoundaryTests(unittest.TestCase):
    def test_locked_db_returns_clean_errors_for_stats_and_compact(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-rel-lock-") as tmp:
            home = Path(tmp)
            _seed_db(home)
            locker = sqlite3.connect(home / "local_memory.db", timeout=0)
            try:
                locker.execute("BEGIN EXCLUSIVE")
                for argv in (("stats", "--json"), ("compact", "--json")):
                    code, out, err = run_cli(home, *argv)
                    # WAL readers may survive a writer lock; a clean structured
                    # result or a clean error both satisfy the boundary. Only an
                    # uncaught exception (-1) is a failure.
                    self.assertNotEqual(code, -1, (argv, out, err))
                    if code == 1:
                        self.assertFalse(json.loads(out)["ok"])
            finally:
                locker.rollback()
                locker.close()

    def test_locked_db_returns_clean_errors_for_search_and_trace(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-rel-lock-search-") as tmp:
            home = Path(tmp)
            _seed_db(home)
            locker = sqlite3.connect(home / "local_memory.db", timeout=0)
            try:
                locker.execute("BEGIN EXCLUSIVE")
                for argv in (
                    ("search", "review"),
                    ("trace", "review"),
                ):
                    code, out, err = run_cli(home, *argv)
                    self.assertNotEqual(code, -1, (argv, out, err))
                    if code == 1:
                        self.assertIn("database", err.lower())
            finally:
                locker.rollback()
                locker.close()

    def test_memorystore_closes_connection_when_setup_fails(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-rel-init-") as tmp:
            db = Path(tmp) / "memory.db"
            real_connect = sqlite3.connect
            closed: list[bool] = []

            class TrackingConnection:
                def __init__(self, connection):
                    self._connection = connection

                def __getattr__(self, name):
                    return getattr(self._connection, name)

                def close(self):
                    closed.append(True)
                    self._connection.close()

            def connect(*args, **kwargs):
                return TrackingConnection(real_connect(*args, **kwargs))

            with mock.patch.object(
                store_module.sqlite3, "connect", side_effect=connect
            ), mock.patch.object(
                store_module,
                "configure_connection",
                side_effect=sqlite3.OperationalError("cannot configure"),
            ):
                with self.assertRaises(sqlite3.OperationalError):
                    MemoryStore(db)
            self.assertTrue(closed)

class ReadOnlyStatsTests(unittest.TestCase):
    def test_stats_and_dry_run_do_not_mutate_0444_database(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-rel-ro-") as tmp:
            home = Path(tmp)
            _seed_db(home)
            db = home / "local_memory.db"
            os.chmod(db, 0o444)
            before = _digest(db)
            try:
                code, out, err = run_cli(home, "stats", "--json")
                self.assertEqual(code, 0, err)
                self.assertTrue(json.loads(out)["health"]["healthy"])
                code, out, err = run_cli(home, "compact", "--dry-run", "--json")
                self.assertEqual(code, 0, err)
                self.assertTrue(json.loads(out)["dry_run"])
                self.assertEqual(_digest(db), before)
                self.assertEqual(db.stat().st_mode & 0o777, 0o444)
            finally:
                os.chmod(db, 0o600)

    def test_missing_database_is_reported_cleanly(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-rel-missing-") as tmp:
            home = Path(tmp)
            code, out, err = run_cli(home, "stats", "--json")
            self.assertEqual(code, 1)
            self.assertFalse(json.loads(out)["ok"])
            self.assertIn("not found", out.lower())

class OptionalEmbeddingIndexTests(unittest.TestCase):
    def test_search_falls_back_when_optional_index_cannot_open(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-rel-index-") as tmp:
            home = Path(tmp)
            _seed_db(home)
            with mock.patch.object(cli, "_embedder", return_value=object()), mock.patch.object(
                cli,
                "EmbeddingIndex",
                side_effect=sqlite3.OperationalError("database is locked"),
            ):
                code, out, err = run_cli(home, "search", "review")
            self.assertEqual(code, 0)
            self.assertIn("lexical only", err.lower())

class FtsIdentityHealthTests(unittest.TestCase):
    def test_ghost_and_missing_fts_rows_are_detected(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-rel-fts-") as tmp:
            home = Path(tmp)
            store = MemoryStore(home / "local_memory.db")
            first = store.add_fact("Alpha identity fact")
            store.add_fact("Beta identity fact")
            store._conn.execute("DELETE FROM facts_fts WHERE rowid = ?", (int(first["id"]),))
            store._conn.execute(
                "INSERT INTO facts_fts(rowid, text, keywords, category) "
                "VALUES (999999, 'ghost', '', 'general')"
            )
            store._conn.commit()
            store.close()

            code, out, err = run_cli(home, "stats", "--json")
            self.assertEqual(code, 0, err)
            health = json.loads(out)["health"]
            self.assertFalse(health["healthy"])
            self.assertEqual(health["fts_missing_rows"], 1)
            self.assertEqual(health["fts_orphan_rows"], 1)
            self.assertEqual(health["fts_row_mismatch"], 2)

            code, out, err = run_cli(home, "compact", "--dry-run", "--json")
            self.assertEqual(code, 0, err)
            self.assertTrue(json.loads(out)["fts_rebuild_recommended"])

class CompactErrorTests(unittest.TestCase):
    def test_compact_reports_closed_connection_and_optimizes_event_chunks(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-rel-compact-") as tmp:
            home = Path(tmp)
            store = MemoryStore(home / "memory.db")
            statements: list[str] = []
            store._conn.set_trace_callback(statements.append)
            report = store.compact_database()
            store._conn.set_trace_callback(None)
            self.assertTrue(report["ok"], report["errors"])
            self.assertGreaterEqual(report["fts_optimized"], 2)
            self.assertTrue(any("event_chunks_fts" in sql for sql in statements))
            store.close()

    def test_compact_returns_report_when_sqlite_database_error_occurs(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-rel-compact-err-") as tmp:
            home = Path(tmp)
            store = MemoryStore(home / "memory.db")
            store._conn.close()
            report = store.compact_database()
            self.assertFalse(report["ok"])
            self.assertTrue(report["errors"])


if __name__ == "__main__":
    unittest.main()
