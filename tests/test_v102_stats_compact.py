"""v1.0.2: stats overview and safe compact maintenance CLI commands."""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import core.cli as cli  # noqa: E402
from core.sessions import SessionRecall  # noqa: E402
from core.store import MemoryStore, pack_vector  # noqa: E402


def run_cli(home: Path, *argv: str) -> tuple[int, str, str]:
    parser = argparse.ArgumentParser(prog="hermes")
    subs = parser.add_subparsers()
    lm = subs.add_parser("local-memory")
    cli.register_cli(lm)
    args = parser.parse_args(["local-memory", *argv])
    stdout, stderr = io.StringIO(), io.StringIO()
    with mock.patch.object(cli, "_home", return_value=home):
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            code = args.func(args)
    return code, stdout.getvalue(), stderr.getvalue()


def _populate(home: Path) -> dict[str, int]:
    store = MemoryStore(home / "local_memory.db")
    sessions = SessionRecall(store.db_path, store=store)
    try:
        f1 = store.add_fact(
            "Deploy rollback uses blue-green with a verified drill",
            category="project",
            scope_id="",
        )
        f2 = store.add_fact(
            "Never run destructive migrations without a backup",
            category="decision",
            scope_id="project:alpha",
        )
        f3 = store.add_fact(
            "Agent alpha note", category="general", scope_id="agent:alpha"
        )
        old = store.add_fact("Old temporary fact", category="general")
        store.add_fact(
            "Replacement fact", category="general", supersedes_id=old["id"]
        )
        linked = store.add_fact("Linked global fact", category="general")
        store.add_link(int(f1["id"]), int(linked["id"]), relation="related")
        store._conn.execute(
            "UPDATE facts SET recall_count = 5 WHERE id = ?", (int(f1["id"]),)
        )
        for owner_id in (int(f1["id"]), int(f2["id"]), int(f3["id"]), 999999):
            store._conn.execute(
                "INSERT OR REPLACE INTO embeddings "
                "(owner_type, owner_id, model, dim, vector, norm, created_at) "
                "VALUES ('fact', ?, 'test-model', 8, ?, 0, '2026-01-01T00:00:00')",
                (str(owner_id), pack_vector([0.0] * 8)),
            )
        store.record_feedback(int(f1["id"]), "helpful", query="deploy")
        store.record_feedback(int(f2["id"]), "harmful", query="migrations")
        store.record_feedback(int(f2["id"]), "stale", query="old")
        store.archive_turn(
            "sess-1", "how should we deploy?", "use blue-green", turn_id="turn-1"
        )
        sessions.upsert_summary(
            "sess-1", "Deploy summary", title="Deploy", topics="deploy"
        )
        return {
            "f1": int(f1["id"]),
            "f2": int(f2["id"]),
            "f3": int(f3["id"]),
            "old": int(old["id"]),
        }
    finally:
        sessions.close()
        store.close()


class StatsCommandTests(unittest.TestCase):
    def test_stats_empty_db_json_and_human(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-v102-stats-empty-") as tmp:
            home = Path(tmp)
            MemoryStore(home / "local_memory.db").close()
            code, out, err = run_cli(home, "stats", "--json")
            self.assertEqual(code, 0, err)
            data = json.loads(out)
            self.assertTrue(data["ok"])
            self.assertEqual(data["db"]["schema_version"], 23)
            self.assertTrue(data["db"]["journal_mode"])
            self.assertTrue(data["db"]["permissions_secure"])
            self.assertGreater(data["db"]["size_bytes"], 0)
            self.assertEqual(data["memory"]["facts_active"], 0)
            self.assertEqual(data["retrieval"]["embeddings"], 0)
            self.assertEqual(data["memory"]["scopes"], [])

            code, out, err = run_cli(home, "stats")
            self.assertEqual(code, 0, err)
            self.assertIn("local-memory stats", out)
            self.assertIn("Storage & schema", out)
            self.assertIn("schema        v23", out)
            self.assertIn("Memory", out)
            self.assertIn("Retrieval & embeddings", out)

    def test_stats_populated_db_breakdown(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-v102-stats-full-") as tmp:
            home = Path(tmp)
            ids = _populate(home)
            code, out, err = run_cli(home, "stats", "--json")
            self.assertEqual(code, 0, err)
            data = json.loads(out)
            memory = data["memory"]
            self.assertEqual(memory["facts_total"], 6)
            self.assertEqual(memory["facts_active"], 5)
            self.assertEqual(memory["facts_deprecated"], 1)
            self.assertEqual(memory["graph_edges"], 1)
            self.assertGreaterEqual(memory["events"], 1)
            self.assertEqual(memory["session_summaries"], 1)
            retrieval = data["retrieval"]
            self.assertEqual(retrieval["embeddings"], 4)
            # Semantic recall is off by default: stale vectors stay visible
            # but are not counted as coverage.
            self.assertEqual(retrieval["embedding_coverage"], 0.0)
            self.assertEqual(retrieval["coverage_status"], "semantic_off")
            self.assertEqual(retrieval["inactive_vectors"], 4)
            self.assertEqual(
                retrieval["embedding_coverage_detail"]["coverage_status"],
                "semantic_off",
            )
            self.assertEqual(retrieval["feedback"]["helpful"], 1)
            self.assertEqual(retrieval["feedback"]["harmful"], 1)
            self.assertEqual(retrieval["feedback"]["stale"], 1)
            self.assertEqual(retrieval["top_recalled"][0]["id"], ids["f1"])
            self.assertEqual(retrieval["top_recalled"][0]["recall_count"], 5)
            scope_ids = [item["scope_id"] for item in memory["scopes"]]
            self.assertIn("project:alpha", scope_ids)
            self.assertIn("agent:alpha", scope_ids)
            for scope in memory["scopes"]:
                self.assertIn(
                    scope["kind"], {"global", "project", "agent", "task"}
                )

            code, out, err = run_cli(home, "stats")
            self.assertEqual(code, 0, err)
            self.assertIn("facts         5 active / 6 total / 1 deprecated", out)
            self.assertIn("semantic off; coverage 0.0%", out)
            self.assertIn("blue-green", out)

    def test_stats_does_not_import_heavy_modules(self) -> None:
        script = r'''
import argparse, contextlib, io, json, sys, tempfile
from pathlib import Path
sys.path.insert(0, ".")
import core.cli as cli
home = Path(tempfile.mkdtemp(prefix="lm-v102-light-"))
parser = argparse.ArgumentParser(prog="hermes")
subs = parser.add_subparsers(); lm = subs.add_parser("local-memory"); cli.register_cli(lm)
from unittest import mock
for argv in (["stats", "--json"], ["stats"], ["compact", "--dry-run", "--json"]):
    args = parser.parse_args(["local-memory", *argv])
    with mock.patch.object(cli, "_home", return_value=home):
        with contextlib.redirect_stdout(io.StringIO()):
            args.func(args)
heavy = ("torch", "transformers", "sentence_transformers", "numpy", "textual", "rich")
print(json.dumps([name for name in heavy if name in sys.modules]))
'''
        completed = subprocess.run(
            [sys.executable, "-c", script],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            timeout=60,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr[-2000:])
        self.assertEqual(json.loads(completed.stdout.strip().splitlines()[-1]), [])


class CompactCommandTests(unittest.TestCase):
    def _orphan_count(self, home: Path) -> int:
        connection = sqlite3.connect(home / "local_memory.db")
        try:
            return int(
                connection.execute(
                    "SELECT COUNT(*) FROM embeddings WHERE owner_type = 'fact' "
                    "AND CAST(owner_id AS INTEGER) NOT IN (SELECT id FROM facts)"
                ).fetchone()[0]
            )
        finally:
            connection.close()

    def test_compact_dry_run_does_not_mutate(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-v102-compact-dry-") as tmp:
            home = Path(tmp)
            _populate(home)
            self.assertEqual(self._orphan_count(home), 1)
            code, out, err = run_cli(home, "compact", "--dry-run", "--json")
            self.assertEqual(code, 0, err)
            report = json.loads(out)
            self.assertTrue(report["dry_run"])
            self.assertEqual(report["orphaned_embeddings"], 1)
            self.assertEqual(report["orphaned_embeddings_removed"], 0)
            self.assertEqual(report["fts_optimized"], 0)
            self.assertFalse(report["vacuumed"])
            self.assertEqual(self._orphan_count(home), 1)

    def test_compact_removes_orphans_and_optimizes_fts(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-v102-compact-run-") as tmp:
            home = Path(tmp)
            _populate(home)
            code, out, err = run_cli(home, "compact", "--json")
            self.assertEqual(code, 0, err)
            report = json.loads(out)
            self.assertFalse(report["dry_run"])
            self.assertEqual(report["orphaned_embeddings_removed"], 1)
            self.assertGreaterEqual(report["fts_optimized"], 1)
            self.assertIn("before_bytes", report)
            self.assertIn("after_bytes", report)
            self.assertIn("saved_bytes", report)
            self.assertFalse(report["vacuumed"])
            self.assertEqual(self._orphan_count(home), 0)
            for key in (
                "before_bytes",
                "after_bytes",
                "saved_bytes",
                "orphaned_embeddings_removed",
                "fts_optimized",
                "vacuumed",
            ):
                self.assertIn(key, report)

    def test_compact_vacuum_and_human_output(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-v102-compact-vac-") as tmp:
            home = Path(tmp)
            _populate(home)
            code, out, err = run_cli(home, "compact", "--vacuum", "--json")
            self.assertEqual(code, 0, err)
            report = json.loads(out)
            self.assertTrue(report["vacuumed"])
            code, out, err = run_cli(home, "compact", "--dry-run")
            self.assertEqual(code, 0, err)
            self.assertIn("local-memory compact (dry-run)", out)
            self.assertIn("orphans", out)

    def test_compact_survives_locked_database(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-v102-compact-lock-") as tmp:
            home = Path(tmp)
            _populate(home)
            locker = sqlite3.connect(home / "local_memory.db", timeout=0)
            try:
                locker.execute("BEGIN EXCLUSIVE")
                code, out, err = run_cli(home, "compact", "--vacuum", "--json")
            finally:
                locker.rollback()
                locker.close()
            self.assertIn(code, (0, 1))
            report = json.loads(out)
            self.assertFalse(report["vacuumed"])
            self.assertTrue(report["errors"] or report["ok"])


if __name__ == "__main__":
    unittest.main()
