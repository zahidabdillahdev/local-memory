"""Read-only `stats.health` invariants detect seeded database inconsistencies."""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import core.cli as cli  # noqa: E402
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
            code = args.func(args)
    return code, stdout.getvalue(), stderr.getvalue()


def _db_counts(home: Path) -> dict[str, int]:
    store = MemoryStore(home / "local_memory.db")
    try:
        with store._lock:
            facts = int(store._conn.execute("SELECT COUNT(*) FROM facts").fetchone()[0])
            embeddings = int(
                store._conn.execute("SELECT COUNT(*) FROM embeddings").fetchone()[0]
            )
            links = int(
                store._conn.execute("SELECT COUNT(*) FROM fact_links").fetchone()[0]
            )
            fts = int(
                store._conn.execute(
                    "SELECT COUNT(*) FROM facts_fts_docsize"
                ).fetchone()[0]
            )
        return {"facts": facts, "embeddings": embeddings, "links": links, "fts": fts}
    finally:
        store.close()


def _seed_inconsistencies(home: Path) -> None:
    store = MemoryStore(home / "local_memory.db")
    try:
        first = store.add_fact("Duplicate health fact", category="project")
        second = store.add_fact("duplicate health fact", category="project")
        store._conn.execute(
            "INSERT INTO embeddings "
            "(owner_type, owner_id, model, dim, vector, norm, created_at) "
            "VALUES ('fact', '999999', 'test-model', 8, X'00', 0, "
            "'2026-01-01T00:00:00')"
        )
        now = "2026-01-01T00:00:00+00:00"
        store._conn.execute(
            "INSERT INTO fact_links "
            "(source_fact_id, target_fact_id, relation, weight, confidence, "
            "origin, reason, peer_id, workspace_id, scope_id, valid_from, "
            "recorded_at, created_at, updated_at) "
            "VALUES (?, ?, 'related', 0.5, 0.5, 'manual', '', 'local-user', "
            "'hermes', '', ?, ?, ?, ?)",
            (int(first["id"]), 999999, now, now, now, now),
        )
        store._conn.execute(
            "DELETE FROM facts_fts WHERE rowid = ?", (int(second["id"]),)
        )
        store._conn.commit()
    finally:
        store.close()


class StatsHealthTests(unittest.TestCase):
    def test_healthy_database(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-health-ok-") as tmp:
            home = Path(tmp)
            MemoryStore(home / "local_memory.db").close()
            code, out, err = run_cli(home, "stats", "--json")
            self.assertEqual(code, 0, err)
            health = json.loads(out)["health"]
            self.assertTrue(health["healthy"])
            for key in (
                "orphaned_embeddings",
                "dangling_links",
                "duplicate_active_facts",
                "fts_row_mismatch",
            ):
                self.assertEqual(health[key], 0)

    def test_stats_detects_each_invariant_without_mutating(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-health-bad-") as tmp:
            home = Path(tmp)
            _seed_inconsistencies(home)
            before = _db_counts(home)
            code, out, err = run_cli(home, "stats", "--json")
            self.assertEqual(code, 0, err)
            health = json.loads(out)["health"]
            self.assertFalse(health["healthy"])
            self.assertEqual(health["orphaned_embeddings"], 1)
            self.assertEqual(health["dangling_links"], 1)
            self.assertEqual(health["duplicate_active_facts"], 1)
            self.assertEqual(health["fts_row_mismatch"], 1)
            self.assertEqual(health["facts_rows"], 2)
            self.assertEqual(health["fts_rows"], 1)
            self.assertEqual(_db_counts(home), before)

    def test_human_output_shows_health_findings(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-health-human-") as tmp:
            home = Path(tmp)
            _seed_inconsistencies(home)
            code, out, err = run_cli(home, "stats")
            self.assertEqual(code, 0, err)
            self.assertIn("Health", out)
            self.assertIn("needs attention", out)
            self.assertIn("orphaned      1 embeddings", out)
            self.assertIn("links         1 dangling active links", out)
            self.assertIn("duplicates    1 duplicate active facts", out)
            self.assertIn("fts mismatch  1 rows", out)


if __name__ == "__main__":
    unittest.main()
