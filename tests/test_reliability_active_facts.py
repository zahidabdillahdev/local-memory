"""Reliability release phase 1: one active-fact definition everywhere."""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import sys
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import core.cli as cli  # noqa: E402
from core.dream import evolve_fact_links  # noqa: E402
from core.embeddings import (  # noqa: E402
    EmbeddingIndex,
    HashEmbeddingProvider,
    embedding_index_coverage,
)
from core.store import MemoryStore, _active_fact_sql, fact_is_active  # noqa: E402


def _future_iso(days: int = 30) -> str:
    return (datetime.now(timezone.utc) + timedelta(days=days)).isoformat(
        timespec="seconds"
    )


def _past_iso(days: int = 2) -> str:
    return (datetime.now(timezone.utc) - timedelta(days=days)).isoformat(
        timespec="seconds"
    )


class ActiveFactSemanticsTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory(prefix="lm-active-facts-")
        self.home = Path(self.tmp.name)
        (self.home / "local_memory.json").write_text("{}", encoding="utf-8")
        self.store = MemoryStore(self.home / "local_memory.db")

    def tearDown(self) -> None:
        self.store.close()
        self.tmp.cleanup()

    def _run(self, *argv: str) -> tuple[int, str]:
        parser = argparse.ArgumentParser(prog="hermes")
        subs = parser.add_subparsers()
        local_memory = subs.add_parser("local-memory")
        cli.register_cli(local_memory)
        args = parser.parse_args(["local-memory", *argv])
        stdout = io.StringIO()
        with mock.patch.object(cli, "_home", return_value=self.home):
            with contextlib.redirect_stdout(stdout):
                code = args.func(args)
        return code, stdout.getvalue()

    def _seed_time_bound_facts(self) -> tuple[dict, dict, dict]:
        durable = self.store.add_fact(
            "Durable release checklist item", category="project"
        )
        future = self.store.add_fact(
            "Future release checklist item",
            category="project",
            valid_to=_future_iso(),
        )
        expired = self.store.add_fact(
            "Expired release checklist item",
            category="project",
            valid_to=_past_iso(),
        )
        return durable, future, expired

    def test_helpers_agree_on_future_and_expired_facts(self) -> None:
        durable, future, expired = self._seed_time_bound_facts()
        rows = {
            int(row["id"]): dict(row)
            for row in self.store._conn.execute(
                "SELECT * FROM facts ORDER BY id"
            ).fetchall()
        }
        self.assertTrue(fact_is_active(rows[int(durable["id"])]))
        self.assertTrue(fact_is_active(rows[int(future["id"])]))
        self.assertFalse(fact_is_active(rows[int(expired["id"])]))

        active_ids = {
            int(row["id"])
            for row in self.store._conn.execute(
                f"SELECT id FROM facts f WHERE {_active_fact_sql('f')}",
                (datetime.now(timezone.utc).isoformat(timespec="seconds"),),
            ).fetchall()
        }
        self.assertEqual(
            active_ids, {int(durable["id"]), int(future["id"])}
        )

    def test_status_stats_and_coverage_share_active_definition(self) -> None:
        durable, future, expired = self._seed_time_bound_facts()

        status_code, status_out = self._run("status", "--json")
        self.assertEqual(status_code, 0)
        status = json.loads(status_out)
        self.assertEqual(status["facts_total"], 3)
        self.assertEqual(status["facts_active"], 2)

        stats_code, stats_out = self._run("stats", "--json")
        self.assertEqual(stats_code, 0)
        stats = json.loads(stats_out)
        self.assertEqual(stats["memory"]["facts_active"], 2)
        self.assertEqual(stats["memory"]["facts_deprecated"], 1)
        self.assertEqual(
            sum(item["facts_active"] for item in stats["memory"]["scopes"]),
            2,
        )
        detail = stats["retrieval"]["embedding_coverage_detail"]
        self.assertEqual(detail["facts_total"], 2)
        self.assertEqual(
            self.store.database_overview()["memory"]["facts_active"], 2
        )

        index = EmbeddingIndex(
            self.store.db_path, HashEmbeddingProvider(dimensions=64)
        )
        try:
            backfilled = index.backfill(target="facts", batch_size=8)
            self.assertEqual(backfilled["facts"], 2)
            coverage = embedding_index_coverage(
                self.store._conn, index.model
            )
            self.assertEqual(coverage["facts_total"], 2)
            self.assertEqual(coverage["fact_vectors"], 2)
            self.assertEqual(coverage["coverage"], 1.0)
            self.assertTrue(coverage["complete"])
        finally:
            index.close()

        vector_ids = {
            int(row["owner_id"])
            for row in self.store._conn.execute(
                "SELECT owner_id FROM embeddings WHERE owner_type = 'fact'"
            ).fetchall()
        }
        self.assertEqual(vector_ids, {int(durable["id"]), int(future["id"])})
        self.assertNotIn(int(expired["id"]), vector_ids)

    def test_evolution_treats_future_fact_as_active_and_skips_expired(self) -> None:
        durable, future, expired = self._seed_time_bound_facts()
        cfg = {
            "proactive_evolution_enabled": True,
            "proactive_evolution_max_links": 5,
            "proactive_evolution_min_similarity": 0.1,
            "proactive_evolution_refresh_summary": False,
        }
        result = evolve_fact_links(
            self.store, fact_id=int(future["id"]), config=cfg
        )
        self.assertEqual(result["status"], "ok")
        linked = {
            int(item["source"]) if int(item["target"]) == int(future["id"])
            else int(item["target"])
            for item in result["links"]
        }
        self.assertIn(int(durable["id"]), linked)
        self.assertNotIn(int(expired["id"]), linked)

        expired_result = evolve_fact_links(
            self.store, fact_id=int(expired["id"]), config=cfg
        )
        self.assertEqual(expired_result["status"], "not_found")

    def test_overview_duplicates_and_top_recalled_use_active_definition(self) -> None:
        future = self.store.add_fact(
            "Duplicate future fact", valid_to=_future_iso()
        )
        durable = self.store.add_fact("Duplicate durable fact")
        expired = self.store.add_fact(
            "Expired placeholder fact", valid_to=_past_iso()
        )
        with self.store._conn:
            self.store._conn.execute(
                "UPDATE facts SET text = ?, recall_count = ? WHERE id IN (?, ?)",
                (
                    "Duplicate active fact text",
                    5,
                    int(future["id"]),
                    int(durable["id"]),
                ),
            )
            self.store._conn.execute(
                "UPDATE facts SET text = ?, recall_count = ? WHERE id = ?",
                ("Duplicate active fact text", 9, int(expired["id"])),
            )

        overview = self.store.database_overview()
        self.assertEqual(overview["health"]["duplicate_active_facts"], 1)
        recalled_ids = {int(item["id"]) for item in overview["retrieval"]["top_recalled"]}
        self.assertIn(int(future["id"]), recalled_ids)
        self.assertIn(int(durable["id"]), recalled_ids)
        self.assertNotIn(int(expired["id"]), recalled_ids)


if __name__ == "__main__":
    unittest.main()
