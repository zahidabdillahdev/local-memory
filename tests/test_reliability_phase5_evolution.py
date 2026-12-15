"""Reliability release phase 5: FTS-only evolution graph backfill."""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import sqlite3
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
TESTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(TESTS_DIR))

from test_prefetch import _load_provider_module  # noqa: E402

import core.cli as cli  # noqa: E402
from core import config  # noqa: E402
from core.dream import backfill_fact_links, evolve_fact_links  # noqa: E402
from core.sessions import SessionRecall  # noqa: E402
from core.store import MemoryStore  # noqa: E402

plugin = _load_provider_module()


def _config(**overrides):
    cfg = dict(config._coerce_config({}))
    cfg.update(overrides)
    return cfg


def _run_cli(home: Path, *argv: str) -> tuple[int, str, str]:
    parser = argparse.ArgumentParser(prog="hermes")
    subs = parser.add_subparsers()
    local_memory = subs.add_parser("local-memory")
    cli.register_cli(local_memory)
    args = parser.parse_args(["local-memory", *argv])
    stdout, stderr = io.StringIO(), io.StringIO()
    with mock.patch.object(cli, "_home", return_value=home):
        with contextlib.redirect_stdout(stdout):
            with contextlib.redirect_stderr(stderr):
                code = args.func(args)
    return code, stdout.getvalue(), stderr.getvalue()


class EvolutionLexicalConfigTests(unittest.TestCase):
    def test_lexical_threshold_defaults_and_clamps(self) -> None:
        cfg = config._coerce_config({})
        self.assertEqual(cfg["proactive_evolution_min_similarity"], 0.68)
        self.assertEqual(
            cfg["proactive_evolution_lexical_min_similarity"], 0.40
        )
        clamped = config._coerce_config(
            {
                "proactive_evolution_lexical_min_similarity": 2.0,
                "proactive_evolution_min_similarity": -1.0,
            }
        )
        self.assertEqual(
            clamped["proactive_evolution_lexical_min_similarity"], 1.0
        )
        self.assertEqual(clamped["proactive_evolution_min_similarity"], 0.0)


class EvolutionLexicalStoreTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory(prefix="lm-p5-")
        self.store = MemoryStore(Path(self.tmp.name) / "memory.db")

    def tearDown(self) -> None:
        self.store.close()
        self.tmp.cleanup()

    def _link_count(self) -> int:
        return int(
            self.store._conn.execute(
                "SELECT COUNT(*) FROM fact_links WHERE valid_to IS NULL"
            ).fetchone()[0]
        )

    def test_related_facts_produce_one_lexical_link(self) -> None:
        older = self.store.add_fact(
            "Deployment rollback uses blue-green with verified drills",
            category="project",
            source_session_id="s-old",
        )
        newer = self.store.add_fact(
            "Deployment rollback uses blue-green with verified drills and checks",
            category="project",
            source_session_id="s-new",
        )
        result = evolve_fact_links(
            self.store, fact_id=int(newer["id"]), config=_config()
        )
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["links_created"], 1)
        self.assertEqual(len(result["links"]), 1)
        self.assertFalse(result["semantic"])
        self.assertEqual(self._link_count(), 1)
        links = self.store.get_fact_links(int(newer["id"]))
        self.assertEqual(len(links), 1)
        self.assertEqual(links[0]["origin"], "evolution")
        self.assertIn("lexical", str(links[0].get("reason") or ""))
        pair = {
            int(result["links"][0]["source"]),
            int(result["links"][0]["target"]),
        }
        self.assertEqual(pair, {int(older["id"]), int(newer["id"])})

    def test_unrelated_facts_produce_no_link(self) -> None:
        self.store.add_fact(
            "PostgreSQL backup retention policy uses weekly snapshots",
            category="tool",
        )
        newer = self.store.add_fact(
            "Lighthouse calibration tracks astronomy telescope drift",
            category="project",
        )
        result = evolve_fact_links(
            self.store, fact_id=int(newer["id"]), config=_config()
        )
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["links_created"], 0)
        self.assertEqual(result["links"], [])
        self.assertEqual(self._link_count(), 0)

    def test_candidate_selection_is_not_limited_to_oldest_200_ids(self) -> None:
        for index in range(205):
            self.store.add_fact(
                f"Filler record number {index} stores unrelated value {index}",
                category="general",
            )
        target = self.store.add_fact(
            "Orbital telemetry pipeline archives calibration frames",
            category="project",
        )
        source = self.store.add_fact(
            "Orbital telemetry pipeline archives calibration frames nightly",
            category="project",
        )
        self.assertGreater(int(target["id"]), 200)
        oldest_200 = {
            int(row["id"])
            for row in self.store.list_active_facts(limit=200)
        }
        self.assertNotIn(int(target["id"]), oldest_200)
        result = evolve_fact_links(
            self.store, fact_id=int(source["id"]), config=_config()
        )
        self.assertEqual(result["status"], "ok")
        self.assertGreaterEqual(result["links_created"], 1)
        pair = {int(result["links"][0]["source"]), int(result["links"][0]["target"])}
        self.assertEqual(pair, {int(source["id"]), int(target["id"])})

    def test_fts_unavailable_uses_bounded_active_fact_fallback(self) -> None:
        older = self.store.add_fact(
            "Release gate requires a verified checksum before publish",
            category="decision",
        )
        newer = self.store.add_fact(
            "Release gate requires a verified checksum and signed tag before publish",
            category="decision",
        )
        calls: list[dict] = []
        original = self.store.list_active_facts

        def spy(**kwargs):
            calls.append(dict(kwargs))
            return original(**kwargs)

        with mock.patch.object(
            self.store,
            "_fts_search",
            side_effect=sqlite3.OperationalError("fts unavailable"),
        ), mock.patch.object(self.store, "list_active_facts", side_effect=spy):
            result = evolve_fact_links(
                self.store, fact_id=int(newer["id"]), config=_config()
            )
        self.assertEqual(result["status"], "ok")
        self.assertGreaterEqual(result["links_created"], 1)
        self.assertTrue(
            any(call.get("limit") == 5000 for call in calls),
            f"expected bounded fallback call, got {calls}",
        )
        self.assertIn(
            {int(older["id"]), int(newer["id"])},
            [
                {int(item["source"]), int(item["target"])}
                for item in result["links"]
            ],
        )

    def test_backfill_dry_run_apply_and_idempotent(self) -> None:
        self.store.add_fact(
            "Service deployment rollback uses verified blue-green steps",
            category="project",
        )
        self.store.add_fact(
            "Service deployment rollback uses verified blue-green steps and checks",
            category="project",
        )
        links_before = self._link_count()
        history_before = int(
            self.store._conn.execute(
                "SELECT COUNT(*) FROM fact_history"
            ).fetchone()[0]
        )
        facts_before = [
            (row[0], row[1], row[2])
            for row in self.store._conn.execute(
                "SELECT id, updated_at, recall_count FROM facts ORDER BY id"
            ).fetchall()
        ]
        dry = backfill_fact_links(
            self.store, config=_config(), limit=100, dry_run=True
        )
        self.assertTrue(dry["dry_run"])
        self.assertEqual(dry["facts_scanned"], 2)
        self.assertGreaterEqual(dry["candidates_scanned"], 1)
        self.assertGreaterEqual(dry["links_eligible"], 1)
        self.assertGreaterEqual(dry["links_would_create"], 1)
        self.assertEqual(dry["links_created"], 0)
        self.assertEqual(self._link_count(), links_before)
        self.assertEqual(
            int(
                self.store._conn.execute(
                    "SELECT COUNT(*) FROM fact_history"
                ).fetchone()[0]
            ),
            history_before,
        )
        self.assertEqual(
            [
                (row[0], row[1], row[2])
                for row in self.store._conn.execute(
                    "SELECT id, updated_at, recall_count FROM facts ORDER BY id"
                ).fetchall()
            ],
            facts_before,
        )

        applied = backfill_fact_links(
            self.store, config=_config(), limit=100, dry_run=False
        )
        self.assertFalse(applied["dry_run"])
        self.assertGreaterEqual(applied["links_created"], 1)
        self.assertEqual(
            self._link_count(), links_before + applied["links_created"]
        )
        origin = self.store._conn.execute(
            "SELECT origin FROM fact_links WHERE valid_to IS NULL"
        ).fetchone()[0]
        self.assertEqual(origin, "evolution")
        history_after_first = int(
            self.store._conn.execute(
                "SELECT COUNT(*) FROM fact_history"
            ).fetchone()[0]
        )
        self.assertGreater(history_after_first, history_before)

        second = backfill_fact_links(
            self.store, config=_config(), limit=100, dry_run=False
        )
        self.assertEqual(second["links_created"], 0)
        self.assertEqual(second["links_eligible"], 0)
        self.assertGreaterEqual(second["links_existing"], 1)
        self.assertEqual(
            self._link_count(), links_before + applied["links_created"]
        )
        self.assertEqual(
            int(
                self.store._conn.execute(
                    "SELECT COUNT(*) FROM fact_history"
                ).fetchone()[0]
            ),
            history_after_first,
        )

        second_dry = backfill_fact_links(
            self.store, config=_config(), limit=100, dry_run=True
        )
        self.assertEqual(second_dry["links_eligible"], 0)
        self.assertEqual(second_dry["links_would_create"], 0)

    def test_ordinary_reads_and_prefetch_do_not_write_links(self) -> None:
        self.store.add_fact(
            "Deployment rollback uses blue-green with verified drills",
            category="project",
        )
        self.store.add_fact(
            "Deployment rollback uses blue-green with verified drills and checks",
            category="project",
        )
        sessions = SessionRecall(self.store.db_path, store=self.store)
        try:
            provider = object.__new__(plugin.LocalMemoryProvider)
            provider._store = self.store
            provider._sessions = sessions
            provider._embedder = None
            provider._embedding_index = None
            provider._config = dict(plugin.DEFAULT_CONFIG)
            provider._config.update(
                {
                    "semantic_recall": False,
                    "representation_inject": False,
                    "session_prefetch_limit": 0,
                    "prefetch_limit": 3,
                }
            )
            provider._peer_id = "local-user"
            provider._workspace_id = "hermes"
            provider._scope_id = ""
            provider._scope_auto_resolved = False
            provider._active_scope = ""
            provider._primary = False
            provider._last_recall_count = 0
            provider._embedding_failures = 0
            provider._embedding_circuit_open_until = 0.0
            provider._embedding_last_error = ""
            provider._embedding_lock = threading.Lock()
            provider._llm = None

            self.store.search("deployment rollback", limit=5, record_recall=False)
            self.store.search_hybrid(
                "deployment rollback", limit=5, all_scopes=True
            )
            provider.prefetch("deployment rollback verified drills")
            self.assertEqual(self._link_count(), 0)
        finally:
            sessions.close()

    def test_cli_maintain_links_backfill_dry_run_and_idempotent(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-p5-cli-") as tmp:
            home = Path(tmp)
            (home / "local_memory.json").write_text("{}", encoding="utf-8")
            store = MemoryStore(home / "local_memory.db")
            try:
                store.add_fact(
                    "Backup verification runs before every migration",
                    category="project",
                )
                store.add_fact(
                    "Backup verification runs before every migration window",
                    category="project",
                )
                before_links = int(
                    store._conn.execute(
                        "SELECT COUNT(*) FROM fact_links"
                    ).fetchone()[0]
                )
            finally:
                store.close()

            code, out, err = _run_cli(
                home, "maintain", "--links-backfill", "--dry-run", "--json"
            )
            self.assertEqual(code, 0, err)
            dry = json.loads(out)
            self.assertTrue(dry["dry_run"])
            action = dry["actions"]["links_backfill"]
            self.assertTrue(action["dry_run"])
            self.assertGreaterEqual(action["candidates_scanned"], 1)
            self.assertGreaterEqual(action["links_would_create"], 1)
            self.assertEqual(action["links_created"], 0)
            store = MemoryStore(home / "local_memory.db")
            try:
                self.assertEqual(
                    int(
                        store._conn.execute(
                            "SELECT COUNT(*) FROM fact_links"
                        ).fetchone()[0]
                    ),
                    before_links,
                )
            finally:
                store.close()

            code, out, err = _run_cli(
                home, "maintain", "--links-backfill", "--dry-run", "--yes", "--json"
            )
            self.assertEqual(code, 0, err)
            self.assertEqual(
                json.loads(out)["actions"]["links_backfill"]["links_created"], 0
            )

            code, out, err = _run_cli(
                home, "maintain", "--links-backfill", "--yes", "--json"
            )
            self.assertEqual(code, 0, err)
            first = json.loads(out)["actions"]["links_backfill"]
            self.assertFalse(first["dry_run"])
            self.assertGreaterEqual(first["links_created"], 1)
            store = MemoryStore(home / "local_memory.db")
            try:
                links_after_first = int(
                    store._conn.execute(
                        "SELECT COUNT(*) FROM fact_links"
                    ).fetchone()[0]
                )
                history_after_first = int(
                    store._conn.execute(
                        "SELECT COUNT(*) FROM fact_history"
                    ).fetchone()[0]
                )
            finally:
                store.close()
            self.assertEqual(links_after_first, before_links + first["links_created"])

            code, out, err = _run_cli(
                home, "maintain", "--links-backfill", "--yes", "--json"
            )
            self.assertEqual(code, 0, err)
            second = json.loads(out)["actions"]["links_backfill"]
            self.assertEqual(second["links_created"], 0)
            self.assertGreaterEqual(second["links_existing"], 1)
            store = MemoryStore(home / "local_memory.db")
            try:
                self.assertEqual(
                    int(
                        store._conn.execute(
                            "SELECT COUNT(*) FROM fact_links"
                        ).fetchone()[0]
                    ),
                    links_after_first,
                )
                self.assertEqual(
                    int(
                        store._conn.execute(
                            "SELECT COUNT(*) FROM fact_history"
                        ).fetchone()[0]
                    ),
                    history_after_first,
                )
            finally:
                store.close()


if __name__ == "__main__":
    unittest.main()
