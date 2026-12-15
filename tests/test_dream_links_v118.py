"""Schema v18 Zettelkasten links, bounded expansion, and offline dreaming."""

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

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_prefetch import _load_provider_module

import core.cli as cli
from core.dream import Dreamer
from core.scoping import ScopeContext
from core.store import MemoryStore, SchemaVersionError

SCOPE_A = "git:alpha-11111111"
SCOPE_B = "git:beta-22222222"


class MigrationV118Tests(unittest.TestCase):
    def test_v17_to_v18_adds_side_tables_without_touching_facts_or_fts(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-v118-migrate-") as tmp:
            db_path = Path(tmp) / "memory.db"
            store = MemoryStore(db_path)
            fact = store.add_fact(
                "PostgreSQL migration note", category="project", scope_id=SCOPE_A
            )
            trigger_sql = {
                row["name"]: row["sql"]
                for row in store._conn.execute(
                    "SELECT name, sql FROM sqlite_master WHERE type = 'trigger' "
                    "AND name IN ('facts_ai', 'facts_ad', 'facts_au')"
                )
            }
            fact_columns = [
                row["name"]
                for row in store._conn.execute("PRAGMA table_info(facts)")
            ]
            with store._conn:
                store._conn.execute("DROP TABLE fact_links")
                store._conn.execute("DROP TABLE fact_outcomes")
                store._conn.execute("DROP TABLE dream_runs")
                store._conn.execute("DELETE FROM schema_migrations WHERE version IN (18, 19)")
                store._conn.execute("PRAGMA user_version=17")
                store._conn.execute(
                    "UPDATE meta SET value='17' WHERE key='schema_version'"
                )
            store.close()

            reopened = MemoryStore(db_path)
            try:
                self.assertEqual(reopened.schema_version(), 22)
                self.assertEqual(
                    reopened._conn.execute("PRAGMA user_version").fetchone()[0], 22
                )
                for table in ("fact_links", "fact_outcomes", "dream_runs"):
                    self.assertTrue(reopened._table_exists(table))
                self.assertEqual(
                    {
                        row["name"]: row["sql"]
                        for row in reopened._conn.execute(
                            "SELECT name, sql FROM sqlite_master WHERE type = 'trigger' "
                            "AND name IN ('facts_ai', 'facts_ad', 'facts_au')"
                        )
                    },
                    trigger_sql,
                )
                self.assertEqual(
                    [
                        row["name"]
                        for row in reopened._conn.execute(
                            "PRAGMA table_info(facts)"
                        )
                    ],
                    fact_columns,
                )
                self.assertEqual(
                    [row["id"] for row in reopened.search("PostgreSQL")],
                    [int(fact["id"])],
                )
                self.assertEqual(
                    reopened._conn.execute(
                        "SELECT COUNT(*) FROM facts_fts"
                    ).fetchone()[0],
                    1,
                )
            finally:
                reopened.close()

            conn = sqlite3.connect(db_path)
            conn.execute("PRAGMA user_version=23")
            conn.execute("UPDATE meta SET value='23' WHERE key='schema_version'")
            conn.commit()
            conn.close()
            with self.assertRaisesRegex(SchemaVersionError, "newer"):
                MemoryStore(db_path)


class LinkStoreV118Tests(unittest.TestCase):
    def test_scope_isolation_self_link_and_symmetric_idempotency(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-v118-links-") as tmp:
            store = MemoryStore(Path(tmp) / "memory.db")
            try:
                alpha = store.add_fact("Alpha fact", category="project", scope_id=SCOPE_A)
                beta = store.add_fact("Beta fact", category="project", scope_id=SCOPE_B)
                alpha_two = store.add_fact(
                    "Alpha second fact", category="project", scope_id=SCOPE_A
                )
                with self.assertRaisesRegex(ValueError, "self-links"):
                    store.add_link(alpha["id"], alpha["id"])
                with self.assertRaisesRegex(ValueError, "exact same scope"):
                    store.add_link(alpha["id"], beta["id"])
                first = store.add_link(
                    alpha_two["id"], alpha["id"], weight=0.9, confidence=0.8
                )
                second = store.add_link(
                    alpha["id"], alpha_two["id"], weight=0.9, confidence=0.8
                )
                self.assertEqual(first["status"], "created")
                self.assertEqual(second["status"], "reinforced")
                self.assertEqual(first["id"], second["id"])
                self.assertLess(
                    int(first["source_fact_id"]), int(first["target_fact_id"])
                )
                links = store.get_fact_links(alpha["id"])
                self.assertEqual(len(links), 1)
                self.assertEqual(links[0]["relation"], "related")
            finally:
                store.close()

    def test_degree_cap_protects_manual_edges(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-v118-degree-") as tmp:
            store = MemoryStore(Path(tmp) / "memory.db")
            try:
                hub = store.add_fact("Hub fact", category="project", scope_id=SCOPE_A)
                peers = [
                    store.add_fact(
                        f"Peer fact {index}", category="project", scope_id=SCOPE_A
                    )
                    for index in range(10)
                ]
                for index, peer in enumerate(peers):
                    store.add_link(
                        hub["id"],
                        peer["id"],
                        weight=0.4 + index * 0.05,
                        origin="dream",
                    )
                manual = store.add_link(
                    hub["id"],
                    peers[0]["id"],
                    relation="supports",
                    weight=0.1,
                    origin="manual",
                )
                self.assertEqual(store.active_link_degree(hub["id"]), 11)
                result = store.enforce_link_degree(
                    hub["id"], max_degree=8, min_weight=0.35
                )
                self.assertEqual(result["degree"], 8)
                self.assertGreater(len(result["retired"]), 0)
                self.assertIsNotNone(
                    store.find_link(hub["id"], peers[0]["id"], relation="supports")
                )
                self.assertEqual(
                    int(manual["id"]),
                    int(
                        store.find_link(
                            hub["id"], peers[0]["id"], relation="supports"
                        )["id"]
                    ),
                )
            finally:
                store.close()

    def test_supersede_repoints_links_and_purge_cleans_side_tables(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-v118-repoint-") as tmp:
            store = MemoryStore(Path(tmp) / "memory.db")
            try:
                old = store.add_fact(
                    "Alpha uses PostgreSQL", category="project", scope_id=SCOPE_A
                )
                connector = store.add_fact(
                    "Connector uses psycopg", category="tool", scope_id=SCOPE_A
                )
                link = store.add_link(
                    old["id"], connector["id"], weight=0.8, origin="manual"
                )
                successor = store.add_fact(
                    "Alpha uses PostgreSQL 16",
                    category="project",
                    scope_id=SCOPE_A,
                    supersedes_id=old["id"],
                )
                self.assertEqual(store.get_fact_links(old["id"]), [])
                new_links = store.get_fact_links(successor["id"])
                self.assertEqual(len(new_links), 1)
                self.assertEqual(int(new_links[0]["neighbor"]["id"]), int(connector["id"]))
                active = store._conn.execute(
                    "SELECT source_fact_id, target_fact_id FROM fact_links "
                    "WHERE valid_to IS NULL"
                ).fetchall()
                self.assertEqual(len(active), 1)
                self.assertNotIn(int(old["id"]), set(active[0]))

                outcome = store.record_outcome(
                    "Rollback worked after the duplicate table was removed",
                    outcome_status="workaround",
                    related_to=connector["id"],
                    scope_id=SCOPE_A,
                    trust_tier="human_direct",
                )
                outcome_link = store.find_link(
                    outcome["id"], connector["id"], relation="mitigates"
                )
                self.assertIsNotNone(outcome_link)
                self.assertIsNotNone(store.get_fact_outcome(int(outcome["id"])))
                store.forget_fact(int(outcome["id"]), hard=True)
                self.assertIsNone(store.get_fact_outcome(int(outcome["id"])))
                self.assertEqual(
                    store._conn.execute(
                        "SELECT COUNT(*) FROM fact_links WHERE source_fact_id=? "
                        "OR target_fact_id=?",
                        (int(outcome["id"]), int(outcome["id"])),
                    ).fetchone()[0],
                    0,
                )
                self.assertIsNotNone(store.find_link(
                    successor["id"], connector["id"], relation="related"
                ))
                self.assertIsNotNone(link)
            finally:
                store.close()

    def test_bitemporal_link_visibility_and_trash_exclusion(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-v118-link-time-") as tmp:
            store = MemoryStore(Path(tmp) / "memory.db")
            try:
                left = store.add_fact(
                    "Alpha fact", category="project", scope_id=SCOPE_A,
                    reference_time="2024-01-01",
                )
                right = store.add_fact(
                    "Beta fact", category="project", scope_id=SCOPE_A,
                    reference_time="2024-01-01",
                )
                link = store.add_link(
                    left["id"], right["id"], valid_from="2024-01-01"
                )
                with store._conn:
                    store._conn.execute(
                        "UPDATE fact_links SET recorded_at=?, valid_to=?, "
                        "superseded_at=? WHERE id=?",
                        (
                            "2024-06-01T00:00:00+00:00",
                            "2024-06-01T00:00:00+00:00",
                            "2024-06-01T00:00:00+00:00",
                            int(link["id"]),
                        ),
                    )
                self.assertEqual(
                    [row["id"] for row in store.get_fact_links(
                        left["id"], as_of="2024-03-01"
                    )],
                    [int(link["id"])],
                )
                self.assertEqual(
                    store.get_fact_links(left["id"], as_of="2024-08-01"), []
                )
                self.assertEqual(
                    store.get_fact_links(left["id"], belief_as_of="2024-03-01"), []
                )
                store.forget_fact(int(right["id"]))
                self.assertEqual(
                    store.get_fact_links(left["id"], as_of="2024-03-01"), []
                )
            finally:
                store.close()


class OneHopPrefetchV118Tests(unittest.TestCase):
    def _provider(self, module, store, **overrides):
        provider = object.__new__(module.LocalMemoryProvider)
        provider._store = store
        provider._sessions = None
        provider._embedder = None
        provider._embedding_index = None
        provider._config = dict(module.DEFAULT_CONFIG)
        provider._config.update(
            {
                "session_prefetch_limit": 0,
                "representation_inject": False,
                "prefetch_limit": 1,
                **overrides,
            }
        )
        provider._peer_id = "local-user"
        provider._workspace_id = "hermes"
        provider._scope_id = SCOPE_A
        provider._active_scope = SCOPE_A
        provider._scope_context = ScopeContext(SCOPE_A, None, "git")
        provider._scope_auto_resolved = True
        provider._primary = True
        provider._last_recall_count = 0
        provider._embedding_failures = 0
        provider._embedding_circuit_open_until = 0.0
        provider._embedding_last_error = ""
        provider._embedding_lock = threading.Lock()
        provider._llm = None
        return provider

    def test_bounded_one_hop_expansion_and_strict_abstention(self) -> None:
        module = _load_provider_module()
        with tempfile.TemporaryDirectory(prefix="lm-v118-hop-") as tmp:
            store = MemoryStore(Path(tmp) / "memory.db")
            try:
                provider = self._provider(
                    module,
                    store,
                    zettelkasten_max_neighbors=2,
                    zettelkasten_min_weight=0.55,
                )
                seed = store.add_fact(
                    "PostgreSQL migration uses alembic for orders",
                    category="project",
                    scope_id=SCOPE_A,
                )
                neighbors = [
                    store.add_fact(
                        f"Linked note {index}", category="project", scope_id=SCOPE_A
                    )
                    for index in range(3)
                ]
                for index, neighbor in enumerate(neighbors):
                    store.add_link(
                        seed["id"],
                        neighbor["id"],
                        weight=0.9 - index * 0.1,
                        origin="dream",
                    )
                block = provider.prefetch("PostgreSQL migration alembic")
                self.assertIn("[linked:related]", block)
                self.assertEqual(block.count("[linked:related]"), 2)
                self.assertEqual(
                    provider.prefetch("zzzzz qqqqq nope"), ""
                )
            finally:
                store.close()


class DreamV118Tests(unittest.TestCase):
    def test_dream_job_kind_is_singleton(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-v118-dream-job-") as tmp:
            store = MemoryStore(Path(tmp) / "memory.db")
            try:
                first = store.enqueue_job("dream", {"scope_id": SCOPE_A})
                second = store.enqueue_job("dream", {"scope_id": SCOPE_A})
                self.assertEqual(first, second)
                self.assertTrue(store.has_pending_job("dream"))
            finally:
                store.close()

    def test_dry_run_is_zero_mutation_and_apply_writes_audit(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-v118-dream-") as tmp:
            store = MemoryStore(Path(tmp) / "memory.db")
            try:
                first = store.add_fact(
                    "PostgreSQL migration uses alembic for orders",
                    category="project",
                    scope_id=SCOPE_A,
                )
                second = store.add_fact(
                    "PostgreSQL migration uses alembic for orders in staging",
                    category="project",
                    scope_id=SCOPE_A,
                )
                config = {"zettelkasten_max_degree": 8}
                dry = Dreamer(store, config=config).run(
                    scope_id=SCOPE_A, mode="dry_run", full=True
                )
                self.assertGreaterEqual(len(dry["links"]), 1)
                self.assertEqual(store.get_fact_links(first["id"]), [])
                self.assertEqual(store.dream_cursor(), 0)
                self.assertEqual(
                    store._conn.execute("SELECT COUNT(*) FROM dream_runs").fetchone()[0],
                    0,
                )
                applied = Dreamer(store, config=config).run(
                    scope_id=SCOPE_A, mode="apply", full=True
                )
                self.assertGreaterEqual(applied["run_id"], 1)
                self.assertGreaterEqual(applied["links_created"], 1)
                self.assertGreaterEqual(store.dream_cursor(), int(second["id"]))
                self.assertEqual(
                    store._conn.execute("SELECT COUNT(*) FROM dream_runs").fetchone()[0],
                    1,
                )
                self.assertIsNotNone(
                    store.find_link(
                        first["id"], second["id"], relation="related"
                    )
                )
            finally:
                store.close()

    def test_contradiction_and_duplicate_queue_without_deleting(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-v118-dream-queue-") as tmp:
            store = MemoryStore(Path(tmp) / "memory.db")
            try:
                old = store.add_fact(
                    "PostgreSQL is used for orders", category="project",
                    scope_id=SCOPE_A,
                )
                contradiction = store.add_fact(
                    "PostgreSQL is not used for orders", category="project",
                    scope_id=SCOPE_A,
                )
                duplicate = store.add_fact(
                    "PostgreSQL is used for orders please", category="project",
                    scope_id=SCOPE_A,
                )
                result = Dreamer(
                    store, config={"zettelkasten_max_degree": 8}
                ).run(scope_id=SCOPE_A, mode="apply", full=True)
                self.assertGreaterEqual(result["conflicts_queued"], 2)
                observations = store.list_observations(
                    status="candidate", limit=20, scope_ids=[SCOPE_A]
                )
                reasons = {row.get("conflict_reason") for row in observations}
                self.assertIn("dream_conflict: conflicts with #%s" % old["id"], reasons)
                self.assertIn(
                    "dream_duplicate: near-duplicate of #%s" % old["id"], reasons
                )
                self.assertIn(
                    int(old["id"]),
                    {int(row["id"]) for row in store.list_active_facts(
                        scope_ids=[SCOPE_A]
                    )},
                )
                self.assertIn(
                    int(contradiction["id"]),
                    {int(row["id"]) for row in store.list_active_facts(
                        scope_ids=[SCOPE_A]
                    )},
                )
                self.assertIn(
                    int(duplicate["id"]),
                    {int(row["id"]) for row in store.list_active_facts(
                        scope_ids=[SCOPE_A]
                    )},
                )
            finally:
                store.close()

    def test_outcome_facts_link_with_outcome_relation(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-v118-dream-outcome-") as tmp:
            store = MemoryStore(Path(tmp) / "memory.db")
            try:
                decision = store.add_fact(
                    "Alembic migration failed with duplicate table",
                    category="decision",
                    scope_id=SCOPE_A,
                )
                outcome = store.add_fact(
                    "Alembic migration failed with duplicate table on staging",
                    category="outcome",
                    outcome_status="failure",
                    scope_id=SCOPE_A,
                )
                Dreamer(
                    store, config={"zettelkasten_max_degree": 8}
                ).run(scope_id=SCOPE_A, mode="apply", full=True)
                link = store.find_link(
                    int(outcome["id"]), int(decision["id"]), relation="outcome_of"
                )
                self.assertIsNotNone(link)
                self.assertEqual(link["relation"], "outcome_of")
            finally:
                store.close()

    def test_apply_enforces_degree_cap(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-v118-dream-degree-") as tmp:
            store = MemoryStore(Path(tmp) / "memory.db")
            try:
                facts = [
                    store.add_fact(
                        f"PostgreSQL migration note {index}",
                        category="project",
                        scope_id=SCOPE_A,
                    )
                    for index in range(5)
                ]
                Dreamer(
                    store, config={"zettelkasten_max_degree": 2}
                ).run(scope_id=SCOPE_A, mode="apply", full=True)
                for fact in facts:
                    self.assertLessEqual(
                        store.active_link_degree(int(fact["id"])), 2
                    )
            finally:
                store.close()

    def test_pinned_facts_are_not_auto_linked_or_altered(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-v118-dream-pinned-") as tmp:
            store = MemoryStore(Path(tmp) / "memory.db")
            try:
                pinned = store.add_fact(
                    "PostgreSQL migration uses alembic for orders",
                    category="project",
                    scope_id=SCOPE_A,
                    pinned=True,
                    trust_tier="human_direct",
                )
                ordinary = store.add_fact(
                    "PostgreSQL migration uses alembic for orders in staging",
                    category="project",
                    scope_id=SCOPE_A,
                )
                result = Dreamer(
                    store, config={"zettelkasten_max_degree": 8}
                ).run(scope_id=SCOPE_A, mode="apply", full=True)
                self.assertEqual(store.get_fact_links(pinned["id"]), [])
                self.assertEqual(store.get_fact_links(ordinary["id"]), [])
                self.assertEqual(result["links_created"], 0)
                self.assertTrue(store.get_fact(int(pinned["id"]))["pinned"])
            finally:
                store.close()

    def test_midrun_error_leaves_cursor_unadvanced(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-v118-dream-error-") as tmp:
            store = MemoryStore(Path(tmp) / "memory.db")
            try:
                store.add_fact(
                    "PostgreSQL migration uses alembic for orders",
                    category="project",
                    scope_id=SCOPE_A,
                )
                store.add_fact(
                    "PostgreSQL migration uses alembic for orders in staging",
                    category="project",
                    scope_id=SCOPE_A,
                )
                with mock.patch.object(
                    store, "add_link", side_effect=RuntimeError("boom")
                ):
                    with self.assertRaises(RuntimeError):
                        Dreamer(
                            store, config={"zettelkasten_max_degree": 8}
                        ).run(scope_id=SCOPE_A, mode="apply", full=True)
                self.assertEqual(store.dream_cursor(), 0)
                runs = store._conn.execute(
                    "SELECT status FROM dream_runs ORDER BY id DESC LIMIT 1"
                ).fetchone()
                self.assertEqual(runs["status"], "failed")
            finally:
                store.close()

    def test_full_scope_isolation_and_stale_report_only(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-v118-dream-scope-") as tmp:
            store = MemoryStore(Path(tmp) / "memory.db")
            try:
                a1 = store.add_fact(
                    "Alpha PostgreSQL uses alembic for orders",
                    category="project", scope_id=SCOPE_A,
                )
                a2 = store.add_fact(
                    "Alpha PostgreSQL uses alembic for orders in staging",
                    category="project", scope_id=SCOPE_A,
                )
                b1 = store.add_fact(
                    "Beta PostgreSQL uses alembic for orders",
                    category="project", scope_id=SCOPE_B,
                )
                b2 = store.add_fact(
                    "Beta PostgreSQL uses alembic for orders in staging",
                    category="project", scope_id=SCOPE_B,
                )
                stale = store.add_fact(
                    "Old low value note", category="general", scope_id=SCOPE_A
                )
                with store._conn:
                    store._conn.execute(
                        "UPDATE facts SET created_at=?, importance=0.1, recall_count=0 "
                        "WHERE id=?",
                        ("2020-01-01T00:00:00+00:00", int(stale["id"])),
                    )
                result = Dreamer(
                    store, config={"zettelkasten_max_degree": 8}
                ).run(scope_id=SCOPE_A, mode="apply", full=True)
                self.assertEqual(result["stale_candidates"], 1)
                self.assertEqual(
                    store._conn.execute(
                        "SELECT COUNT(*) FROM facts WHERE id=?", (int(stale["id"]),)
                    ).fetchone()[0],
                    1,
                )
                self.assertIsNotNone(
                    store.find_link(a1["id"], a2["id"], relation="related")
                )
                self.assertIsNone(
                    store.find_link(b1["id"], b2["id"], relation="related")
                )
            finally:
                store.close()


class DreamCLIV118Tests(unittest.TestCase):
    def setUp(self) -> None:
        self.tempdir = tempfile.TemporaryDirectory(prefix="lm-v118-cli-")
        self.home = Path(self.tempdir.name)
        (self.home / "local_memory.json").write_text("{}", encoding="utf-8")

    def tearDown(self) -> None:
        self.tempdir.cleanup()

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

    def test_dream_link_unlink_and_links_cli(self) -> None:
        store = MemoryStore(self.home / "local_memory.db")
        try:
            first = store.add_fact(
                "PostgreSQL migration uses alembic for orders",
                category="project", scope_id=SCOPE_A,
            )
            second = store.add_fact(
                "PostgreSQL migration uses alembic for orders in staging",
                category="project", scope_id=SCOPE_A,
            )
        finally:
            store.close()
        code, plan = self._run("dream", "--full", "--scope", SCOPE_A, "--json")
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(plan)["mode"], "dry_run")
        code, applied = self._run(
            "dream", "--apply", "--full", "--scope", SCOPE_A, "--json"
        )
        self.assertEqual(code, 0)
        self.assertGreaterEqual(json.loads(applied)["links_created"], 1)
        code, links = self._run("links", str(first["id"]), "--json")
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(links)["count"], 1)
        code, unlinked = self._run(
            "unlink", str(first["id"]), str(second["id"])
        )
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(unlinked)["status"], "retired")


if __name__ == "__main__":
    unittest.main()
