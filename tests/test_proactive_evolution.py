"""Proactive memory evolution: deterministic post-write link growth."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TESTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(TESTS_DIR))

from test_prefetch import _load_provider_module  # noqa: E402

from core import config  # noqa: E402
from core.dream import evolve_fact_links  # noqa: E402
from core.sessions import SessionRecall  # noqa: E402
from core.store import MemoryStore  # noqa: E402

plugin = _load_provider_module()


class EvolutionConfigTests(unittest.TestCase):
    def test_defaults_are_enabled_and_bounded(self) -> None:
        cfg = config._coerce_config({})
        self.assertTrue(cfg["proactive_evolution_enabled"])
        self.assertTrue(cfg["proactive_evolution_refresh_summary"])
        self.assertEqual(cfg["proactive_evolution_max_links"], 3)
        self.assertEqual(cfg["proactive_evolution_min_similarity"], 0.68)

    def test_coercion_clamps_and_accepts_disabled_mode(self) -> None:
        cfg = config._coerce_config(
            {
                "proactive_evolution_enabled": "false",
                "proactive_evolution_max_links": 99,
                "proactive_evolution_min_similarity": 2.0,
            }
        )
        self.assertFalse(cfg["proactive_evolution_enabled"])
        self.assertEqual(cfg["proactive_evolution_max_links"], 10)
        self.assertEqual(cfg["proactive_evolution_min_similarity"], 1.0)


class EvolutionStoreTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory(prefix="lm-evolve-")
        self.store = MemoryStore(Path(self.tmp.name) / "memory.db")

    def tearDown(self) -> None:
        self.store.close()
        self.tmp.cleanup()

    def _config(self, **overrides):
        cfg = dict(config._coerce_config({}))
        cfg.update(overrides)
        return cfg

    def test_lexical_evolution_creates_typed_link_and_audit(self) -> None:
        older = self.store.add_fact(
            "Deployment rollback uses blue-green with verified drills",
            category="project",
            source_session_id="s-old",
        )
        newer = self.store.add_fact(
            "Deployment rollback now uses blue-green with verified drills and checks",
            category="project",
            source_session_id="s-new",
        )
        result = evolve_fact_links(
            self.store,
            fact_id=int(newer["id"]),
            config=self._config(proactive_evolution_min_similarity=0.2),
        )
        self.assertEqual(result["status"], "ok")
        self.assertGreaterEqual(result["links_created"], 1)
        links = self.store.get_fact_links(int(newer["id"]))
        self.assertTrue(any(link["origin"] == "evolution" for link in links))
        relation = str(links[0]["relation"])
        self.assertIn(relation, {"refines", "supports", "related", "mitigates"})
        history = self.store._conn.execute(
            "SELECT action, metadata FROM fact_history WHERE fact_id = ? "
            "ORDER BY id DESC LIMIT 1",
            (int(newer["id"]),),
        ).fetchone()
        self.assertEqual(history["action"], "evolve")
        payload = json.loads(history["metadata"])
        self.assertIn("links", payload)
        self.assertIn(str(older["id"]), json.dumps(payload))

    def test_cross_session_refine_requests_summary_refresh(self) -> None:
        older = self.store.add_fact(
            "Release gate requires a verified checksum before publish",
            category="decision",
            importance=0.8,
            source_session_id="s-old",
        )
        with self.store._conn:
            self.store._conn.execute(
                "UPDATE facts SET created_at = ? WHERE id = ?",
                ("2026-01-01T00:00:00+00:00", int(older["id"])),
            )
        newer = self.store.add_fact(
            "Release gate requires a verified checksum and a signed tag before publish",
            category="decision",
            importance=0.6,
            source_session_id="s-new",
        )
        result = evolve_fact_links(
            self.store,
            fact_id=int(newer["id"]),
            config=self._config(proactive_evolution_min_similarity=0.2),
        )
        self.assertIn("s-old", result["summary_refresh_sessions"])
        self.assertNotIn("s-new", result["summary_refresh_sessions"])

    def test_disabled_mode_creates_no_links(self) -> None:
        self.store.add_fact("Alpha deployment checklist for staging")
        newer = self.store.add_fact("Alpha deployment checklist for staging drills")
        result = evolve_fact_links(
            self.store,
            fact_id=int(newer["id"]),
            config=self._config(proactive_evolution_enabled=False),
        )
        self.assertEqual(result["status"], "disabled")
        self.assertEqual(self.store._conn.execute(
            "SELECT COUNT(*) FROM fact_links"
        ).fetchone()[0], 0)

    def test_pinned_and_retired_facts_are_never_evolved(self) -> None:
        pinned = self.store.add_fact("Pinned operating rule", pinned=True)
        result = evolve_fact_links(self.store, fact_id=int(pinned["id"]))
        self.assertEqual(result["status"], "skipped")
        retired = self.store.add_fact("Retired fact for evolution")
        self.store.supersede_fact(
            int(retired["id"]),
            int(self.store.add_fact("Replacement fact for evolution")["id"]),
        )
        result = evolve_fact_links(self.store, fact_id=int(retired["id"]))
        self.assertEqual(result["status"], "not_found")

    def test_degree_cap_is_enforced(self) -> None:
        hub = self.store.add_fact("Shared deployment anchors for the service")
        for index in range(8):
            self.store.add_fact(
                f"Shared deployment anchors for the service number {index}",
                category="project",
            )
        result = evolve_fact_links(
            self.store,
            fact_id=int(hub["id"]),
            config=self._config(
                proactive_evolution_min_similarity=0.1,
                proactive_evolution_max_links=8,
                zettelkasten_max_degree=2,
            ),
        )
        self.assertGreaterEqual(result["links_created"], 1)
        degree = self.store.active_link_degree(int(hub["id"]))
        self.assertLessEqual(degree, 2)

    def test_semantic_scores_are_used_when_available(self) -> None:
        older = self.store.add_fact("Semantic candidate for evolution")
        class FakeEmbedder:
            def embed_one(self, text):
                return [1.0, 0.0]
        class FakeIndex:
            def scores(self, vector, owner_type, limit=50):
                return {str(older["id"]): 0.91}
        newer = self.store.add_fact("Semantic evolution fact")
        result = evolve_fact_links(
            self.store,
            fact_id=int(newer["id"]),
            config=self._config(proactive_evolution_min_similarity=0.5),
            embeddings=FakeIndex(),
            embedder=FakeEmbedder(),
        )
        self.assertTrue(result["semantic"])
        self.assertEqual(result["links_created"], 1)
        link = self.store.get_fact_links(int(newer["id"]))[0]
        self.assertEqual(link["origin"], "evolution")


class EvolutionProviderWiringTests(unittest.TestCase):
    def _provider(self, store, sessions, **config_overrides):
        provider = object.__new__(plugin.LocalMemoryProvider)
        provider._store = store
        provider._sessions = sessions
        provider._embedding_index = None
        provider._embedder = None
        provider._peer_id = "local-user"
        provider._workspace_id = "hermes"
        provider._scope_id = ""
        provider._scope_auto_resolved = False
        provider._active_scope = ""
        provider._session_id = "s-new"
        provider._config = dict(plugin.DEFAULT_CONFIG)
        provider._config.update(config_overrides)
        return provider

    def test_write_enqueues_evolve_job_without_inline_work(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-evolve-provider-") as tmp:
            store = MemoryStore(Path(tmp) / "memory.db")
            sessions = SessionRecall(store.db_path, store=store)
            provider = self._provider(store, sessions)
            try:
                result = provider._store_fact_with_conflict(
                    "Provider write should enqueue evolution",
                    category="general",
                    peer_id="local-user",
                    scope_id="",
                    session_id="s-new",
                )
                self.assertEqual(result["status"], "created")
                row = store._conn.execute(
                    "SELECT kind, payload FROM jobs WHERE kind = 'evolve_fact'"
                ).fetchone()
                self.assertIsNotNone(row)
                payload = json.loads(row["payload"])
                self.assertEqual(payload["fact_id"], int(result["id"]))
                self.assertEqual(payload["source_session_id"], "s-new")
                self.assertEqual(payload["scope"], "")
                # no link exists yet: evolution runs in the job, not inline
                self.assertEqual(
                    store._conn.execute("SELECT COUNT(*) FROM fact_links").fetchone()[0],
                    0,
                )
            finally:
                sessions.close()
                store.close()

    def test_disabled_config_does_not_enqueue(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-evolve-disabled-") as tmp:
            store = MemoryStore(Path(tmp) / "memory.db")
            sessions = SessionRecall(store.db_path, store=store)
            provider = self._provider(
                store, sessions, proactive_evolution_enabled=False
            )
            try:
                provider._store_fact_with_conflict(
                    "Disabled evolution write",
                    category="general",
                    peer_id="local-user",
                    scope_id="",
                    session_id="s-new",
                )
                row = store._conn.execute(
                    "SELECT COUNT(*) FROM jobs WHERE kind = 'evolve_fact'"
                ).fetchone()
                self.assertEqual(int(row[0]), 0)
            finally:
                sessions.close()
                store.close()

    def test_handler_queues_summary_refresh_for_cross_session_refine(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-evolve-handler-") as tmp:
            store = MemoryStore(Path(tmp) / "memory.db")
            sessions = SessionRecall(store.db_path, store=store)
            provider = self._provider(
                store,
                sessions,
                proactive_evolution_min_similarity=0.2,
            )
            try:
                store.archive_turn(
                    "s-old",
                    "Release checklist requires a verified checksum before publish",
                    "Confirmed with enough text to stay substantive.",
                    turn_id="t-old",
                )
                sessions.upsert_summary("s-old", "Old release checklist summary", source="auto")
                older = store.add_fact(
                    "Release checklist requires a verified checksum before publish",
                    category="decision",
                    source_session_id="s-old",
                )
                with store._conn:
                    store._conn.execute(
                        "UPDATE facts SET created_at = ? WHERE id = ?",
                        ("2026-01-01T00:00:00+00:00", int(older["id"])),
                    )
                newer = store.add_fact(
                    "Release checklist requires a verified checksum and a signed tag before publish",
                    category="decision",
                    source_session_id="s-new",
                )
                provider._handle_evolve_fact_job({"fact_id": int(newer["id"])}, {})
                refresh = store._conn.execute(
                    "SELECT payload FROM jobs WHERE kind = 'refresh_summary'"
                ).fetchall()
                self.assertTrue(refresh)
                payload = json.loads(refresh[0]["payload"])
                self.assertEqual(payload["session_id"], "s-old")
                # duplicate refreshes are coalesced per session
                provider._handle_evolve_fact_job({"fact_id": int(newer["id"])}, {})
                count = store._conn.execute(
                    "SELECT COUNT(*) FROM jobs WHERE kind = 'refresh_summary'"
                ).fetchone()
                self.assertEqual(int(count[0]), 1)
                # the refresh job is deterministic and rewrites the old summary
                provider._handle_refresh_summary_job(
                    {"session_id": "s-old"}, {}
                )
                summary = sessions.get_summary("s-old")
                self.assertEqual(summary["source"], "heuristic-evolution")
                self.assertIn("release", summary["summary"].lower())
                self.assertGreater(int(older["id"]), 0)
            finally:
                sessions.close()
                store.close()


if __name__ == "__main__":
    unittest.main()
