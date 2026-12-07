"""v1.16 end-to-end scope isolation and profile/graph ownership tests."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_prefetch import _load_provider_module

from core.consolidation import Consolidator
from core.scoping import resolve_scope
from core.sessions import SessionRecall
from core.store import MemoryStore

A_SCOPE = "git:alpha-11111111"
B_SCOPE = "git:beta-22222222"


def _provider(module, store, sessions, scope):
    provider = object.__new__(module.LocalMemoryProvider)
    provider._store = store
    provider._sessions = sessions
    provider._config = dict(module.DEFAULT_CONFIG)
    provider._config["session_summary_llm"] = False
    provider._peer_id = "local-user"
    provider._workspace_id = "hermes"
    provider._scope_id = ""
    provider._active_scope = scope
    provider._scope_context = None
    provider._scope_auto_resolved = True
    provider._session_id = "s1"
    provider._session_started = "2026-01-01T00:00:00+00:00"
    provider._primary = True
    provider._llm = None
    provider._embedding_index = None
    provider._embedder = None
    provider._turn_memory_written = False
    provider._last_recall_count = 0
    return provider


class ScopeLifecycleV116Tests(unittest.TestCase):
    def test_events_and_summaries_use_active_scope_with_legacy_compat(self) -> None:
        module = _load_provider_module()
        with tempfile.TemporaryDirectory(prefix="lm-v116-events-") as tmp:
            db_path = Path(tmp) / "memory.db"
            store = MemoryStore(db_path)
            sessions = SessionRecall(db_path, store=store)
            try:
                # A legacy unscoped session remains readable in Global+project.
                sessions.upsert_summary(
                    "legacy",
                    "Legacy Global session summary",
                    title="Legacy",
                    scope_id="",
                )
                provider = _provider(module, store, sessions, A_SCOPE)
                provider.sync_turn(
                    "Alpha project keeps PostgreSQL notes",
                    "Noted.",
                    session_id="s1",
                )
                provider.on_session_end(
                    [
                        {"role": "user", "content": "Alpha project uses PostgreSQL"},
                        {"role": "assistant", "content": "Noted."},
                    ]
                )
                events = store._conn.execute(
                    "SELECT scope_id FROM events WHERE session_id='s1'"
                ).fetchall()
                self.assertTrue(events)
                self.assertEqual({row["scope_id"] for row in events}, {A_SCOPE})
                summary = sessions.get_summary("s1")
                self.assertEqual(summary["scope_id"], A_SCOPE)

                own = sessions.recent_summaries(scope_ids=["", A_SCOPE])
                other = sessions.recent_summaries(scope_ids=["", B_SCOPE])
                self.assertEqual(
                    {row["session_id"] for row in own}, {"legacy", "s1"}
                )
                self.assertEqual(
                    {row["session_id"] for row in other}, {"legacy"}
                )
                self.assertTrue(
                    sessions.search_events(
                        "PostgreSQL", scope_ids=["", A_SCOPE]
                    )
                )
                self.assertFalse(
                    sessions.search_events(
                        "PostgreSQL", scope_ids=["", B_SCOPE]
                    )
                )
            finally:
                sessions.close()
                store.close()

    def test_representation_is_scoped_and_does_not_leak_projects(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-v116-profile-") as tmp:
            store = MemoryStore(Path(tmp) / "memory.db")
            try:
                store.add_fact("GLOBALONLY preference", category="user_pref")
                store.add_fact(
                    "ALPHAONLY project database is PostgreSQL",
                    category="project",
                    scope_id=A_SCOPE,
                )
                store.add_fact(
                    "BETAONLY project database is MySQL",
                    category="project",
                    scope_id=B_SCOPE,
                )
                consolidator = Consolidator(store, config={})
                global_text = consolidator.refresh_representation()
                self.assertIn("GLOBALONLY", global_text)
                self.assertNotIn("ALPHAONLY", global_text)
                self.assertNotIn("BETAONLY", global_text)
                alpha_text = consolidator.refresh_representation(
                    scope_id=A_SCOPE
                )
                beta_text = consolidator.refresh_representation(scope_id=B_SCOPE)
                self.assertIn("ALPHAONLY", alpha_text)
                self.assertIn("GLOBALONLY", alpha_text)
                self.assertNotIn("BETAONLY", alpha_text)
                self.assertIn("BETAONLY", beta_text)
                self.assertIn("GLOBALONLY", beta_text)
                self.assertNotIn("ALPHAONLY", beta_text)

                latest_alpha = store.latest_representation(
                    scope_ids=["", A_SCOPE]
                )
                latest_beta = store.latest_representation(
                    scope_ids=["", B_SCOPE]
                )
                self.assertIn("ALPHAONLY", latest_alpha["text"])
                self.assertNotIn("BETAONLY", latest_alpha["text"])
                self.assertIn("BETAONLY", latest_beta["text"])
                self.assertNotIn("ALPHAONLY", latest_beta["text"])
                self.assertEqual(
                    store.latest_representation()["scope_id"], ""
                )
            finally:
                store.close()

    def test_cross_scope_supersede_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-v116-supersede-") as tmp:
            store = MemoryStore(Path(tmp) / "memory.db")
            try:
                beta = store.add_fact(
                    "Beta project database is MySQL",
                    category="project",
                    scope_id=B_SCOPE,
                )
                with self.assertRaisesRegex(ValueError, "cross-scope"):
                    store.add_fact(
                        "Alpha project database is PostgreSQL",
                        category="project",
                        scope_id=A_SCOPE,
                        supersedes_id=int(beta["id"]),
                    )
                self.assertIsNotNone(store.get_fact(int(beta["id"])))
                alpha = store.add_fact(
                    "Alpha project database is SQLite",
                    category="project",
                    scope_id=A_SCOPE,
                )
                result = store.add_fact(
                    "Alpha project database is PostgreSQL",
                    category="project",
                    scope_id=A_SCOPE,
                    supersedes_id=int(alpha["id"]),
                )
                self.assertEqual(result["status"], "superseded")
            finally:
                store.close()

    def test_entity_graph_respects_scope_ids(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-v116-graph-") as tmp:
            db_path = Path(tmp) / "memory.db"
            store = MemoryStore(db_path)
            sessions = SessionRecall(db_path, store=store)
            try:
                sessions.upsert_summary(
                    "alpha",
                    "Alpha PostgreSQL deployment notes",
                    title="Alpha PostgreSQL",
                    scope_id=A_SCOPE,
                )
                sessions.upsert_summary(
                    "beta",
                    "Beta PostgreSQL deployment notes",
                    title="Beta PostgreSQL",
                    scope_id=B_SCOPE,
                )
                graph = sessions._session_graph()
                summaries = [
                    dict(row)
                    for row in sessions._conn.execute(
                        "SELECT * FROM session_summaries"
                    ).fetchall()
                ]
                graph.ensure_index(summaries)
                scored = graph.search(
                    "deployment notes",
                    ["alpha"],
                    scope_ids=["", A_SCOPE],
                )
                self.assertNotIn("beta", scored)
                own = graph.search(
                    "deployment notes",
                    ["alpha"],
                    all_scopes=True,
                )
                self.assertIn("beta", own)
            finally:
                sessions.close()
                store.close()

    def test_portable_scope_collision_and_no_path_leak(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-v116-collision-") as tmp:
            base = Path(tmp)
            first = base / "one" / "same-name"
            second = base / "two" / "same-name"
            first.mkdir(parents=True)
            second.mkdir(parents=True)
            first_scope = resolve_scope(first).scope_id or ""
            second_scope = resolve_scope(second).scope_id or ""
            self.assertNotEqual(first_scope, second_scope)
            self.assertNotIn(str(base), first_scope)
            self.assertNotIn(str(base), second_scope)


if __name__ == "__main__":
    unittest.main()
