"""v1.14 auto-scoping and conflict/auto-supersede tests.

All databases, repositories, and profiles live in temporary directories.
"""

from __future__ import annotations

import json
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from core.extraction import ObservationResolver
from core.scoping import (
    ScopeContext,
    read_scope_ids,
    resolve_scope,
    route_scope,
    scope_label,
)
from core.sessions import SessionRecall
from core.store import MemoryStore


class ScopeResolverTests(unittest.TestCase):
    def test_git_root_nested_folder_home_and_root(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-scope-") as tmp:
            base = Path(tmp)
            repo = base / "Project Alpha"
            nested = repo / "src" / "pkg"
            nested.mkdir(parents=True)
            subprocess.run(
                ["git", "init", "-q", str(repo)],
                check=True,
                capture_output=True,
            )
            home = base / "home"
            home.mkdir()

            first = resolve_scope(nested, home=home)
            second = resolve_scope(repo, home=home)
            self.assertRegex(
                first.scope_id or "", r"^git:Project-Alpha-[0-9a-f]{8}$"
            )
            self.assertEqual(first.scope_id, second.scope_id)
            self.assertNotIn(str(base), first.scope_id or "")

            outside = base / "scratch"
            outside.mkdir()
            self.assertRegex(
                resolve_scope(outside, home=home).scope_id or "",
                r"^dir:scratch-[0-9a-f]{8}$",
            )
            self.assertIsNone(resolve_scope(home, home=home).scope_id)
            self.assertIsNone(resolve_scope(Path("/")).scope_id)

    def test_same_named_repos_and_folders_do_not_collide(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-scope-collision-") as tmp:
            base = Path(tmp)
            first_repo = base / "one" / "shared-repo"
            second_repo = base / "two" / "shared-repo"
            for repo in (first_repo, second_repo):
                repo.mkdir(parents=True)
                subprocess.run(
                    ["git", "init", "-q", str(repo)],
                    check=True,
                    capture_output=True,
                )
            first = resolve_scope(first_repo).scope_id or ""
            second = resolve_scope(second_repo).scope_id or ""
            self.assertRegex(first, r"^git:shared-repo-[0-9a-f]{8}$")
            self.assertRegex(second, r"^git:shared-repo-[0-9a-f]{8}$")
            self.assertNotEqual(first, second)
            self.assertNotIn(str(base), first)
            self.assertNotIn(str(base), second)

            first_dir = base / "three" / "shared-folder"
            second_dir = base / "four" / "shared-folder"
            for folder in (first_dir, second_dir):
                folder.mkdir(parents=True)
            first_folder = resolve_scope(first_dir).scope_id or ""
            second_folder = resolve_scope(second_dir).scope_id or ""
            self.assertRegex(first_folder, r"^dir:shared-folder-[0-9a-f]{8}$")
            self.assertNotEqual(first_folder, second_folder)
            self.assertNotIn(str(base), first_folder)
            self.assertNotIn(str(base), second_folder)

            self.assertEqual(
                read_scope_ids(first),
                ["", first, "git:shared-repo"],
            )

    def test_route_and_read_scope_semantics(self) -> None:
        context = ScopeContext("git:alpha", None, "git")
        self.assertEqual(route_scope(context, "user_pref"), "")
        self.assertEqual(route_scope(context, "project"), "git:alpha")
        self.assertEqual(route_scope(context, "decision"), "git:alpha")
        self.assertEqual(route_scope(context, "tool"), "git:alpha")
        self.assertEqual(route_scope(context, "general"), "")
        self.assertEqual(scope_label(""), "Global")
        self.assertEqual(read_scope_ids(""), [""])
        self.assertEqual(read_scope_ids("git:alpha"), ["", "git:alpha"])
        self.assertIsNone(read_scope_ids("git:alpha", mode="all"))
        self.assertEqual(
            read_scope_ids("git:alpha", mode="exact", explicit_scope=""),
            [""],
        )


class ScopeIsolationTests(unittest.TestCase):
    def test_global_plus_project_never_leaks_other_projects(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-scope-db-") as tmp:
            db_path = Path(tmp) / "memory.db"
            store = MemoryStore(db_path)
            sessions = SessionRecall(db_path, store=store)
            try:
                store.add_fact(
                    "User prefers database notes", category="user_pref", scope_id=""
                )
                store.add_fact(
                    "Alpha database uses PostgreSQL",
                    category="project",
                    scope_id="git:alpha",
                )
                store.add_fact(
                    "Beta database uses MySQL",
                    category="project",
                    scope_id="git:beta",
                )
                sessions.upsert_summary(
                    "global",
                    "User prefers database notes",
                    title="Global",
                    scope_id="",
                )
                sessions.upsert_summary(
                    "alpha",
                    "Alpha database uses PostgreSQL",
                    title="Alpha",
                    scope_id="git:alpha",
                )
                sessions.upsert_summary(
                    "beta",
                    "Beta database uses MySQL",
                    title="Beta",
                    scope_id="git:beta",
                )

                scope_ids = ["", "git:alpha"]
                facts = store.search("database", scope_ids=scope_ids, limit=20)
                texts = {row["text"] for row in facts}
                self.assertIn("User prefers database notes", texts)
                self.assertIn("Alpha database uses PostgreSQL", texts)
                self.assertNotIn("Beta database uses MySQL", texts)

                active = store.list_active_facts(scope_ids=scope_ids, limit=20)
                self.assertEqual(
                    {row["scope_id"] for row in active}, {"", "git:alpha"}
                )
                summaries = sessions.search_summaries(
                    "database", scope_ids=scope_ids, limit=20
                )
                self.assertEqual(
                    {row["scope_id"] for row in summaries}, {"", "git:alpha"}
                )
            finally:
                sessions.close()
                store.close()

    def test_provider_routes_global_and_project_writes(self) -> None:
        from test_prefetch import _load_provider_module

        module = _load_provider_module()
        with tempfile.TemporaryDirectory(prefix="lm-scope-provider-") as tmp:
            store = MemoryStore(Path(tmp) / "memory.db")
            try:
                provider = object.__new__(module.LocalMemoryProvider)
                provider._store = store
                provider._sessions = None
                provider._embedder = None
                provider._embedding_index = None
                provider._config = dict(module.DEFAULT_CONFIG)
                provider._peer_id = "local-user"
                provider._workspace_id = "hermes"
                provider._scope_id = ""
                provider._active_scope = "git:alpha"
                provider._scope_context = ScopeContext(
                    "git:alpha", None, "git"
                )
                provider._scope_auto_resolved = True
                provider._turn_memory_written = False
                provider._session_id = "s"
                provider._last_recall_count = 0
                provider._embedding_failures = 0
                provider._embedding_circuit_open_until = 0.0
                provider._embedding_last_error = ""
                provider._llm = None

                pref = store.add_fact(
                    "User prefers concise answers",
                    category="user_pref",
                    scope_id="",
                )
                store.add_fact(
                    "Beta uses MySQL",
                    category="project",
                    scope_id="git:beta",
                )
                result = provider._tool_add(
                    {"text": "Alpha uses PostgreSQL", "category": "project"}
                )
                self.assertEqual(result and json.loads(result)["status"], "created")
                alpha = store.get_fact(
                    int(json.loads(result)["id"]),
                    scope_ids=["git:alpha"],
                )
                self.assertIsNotNone(alpha)
                self.assertEqual(alpha["scope_id"], "git:alpha")
                self.assertEqual(pref["id"], 1)

                found = json.loads(
                    provider._tool_search({"query": "Alpha PostgreSQL"})
                )
                self.assertEqual(found["count"], 1)
                self.assertEqual(found["results"][0]["scope_id"], "git:alpha")
                leaked = json.loads(provider._tool_search({"query": "Beta MySQL"}))
                self.assertEqual(leaked["count"], 0)
                global_pref = json.loads(
                    provider._tool_search({"query": "concise answers"})
                )
                self.assertEqual(global_pref["count"], 1)
            finally:
                store.close()


class ConflictPipelineTests(unittest.TestCase):
    def _provider(self, module, store, **overrides):
        provider = object.__new__(module.LocalMemoryProvider)
        provider._store = store
        provider._sessions = None
        provider._embedder = None
        provider._embedding_index = None
        provider._config = dict(module.DEFAULT_CONFIG)
        provider._config.update(overrides)
        provider._peer_id = "local-user"
        provider._workspace_id = "hermes"
        provider._scope_id = ""
        provider._active_scope = "git:alpha"
        provider._scope_context = ScopeContext("git:alpha", None, "git")
        provider._scope_auto_resolved = True
        provider._turn_memory_written = False
        provider._session_id = "s"
        provider._last_recall_count = 0
        provider._embedding_failures = 0
        provider._embedding_circuit_open_until = 0.0
        provider._embedding_last_error = ""
        provider._llm = None
        return provider

    def test_duplicate_supersede_ambiguous_and_coexist(self) -> None:
        from test_prefetch import _load_provider_module

        module = _load_provider_module()
        with tempfile.TemporaryDirectory(prefix="lm-conflict-") as tmp:
            store = MemoryStore(Path(tmp) / "memory.db")
            try:
                provider = self._provider(
                    module,
                    store,
                    auto_supersede_threshold=0.40,
                    conflict_review_threshold=0.90,
                    conflict_duplicate_threshold=0.95,
                )
                old = store.add_fact(
                    "Project database is PostgreSQL",
                    category="project",
                    scope_id="git:alpha",
                )
                duplicate = provider._store_fact_with_conflict(
                    "Project database is PostgreSQL",
                    category="project",
                    peer_id="local-user",
                    scope_id="git:alpha",
                )
                self.assertEqual(duplicate["status"], "duplicate")
                self.assertEqual(
                    len(store.list_active_facts(scope_ids=["git:alpha"])), 1
                )

                superseded = provider._store_fact_with_conflict(
                    "Project database is MySQL",
                    category="project",
                    peer_id="local-user",
                    scope_id="git:alpha",
                )
                self.assertEqual(superseded["status"], "superseded")
                new_id = int(superseded["id"])
                self.assertIsNone(store.get_fact(int(old["id"])))
                lineage = store.fact_lineage(new_id)
                self.assertEqual(
                    int(lineage["supersedes"][0]["id"]), int(old["id"])
                )
                self.assertIn(
                    "single-valued",
                    lineage["supersedes"][0]["supersede_reason"],
                )
                historical = store.search(
                    "PostgreSQL",
                    scope_ids=["git:alpha"],
                    include_superseded=True,
                )
                self.assertTrue(
                    any(int(row["id"]) == int(old["id"]) for row in historical)
                )
                restored = store.unsupersede_fact(new_id)
                self.assertEqual(restored["status"], "restored")
                self.assertIsNotNone(store.get_fact(int(old["id"])))
            finally:
                store.close()

    def test_ambiguous_stages_pending_and_approval_supersedes(self) -> None:
        from test_prefetch import _load_provider_module

        module = _load_provider_module()
        with tempfile.TemporaryDirectory(prefix="lm-conflict-review-") as tmp:
            store = MemoryStore(Path(tmp) / "memory.db")
            try:
                provider = self._provider(
                    module,
                    store,
                    auto_supersede_threshold=0.99,
                    conflict_review_threshold=0.30,
                )
                old = store.add_fact(
                    "Project uses PostgreSQL",
                    category="project",
                    scope_id="git:alpha",
                )
                result = provider._store_fact_with_conflict(
                    "Project uses MySQL",
                    category="project",
                    peer_id="local-user",
                    scope_id="git:alpha",
                    session_id="s1",
                )
                self.assertEqual(result["status"], "pending_conflict")
                observation = store.get_observation(int(result["observation_id"]))
                self.assertEqual(
                    int(observation["conflicts_with"]), int(old["id"])
                )
                self.assertIsNone(
                    store.find_active_by_text(
                        "Project uses MySQL",
                        workspace_id="hermes",
                        scope_id="git:alpha",
                    )
                )
                resolved = ObservationResolver(store).resolve(
                    observation,
                    peer_id="local-user",
                    workspace_id="hermes",
                    scope_id="git:alpha",
                    approve_conflict=True,
                )
                self.assertEqual(resolved["status"], "superseded")
                self.assertIsNone(store.get_fact(int(old["id"])))
            finally:
                store.close()

    def test_complementary_and_cross_scope_facts_coexist(self) -> None:
        from test_prefetch import _load_provider_module

        module = _load_provider_module()
        with tempfile.TemporaryDirectory(prefix="lm-conflict-safe-") as tmp:
            store = MemoryStore(Path(tmp) / "memory.db")
            try:
                provider = self._provider(module, store)
                store.add_fact(
                    "Project uses PostgreSQL",
                    category="project",
                    scope_id="git:alpha",
                )
                complementary = provider._store_fact_with_conflict(
                    "Project uses Redis",
                    category="project",
                    peer_id="local-user",
                    scope_id="git:alpha",
                )
                self.assertEqual(complementary["status"], "created")
                other_scope = provider._store_fact_with_conflict(
                    "Project uses MySQL",
                    category="project",
                    peer_id="local-user",
                    scope_id="git:beta",
                )
                self.assertEqual(other_scope["status"], "created")
                self.assertEqual(
                    len(store.list_active_facts(scope_ids=["git:alpha"])), 2
                )
                self.assertEqual(
                    len(store.list_active_facts(scope_ids=["git:beta"])), 1
                )
            finally:
                store.close()

    def test_temporal_query_detection_and_prefetch_history(self) -> None:
        from test_prefetch import _load_provider_module

        from core.temporal import is_historical_query

        self.assertTrue(is_historical_query("what did we use before?"))
        self.assertTrue(is_historical_query("apa yang dipakai sebelumnya?"))
        self.assertFalse(is_historical_query("what do we use now?"))

        module = _load_provider_module()
        with tempfile.TemporaryDirectory(prefix="lm-history-") as tmp:
            store = MemoryStore(Path(tmp) / "memory.db")
            try:
                provider = self._provider(
                    module,
                    store,
                    temporal_arm_weight=0.4,
                    auto_supersede_threshold=0.40,
                    conflict_review_threshold=0.90,
                )
                old = store.add_fact(
                    "Project database is PostgreSQL",
                    category="project",
                    scope_id="git:alpha",
                )
                provider._store_fact_with_conflict(
                    "Project database is MySQL",
                    category="project",
                    peer_id="local-user",
                    scope_id="git:alpha",
                )
                block = provider.prefetch("what did we use before?")
                self.assertIn("PostgreSQL", block)
                self.assertIn("superseded", block)
                self.assertIsNone(store.get_fact(int(old["id"])))
            finally:
                store.close()


class Schema15MigrationTests(unittest.TestCase):
    def test_v14_to_v15_adds_conflict_lineage_without_data_loss(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-v15-") as tmp:
            db_path = Path(tmp) / "memory.db"
            store = MemoryStore(db_path)
            old = store.add_fact("legacy fact", category="project")
            store.close()

            conn = sqlite3.connect(db_path)
            conn.execute("DROP INDEX IF EXISTS idx_observations_conflicts")
            conn.execute("ALTER TABLE observations DROP COLUMN conflict_reason")
            conn.execute("ALTER TABLE observations DROP COLUMN conflicts_with")
            conn.execute("ALTER TABLE facts DROP COLUMN supersede_reason")
            conn.execute("PRAGMA user_version=14")
            conn.execute(
                "UPDATE meta SET value='14' WHERE key='schema_version'"
            )
            conn.execute("DELETE FROM schema_migrations WHERE version=15")
            conn.commit()
            conn.close()

            reopened = MemoryStore(db_path)
            try:
                self.assertEqual(reopened.schema_version(), 21)
                fact_columns = {
                    row["name"]
                    for row in reopened._conn.execute(
                        "PRAGMA table_info(facts)"
                    )
                }
                observation_columns = {
                    row["name"]
                    for row in reopened._conn.execute(
                        "PRAGMA table_info(observations)"
                    )
                }
                self.assertIn("supersede_reason", fact_columns)
                self.assertIn("conflicts_with", observation_columns)
                self.assertIn("conflict_reason", observation_columns)
                representation_columns = {
                    row["name"]
                    for row in reopened._conn.execute(
                        "PRAGMA table_info(representations)"
                    )
                }
                self.assertIn("scope_id", representation_columns)
                self.assertEqual(
                    reopened.get_fact(int(old["id"]))["text"], "legacy fact"
                )
                reopened._conn.execute(
                    "INSERT OR IGNORE INTO schema_migrations (version, applied_at) "
                    "VALUES (15, 'again')"
                )
                self.assertEqual(
                    reopened._conn.execute(
                        "SELECT COUNT(*) FROM schema_migrations WHERE version=15"
                    ).fetchone()[0],
                    1,
                )
            finally:
                reopened.close()


if __name__ == "__main__":
    unittest.main()