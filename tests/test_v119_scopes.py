"""v1.19.0 typed scopes: taxonomy, read inheritance, write isolation, promotion."""

from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.scoping import (
    ScopeContext,
    is_isolated_scope,
    isolated_session_scope,
    make_agent_scope,
    make_task_scope,
    normalize_scope_id,
    read_scope_ids,
    route_scope,
    scope_kind,
    scope_label,
    session_kind,
)
from core.store import MemoryStore


def _load_provider_module():
    if "agent.memory_provider" not in sys.modules:
        agent = types.ModuleType("agent")
        memory_provider = types.ModuleType("agent.memory_provider")

        class MemoryProvider:
            pre_compress_checkpoint_api_version = 1

        def spawn_context_thread(fn, name=None, args=()):
            import threading

            return threading.Thread(target=fn, args=args, name=name, daemon=True)

        memory_provider.MemoryProvider = MemoryProvider
        memory_provider.RecallStatus = None
        memory_provider.is_trivial_prompt = lambda text: False
        memory_provider.spawn_context_thread = spawn_context_thread
        sys.modules["agent"] = agent
        sys.modules["agent.memory_provider"] = memory_provider

    path = Path(__file__).resolve().parents[1] / "__init__.py"
    spec = importlib.util.spec_from_file_location(
        "local_memory_v119_provider",
        path,
        submodule_search_locations=[str(path.parent)],
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules["local_memory_v119_provider"] = module
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _provider(module, store, *, config=None, context_scope="git:alpha-12345678"):
    provider = object.__new__(module.LocalMemoryProvider)
    provider._store = store
    provider._sessions = None
    provider._embedder = None
    provider._embedding_index = None
    provider._config = {**module.DEFAULT_CONFIG, **(config or {})}
    provider._peer_id = "local-user"
    provider._workspace_id = "hermes"
    provider._scope_id = ""
    provider._active_scope = context_scope
    provider._scope_context = ScopeContext(context_scope, None, "git")
    provider._scope_auto_resolved = True
    provider._primary = False
    provider._platform = ""
    provider._agent_context = "primary"
    provider._session_kind = "primary"
    provider._parent_scope = ""
    provider._isolated_scope = ""
    provider._turn_memory_written = False
    provider._session_id = "sess-1"
    provider._last_recall_count = 0
    provider._embedding_failures = 0
    provider._embedding_circuit_open_until = 0.0
    provider._embedding_last_error = ""
    provider._llm = None
    return provider


class ScopeTaxonomyTests(unittest.TestCase):
    def test_typed_namespaces_normalize_and_label(self) -> None:
        self.assertEqual(normalize_scope_id("agent:Researcher"), "agent:Researcher")
        self.assertEqual(normalize_scope_id("task:daily digest"), "task:daily-digest")
        self.assertEqual(normalize_scope_id("agent:"), "")
        self.assertEqual(scope_kind(""), "global")
        self.assertEqual(scope_kind("git:alpha"), "project")
        self.assertEqual(scope_kind("agent:researcher"), "agent")
        self.assertEqual(scope_kind("task:nightly"), "task")
        self.assertTrue(is_isolated_scope("agent:x"))
        self.assertTrue(is_isolated_scope("task:x"))
        self.assertFalse(is_isolated_scope("git:x"))
        self.assertFalse(is_isolated_scope(""))
        self.assertEqual(scope_label(""), "Global")
        self.assertEqual(scope_label("agent:researcher"), "Agent: researcher")
        self.assertEqual(scope_label("task:nightly"), "Task: nightly")
        self.assertEqual(scope_label("git:alpha"), "git:alpha")
        self.assertEqual(make_agent_scope("Research Agent"), "agent:Research-Agent")
        self.assertEqual(make_task_scope("nightly digest"), "task:nightly-digest")

    def test_session_kind_detection(self) -> None:
        self.assertEqual(session_kind("subagent", "primary"), "subagent")
        self.assertEqual(session_kind("cron", "primary"), "task")
        self.assertEqual(session_kind("cli", "subagent"), "subagent")
        self.assertEqual(session_kind("cli", "cron"), "task")
        self.assertEqual(session_kind("", ""), "primary")
        self.assertEqual(
            isolated_session_scope("subagent", "subagent", identity="researcher"),
            "agent:researcher",
        )
        self.assertEqual(
            isolated_session_scope("cron", "cron", identity="nightly"),
            "task:nightly",
        )
        self.assertEqual(isolated_session_scope("", "", identity="x"), "")

    def test_read_inheritance_includes_global_parent_and_own_only(self) -> None:
        parent = "git:alpha-12345678"
        self.assertEqual(
            read_scope_ids("agent:researcher", parent_scope=parent),
            ["", parent, "agent:researcher"],
        )
        self.assertEqual(
            read_scope_ids("task:nightly", parent_scope=parent),
            ["", parent, "task:nightly"],
        )
        # No parent project: Global + own only.
        self.assertEqual(
            read_scope_ids("agent:researcher"), ["", "agent:researcher"]
        )
        # Sibling isolated scopes are never inherited through a parent slot.
        self.assertEqual(
            read_scope_ids(
                "agent:researcher", parent_scope="agent:sibling"
            ),
            ["", "agent:researcher"],
        )
        # Project inheritance keeps the historical Global+project view
        # (hashed scopes also expose their legacy display alias).
        self.assertEqual(read_scope_ids(parent), ["", parent, "git:alpha"])
        self.assertEqual(read_scope_ids(""), [""])
        self.assertIsNone(read_scope_ids("agent:x", mode="all"))
        self.assertEqual(
            read_scope_ids("agent:x", mode="exact"), ["agent:x"]
        )

    def test_route_scope_isolated_writes_override_categories(self) -> None:
        context = ScopeContext("git:alpha", None, "git")
        self.assertEqual(route_scope(context, "project"), "git:alpha")
        self.assertEqual(route_scope(context, "user_pref"), "")
        self.assertEqual(
            route_scope(context, "project", isolated_scope="agent:researcher"),
            "agent:researcher",
        )
        self.assertEqual(
            route_scope(context, "user_pref", isolated_scope="task:nightly"),
            "task:nightly",
        )
        self.assertEqual(
            route_scope(
                context, "project", explicit_scope="global", isolated_scope="agent:x"
            ),
            "",
        )


class StoreScopeTests(unittest.TestCase):
    def test_scope_stats_counts_each_typed_namespace(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-v119-scopes-") as tmp:
            store = MemoryStore(Path(tmp) / "memory.db")
            try:
                global_fact = store.add_fact("global rule", category="user_pref")
                project_fact = store.add_fact(
                    "project decision", category="decision", scope_id="git:alpha"
                )
                agent_fact = store.add_fact(
                    "agent finding", category="tool", scope_id="agent:researcher"
                )
                task_fact = store.add_fact(
                    "task finding", category="tool", scope_id="task:nightly"
                )
                store.archive_turn("s1", "hello", "world", turn_id="t1")
                store._conn.execute(
                    "UPDATE events SET scope_id = 'agent:researcher' WHERE session_id='s1'"
                )
                store._conn.commit()
                store.add_observation(
                    "s2", "pending agent note", scope_id="task:nightly"
                )
                rows = {
                    row["scope_id"]: row for row in store.scope_stats()
                }
                self.assertEqual(rows[""]["facts_active"], 1)
                self.assertEqual(rows["git:alpha"]["facts_active"], 1)
                self.assertEqual(rows["agent:researcher"]["facts_active"], 1)
                self.assertEqual(rows["task:nightly"]["facts_active"], 1)
                self.assertEqual(rows["agent:researcher"]["events"], 2)
                self.assertEqual(
                    rows["task:nightly"]["pending_observations"], 1
                )
                self.assertEqual(len(rows), 4)
                for fact, expected in (
                    (global_fact, ""),
                    (project_fact, "git:alpha"),
                    (agent_fact, "agent:researcher"),
                    (task_fact, "task:nightly"),
                ):
                    self.assertEqual(store.get_fact(int(fact["id"]))["scope_id"], expected)
            finally:
                store.close()

    def test_promote_fact_scope_records_audit_provenance(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-v119-promote-") as tmp:
            store = MemoryStore(Path(tmp) / "memory.db")
            try:
                fact = store.add_fact(
                    "cron found the flaky test",
                    category="tool",
                    scope_id="task:nightly",
                )
                result = store.promote_fact_scope(
                    int(fact["id"]), "git:alpha", source="operator", reason="useful"
                )
                self.assertEqual(result["status"], "promoted")
                self.assertEqual(result["from_scope"], "task:nightly")
                self.assertEqual(result["to_scope"], "git:alpha")
                promoted = store.get_fact(int(fact["id"]))
                self.assertEqual(promoted["scope_id"], "git:alpha")
                history = store._conn.execute(
                    "SELECT action, metadata FROM fact_history "
                    "WHERE fact_id = ? ORDER BY id DESC LIMIT 1",
                    (int(fact["id"]),),
                ).fetchone()
                self.assertEqual(history["action"], "promote_scope")
                metadata = json.loads(history["metadata"])
                self.assertEqual(metadata["from_scope"], "task:nightly")
                self.assertEqual(metadata["to_scope"], "git:alpha")
                self.assertEqual(metadata["source"], "operator")
                # Promoting again is a no-op.
                again = store.promote_fact_scope(int(fact["id"]), "git:alpha")
                self.assertEqual(again["status"], "unchanged")
                # Promoted into Global as well.
                global_result = store.promote_fact_scope(int(fact["id"]), "")
                self.assertEqual(global_result["status"], "promoted")
                self.assertEqual(store.get_fact(int(fact["id"]))["scope_id"], "")
                with self.assertRaises(ValueError):
                    store.promote_fact_scope(9999, "")
            finally:
                store.close()

    def test_promote_fact_scope_never_duplicates_target_text(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-v119-promote-dup-") as tmp:
            store = MemoryStore(Path(tmp) / "memory.db")
            try:
                existing = store.add_fact("same fact", category="general")
                source = store.add_fact(
                    "same fact", category="general", scope_id="agent:x"
                )
                result = store.promote_fact_scope(int(source["id"]), "")
                self.assertEqual(result["status"], "duplicate")
                self.assertEqual(result["existing_fact_id"], int(existing["id"]))
            finally:
                store.close()


class ProviderScopeIsolationTests(unittest.TestCase):
    def test_subagent_session_isolates_writes_and_inherits_reads(self) -> None:
        module = _load_provider_module()
        with tempfile.TemporaryDirectory(prefix="lm-v119-provider-") as tmp:
            store = MemoryStore(Path(tmp) / "memory.db")
            try:
                provider = _provider(module, store)
                provider._configure_session_scopes(
                    {
                        "platform": "subagent",
                        "agent_context": "subagent",
                        "session_title": "Researcher",
                    },
                    ScopeContext("git:alpha-12345678", None, "git"),
                    "",
                    "sess-1",
                )
                self.assertEqual(provider._session_kind, "subagent")
                self.assertEqual(provider._isolated_scope, "agent:Researcher")
                self.assertTrue(provider._capture_allowed())
                self.assertEqual(
                    provider._read_scope_kwargs()["scope_ids"],
                    ["", "git:alpha-12345678", "agent:Researcher"],
                )
                self.assertEqual(provider._write_scope("project"), "agent:Researcher")
                self.assertEqual(provider._write_scope("user_pref"), "agent:Researcher")
                self.assertEqual(provider._event_scope(), "agent:Researcher")
                # Tool writes land only in the agent scope.
                payload = json.loads(
                    provider._tool_add(
                        {"text": "agent discovered a flaky test", "category": "tool"}
                    )
                )
                self.assertEqual(payload["status"], "created")
                row = store.get_fact(int(payload["id"]))
                self.assertEqual(row["scope_id"], "agent:Researcher")
            finally:
                store.close()

    def test_cron_task_scope_and_sibling_isolation(self) -> None:
        module = _load_provider_module()
        with tempfile.TemporaryDirectory(prefix="lm-v119-provider-") as tmp:
            store = MemoryStore(Path(tmp) / "memory.db")
            try:
                provider = _provider(module, store)
                provider._configure_session_scopes(
                    {"platform": "cron", "session_title": "nightly digest"},
                    ScopeContext("", None, "global"),
                    "",
                    "sess-cron",
                )
                self.assertEqual(provider._session_kind, "task")
                self.assertEqual(provider._isolated_scope, "task:nightly-digest")
                self.assertEqual(
                    provider._read_scope_kwargs()["scope_ids"],
                    ["", "task:nightly-digest"],
                )
                sibling = _provider(module, store)
                sibling._configure_session_scopes(
                    {"platform": "subagent", "agent_name": "other"},
                    ScopeContext("", None, "global"),
                    "",
                    "sess-other",
                )
                self.assertEqual(sibling._isolated_scope, "agent:other")
                self.assertNotIn(
                    "agent:other", provider._read_scope_kwargs()["scope_ids"]
                )
                self.assertNotIn(
                    "task:nightly-digest",
                    sibling._read_scope_kwargs()["scope_ids"],
                )
            finally:
                store.close()

    def test_isolation_can_be_disabled_per_session_kind(self) -> None:
        module = _load_provider_module()
        with tempfile.TemporaryDirectory(prefix="lm-v119-provider-off-") as tmp:
            store = MemoryStore(Path(tmp) / "memory.db")
            try:
                provider = _provider(
                    module,
                    store,
                    config={
                        "isolate_subagent_writes": False,
                        "isolate_cron_writes": True,
                    },
                )
                provider._configure_session_scopes(
                    {"platform": "subagent", "agent_name": "researcher"},
                    ScopeContext("git:alpha", None, "git"),
                    "",
                    "sess-2",
                )
                self.assertEqual(provider._isolated_scope, "")
                self.assertFalse(
                    provider._capture_allowed(),
                    "subagent writes stay disabled when isolation is off",
                )
                # Writes fall back to the historical project/Global routing.
                self.assertEqual(
                    provider._write_scope("project"), "git:alpha-12345678"
                )
                self.assertEqual(provider._write_scope("user_pref"), "")
                provider._configure_session_scopes(
                    {"platform": "cron", "task_id": "nightly"},
                    ScopeContext("git:alpha", None, "git"),
                    "",
                    "sess-3",
                )
                self.assertEqual(provider._isolated_scope, "task:nightly")
            finally:
                store.close()

    def test_primary_session_keeps_existing_project_routing(self) -> None:
        module = _load_provider_module()
        with tempfile.TemporaryDirectory(prefix="lm-v119-provider-primary-") as tmp:
            store = MemoryStore(Path(tmp) / "memory.db")
            try:
                provider = _provider(module, store)
                provider._primary = True
                provider._configure_session_scopes(
                    {"platform": "cli", "agent_context": "primary"},
                    ScopeContext("git:alpha", None, "git"),
                    "",
                    "sess-primary",
                )
                self.assertEqual(provider._session_kind, "primary")
                self.assertEqual(provider._isolated_scope, "")
                self.assertTrue(provider._capture_allowed())
                self.assertEqual(
                    provider._write_scope("project"), "git:alpha-12345678"
                )
                self.assertEqual(
                    provider._read_scope_kwargs()["scope_ids"],
                    ["", "git:alpha-12345678", "git:alpha"],
                )
            finally:
                store.close()

    def test_sync_turn_archives_into_own_scope_for_isolated_session(self) -> None:
        module = _load_provider_module()
        with tempfile.TemporaryDirectory(prefix="lm-v119-syncturn-") as tmp:
            store = MemoryStore(Path(tmp) / "memory.db")
            try:
                provider = _provider(module, store)
                provider._configure_session_scopes(
                    {"platform": "subagent", "agent_name": "researcher"},
                    ScopeContext("git:alpha", None, "git"),
                    "",
                    "sess-sync",
                )
                captured: list[dict] = []

                def fake_capture(session_id, content, **kwargs):
                    captured.append({"session_id": session_id, "content": content})

                provider._capture_from_user = fake_capture
                provider.sync_turn("hello agent", "hello back")
                self.assertEqual(len(captured), 1)
                row = store._conn.execute(
                    "SELECT scope_id FROM events WHERE session_id = ?",
                    (provider._session_id,),
                ).fetchone()
                self.assertIsNotNone(row)
                self.assertEqual(row["scope_id"], "agent:researcher")
            finally:
                store.close()


if __name__ == "__main__":
    unittest.main()


class CliPackageImportTests(unittest.TestCase):
    """The host imports cli.py through the plugin package (relative imports).

    Regression for v1.19.0 live cutover: the package branch of cli.py's
    try/except import block was missing the typed-scope helpers, so
    ``hermes local-memory scopes`` raised NameError at runtime while direct
    imports in tests passed.
    """

    def test_package_relative_cli_import_exposes_typed_scope_helpers(self) -> None:
        import importlib
        import shutil

        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory(prefix="lm-v119-pkg-") as tmp:
            package_dir = Path(tmp) / "lm_plugin_pkg"
            package_dir.mkdir()
            core_dir = package_dir / "core"
            core_dir.mkdir()
            for path in (root / "core").glob("*.py"):
                shutil.copyfile(path, core_dir / path.name)
            (package_dir / "__init__.py").write_text("", encoding="utf-8")
            (core_dir / "__init__.py").write_text("", encoding="utf-8")
            sys.path.insert(0, tmp)
            try:
                cli_module = importlib.import_module("lm_plugin_pkg.core.cli")
                for name in ("scope_label", "scope_kind", "is_isolated_scope"):
                    self.assertTrue(
                        hasattr(cli_module, name),
                        f"package-imported cli.py is missing {name}",
                    )
                self.assertEqual(cli_module.scope_label("agent:x"), "Agent: x")
                self.assertEqual(cli_module.scope_label(""), "Global")
                self.assertEqual(cli_module.scope_kind("task:nightly"), "task")
                self.assertTrue(cli_module.is_isolated_scope("agent:x"))
            finally:
                sys.path.remove(tmp)
                for name in [
                    item
                    for item in sys.modules
                    if item == "lm_plugin_pkg"
                    or item.startswith("lm_plugin_pkg.")
                ]:
                    sys.modules.pop(name, None)
