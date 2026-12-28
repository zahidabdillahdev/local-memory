"""Schema v24 tool surface: memory kind parameters and diagnostics."""

from __future__ import annotations

import json
import sys
import tempfile
import threading
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from core.store import MemoryStore

SCOPE_A = "git:alpha"
DEFAULT_TOOLS = (
    "local_memory_add",
    "local_memory_record_outcome",
    "local_memory_search",
    "local_memory_search_sessions",
    "local_memory_search_events",
    "local_memory_update",
    "local_memory_forget",
)
MEMORY_KIND_ENUM = ["identity", "knowledge", "context", "instruction"]


def _provider(module, store, **overrides):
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
    provider._active_scope = ""
    provider._scope_auto_resolved = True
    provider._primary = True
    provider._turn_memory_written = False
    provider._session_id = "s1"
    provider._last_recall_count = 0
    provider._embedding_failures = 0
    provider._embedding_circuit_open_until = 0.0
    provider._embedding_last_error = ""
    provider._embedding_lock = threading.Lock()
    provider._llm = None
    return provider


class ToolSurfaceTests(unittest.TestCase):
    def setUp(self) -> None:
        from test_prefetch import _load_provider_module

        self.module = _load_provider_module()
        self._tmp = tempfile.TemporaryDirectory(prefix="lm-tool-surface-")
        self.store = MemoryStore(Path(self._tmp.name) / "memory.db")
        self.provider = _provider(self.module, self.store)

    def tearDown(self) -> None:
        self.store.close()
        self._tmp.cleanup()

    def test_default_tool_surface_is_still_seven_tools(self) -> None:
        names = [schema["name"] for schema in self.provider.get_tool_schemas()]
        self.assertEqual(len(names), 7)
        self.assertEqual(sorted(names), sorted(DEFAULT_TOOLS))

    def test_operator_tools_add_five(self) -> None:
        provider = _provider(
            self.module, self.store, expose_operator_tools=True
        )
        names = [schema["name"] for schema in provider.get_tool_schemas()]
        self.assertEqual(len(names), 12)
        for name in (
            "local_memory_explain",
            "local_memory_improve",
            "local_memory_feedback",
            "local_memory_health",
            "local_memory_review",
        ):
            self.assertIn(name, names)

    def test_memory_kind_schema_enum(self) -> None:
        by_name = {
            schema["name"]: schema for schema in self.provider.get_tool_schemas()
        }
        for name in (
            "local_memory_add",
            "local_memory_update",
            "local_memory_search",
        ):
            prop = by_name[name]["parameters"]["properties"]["memory_kind"]
            self.assertEqual(prop["enum"], MEMORY_KIND_ENUM, name)
        self.assertEqual(
            by_name["local_memory_add"]["parameters"]["required"], ["text"]
        )

    def test_add_returns_memory_kind_and_provenance(self) -> None:
        payload = json.loads(
            self.provider._tool_add(
                {
                    "text": "Currently reviewing the schema migration",
                    "category": "project",
                    "memory_kind": "context",
                }
            )
        )
        self.assertTrue(payload["ok"])
        self.assertEqual(payload["memory_kind"], "context")
        self.assertEqual(payload["provenance_kind"], "turn")
        row = self.store.get_fact(int(payload["id"]))
        self.assertEqual(row["memory_kind"], "context")
        self.assertEqual(row["provenance_kind"], "turn")

    def test_update_keeps_kind_when_omitted_and_returns_it(self) -> None:
        added = json.loads(
            self.provider._tool_add(
                {
                    "text": "Currently reviewing the schema migration",
                    "category": "project",
                    "memory_kind": "context",
                }
            )
        )
        updated = json.loads(
            self.provider._tool_update(
                {
                    "fact_id": int(added["id"]),
                    "text": "Currently reviewing the schema migration and tests",
                }
            )
        )
        self.assertTrue(updated["ok"])
        self.assertEqual(updated["memory_kind"], "context")
        self.assertEqual(updated["provenance_kind"], "turn")
        row = self.store.get_fact(int(updated["new_fact_id"]))
        self.assertEqual(row["memory_kind"], "context")

    def test_update_can_change_memory_kind(self) -> None:
        added = json.loads(
            self.provider._tool_add(
                {
                    "text": "Always answer in English",
                    "category": "user_pref",
                    "memory_kind": "knowledge",
                }
            )
        )
        self.assertEqual(added["memory_kind"], "knowledge")
        updated = json.loads(
            self.provider._tool_update(
                {
                    "fact_id": int(added["id"]),
                    "text": "Always answer in English",
                    "memory_kind": "instruction",
                }
            )
        )
        self.assertEqual(updated["memory_kind"], "instruction")
        row = self.store.get_fact(int(updated["new_fact_id"]))
        self.assertEqual(row["memory_kind"], "instruction")

    def test_search_diagnostics_show_provenance_fields(self) -> None:
        self.store.add_fact(
            "PostgreSQL migration uses alembic",
            category="project",
            source="llm-extraction",
            memory_kind="context",
            source_span_start=3,
            source_span_end=14,
        )
        payload = json.loads(
            self.provider._tool_search(
                {
                    "query": "PostgreSQL migration alembic",
                    "diagnostics": True,
                }
            )
        )
        self.assertTrue(payload["ok"])
        self.assertEqual(payload["count"], 1)
        evidence = payload["results"][0]["evidence"]
        self.assertEqual(evidence["memory_kind"], "context")
        self.assertEqual(evidence["provenance_kind"], "turn")
        self.assertEqual(evidence["source_span_start"], 3)
        self.assertEqual(evidence["source_span_end"], 14)

    def test_search_accepts_memory_kind_filter(self) -> None:
        self.store.add_fact(
            "Always answer in English about SQLite", category="user_pref"
        )
        self.store.add_fact(
            "User works with SQLite every day", category="project"
        )
        payload = json.loads(
            self.provider._tool_search(
                {"query": "answer English SQLite", "memory_kind": "instruction"}
            )
        )
        self.assertEqual(payload["count"], 1)
        self.assertEqual(
            payload["results"][0]["memory_kind"], "instruction"
        )
        payload = json.loads(
            self.provider._tool_search(
                {"query": "answer English SQLite", "memory_kind": "knowledge"}
            )
        )
        self.assertEqual(payload["count"], 1)
        self.assertEqual(payload["results"][0]["memory_kind"], "knowledge")

    def test_cli_search_memory_kind_filter(self) -> None:
        import argparse
        import contextlib
        import io
        from unittest import mock

        import core.cli as cli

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

        with tempfile.TemporaryDirectory(prefix="lm-kind-cli-") as tmp:
            home = Path(tmp)
            store = MemoryStore(home / "local_memory.db")
            try:
                store.add_fact(
                    "Always answer in English about SQLite",
                    category="user_pref",
                )
                store.add_fact(
                    "User works with SQLite every day", category="project"
                )
            finally:
                store.close()
            code, out, err = run_cli(
                home,
                "search",
                "answer English SQLite",
                "--memory-kind",
                "instruction",
                "--json",
            )
            self.assertEqual(code, 0, err)
            payload = json.loads(out)
            self.assertEqual(payload["count"], 1)
            self.assertEqual(
                payload["results"][0]["memory_kind"], "instruction"
            )

    def test_inspect_fact_includes_provenance_fields(self) -> None:
        added = self.store.add_fact(
            "PostgreSQL migration uses alembic",
            category="project",
            memory_kind="context",
        )
        payload = json.loads(
            self.provider._tool_inspect_fact({"fact_id": int(added["id"])})
        )
        self.assertTrue(payload["ok"])
        fact = payload["fact"]
        self.assertEqual(fact["memory_kind"], "context")
        self.assertEqual(fact["provenance_kind"], "turn")



class PinnedListCliTests(unittest.TestCase):
    def test_list_pinned_finds_rows_beyond_the_first_page(self) -> None:
        import argparse
        import contextlib
        import io
        from unittest import mock

        import core.cli as cli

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

        with tempfile.TemporaryDirectory(prefix="lm-pinned-list-") as tmp:
            home = Path(tmp)
            store = MemoryStore(home / "local_memory.db")
            try:
                for index in range(60):
                    store.add_fact(f"Filler fact {index}", category="project")
                store.add_fact("Pinned rule", category="general", pinned=True)
            finally:
                store.close()
            code, out, err = run_cli(home, "list", "--pinned", "--json")
            self.assertEqual(code, 0, err)
            payload = json.loads(out)
            self.assertEqual(payload["count"], 1)
            self.assertEqual(payload["facts"][0]["text"], "Pinned rule")



if __name__ == "__main__":
    unittest.main()
