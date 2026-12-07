"""Wave A: tool safety, actionable errors, and scope-description clarity."""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
TESTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(TESTS_DIR))

from test_retrieval_v2 import _load_provider_module  # noqa: E402

from core import cli  # noqa: E402
from core.store import MemoryStore  # noqa: E402

plugin = _load_provider_module()


class WaveAToolSafetyTests(unittest.TestCase):
    def _provider(self, store: MemoryStore):
        provider = object.__new__(plugin.LocalMemoryProvider)
        provider._store = store
        provider._peer_id = "local-user"
        provider._workspace_id = "hermes"
        provider._scope_id = ""
        provider._scope_auto_resolved = False
        provider._active_scope = ""
        provider._config = dict(plugin.DEFAULT_CONFIG)
        provider._session_id = "wave-a"
        provider._embedding_index = None
        return provider

    def test_forget_not_found_is_not_reported_as_success(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-wavea-notfound-") as tmp:
            store = MemoryStore(Path(tmp) / "memory.db")
            provider = self._provider(store)
            try:
                payload = json.loads(provider._tool_forget({"fact_id": 999999}))
            finally:
                store.close()
        self.assertIs(payload["ok"], False)
        self.assertEqual(payload["status"], "not_found")
        self.assertEqual(payload["error_code"], "FACT_NOT_FOUND")
        self.assertEqual(payload["field"], "fact_id")
        self.assertIsInstance(payload["error"], str)
        self.assertIn("local_memory_search", payload["hint"])

    def test_forget_pinned_error_has_cli_hint(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-wavea-pinned-") as tmp:
            store = MemoryStore(Path(tmp) / "memory.db")
            provider = self._provider(store)
            fact = store.add_fact("Pinned rule for Wave A", pinned=True)
            try:
                payload = json.loads(
                    provider._tool_forget({"fact_id": int(fact["id"])})
                )
            finally:
                store.close()
        self.assertIs(payload["ok"], False)
        self.assertEqual(payload["error_code"], "FACT_PINNED")
        self.assertEqual(payload["field"], "fact_id")
        self.assertIn("--allow-pinned", payload["hint"])
        self.assertIn(str(fact["id"]), payload["hint"])

    def test_forget_invalid_purge_source_has_metadata(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-wavea-purge-") as tmp:
            store = MemoryStore(Path(tmp) / "memory.db")
            provider = self._provider(store)
            fact = store.add_fact("Invalid purge request source")
            try:
                payload = json.loads(
                    provider._tool_forget(
                        {"fact_id": int(fact["id"]), "purge_source": True}
                    )
                )
            finally:
                store.close()
        self.assertIs(payload["ok"], False)
        self.assertEqual(payload["error_code"], "INVALID_ARGUMENT")
        self.assertEqual(payload["field"], "purge_source")
        self.assertIn("hard=true", payload["hint"])

    def test_invalid_fact_id_has_metadata(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-wavea-invalid-id-") as tmp:
            store = MemoryStore(Path(tmp) / "memory.db")
            provider = self._provider(store)
            try:
                payload = json.loads(provider._tool_forget({"fact_id": "nope"}))
            finally:
                store.close()
        self.assertIs(payload["ok"], False)
        self.assertEqual(payload["error_code"], "INVALID_FACT_ID")
        self.assertEqual(payload["field"], "fact_id")

    def test_update_pinned_error_has_unpin_hint(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-wavea-update-pinned-") as tmp:
            store = MemoryStore(Path(tmp) / "memory.db")
            provider = self._provider(store)
            fact = store.add_fact("Pinned update target", pinned=True)
            try:
                payload = json.loads(
                    provider._tool_update(
                        {"fact_id": int(fact["id"]), "text": "New text"}
                    )
                )
            finally:
                store.close()
        self.assertIs(payload["ok"], False)
        self.assertEqual(payload["error_code"], "FACT_PINNED")
        self.assertIn("unpin", payload["hint"])
        self.assertIn(str(fact["id"]), payload["hint"])

    def test_update_explicit_empty_scope_requires_consent(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-wavea-scope-guard-") as tmp:
            store = MemoryStore(Path(tmp) / "memory.db")
            provider = self._provider(store)
            provider._scope_id = "git:alpha"
            fact = store.add_fact("Scoped update target", scope_id="git:alpha")
            try:
                blocked = json.loads(
                    provider._tool_update(
                        {
                            "fact_id": int(fact["id"]),
                            "text": "Scoped update attempt",
                            "scope_id": "",
                        }
                    )
                )
                self.assertIs(blocked["ok"], False)
                self.assertEqual(
                    blocked["error_code"], "SCOPE_MOVE_REQUIRES_CONSENT"
                )
                self.assertEqual(blocked["field"], "scope_id")
                self.assertIn("allow_scope_move=true", blocked["hint"])
                self.assertIsNotNone(store.get_fact(int(fact["id"])))

                with mock.patch.object(
                    plugin.LocalMemoryProvider, "_refresh_representation"
                ), mock.patch.object(
                    plugin.LocalMemoryProvider, "_embed_fact", return_value=None
                ):
                    moved = json.loads(
                        provider._tool_update(
                            {
                                "fact_id": int(fact["id"]),
                                "text": "Confirmed Global update",
                                "scope_id": "",
                                "allow_scope_move": True,
                            }
                        )
                    )
                self.assertTrue(moved["ok"], moved)
                self.assertEqual(moved["status"], "updated")
                new_fact = store.get_fact(int(moved["new_fact_id"]))
                self.assertEqual(new_fact["scope_id"], "")
            finally:
                store.close()

    def test_successful_forget_keeps_top_three_ordering(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-wavea-order-") as tmp:
            store = MemoryStore(Path(tmp) / "memory.db")
            provider = self._provider(store)
            fact = store.add_fact("Top three ordering fact")
            try:
                with mock.patch.object(
                    plugin.LocalMemoryProvider, "_refresh_representation"
                ):
                    payload = json.loads(
                        provider._tool_forget({"fact_id": int(fact["id"])})
                    )
            finally:
                store.close()
        self.assertEqual(list(payload)[:3], ["status", "id", "text"])
        self.assertIs(payload["ok"], True)

    def test_schema_distinguishes_add_update_and_outcome(self) -> None:
        provider = object.__new__(plugin.LocalMemoryProvider)
        schemas = {
            schema["name"]: schema for schema in provider._all_tool_schemas()
        }
        advertised = {
            schema["name"] for schema in provider.get_tool_schemas()
        }
        self.assertEqual(len(advertised), 7)
        add = schemas["local_memory_add"]["description"]
        update = schemas["local_memory_update"]["description"]
        outcome = schemas["local_memory_record_outcome"]["description"]
        self.assertIn("local_memory_update", add)
        self.assertIn("local_memory_record_outcome", add)
        self.assertIn("supersedes_id", add)
        self.assertIn("local_memory_record_outcome", update)
        self.assertIn("outcome", outcome)

        add_scope = schemas["local_memory_add"]["parameters"]["properties"][
            "scope_id"
        ]["description"]
        update_props = schemas["local_memory_update"]["parameters"]["properties"]
        self.assertIn("Omit", add_scope)
        self.assertIn("Global", add_scope)
        self.assertIn("allow_scope_move", update_props)
        self.assertIn("Global", update_props["scope_id"]["description"])
        self.assertIn(
            "2026-12-07",
            schemas["local_memory_add"]["parameters"]["properties"][
                "reference_time"
            ]["description"],
        )
        search_props = schemas["local_memory_search"]["parameters"]["properties"]
        self.assertIn("2025-12-31", search_props["as_of"]["description"])
        self.assertIn("2026-01-15", search_props["belief_as_of"]["description"])

    def test_add_schema_hides_outcome_fields_but_handler_stays_compatible(
        self,
    ) -> None:
        provider = object.__new__(plugin.LocalMemoryProvider)
        schema = next(
            item
            for item in provider._all_tool_schemas()
            if item["name"] == "local_memory_add"
        )
        props = schema["parameters"]["properties"]
        for hidden in (
            "outcome_status",
            "evidence_exit_code",
            "evidence_summary",
            "verified_by",
            "related_to",
            "relation",
        ):
            self.assertNotIn(hidden, props)
        self.assertIn("text", props)
        self.assertIn("supersedes_id", props)

        with tempfile.TemporaryDirectory(prefix="lm-add-compat-") as tmp:
            store = MemoryStore(Path(tmp) / "memory.db")
            provider = self._provider(store)
            try:
                with mock.patch.object(
                    plugin.LocalMemoryProvider, "_refresh_representation"
                ):
                    payload = json.loads(
                        provider._tool_add(
                            {
                                "text": "Deploy failed on staging",
                                "outcome_status": "failure",
                                "evidence_exit_code": 1,
                                "evidence_summary": "staging command failed",
                                "verified_by": "command",
                            }
                        )
                    )
                self.assertTrue(payload["ok"], payload)
                self.assertEqual(payload["status"], "created")
                outcome = store.get_fact_outcome(int(payload["id"]))
                self.assertEqual(outcome["outcome_status"], "failure")
                self.assertEqual(outcome["evidence_exit_code"], 1)
            finally:
                store.close()

    def test_cli_exposes_allow_pinned_flag(self) -> None:
        parser = argparse.ArgumentParser()
        cli.register_cli(parser)
        args = parser.parse_args(["forget", "42", "--allow-pinned"])
        self.assertTrue(args.allow_pinned)

    def test_cross_scope_add_error_has_metadata(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-wavea-cross-scope-") as tmp:
            store = MemoryStore(Path(tmp) / "memory.db")
            provider = self._provider(store)
            old = store.add_fact("Global target for add", scope_id="")
            try:
                payload = json.loads(
                    provider._tool_add(
                        {
                            "text": "Directory replacement",
                            "category": "project",
                            "scope_id": "git:beta",
                            "supersedes_id": int(old["id"]),
                        }
                    )
                )
            finally:
                store.close()
        self.assertIs(payload["ok"], False)
        self.assertEqual(payload["error_code"], "CROSS_SCOPE_SUPERSEDE")
        self.assertEqual(payload["field"], "scope_id")
        self.assertIn("target_scope_id", payload)
        self.assertIn("scope_id", payload["hint"])


if __name__ == "__main__":
    unittest.main()
