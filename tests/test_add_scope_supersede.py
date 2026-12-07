"""LM-04: supersede inherits target scope only inside peer/workspace boundary."""

from __future__ import annotations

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

from core.store import MemoryStore  # noqa: E402

plugin = _load_provider_module()


class AddScopeSupersedeTests(unittest.TestCase):
    def _provider(self, store: MemoryStore):
        provider = object.__new__(plugin.LocalMemoryProvider)
        provider._store = store
        provider._peer_id = "local-user"
        provider._workspace_id = "hermes"
        provider._scope_id = ""
        provider._scope_auto_resolved = True
        provider._active_scope = "dir:demo"
        provider._scope_context = None
        provider._isolated_scope = ""
        provider._config = dict(plugin.DEFAULT_CONFIG)
        provider._session_id = "scope-test"
        provider._embedding_index = None
        return provider

    def test_implicit_supersede_inherits_global_scope(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-scope-supersede-") as tmp:
            store = MemoryStore(Path(tmp) / "memory.db")
            provider = self._provider(store)
            old = store.add_fact("Global old fact", scope_id="")
            try:
                with mock.patch.object(
                    plugin.LocalMemoryProvider, "_refresh_representation"
                ):
                    payload = json.loads(
                        provider._tool_add(
                            {
                                "text": "Global replacement fact",
                                "category": "project",
                                "supersedes_id": old["id"],
                            }
                        )
                    )
                self.assertTrue(payload["ok"], payload)
                self.assertEqual(payload["status"], "superseded")
                replacement = store.get_fact(int(payload["id"]), scope_ids=[""])
                self.assertIsNotNone(replacement)
                self.assertEqual(replacement["scope_id"], "")
            finally:
                store.close()

    def test_implicit_supersede_does_not_cross_peer_boundary(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-scope-peer-") as tmp:
            store = MemoryStore(Path(tmp) / "memory.db")
            provider = self._provider(store)
            old = store.add_fact(
                "Other peer old fact",
                scope_id="",
                peer_id="other-user",
            )
            try:
                with mock.patch.object(
                    plugin.LocalMemoryProvider, "_refresh_representation"
                ):
                    payload = json.loads(
                        provider._tool_add(
                            {
                                "text": "Local peer replacement",
                                "category": "project",
                                "supersedes_id": old["id"],
                            }
                        )
                    )
                self.assertFalse(payload["ok"], payload)
                self.assertEqual(payload["supersedes_id"], old["id"])
                self.assertEqual(payload["target_peer_id"], "other-user")
                self.assertEqual(payload["target_workspace_id"], "hermes")
                self.assertIn("target_scope_id", payload)
            finally:
                store.close()

    def test_explicit_conflicting_scope_returns_target_metadata(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-scope-explicit-") as tmp:
            store = MemoryStore(Path(tmp) / "memory.db")
            provider = self._provider(store)
            old = store.add_fact("Global explicit target", scope_id="")
            try:
                with mock.patch.object(
                    plugin.LocalMemoryProvider, "_refresh_representation"
                ):
                    payload = json.loads(
                        provider._tool_add(
                            {
                                "text": "Explicit directory replacement",
                                "category": "project",
                                "scope_id": "dir:demo",
                                "supersedes_id": old["id"],
                            }
                        )
                    )
                self.assertFalse(payload["ok"], payload)
                self.assertEqual(payload["target_scope_id"], "")
                self.assertEqual(payload["target_peer_id"], "local-user")
            finally:
                store.close()


if __name__ == "__main__":
    unittest.main()
