"""Tool-level forget payload should surface the affected fact text first."""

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


class ForgetToolPayloadTests(unittest.TestCase):
    def _provider(self, store: MemoryStore):
        provider = object.__new__(plugin.LocalMemoryProvider)
        provider._store = store
        provider._peer_id = "local-user"
        provider._workspace_id = "hermes"
        provider._scope_id = ""
        provider._scope_auto_resolved = False
        provider._active_scope = ""
        return provider

    def test_retire_payload_orders_status_id_text_before_ok(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-forget-tool-") as tmp:
            store = MemoryStore(Path(tmp) / "memory.db")
            provider = self._provider(store)
            fact = store.add_fact("Forget tool visible alpha")
            try:
                with mock.patch.object(
                    plugin.LocalMemoryProvider, "_refresh_representation"
                ):
                    payload = json.loads(
                        provider._tool_forget({"fact_id": fact["id"]})
                    )
            finally:
                store.close()
            self.assertEqual(list(payload)[:3], ["status", "id", "text"])
            self.assertEqual(payload["status"], "forgotten")
            self.assertEqual(payload["text"], "Forget tool visible alpha")
            self.assertTrue(payload["ok"])

    def test_hard_delete_payload_includes_text(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-forget-hard-") as tmp:
            store = MemoryStore(Path(tmp) / "memory.db")
            provider = self._provider(store)
            fact = store.add_fact("Forget tool visible beta")
            try:
                with mock.patch.object(
                    plugin.LocalMemoryProvider, "_refresh_representation"
                ):
                    payload = json.loads(
                        provider._tool_forget(
                            {"fact_id": fact["id"], "hard": True}
                        )
                    )
            finally:
                store.close()
            self.assertEqual(list(payload)[:3], ["status", "id", "text"])
            self.assertEqual(payload["status"], "hard_deleted")
            self.assertEqual(payload["text"], "Forget tool visible beta")
            self.assertTrue(payload["ok"])


if __name__ == "__main__":
    unittest.main()
