"""Regression tests for live prefetch bugs: retired facts and active session."""

from __future__ import annotations

import sys
import tempfile
import threading
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TESTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(TESTS_DIR))

from test_retrieval_v2 import _load_provider_module  # noqa: E402

from core.recall import build_prefetch_block  # noqa: E402
from core.store import MemoryStore  # noqa: E402

plugin = _load_provider_module()


def _provider(store: MemoryStore):
    provider = object.__new__(plugin.LocalMemoryProvider)
    provider._store = store
    provider._sessions = None
    provider._embedder = None
    provider._embedding_index = None
    provider._embedding_failures = 0
    provider._embedding_circuit_open_until = 0.0
    provider._embedding_last_error = ""
    provider._embedding_lock = threading.Lock()
    provider._config = dict(plugin.DEFAULT_CONFIG)
    provider._config.update(
        {
            "temporal_arm_weight": 0.4,
            "session_prefetch_limit": 0,
            "representation_inject": False,
            "prefetch_limit": 12,
        }
    )
    provider._peer_id = "local-user"
    provider._workspace_id = "hermes"
    provider._scope_id = ""
    provider._scope_auto_resolved = False
    provider._active_scope = ""
    provider._primary = True
    provider._last_recall_count = 0
    provider._session_id = "local-" + "a" * 64
    provider._active_session_ids = {provider._session_id}
    return provider


class PrefetchLiveBugTests(unittest.TestCase):
    def test_active_fact_wins_over_identical_retired_fact(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-live-prefetch-") as tmp:
            store = MemoryStore(Path(tmp) / "memory.db")
            old = store.add_fact("We use PostgreSQL before the migration")
            active = store.add_fact(
                "We use PostgreSQL before the migration",
                supersedes_id=int(old["id"]),
            )
            provider = _provider(store)
            try:
                block = provider.prefetch("What did we use before?")
            finally:
                store.close()
        self.assertIn(f"[F#{int(active['id'])}]", block)
        self.assertNotIn(f"[F#{int(old['id'])}]", block)
        self.assertIn("[current]", block)
        self.assertNotIn("[superseded", block)

    def test_active_session_exclusion_uses_lineage_and_real_id_format(self) -> None:
        child = "local-" + "b" * 64
        parent = "local-" + "c" * 64
        sessions = [
            {
                "session_id": child,
                "title": "Active child",
                "summary": "Active child summary",
                "started_at": "2026-12-07T16:23:00+00:00",
                "updated_at": "2026-12-07T16:23:00+00:00",
            },
            {
                "session_id": parent,
                "title": "Active parent",
                "summary": "Active parent summary",
                "started_at": "2026-12-07T16:18:00+00:00",
                "updated_at": "2026-12-07T16:18:00+00:00",
            },
            {
                "session_id": "local-" + "d" * 64,
                "title": "Older session",
                "summary": "Older summary",
                "started_at": "2026-12-07T09:00:00+00:00",
                "updated_at": "2026-12-07T09:00:00+00:00",
            },
        ]
        block, _ = build_prefetch_block(
            [],
            sessions,
            budget=3000,
            session_limit=5,
            exclude_session_ids=[child, parent],
        )
        self.assertNotIn("Active child summary", block)
        self.assertNotIn("Active parent summary", block)
        self.assertIn("Older summary", block)

        provider = _provider_for_session_ids(child, {parent})
        provider.on_session_switch(parent, parent_session_id=child, reset=False)
        self.assertIn(child, provider._active_session_ids)
        self.assertIn(parent, provider._active_session_ids)
        provider.on_session_switch("local-" + "e" * 64, reset=True)
        self.assertEqual(provider._prefetch_session_ids(), ["local-" + "e" * 64])


def _provider_for_session_ids(current: str, active: set[str]):
    provider = object.__new__(plugin.LocalMemoryProvider)
    provider._session_id = current
    provider._active_session_ids = set(active)
    provider._session_started = ""
    return provider


if __name__ == "__main__":
    unittest.main()
