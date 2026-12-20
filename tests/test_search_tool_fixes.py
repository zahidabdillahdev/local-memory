"""Regression coverage for session-search and event-search tool fixes."""

from __future__ import annotations

import json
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

from core.sessions import (  # noqa: E402
    MAX_EVENT_CHARS,
    MAX_EVENT_CHARS_LIMIT,
    MIN_EVENT_CHARS,
    SessionRecall,
    clamp_event_chars,
)
from core.store import MemoryStore  # noqa: E402

plugin = _load_provider_module()


def _provider(store: MemoryStore, sessions: SessionRecall | None = None):
    provider = object.__new__(plugin.LocalMemoryProvider)
    provider._store = store
    provider._sessions = sessions
    provider._embedder = None
    provider._embedding_index = None
    provider._config = dict(plugin.DEFAULT_CONFIG)
    provider._config.update(
        {
            "representation_inject": False,
            "session_prefetch_limit": 0,
        }
    )
    provider._peer_id = "local-user"
    provider._workspace_id = "hermes"
    provider._scope_id = ""
    provider._scope_auto_resolved = False
    provider._active_scope = ""
    provider._primary = True
    provider._preview_mode = True
    provider._embedding_failures = 0
    provider._embedding_circuit_open_until = 0.0
    provider._embedding_last_error = ""
    provider._embedding_lock = threading.Lock()
    return provider


class EventSnippetLengthTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tempdir = tempfile.TemporaryDirectory(prefix="lm-search-events-")
        self.db_path = Path(self.tempdir.name) / "memory.db"
        self.store = MemoryStore(self.db_path)
        self.recall = SessionRecall(self.db_path)

    def tearDown(self) -> None:
        self.recall.close()
        self.store.close()
        self.tempdir.cleanup()

    def test_default_snippet_is_bounded_and_marks_truncation(self) -> None:
        self.store.archive_turn("s-long", "SQLite " + "detail " * 200, "noted")
        rows = self.recall.search_events("SQLite")
        self.assertEqual(len(rows), 1)
        self.assertLessEqual(len(rows[0]["snippet"]), MAX_EVENT_CHARS)
        self.assertTrue(rows[0]["truncated"])

    def test_max_chars_returns_longer_untruncated_snippet(self) -> None:
        content = "SQLite " + "x" * 700
        self.store.archive_turn("s-700", content, "noted")
        rows = self.recall.search_events("SQLite", max_chars=1200)
        self.assertEqual(len(rows), 1)
        self.assertGreater(len(rows[0]["snippet"]), MAX_EVENT_CHARS)
        self.assertFalse(rows[0]["truncated"])
        self.assertEqual(rows[0]["snippet"], content)

    def test_max_chars_is_clamped(self) -> None:
        self.store.archive_turn("s-2500", "SQLite " + "y" * 2500, "noted")
        rows = self.recall.search_events("SQLite", max_chars=99999)
        self.assertEqual(len(rows), 1)
        self.assertLessEqual(len(rows[0]["snippet"]), MAX_EVENT_CHARS_LIMIT)
        self.assertTrue(rows[0]["truncated"])
        self.assertEqual(clamp_event_chars(5), MIN_EVENT_CHARS)
        self.assertEqual(clamp_event_chars("bad"), MAX_EVENT_CHARS)
        self.assertEqual(clamp_event_chars(99999), MAX_EVENT_CHARS_LIMIT)

    def test_tool_forwards_max_chars_and_reports_truncation(self) -> None:
        self.store.archive_turn("s-tool", "SQLite " + "z" * 800, "noted")
        provider = _provider(self.store, self.recall)
        default_payload = json.loads(
            provider._tool_search_events({"query": "SQLite"})
        )
        self.assertTrue(default_payload["ok"])
        self.assertTrue(default_payload["results"][0]["truncated"])
        payload = json.loads(
            provider._tool_search_events({"query": "SQLite", "max_chars": 1500})
        )
        self.assertTrue(payload["ok"])
        row = payload["results"][0]
        self.assertGreater(len(row["snippet"]), MAX_EVENT_CHARS)
        self.assertFalse(row["truncated"])

    def test_tool_schema_exposes_max_chars(self) -> None:
        provider = object.__new__(plugin.LocalMemoryProvider)
        schemas = {item["name"]: item for item in provider._all_tool_schemas()}
        params = schemas["local_memory_search_events"]["parameters"]["properties"]
        self.assertEqual(params["max_chars"]["minimum"], 100)
        self.assertEqual(params["max_chars"]["maximum"], 2000)
        self.assertEqual(params["max_chars"]["default"], 500)


class SessionSearchHybridToolTests(unittest.TestCase):
    def test_search_sessions_tool_handles_semantic_summary_path(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-search-sessions-") as tmp:
            db_path = Path(tmp) / "memory.db"
            store = MemoryStore(db_path)
            sessions = SessionRecall(db_path)
            try:
                sessions.upsert_summary(
                    "s-hybrid",
                    "We debugged SQLite FTS5 and local memory sessions.",
                    title="Local memory debugging",
                    topics="sqlite fts5 local memory",
                    message_count=2,
                    source="test",
                )
                provider = _provider(store, sessions)
                provider._can_embed = lambda: True
                provider._embed_query = lambda _query: [0.5, 0.5]
                provider._embedding_scores = (
                    lambda _kind, _vector, limit=0: {"s-hybrid": 1.0}
                )
                payload = json.loads(
                    provider._tool_search_sessions({"query": "SQLite"})
                )
                self.assertTrue(payload["ok"])
                self.assertEqual(payload["mode"], "hybrid")
                self.assertGreaterEqual(payload["count"], 1)
                ids = [row.get("session_id") for row in payload["results"]]
                self.assertIn("s-hybrid", ids)
            finally:
                sessions.close()
                store.close()


if __name__ == "__main__":
    unittest.main()
