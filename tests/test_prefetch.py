"""Prefetch should embed the query exactly once and reuse it for facts+sessions."""

from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import threading
import types
import unittest
from pathlib import Path

from core.store import MemoryStore


def _load_provider_module():
    if "agent.memory_provider" not in sys.modules:
        agent = types.ModuleType("agent")
        memory_provider = types.ModuleType("agent.memory_provider")

        class MemoryProvider:
            pre_compress_checkpoint_api_version = 1

        class RecallStatus:
            def __init__(self, label: str, count: int) -> None:
                self.label = label
                self.count = count

        def is_trivial_prompt(text: str) -> bool:
            return False

        def spawn_context_thread(fn, name=None, args=()):
            return threading.Thread(target=fn, args=args, name=name, daemon=True)

        memory_provider.MemoryProvider = MemoryProvider
        memory_provider.RecallStatus = RecallStatus
        memory_provider.is_trivial_prompt = is_trivial_prompt
        memory_provider.spawn_context_thread = spawn_context_thread
        sys.modules["agent"] = agent
        sys.modules["agent.memory_provider"] = memory_provider

    path = Path(__file__).resolve().parents[1] / "__init__.py"
    spec = importlib.util.spec_from_file_location(
        "local_memory_prefetch_test",
        path,
        submodule_search_locations=[str(path.parent)],
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules["local_memory_prefetch_test"] = module
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


class PrefetchSingleEmbedTests(unittest.TestCase):
    def test_query_is_embedded_once_for_facts_and_sessions(self) -> None:
        module = _load_provider_module()

        class FakeEmbedder:
            def __init__(self) -> None:
                self.calls = 0
                self.loaded = False

            def is_available(self) -> bool:
                return True

            def embed_query(self, text: str, *, timeout=None):
                self.calls += 1
                self.loaded = True
                return [1.0, 0.0]

            def embed_one(self, text: str, *, timeout=None):
                return [1.0, 0.0]

        class FakeIndex:
            def scores(self, vector, owner_type, *, limit=50):
                return {}

        class FakeStore:
            def __init__(self) -> None:
                self.fact_calls = 0
                self.metrics: list[dict] = []

            def record_recall_metric(self, *args, **kwargs) -> None:
                self.metrics.append(dict(kwargs))

            def search_hybrid(self, query, *, vector_scores=None, limit=5, **kwargs):
                self.fact_calls += 1
                stats = kwargs.get("stats_out")
                if stats is not None:
                    stats.update(
                        {"candidates": 0, "passed": 0, "gate_dropped": 0, "top_score": 0.0}
                    )
                return []

            def search(self, query, **kwargs):
                return []

            def latest_representation(self, **kwargs):
                return None

        class FakeSessions:
            def __init__(self) -> None:
                self.calls = 0

            def search_summaries_hybrid(
                self, query, *, vector_scores=None, limit=3, **kwargs
            ):
                self.calls += 1
                stats = kwargs.get("stats_out")
                if stats is not None:
                    stats.update(
                        {"candidates": 0, "passed": 0, "gate_dropped": 0, "top_score": 0.0}
                    )
                return []

            def search_summaries(self, query, **kwargs):
                return []

        provider = object.__new__(module.LocalMemoryProvider)
        provider._store = FakeStore()
        provider._sessions = FakeSessions()
        provider._embedder = FakeEmbedder()
        provider._embedding_index = FakeIndex()
        provider._config = dict(module.DEFAULT_CONFIG)
        provider._config.update({"semantic_recall": True})
        provider._peer_id = "local-user"
        provider._workspace_id = "hermes"
        provider._scope_id = ""
        provider._primary = True
        provider._last_recall_count = 0
        provider._embedding_failures = 0
        provider._embedding_circuit_open_until = 0.0
        provider._embedding_last_error = ""
        provider._embedding_lock = threading.Lock()

        provider.prefetch("laptop apa yang aku pakai?")

        self.assertEqual(provider._embedder.calls, 1)
        self.assertEqual(provider._store.fact_calls, 1)
        self.assertEqual(provider._sessions.calls, 1)
        self.assertTrue(provider._store.metrics[-1]["cold"])

        provider.prefetch("laptop apa yang aku pakai?")
        self.assertFalse(provider._store.metrics[-1]["cold"])


class StatsAndProfileTests(unittest.TestCase):
    def test_stats_includes_plugin_version(self) -> None:
        module = _load_provider_module()
        provider = object.__new__(module.LocalMemoryProvider)
        provider._store = MemoryStore(Path(tempfile.mkdtemp()) / "memory.db")
        provider._sessions = None
        provider._embedder = None
        provider._embedding_index = None
        provider._config = dict(module.DEFAULT_CONFIG)
        provider._home = Path(tempfile.mkdtemp())
        provider._peer_id = "local-user"
        provider._workspace_id = "hermes"
        provider._embedding_lock = threading.Lock()
        provider._embedding_failures = 0
        provider._embedding_circuit_open_until = 0.0
        provider._embedding_last_error = ""
        provider._llm = None
        stats = json.loads(provider._tool_stats())
        self.assertTrue(stats["ok"])
        self.assertEqual(stats["plugin_version"], "1.2.0")
        provider._store.close()

    def test_stats_includes_embedding_timeout_seconds(self) -> None:
        module = _load_provider_module()
        provider = object.__new__(module.LocalMemoryProvider)
        provider._store = MemoryStore(Path(tempfile.mkdtemp()) / "memory.db")
        provider._sessions = None
        provider._embedder = None
        provider._embedding_index = None
        provider._config = dict(module.DEFAULT_CONFIG)
        provider._config.update({"embedding_timeout": 42.5})
        provider._home = Path(tempfile.mkdtemp())
        provider._peer_id = "local-user"
        provider._workspace_id = "hermes"
        provider._embedding_lock = threading.Lock()
        provider._embedding_failures = 0
        provider._embedding_circuit_open_until = 0.0
        provider._embedding_last_error = ""
        provider._llm = None
        stats = json.loads(provider._tool_stats())
        self.assertTrue(stats["ok"])
        self.assertEqual(stats["embedding_timeout_seconds"], 42.5)
        provider._store.close()

    def test_approve_refreshes_profile(self) -> None:
        module = _load_provider_module()
        with tempfile.TemporaryDirectory() as temp:
            store = MemoryStore(Path(temp) / "memory.db")
            try:
                provider = object.__new__(module.LocalMemoryProvider)
                provider._store = store
                provider._embedder = None
                provider._embedding_index = None
                provider._config = dict(module.DEFAULT_CONFIG)
                provider._config.update(
                    {
                        "semantic_recall": False,
                        "representation_enabled": True,
                        "representation_llm_enabled": False,
                    }
                )
                provider._peer_id = "local-user"
                provider._workspace_id = "hermes"
                provider._scope_id = ""
                provider._turn_memory_written = False
                refreshes: list[int] = []
                provider._refresh_representation = lambda: refreshes.append(1)
                from core.extraction import ObservationResolver
                provider._resolver = ObservationResolver(store)

                result = provider._tool_add({"text": "User memakai Zed"})
                self.assertEqual(json.loads(result)["status"], "created")
                self.assertEqual(len(refreshes), 1)

                obs_id = store.add_observation(
                    "s1",
                    "User suka warna biru",
                    type="preference",
                    confidence=0.9,
                )["id"]
                result = json.loads(provider._tool_approve({"id": obs_id}))
                self.assertEqual(result["status"], "created")
                self.assertEqual(len(refreshes), 2)
            finally:
                store.close()

    def test_profile_snippet_truncation_limit(self) -> None:
        from core.consolidation import _shorten_profile_item

        long_text = (
            "User memakai laptop untuk pengembangan Hermes dan Zed editor "
            "sebagai daily driver utama di kantor dan di rumah untuk semua "
            "project aktif serta berbagai kebutuhan pengembangan perangkat "
            "lunak lainnya setiap hari"
        )
        shortened = _shorten_profile_item(long_text)
        self.assertLessEqual(len(shortened), 163)
        self.assertTrue(shortened.endswith("..."))

        short_text = "User suka kopi"
        self.assertEqual(_shorten_profile_item(short_text), short_text)


class ProviderWriteTests(unittest.TestCase):
    def test_add_and_duplicate_refresh_profile(self) -> None:
        module = _load_provider_module()
        with tempfile.TemporaryDirectory() as temp:
            store = MemoryStore(Path(temp) / "memory.db")
            try:
                provider = object.__new__(module.LocalMemoryProvider)
                provider._store = store
                provider._embedder = None
                provider._embedding_index = None
                provider._config = dict(module.DEFAULT_CONFIG)
                provider._config.update(
                    {
                        "semantic_recall": False,
                        "representation_enabled": True,
                        "representation_llm_enabled": False,
                    }
                )
                provider._peer_id = "local-user"
                provider._workspace_id = "hermes"
                provider._scope_id = ""
                provider._turn_memory_written = False
                refreshes: list[int] = []
                provider._refresh_representation = lambda: refreshes.append(1)

                first = json.loads(
                    provider._tool_add({"text": "User memakai Zed"})
                )
                second = json.loads(
                    provider._tool_add({"text": "User memakai Zed"})
                )
                self.assertEqual(first["status"], "created")
                self.assertEqual(second["status"], "duplicate")
                self.assertEqual(len(refreshes), 2)
                fact = store.get_fact(first["id"])
                self.assertEqual(fact["recall_count"], 1)
                self.assertGreater(fact["importance"], 0.6)
            finally:
                store.close()



if __name__ == "__main__":
    unittest.main()
