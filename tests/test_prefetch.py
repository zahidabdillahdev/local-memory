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
        self.assertEqual(stats["plugin_version"], "1.4.0")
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



class PrefetchRelevanceGateTests(unittest.TestCase):
    def _make_provider(self, module, rows, *, config=None):
        class FakeEmbedder:
            def is_available(self):
                return True

            def embed_query(self, text, *, timeout=None):
                return [1.0, 0.0]

            def embed_one(self, text, *, timeout=None):
                return [1.0, 0.0]

        class FakeIndex:
            def scores(self, vector, owner_type, *, limit=50):
                return {}

        class FakeStore:
            def __init__(self):
                self.metrics = []

            def record_recall_metric(self, *args, **kwargs):
                self.metrics.append(dict(kwargs))

            def search_hybrid(self, query, *, vector_scores=None, limit=5, **kwargs):
                stats = kwargs.get("stats_out")
                if stats is not None:
                    stats.update(
                        {
                            "candidates": len(rows),
                            "passed": len(rows),
                            "gate_dropped": 0,
                            "top_score": max(
                                (row["match_score"] for row in rows), default=0.0
                            ),
                        }
                    )
                return [dict(row) for row in rows]

            def search(self, query, **kwargs):
                return [dict(row) for row in rows]

            def list_facts(self, *args, **kwargs):
                return []

            def latest_representation(self, **kwargs):
                return None

        class FakeSessions:
            def search_summaries_hybrid(
                self, query, *, vector_scores=None, limit=3, **kwargs
            ):
                stats = kwargs.get("stats_out")
                if stats is not None:
                    stats.update(
                        {
                            "candidates": 0,
                            "passed": 0,
                            "gate_dropped": 0,
                            "top_score": 0.0,
                        }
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
        provider._config.update(
            {
                "semantic_recall": True,
                "representation_inject": False,
                "session_prefetch_limit": 0,
            }
        )
        if config:
            provider._config.update(config)
        provider._peer_id = "local-user"
        provider._workspace_id = "hermes"
        provider._scope_id = ""
        provider._primary = True
        provider._last_recall_count = 0
        provider._embedding_failures = 0
        provider._embedding_circuit_open_until = 0.0
        provider._embedding_last_error = ""
        provider._embedding_lock = threading.Lock()
        return provider

    @staticmethod
    def _fact_row(fact_id, text, score, *, category="general"):
        return {
            "id": fact_id,
            "text": text,
            "match_score": score,
            "trust": 0.9,
            "category": category,
            "source": "user",
            "created_at": "2026-11-30T00:00:00+00:00",
            "valid_to": None,
            "superseded_by": None,
        }

    def test_relative_floor_drops_weak_facts_before_selection(self) -> None:
        module = _load_provider_module()
        rows = [
            self._fact_row(1, "Alpha laptop note", 0.90),
            self._fact_row(2, "Beta laptop note", 0.85),
            self._fact_row(3, "Weak noise note", 0.45),
            self._fact_row(4, "Other noise note", 0.40),
        ]
        provider = self._make_provider(module, rows, config={"prefetch_limit": 3})
        trace: dict = {}
        block = provider.prefetch("laptop apa yang dipakai?", trace_out=trace)
        self.assertIn("Alpha laptop note", block)
        self.assertIn("Beta laptop note", block)
        self.assertNotIn("Weak noise note", block)
        self.assertNotIn("Other noise note", block)
        self.assertEqual(
            trace["prefetch_relative_floor"],
            {"ratio": 0.6, "before": 4, "after": 2},
        )

        disabled = self._make_provider(
            module,
            rows,
            config={"prefetch_limit": 3, "prefetch_relative_floor": 0.0},
        )
        block = disabled.prefetch("laptop apa yang dipakai?")
        self.assertIn("Weak noise note", block)
        self.assertNotIn("Other noise note", block)

    def test_relative_floor_ignores_filtered_mirror_candidates(self) -> None:
        module = _load_provider_module()
        rows = [
            {
                **self._fact_row(1, "Mirror preference note", 0.70),
                "source": "builtin-memory",
            },
            self._fact_row(2, "Local useful fact", 0.41),
        ]
        provider = self._make_provider(module, rows, config={"prefetch_limit": 5})
        block = provider.prefetch("apa preferensi saya?")
        self.assertIn("Local useful fact", block)
        self.assertNotIn("Mirror preference note", block)

    def test_config_schema_and_reader_include_prefetch_gate(self) -> None:
        module = _load_provider_module()
        provider = module.LocalMemoryProvider()
        keys = {item["key"] for item in provider.get_config_schema()}
        self.assertIn("prefetch_relative_floor", keys)
        self.assertIn("prefetch_expand_linked", keys)
        with tempfile.TemporaryDirectory(prefix="lm-prefetch-config-") as temp:
            fields = provider.read_config_fields(str(Path(temp)))
            self.assertEqual(fields["values"]["prefetch_relative_floor"], 0.6)
            self.assertTrue(fields["values"]["prefetch_expand_linked"])

    def test_linked_expansion_toggle_controls_prefetch(self) -> None:
        module = _load_provider_module()
        rows = [
            self._fact_row(1, "Alpha laptop note", 0.90),
            self._fact_row(2, "Beta laptop note", 0.90),
        ]
        calls = []

        def fake_expand(facts, **kwargs):
            calls.append(kwargs)
            extra = self._fact_row(99, "Linked neighbor note", 0.0)
            return [*facts, extra]

        provider = self._make_provider(module, rows, config={"prefetch_limit": 2})
        provider._expand_linked_facts = fake_expand
        block = provider.prefetch("laptop apa yang dipakai?")
        self.assertEqual(len(calls), 1)
        self.assertIn("Linked neighbor note", block)

        calls.clear()
        provider = self._make_provider(
            module,
            rows,
            config={"prefetch_limit": 2, "prefetch_expand_linked": False},
        )
        provider._expand_linked_facts = fake_expand
        block = provider.prefetch("laptop apa yang dipakai?")
        self.assertEqual(calls, [])
        self.assertNotIn("Linked neighbor note", block)


if __name__ == "__main__":
    unittest.main()
