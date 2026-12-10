"""Embedding index and hybrid-search tests (no network, no numpy)."""

from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import threading
import time
import types
import unittest
from pathlib import Path
from typing import Sequence
from unittest.mock import patch

TESTS_DIR = Path(__file__).resolve().parent
if str(TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(TESTS_DIR))

from secret_scope_helpers import fake_secret_scope  # noqa: E402

from core.config import DEFAULT_CONFIG, _coerce_config, _load_config  # noqa: E402
from core.embeddings import (  # noqa: E402
    _HF_QUERY_CACHE,
    BytePlusEmbeddingProvider,
    CachedEmbedder,
    EmbeddingConfig,
    EmbeddingIndex,
    EmbeddingProvider,
    EmbeddingTimeoutError,
    HashEmbeddingProvider,
    LocalHFEmbeddingProvider,
    build_embedder,
    cosine,
    pack_vector,
    unpack_vector,
)  # noqa: E402
from core.sessions import SessionRecall  # noqa: E402
from core.store import MemoryStore  # noqa: E402


class _FakeResponse:
    def __init__(self, payload: dict) -> None:
        self._body = json.dumps(payload).encode("utf-8")

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def read(self) -> bytes:
        return self._body


class EmbeddingTests(unittest.TestCase):
    def test_hash_embedder_is_deterministic(self) -> None:
        provider = HashEmbeddingProvider(128)
        first = provider.embed_one("hermes local memory")
        second = provider.embed_one("hermes local memory")
        self.assertEqual(first, second)
        self.assertEqual(len(first), 128)
        self.assertAlmostEqual(cosine(first, second), 1.0, places=5)

    def test_pack_round_trip(self) -> None:
        values = [0.25, -0.5, 0.75]
        self.assertEqual(unpack_vector(pack_vector(values), 3), values)

    def test_config_requires_explicit_enable(self) -> None:
        self.assertIsNone(build_embedder({"embedding_provider": "hash"}))
        config = EmbeddingConfig.from_config(
            {"semantic_recall": True, "embedding_provider": "hash"}
        )
        self.assertTrue(config.enabled)

    def test_byteplus_multimodal_request_and_response_shape(self) -> None:
        config = EmbeddingConfig(
            enabled=True,
            provider="byteplus",
            model="skylark-embedding-vision-251215",
            dimensions=1024,
            base_url="https://ark.example/api/v3",
            api_key_env="TEST_ARK_KEY",
        )
        provider = BytePlusEmbeddingProvider(config)
        payload = {
            "object": "list",
            "model": config.model,
            "data": {"object": "embedding", "embedding": [0.1] * 1024},
            "usage": {"prompt_tokens": 3, "total_tokens": 3},
        }
        with fake_secret_scope({"TEST_ARK_KEY": "test-key"}), patch(
            "core.embeddings._open_embedding_request", return_value=_FakeResponse(payload)
        ) as mocked:
            vectors = provider.embed(["The sky is blue"])
            self.assertTrue(provider.is_available())
        self.assertEqual(len(vectors), 1)
        self.assertEqual(len(vectors[0]), 1024)
        request = mocked.call_args.args[0]
        body = json.loads(request.data.decode("utf-8"))
        self.assertEqual(body["model"], config.model)
        self.assertEqual(body["dimensions"], 1024)
        self.assertEqual(body["input"], [{"type": "text", "text": "The sky is blue"}])


    def test_byteplus_instructions_are_separate_for_query_and_corpus(self) -> None:
        config = EmbeddingConfig(
            enabled=True,
            provider="byteplus",
            model="skylark-embedding-vision-251215",
            dimensions=1024,
            base_url="https://ark.example/api/v3",
            api_key_env="TEST_ARK_KEY",
            query_instruction="Find memories that answer this question",
            corpus_instruction="Represent this personal memory for retrieval",
        )
        provider = BytePlusEmbeddingProvider(config)
        payload = {"data": {"embedding": [0.1] * 1024}}
        with fake_secret_scope({"TEST_ARK_KEY": "test-key"}), patch(
            "core.embeddings._open_embedding_request", return_value=_FakeResponse(payload)
        ) as mocked:
            provider.embed_query("what tone do I like?", timeout=2.0)
            provider.embed(["User likes a friendly tone."], timeout=20.0)
        query_body = json.loads(mocked.call_args_list[0].args[0].data.decode("utf-8"))
        corpus_body = json.loads(mocked.call_args_list[1].args[0].data.decode("utf-8"))
        self.assertIn("Find memories that answer this question", query_body["instructions"])
        self.assertIn("Represent this personal memory for retrieval", corpus_body["instructions"])
        self.assertIn("Target_modality: text.", query_body["instructions"])
        self.assertNotEqual(query_body["instructions"], corpus_body["instructions"])


    def test_local_hf_uses_query_lru_cache(self) -> None:
        calls: list[str] = []

        def fake_embed_query(self, text: str, *, timeout=None):
            calls.append(text)
            return [1.0, 0.0]

        config = {
            "semantic_recall": True,
            "embedding_provider": "huggingface",
            "embedding_model": "fake-qwen",
            "embedding_dimensions": 2,
            "local_files_only": True,
        }
        with patch.object(
            LocalHFEmbeddingProvider, "is_available", return_value=True
        ), patch.object(
            LocalHFEmbeddingProvider, "embed_query", fake_embed_query
        ):
            embedder = build_embedder(config)
            self.assertIsNotNone(embedder)
            assert embedder is not None
            self.assertEqual(embedder._max_entries, 128)
            first = embedder.embed_query("same query")
            second = embedder.embed_query("same query")
        self.assertEqual(calls, ["same query"])
        self.assertEqual(first, second)

    def test_local_hf_shared_query_cache_across_instances(self) -> None:
        _HF_QUERY_CACHE.clear()
        config = EmbeddingConfig(
            enabled=True,
            provider="huggingface",
            model="fake-qwen-shared",
            dimensions=2,
            local_files_only=True,
        )
        calls: list[list[str]] = []

        def fake_encode(texts, *, query=False):
            calls.append(list(texts))
            return [[1.0, 0.0]]

        first = LocalHFEmbeddingProvider(config)
        second = LocalHFEmbeddingProvider(config)
        first._encode = fake_encode
        second._encode = fake_encode
        first.embed_query("shared local query")
        second.embed_query("shared local query")
        self.assertEqual(len(calls), 1)
        _HF_QUERY_CACHE.clear()

    def test_clear_can_scope_to_one_owner_type(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            store = MemoryStore(Path(temp) / "memory.db")
            index = EmbeddingIndex(store.db_path, HashEmbeddingProvider(128))
            try:
                fact_id = store.add_fact("temporary fact")["id"]
                index.upsert("fact", fact_id, index._embedder.embed_one("temporary fact"))
                index.upsert("summary", "s1", index._embedder.embed_one("summary"))
                self.assertEqual(index.clear(owner_type="fact"), 1)
                self.assertEqual(index.count("fact"), 0)
                self.assertEqual(index.count("summary"), 1)
            finally:
                index.close()
                store.close()

    def test_hard_forget_removes_fact_embedding(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            store = MemoryStore(Path(temp) / "memory.db")
            index = EmbeddingIndex(store.db_path, HashEmbeddingProvider(128))
            try:
                fact_id = store.add_fact("temporary fact")["id"]
                index.upsert("fact", fact_id, index._embedder.embed_one("temporary fact"))
                self.assertEqual(index.count("fact"), 1)
                store.forget_fact(fact_id, hard=True)
                self.assertEqual(index.count("fact"), 0)
            finally:
                index.close()
                store.close()


    def test_local_hf_provider_parses_config_and_uses_query_document_modes(self) -> None:
        config = EmbeddingConfig.from_config(
            {
                "semantic_recall": True,
                "embedding_provider": "huggingface",
                "embedding_model": "Qwen/Qwen3-Embedding-0.6B",
                "embedding_dimensions": 1024,
                "embedding_device": "mps",
                "embedding_dtype": "float16",
                "embedding_max_seq_length": 1024,
                "embedding_local_files_only": True,
                "embedding_query_prompt": "query",
                "embedding_local_batch_size": 8,
            }
        )
        self.assertEqual(config.local_device, "mps")
        self.assertEqual(config.local_dtype, "float16")
        self.assertEqual(config.local_max_seq_length, 1024)
        self.assertTrue(config.local_files_only)
        self.assertEqual(config.local_query_prompt, "query")

        class FakeModel:
            max_seq_length = 1024

            def encode_document(self, texts, **kwargs):
                return [[1.0, 0.0] for _ in texts]

            def encode_query(self, texts, **kwargs):
                return [[0.0, 1.0] for _ in texts]

        provider = LocalHFEmbeddingProvider(config)
        provider._model = FakeModel()
        docs = provider.embed(["a", "b"])
        self.assertEqual(len(docs), 2)
        self.assertAlmostEqual(sum(value * value for value in docs[0]), 1.0, places=5)
        query = provider.embed_query("q")
        self.assertAlmostEqual(query[0], 0.0)
        self.assertAlmostEqual(query[1], 1.0)

    def test_vector_only_candidate_is_returned_by_hybrid_search(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            store = MemoryStore(Path(temp) / "memory.db")
            index = EmbeddingIndex(store.db_path, HashEmbeddingProvider(128))
            try:
                fact_id = store.add_fact(
                    "beta project uses a separate macOS account",
                    category="project",
                )["id"]
                index.upsert("fact", fact_id, index._embedder.embed_one("macOS account"))

                # No FTS term overlaps the query; the vector score must still
                # surface the fact.
                rows = store.search_hybrid(
                    "alpha",
                    vector_scores={str(fact_id): 1.0},
                    limit=5,
                )
                self.assertEqual([row["id"] for row in rows], [fact_id])
                self.assertGreater(rows[0]["vector_score"], 0.9)
            finally:
                index.close()
                store.close()

    def test_peer_filter_is_applied_to_hybrid_search(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            store = MemoryStore(Path(temp) / "memory.db")
            try:
                first = store.add_fact(
                    "shared preference", peer_id="alice"
                )["id"]
                second = store.add_fact(
                    "shared preference", peer_id="bob"
                )["id"]
                rows = store.search_hybrid(
                    "shared preference",
                    vector_scores={str(first): 1.0, str(second): 1.0},
                    limit=10,
                    peer_id="alice",
                )
                self.assertEqual([row["id"] for row in rows], [first])
            finally:
                store.close()

    def test_replay_dedupe_within_window(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            store = MemoryStore(Path(temp) / "memory.db")
            try:
                store.archive_turn("s1", "same user", "same assistant", turn_id="a")
                store.archive_turn("s1", "same user", "same assistant", turn_id="b")
                count = store._conn.execute(
                    "SELECT COUNT(*) FROM events WHERE session_id='s1'"
                ).fetchone()[0]
                self.assertEqual(count, 2)  # one user + one assistant
            finally:
                store.close()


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
        "local_memory_embed_timeout_test",
        path,
        submodule_search_locations=[str(path.parent)],
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules["local_memory_embed_timeout_test"] = module
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


class _BlockingEncodeEmbedder:
    """Fake embedder whose encode blocks on an event (never set in tests)."""

    def __init__(self, release: threading.Event | None = None) -> None:
        self.model = "fake-block"
        self.dimensions = 2
        self.calls = 0
        self.release = release or threading.Event()

    def is_available(self) -> bool:
        return True

    def embed(self, texts, *, timeout=None):
        self.calls += 1
        self.release.wait(timeout=10)
        return [[1.0, 0.0] for _ in texts]

    def embed_one(self, text, *, timeout=None):
        rows = self.embed([text], timeout=timeout)
        return rows[0] if rows else []

    def embed_query(self, text, *, timeout=None):
        self.calls += 1
        self.release.wait(timeout=10)
        return [1.0, 0.0]

    def empty_cache(self) -> None:
        return None

    def interactive_active(self) -> threading.Event:
        return threading.Event()


class InteractiveEmbeddingDeadlineTests(unittest.TestCase):
    def test_embed_query_honors_timeout(self) -> None:
        config = EmbeddingConfig(
            enabled=True,
            provider="huggingface",
            model="fake-qwen",
            dimensions=2,
        )
        provider = LocalHFEmbeddingProvider(config)
        gate = threading.Event()
        provider._encode = lambda texts, *, query=False: (
            gate.wait(timeout=10) or [[1.0, 0.0] for _ in texts]
        )
        try:
            start = time.monotonic()
            with self.assertRaises(EmbeddingTimeoutError):
                provider.embed_query("slow query", timeout=0.05)
            elapsed = time.monotonic() - start
            self.assertLess(elapsed, 0.5)
        finally:
            gate.set()
            provider.close()

    def test_prefetch_falls_back_to_lexical_on_embedding_timeout(self) -> None:
        module = _load_provider_module()
        provider = object.__new__(module.LocalMemoryProvider)
        provider._store = MemoryStore(Path(tempfile.mkdtemp()) / "memory.db")
        provider._sessions = None
        provider._embedder = _BlockingEncodeEmbedder()
        provider._embedding_index = None
        provider._config = dict(module.DEFAULT_CONFIG)
        provider._config.update({"semantic_recall": True})
        provider._peer_id = "local-user"
        provider._workspace_id = "hermes"
        provider._scope_id = ""
        provider._primary = True
        provider._turn_memory_written = False
        provider._last_recall_count = 0
        provider._embedding_failures = 0
        provider._embedding_circuit_open_until = 0.0
        provider._embedding_last_error = ""
        provider._embedding_lock = threading.Lock()
        provider._lifecycle_lock = threading.RLock()
        provider._llm = None
        provider._resolver = None

        def fake_embed_query(query: str):
            raise EmbeddingTimeoutError("deadline")
        provider._embedder.embed_query = fake_embed_query  # type: ignore[method-assign]
        result = provider._embed_query("what laptop do I use")
        self.assertEqual(result, [])
        self.assertEqual(provider._embedding_failures, 0)
        provider._store.close()

    def test_timeout_does_not_open_circuit_breaker(self) -> None:
        module = _load_provider_module()
        provider = object.__new__(module.LocalMemoryProvider)
        provider._config = dict(module.DEFAULT_CONFIG)
        provider._embedding_lock = threading.Lock()
        provider._embedding_failures = 0
        provider._embedding_circuit_open_until = 0.0
        provider._embedding_last_error = ""
        provider._embedder = _BlockingEncodeEmbedder()
        provider._embedding_index = None

        for _ in range(5):
            provider._embed_query("q")
        self.assertFalse(provider._embedding_circuit_open())
        self.assertEqual(provider._embedding_failures, 0)

    def test_query_does_not_deadlock_behind_backfill(self) -> None:
        config = EmbeddingConfig(
            enabled=True,
            provider="huggingface",
            model="fake-qwen",
            dimensions=2,
        )
        provider = LocalHFEmbeddingProvider(config)
        gate = threading.Event()
        provider._encode = lambda texts, *, query=False: (
            gate.wait(timeout=10) or [[1.0, 0.0] for _ in texts]
        )
        provider._query_lock.acquire()
        try:
            start = time.monotonic()
            with self.assertRaises(EmbeddingTimeoutError):
                provider.embed_query("q", timeout=0.05)
            elapsed = time.monotonic() - start
            self.assertLess(elapsed, 0.5)
        finally:
            provider._query_lock.release()
            gate.set()
            provider.close()

    def test_no_embedding_threads_leak_after_shutdown(self) -> None:
        before = {t.name for t in threading.enumerate()}
        config = EmbeddingConfig(
            enabled=True,
            provider="huggingface",
            model="fake-qwen",
            dimensions=2,
        )
        provider = LocalHFEmbeddingProvider(config)
        provider._encode = lambda texts, *, query=False: [[1.0, 0.0] for _ in texts]
        provider.embed_query("warm up", timeout=1.0)
        provider.close()
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            after = {t.name for t in threading.enumerate()}
            spawned = {
                name for name in after - before
                if name.startswith("local-memory-embed-query")
            }
            if not spawned:
                return
            time.sleep(0.02)
        self.fail("embedding executor thread still alive after close")


class _WarmupSpyEmbedder(EmbeddingProvider):
    """Fake local provider that records warmup calls and cold/warm state."""

    def __init__(self, *, fail_warmup: bool = False) -> None:
        self._model = "fake-warmup"
        self._dimensions = 2
        self.loaded = False
        self.warmup_calls = 0
        self.embed_calls = 0
        self._fail_warmup = fail_warmup

    @property
    def model(self) -> str:
        return self._model

    @property
    def provider_name(self) -> str:
        return "fake-warmup"

    @property
    def dimensions(self) -> int:
        return self._dimensions

    def is_available(self) -> bool:
        return True

    def embed(
        self, texts: Sequence[str], *, timeout: float | None = None
    ) -> list[list[float]]:
        self.embed_calls += 1
        return [[1.0, 0.0] for _ in texts]

    def embed_one(
        self, text: str, *, timeout: float | None = None
    ) -> list[float]:
        return self.embed([text], timeout=timeout)[0]

    def embed_query(
        self, text: str, *, timeout: float | None = None
    ) -> list[float]:
        return self.embed([text], timeout=timeout)[0]

    def warmup(self) -> None:
        self.warmup_calls += 1
        self.loaded = True
        if self._fail_warmup:
            raise RuntimeError("warmup exploded")


class EmbeddingWarmupTests(unittest.TestCase):
    """Phase 3: local-only model warmup after the startup backfill."""

    @staticmethod
    def _provider_with_complete_coverage(
        tmp: Path,
        *,
        fail_warmup: bool = False,
        warmup_enabled: bool = True,
    ):
        store = MemoryStore(tmp / "memory.db")
        fact = store.add_fact("Warmup coverage fact")
        sessions = SessionRecall(store.db_path, store=store)
        sessions.upsert_summary("warmup-session", "Warmup coverage summary")
        fake = _WarmupSpyEmbedder(fail_warmup=fail_warmup)
        embedder = CachedEmbedder(fake)
        index = EmbeddingIndex(store.db_path, embedder)
        index.upsert("fact", fact["id"], [1.0, 0.0])
        index.upsert("summary", "warmup-session", [1.0, 0.0])
        module = _load_provider_module()
        provider = object.__new__(module.LocalMemoryProvider)
        provider._store = store
        provider._embedding_index = index
        provider._embedder = embedder
        provider._config = dict(module.DEFAULT_CONFIG)
        provider._config.update(
            {"semantic_recall": True, "embedding_warmup": warmup_enabled}
        )
        provider._embedding_lock = threading.Lock()
        provider._embedding_failures = 0
        provider._embedding_circuit_open_until = 0.0
        provider._embedding_last_error = ""
        return provider, store, index, fake

    def test_backfill_warms_a_cold_model_when_coverage_is_complete(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-warmup-") as tmp:
            provider, store, index, fake = self._provider_with_complete_coverage(
                Path(tmp)
            )
            try:
                self.assertFalse(provider._embedding_is_warm())
                self.assertEqual(fake.warmup_calls, 0)
                self.assertEqual(fake.embed_calls, 0)

                provider._run_embedding_backfill()

                self.assertEqual(fake.embed_calls, 0)
                self.assertEqual(fake.warmup_calls, 1)
                self.assertTrue(provider._embedding_is_warm())
            finally:
                index.close()
                store.close()

    def test_embedding_warmup_false_skips_warmup(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-warmup-off-") as tmp:
            provider, store, index, fake = self._provider_with_complete_coverage(
                Path(tmp), warmup_enabled=False
            )
            try:
                provider._run_embedding_backfill()
                self.assertEqual(fake.warmup_calls, 0)
                self.assertFalse(provider._embedding_is_warm())
            finally:
                index.close()
                store.close()

    def test_warmup_failure_does_not_fail_the_backfill(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-warmup-fail-") as tmp:
            provider, store, index, fake = self._provider_with_complete_coverage(
                Path(tmp), fail_warmup=True
            )
            try:
                logger_name = type(provider).__module__
                with self.assertLogs(logger_name, level="WARNING") as captured:
                    provider._run_embedding_backfill()
                self.assertEqual(fake.warmup_calls, 1)
                messages = "\n".join(captured.output)
                self.assertIn("embedding warmup failed", messages)
                self.assertNotIn("embedding backfill failed", messages)
                self.assertEqual(provider._embedding_failures, 0)
            finally:
                index.close()
                store.close()

    def test_base_provider_warmup_is_a_noop(self) -> None:
        provider = HashEmbeddingProvider(32)
        self.assertIsNone(provider.warmup())

    def test_cached_embedder_delegates_warmup(self) -> None:
        fake = _WarmupSpyEmbedder()
        cached = CachedEmbedder(fake)
        self.assertIsNone(cached.warmup())
        self.assertEqual(fake.warmup_calls, 1)
        self.assertTrue(fake.loaded)

    def test_cached_embedder_warmup_without_provider_hook(self) -> None:
        class _NoWarmup:
            model = "legacy"
            dimensions = 2
            provider_name = "legacy"

            def is_available(self) -> bool:
                return True

        cached = CachedEmbedder(_NoWarmup())  # type: ignore[arg-type]
        self.assertIsNone(cached.warmup())

    def test_embedding_index_delegates_warmup(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-index-warmup-") as tmp:
            store = MemoryStore(Path(tmp) / "memory.db")
            fake = _WarmupSpyEmbedder()
            index = EmbeddingIndex(store.db_path, CachedEmbedder(fake))
            try:
                self.assertIsNone(index.warmup())
                self.assertEqual(fake.warmup_calls, 1)
            finally:
                index.close()
                store.close()

    def test_local_hf_warmup_loads_local_weights_only(self) -> None:
        config = EmbeddingConfig(
            enabled=True,
            provider="huggingface",
            model="fake-qwen",
            dimensions=2,
            local_files_only=True,
        )
        provider = LocalHFEmbeddingProvider(config)
        try:
            with patch.object(
                provider, "_ensure_model", return_value=object()
            ) as ensure_model:
                self.assertIsNone(provider.warmup())
            ensure_model.assert_called_once_with()
        finally:
            provider.close()

    def test_local_hf_warmup_skips_online_model_loading(self) -> None:
        config = EmbeddingConfig(
            enabled=True,
            provider="huggingface",
            model="fake-qwen",
            dimensions=2,
            local_files_only=False,
        )
        provider = LocalHFEmbeddingProvider(config)
        try:
            with patch.object(
                provider, "_ensure_model", return_value=object()
            ) as ensure_model:
                self.assertIsNone(provider.warmup())
            ensure_model.assert_not_called()
        finally:
            provider.close()

    def test_config_default_and_coercion_for_embedding_warmup(self) -> None:
        self.assertTrue(DEFAULT_CONFIG["embedding_warmup"])
        self.assertTrue(_coerce_config({})["embedding_warmup"])
        self.assertFalse(
            _coerce_config({"embedding_warmup": "false"})["embedding_warmup"]
        )
        self.assertFalse(
            _coerce_config({"embedding_warmup": 0})["embedding_warmup"]
        )
        self.assertTrue(
            _coerce_config({"embedding_warmup": "not-a-bool"})[
                "embedding_warmup"
            ]
        )
        with tempfile.TemporaryDirectory(prefix="lm-warmup-config-") as tmp:
            home = Path(tmp)
            (home / "local_memory.json").write_text(
                json.dumps({"embedding_warmup": False}), encoding="utf-8"
            )
            self.assertFalse(_load_config(home)["embedding_warmup"])


if __name__ == "__main__":
    unittest.main()
