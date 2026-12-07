"""v1.15 tracked embedding workers and Trash restore re-embedding."""

from __future__ import annotations

import json
import sqlite3
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_prefetch import _load_provider_module

from core.embeddings import EmbeddingIndex, HashEmbeddingProvider
from core.store import MemoryStore
from tui.data import MemoryTUI


class _SleepEmbedder:
    model = "spy"
    dimensions = 2

    def __init__(self, delay: float = 0.15) -> None:
        self.delay = delay
        self.started = threading.Event()

    def is_available(self) -> bool:
        return True

    def embed_one(self, text: str, *, timeout: float | None = None):
        self.started.set()
        time.sleep(self.delay)
        return [1.0, 0.0]

    def close(self) -> None:
        pass


class _SpyIndex:
    def __init__(self) -> None:
        self.upserted: list[tuple[str, str]] = []
        self.closed = False

    def upsert(self, owner_type: str, owner_id: str | int, vector) -> None:
        self.upserted.append((owner_type, str(owner_id)))

    def close(self) -> None:
        self.closed = True


def _new_provider(module):
    provider = object.__new__(module.LocalMemoryProvider)
    provider._store = None
    provider._sessions = None
    provider._embedding_index = None
    provider._embedder = None
    provider._job_worker = None
    provider._embedding_thread = None
    provider._backfill_thread = None
    provider._config = dict(module.DEFAULT_CONFIG)
    provider._peer_id = "local-user"
    provider._workspace_id = "hermes"
    provider._scope_id = ""
    provider._embedding_failures = 0
    provider._embedding_circuit_open_until = 0.0
    provider._embedding_last_error = ""
    provider._embedding_lock = threading.Lock()
    provider._lifecycle_lock = threading.RLock()
    provider._stopping = threading.Event()
    provider._embedding_workers_lock = threading.Lock()
    provider._embedding_workers = set()
    provider._embedding_slots = threading.BoundedSemaphore(2)
    provider._refresh_representation = lambda: None
    return provider


class WorkerShutdownV115Tests(unittest.TestCase):
    def test_shutdown_waits_for_tracked_embedding_worker(self) -> None:
        module = _load_provider_module()
        provider = _new_provider(module)
        embedder = _SleepEmbedder()
        index = _SpyIndex()
        provider._embedder = embedder
        provider._embedding_index = index
        provider._config["shutdown_wait_seconds"] = 2

        with tempfile.TemporaryDirectory(prefix="lm-v115-workers-") as tmp:
            store = MemoryStore(Path(tmp) / "memory.db")
            provider._store = store
            provider._embed_fact(42, "safe embedding text")
            self.assertTrue(embedder.started.wait(timeout=2))

            provider.shutdown()

            self.assertTrue(index.upserted)
            self.assertTrue(index.closed)
            self.assertIsNone(provider._store)
            with self.assertRaises(sqlite3.ProgrammingError):
                store._conn.execute("SELECT 1")

    def test_late_worker_keeps_registry_and_store_open(self) -> None:
        module = _load_provider_module()
        provider = _new_provider(module)
        release = threading.Event()
        started = threading.Event()

        class _BlockedEmbedder:
            model = "spy"
            dimensions = 2

            def is_available(self) -> bool:
                return True

            def embed_one(self, text, *, timeout=None):
                started.set()
                release.wait(timeout=5)
                return [1.0, 0.0]

            def close(self) -> None:
                pass

        index = _SpyIndex()
        provider._embedder = _BlockedEmbedder()
        provider._embedding_index = index
        provider._config["shutdown_wait_seconds"] = 1

        with tempfile.TemporaryDirectory(prefix="lm-v115-late-") as tmp:
            store = MemoryStore(Path(tmp) / "memory.db")
            provider._store = store
            provider._embed_fact(7, "late embedding text")
            self.assertTrue(started.wait(timeout=2))

            self.assertFalse(provider._stop_workers())
            self.assertIsNotNone(provider._store)
            self.assertTrue(provider._embedding_workers)

            release.set()
            deadline = time.time() + 3
            while provider._embedding_workers and time.time() < deadline:
                time.sleep(0.01)
            provider.shutdown()
            self.assertIsNone(provider._store)


class RestoreReembedV115Tests(unittest.TestCase):
    def test_restore_recreates_vector_for_semantic_recall(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-v115-restore-") as tmp:
            db_path = Path(tmp) / "memory.db"
            store = MemoryStore(db_path)
            embedder = HashEmbeddingProvider(128)
            index = EmbeddingIndex(db_path, embedder)
            try:
                fact = store.add_fact(
                    "User prefers jasmine tea", category="user_pref"
                )
                fact_id = int(fact["id"])
                index.upsert(
                    "fact", fact_id, embedder.embed_one(fact["text"])
                )
                store.forget_fact(fact_id)
                self.assertEqual(index.count("fact"), 0)

                result = store.restore_fact(
                    fact_id,
                    embed_fact=lambda fid, text: index.upsert(
                        "fact", fid, embedder.embed_one(text)
                    ),
                )
                self.assertEqual(result["status"], "restored")
                self.assertTrue(result["embedding_queued"])
                self.assertEqual(index.count("fact"), 1)
                scores = index.scores(
                    embedder.embed_one("jasmine tea"), "fact"
                )
                self.assertIn(str(fact_id), scores)
            finally:
                index.close()
                store.close()

    def test_restore_without_embeddings_degrades_to_lexical(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-v115-noembed-") as tmp:
            db_path = Path(tmp) / "memory.db"
            store = MemoryStore(db_path)
            try:
                fact_id = store.add_fact("User likes quiet libraries")["id"]
                store.forget_fact(fact_id)
                result = store.restore_fact(fact_id)
                self.assertEqual(result["status"], "restored")
                self.assertFalse(result["embedding_queued"])
                self.assertTrue(result["needs_embedding"])
                self.assertTrue(store.search("quiet libraries"))
            finally:
                store.close()

    def test_tui_restore_reembeds_when_configured(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-v115-tui-") as tmp:
            home = Path(tmp)
            (home / "local_memory.json").write_text(
                json.dumps(
                    {
                        "semantic_recall": True,
                        "embedding_provider": "hash",
                        "embedding_dimensions": 128,
                        "auto_scope": False,
                    }
                ),
                encoding="utf-8",
            )
            db_path = home / "memory.db"
            store = MemoryStore(db_path)
            fact_id = int(store.add_fact("User likes jazz records")["id"])
            store.forget_fact(fact_id)
            store.close()

            model = MemoryTUI(db_path, home=home)
            try:
                model.trash_index = 0
                result = model.restore_selected_trash()
                self.assertEqual(result["status"], "restored")
            finally:
                model.close()

            store = MemoryStore(db_path)
            embedder = HashEmbeddingProvider(128)
            index = EmbeddingIndex(db_path, embedder)
            try:
                self.assertEqual(index.count("fact"), 1)
                scores = index.scores(
                    embedder.embed_one("jazz records"), "fact"
                )
                self.assertIn(str(fact_id), scores)
            finally:
                index.close()
                store.close()

    def test_provider_restore_tool_queues_embedding(self) -> None:
        module = _load_provider_module()
        provider = _new_provider(module)
        embedder = _SleepEmbedder(delay=0.0)
        index = _SpyIndex()
        provider._embedder = embedder
        provider._embedding_index = index

        with tempfile.TemporaryDirectory(prefix="lm-v115-provider-") as tmp:
            store = MemoryStore(Path(tmp) / "memory.db")
            provider._store = store
            fact_id = int(store.add_fact("Provider restore fact")["id"])
            store.forget_fact(fact_id)
            result = json.loads(provider._tool_restore({"fact_id": fact_id}))
            self.assertTrue(result["ok"])
            self.assertEqual(result["status"], "restored")

            deadline = time.time() + 2
            while not index.upserted and time.time() < deadline:
                time.sleep(0.01)
            self.assertTrue(index.upserted)
            provider.shutdown()


if __name__ == "__main__":
    unittest.main()
