"""Lifecycle safety: no SQLite handle is closed while a worker may use it."""

from __future__ import annotations

import importlib.util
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
        "local_memory_lifecycle_test",
        path,
        submodule_search_locations=[str(path.parent)],
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules["local_memory_lifecycle_test"] = module
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _new_provider(module):
    provider = object.__new__(module.LocalMemoryProvider)
    provider._ctx = None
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
    provider._stopping = threading.Event()
    provider._embedding_workers_lock = threading.Lock()
    provider._embedding_workers = set()
    provider._embedding_slots = None
    return provider


class _BlockableWorker:
    """Worker stub whose run_once blocks until told to finish."""

    def __init__(self) -> None:
        self.release = threading.Event()
        self.started = threading.Event()
        self.stop_called = threading.Event()
        self.stopped = threading.Event()

    def stop(self, timeout: float = 2.0) -> bool:
        self.stop_called.set()
        self.release.set()
        self.stopped.wait(timeout)
        return True


class _SlowThread:
    """Joinable stand-in that stays alive past its timeout."""

    def __init__(self) -> None:
        self.join_calls: list[float] = []

    def join(self, timeout: float = 0.0) -> None:
        self.join_calls.append(timeout)

    def is_alive(self) -> bool:
        return True


class LifecycleInvariantTests(unittest.TestCase):
    def test_close_never_while_worker_running(self) -> None:
        module = _load_provider_module()
        provider = _new_provider(module)

        with tempfile.TemporaryDirectory() as temp:
            store = MemoryStore(Path(temp) / "memory.db")
            sessions = module.SessionRecall(store.db_path)
            provider._store = store
            provider._sessions = sessions
            provider._embedding_index = None
            provider._job_worker = _BlockableWorker()

            worker_done = threading.Event()

            def run_worker() -> None:
                provider._job_worker.started.set()
                provider._job_worker.release.wait(timeout=5)
                provider._job_worker.stopped.set()
                worker_done.set()

            thread = threading.Thread(target=run_worker, daemon=True)
            thread.start()
            self.assertTrue(provider._job_worker.started.wait(timeout=2))

            errors: list[BaseException] = []

            def do_shutdown() -> None:
                try:
                    provider.shutdown()
                except BaseException as exc:  # noqa: BLE001
                    errors.append(exc)

            closer = threading.Thread(target=do_shutdown, daemon=True)
            closer.start()
            self.assertTrue(worker_done.wait(timeout=5))
            closer.join(timeout=5)

            self.assertFalse(errors, f"shutdown raised: {errors!r}")
            self.assertIsNone(provider._job_worker)
            self.assertIsNone(provider._store)
            self.assertIsNone(provider._sessions)

    def test_shutdown_leaves_handles_open_when_worker_late(self) -> None:
        module = _load_provider_module()
        provider = _new_provider(module)

        with tempfile.TemporaryDirectory() as temp:
            store = MemoryStore(Path(temp) / "memory.db")
            provider._store = store
            provider._sessions = None
            provider._embedding_index = None
            provider._job_worker = None
            provider._embedding_thread = _SlowThread()
            provider._backfill_thread = _SlowThread()

            provider.shutdown()

            # Late join: handles must not have been closed.
            self.assertIsNotNone(provider._store)
            store.add_fact("still open")
            self.assertEqual(store.stats()["facts_active"], 1)
            store.close()

    def test_initialize_serializes_with_shutdown(self) -> None:
        module = _load_provider_module()
        provider = _new_provider(module)

        with tempfile.TemporaryDirectory() as temp:
            provider._config = dict(module.DEFAULT_CONFIG)
            provider._config["db_path"] = str(Path(temp) / "memory.db")

            for _ in range(3):
                provider.initialize("session-a", hermes_home=temp)
                self.assertIsNotNone(provider._store)
                provider.shutdown()
                self.assertIsNone(provider._store)

    def test_run_backfill_after_close_is_silent(self) -> None:
        module = _load_provider_module()
        provider = _new_provider(module)

        with tempfile.TemporaryDirectory() as temp:
            store = MemoryStore(Path(temp) / "memory.db")
            sessions = module.SessionRecall(store.db_path)
            provider._store = store
            provider._sessions = sessions
            provider._embedding_index = None
            sessions.close()
            store.close()

            # Late worker path: handles already closed; must not raise.
            provider._run_backfill(Path(temp) / "state.db")


if __name__ == "__main__":
    unittest.main()
