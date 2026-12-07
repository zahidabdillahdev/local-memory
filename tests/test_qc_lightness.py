"""QC: lightweight plugin import footprint and fresh-install doctor health."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import core.doctor as doctor  # noqa: E402
from core.config import _coerce_config  # noqa: E402


class LightweightPluginImportTests(unittest.TestCase):
    def test_plugin_import_and_basic_ops_do_not_load_heavy_modules(self) -> None:
        script = r"""
import importlib.util, json, sys, threading, types
from pathlib import Path

root = Path(".").resolve()
agent = types.ModuleType("agent")
memory_provider = types.ModuleType("agent.memory_provider")

class MemoryProvider:
    pre_compress_checkpoint_api_version = 1

memory_provider.MemoryProvider = MemoryProvider
memory_provider.RecallStatus = None
memory_provider.is_trivial_prompt = lambda text: False
memory_provider.spawn_context_thread = (
    lambda fn, name=None, args=(): threading.Thread(
        target=fn, args=args, name=name, daemon=True
    )
)
sys.modules["agent"] = agent
sys.modules["agent.memory_provider"] = memory_provider

spec = importlib.util.spec_from_file_location(
    "lm_light_probe", root / "__init__.py",
    submodule_search_locations=[str(root)],
)
module = importlib.util.module_from_spec(spec)
sys.modules["lm_light_probe"] = module
spec.loader.exec_module(module)

from core.store import MemoryStore
from core.sessions import SessionRecall

with __import__("tempfile").TemporaryDirectory() as tmp:
    home = Path(tmp)
    store = MemoryStore(home / "local_memory.db")
    sessions = SessionRecall(store.db_path, store=store)
    provider = object.__new__(module.LocalMemoryProvider)
    provider._store = store
    provider._sessions = sessions
    provider._embedder = None
    provider._embedding_index = None
    provider._config = dict(module.DEFAULT_CONFIG)
    provider._home = home
    provider._peer_id = "local-user"
    provider._workspace_id = "hermes"
    provider._scope_id = ""
    provider._scope_auto_resolved = False
    provider._active_scope = ""
    provider._primary = True
    provider._turn_memory_written = False
    provider._session_id = "s"
    provider._last_recall_count = 0
    provider._embedding_failures = 0
    provider._embedding_circuit_open_until = 0.0
    provider._embedding_last_error = ""
    provider._embedding_lock = threading.Lock()
    provider._llm = None
    added = provider._tool_add(
        {"text": "Deploy rollback uses blue-green", "category": "project"}
    )
    block = provider.prefetch("deploy rollback")
    heavy = (
        "torch", "transformers", "sentence_transformers",
        "numpy", "textual", "rich",
    )
    print(json.dumps({
        "heavy": [name for name in heavy if name in sys.modules],
        "added_ok": json.loads(added).get("ok"),
        "recall_chars": len(block),
    }))
    sessions.close()
    store.close()
"""
        completed = subprocess.run(
            [sys.executable, "-c", script],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            timeout=60,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr[-2000:])
        payload = json.loads(completed.stdout.strip().splitlines()[-1])
        self.assertEqual(payload["heavy"], [])
        self.assertTrue(payload["added_ok"])
        self.assertGreater(payload["recall_chars"], 0)


class FreshInstallDoctorTests(unittest.TestCase):
    def test_default_fts5_fresh_home_has_zero_doctor_failures(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-qc-fresh-") as tmp:
            home = Path(tmp)
            config = _coerce_config({})
            config["hermes_home"] = str(home)
            report = doctor.collect_checks(
                home,
                config,
                db_path=home / "local_memory.db",
                backup_dir=home / "backups",
                cache_dir=home / "hf-cache",
                check_network=False,
            )
            failures = [c.id for c in report.checks if c.status == doctor.FAIL]
            self.assertEqual(failures, [])
            checks = {c.id: c for c in report.checks}
            self.assertEqual(checks["embedding:status"].status, doctor.OK)


if __name__ == "__main__":
    unittest.main()
