"""Regression: TUI entrypoint must load under Hermes' dynamic plugin package."""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

_SCRIPT = r'''
import importlib
import importlib.util
import os
import sys
import threading
import types
from pathlib import Path

root = Path(os.environ["LM_PLUGIN_ROOT"])

agent = types.ModuleType("agent")
memory_provider = types.ModuleType("agent.memory_provider")

class MemoryProvider:
    pre_compress_checkpoint_api_version = 2

class RecallStatus:
    def __init__(self, label, count):
        self.label = label
        self.count = count

def is_trivial_prompt(text):
    return False

def spawn_context_thread(fn, name=None, args=()):
    return threading.Thread(target=fn, args=args, name=name, daemon=True)

memory_provider.MemoryProvider = MemoryProvider
memory_provider.RecallStatus = RecallStatus
memory_provider.is_trivial_prompt = is_trivial_prompt
memory_provider.spawn_context_thread = spawn_context_thread
sys.modules["agent"] = agent
sys.modules["agent.memory_provider"] = memory_provider

parent_name = "_hermes_user_memory"
parent = types.ModuleType(parent_name)
parent.__path__ = []
sys.modules[parent_name] = parent
package_name = parent_name + ".local_memory__source_test"
spec = importlib.util.spec_from_file_location(
    package_name,
    root / "__init__.py",
    submodule_search_locations=[str(root)],
)
assert spec is not None and spec.loader is not None
package = importlib.util.module_from_spec(spec)
sys.modules[package_name] = package
spec.loader.exec_module(package)

cli = importlib.import_module(package_name + ".core.cli")
main = cli._load_tui_main()
assert callable(main), main
print("tui_import_ok")
'''


class CliTuiDynamicImportTests(unittest.TestCase):
    def test_tui_loads_without_plugin_root_on_sys_path(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-tui-import-") as tmp:
            env = dict(os.environ)
            env.pop("PYTHONPATH", None)
            env["LM_PLUGIN_ROOT"] = str(ROOT)
            completed = subprocess.run(
                [sys.executable, "-c", _SCRIPT],
                cwd=tmp,
                env=env,
                capture_output=True,
                text=True,
                timeout=60,
            )
        self.assertEqual(completed.returncode, 0, completed.stderr[-4000:])
        self.assertIn("tui_import_ok", completed.stdout)


if __name__ == "__main__":
    unittest.main()
