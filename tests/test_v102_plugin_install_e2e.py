"""v1.0.2 end-to-end plugin install validation.

Two layers:
1. Hermetic: stage the working tree as a local git repo, copy it into a fresh
   ``HERMES_HOME/plugins/local-memory`` install layout, and run the new
   ``stats`` + ``compact`` commands from the installed copy.
2. Host E2E (opt in with ``LOCAL_MEMORY_HOST_E2E=1`` when ``hermes`` is
   available): ``hermes plugins install file://... --no-deps --no-enable`` into
   a fresh isolated HERMES_HOME, ``hermes plugins validate <installed_dir>
   --json``, enable the plugin, then run ``stats`` and ``compact --dry-run``
   through the installed host. Enabling installs only the plugin's declared
   base dependencies; the local embedding stack is the optional
   ``local-embeddings`` extra, so this stays opt-in.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HERMES = shutil.which("hermes")
HOST_E2E = bool(HERMES) and os.environ.get("LOCAL_MEMORY_HOST_E2E") == "1"
IGNORE = shutil.ignore_patterns(
    ".git",
    ".venv",
    "__pycache__",
    "*.pyc",
    ".pytest_cache",
    ".ruff_cache",
    "dist",
    "build",
    "*.egg-info",
    ".DS_Store",
)


def _stage_git_repo(home: Path) -> Path:
    source = home / "source"
    shutil.copytree(ROOT, source, ignore=IGNORE)
    env = {
        **os.environ,
        "GIT_AUTHOR_NAME": "local-memory QC",
        "GIT_AUTHOR_EMAIL": "qc@example.invalid",
        "GIT_COMMITTER_NAME": "local-memory QC",
        "GIT_COMMITTER_EMAIL": "qc@example.invalid",
    }
    subprocess.run(["git", "init", "-q"], cwd=source, check=True, env=env)
    subprocess.run(["git", "add", "-A"], cwd=source, check=True, env=env)
    subprocess.run(
        ["git", "commit", "-qm", "staged plugin install"],
        cwd=source,
        check=True,
        env=env,
    )
    return source


def _current_version() -> str:
    for line in (ROOT / "plugin.yaml").read_text(encoding="utf-8").splitlines():
        if line.startswith("version:"):
            return line.split(":", 1)[1].strip()
    raise AssertionError("plugin.yaml has no version")


def _run(
    command: list[str],
    *,
    cwd: Path,
    env: dict[str, str],
    timeout: int = 300,
    input_text: str | None = None,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        command,
        cwd=str(cwd),
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
        input=input_text,
    )


def _json_payload(text: str) -> dict:
    start = text.find("{")
    while start != -1:
        try:
            return json.loads(text[start:])
        except json.JSONDecodeError:
            start = text.find("{", start + 1)
    raise AssertionError(f"no JSON object in command output: {text[-2000:]!r}")


class StagedInstalledLayoutTests(unittest.TestCase):
    def test_installed_layout_stats_and_compact(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-v102-e2e-") as tmp:
            home = Path(tmp)
            source = _stage_git_repo(home)
            installed = home / "plugins" / "local-memory"
            shutil.copytree(source, installed, ignore=shutil.ignore_patterns(".git"))
            self.assertTrue((installed / "plugin.yaml").is_file())
            self.assertEqual(_current_version(), "1.4.0")

            script = r'''
import argparse, contextlib, io, json, sys
from pathlib import Path
from unittest import mock
sys.path.insert(0, sys.argv[1])
import core.cli as cli
home = Path(sys.argv[2])
parser = argparse.ArgumentParser(prog="hermes")
subs = parser.add_subparsers(); lm = subs.add_parser("local-memory"); cli.register_cli(lm)
out = {}
setup_args = parser.parse_args(["local-memory", "setup", "--embedding", "fts-only", "--yes"])
with mock.patch.object(cli, "_home", return_value=home), contextlib.redirect_stdout(io.StringIO()):
    assert setup_args.func(setup_args) == 0
for name, argv in (("stats", ["stats", "--json"]), ("compact", ["compact", "--dry-run", "--json"])):
    args = parser.parse_args(["local-memory", *argv])
    buffer = io.StringIO()
    with mock.patch.object(cli, "_home", return_value=home), contextlib.redirect_stdout(buffer):
        code = args.func(args)
    out[name] = {"code": code, "payload": json.loads(buffer.getvalue())}
print(json.dumps(out))
'''
            env = {**os.environ, "HERMES_HOME": str(home)}
            completed = _run(
                [sys.executable, "-c", script, str(installed), str(home)],
                cwd=home,
                env=env,
            )
            self.assertEqual(completed.returncode, 0, completed.stderr[-2000:])
            payload = json.loads(completed.stdout.strip().splitlines()[-1])
            self.assertEqual(payload["stats"]["code"], 0)
            self.assertEqual(payload["stats"]["payload"]["db"]["schema_version"], 22)
            self.assertEqual(
                payload["compact"]["payload"]["orphaned_embeddings_removed"], 0
            )
            self.assertTrue(payload["compact"]["payload"]["dry_run"])


@unittest.skipUnless(
    HOST_E2E,
    "set LOCAL_MEMORY_HOST_E2E=1 to run the heavyweight host install test",
)
class HermesInstallE2ETests(unittest.TestCase):
    def test_plugins_install_validate_enable_and_maintenance(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-v102-host-e2e-") as tmp:
            home = Path(tmp)
            source = _stage_git_repo(home)
            env = {**os.environ, "HERMES_HOME": str(home)}
            install = _run(
                [
                    HERMES,
                    "plugins",
                    "install",
                    f"file://{source}",
                    "--no-deps",
                    "--no-enable",
                ],
                cwd=home,
                env=env,
                timeout=420,
            )
            self.assertEqual(install.returncode, 0, install.stderr[-3000:])
            installed = home / "plugins" / "local-memory"
            self.assertTrue((installed / "plugin.yaml").is_file())

            validate = _run(
                [HERMES, "plugins", "validate", str(installed), "--json"],
                cwd=home,
                env=env,
                timeout=180,
            )
            self.assertEqual(validate.returncode, 0, validate.stderr[-2000:])
            report = _json_payload(validate.stdout)
            self.assertTrue(report["ok"])
            self.assertTrue(all(check["ok"] for check in report["checks"]))

            enable = _run(
                [
                    HERMES,
                    "plugins",
                    "enable",
                    "local-memory",
                    "--no-allow-tool-override",
                ],
                cwd=home,
                env=env,
                # Enabling prepares the plugin's declared base dependencies in
                # this fresh home.
                timeout=600,
            )
            self.assertEqual(enable.returncode, 0, enable.stderr[-3000:])

            memory_setup = _run(
                [HERMES, "memory", "setup", "local-memory"],
                cwd=home,
                env=env,
                timeout=180,
                input_text="\n",
            )
            self.assertEqual(
                memory_setup.returncode, 0, memory_setup.stderr[-3000:]
            )

            setup = _run(
                [
                    HERMES,
                    "local-memory",
                    "setup",
                    "--embedding",
                    "fts-only",
                    "--yes",
                ],
                cwd=home,
                env=env,
                timeout=180,
            )
            self.assertEqual(setup.returncode, 0, setup.stderr[-3000:])

            stats = _run(
                [HERMES, "local-memory", "stats", "--json"],
                cwd=home,
                env=env,
                timeout=180,
            )
            self.assertEqual(stats.returncode, 0, stats.stderr[-3000:])
            stats_payload = _json_payload(stats.stdout)
            self.assertEqual(stats_payload["db"]["schema_version"], 22)
            self.assertIn("memory", stats_payload)

            compact = _run(
                [HERMES, "local-memory", "compact", "--dry-run", "--json"],
                cwd=home,
                env=env,
                timeout=180,
            )
            self.assertEqual(compact.returncode, 0, compact.stderr[-3000:])
            compact_payload = _json_payload(compact.stdout)
            self.assertTrue(compact_payload["dry_run"])


if __name__ == "__main__":
    unittest.main()
