"""CLI lazy-import and registration tests (parser stays lightweight)."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import core.cli as cli  # noqa: E402

_HEAVY_MODULES = (
    "core.store",
    "core.sessions",
    "core.doctor",
    "core.builtin_import",
    "core.embeddings",
    "core.portability",
    "core.tui",
)


def _run_python(code: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-B", "-c", code],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=120,
    )


def _fresh_registration_code() -> str:
    heavy = ", ".join(repr(name) for name in _HEAVY_MODULES)
    return f"""
import argparse, json, sys
import core.cli
heavy = sorted(name for name in ({heavy},) if name in sys.modules)
parser = argparse.ArgumentParser(prog="hermes")
subs = parser.add_subparsers()
local = subs.add_parser("local-memory")
core.cli.register_cli(local)
commands = local._subparsers._group_actions[0].choices
print(json.dumps({{"heavy": heavy, "commands": sorted(commands)}}))
"""


class CliLazyImportTests(unittest.TestCase):
    def test_import_loads_only_the_parser_surface(self) -> None:
        result = _run_python(_fresh_registration_code())
        self.assertEqual(result.returncode, 0, result.stderr)
        payload = json.loads(result.stdout)
        self.assertEqual(payload["heavy"], [])
        self.assertIn("search", payload["commands"])
        self.assertIn("stats", payload["commands"])
        self.assertIn("maintain", payload["commands"])
        self.assertGreaterEqual(len(payload["commands"]), 20)

    def test_root_wrapper_still_exposes_host_contract(self) -> None:
        code = (
            "import cli; "
            "print(callable(cli.register_cli), callable(cli.local_memory_command))"
        )
        result = _run_python(code)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), "True True")

    def test_lazy_map_every_name_resolves(self) -> None:
        for name in cli._LAZY_IMPORTS:
            value = getattr(cli, name)
            self.assertIsNotNone(value, name)

    def test_unknown_attribute_raises(self) -> None:
        self.assertFalse(hasattr(cli, "definitely_not_a_cli_symbol"))

    def test_lazy_attribute_is_cached_on_module(self) -> None:
        name = "MemoryStore"
        value = getattr(cli, name)
        self.assertIn(name, cli.__dict__)
        self.assertIs(cli.__dict__[name], value)

    def test_parser_choices_match_shared_choices_module(self) -> None:
        from core.choices import (
            CATEGORIES,
            CONFLICT_POLICIES,
            EMBEDDING_PRESETS,
            OUTPUT_MODES,
        )

        parser = argparse.ArgumentParser(prog="hermes")
        subs = parser.add_subparsers()
        local = subs.add_parser("local-memory")
        cli.register_cli(local)
        command_choices = local._subparsers._group_actions[0].choices
        search = command_choices["search"]
        category = next(
            action
            for action in search._actions
            if "--category" in action.option_strings
        )
        self.assertEqual(list(category.choices), sorted(CATEGORIES))
        setup = command_choices["setup"]
        preset = next(
            action for action in setup._actions if "--preset" in action.option_strings
        )
        self.assertEqual(preset.choices, ["", *sorted(EMBEDDING_PRESETS)])
        export = command_choices["export"]
        export_format = next(
            action for action in export._actions if "--format" in action.option_strings
        )
        self.assertEqual(export_format.choices, OUTPUT_MODES)
        import_cmd = command_choices["import"]
        conflict = next(
            action
            for action in import_cmd._actions
            if "--conflict-policy" in action.option_strings
        )
        self.assertEqual(conflict.choices, CONFLICT_POLICIES)

    def test_shared_choices_are_single_sourced(self) -> None:
        # The parser must stay free of heavy imports, so core.choices owns the
        # vocabularies while the historical locations re-export the same
        # objects.  Identity (not equality) keeps them from drifting apart.
        import core.embeddings as embeddings
        import core.portability as portability
        import core.store as store
        from core import choices

        self.assertIs(store.CATEGORIES, choices.CATEGORIES)
        self.assertIs(store.LINK_RELATIONS, choices.LINK_RELATIONS)
        self.assertIs(store.OUTCOME_STATUSES, choices.OUTCOME_STATUSES)
        self.assertIs(embeddings.EMBEDDING_PRESETS, choices.EMBEDDING_PRESETS)
        self.assertIs(portability.CONFLICT_POLICIES, choices.CONFLICT_POLICIES)
        self.assertIs(portability.OUTPUT_MODES, choices.OUTPUT_MODES)

    def test_no_subcommand_prints_usage_and_returns_2(self) -> None:
        self.assertEqual(cli.local_memory_command(argparse.Namespace(func=None)), 2)

    def test_dispatch_calls_selected_handler(self) -> None:
        calls: list[object] = []

        def handler(args: object) -> int:
            calls.append(args)
            return 7

        self.assertEqual(
            cli.local_memory_command(argparse.Namespace(func=handler)),
            7,
        )
        self.assertEqual(len(calls), 1)


if __name__ == "__main__":
    unittest.main()
