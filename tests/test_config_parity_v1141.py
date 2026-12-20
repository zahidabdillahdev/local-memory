"""v1.14.1 shared config/path/CLI/TUI parity tests."""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import core.cli as cli
import core.config as config
import core.doctor as doctor
from core.store import MemoryStore
from tui.cli import build_parser, resolve_runtime
from tui.data import MemoryTUI


class ConfigParityV1141Tests(unittest.TestCase):
    def test_coercion_handles_numeric_bool_and_non_finite_values(self) -> None:
        self.assertFalse(config._coerce_bool(0, True))
        self.assertTrue(config._coerce_bool(1, False))
        self.assertFalse(config._coerce_bool(0.0, True))
        self.assertTrue(config._coerce_bool(1.0, False))
        coerced = config._coerce_config(
            {
                "prefetch_limit": float("inf"),
                "temporal_reference": "2026-01-01T00:00:00Z",
            }
        )
        self.assertEqual(coerced["prefetch_limit"], 5)
        self.assertEqual(
            coerced["temporal_reference"], "2026-01-01T00:00:00Z"
        )
        self.assertEqual(coerced["representation_char_limit"], 1400)

    def test_prefetch_relevance_config_defaults_and_bounds(self) -> None:
        defaults = config._coerce_config({})
        self.assertEqual(defaults["prefetch_relative_floor"], 0.6)
        self.assertTrue(defaults["prefetch_expand_linked"])
        self.assertEqual(
            config._coerce_config({"prefetch_relative_floor": 5})[
                "prefetch_relative_floor"
            ],
            1.0,
        )
        self.assertEqual(
            config._coerce_config({"prefetch_relative_floor": -1})[
                "prefetch_relative_floor"
            ],
            0.0,
        )
        self.assertFalse(
            config._coerce_config({"prefetch_expand_linked": "false"})[
                "prefetch_expand_linked"
            ]
        )

    def test_job_idle_interval_is_bounded_and_never_below_poll(self) -> None:
        defaults = config._coerce_config({})
        self.assertEqual(defaults["job_poll_interval"], 1.0)
        self.assertEqual(defaults["job_idle_max_interval"], 15.0)
        self.assertEqual(
            config._coerce_config({"job_idle_max_interval": 1000})[
                "job_idle_max_interval"
            ],
            300.0,
        )
        self.assertEqual(
            config._coerce_config({"job_idle_max_interval": "not-a-number"})[
                "job_idle_max_interval"
            ],
            15.0,
        )
        # An idle ceiling below the poll interval would silently disable the
        # exponential backoff, so the poll interval is the effective floor.
        self.assertEqual(
            config._coerce_config(
                {"job_poll_interval": 10, "job_idle_max_interval": 2}
            )["job_idle_max_interval"],
            10.0,
        )
        self.assertEqual(
            config._coerce_config({"job_poll_interval": 10})[
                "job_idle_max_interval"
            ],
            15.0,
        )

    def test_provider_cli_and_tui_share_config_semantics(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-config-parity-") as tmp:
            home = Path(tmp)
            (home / "local_memory.json").write_text(
                json.dumps(
                    {
                        "auto_scope": "false",
                        "global_categories": "user_pref,project",
                        "temporal_reference": "2026-02-03T04:05:06Z",
                        "prefetch_limit": 1e999,
                    }
                ),
                encoding="utf-8",
            )
            provider_config = config._load_config(home)
            cli_config = cli._config(home)
            store = MemoryStore(home / "local_memory.db")
            store.close()
            tui = MemoryTUI(home / "local_memory.db", home=home)
            try:
                self.assertFalse(provider_config["auto_scope"])
                self.assertEqual(
                    provider_config["global_categories"],
                    ["user_pref", "project"],
                )
                self.assertEqual(provider_config["prefetch_limit"], 5)
                self.assertEqual(
                    provider_config["temporal_reference"],
                    "2026-02-03T04:05:06Z",
                )
                self.assertEqual(cli_config, provider_config)
                self.assertEqual(tui.config, provider_config)
            finally:
                tui.close()

    def test_doctor_rejects_non_object_config(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-config-array-") as tmp:
            home = Path(tmp)
            (home / "local_memory.json").write_text("[]", encoding="utf-8")
            check = doctor._config_check(home)
            self.assertEqual(check.status, doctor.FAIL)
            self.assertIn("object", check.message)

    def test_standalone_tui_uses_hermes_home_and_config_db(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-tui-home-") as tmp:
            home = Path(tmp)
            (home / "local_memory.json").write_text(
                json.dumps(
                    {
                        "db_path": "custom/memory.db",
                        "workspace_id": "work",
                        "scope_id": "git:demo",
                        "backup_dir": "custom-backups",
                    }
                ),
                encoding="utf-8",
            )
            parser = build_parser()
            args = parser.parse_args(["--home", str(home)])
            runtime = resolve_runtime(args)
            self.assertEqual(runtime["home"], home)
            self.assertEqual(
                runtime["db_path"], home / "custom" / "memory.db"
            )
            self.assertEqual(runtime["workspace"], "work")
            self.assertEqual(runtime["scope_id"], "git:demo")
            self.assertEqual(
                runtime["backup_dir"], home / "custom-backups"
            )

    def test_explicit_empty_scope_is_exact_global_for_cli_reads(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-scope-empty-") as tmp:
            home = Path(tmp)
            (home / "local_memory.json").write_text(
                json.dumps({"auto_scope": False}), encoding="utf-8"
            )
            parser = argparse.ArgumentParser()
            subs = parser.add_subparsers()
            lm = subs.add_parser("local-memory")
            cli.register_cli(lm)
            args = parser.parse_args(
                ["local-memory", "search", "database", "--scope", ""]
            )
            workspace, scope = cli._scope_settings(args, cli._config(home))
            self.assertEqual(workspace, "hermes")
            self.assertEqual(scope, {"scope_ids": [""]})
            store = MemoryStore(home / "local_memory.db")
            try:
                store.add_fact("Database global fact", category="general")
                store.add_fact(
                    "Database project fact",
                    category="project",
                    scope_id="git:demo",
                )
                rows = store.search("database", **scope)
            finally:
                store.close()
            self.assertEqual([row["text"] for row in rows], ["Database global fact"])

    def test_unsupported_scope_flags_are_rejected(self) -> None:
        for command in ("health", "status", "stats", "compact", "profile", "consolidate"):
            parser = argparse.ArgumentParser()
            subs = parser.add_subparsers()
            lm = subs.add_parser("local-memory")
            cli.register_cli(lm)
            for flag in (["--scope", "git:demo"], ["--all-scopes"]):
                with self.assertRaises(SystemExit) as raised:
                    parser.parse_args(["local-memory", command, *flag])
                self.assertEqual(raised.exception.code, 2)


if __name__ == "__main__":
    unittest.main()