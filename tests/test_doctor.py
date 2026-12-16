"""Doctor diagnostics and safe-repair tests.

Every test uses a temporary home, database, backup directory, and cache.
The live Hermes profile and Hugging Face cache are never touched.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import io
import json
import os
import sqlite3
import stat
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import core.cli as cli
import core.doctor as doctor
import core.render as render
from core.config import _coerce_config, _load_config
from core.hardening import checksum_path_for, verify_checksum
from core.maintenance import backup_if_due
from core.render import doctor_summary_line  # noqa: E402
from core.sessions import SessionRecall
from core.store import MemoryStore

try:
    from textual.widgets import TabbedContent

    from tui.app import MemoryTUIApp
    from tui.widgets import DoctorPane

    TEXTUAL_AVAILABLE = True
except ImportError:
    TEXTUAL_AVAILABLE = False


def _package_versions(name: str) -> str:
    return {"rich": "14.0.0", "textual": "8.2.8"}.get(name, "1.0.0")


def _healthy_packages(name: str) -> bool:
    return True


_OPTIONAL_LOCAL_PACKAGES = {"torch", "transformers", "sentence_transformers", "numpy"}


def _optional_packages_missing(name: str) -> bool:
    """Installed runtime deps, absent optional local-HF stack."""

    return name not in _OPTIONAL_LOCAL_PACKAGES


class DoctorTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tempdir = tempfile.TemporaryDirectory(prefix="lm-doctor-")
        self.home = Path(self.tempdir.name)
        self.db_path = self.home / "local_memory.db"
        self.backup_dir = self.home / "backups"
        self.cache_dir = self.home / "hf-cache"
        self.cache_dir.mkdir()
        self.config: dict[str, object] = {
            "db_path": str(self.db_path),
            "backup_dir": str(self.backup_dir),
        }
        (self.home / "local_memory.json").write_text(
            json.dumps(self.config), encoding="utf-8"
        )
        store = MemoryStore(self.db_path)
        store.add_fact("User suka kopi", category="user_pref")
        store.close()

    def tearDown(self) -> None:
        self.tempdir.cleanup()

    def _collect(self, config: dict[str, object] | None = None):
        return doctor.collect_checks(
            self.home,
            config or self.config,
            db_path=self.db_path,
            backup_dir=self.backup_dir,
            cache_dir=self.cache_dir,
            check_network=False,
        )

    def test_healthy_environment_is_ok(self) -> None:
        backup_if_due(self.db_path, self.backup_dir, interval_hours=0)
        with mock.patch.object(
            doctor, "_package_available", side_effect=_healthy_packages
        ), mock.patch.object(
            doctor, "_package_version", side_effect=_package_versions
        ):
            report = self._collect()
        self.assertEqual(report.status, doctor.OK)
        self.assertEqual(report.exit_code, 0)
        self.assertFalse(report.repairable)

    def test_doctor_summary_lines_are_friendly_and_actionable(self) -> None:
        self.assertEqual(
            doctor_summary_line({"status": "ok"}),
            "Your local-memory is healthy — all checks passed.",
        )
        needs_attention = (
            "Your local-memory needs attention: review the checks above, run "
            "'hermes local-memory doctor --fix-orphans' for orphan chunks, or "
            "run 'hermes local-memory setup' to configure embeddings."
        )
        for status in ("degraded", "warn", "fail"):
            self.assertEqual(
                doctor_summary_line({"status": status}), needs_attention
            )

    def test_doctor_human_output_includes_health_line(self) -> None:
        backup_if_due(self.db_path, self.backup_dir, interval_hours=0)
        with mock.patch.object(
            doctor, "_package_available", side_effect=_healthy_packages
        ), mock.patch.object(
            doctor, "_package_version", side_effect=_package_versions
        ):
            report = self._collect()
        output = io.StringIO()
        with mock.patch.object(render, "RICH_AVAILABLE", False):
            render.print_doctor(report, file=output)
        self.assertIn(
            "Your local-memory is healthy — all checks passed.",
            output.getvalue(),
        )

    def test_v114_doctor_aligns_plugin_and_schema_versions(self) -> None:
        backup_if_due(self.db_path, self.backup_dir, interval_hours=0)
        with mock.patch.object(
            doctor, "_package_available", side_effect=_healthy_packages
        ), mock.patch.object(
            doctor, "_package_version", side_effect=_package_versions
        ):
            report = self._collect()
        checks = {check.id: check for check in report.checks}
        plugin = checks["runtime:plugin-version"]
        schema = checks["database:schema"]
        self.assertEqual(plugin.status, doctor.OK)
        self.assertEqual(plugin.details["expected"], "1.2.0")
        self.assertEqual(schema.status, doctor.OK)
        self.assertEqual(schema.details["version"], 22)
        self.assertEqual(schema.details["expected"], 22)

    def test_fts5_mode_reports_local_hf_packages_as_optional(self) -> None:
        backup_if_due(self.db_path, self.backup_dir, interval_hours=0)
        with mock.patch.object(
            doctor, "_package_available", side_effect=_optional_packages_missing
        ), mock.patch.object(
            doctor, "_package_version", side_effect=_package_versions
        ):
            report = self._collect()
        checks = {check.id: check for check in report.checks}
        self.assertNotIn("package:torch", checks)
        self.assertNotIn("package:transformers", checks)
        self.assertNotIn("package:sentence_transformers", checks)
        self.assertNotIn("package:numpy", checks)
        optional = checks["embedding:local-deps"]
        self.assertEqual(optional.status, doctor.OK)
        self.assertIn("optional", optional.message)
        self.assertFalse(optional.details["required_by_active_backend"])
        self.assertEqual(optional.details["active_backend"], "fts5")
        self.assertEqual(
            report.status,
            doctor.OK,
            [c.id for c in report.checks if c.status == doctor.FAIL],
        )
        self.assertEqual(report.exit_code, 0)
        self.assertFalse(report.repairable)

    def test_byok_mode_reports_local_hf_packages_as_optional(self) -> None:
        backup_if_due(self.db_path, self.backup_dir, interval_hours=0)
        config = {
            **self.config,
            "semantic_recall": True,
            "embedding_provider": "ollama",
            "embedding_base_url": "http://localhost:11434",
            "embedding_model": "nomic-embed-text",
        }
        with mock.patch.object(
            doctor, "_package_available", side_effect=_optional_packages_missing
        ), mock.patch.object(
            doctor, "_package_version", side_effect=_package_versions
        ):
            report = self._collect(config)
        checks = {check.id: check for check in report.checks}
        self.assertEqual(checks["embedding:status"].status, doctor.OK)
        self.assertNotIn("package:torch", checks)
        optional = checks["embedding:local-deps"]
        self.assertEqual(optional.status, doctor.OK)
        self.assertEqual(optional.details["active_backend"], "remote")
        self.assertEqual(checks["embedding:coverage"].status, doctor.WARN)
        self.assertEqual(
            report.status,
            doctor.WARN,
            [c.id for c in report.checks if c.status == doctor.FAIL],
        )
        self.assertFalse(report.repairable)

    def test_local_hf_mode_keeps_packages_required(self) -> None:
        config = {
            **self.config,
            "semantic_recall": True,
            "embedding_provider": "huggingface",
            "embedding_model": "Qwen/Qwen3-Embedding-0.6B",
            "embedding_local_files_only": True,
        }
        with mock.patch.object(
            doctor, "_package_available", side_effect=_optional_packages_missing
        ), mock.patch.object(
            doctor, "_package_version", side_effect=_package_versions
        ):
            report = self._collect(config)
        checks = {check.id: check for check in report.checks}
        self.assertEqual(checks["package:torch"].status, doctor.FAIL)
        self.assertEqual(checks["embedding:status"].status, doctor.FAIL)
        self.assertNotIn("embedding:local-deps", checks)
        self.assertFalse(report.repairable)
        self.assertEqual(report.exit_code, 1)

    def test_local_hf_without_optional_extra_reports_noninstalling_guidance(self) -> None:
        config = {
            **self.config,
            "semantic_recall": True,
            "embedding_provider": "huggingface",
            "embedding_model": "Qwen/Qwen3-Embedding-0.6B",
            "embedding_local_files_only": True,
        }
        with mock.patch.object(
            doctor, "_package_available", side_effect=_optional_packages_missing
        ), mock.patch.object(
            doctor, "_package_version", side_effect=_package_versions
        ):
            report = self._collect(config)
        checks = {check.id: check for check in report.checks}
        torch_check = checks["package:torch"]
        self.assertEqual(torch_check.status, doctor.FAIL)
        self.assertEqual(
            torch_check.details["optional_extra"], "local-embeddings"
        )
        self.assertIn("local-embeddings", torch_check.details["install_via"])
        self.assertIn("never installs packages", torch_check.details["install_via"])
        self.assertNotIn("pip install", torch_check.details["install_via"].lower())
        self.assertIn("local-embeddings", checks["embedding:status"].message)
        self.assertIn("missing", checks["embedding:status"].message.lower())
        hints = doctor.next_steps(report)
        self.assertTrue(
            any(
                "local-embeddings" in hint
                and "never installs packages" in hint
                for hint in hints
            ),
            hints,
        )
        self.assertFalse(
            any(
                item.get("action") == "install_packages"
                for item in doctor.build_repair_plan(report)
            )
        )

    def test_missing_tui_and_embedding_packages_are_not_pip_repairs(self) -> None:
        config = {
            **self.config,
            "semantic_recall": True,
            "embedding_provider": "huggingface",
            "embedding_model": "Qwen/Qwen3-Embedding-0.6B",
            "embedding_local_files_only": True,
        }
        with mock.patch.object(
            doctor, "_package_available", return_value=False
        ), mock.patch.object(doctor, "_package_version", return_value=""):
            report = self._collect(config)
        ids = {check.id for check in report.checks}
        self.assertIn("package:textual", ids)
        self.assertIn("package:torch", ids)
        self.assertIn("package:sentence_transformers", ids)
        self.assertIn("embedding:model-cache", ids)
        self.assertFalse(report.repairable)
        self.assertEqual(report.exit_code, 1)
        hints = doctor.next_steps(report)
        self.assertTrue(
            any("hermes plugins enable" in hint for hint in hints), hints
        )
        self.assertTrue(
            any("local-embeddings" in hint for hint in hints), hints
        )

    def test_fix_never_installs_missing_packages(self) -> None:
        config = {
            **self.config,
            "semantic_recall": True,
            "embedding_provider": "huggingface",
        }
        with mock.patch.object(
            doctor, "_package_available", return_value=False
        ), mock.patch.object(doctor, "_package_version", return_value=""):
            report = self._collect(config)
        plan = doctor.build_repair_plan(report)
        self.assertFalse(
            any(item.get("action") == "install_packages" for item in plan)
        )
        with mock.patch("subprocess.run") as run:
            results = doctor.apply_repairs(plan)
            run.assert_not_called()
        self.assertFalse(
            any(item.get("action") == "install_packages" for item in results)
        )
        hints = doctor.next_steps(report)
        self.assertTrue(
            any("hermes plugins enable" in hint for hint in hints), hints
        )
        self.assertFalse(
            any("restore missing packages" in hint for hint in hints), hints
        )

    def test_fix_dry_run_writes_nothing(self) -> None:
        os.chmod(self.db_path, 0o644)
        self.backup_dir.mkdir()
        legacy = self.backup_dir / "local_memory-auto-legacy.db"
        sqlite3.connect(legacy).close()
        os.chmod(legacy, 0o644)
        parser = argparse.ArgumentParser()
        subs = parser.add_subparsers()
        local_memory = subs.add_parser("local-memory")
        cli.register_cli(local_memory)
        args = parser.parse_args(
            ["local-memory", "doctor", "--fix", "--dry-run"]
        )
        stdout = io.StringIO()
        with mock.patch.object(cli, "_home", return_value=self.home), mock.patch.object(
            cli, "_config", return_value=self.config
        ), contextlib.redirect_stdout(stdout):
            args.func(args)
        self.assertEqual(stat.S_IMODE(self.db_path.stat().st_mode), 0o644)
        self.assertFalse(checksum_path_for(legacy).exists())
        self.assertIn("chmod", stdout.getvalue())
        self.assertIn("write_checksum", stdout.getvalue())

    def test_fix_repairs_permissions_and_backfills_legacy_checksum(self) -> None:
        result = backup_if_due(
            self.db_path, self.backup_dir, interval_hours=0
        )
        backup = Path(result["path"])
        checksum = checksum_path_for(backup)
        checksum.unlink()
        os.chmod(self.db_path, 0o644)
        os.chmod(backup, 0o644)
        with mock.patch.object(
            doctor, "_package_available", side_effect=_healthy_packages
        ), mock.patch.object(
            doctor, "_package_version", side_effect=_package_versions
        ):
            report = self._collect()
        plan = doctor.build_repair_plan(report)
        self.assertFalse(
            any(item["action"] == "install_packages" for item in plan)
        )
        doctor.apply_repairs(plan)
        self.assertEqual(stat.S_IMODE(self.db_path.stat().st_mode), 0o600)
        self.assertEqual(stat.S_IMODE(backup.stat().st_mode), 0o600)
        self.assertTrue(checksum.exists())
        self.assertEqual(stat.S_IMODE(checksum.stat().st_mode), 0o600)
        self.assertEqual(verify_checksum(backup)["status"], "ok")

    def test_cli_fix_repairs_then_reruns_checks(self) -> None:
        self.backup_dir.mkdir()
        legacy = self.backup_dir / "local_memory-auto-legacy.db"
        sqlite3.connect(legacy).close()
        os.chmod(self.db_path, 0o644)
        os.chmod(legacy, 0o644)
        parser = argparse.ArgumentParser()
        subs = parser.add_subparsers()
        local_memory = subs.add_parser("local-memory")
        cli.register_cli(local_memory)
        args = parser.parse_args(["local-memory", "doctor", "--fix"])
        stdout = io.StringIO()
        with mock.patch.object(cli, "_home", return_value=self.home), mock.patch.object(
            cli, "_config", return_value=self.config
        ), mock.patch.object(
            doctor, "_package_available", side_effect=_healthy_packages
        ), mock.patch.object(
            doctor, "_package_version", side_effect=_package_versions
        ), contextlib.redirect_stdout(stdout):
            code = args.func(args)
        self.assertEqual(code, 0)
        self.assertEqual(stat.S_IMODE(self.db_path.stat().st_mode), 0o600)
        self.assertEqual(stat.S_IMODE(legacy.stat().st_mode), 0o600)
        checksum = checksum_path_for(legacy)
        self.assertTrue(checksum.exists())
        self.assertEqual(stat.S_IMODE(checksum.stat().st_mode), 0o600)
        self.assertIn("Repair results", stdout.getvalue())

    def test_checksum_mismatch_is_never_overwritten(self) -> None:
        result = backup_if_due(
            self.db_path, self.backup_dir, interval_hours=0
        )
        backup = Path(result["path"])
        checksum = checksum_path_for(backup)
        original = checksum.read_text(encoding="utf-8")
        with backup.open("ab") as handle:
            handle.write(b"tampered")
        with mock.patch.object(
            doctor, "_package_available", side_effect=_healthy_packages
        ), mock.patch.object(
            doctor, "_package_version", side_effect=_package_versions
        ):
            report = self._collect()
        mismatch = next(
            check
            for check in report.checks
            if check.details.get("checksum_status") == "checksum_mismatch"
        )
        self.assertEqual(mismatch.status, doctor.FAIL)
        plan = doctor.build_repair_plan(report)
        self.assertFalse(
            any(
                item.get("action") == "write_checksum"
                and item.get("path") == str(backup)
                for item in plan
            )
        )
        doctor.apply_repairs(plan)
        self.assertEqual(checksum.read_text(encoding="utf-8"), original)
        self.assertEqual(verify_checksum(backup)["status"], "mismatch")

    def test_cli_json_output_has_stable_shape(self) -> None:
        parser = argparse.ArgumentParser()
        subs = parser.add_subparsers()
        local_memory = subs.add_parser("local-memory")
        cli.register_cli(local_memory)
        args = parser.parse_args(["local-memory", "doctor", "--json"])
        stdout = io.StringIO()
        with mock.patch.object(cli, "_home", return_value=self.home), mock.patch.object(
            cli, "_config", return_value=self.config
        ), mock.patch.object(
            doctor, "_package_available", side_effect=_healthy_packages
        ), mock.patch.object(
            doctor, "_package_version", side_effect=_package_versions
        ), contextlib.redirect_stdout(stdout):
            code = args.func(args)
        payload = json.loads(stdout.getvalue())
        self.assertIn(payload["status"], {"ok", "warn", "fail"})
        self.assertIn("summary", payload)
        self.assertIn("checks", payload)
        self.assertIn("next_steps", payload)
        self.assertIsInstance(code, int)


    def test_llm_feature_check_is_informational(self) -> None:
        active = doctor._llm_feature_check(
            {"session_summary_llm": True, "llm_extraction": False}
        )
        self.assertEqual(active.status, doctor.OK)
        self.assertTrue(active.details["session_summary_llm"])
        self.assertFalse(active.details["llm_extraction"])
        self.assertEqual(
            active.details["active_features"], ["session_summary_llm"]
        )
        self.assertIn("session_summary_llm", active.message)

        disabled = doctor._llm_feature_check(
            {
                "session_summary_llm": False,
                "llm_extraction": False,
                "representation_llm_enabled": False,
            }
        )
        self.assertEqual(disabled.status, doctor.OK)
        self.assertEqual(disabled.details["active_features"], [])
        self.assertIn("disabled", disabled.message)

    def test_retention_check_advisory_without_pruning(self) -> None:
        unbounded = doctor._retention_check(
            self.db_path,
            {"event_retention_days": 0, "max_events": 0},
        )
        self.assertEqual(unbounded.status, doctor.OK)
        self.assertTrue(unbounded.details["unbounded"])
        self.assertEqual(unbounded.details["event_retention_days"], 0)
        self.assertEqual(unbounded.details["max_events"], 0)
        self.assertEqual(
            unbounded.details["recommended"],
            {"event_retention_days": 90, "max_events": 50000},
        )
        self.assertIn("90", unbounded.message)
        self.assertIn("50000", unbounded.message)

        bounded = doctor._retention_check(
            self.db_path,
            {"event_retention_days": 90, "max_events": 50000},
        )
        self.assertEqual(bounded.status, doctor.OK)
        self.assertFalse(bounded.details["unbounded"])
        self.assertEqual(bounded.details["event_retention_days"], 90)
        self.assertEqual(bounded.details["max_events"], 50000)

    def test_events_retention_reports_archive_and_missing_summaries(self) -> None:
        store = MemoryStore(self.db_path)
        try:
            store.archive_turn(
                "s-events",
                "I prefer PostgreSQL 16 for the analytics archive.",
                "Noted; PostgreSQL 16 it is.",
                turn_id="events-t1",
            )
        finally:
            store.close()

        check = doctor._events_retention_check(
            self.db_path,
            {"event_retention_days": 0, "max_events": 0},
        )
        self.assertEqual(check.status, doctor.OK)
        self.assertTrue(check.details["read_only"])
        self.assertEqual(check.details["events"], 2)
        self.assertEqual(check.details["sessions"], 1)
        self.assertEqual(check.details["sessions_without_summary"], 1)
        self.assertGreater(check.details["archive_bytes"], 0)
        self.assertGreater(check.details["database_bytes"], 0)
        self.assertIn("without a summary", check.message)
        self.assertIn("B", check.details["archive_size"])

        store = MemoryStore(self.db_path)
        sessions = SessionRecall(self.db_path, store=store)
        try:
            sessions.upsert_summary(
                "s-events",
                "Discussed PostgreSQL 16 for analytics.",
                title="Postgres archive",
                source="test",
            )
        finally:
            sessions.close()
            store.close()
        check = doctor._events_retention_check(self.db_path, {})
        self.assertEqual(check.details["sessions_without_summary"], 0)

    def test_doctor_report_includes_llm_and_retention_checks(self) -> None:
        with mock.patch.object(
            doctor, "_package_available", side_effect=_healthy_packages
        ), mock.patch.object(
            doctor, "_package_version", side_effect=_package_versions
        ):
            report = self._collect()
        checks = {check.id: check for check in report.checks}
        self.assertEqual(checks["runtime:llm-features"].status, doctor.OK)
        self.assertEqual(checks["database:event-retention"].status, doctor.OK)
        self.assertTrue(checks["database:event-retention"].details["unbounded"])
        self.assertEqual(report.status, doctor.OK)

@unittest.skipUnless(TEXTUAL_AVAILABLE, "textual is not installed")
class DoctorTUITests(unittest.IsolatedAsyncioTestCase):
    async def _wait_for_doctor(self, app, pilot) -> None:
        for _ in range(40):
            if not app._doctor_running:
                await pilot.pause()
                return
            await asyncio.sleep(0.05)
            await pilot.pause()
        self.assertFalse(app._doctor_running)

    async def test_health_doctor_panel_refresh_and_help(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-doctor-tui-") as tmp:
            home = Path(tmp)
            (home / "local_memory.json").write_text("{}", encoding="utf-8")
            db_path = home / "tui.db"
            store = MemoryStore(db_path)
            store.add_fact("Doctor TUI fact")
            store.close()
            app = MemoryTUIApp(db_path, home=home)
            async with app.run_test(size=(130, 40)) as pilot:
                await pilot.pause()
                await self._wait_for_doctor(app, pilot)
                await pilot.press("5")
                await pilot.pause()
                pane = app.query_one(DoctorPane)
                text = "\n".join(
                    str(child.render()) for child in pane.children
                )
                self.assertIn("Environment & Dependencies (Doctor)", text)

                await pilot.press("D")
                await pilot.pause()
                await self._wait_for_doctor(app, pilot)

                await pilot.press("?")
                await pilot.pause()
                help_text = str(app.screen.query_one("#help-body").render())
                self.assertIn("CLI & Maintenance", help_text)
                self.assertIn("hermes local-memory doctor --fix", help_text)
                await pilot.press("escape")
                await pilot.pause()

                await pilot.press("ctrl+p")
                await pilot.pause()
                await pilot.press("d", "o", "c", "t", "o", "r")
                await pilot.pause()
                await pilot.press("enter")
                await pilot.pause()
                await self._wait_for_doctor(app, pilot)
                tabs = app.query_one("#tabs", TabbedContent)
                self.assertEqual(tabs.active, "health")
                await pilot.press("ctrl+c")


class FreshInstallFirstRunTests(unittest.TestCase):
    """A brand-new empty HERMES_HOME must look healthy out of the box.

    Defaults resolve to the zero-download FTS5 backend, so absent optional
    local-HF packages (torch/transformers/sentence-transformers/numpy) must not
    produce failing doctor checks for a first-time user.
    """

    def _fresh_report(self, home: Path):
        config = _coerce_config({})
        config["hermes_home"] = str(home)
        return doctor.collect_checks(
            home,
            config,
            db_path=home / "local_memory.db",
            backup_dir=home / "backups",
            cache_dir=home / "hf-cache",
            check_network=False,
        )

    def test_empty_home_defaults_to_fts5_zero_doctor_failures(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-doctor-fresh-") as tmp:
            home = Path(tmp)
            report = self._fresh_report(home)
            failures = [c for c in report.checks if c.status == doctor.FAIL]
            self.assertEqual([], [c.id for c in failures])
            self.assertEqual(report.exit_code, 0)
            checks = {check.id: check for check in report.checks}
            self.assertEqual(checks["embedding:status"].status, doctor.OK)
            self.assertIn("FTS5", checks["embedding:status"].message)
            self.assertEqual(checks["embedding:mode"].details["provider"], "none")
            self.assertEqual(checks["embedding:local-deps"].status, doctor.OK)
            self.assertFalse(
                checks["embedding:local-deps"].details["required_by_active_backend"]
            )
            # A missing first-run database is a warning, never a failure.
            self.assertEqual(checks["database:exists"].status, doctor.WARN)

    def test_explicit_local_embedding_preference_is_preserved(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-doctor-explicit-") as tmp:
            home = Path(tmp)
            explicit = {
                "semantic_recall": True,
                "embedding_provider": "huggingface",
                "embedding_model": "Qwen/Qwen3-Embedding-0.6B",
                "embedding_local_files_only": True,
            }
            config_path = home / "local_memory.json"
            config_path.write_text(json.dumps(explicit), encoding="utf-8")

            config = _load_config(home)
            self.assertTrue(config["semantic_recall"])
            self.assertEqual(config["embedding_provider"], "huggingface")
            self.assertEqual(
                config["embedding_model"], "Qwen/Qwen3-Embedding-0.6B"
            )
            config["hermes_home"] = str(home)
            report = doctor.collect_checks(
                home,
                config,
                db_path=home / "local_memory.db",
                backup_dir=home / "backups",
                cache_dir=home / "hf-cache",
                check_network=False,
            )
            # The explicit local backend is still validated (its optional
            # stack may be absent), but the user's stored choice is untouched.
            after = json.loads(config_path.read_text(encoding="utf-8"))
            for key, value in explicit.items():
                self.assertEqual(after[key], value, key)
            checks = {check.id: check for check in report.checks}
            self.assertIn("embedding:status", checks)
            self.assertTrue(config["semantic_recall"])


class HermesVersionSeamTests(unittest.TestCase):
    def test_uses_public_user_agent_seam(self) -> None:
        fake_package = types.ModuleType("hermes_cli")
        fake_package.__path__ = []  # type: ignore[attr-defined]
        fake_version = types.ModuleType("hermes_cli.version_info")

        def hermes_user_agent(product: str = "hermes-cli") -> str:
            return f"{product}/1.0.4"

        fake_version.hermes_user_agent = hermes_user_agent  # type: ignore[attr-defined]
        with mock.patch.dict(
            sys.modules,
            {
                "hermes_cli": fake_package,
                "hermes_cli.version_info": fake_version,
            },
        ), mock.patch.dict(os.environ, {"HERMES_VERSION": ""}):
            self.assertEqual(doctor._hermes_version(), "1.0.4")

    def test_standalone_env_fallback(self) -> None:
        with mock.patch.dict(
            sys.modules, {"hermes_cli": None, "hermes_cli.version_info": None}
        ), mock.patch.dict(os.environ, {"HERMES_VERSION": "9.9.9"}):
            self.assertEqual(doctor._hermes_version(), "9.9.9")


if __name__ == "__main__":
    unittest.main()
