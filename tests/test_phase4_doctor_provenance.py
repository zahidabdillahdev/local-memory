"""Phase 4 doctor check for dangling provenance references."""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import core.cli as cli  # noqa: E402
import core.doctor as doctor  # noqa: E402
from core.store import MemoryStore, ReadOnlyStore  # noqa: E402

PROVENANCE_FIX_HINT = "hermes local-memory maintain --provenance --dry-run"


class DoctorProvenanceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tempdir = tempfile.TemporaryDirectory(prefix="lm-doctor-prov-")
        self.home = Path(self.tempdir.name)
        self.db_path = self.home / "local_memory.db"
        self.backup_dir = self.home / "backups"
        self.cache_dir = self.home / "hf-cache"
        self.cache_dir.mkdir()
        self.config = {
            "db_path": str(self.db_path),
            "backup_dir": str(self.backup_dir),
        }
        (self.home / "local_memory.json").write_text(
            json.dumps(self.config), encoding="utf-8"
        )

    def tearDown(self) -> None:
        self.tempdir.cleanup()

    def _collect(self):
        return doctor.collect_checks(
            self.home,
            self.config,
            db_path=self.db_path,
            backup_dir=self.backup_dir,
            cache_dir=self.cache_dir,
            check_network=False,
        )

    def _provenance_check(self, report):
        return next(
            check for check in report.checks if check.id == "database:provenance"
        )

    def _seed_database(self) -> dict[str, int]:
        store = MemoryStore(self.db_path)
        try:
            fact = store.add_fact("User suka kopi", category="user_pref")
            observation = store.add_observation("s-prov", "User likes coffee")
        finally:
            store.close()
        return {
            "fact_id": int(fact["id"]),
            "observation_id": int(observation["id"]),
        }

    def _make_dangling(self, fact_id: int, observation_id: int) -> None:
        connection = sqlite3.connect(self.db_path)
        try:
            connection.execute(
                "UPDATE facts SET source_event_id = 999999 WHERE id = ?",
                (fact_id,),
            )
            connection.execute(
                "UPDATE observations SET event_id = 888888, "
                "resolved_fact_id = 777777 WHERE id = ?",
                (observation_id,),
            )
            connection.commit()
        finally:
            connection.close()

    def _dangling_counts(self) -> dict[str, int]:
        with ReadOnlyStore(self.db_path) as store:
            return store.dangling_provenance_preview()

    def _run_cli(self, *argv: str) -> tuple[int, str, str]:
        parser = argparse.ArgumentParser(prog="hermes")
        subs = parser.add_subparsers()
        local_memory = subs.add_parser("local-memory")
        cli.register_cli(local_memory)
        args = parser.parse_args(["local-memory", *argv])
        stdout, stderr = io.StringIO(), io.StringIO()
        with mock.patch.object(cli, "_home", return_value=self.home):
            with contextlib.redirect_stdout(stdout):
                with contextlib.redirect_stderr(stderr):
                    code = args.func(args)
        return code, stdout.getvalue(), stderr.getvalue()

    def test_clean_database_reports_ok(self) -> None:
        self._seed_database()
        report = self._collect()
        check = self._provenance_check(report)
        self.assertEqual(check.status, doctor.OK)
        self.assertFalse(check.repairable)
        self.assertEqual(check.details["facts_source_events"], 0)
        self.assertEqual(check.details["observations_resolved_facts"], 0)
        self.assertEqual(check.details["observations_events"], 0)
        self.assertEqual(check.details["total"], 0)
        self.assertEqual(report.status, doctor.OK)

    def test_missing_source_event_warns_without_repairing(self) -> None:
        seeded = self._seed_database()
        self._make_dangling(seeded["fact_id"], seeded["observation_id"])

        report = self._collect()
        check = self._provenance_check(report)
        self.assertEqual(check.status, doctor.WARN)
        self.assertEqual(report.status, doctor.WARN)
        self.assertTrue(check.repairable)
        self.assertEqual(check.details["facts_source_events"], 1)
        self.assertEqual(check.details["observations_resolved_facts"], 1)
        self.assertEqual(check.details["observations_events"], 1)
        self.assertEqual(check.details["total"], 3)
        self.assertEqual(check.details["fix_hint"], PROVENANCE_FIX_HINT)
        self.assertTrue(check.details["read_only"])
        self.assertIn("1 facts with missing source events", check.message)
        self.assertIn(
            "1 observations with missing resolved facts", check.message
        )
        self.assertIn("1 observations with missing events", check.message)

        # Diagnostics report only; they never clear provenance references.
        self.assertEqual(
            self._dangling_counts(),
            {
                "facts_source_events": 1,
                "observations_resolved_facts": 1,
                "observations_events": 1,
            },
        )
        plan = doctor.build_repair_plan(report)
        self.assertFalse(
            any(
                item.get("action")
                in {"cleanup_orphans", "cleanup_provenance", "cleanup_dangling"}
                for item in plan
            ),
            plan,
        )
        doctor.apply_repairs(plan)
        self.assertEqual(self._dangling_counts()["facts_source_events"], 1)

    def test_cli_json_reports_provenance_warning(self) -> None:
        seeded = self._seed_database()
        self._make_dangling(seeded["fact_id"], seeded["observation_id"])

        code, stdout, stderr = self._run_cli("doctor", "--json")
        self.assertEqual(code, 0, stderr)
        payload = json.loads(stdout)
        self.assertEqual(payload["status"], "warn")
        check = next(
            item
            for item in payload["checks"]
            if item["id"] == "database:provenance"
        )
        self.assertEqual(check["status"], "warn")
        self.assertEqual(check["details"]["facts_source_events"], 1)
        self.assertEqual(check["details"]["observations_resolved_facts"], 1)
        self.assertEqual(check["details"]["observations_events"], 1)
        self.assertEqual(check["details"]["fix_hint"], PROVENANCE_FIX_HINT)
        self.assertTrue(check["repairable"])
        self.assertTrue(
            any(PROVENANCE_FIX_HINT in hint for hint in payload["next_steps"])
        )
        self.assertFalse(
            any("doctor --fix" in hint for hint in payload["next_steps"])
        )
        # The JSON CLI path is read-only too.
        self.assertEqual(self._dangling_counts()["observations_events"], 1)

    def test_existing_cleanup_command_clears_warning(self) -> None:
        seeded = self._seed_database()
        self._make_dangling(seeded["fact_id"], seeded["observation_id"])

        store = MemoryStore(self.db_path)
        try:
            dry = store.cleanup_dangling_provenance(dry_run=True)
            self.assertEqual(dry["facts_source_events"], 1)
            self.assertEqual(dry["facts_cleared"], 0)
            # Preview only: doctor still reports the warning afterwards.
            self.assertEqual(
                self._provenance_check(self._collect()).status, doctor.WARN
            )
            applied = store.cleanup_dangling_provenance(dry_run=False)
        finally:
            store.close()
        self.assertEqual(applied["facts_cleared"], 1)
        self.assertEqual(applied["observations_cleared"], 1)
        self.assertEqual(applied["observations_events_cleared"], 1)

        report = self._collect()
        self.assertEqual(self._provenance_check(report).status, doctor.OK)
        self.assertEqual(report.status, doctor.OK)


if __name__ == "__main__":
    unittest.main()
