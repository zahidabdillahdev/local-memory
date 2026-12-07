"""v1.14.1 backup/doctor integrity tests (temporary files only)."""

from __future__ import annotations

import os
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import core.doctor as doctor
from core.hardening import checksum_path_for
from core.maintenance import backup_if_due
from core.store import MemoryStore


def _valid_sqlite(path: Path) -> None:
    connection = sqlite3.connect(path)
    try:
        connection.execute("CREATE TABLE IF NOT EXISTS t (id INTEGER)")
        connection.commit()
    finally:
        connection.close()


class BackupIntegrityV1141Tests(unittest.TestCase):
    def setUp(self) -> None:
        self.tempdir = tempfile.TemporaryDirectory(prefix="lm-integrity-")
        self.home = Path(self.tempdir.name)
        self.db_path = self.home / "local_memory.db"
        self.backup_dir = self.home / "backups"
        self.backup_dir.mkdir()
        self.cache_dir = self.home / "hf"
        self.cache_dir.mkdir()
        store = MemoryStore(self.db_path)
        store.add_fact("Integrity fact", category="project")
        store.close()
        self.config = {
            "db_path": str(self.db_path),
            "backup_dir": str(self.backup_dir),
        }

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

    def test_corrupt_auto_backup_is_not_backfilled(self) -> None:
        corrupt = self.backup_dir / "local_memory-auto-corrupt.db"
        corrupt.write_bytes(b"not sqlite")
        report = self._collect()
        check = next(
            item
            for item in report.checks
            if item.id == "backup:local_memory-auto-corrupt.db"
        )
        self.assertEqual(check.status, doctor.FAIL)
        self.assertFalse(check.details.get("sqlite_valid"))
        plan = doctor.build_repair_plan(report)
        self.assertFalse(
            any(
                item.get("action") == "write_checksum"
                and item.get("path") == str(corrupt)
                for item in plan
            )
        )
        doctor.apply_repairs(plan)
        self.assertFalse(checksum_path_for(corrupt).exists())

    def test_manual_backup_is_reported_but_not_mutated(self) -> None:
        manual = self.backup_dir / "manual.db"
        _valid_sqlite(manual)
        os.chmod(manual, 0o644)
        report = self._collect()
        check = next(
            item for item in report.checks if item.id == "backup:manual.db"
        )
        self.assertEqual(check.details.get("backup_class"), "manual")
        self.assertFalse(check.repairable)
        plan = doctor.build_repair_plan(report)
        self.assertFalse(
            any(item.get("path") == str(manual) for item in plan)
        )
        doctor.apply_repairs(plan)
        self.assertFalse(checksum_path_for(manual).exists())
        self.assertEqual(manual.stat().st_mode & 0o777, 0o644)

    def test_malformed_checksum_sidecar_is_a_clean_failure(self) -> None:
        result = backup_if_due(
            self.db_path, self.backup_dir, interval_hours=0
        )
        backup = Path(result["path"])
        checksum_path_for(backup).write_bytes(b"\xff\xfe\x00\x01")
        report = self._collect()
        check = next(
            item
            for item in report.checks
            if item.id == f"backup:{backup.name}"
        )
        self.assertEqual(check.status, doctor.FAIL)
        self.assertEqual(
            check.details.get("checksum_status"), "invalid_checksum"
        )

    def test_invalid_fresh_backup_does_not_suppress_new_backup(self) -> None:
        first = backup_if_due(
            self.db_path, self.backup_dir, interval_hours=0
        )
        first_path = Path(first["path"])
        first_path.write_bytes(b"corrupt")
        second = backup_if_due(
            self.db_path, self.backup_dir, interval_hours=24
        )
        self.assertEqual(second["status"], "created")
        self.assertNotEqual(second["path"], str(first_path))
        self.assertTrue(Path(second["path"]).exists())

    def test_missing_checksum_backup_does_not_suppress_new_backup(self) -> None:
        first = backup_if_due(
            self.db_path, self.backup_dir, interval_hours=0
        )
        first_path = Path(first["path"])
        checksum_path_for(first_path).unlink()
        second = backup_if_due(
            self.db_path, self.backup_dir, interval_hours=24
        )
        self.assertEqual(second["status"], "created")
        self.assertNotEqual(second["path"], str(first_path))


if __name__ == "__main__":
    unittest.main()