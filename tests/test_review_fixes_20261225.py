"""Regression tests for the 2026-12-25 read-only review fixes."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from core.config import _coerce_config
from core.doctor import collect_checks
from core.hardening import sqlite_readonly_uri
from core.maintenance import backup_if_due, inspect_backup
from core.store import MemoryStore


class SqliteReadonlyUriTests(unittest.TestCase):
    def test_helper_percent_encodes_special_characters(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-uri-") as tmp:
            path = Path(tmp) / "space #?% ü.db"
            uri = sqlite_readonly_uri(path)
            self.assertTrue(uri.startswith("file://"))
            self.assertTrue(uri.endswith("?mode=ro"))
            self.assertIn("%20", uri)
            self.assertIn("%23", uri)
            self.assertIn("%3F", uri)
            self.assertIn("%25", uri)
            self.assertIn("%C3%BC", uri)

    def test_backup_escapes_special_character_paths(self) -> None:
        names = (
            "plain.db",
            "hash#name.db",
            "query?x.db",
            "pct%20name.db",
            "space name.db",
            "non-ascii-é.db",
        )
        for index, name in enumerate(names):
            with self.subTest(name=name):
                with tempfile.TemporaryDirectory(prefix=f"lm-uri-{index}-") as tmp:
                    case_dir = Path(tmp)
                    db_path = case_dir / name
                    store = MemoryStore(db_path)
                    try:
                        store.add_fact("Path-safe fact", category="general")
                    finally:
                        store.close()
                    result = backup_if_due(db_path, case_dir / "backups")
                    self.assertEqual(result.get("status"), "created")
                    inspection = inspect_backup(
                        result["path"], allow_unverified=True
                    )
                    self.assertEqual(inspection.get("status"), "ok")
                    self.assertEqual(int(inspection.get("facts") or 0), 1)
                    allowed = {
                        name,
                        f"{name}-wal",
                        f"{name}-shm",
                        "backups",
                    }
                    self.assertEqual(
                        {entry.name for entry in case_dir.iterdir()} - allowed,
                        set(),
                    )

    def test_doctor_reads_special_character_path_without_creating_files(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-doctor-") as tmp:
            case_dir = Path(tmp)
            db_path = case_dir / "space #?% ü.db"
            store = MemoryStore(db_path)
            try:
                store.add_fact("Doctor-safe fact", category="general")
            finally:
                store.close()
            before = {entry.name for entry in case_dir.iterdir()}
            config = _coerce_config({})
            config["hermes_home"] = str(case_dir)
            report = collect_checks(
                case_dir,
                config,
                db_path=db_path,
                backup_dir=case_dir / "backups",
                cache_dir=case_dir / "hf",
                check_network=False,
            )
            after = {entry.name for entry in case_dir.iterdir()}
            self.assertEqual(
                after - before - {f"{db_path.name}-wal", f"{db_path.name}-shm"},
                set(),
            )
            schema_check = next(
                check for check in report.checks if check.id == "database:schema"
            )
            self.assertNotEqual(schema_check.status, "fail")
            self.assertEqual(
                [
                    check.id
                    for check in report.checks
                    if check.status == "fail"
                    and check.id.startswith("database:")
                ],
                [],
            )


if __name__ == "__main__":
    unittest.main()
