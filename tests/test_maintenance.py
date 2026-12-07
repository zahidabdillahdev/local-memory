import os
import sqlite3
import stat
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.maintenance import backup_if_due, backup_status, verify_backup
from core.store import MemoryStore


class MaintenanceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tempdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tempdir.name) / "memory.db"
        self.backup_dir = Path(self.tempdir.name) / "backups"
        self.store = MemoryStore(self.db_path)
        self.store.add_fact("User suka kopi")
        self.store.close()

    def tearDown(self) -> None:
        self.tempdir.cleanup()

    def test_backup_is_verified_and_fresh_backup_is_skipped(self) -> None:
        first = backup_if_due(
            self.db_path, self.backup_dir, interval_hours=0, keep=2
        )
        self.assertEqual(first["status"], "created")
        path = Path(first["path"])
        self.assertTrue(path.exists())
        check = sqlite3.connect(path)
        try:
            count = check.execute("SELECT COUNT(*) FROM facts").fetchone()[0]
        finally:
            check.close()
        self.assertEqual(count, 1)

        second = backup_if_due(
            self.db_path,
            self.backup_dir,
            interval_hours=24,
            keep=2,
            now_ts=path.stat().st_mtime + 60,
        )
        self.assertEqual(second["status"], "skipped")
        self.assertEqual(second["path"], str(path))

    def test_keep_limit_prunes_only_auto_backups(self) -> None:
        manual = self.backup_dir / "local_memory-before-upgrade.db"
        self.backup_dir.mkdir(parents=True, exist_ok=True)
        manual.write_bytes(b"manual")
        backup_if_due(self.db_path, self.backup_dir, interval_hours=0, keep=2)
        backup_if_due(self.db_path, self.backup_dir, interval_hours=0, keep=1)
        status = backup_status(self.db_path, self.backup_dir)
        self.assertEqual(status["count"], 1)
        self.assertTrue(manual.exists())

    @unittest.skipIf(os.name == "nt", "POSIX file modes")
    def test_database_and_backup_are_private(self) -> None:
        self.assertEqual(
            stat.S_IMODE(self.db_path.stat().st_mode),
            0o600,
        )
        result = backup_if_due(
            self.db_path, self.backup_dir, interval_hours=0, keep=2
        )
        backup = Path(result["path"])
        checksum = Path(result["checksum_path"])
        self.assertEqual(stat.S_IMODE(backup.stat().st_mode), 0o600)
        self.assertEqual(stat.S_IMODE(checksum.stat().st_mode), 0o600)

    def test_backup_checksum_verifies_and_detects_tampering(self) -> None:
        result = backup_if_due(
            self.db_path, self.backup_dir, interval_hours=0, keep=2
        )
        backup = Path(result["path"])
        self.assertTrue(result["checksum_valid"])
        self.assertEqual(len(result["sha256"]), 64)
        self.assertEqual(verify_backup(backup)["status"], "ok")

        status = backup_status(self.db_path, self.backup_dir)
        self.assertTrue(status["checksum_valid"])
        self.assertEqual(status["checksum_status"], "ok")
        self.assertEqual(status["sha256"], result["sha256"])

        with backup.open("ab") as handle:
            handle.write(b"tampered")
        self.assertEqual(verify_backup(backup)["status"], "mismatch")
        self.assertFalse(backup_status(self.db_path, self.backup_dir)["checksum_valid"])


if __name__ == "__main__":
    unittest.main()
