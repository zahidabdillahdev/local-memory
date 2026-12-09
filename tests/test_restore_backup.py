import shutil
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.maintenance import backup_now, restore_backup
from core.store import MemoryStore


class RestoreBackupTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tempdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tempdir.name) / "memory.db"
        self.backup_dir = Path(self.tempdir.name) / "backups"
        self.store = MemoryStore(self.db_path)
        self.store.add_fact("Original fact one", category="general")
        self.store.add_fact("Original fact two", category="general")
        self.store.close()

    def tearDown(self) -> None:
        self.tempdir.cleanup()

    def _texts(self, path: Path) -> list[str]:
        store = MemoryStore(path)
        try:
            return [row["text"] for row in store.list_active_facts(limit=20)]
        finally:
            store.close()

    def test_restore_to_copy_keeps_live_database_untouched(self) -> None:
        created = backup_now(self.db_path, self.backup_dir)
        self.assertEqual(created["status"], "created")

        store = MemoryStore(self.db_path)
        store.add_fact("Fact after backup", category="general")
        store.close()

        target = Path(self.tempdir.name) / "restored.db"
        result = restore_backup(
            created["path"],
            self.db_path,
            target_path=target,
            dry_run=False,
            yes=True,
            backup_dir=self.backup_dir,
        )
        self.assertEqual(result["status"], "restored")
        self.assertEqual(result["mode"], "copied")
        self.assertEqual(
            self._texts(target),
            ["Original fact one", "Original fact two"],
        )
        self.assertEqual(len(self._texts(self.db_path)), 3)

    def test_replace_live_creates_safety_backup_and_restores_rows(self) -> None:
        created = backup_now(self.db_path, self.backup_dir)
        self.assertEqual(created["status"], "created")

        store = MemoryStore(self.db_path)
        store.add_fact("Fact after backup", category="general")
        store.close()

        result = restore_backup(
            created["path"],
            self.db_path,
            replace=True,
            dry_run=False,
            yes=True,
            backup_dir=self.backup_dir,
        )
        self.assertEqual(result["status"], "restored")
        self.assertEqual(result["mode"], "replaced_live")
        safety = Path(result["safety_backup"]["path"])
        self.assertTrue(safety.exists())
        safety_store = MemoryStore(safety)
        try:
            self.assertEqual(len(safety_store.list_active_facts(limit=20)), 3)
        finally:
            safety_store.close()
        self.assertEqual(
            self._texts(self.db_path),
            ["Original fact one", "Original fact two"],
        )
        self.assertFalse(Path(f"{self.db_path}-wal").exists())
        self.assertFalse(Path(f"{self.db_path}-shm").exists())

    def test_tampered_backup_is_refused(self) -> None:
        created = backup_now(self.db_path, self.backup_dir)
        backup = Path(created["path"])
        with backup.open("ab") as handle:
            handle.write(b"tampered")
        target = Path(self.tempdir.name) / "restored.db"
        result = restore_backup(
            backup,
            self.db_path,
            target_path=target,
            dry_run=False,
            yes=True,
            backup_dir=self.backup_dir,
        )
        self.assertEqual(result["status"], "refused")
        self.assertFalse(target.exists())

    @unittest.skipUnless(shutil.which("lsof"), "lsof is required")
    def test_replace_refuses_while_another_connection_is_open(self) -> None:
        created = backup_now(self.db_path, self.backup_dir)
        store = MemoryStore(self.db_path)
        try:
            store.add_fact("Open process fact", category="general")
            result = restore_backup(
                created["path"],
                self.db_path,
                replace=True,
                dry_run=False,
                yes=True,
                backup_dir=self.backup_dir,
            )
        finally:
            store.close()
        self.assertEqual(result["status"], "refused")
        self.assertEqual(result["reason"], "live_database_open_close_hermes")
        self.assertEqual(len(self._texts(self.db_path)), 3)


if __name__ == "__main__":
    unittest.main()
