"""LM-06: compact --vacuum truncates WAL and reports honest sizes."""

from __future__ import annotations

import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.store import MemoryStore


def _wal_size(db_path: Path) -> int:
    try:
        return int(Path(str(db_path) + "-wal").stat().st_size)
    except OSError:
        return 0


class CompactWalTests(unittest.TestCase):
    def test_vacuum_truncates_wal_and_reports_consistent_sizes(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-compact-wal-") as tmp:
            db_path = Path(tmp) / "memory.db"
            store = MemoryStore(db_path)
            try:
                store.archive_turn(
                    "s1",
                    "Large WAL test content " + ("x" * 200_000),
                    "Assistant response " + ("y" * 100_000),
                )
                wal_before = _wal_size(db_path)
                self.assertGreater(wal_before, 0)
                before_total = sum(
                    int(Path(str(db_path) + suffix).stat().st_size)
                    for suffix in ("", "-wal", "-shm")
                    if Path(str(db_path) + suffix).exists()
                )
                report = store.compact_database(vacuum=True)
                wal_after = _wal_size(db_path)
                after_total = sum(
                    int(Path(str(db_path) + suffix).stat().st_size)
                    for suffix in ("", "-wal", "-shm")
                    if Path(str(db_path) + suffix).exists()
                )
                self.assertTrue(report["ok"], report)
                self.assertEqual(report["wal_bytes_before"], wal_before)
                self.assertEqual(report["wal_bytes_after"], wal_after)
                self.assertEqual(report["wal_bytes"], wal_after)
                self.assertEqual(report["before_bytes"], before_total)
                self.assertEqual(report["after_bytes"], after_total)
                self.assertEqual(
                    report["saved_bytes"], max(0, before_total - after_total)
                )
                self.assertTrue(report["wal_truncated"])
                self.assertLess(wal_after, wal_before)
                self.assertEqual(wal_after, 0)
            finally:
                store.close()

    def test_blocked_truncate_falls_back_without_crashing(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-compact-busy-") as tmp:
            db_path = Path(tmp) / "memory.db"
            store = MemoryStore(db_path)
            reader = sqlite3.connect(db_path, timeout=1.0)
            try:
                store.add_fact("Fact before busy checkpoint")
                reader.execute("BEGIN")
                reader.execute("SELECT COUNT(*) FROM facts").fetchone()
                report = store.compact_database(vacuum=True)
                self.assertFalse(report["ok"], report)
                self.assertTrue(report.get("wal_blocked"), report)
                self.assertFalse(report["wal_truncated"])
                self.assertTrue(report.get("warnings"))
                self.assertIn("wal_bytes", report)
            finally:
                reader.rollback()
                reader.close()
                store.close()


if __name__ == "__main__":
    unittest.main()
