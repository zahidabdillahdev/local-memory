"""TUI startup and refresh database-error boundary regressions."""

from __future__ import annotations

import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.store import MemoryStore  # noqa: E402
from tui.app import run_tui  # noqa: E402
from tui.data import MemoryTUI, TUIStartupError  # noqa: E402


def _seed_db(home: Path) -> None:
    store = MemoryStore(home / "local_memory.db")
    try:
        store.add_fact("TUI review fact")
    finally:
        store.close()


class TuiBoundaryTests(unittest.TestCase):
    def test_startup_on_locked_db_is_clean(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-rel-tui-") as tmp:
            home = Path(tmp)
            _seed_db(home)
            db = home / "local_memory.db"
            locker = sqlite3.connect(db, timeout=0)
            try:
                locker.execute("BEGIN EXCLUSIVE")
                with self.assertRaises(TUIStartupError):
                    MemoryTUI(db)
                code = run_tui(db)
                self.assertEqual(code, 1)
            finally:
                locker.rollback()
                locker.close()

    def test_refresh_preserves_rows_on_db_error(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-rel-tui-refresh-") as tmp:
            home = Path(tmp)
            _seed_db(home)
            model = MemoryTUI(home / "local_memory.db")
            try:
                old_rows = list(model.fact_rows)
                with mock.patch.object(
                    model.store,
                    "list_facts",
                    side_effect=sqlite3.OperationalError("database is locked"),
                ):
                    model.refresh()
                self.assertTrue(model.refresh_error)
                self.assertEqual(model.fact_rows, old_rows)
            finally:
                model.close()


if __name__ == "__main__":
    unittest.main()
