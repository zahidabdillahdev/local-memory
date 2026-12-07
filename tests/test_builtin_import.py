"""Tests for importing approved built-in MEMORY.md / USER.md entries."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from core.builtin_import import import_builtin_memories
from core.store import MemoryStore


class BuiltinImportTests(unittest.TestCase):
    def test_import_skips_duplicates_and_blocked_entries(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            store = MemoryStore(Path(temp) / "memory.db")
            try:
                entries = {
                    "memory": [
                        "Hermes runs locally on macOS.",
                        "[BLOCKED: poisoned]",
                    ],
                    "user": [
                        "User prefers short answers.",
                        "User prefers short answers.",
                    ],
                }
                first = import_builtin_memories(store, entries=entries)
                self.assertEqual(first["imported"], 2)
                self.assertEqual(first["skipped"], 1)
                self.assertEqual(first["rejected"], 1)
                self.assertEqual(
                    store.stats()["facts_active"], 2
                )
                second = import_builtin_memories(store, entries=entries)
                self.assertEqual(second["imported"], 0)
                self.assertGreaterEqual(second["skipped"], 2)
                sources = {
                    row["source"] for row in store.list_active_facts()
                }
                self.assertEqual(sources, {"builtin-import"})
            finally:
                store.close()

    def test_dry_run_does_not_write(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            store = MemoryStore(Path(temp) / "memory.db")
            try:
                result = import_builtin_memories(
                    store,
                    entries={"user": ["User prefers short answers."]},
                    dry_run=True,
                )
                self.assertEqual(result["imported"], 1)
                self.assertEqual(store.stats()["facts_active"], 0)
            finally:
                store.close()


if __name__ == "__main__":
    unittest.main()
