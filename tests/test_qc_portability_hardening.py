"""QC: portable export/import path, permission, and input hardening."""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.portability import (  # noqa: E402
    MAX_LINE_BYTES,
    read_export,
    write_export,
)
from core.store import MemoryStore  # noqa: E402


class ExportImportHardeningTests(unittest.TestCase):
    def _seed_store(self, home: Path) -> MemoryStore:
        store = MemoryStore(home / "memory.db")
        store.add_fact("Deploy rollback uses blue-green", category="project")
        store.add_fact("Never run destructive migrations", category="decision")
        return store

    def test_export_refuses_symlink_target(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-qc-symlink-") as tmp:
            home = Path(tmp)
            store = self._seed_store(home)
            try:
                target = home / "target.jsonl"
                target.write_text("keep-me", encoding="utf-8")
                link = home / "export.jsonl"
                link.symlink_to(target)
                with self.assertRaises(ValueError):
                    write_export(store, link, output_format="jsonl")
                self.assertEqual(target.read_text(encoding="utf-8"), "keep-me")
            finally:
                store.close()

    def test_export_refuses_directory_and_forces_0600(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-qc-mode-") as tmp:
            home = Path(tmp)
            store = self._seed_store(home)
            try:
                with self.assertRaises(ValueError):
                    write_export(store, home, output_format="jsonl")
                output = home / "export.jsonl"
                output.write_text("old", encoding="utf-8")
                os.chmod(output, 0o644)
                write_export(store, output, output_format="jsonl")
                self.assertEqual(output.stat().st_mode & 0o777, 0o600)
            finally:
                store.close()

    def test_read_export_recovers_from_malformed_lines(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-qc-malformed-") as tmp:
            home = Path(tmp)
            store = self._seed_store(home)
            try:
                output = home / "export.jsonl"
                write_export(store, output, output_format="jsonl")
            finally:
                store.close()
            lines = output.read_text(encoding="utf-8").splitlines()
            output.write_text(
                "\n".join(
                    [lines[0], "not-json", '{"type":"mystery"}', lines[1]]
                )
                + "\n",
                encoding="utf-8",
            )
            header, groups, errors = read_export(output)
            self.assertEqual(header["type"], "meta")
            self.assertEqual(len(groups["facts"]), 1)
            self.assertEqual(len(errors), 2)

    def test_read_export_rejects_oversized_line_and_file(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-qc-oversize-") as tmp:
            home = Path(tmp)
            store = self._seed_store(home)
            try:
                output = home / "export.jsonl"
                write_export(store, output, output_format="jsonl")
            finally:
                store.close()
            header_line = output.read_text(encoding="utf-8").splitlines()[0]
            huge = home / "huge.jsonl"
            with huge.open("wb") as handle:
                handle.write((header_line + "\n").encode("utf-8"))
                handle.write(b"x" * (MAX_LINE_BYTES + 1) + b"\n")
            header, groups, errors = read_export(huge)
            self.assertEqual(header["type"], "meta")
            self.assertTrue(any("exceeds" in error for error in errors))
            with mock.patch("core.portability.MAX_SOURCE_BYTES", 16):
                with self.assertRaises(ValueError):
                    read_export(huge)

    def test_read_export_rejects_non_regular_path(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-qc-nonregular-") as tmp:
            with self.assertRaises(ValueError):
                read_export(Path(tmp))
            missing = Path(tmp) / "missing.jsonl"
            with self.assertRaises(ValueError):
                read_export(missing)

if __name__ == "__main__":
    unittest.main()
