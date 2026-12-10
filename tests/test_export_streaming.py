"""Streaming export and CLI export-error regressions."""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import core.cli as cli  # noqa: E402
from core.portability import MAX_MARKDOWN_RECORDS, write_export  # noqa: E402
from core.store import MemoryStore  # noqa: E402


def run_cli(home: Path, *argv: str) -> tuple[int, str, str]:
    parser = argparse.ArgumentParser(prog="hermes")
    subs = parser.add_subparsers()
    lm = subs.add_parser("local-memory")
    cli.register_cli(lm)
    args = parser.parse_args(["local-memory", *argv])
    stdout, stderr = io.StringIO(), io.StringIO()
    with mock.patch.object(cli, "_home", return_value=home):
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            try:
                code = args.func(args)
            except Exception as exc:  # pragma: no cover - failure diagnostic
                return -1, "", f"{type(exc).__name__}: {exc}"
    return code, stdout.getvalue(), stderr.getvalue()


def _seed_db(home: Path) -> None:
    store = MemoryStore(home / "local_memory.db")
    try:
        store.add_fact("Export streaming fact")
    finally:
        store.close()


class StreamingExportTests(unittest.TestCase):
    def test_jsonl_streams_without_build_records(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-rel-stream-") as tmp:
            home = Path(tmp)
            store = MemoryStore(home / "memory.db")
            store.add_fact("Streaming fact")
            output = home / "export.jsonl"
            with mock.patch(
                "core.portability.build_records",
                side_effect=AssertionError("JSONL export must stream"),
            ):
                result = write_export(store, output, output_format="jsonl")
            store.close()
            self.assertTrue(result["ok"])
            lines = [json.loads(line) for line in output.read_text().splitlines()]
            self.assertEqual(lines[0]["type"], "meta")
            self.assertEqual(lines[0]["record_counts"]["facts"], 1)
            self.assertEqual(lines[1]["type"], "fact")
            self.assertEqual(output.stat().st_mode & 0o777, 0o600)

    def test_cli_export_reports_memory_error_cleanly(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-rel-export-cli-") as tmp:
            home = Path(tmp)
            _seed_db(home)
            output = home / "export.jsonl"
            with mock.patch(
                "core.portability.write_export", side_effect=MemoryError()
            ):
                code, out, err = run_cli(
                    home, "export", "--format", "jsonl", "--output", str(output)
                )
            self.assertEqual(code, 1)
            self.assertIn("export failed", err)

    def test_markdown_size_bound_is_clean(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-rel-md-") as tmp:
            home = Path(tmp)
            store = MemoryStore(home / "memory.db")
            store.add_fact("Markdown fact")
            output = home / "export.md"
            with mock.patch.object(
                store,
                "export_counts",
                return_value={
                    "facts": MAX_MARKDOWN_RECORDS + 1,
                    "links": 0,
                    "outcomes": 0,
                    "session_learnings": 0,
                },
            ):
                with self.assertRaises(ValueError):
                    write_export(store, output, output_format="markdown")
            store.close()
            self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
