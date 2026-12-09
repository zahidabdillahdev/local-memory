"""PII redaction for exports and log records."""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import logging
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import core.cli as cli  # noqa: E402
import core.privacy as privacy  # noqa: E402
from core.privacy import (  # noqa: E402
    PiiRedactingFilter,
    redact_pii,
)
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
            code = args.func(args)
    return code, stdout.getvalue(), stderr.getvalue()


class PiiRedactionTests(unittest.TestCase):
    def test_identifiers_are_masked(self) -> None:
        source = (
            "Email zahid@example.com phone +62 812-3456-7890 "
            "card 4111 1111 1111 1111 ip 192.168.100.42 "
            "ktp 3201 2345 6789 0001"
        )
        redacted = redact_pii(source)
        self.assertIn("[REDACTED_EMAIL]", redacted)
        self.assertIn("[REDACTED_PHONE]", redacted)
        self.assertIn("[REDACTED_CARD]", redacted)
        self.assertIn("[REDACTED_IP]", redacted)
        self.assertIn("[REDACTED_ID]", redacted)
        for value in (
            "zahid@example.com",
            "812-3456-7890",
            "4111 1111 1111 1111",
            "192.168.100.42",
            "3201 2345 6789 0001",
        ):
            self.assertNotIn(value, redacted)

    def test_dates_and_versions_are_not_phone_numbers(self) -> None:
        source = "Update 2026-12-09 keeps version 1.0.5"
        self.assertEqual(redact_pii(source), source)

    def test_log_filter_redacts_rendered_message(self) -> None:
        record = logging.LogRecord(
            "local-memory",
            logging.INFO,
            __file__,
            1,
            "contact %s",
            ("zahid@example.com",),
            None,
        )
        PiiRedactingFilter().filter(record)
        self.assertEqual(record.getMessage(), "contact [REDACTED_EMAIL]")

    def test_log_context_redacts_child_logger_output(self) -> None:
        logger = logging.getLogger("lm-pii-child-test")
        logger.setLevel(logging.INFO)
        logger.propagate = False
        stream = io.StringIO()
        handler = logging.StreamHandler(stream)
        logger.addHandler(handler)
        try:
            with privacy.pii_redacted_logs():
                logger.info("contact %s", "zahid@example.com")
        finally:
            logger.removeHandler(handler)
        self.assertIn("[REDACTED_EMAIL]", stream.getvalue())
        self.assertNotIn("zahid@example.com", stream.getvalue())

    def test_cli_export_redacts_output_but_not_sqlite(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-pii-export-") as tmp:
            home = Path(tmp)
            store = MemoryStore(home / "local_memory.db")
            try:
                store.add_fact("Contact zahid@example.com or +62 812-3456-7890")
            finally:
                store.close()
            output = home / "export.jsonl"
            code, _out, err = run_cli(
                home,
                "export",
                "--format",
                "jsonl",
                "--output",
                str(output),
                "--redact-pii",
            )
            self.assertEqual(code, 0, err)
            records = [json.loads(line) for line in output.read_text().splitlines()]
            fact = next(item for item in records if item["type"] == "fact")
            self.assertIn("[REDACTED_EMAIL]", fact["text"])
            self.assertIn("[REDACTED_PHONE]", fact["text"])

            store = MemoryStore(home / "local_memory.db")
            try:
                rows = store.export_bundle()["facts"]
            finally:
                store.close()
            stored = next(row for row in rows if row["text"].startswith("Contact"))
            self.assertIn("zahid@example.com", stored["text"])
            self.assertIn("+62 812-3456-7890", stored["text"])


if __name__ == "__main__":
    unittest.main()
