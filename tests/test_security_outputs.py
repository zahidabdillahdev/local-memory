"""Security regression: key/secret names and values never reach output.

CodeQL flags clear-text logging when credential-named config values (API-key
environment variable names) flow into stdout/JSON/logging. Output paths must
carry only booleans or static labels; actual key values must never appear.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import core.cli as cli
import core.doctor as doctor
from core.embeddings import build_embedder
from core.store import MemoryStore

FAKE_SECRET = "lm-fake-secret-value-9f3a2b"
FAKE_ENV_NAME = "LM_TEST_CODQL_KEY"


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


def _write_byok_config(home: Path) -> None:
    (home / "local_memory.json").write_text(
        json.dumps(
            {
                "semantic_recall": True,
                "embedding_provider": "openai_compatible",
                "embedding_preset": "openai",
                "embedding_model": "text-embedding-3-small",
                "embedding_base_url": "https://api.openai.com/v1",
                "embedding_api_key_env": FAKE_ENV_NAME,
            }
        ),
        encoding="utf-8",
    )
    MemoryStore(home / "local_memory.db").close()


class SetupOutputSecurityTests(unittest.TestCase):
    def test_missing_key_message_never_echoes_env_name(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-sec-setup-") as tmp:
            home = Path(tmp)
            with mock.patch.dict(os.environ, {}, clear=True):
                code, out, err = run_cli(
                    home,
                    "setup",
                    "--embedding",
                    "openai-compatible",
                    "--preset",
                    "openai",
                )
            combined = out + err
            self.assertEqual(code, 2)
            self.assertIn("API-key environment variable", combined)
            self.assertNotIn("OPENAI_API_KEY", combined)
            self.assertNotIn(FAKE_SECRET, combined)

    def test_json_setup_never_echoes_key_name_or_value(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-sec-setup-json-") as tmp:
            home = Path(tmp)
            with mock.patch.dict(
                os.environ, {"OPENAI_API_KEY": FAKE_SECRET}, clear=False
            ):
                code, out, err = run_cli(
                    home,
                    "setup",
                    "--embedding",
                    "openai-compatible",
                    "--preset",
                    "openai",
                    "--yes",
                    "--json",
                )
            combined = out + err
            self.assertEqual(code, 0, err)
            self.assertNotIn(FAKE_SECRET, combined)
            self.assertNotIn("OPENAI_API_KEY", combined)
            payload = json.loads(out)
            self.assertEqual(payload["embedding_api_key_env"], "[configured]")
            self.assertTrue(payload["embedding_api_key_configured"])


class ReadOnlyCommandOutputSecurityTests(unittest.TestCase):
    def test_status_doctor_health_quality_omit_credential_name(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-sec-output-") as tmp:
            home = Path(tmp)
            _write_byok_config(home)
            # Keep doctor's network probe offline-deterministic.
            with mock.patch.dict(
                os.environ, {FAKE_ENV_NAME: FAKE_SECRET}, clear=False
            ), mock.patch.object(
                doctor, "_reachability", return_value=(True, "test")
            ):
                for argv in (
                    ("status", "--json"),
                    ("doctor", "--json"),
                    ("health", "--json"),
                    ("quality", "--json"),
                ):
                    code, out, err = run_cli(home, *argv)
                    combined = out + err
                    self.assertEqual(code, 0, f"{argv}: {err}")
                    self.assertNotIn(FAKE_SECRET, combined, argv)
                    self.assertNotIn(FAKE_ENV_NAME, combined, argv)
                    self.assertNotIn("api_key_env", combined, argv)


class LogAndErrorOutputSecurityTests(unittest.TestCase):
    def test_embedder_warning_never_echoes_env_name_or_value(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-sec-log-") as tmp:
            home = Path(tmp)
            config = {
                "semantic_recall": True,
                "embedding_provider": "openai_compatible",
                "embedding_preset": "openai",
                "embedding_model": "text-embedding-3-small",
                "embedding_base_url": "https://api.openai.com/v1",
                "embedding_api_key_env": FAKE_ENV_NAME,
                "hermes_home": str(home),
            }
            with mock.patch.dict(os.environ, {}, clear=True), self.assertLogs(
                "core.embeddings", level="WARNING"
            ) as captured:
                result = build_embedder(config, hermes_home=home)
            logs = "\n".join(captured.output)
            self.assertIsNone(result)
            self.assertNotIn(FAKE_ENV_NAME, logs)
            self.assertNotIn(FAKE_SECRET, logs)
            self.assertNotIn("OPENAI_API_KEY", logs)
            self.assertIn("API-key environment variable", logs)

    def test_provider_missing_key_error_never_echoes_env_name(self) -> None:
        from core.embeddings import EmbeddingConfig, OpenAIEmbeddingProvider

        with tempfile.TemporaryDirectory(prefix="lm-sec-error-") as tmp:
            config = EmbeddingConfig(
                enabled=True,
                provider="openai_compatible",
                model="text-embedding-3-small",
                base_url="https://api.openai.com/v1",
                api_key_env=FAKE_ENV_NAME,
                hermes_home=tmp,
            )
            provider = OpenAIEmbeddingProvider(config)
            with mock.patch.dict(os.environ, {}, clear=True), self.assertRaises(
                Exception
            ) as raised:
                provider.embed(["hello"])
            message = str(raised.exception)
            self.assertNotIn(FAKE_ENV_NAME, message)
            self.assertNotIn(FAKE_SECRET, message)


if __name__ == "__main__":
    unittest.main()
