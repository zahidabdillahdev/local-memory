"""Public-release foundation tests: setup, config panel, permissions, purge."""

from __future__ import annotations

import argparse
import contextlib
import importlib.util
import io
import json
import stat
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from secret_scope_helpers import fake_secret_scope  # noqa: E402

import core.cli as cli  # noqa: E402
import core.config as config  # noqa: E402
import core.config_schema as config_schema  # noqa: E402
from core.maintenance import backup_if_due  # noqa: E402
from core.store import MemoryStore  # noqa: E402


def load_provider_module():
    spec = importlib.util.spec_from_file_location(
        "local_memory_v1171_test",
        ROOT / "__init__.py",
        submodule_search_locations=[str(ROOT)],
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules["local_memory_v1171_test"] = module
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def run_cli(home: Path, *argv: str) -> tuple[int, str, str]:
    parser = argparse.ArgumentParser(prog="hermes")
    subs = parser.add_subparsers()
    local_memory = subs.add_parser("local-memory")
    cli.register_cli(local_memory)
    args = parser.parse_args(["local-memory", *argv])
    stdout, stderr = io.StringIO(), io.StringIO()
    with mock.patch.object(cli, "_home", return_value=home), contextlib.redirect_stdout(
        stdout
    ), contextlib.redirect_stderr(stderr):
        code = args.func(args)
    return code, stdout.getvalue(), stderr.getvalue()


class SetupCLITests(unittest.TestCase):
    def test_fts_only_setup_creates_private_offline_database_and_doctor_is_ok(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            home = Path(temp)
            code, _, _ = run_cli(
                home, "setup", "--embedding", "fts-only", "--yes"
            )
            self.assertEqual(code, 0)
            config_path = home / "local_memory.json"
            db_path = home / "local_memory.db"
            self.assertTrue(config_path.is_file())
            self.assertTrue(db_path.is_file())
            self.assertEqual(stat.S_IMODE(config_path.stat().st_mode), 0o600)
            self.assertEqual(stat.S_IMODE(db_path.stat().st_mode), 0o600)
            code, out, _ = run_cli(home, "doctor", "--json")
            report = json.loads(out)
            self.assertEqual(code, 0)
            self.assertEqual(report["status"], "ok")
            self.assertEqual(report["embedding_status"], "fts_only")
            self.assertIn("hermes_version", report)
            self.assertEqual(report["summary"]["fail"], 0)

    def test_openai_compatible_preset_ollama_is_keyless(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            home = Path(temp)
            code, out, _ = run_cli(
                home,
                "setup",
                "--embedding",
                "openai-compatible",
                "--preset",
                "ollama",
                "--yes",
                "--json",
            )
            self.assertEqual(code, 0)
            data = json.loads(out)
            self.assertEqual(data["embedding_provider"], "openai_compatible")
            self.assertEqual(data["embedding_preset"], "ollama")
            self.assertEqual(data["embedding_base_url"], "http://127.0.0.1:11434/v1")
            self.assertEqual(data["embedding_api_key_env"], "")
            saved = json.loads((home / "local_memory.json").read_text())
            self.assertTrue(saved["semantic_recall"])

    def test_missing_key_requires_yes_and_never_writes_secret(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            home = Path(temp)
            with fake_secret_scope({}):
                code, _, stderr = run_cli(
                    home,
                    "setup",
                    "--embedding",
                    "openai-compatible",
                    "--preset",
                    "openai",
                )
            self.assertEqual(code, 2)
            self.assertIn("API-key environment variable", stderr)
            self.assertNotIn("OPENAI_API_KEY", stderr)
            self.assertFalse((home / "local_memory.json").exists())
            with fake_secret_scope({"OPENAI_API_KEY": "sk-not-written"}):
                code, _, _ = run_cli(
                    home,
                    "setup",
                    "--embedding",
                    "openai-compatible",
                    "--preset",
                    "openai",
                )
            self.assertEqual(code, 0)
            saved = (home / "local_memory.json").read_text()
            self.assertNotIn("sk-not-written", saved)
            self.assertIn("OPENAI_API_KEY", saved)

    def test_huggingface_requires_consent_without_packages(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            home = Path(temp)
            original_find_spec = importlib.util.find_spec
            missing = {
                "torch",
                "transformers",
                "sentence_transformers",
                "numpy",
            }

            def find_spec(name, *args, **kwargs):
                if name in missing:
                    return None
                return original_find_spec(name, *args, **kwargs)

            with mock.patch(
                "core.cli.importlib.util.find_spec", side_effect=find_spec
            ):
                code, _, stderr = run_cli(
                    home, "setup", "--embedding", "huggingface"
                )
            self.assertEqual(code, 2)
            self.assertIn("embeddings", stderr)
            self.assertIn("local-embeddings", stderr)
            code, out, _ = run_cli(
                home, "setup", "--embedding", "huggingface", "--yes", "--json"
            )
            self.assertEqual(code, 0)
            data = json.loads(out)
            self.assertEqual(data["embedding_model"], "Qwen/Qwen3-Embedding-0.6B")
            self.assertEqual(data["embedding_dimensions"], 1024)


class ConfigPanelTests(unittest.TestCase):
    def test_config_schema_declares_provider_storage_and_embedding_controls(self) -> None:
        self.assertEqual(config_schema.CONFIG_SCHEMA.name, "local-memory")
        self.assertEqual(config_schema.CONFIG_SCHEMA.storage, "provider")
        keys = {field.key for field in config_schema.CONFIG_SCHEMA.fields}
        for key in (
            "semantic_recall",
            "expose_operator_tools",
            "embedding_provider",
            "embedding_preset",
            "embedding_model",
            "embedding_base_url",
            "embedding_api_key_env",
            "embedding_dimensions",
            "embedding_prefetch_timeout",
            "prefetch_limit",
            "auto_capture",
            "consolidation_enabled",
            "dream_enabled",
            "auto_backup",
            "purge_on_session_delete",
        ):
            self.assertIn(key, keys)

    def test_post_setup_normalizes_preset_and_hardens_modes(self) -> None:
        provider_module = load_provider_module()
        with tempfile.TemporaryDirectory() as temp:
            home = Path(temp)
            config.save_user_config_keys(
                home / "local_memory.json",
                {
                    "semantic_recall": True,
                    "embedding_provider": "jina",
                    "embedding_model": "jina-embeddings-v3",
                },
            )
            (home / "local_memory.json").chmod(0o644)
            provider = provider_module.LocalMemoryProvider()
            provider.post_setup(
                str(home),
                {
                    "semantic_recall": True,
                    "embedding_provider": "jina",
                    "embedding_model": "jina-embeddings-v3",
                },
            )
            saved = json.loads((home / "local_memory.json").read_text())
            self.assertEqual(saved["embedding_provider"], "openai_compatible")
            self.assertEqual(saved["embedding_preset"], "jina")
            self.assertEqual(saved["embedding_base_url"], "https://api.jina.ai/v1")
            self.assertEqual(saved["embedding_api_key_env"], "JINA_API_KEY")
            self.assertEqual(
                stat.S_IMODE((home / "local_memory.json").stat().st_mode), 0o600
            )

    def test_post_setup_activates_provider_in_hermes_config(self) -> None:
        import types

        provider_module = load_provider_module()
        saved: dict = {}
        fake = types.ModuleType("hermes_cli.config")
        fake.load_config = lambda: {"memory": {"provider": "builtin"}}
        fake.save_config = lambda cfg: saved.update(cfg)
        hermes_cli = types.ModuleType("hermes_cli")
        hermes_cli.config = fake
        with tempfile.TemporaryDirectory() as temp:
            home = Path(temp)
            with mock.patch.dict(
                sys.modules,
                {"hermes_cli": hermes_cli, "hermes_cli.config": fake},
            ):
                provider_module.LocalMemoryProvider().post_setup(str(home), {})
            self.assertEqual(saved["memory"]["provider"], "local-memory")

    def test_legacy_and_declarative_config_surfaces_agree(self) -> None:
        provider_module = load_provider_module()
        provider = provider_module.LocalMemoryProvider()
        keys = {item["key"] for item in provider.get_config_schema()}
        self.assertIn("embedding_preset", keys)
        self.assertIn("embedding_provider", keys)
        self.assertIn("embedding_prefetch_timeout", keys)
        self.assertIn("expose_operator_tools", keys)
        with tempfile.TemporaryDirectory() as temp:
            home = Path(temp)
            fields = provider.read_config_fields(str(home))
            self.assertIn("embedding_preset", fields["values"])
            provider.write_config_fields(
                {
                    "semantic_recall": True,
                    "embedding_provider": "openai_compatible",
                    "embedding_preset": "ollama",
                    "embedding_model": "nomic-embed-text",
                },
                str(home),
            )
            saved = json.loads((home / "local_memory.json").read_text())
            self.assertEqual(saved["embedding_preset"], "ollama")
            self.assertEqual(saved["embedding_base_url"], "http://127.0.0.1:11434/v1")


class CompatibilityAndDoctorTests(unittest.TestCase):
    def test_declared_hermes_floor_and_docs(self) -> None:
        text = (ROOT / "plugin.yaml").read_text(encoding="utf-8")
        self.assertIn('requires_hermes: ">=0.21.6"', text)
        compatibility = (ROOT / "docs" / "COMPATIBILITY.md").read_text(
            encoding="utf-8"
        )
        self.assertIn("0.21.6", compatibility)
        self.assertIn("0.23.1", compatibility)

    def test_turn_start_tolerates_missing_newer_kwargs(self) -> None:
        provider_module = load_provider_module()
        provider = provider_module.LocalMemoryProvider()
        provider._turn_memory_written = True
        provider.on_turn_start(1, "hello")  # no previous_message/author kwargs
        self.assertFalse(provider._turn_memory_written)

    def test_doctor_reports_missing_api_key_and_dimension_mismatch(self) -> None:
        from core.doctor import _embedding_status
        from core.embeddings import EmbeddingIndex, HashEmbeddingProvider

        with tempfile.TemporaryDirectory() as temp:
            home = Path(temp)
            db_path = home / "local_memory.db"
            store = MemoryStore(db_path)
            try:
                fact = store.add_fact("dimension guard fact")
                provider = HashEmbeddingProvider(32)
                provider._model = "fixed-model"
                index = EmbeddingIndex(db_path, provider)
                index.upsert("fact", fact["id"], [1.0] + [0.0] * 31)
                index.refresh_fingerprint()
                index.close()
            finally:
                store.close()
            missing, _ = _embedding_status(
                {
                    "semantic_recall": True,
                    "embedding_provider": "openai_compatible",
                    "embedding_base_url": "https://example.test/v1",
                    "embedding_api_key_env": "MISSING_KEY_XYZ",
                },
                db_path=db_path,
            )
            self.assertEqual(missing, "missing_api_key")
            mismatch, details = _embedding_status(
                {
                    "semantic_recall": True,
                    "embedding_provider": "hash",
                    "embedding_model": "fixed-model",
                    "embedding_dimensions": 64,
                },
                db_path=db_path,
            )
            self.assertEqual(mismatch, "dimension_mismatch")
            self.assertEqual(details["stored_dimensions"], 32)


class SecurityTests(unittest.TestCase):
    def test_database_sidecars_are_private(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            store = MemoryStore(Path(temp) / "memory.db")
            try:
                store.add_fact("private fact")
                for path in (
                    store.db_path,
                    Path(f"{store.db_path}-wal"),
                    Path(f"{store.db_path}-shm"),
                ):
                    self.assertTrue(path.is_file(), path)
                    self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o600)
            finally:
                store.close()

    def test_backup_directory_and_files_are_private(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            db_path = Path(temp) / "memory.db"
            store = MemoryStore(db_path)
            store.add_fact("backup me")
            store.close()
            backup_dir = Path(temp) / "backups"
            result = backup_if_due(
                db_path, backup_dir, interval_hours=0, keep=2
            )
            self.assertEqual(result["status"], "created")
            self.assertEqual(stat.S_IMODE(backup_dir.stat().st_mode), 0o700)
            backup = Path(result["path"])
            self.assertEqual(stat.S_IMODE(backup.stat().st_mode), 0o600)
            self.assertEqual(
                stat.S_IMODE(Path(result["checksum_path"]).stat().st_mode),
                0o600,
            )

    def test_secure_delete_removes_purged_plaintext(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            db_path = Path(temp) / "memory.db"
            store = MemoryStore(db_path)
            try:
                fact = store.add_fact("SUPERSECRETPURGEVALUE")
                store.forget_fact(fact["id"], hard=True)
                store._conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            finally:
                store.close()
            self.assertNotIn(
                b"SUPERSECRETPURGEVALUE", db_path.read_bytes()
            )
            for suffix in ("-wal", "-shm"):
                sidecar = Path(f"{db_path}{suffix}")
                if sidecar.exists():
                    self.assertNotIn(
                        b"SUPERSECRETPURGEVALUE", sidecar.read_bytes()
                    )

    def test_doctor_json_never_contains_api_key_values_or_url_userinfo(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            home = Path(temp)
            secret = "doctor-test-secret"
            with fake_secret_scope({"MY_EMBED_KEY": secret}):
                config.save_user_config_keys(
                    home / "local_memory.json",
                    {
                        "semantic_recall": True,
                        "embedding_provider": "openai_compatible",
                        "embedding_preset": "custom",
                        "embedding_base_url": "https://user:pw@example.test/v1",
                        "embedding_api_key_env": "MY_EMBED_KEY",
                        "embedding_model": "m",
                    },
                )
                code, out, _ = run_cli(home, "doctor", "--json")
            self.assertEqual(code, 0)  # missing DB is a warning, not a failure
            self.assertNotIn(secret, out)
            self.assertNotIn("user:pw", out)


if __name__ == "__main__":
    unittest.main()
