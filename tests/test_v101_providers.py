"""v1.0.1 provider presets, graceful FTS5 fallback, and dimension guards."""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_prefetch import _load_provider_module

import core.cli as cli
import core.doctor as doctor
from core.config import embedding_setup_values
from core.embeddings import (
    EMBEDDING_PRESETS,
    EmbeddingTimeoutError,
    normalize_embedding_preset,
    normalize_embedding_provider,
)
from core.sessions import SessionRecall
from core.store import MemoryStore


def run_cli(home: Path, *argv: str) -> tuple[int, str, str]:
    parser = argparse.ArgumentParser(prog="hermes")
    subs = parser.add_subparsers()
    lm = subs.add_parser("local-memory")
    cli.register_cli(lm)
    args = parser.parse_args(["local-memory", *argv])
    stdout, stderr = io.StringIO(), io.StringIO()
    with mock.patch.object(cli, "_home", return_value=home):
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(
            stderr
        ):
            code = args.func(args)
    return code, stdout.getvalue(), stderr.getvalue()


MODULE = _load_provider_module()

EXPECTED_PRESETS = {
    "openrouter": (
        "https://openrouter.ai/api/v1",
        "openai/text-embedding-3-small",
        "OPENROUTER_API_KEY",
    ),
    "openai": (
        "https://api.openai.com/v1",
        "text-embedding-3-small",
        "OPENAI_API_KEY",
    ),
    "ollama": ("http://127.0.0.1:11434/v1", "nomic-embed-text", ""),
    "gemini": (
        "https://generativelanguage.googleapis.com/v1beta/openai",
        "gemini-embedding-001",
        "GEMINI_API_KEY",
    ),
    "voyage": (
        "https://api.voyageai.com/v1",
        "voyage-3.5",
        "VOYAGE_API_KEY",
    ),
    "cohere": (
        "https://api.cohere.ai/compatibility/v1",
        "embed-v4.0",
        "COHERE_API_KEY",
    ),
    "jina": ("https://api.jina.ai/v1", "jina-embeddings-v3", "JINA_API_KEY"),
    "mistral": (
        "https://api.mistral.ai/v1",
        "mistral-embed",
        "MISTRAL_API_KEY",
    ),
    "together": (
        "https://api.together.xyz/v1",
        "BAAI/bge-large-en-v1.5",
        "TOGETHER_API_KEY",
    ),
    "fireworks": (
        "https://api.fireworks.ai/inference/v1",
        "nomic-ai/nomic-embed-text-v1.5",
        "FIREWORKS_API_KEY",
    ),
}


class ProviderPresetTests(unittest.TestCase):
    def test_mainstream_presets_have_defaults(self) -> None:
        for name, (base_url, model, key_env) in EXPECTED_PRESETS.items():
            self.assertIn(name, EMBEDDING_PRESETS)
            preset = EMBEDDING_PRESETS[name]
            self.assertEqual(preset["base_url"], base_url, name)
            self.assertEqual(preset["model"], model, name)
            self.assertEqual(preset["api_key_env"], key_env, name)
            self.assertEqual(bool(preset["keyless"]), key_env == "", name)
            self.assertTrue(preset.get("label"), name)

    def test_setup_expands_presets_to_openai_compatible(self) -> None:
        for name, (base_url, model, key_env) in EXPECTED_PRESETS.items():
            updates = embedding_setup_values(
                "openai-compatible", preset=name
            )
            self.assertEqual(
                updates["embedding_provider"], "openai_compatible", name
            )
            self.assertEqual(updates["embedding_preset"], name)
            self.assertEqual(updates["embedding_base_url"], base_url)
            self.assertEqual(updates["embedding_model"], model)
            self.assertEqual(updates["embedding_api_key_env"], key_env)
            self.assertTrue(updates["semantic_recall"])

    def test_aliases_normalize(self) -> None:
        self.assertEqual(normalize_embedding_provider("cohere"), "openai_compatible")
        self.assertEqual(normalize_embedding_preset("google"), "gemini")
        self.assertEqual(normalize_embedding_preset("google-gemini"), "gemini")
        self.assertEqual(normalize_embedding_preset("together-ai"), "together")
        self.assertEqual(normalize_embedding_preset("fireworks-ai"), "fireworks")
        self.assertEqual(normalize_embedding_preset("mistral-ai"), "mistral")
        self.assertEqual(normalize_embedding_preset("cohere-ai"), "cohere")
        self.assertEqual(normalize_embedding_preset("unknown"), "")

    def test_doctor_accepts_every_preset_without_local_hf(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-v101-presets-") as tmp:
            home = Path(tmp)
            db = home / "local_memory.db"
            MemoryStore(db).close()
            for index, (name, (_url, _model, key_env)) in enumerate(
                EXPECTED_PRESETS.items()
            ):
                updates = embedding_setup_values(
                    "openai-compatible", preset=name
                )
                config = {
                    "db_path": str(db),
                    "semantic_recall": True,
                    **updates,
                }
                payload_home = home / f"home-{index}"
                payload_home.mkdir()
                env = {key_env: "placeholder-not-a-real-key"} if key_env else {}
                with mock.patch.dict(os.environ, env, clear=False):
                    report = doctor.collect_checks(
                        payload_home,
                        config,
                        db_path=db,
                        backup_dir=payload_home / "backups",
                        cache_dir=payload_home / "hf-cache",
                        check_network=False,
                    )
                checks = {check.id: check for check in report.checks}
                self.assertEqual(
                    checks["embedding:status"].status,
                    doctor.OK,
                    f"{name}: {checks['embedding:status'].message}",
                )
                self.assertNotIn("package:torch", checks, name)
                self.assertFalse(
                    [c for c in report.checks if c.status == doctor.FAIL],
                    name,
                )


class FallbackTests(unittest.TestCase):
    def _provider_with_failing_embedder(
        self, home: Path, exc: Exception
    ):
        store = MemoryStore(home / "local_memory.db")
        store.add_fact(
            "Deploy rollback uses blue-green with a verified drill",
            category="project",
        )
        sessions = SessionRecall(store.db_path, store=store)

        class FailingEmbedder:
            model = "fake-embedding-model"

            def is_available(self) -> bool:
                return True

            def embed_query(self, text, *, timeout=None):
                raise exc

        class FakeIndex:
            dimension_mismatch = False

            def scores(self, *args, **kwargs):
                return {}

            def close(self):
                pass

        provider = object.__new__(MODULE.LocalMemoryProvider)
        provider._store = store
        provider._sessions = sessions
        provider._embedder = FailingEmbedder()
        provider._embedding_index = FakeIndex()
        provider._config = dict(MODULE.DEFAULT_CONFIG)
        provider._config.update(
            {
                "semantic_recall": True,
                "embedding_provider": "openai_compatible",
                "embedding_preset": "openrouter",
                "embedding_api_key_env": "OPENROUTER_API_KEY",
                "embedding_prefetch_timeout": 0.1,
            }
        )
        provider._home = home
        provider._peer_id = "local-user"
        provider._workspace_id = "hermes"
        provider._scope_id = ""
        provider._active_scope = ""
        provider._scope_auto_resolved = False
        provider._primary = True
        provider._last_recall_count = 0
        provider._embedding_failures = 0
        provider._embedding_circuit_open_until = 0.0
        provider._embedding_last_error = ""
        provider._embedding_lock = threading.Lock()
        provider._turn_memory_written = False
        provider._llm = None
        return provider

    def test_prefetch_falls_back_to_lexical_on_endpoint_error(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-v101-fallback-") as tmp:
            home = Path(tmp)
            provider = self._provider_with_failing_embedder(
                home, ConnectionError("endpoint unreachable")
            )
            try:
                block = provider.prefetch("deploy rollback drill")
                self.assertIn("Deploy rollback uses blue-green", block)
                metrics = provider._store.recent_recall_metrics(limit=5)
                self.assertTrue(metrics)
                self.assertEqual(metrics[0]["mode"], "lexical")
                quality = provider._store.quality_report()
                self.assertEqual(quality["embedding_fallback_rate"], 1.0)
                # The failure is not surfaced as an exception; the circuit
                # breaker tracks it for later suppression.
                self.assertGreaterEqual(provider._embedding_failures, 1)
            finally:
                provider._sessions.close()
                provider._store.close()

    def test_trace_reports_timeout_fallback_reason(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-v101-trace-timeout-") as tmp:
            home = Path(tmp)
            store = MemoryStore(home / "local_memory.db")
            store.add_fact(
                "Deploy rollback uses blue-green with a verified drill",
                category="project",
            )
            store.close()
            (home / "local_memory.json").write_text(
                json.dumps(
                    {
                        "semantic_recall": True,
                        "embedding_provider": "openai_compatible",
                        "embedding_preset": "openrouter",
                        "embedding_model": "openai/text-embedding-3-small",
                        "embedding_base_url": "https://openrouter.ai/api/v1",
                        "embedding_api_key_env": "OPENROUTER_API_KEY",
                    }
                ),
                encoding="utf-8",
            )

            class TimeoutEmbedder:
                model = "fake"

                def embed_query(self, text, *, timeout=None):
                    raise EmbeddingTimeoutError("interactive deadline exceeded")

            class FakeIndex:
                def scores(self, *args, **kwargs):
                    return {}

                def close(self):
                    pass

            with mock.patch.dict(
                os.environ,
                {"OPENROUTER_API_KEY": "placeholder-not-a-real-key"},
                clear=False,
            ), mock.patch.object(
                cli, "_embedder", return_value=TimeoutEmbedder()
            ), mock.patch.object(cli, "EmbeddingIndex", return_value=FakeIndex()):
                code, out, err = run_cli(
                    home, "trace", "deploy rollback", "--all-scopes", "--json"
                )
            self.assertEqual(code, 0, err)
            data = json.loads(out)
            self.assertEqual(
                data["embedding"]["fallback_reason"], "fts_fallback_timeout"
            )
            self.assertTrue(data["fusion"]["selected_fact_ids"])

    def test_trace_and_quality_report_unset_api_key(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-v101-trace-key-") as tmp:
            home = Path(tmp)
            store = MemoryStore(home / "local_memory.db")
            store.add_fact(
                "Deploy rollback uses blue-green with a verified drill",
                category="project",
            )
            store.close()
            (home / "local_memory.json").write_text(
                json.dumps(
                    {
                        "semantic_recall": True,
                        "embedding_provider": "openai_compatible",
                        "embedding_preset": "gemini",
                        "embedding_model": "gemini-embedding-001",
                        "embedding_base_url": (
                            "https://generativelanguage.googleapis.com/"
                            "v1beta/openai"
                        ),
                        "embedding_api_key_env": "LM_TEST_UNSET_GEMINI_KEY",
                    }
                ),
                encoding="utf-8",
            )
            env_without_key = {
                key: value
                for key, value in os.environ.items()
                if key != "LM_TEST_UNSET_GEMINI_KEY"
            }
            with mock.patch.dict(os.environ, env_without_key, clear=True):
                code, out, err = run_cli(
                    home, "trace", "deploy rollback", "--all-scopes", "--json"
                )
                self.assertEqual(code, 0, err)
                trace = json.loads(out)
                self.assertEqual(
                    trace["embedding"]["fallback_reason"], "missing_api_key"
                )
                self.assertTrue(trace["fusion"]["selected_fact_ids"])

                code, out, err = run_cli(home, "quality", "--json")
                self.assertEqual(code, 0, err)
                quality = json.loads(out)
                self.assertEqual(
                    quality["embedding_status"], "missing_api_key"
                )
                self.assertEqual(
                    quality["fallback_reason"], "missing_api_key"
                )

    def test_quality_human_output_names_the_fallback(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-v101-quality-") as tmp:
            home = Path(tmp)
            store = MemoryStore(home / "local_memory.db")
            store.add_fact("A durable fact", category="project")
            store.close()
            (home / "local_memory.json").write_text(
                json.dumps(
                    {
                        "semantic_recall": True,
                        "embedding_provider": "openai_compatible",
                        "embedding_api_key_env": "LM_TEST_UNSET_KEY_2",
                    }
                ),
                encoding="utf-8",
            )
            env_without_key = {
                key: value
                for key, value in os.environ.items()
                if key != "LM_TEST_UNSET_KEY_2"
            }
            with mock.patch.dict(os.environ, env_without_key, clear=True):
                code, out, err = run_cli(home, "quality")
            self.assertEqual(code, 0, err)
            self.assertIn("fallback=missing_api_key", out)


class DimensionMismatchTests(unittest.TestCase):
    def _store_with_old_dimension(self, home: Path, model: str = "old-model"):
        store = MemoryStore(home / "local_memory.db")
        fact = store.add_fact("A durable fact", category="project")
        store._conn.execute(
            "INSERT INTO embeddings (owner_type, owner_id, model, dim, vector, "
            "norm, created_at) VALUES ('fact', ?, ?, 32, ?, 1.0, ?)",
            (str(int(fact["id"])), model, b"\x00" * 128, "2026-01-01T00:00:00+00:00"),
        )
        store._conn.execute(
            "INSERT OR REPLACE INTO meta (key, value) VALUES "
            "('embedding_index_model', ?), ('embedding_index_dimensions', '32')",
            (model,),
        )
        store._conn.commit()
        store.close()

    def test_doctor_explains_how_to_reembed(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-v101-dim-") as tmp:
            home = Path(tmp)
            self._store_with_old_dimension(home)
            config = {
                "db_path": str(home / "local_memory.db"),
                "semantic_recall": True,
                "embedding_provider": "openai_compatible",
                "embedding_preset": "openai",
                "embedding_model": "old-model",
                "embedding_dimensions": 64,
                "embedding_api_key_env": "OPENAI_API_KEY",
            }
            with mock.patch.dict(
                os.environ,
                {"OPENAI_API_KEY": "placeholder-not-a-real-key"},
                clear=False,
            ):
                report = doctor.collect_checks(
                    home,
                    config,
                    db_path=home / "local_memory.db",
                    backup_dir=home / "backups",
                    cache_dir=home / "hf-cache",
                    check_network=False,
                )
            checks = {check.id: check for check in report.checks}
            status = checks["embedding:status"]
            self.assertEqual(status.status, doctor.FAIL)
            message = status.message.lower()
            self.assertIn("reindex --force", message)
            self.assertIn("preserved", message)
            self.assertEqual(status.details["embedding_status"], "dimension_mismatch")

    def test_trace_reports_dimension_mismatch_fallback(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-v101-dim-trace-") as tmp:
            home = Path(tmp)
            self._store_with_old_dimension(home)
            (home / "local_memory.json").write_text(
                json.dumps(
                    {
                        "semantic_recall": True,
                        "embedding_provider": "openai_compatible",
                        "embedding_preset": "openai",
                        "embedding_model": "old-model",
                        "embedding_dimensions": 64,
                        "embedding_api_key_env": "OPENAI_API_KEY",
                    }
                ),
                encoding="utf-8",
            )
            with mock.patch.dict(
                os.environ,
                {"OPENAI_API_KEY": "placeholder-not-a-real-key"},
                clear=False,
            ), mock.patch.object(cli, "_embedder", return_value=None):
                code, out, err = run_cli(
                    home, "trace", "durable fact", "--all-scopes", "--json"
                )
            self.assertEqual(code, 0, err)
            trace = json.loads(out)
            self.assertEqual(trace["embedding"]["status"], "dimension_mismatch")
            self.assertEqual(
                trace["embedding"]["fallback_reason"], "dimension_mismatch"
            )


if __name__ == "__main__":
    unittest.main()
