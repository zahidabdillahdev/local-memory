"""BYOK OpenAI-compatible embeddings, presets, and dimension guard (v1.17.1)."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest import mock

TESTS_DIR = Path(__file__).resolve().parent
if str(TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(TESTS_DIR))

from secret_scope_helpers import fake_secret_scope  # noqa: E402

from core.embeddings import (  # noqa: E402
    EMBEDDING_PRESETS,
    EmbeddingConfig,
    EmbeddingIndex,
    EmbeddingUnavailable,
    HashEmbeddingProvider,
    OpenAIEmbeddingProvider,
    build_embedder,
    resolve_secret_value,
)  # noqa: E402
from core.store import MemoryStore  # noqa: E402


class _Response:
    def __init__(self, payload: dict | str, status: int = 200) -> None:
        self._body = (
            payload if isinstance(payload, str) else json.dumps(payload)
        ).encode("utf-8")
        self.status = status

    def read(self) -> bytes:
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


class BYOKEmbeddingTests(unittest.TestCase):
    def test_presets_have_expected_defaults(self) -> None:
        for name in (
            "openrouter",
            "modelark",
            "openai",
            "jina",
            "voyage",
            "gemini",
            "ollama",
            "lmstudio",
            "custom",
        ):
            self.assertIn(name, EMBEDDING_PRESETS)
        self.assertEqual(
            EMBEDDING_PRESETS["modelark"]["base_url"],
            "https://ark.ap-southeast.bytepluses.com/api/v3",
        )
        self.assertEqual(EMBEDDING_PRESETS["modelark"]["api_key_env"], "ARK_API_KEY")
        self.assertTrue(EMBEDDING_PRESETS["ollama"]["keyless"])
        self.assertTrue(EMBEDDING_PRESETS["lmstudio"]["keyless"])

    def test_preset_normalizes_provider_and_base_url(self) -> None:
        config = EmbeddingConfig.from_config(
            {
                "semantic_recall": True,
                "embedding_provider": "jina",
                "embedding_model": "jina-embeddings-v3",
            }
        )
        self.assertTrue(config.enabled)
        self.assertEqual(config.provider, "openai_compatible")
        self.assertEqual(config.preset, "jina")
        self.assertEqual(config.base_url, "https://api.jina.ai/v1")
        self.assertEqual(config.api_key_env, "JINA_API_KEY")
        self.assertTrue(config.require_key)

    def test_explicit_values_override_preset(self) -> None:
        config = EmbeddingConfig.from_config(
            {
                "semantic_recall": True,
                "embedding_provider": "openai_compatible",
                "embedding_preset": "openai",
                "embedding_base_url": "https://example.test/v1",
                "embedding_api_key_env": "MY_TEST_KEY",
                "embedding_model": "my-model",
                "embedding_dimensions": 0,
            }
        )
        self.assertEqual(config.base_url, "https://example.test/v1")
        self.assertEqual(config.api_key_env, "MY_TEST_KEY")
        self.assertEqual(config.model, "my-model")
        self.assertEqual(config.dimensions, 0)

    def test_openai_compatible_request_includes_dimensions_only_when_set(self) -> None:
        payload = {"data": [{"index": 0, "embedding": [0.1, 0.2, 0.3]}]}
        for dimensions, expected in ((0, False), (3, True)):
            config = EmbeddingConfig(
                enabled=True,
                provider="openai_compatible",
                preset="openai",
                model="test-model",
                dimensions=dimensions,
                base_url="https://example.test/v1",
                api_key_env="TEST_BYOK_KEY",
            )
            with fake_secret_scope({"TEST_BYOK_KEY": "secret-value"}):
                provider = OpenAIEmbeddingProvider(config)
                with mock.patch(
                    "core.embeddings._open_embedding_request",
                    return_value=_Response(payload),
                ) as mocked:
                    vectors = provider.embed(["hello"], timeout=5.0)
            body = json.loads(mocked.call_args.args[0].data.decode("utf-8"))
            self.assertEqual(len(vectors), 1)
            self.assertEqual(len(vectors[0]), 3)
            self.assertEqual("dimensions" in body, expected)
            self.assertEqual(mocked.call_args.kwargs["timeout"], 5.0)

    def test_ollama_and_lmstudio_are_keyless(self) -> None:
        for preset in ("ollama", "lmstudio"):
            config = EmbeddingConfig.from_config(
                {
                    "semantic_recall": True,
                    "embedding_provider": preset,
                }
            )
            provider = OpenAIEmbeddingProvider(config)
            self.assertTrue(provider.is_available())
            self.assertFalse(config.require_key)

    def test_secret_scope_is_the_only_credential_route(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            home = Path(temp)
            (home / ".env").write_text(
                "export MY_EMBED_KEY='from-dotenv'\nOTHER=value\n",
                encoding="utf-8",
            )
            # Neither a profile dotenv file nor a bare process env value may
            # become an API key; only the Hermes secret scope is authoritative.
            with mock.patch.dict(
                os.environ, {"MY_EMBED_KEY": "from-env"}, clear=False
            ), mock.patch(
                "core.embeddings._hermes_get_secret", return_value=""
            ) as lookup:
                self.assertEqual(
                    resolve_secret_value("MY_EMBED_KEY", str(home)), ""
                )
                lookup.assert_called_once_with("MY_EMBED_KEY")
            with fake_secret_scope({"MY_EMBED_KEY": "from-scope"}):
                self.assertEqual(
                    resolve_secret_value("MY_EMBED_KEY", str(home)),
                    "from-scope",
                )

    def test_secret_scope_can_be_injected_without_hermes(self) -> None:
        self.assertEqual(
            resolve_secret_value(
                "MY_EMBED_KEY", secret_scope={"MY_EMBED_KEY": " mapping "}
            ),
            "mapping",
        )

        class Scope:
            def get_secret(self, name: str, default: str = "") -> str:
                return "object" if name == "MY_EMBED_KEY" else default

        self.assertEqual(
            resolve_secret_value("MY_EMBED_KEY", secret_scope=Scope()),
            "object",
        )

    def test_http_error_is_classified_without_leaking_key_or_userinfo(self) -> None:
        secret = "unit-test-secret-123"
        body = json.dumps(
            {"error": {"message": f"bad key {secret} for https://user:pw@example.test/v1"}}
        ).encode("utf-8")
        config = EmbeddingConfig(
            enabled=True,
            provider="openai_compatible",
            model="m",
            dimensions=0,
            base_url="https://example.test/v1",
            api_key_env="TEST_BYOK_KEY",
        )
        error = urllib.error.HTTPError(
            "https://example.test/v1/embeddings", 401, "Unauthorized", {}, None
        )
        error.read = lambda: body  # type: ignore[method-assign]
        with fake_secret_scope({"TEST_BYOK_KEY": secret}):
            provider = OpenAIEmbeddingProvider(config)
            with mock.patch(
                "core.embeddings._open_embedding_request", side_effect=error
            ):
                with self.assertRaises(EmbeddingUnavailable) as raised:
                    provider.embed(["hello"])
        message = str(raised.exception)
        self.assertIn("HTTP 401", message)
        self.assertIn("endpoint_error", provider.last_error_kind)
        self.assertNotIn(secret, message)
        self.assertNotIn("user:pw", message)

    def test_timeout_is_an_endpoint_error_and_returns_unavailable(self) -> None:
        with fake_secret_scope({"TEST_BYOK_KEY": "x"}):
            provider = OpenAIEmbeddingProvider(
                EmbeddingConfig(
                    enabled=True,
                    provider="openai_compatible",
                    model="m",
                    base_url="https://example.test/v1",
                    api_key_env="TEST_BYOK_KEY",
                )
            )
            with mock.patch(
                "core.embeddings._open_embedding_request",
                side_effect=TimeoutError("timed out"),
            ):
                with self.assertRaises(EmbeddingUnavailable):
                    provider.embed(["hello"], timeout=0.1)
        self.assertEqual(provider.last_error_kind, "endpoint_error")

    def test_upgrade_adopts_fingerprint_when_existing_vectors_match(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            db_path = Path(temp) / "memory.db"
            store = MemoryStore(db_path)
            try:
                fact = store.add_fact("Existing Qwen3 vector from v1.17.0")
                provider = HashEmbeddingProvider(1024)
                provider._model = "Qwen/Qwen3-Embedding-0.6B"
                index = EmbeddingIndex(db_path, provider)
                index.upsert("fact", fact["id"], [1.0] + [0.0] * 1023)
                index.close()
                # Simulate an existing v1.17.0 database: vectors exist, but the
                # v1.17.1 fingerprint keys were never written.
                store._conn.execute(
                    "DELETE FROM meta WHERE key LIKE 'embedding_index_%'"
                )
                store._conn.commit()
                reopened = EmbeddingIndex(db_path, provider)
                try:
                    self.assertFalse(reopened.dimension_mismatch)
                    self.assertEqual(
                        reopened._get_meta("embedding_index_model"),
                        "Qwen/Qwen3-Embedding-0.6B",
                    )
                    self.assertEqual(
                        reopened._get_meta("embedding_index_dimensions"), "1024"
                    )
                    self.assertEqual(
                        len(reopened.scores([1.0] + [0.0] * 1023, "fact")), 1
                    )
                finally:
                    reopened.close()
            finally:
                store.close()

    def test_dimension_mismatch_disables_vectors_and_reindex_updates_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            store = MemoryStore(Path(temp) / "memory.db")
            try:
                fact = store.add_fact("A durable fact for embedding", category="general")
                first_provider = HashEmbeddingProvider(32)
                first_provider._model = "fixed-model"
                first = EmbeddingIndex(store.db_path, first_provider)
                first.upsert("fact", fact["id"], [1.0] + [0.0] * 31)
                first.refresh_fingerprint()
                first.close()

                second_provider = HashEmbeddingProvider(64)
                second_provider._model = "fixed-model"
                mismatch = EmbeddingIndex(store.db_path, second_provider)
                try:
                    self.assertTrue(mismatch.dimension_mismatch)
                    self.assertEqual(mismatch.scores([1.0] + [0.0] * 31, "fact"), {})
                    self.assertEqual(mismatch.vectors("fact"), {})
                    mismatch.clear()
                    mismatch.refresh_fingerprint()
                    self.assertFalse(mismatch.dimension_mismatch)
                    self.assertEqual(mismatch.dimensions, 64)
                finally:
                    mismatch.close()

                final_provider = HashEmbeddingProvider(64)
                final_provider._model = "fixed-model"
                final = EmbeddingIndex(store.db_path, final_provider)
                try:
                    self.assertFalse(final.dimension_mismatch)
                    self.assertEqual(final._get_meta("embedding_index_dimensions"), "64")
                    self.assertEqual(final._get_meta("embedding_index_model"), "fixed-model")
                finally:
                    final.close()
            finally:
                store.close()

    def test_build_embedder_accepts_preset_provider(self) -> None:
        with fake_secret_scope({"JINA_API_KEY": "test-key"}):
            embedder = build_embedder(
                {
                    "semantic_recall": True,
                    "embedding_provider": "jina",
                    "embedding_model": "jina-embeddings-v3",
                    "embedding_dimensions": 0,
                }
            )
        self.assertIsNotNone(embedder)
        assert embedder is not None
        self.assertEqual(embedder.provider_name, "jina")
        self.assertEqual(embedder.model, "jina-embeddings-v3")


if __name__ == "__main__":
    unittest.main()
