"""Local embedding profile, prompt, dtype, MRL, and cleanup tests."""

from __future__ import annotations

import argparse
import math
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import core.doctor as doctor  # noqa: E402
from core import cli  # noqa: E402
from core.config import embedding_setup_values  # noqa: E402
from core.embeddings import (  # noqa: E402
    EmbeddingConfig,
    EmbeddingIndex,
    HashEmbeddingProvider,
    LocalHFEmbeddingProvider,
    format_local_embedding_text,
    local_embedding_prompt_plan,
    resolve_local_embedding_profile,
)
from core.store import MemoryStore  # noqa: E402


class LocalEmbeddingProfileTests(unittest.TestCase):
    def test_tested_profiles_are_resolved_with_native_defaults(self) -> None:
        expected = {
            "Qwen/Qwen3-Embedding-0.6B": (1024, "query", "", ""),
            "BAAI/bge-small-en-v1.5": (384, "", "", ""),
            "BAAI/bge-base-en-v1.5": (768, "", "", ""),
            "BAAI/bge-m3": (1024, "", "", ""),
            "google/embeddinggemma-300m": (
                768,
                "query",
                "document",
                "task: search result | query: ",
            ),
            "Snowflake/snowflake-arctic-embed-l-v2.0": (
                1024,
                "query",
                "",
                "",
            ),
            "nomic-ai/nomic-embed-text-v1.5": (
                768,
                "",
                "",
                "search_query: ",
            ),
            "nomic-ai/nomic-embed-text-v2-moe": (
                768,
                "query",
                "passage",
                "search_query: ",
            ),
            "intfloat/multilingual-e5-small": (
                384,
                "",
                "",
                "query: ",
            ),
        }
        for model, values in expected.items():
            with self.subTest(model=model):
                profile = resolve_local_embedding_profile(model)
                self.assertEqual(profile.model_id, model)
                self.assertEqual(profile.dimensions, values[0])
                self.assertEqual(profile.query_prompt, values[1])
                self.assertEqual(profile.document_prompt, values[2])
                self.assertEqual(profile.query_prefix, values[3])

    def test_generic_fallback_has_no_prompts_or_prefixes(self) -> None:
        profile = resolve_local_embedding_profile("example/unknown-embedding")
        self.assertEqual(profile.model_id, "")
        self.assertEqual(profile.dimensions, 0)
        self.assertEqual(profile.query_prompt, "")
        self.assertEqual(profile.document_prompt, "")
        self.assertEqual(profile.query_prefix, "")
        self.assertEqual(profile.document_prefix, "")

    def test_prompt_plans_for_tested_profiles(self) -> None:
        qwen = resolve_local_embedding_profile("Qwen/Qwen3-Embedding-0.6B")
        self.assertEqual(
            local_embedding_prompt_plan(qwen, query=True).prompt_name,
            "query",
        )
        self.assertEqual(
            local_embedding_prompt_plan(qwen, query=False).prompt_name,
            "",
        )

        arctic = resolve_local_embedding_profile(
            "Snowflake/snowflake-arctic-embed-l-v2.0"
        )
        self.assertEqual(
            local_embedding_prompt_plan(arctic, query=True).prompt_name,
            "query",
        )

        nomic_v1 = resolve_local_embedding_profile(
            "nomic-ai/nomic-embed-text-v1.5"
        )
        self.assertEqual(
            format_local_embedding_text(nomic_v1, "hello", query=True),
            "search_query: hello",
        )
        self.assertEqual(
            format_local_embedding_text(nomic_v1, "hello", query=False),
            "search_document: hello",
        )

        nomic_v2 = resolve_local_embedding_profile(
            "nomic-ai/nomic-embed-text-v2-moe"
        )
        self.assertEqual(
            local_embedding_prompt_plan(nomic_v2, query=True).prompt_name,
            "query",
        )
        self.assertEqual(
            local_embedding_prompt_plan(nomic_v2, query=False).prompt_name,
            "passage",
        )

        gemma = resolve_local_embedding_profile(
            "google/embeddinggemma-300m"
        )
        self.assertEqual(
            local_embedding_prompt_plan(gemma, query=True).prompt_name,
            "query",
        )
        self.assertEqual(
            local_embedding_prompt_plan(gemma, query=False).prompt_name,
            "document",
        )
        self.assertEqual(
            local_embedding_prompt_plan(
                gemma, query=True
            ).fallback_prefix,
            "task: search result | query: ",
        )
        self.assertTrue(gemma.supports_mrl)
        self.assertFalse(gemma.float16_safe)

        e5 = resolve_local_embedding_profile(
            "intfloat/multilingual-e5-small"
        )
        self.assertEqual(
            format_local_embedding_text(e5, "hello", query=True),
            "query: hello",
        )
        self.assertEqual(
            format_local_embedding_text(e5, "hello", query=False),
            "passage: hello",
        )

        bge = resolve_local_embedding_profile("BAAI/bge-small-en-v1.5")
        self.assertEqual(
            format_local_embedding_text(bge, "hello", query=True), "hello"
        )
        self.assertEqual(
            format_local_embedding_text(bge, "hello", query=False), "hello"
        )
        generic = resolve_local_embedding_profile("example/unknown")
        self.assertEqual(
            format_local_embedding_text(generic, "hello", query=True), "hello"
        )

    def test_provider_applies_manual_prefixes_and_prompt_names(self) -> None:
        class CaptureModel:
            max_seq_length = 8192

            def __init__(self) -> None:
                self.calls = []

            def encode(self, texts, **kwargs):
                self.calls.append((list(texts), dict(kwargs)))
                return [[1.0, 0.0] for _ in texts]

        nomic = LocalHFEmbeddingProvider(
            EmbeddingConfig(
                enabled=True,
                provider="huggingface",
                model="nomic-ai/nomic-embed-text-v1.5",
                dimensions=768,
                local_device="cpu",
                local_dtype="auto",
            )
        )
        nomic_model = CaptureModel()
        nomic._model = nomic_model
        nomic.embed(["document"])
        self.assertEqual(
            nomic_model.calls[-1][0], ["search_document: document"]
        )
        nomic._encode(["query"], query=True)
        self.assertEqual(
            nomic_model.calls[-1][0], ["search_query: query"]
        )

        nomic_v2 = LocalHFEmbeddingProvider(
            EmbeddingConfig(
                enabled=True,
                provider="huggingface",
                model="nomic-ai/nomic-embed-text-v2-moe",
                dimensions=768,
                local_device="cpu",
                local_dtype="auto",
            )
        )
        v2_model = CaptureModel()
        nomic_v2._model = v2_model
        nomic_v2._encode(["query"], query=True)
        self.assertEqual(v2_model.calls[-1][1]["prompt_name"], "query")
        nomic_v2._encode(["document"], query=False)
        self.assertEqual(v2_model.calls[-1][1]["prompt_name"], "passage")

        qwen = LocalHFEmbeddingProvider(
            EmbeddingConfig(
                enabled=True,
                provider="huggingface",
                model="Qwen/Qwen3-Embedding-0.6B",
                dimensions=1024,
                local_device="cpu",
                local_dtype="auto",
            )
        )
        qwen_model = CaptureModel()
        qwen._model = qwen_model
        qwen._encode(["query"], query=True)
        self.assertEqual(qwen_model.calls[-1][1]["prompt_name"], "query")

    def test_legacy_query_prompt_override_is_supported(self) -> None:
        bge = resolve_local_embedding_profile("BAAI/bge-base-en-v1.5")
        plan = local_embedding_prompt_plan(
            bge,
            query=True,
            query_prompt_override="Represent this sentence for retrieval: ",
        )
        self.assertEqual(plan.prompt_name, "")
        self.assertEqual(
            plan.prefix, "Represent this sentence for retrieval: "
        )

    def test_cpu_auto_dtype_is_float32(self) -> None:
        provider = LocalHFEmbeddingProvider(
            EmbeddingConfig(
                enabled=True,
                provider="huggingface",
                model="BAAI/bge-small-en-v1.5",
                dimensions=384,
                local_device="cpu",
                local_dtype="auto",
            )
        )
        self.assertEqual(provider._resolve_dtype("cpu"), "float32")
        self.assertEqual(provider._resolve_dtype("mps"), "float16")

        explicit = LocalHFEmbeddingProvider(
            EmbeddingConfig(
                enabled=True,
                provider="huggingface",
                model="BAAI/bge-small-en-v1.5",
                dimensions=384,
                local_device="cpu",
                local_dtype="float16",
            )
        )
        self.assertEqual(explicit._resolve_dtype("cpu"), "float16")

        gemma = LocalHFEmbeddingProvider(
            EmbeddingConfig(
                enabled=True,
                provider="huggingface",
                model="google/embeddinggemma-300m",
                dimensions=768,
                local_device="mps",
                local_dtype="auto",
            )
        )
        self.assertEqual(gemma._resolve_dtype("mps"), "bfloat16")
        self.assertEqual(gemma._resolve_dtype("cpu"), "float32")

    def test_mrl_truncation_and_normalization(self) -> None:
        class FakeModel:
            max_seq_length = 768

            def encode(self, texts, **kwargs):
                return [[0.25] * 768 for _ in texts]

        provider = LocalHFEmbeddingProvider(
            EmbeddingConfig(
                enabled=True,
                provider="huggingface",
                model="nomic-ai/nomic-embed-text-v1.5",
                dimensions=512,
                local_device="cpu",
                local_dtype="auto",
            )
        )
        provider._model = FakeModel()
        provider._native_dimensions = 768
        provider._dimensions = 512
        vectors = provider.embed(["a memory"])
        self.assertEqual(len(vectors), 1)
        self.assertEqual(len(vectors[0]), 512)
        self.assertAlmostEqual(
            math.sqrt(sum(value * value for value in vectors[0])),
            1.0,
            places=5,
        )

    def test_embeddinggemma_mrl_truncation(self) -> None:
        class FakeModel:
            max_seq_length = 2048

            def encode(self, texts, **kwargs):
                return [[0.5] * 768 for _ in texts]

        provider = LocalHFEmbeddingProvider(
            EmbeddingConfig(
                enabled=True,
                provider="huggingface",
                model="google/embeddinggemma-300m",
                dimensions=512,
                local_device="mps",
                local_dtype="bfloat16",
            )
        )
        provider._model = FakeModel()
        provider._native_dimensions = 768
        provider._dimensions = 512
        vectors = provider.embed(["a memory"])
        self.assertEqual(len(vectors[0]), 512)
        self.assertAlmostEqual(
            math.sqrt(sum(value * value for value in vectors[0])),
            1.0,
            places=5,
        )

    def test_setup_uses_profile_dimensions_and_new_flags(self) -> None:
        updates = embedding_setup_values(
            "huggingface",
            model="BAAI/bge-small-en-v1.5",
            dtype="float32",
            trust_remote_code=True,
        )
        self.assertEqual(updates["embedding_model"], "BAAI/bge-small-en-v1.5")
        self.assertEqual(updates["embedding_dimensions"], 384)
        self.assertEqual(updates["embedding_max_seq_length"], 512)
        self.assertEqual(updates["embedding_dtype"], "float32")
        self.assertTrue(updates["embedding_trust_remote_code"])

        gemma = embedding_setup_values(
            "huggingface", model="google/embeddinggemma-300m"
        )
        self.assertEqual(gemma["embedding_dimensions"], 768)
        self.assertEqual(gemma["embedding_max_seq_length"], 2048)

        qwen = embedding_setup_values("qwen3")
        self.assertEqual(qwen["embedding_model"], "Qwen/Qwen3-Embedding-0.6B")
        self.assertEqual(qwen["embedding_dimensions"], 1024)

        generic = embedding_setup_values(
            "huggingface", model="example/unknown-embedding"
        )
        self.assertEqual(generic["embedding_dimensions"], 0)


class EmbeddingCleanupTests(unittest.TestCase):
    def test_stale_model_vectors_can_be_cleared(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-embed-clean-") as tmp:
            store = MemoryStore(Path(tmp) / "memory.db")
            index = EmbeddingIndex(store.db_path, HashEmbeddingProvider(8))
            try:
                index.upsert("fact", 1, [1.0, 0.0])
                index.upsert("fact", 2, [0.0, 1.0], model="old-model")
                self.assertEqual(index.clear_other_models(), 1)
                self.assertEqual(index.count(), 1)
                with index._lock:
                    models = {
                        str(row["model"])
                        for row in index._conn.execute(
                            "SELECT model FROM embeddings"
                        ).fetchall()
                    }
                self.assertEqual(models, {index.model})

                index.upsert("fact", 3, [0.0, 1.0], model="old-model")
                self.assertEqual(index.clear_all_models(), 2)
                self.assertEqual(index.count(), 0)
                self.assertFalse(index.dimension_mismatch)
            finally:
                index.close()
                store.close()


    def test_reindex_cli_exposes_all_models_cleanup(self) -> None:
        parser = argparse.ArgumentParser(prog="hermes")
        subs = parser.add_subparsers()
        local = subs.add_parser("local-memory")
        cli.register_cli(local)
        args = parser.parse_args(
            ["local-memory", "reindex", "--force", "--all-models"]
        )
        self.assertTrue(args.force)
        self.assertTrue(args.all_models)


class DoctorLocalEmbeddingTests(unittest.TestCase):
    def test_incomplete_cache_is_flagged(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-doctor-cache-") as tmp:
            cache = Path(tmp)
            snapshot = (
                cache
                / "models--BAAI--bge-small-en-v1.5"
                / "snapshots"
                / "abc"
            )
            snapshot.mkdir(parents=True)
            (snapshot / "config.json").write_text("{}", encoding="utf-8")
            (snapshot / "model.safetensors.incomplete").write_bytes(b"partial")
            checks = doctor._embedding_detail_checks(
                {
                    "semantic_recall": True,
                    "embedding_provider": "huggingface",
                    "embedding_model": "BAAI/bge-small-en-v1.5",
                    "embedding_local_files_only": True,
                },
                cache_dir=cache,
                check_network=False,
            )
            cache_check = next(
                check for check in checks if check.id == "embedding:model-cache"
            )
            self.assertEqual(cache_check.status, doctor.FAIL)
            self.assertGreaterEqual(
                cache_check.details["model_incomplete_files"], 1
            )

    def test_complete_cache_and_recommended_versions(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-doctor-cache-ok-") as tmp:
            cache = Path(tmp)
            snapshot = (
                cache
                / "models--BAAI--bge-small-en-v1.5"
                / "snapshots"
                / "abc"
            )
            snapshot.mkdir(parents=True)
            (snapshot / "config.json").write_text("{}", encoding="utf-8")
            (snapshot / "model.safetensors").write_bytes(b"weights")
            checks = doctor._embedding_detail_checks(
                {
                    "semantic_recall": True,
                    "embedding_provider": "huggingface",
                    "embedding_model": "BAAI/bge-small-en-v1.5",
                    "embedding_local_files_only": True,
                },
                cache_dir=cache,
                check_network=False,
            )
            cache_check = next(
                check for check in checks if check.id == "embedding:model-cache"
            )
            self.assertEqual(cache_check.status, doctor.OK)
            self.assertTrue(cache_check.details["model_weights_complete"])

        with mock.patch.object(
            doctor, "_package_available", return_value=True
        ), mock.patch.object(doctor, "_package_version", return_value="4.40.0"):
            version_check = doctor._check_package(
                "transformers",
                pip_name="transformers",
                label="Transformers",
                minimum=doctor.MIN_TRANSFORMERS,
                category="Embedding Provider",
            )
        self.assertEqual(version_check.status, doctor.WARN)
        self.assertIn("below", version_check.message)

    def test_cpu_float16_is_flagged(self) -> None:
        checks = doctor._embedding_detail_checks(
            {
                "semantic_recall": True,
                "embedding_provider": "huggingface",
                "embedding_model": "BAAI/bge-small-en-v1.5",
                "embedding_device": "cpu",
                "embedding_dtype": "float16",
                "embedding_local_files_only": True,
            },
            check_network=False,
        )
        dtype_check = next(
            check for check in checks if check.id == "embedding:dtype"
        )
        self.assertEqual(dtype_check.status, doctor.FAIL)

    def test_cpu_auto_dtype_is_ok(self) -> None:
        checks = doctor._embedding_detail_checks(
            {
                "semantic_recall": True,
                "embedding_provider": "huggingface",
                "embedding_model": "BAAI/bge-small-en-v1.5",
                "embedding_device": "cpu",
                "embedding_dtype": "auto",
                "embedding_local_files_only": True,
            },
            check_network=False,
        )
        dtype_check = next(
            check for check in checks if check.id == "embedding:dtype"
        )
        self.assertEqual(dtype_check.status, doctor.OK)
        self.assertEqual(dtype_check.details["effective_dtype"], "float32")


if __name__ == "__main__":
    unittest.main()
