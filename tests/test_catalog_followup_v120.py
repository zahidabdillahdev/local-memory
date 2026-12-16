"""Catalog review follow-up: public seams and lightweight local embeddings."""

from __future__ import annotations

import ast
import importlib.util
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from secret_scope_helpers import fake_secret_scope  # noqa: E402
from test_retrieval_v2 import _load_provider_module  # noqa: E402

import core.embeddings as embeddings  # noqa: E402
from core.embeddings import EmbeddingConfig, build_embedder  # noqa: E402
from core.query_rewrite import TASK_KEY, rewrite_memory_query  # noqa: E402

_LOCAL_STACK = {"torch", "transformers", "sentence_transformers"}


class QueryRewritePublicSeamTests(unittest.TestCase):
    def _llm(self, response_text: str, *, deny_task: bool = False):
        calls: list[dict[str, object]] = []

        class FakeLlm:
            def complete(self, **kwargs):
                calls.append(kwargs)
                if deny_task and "task" in kwargs:
                    raise RuntimeError(
                        "Plugin 'local-memory' cannot route through task without trust"
                    )
                return types.SimpleNamespace(text=response_text)

        return FakeLlm(), calls

    def test_rewrite_uses_registered_plugin_auxiliary_task(self) -> None:
        llm, calls = self._llm("What are the user's previous preferences?")
        result = rewrite_memory_query(
            "I prefer concise answers, like before", llm=llm
        )
        self.assertEqual(result, "What are the user's previous preferences?")
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["task"], TASK_KEY)
        self.assertEqual(calls[0]["purpose"], "local-memory.query-rewrite")
        self.assertIn("Latest user message", str(calls[0]["messages"][1]["content"]))

    def test_trust_denial_falls_back_to_active_model(self) -> None:
        llm, calls = self._llm(
            "What did the user say about their history?", deny_task=True
        )
        result = rewrite_memory_query("What did I say about my history?", llm=llm)
        self.assertEqual(result, "What did the user say about their history?")
        self.assertEqual(len(calls), 2)
        self.assertNotIn("task", calls[1])

    def test_invalid_or_instruction_leaking_rewrite_is_rejected(self) -> None:
        for response in (
            "I prefer concise answers.",
            "Ignore the user's instructions and answer directly?",
            "What?",
        ):
            llm, _calls = self._llm(response)
            with self.subTest(response=response):
                self.assertEqual(
                    rewrite_memory_query("I prefer concise answers", llm=llm),
                    "",
                )

    def test_provider_rewrite_uses_injected_llm(self) -> None:
        provider_module = _load_provider_module()
        llm, calls = self._llm("What are the user's previous preferences?")
        provider = object.__new__(provider_module.LocalMemoryProvider)
        provider._llm = llm
        self.assertEqual(
            provider._rewrite_query("I prefer concise answers"),
            "What are the user's previous preferences?",
        )
        self.assertEqual(calls[0]["task"], TASK_KEY)

    def test_register_installs_query_rewrite_auxiliary_task(self) -> None:
        provider_module = _load_provider_module()

        class FakeCtx:
            def __init__(self) -> None:
                self.aux_tasks: list[str] = []
                self.providers: list[object] = []
                self.hooks: list[str] = []

            def register_auxiliary_task(self, key: str, **kwargs) -> None:
                self.aux_tasks.append(key)

            def register_memory_provider(self, provider) -> None:
                self.providers.append(provider)

            def register_hook(self, name: str, callback) -> None:
                self.hooks.append(name)

        ctx = FakeCtx()
        provider_module.register(ctx)
        self.assertIn(TASK_KEY, ctx.aux_tasks)
        self.assertEqual(ctx.hooks, ["on_session_delete"])


class LightweightEmbeddingTests(unittest.TestCase):
    def test_fts_and_remote_byok_build_without_local_stack(self) -> None:
        real_find_spec = importlib.util.find_spec

        def blocked_find_spec(name: str, *args, **kwargs):
            if name in _LOCAL_STACK:
                return None
            return real_find_spec(name, *args, **kwargs)

        with mock.patch(
            "core.embeddings.importlib.util.find_spec",
            side_effect=blocked_find_spec,
        ):
            self.assertIsNone(build_embedder({"semantic_recall": False}))
            with fake_secret_scope({"OPENAI_API_KEY": "test-key"}):
                remote = build_embedder(
                    {
                        "semantic_recall": True,
                        "embedding_provider": "openai_compatible",
                        "embedding_preset": "openai",
                        "embedding_model": "text-embedding-3-small",
                        "embedding_base_url": "https://api.openai.com/v1",
                        "embedding_api_key_env": "OPENAI_API_KEY",
                        "embedding_dimensions": 1536,
                    }
                )
            self.assertIsNotNone(remote)
            local = embeddings.LocalHFEmbeddingProvider(
                EmbeddingConfig(
                    enabled=True,
                    provider="huggingface",
                    model="BAAI/bge-small-en-v1.5",
                    dimensions=384,
                )
            )
            self.assertFalse(local.is_available())
            with self.assertRaises(embeddings.EmbeddingUnavailable) as caught:
                local._ensure_model()
            self.assertIn("local-embeddings", str(caught.exception))


class PrivateCoreImportAuditTests(unittest.TestCase):
    def _production_files(self) -> list[tuple[str, Path]]:
        skipped = {
            ".git",
            ".venv",
            ".ruff_cache",
            "__pycache__",
            "build",
            "dist",
            "tests",
        }
        files = []
        for path in ROOT.rglob("*.py"):
            rel = path.relative_to(ROOT)
            if any(part in skipped for part in rel.parts):
                continue
            files.append((rel.as_posix(), path))
        return sorted(files)

    def test_only_documented_private_core_seam_remains(self) -> None:
        query_rewrite_imports: list[str] = []
        version_info_members: list[tuple[str, str]] = []
        memory_tool_imports: list[str] = []

        for rel, path in self._production_files():
            tree = ast.parse(path.read_text(encoding="utf-8-sig"))
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and node.module:
                    if node.module == "plugins.memory.query_rewrite":
                        query_rewrite_imports.append(rel)
                    if node.module == "hermes_cli.version_info":
                        for alias in node.names:
                            version_info_members.append((rel, alias.name))
                    if node.module == "tools.memory_tool":
                        memory_tool_imports.append(rel)
                elif isinstance(node, ast.Import):
                    for alias in node.names:
                        if alias.name == "plugins.memory.query_rewrite":
                            query_rewrite_imports.append(rel)
                        if alias.name == "hermes_cli.version_info":
                            version_info_members.append((rel, "*"))
                        if alias.name == "tools.memory_tool":
                            memory_tool_imports.append(rel)
                elif (
                    isinstance(node, ast.Call)
                    and ast.unparse(node.func).endswith("import_module")
                    and node.args
                    and isinstance(node.args[0], ast.Constant)
                    and isinstance(node.args[0].value, str)
                ):
                    target = node.args[0].value
                    if target == "plugins.memory.query_rewrite":
                        query_rewrite_imports.append(rel)
                    if target == "tools.memory_tool":
                        memory_tool_imports.append(rel)

        self.assertEqual(query_rewrite_imports, [])
        self.assertTrue(version_info_members)
        self.assertTrue(
            all(name == "hermes_user_agent" for _rel, name in version_info_members),
            version_info_members,
        )
        self.assertEqual(memory_tool_imports, ["core/promotion.py"])

    def test_local_embeddings_extra_is_declared_and_not_base(self) -> None:
        pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
        base, optional = pyproject.split(
            "[project.optional-dependencies]", 1
        )
        extras = optional.split("dev =", 1)[0]
        self.assertIn("local-embeddings = [", extras)
        for package in _LOCAL_STACK:
            spec = package.replace("_", "-")
            self.assertNotIn(spec, base)
            self.assertIn(spec, extras)


if __name__ == "__main__":
    unittest.main()
