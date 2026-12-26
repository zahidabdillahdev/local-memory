"""Phase 3d structural tests for the LocalMemoryProvider split."""

from __future__ import annotations

import importlib.util
import sys
import types
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core import provider_common  # noqa: E402
from core.provider_config import ProviderConfigMixin  # noqa: E402
from core.provider_tool_schemas import ProviderToolSchemasMixin  # noqa: E402
from core.provider_tools_admin import ProviderAdminToolsMixin  # noqa: E402
from core.provider_tools_facts import ProviderFactsToolsMixin  # noqa: E402
from core.provider_tools_retrieval import ProviderRetrievalToolsMixin  # noqa: E402
from core.provider_tools_review import ProviderReviewToolsMixin  # noqa: E402


def _load_provider_module():
    if "agent.memory_provider" not in sys.modules:
        agent = types.ModuleType("agent")
        memory_provider = types.ModuleType("agent.memory_provider")

        class MemoryProvider:
            pre_compress_checkpoint_api_version = 2

        class RecallStatus:
            def __init__(self, label, count):
                self.label = label
                self.count = count

        def is_trivial_prompt(text):
            return not str(text or "").strip()

        memory_provider.MemoryProvider = MemoryProvider
        memory_provider.RecallStatus = RecallStatus
        memory_provider.is_trivial_prompt = is_trivial_prompt
        sys.modules["agent"] = agent
        sys.modules["agent.memory_provider"] = memory_provider

    spec = importlib.util.spec_from_file_location(
        "local_memory_phase3d_test",
        ROOT / "__init__.py",
        submodule_search_locations=[str(ROOT)],
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules["local_memory_phase3d_test"] = module
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


class ProviderSplitStructureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.module = _load_provider_module()
        cls.cls = cls.module.LocalMemoryProvider

    def test_provider_composes_responsibility_mixins(self) -> None:
        mro_names = {base.__name__ for base in self.cls.__mro__}
        for mixin in (
            ProviderFactsToolsMixin,
            ProviderRetrievalToolsMixin,
            ProviderReviewToolsMixin,
            ProviderAdminToolsMixin,
            ProviderToolSchemasMixin,
            ProviderConfigMixin,
        ):
            self.assertIn(mixin.__name__, mro_names)
        self.assertEqual(self.cls.pre_compress_checkpoint_api_version, 2)

    def test_tool_handlers_live_in_responsibility_modules(self) -> None:
        expected = {
            "_tool_add": "provider_tools_facts",
            "_tool_update": "provider_tools_facts",
            "_tool_search": "provider_tools_retrieval",
            "_tool_ask": "provider_tools_retrieval",
            "_tool_approve": "provider_tools_review",
            "_tool_review": "provider_tools_review",
            "_tool_stats": "provider_tools_admin",
            "_tool_health": "provider_tools_admin",
            "get_tool_schemas": "provider_tool_schemas",
            "get_config_schema": "provider_config",
        }
        for name, suffix in expected.items():
            method = getattr(self.cls, name)
            self.assertEqual(method.__module__.split(".")[-1], suffix, name)
        tool_methods = {
            name
            for name in dir(self.cls)
            if name.startswith("_tool_") and callable(getattr(self.cls, name))
        }
        self.assertEqual(len(tool_methods), 26)
        for name in tool_methods:
            self.assertNotEqual(
                getattr(self.cls, name).__module__,
                self.module.__name__,
                name,
            )

    def test_handle_tool_call_stays_the_single_dispatcher(self) -> None:
        self.assertIn("handle_tool_call", self.cls.__dict__)
        self.assertEqual(
            self.cls.handle_tool_call.__module__, self.module.__name__
        )

    def test_default_and_operator_tool_surfaces_are_unchanged(self) -> None:
        provider = object.__new__(self.cls)
        provider._config = dict(self.module.DEFAULT_CONFIG)
        self.assertEqual(
            [item["name"] for item in provider.get_tool_schemas()],
            [
                "local_memory_add",
                "local_memory_record_outcome",
                "local_memory_update",
                "local_memory_search",
                "local_memory_search_events",
                "local_memory_search_sessions",
                "local_memory_forget",
            ],
        )
        provider._config["expose_operator_tools"] = True
        self.assertEqual(
            {item["name"] for item in provider.get_tool_schemas()},
            {
                "local_memory_add",
                "local_memory_record_outcome",
                "local_memory_update",
                "local_memory_search",
                "local_memory_search_events",
                "local_memory_search_sessions",
                "local_memory_forget",
                "local_memory_explain",
                "local_memory_improve",
                "local_memory_feedback",
                "local_memory_health",
                "local_memory_review",
            },
        )
        self.assertEqual(len(provider._all_tool_schemas()), 27)

    def test_provider_module_helpers_and_imports_remain_reachable(self) -> None:
        for name in (
            "PROVIDER_NAME",
            "_PLUGIN_VERSION",
            "_ACTIVE_READY_MESSAGE",
            "_json",
            "_error",
            "_error_meta",
            "_arg_bool",
            "_is_noise_turn_text",
            "_split_turn_text",
            "_display_path",
            "_handle_session_delete",
            "register",
            "MemoryProvider",
            "RecallStatus",
        ):
            self.assertTrue(hasattr(self.module, name), name)
        self.assertEqual(self.module._PLUGIN_VERSION, "1.4.0")
        self.assertEqual(provider_common._PLUGIN_VERSION, "1.4.0")
        self.assertEqual(
            self.module.logger.name,
            self.module.__name__,
        )


if __name__ == "__main__":
    unittest.main()
