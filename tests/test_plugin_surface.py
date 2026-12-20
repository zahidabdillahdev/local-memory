"""Production defaults and the advertised agent-tool surface."""

from __future__ import annotations

import re
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from test_retrieval_v2 import _load_provider_module

plugin = _load_provider_module()


class PluginSurfaceTests(unittest.TestCase):
    def test_version_and_production_defaults(self) -> None:
        self.assertEqual(plugin._PLUGIN_VERSION, "1.4.0")
        config = plugin._coerce_config({})
        self.assertEqual(config["turn_fusion_mode"], "adaptive_blend")
        self.assertEqual(config["global_coverage_gate"], 0.72)
        self.assertTrue(config["global_coverage_drop"])
        self.assertTrue(config["global_answer_type_gate"])
        self.assertTrue(config["global_gate_skip_advice"])
        self.assertEqual(config["session_prefetch_limit"], 5)
        self.assertEqual(config["session_summary_chars"], 300)
        self.assertEqual(config["session_card_chars"], 250)
        self.assertEqual(config["evidence_reserve_chars"], 900)
        self.assertTrue(config["auto_scope"])
        self.assertEqual(config["auto_supersede_threshold"], 0.72)
        self.assertEqual(config["conflict_review_mode"], "pending")

    def test_system_prompt_references_only_registered_tools(self) -> None:
        provider = object.__new__(plugin.LocalMemoryProvider)
        names = {
            schema["name"]
            for schema in provider.get_tool_schemas()
        }
        prompt = provider.system_prompt_block()
        referenced = set(re.findall(r"local_memory_[a-z_]+", prompt))
        self.assertTrue(referenced)
        self.assertLessEqual(referenced, names)
        self.assertNotIn("local_memory_ask", prompt)
        self.assertEqual(
            names,
            {
                "local_memory_add",
                "local_memory_record_outcome",
                "local_memory_search",
                "local_memory_search_sessions",
                "local_memory_search_events",
                "local_memory_update",
                "local_memory_forget",
            },
        )

    def test_system_prompt_guides_conflict_resolution(self) -> None:
        provider = object.__new__(plugin.LocalMemoryProvider)
        prompt = provider.system_prompt_block()
        self.assertIn("Fact lines include their date.", prompt)
        self.assertIn("When facts conflict, prefer the newer fact", prompt)
        self.assertIn("verify before relying on an older one", prompt)

    def test_agent_tool_surface_is_small_and_stable(self) -> None:
        provider = object.__new__(plugin.LocalMemoryProvider)
        names = {schema["name"] for schema in provider.get_tool_schemas()}
        self.assertEqual(
            names,
            {
                "local_memory_add",
                "local_memory_record_outcome",
                "local_memory_search",
                "local_memory_search_sessions",
                "local_memory_search_events",
                "local_memory_update",
                "local_memory_forget",
            },
        )
        # Backward-compatible handlers remain callable even though they are
        # no longer advertised in the agent tool list.
        self.assertGreaterEqual(len(provider._all_tool_schemas()), 19)


if __name__ == "__main__":
    unittest.main()