"""Heuristic evidence/abstention metadata for hybrid recall and search tool."""

from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import threading
import types
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.retrieval import derive_evidence_metadata  # noqa: E402
from core.store import MemoryStore  # noqa: E402


def _load_provider_module():
    if "agent.memory_provider" not in sys.modules:
        agent = types.ModuleType("agent")
        memory_provider = types.ModuleType("agent.memory_provider")

        class MemoryProvider:
            pre_compress_checkpoint_api_version = 1

        class RecallStatus:
            def __init__(self, label: str, count: int) -> None:
                self.label = label
                self.count = count

        memory_provider.MemoryProvider = MemoryProvider
        memory_provider.RecallStatus = RecallStatus
        memory_provider.is_trivial_prompt = lambda text: False
        memory_provider.spawn_context_thread = (
            lambda fn, name=None, args=(): threading.Thread(
                target=fn, args=args, name=name, daemon=True
            )
        )
        sys.modules["agent"] = agent
        sys.modules["agent.memory_provider"] = memory_provider
    path = ROOT / "__init__.py"
    spec = importlib.util.spec_from_file_location(
        "local_memory_evidence_test",
        path,
        submodule_search_locations=[str(path.parent)],
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules["local_memory_evidence_test"] = module
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


class HelperMetadataTests(unittest.TestCase):
    def test_empty_query_is_unjudged(self) -> None:
        metadata = derive_evidence_metadata(
            query_has_terms=False,
            vector_scores_present=False,
            candidate_count=0,
            gate_dropped=0,
            passed=0,
            rows=[],
        )
        self.assertEqual(
            metadata,
            {
                "evidence_tier": "unjudged",
                "abstention_reason": None,
                "candidate_count": 0,
                "top_signal": None,
            },
        )

    def test_no_candidates(self) -> None:
        metadata = derive_evidence_metadata(
            query_has_terms=True,
            vector_scores_present=False,
            candidate_count=0,
            gate_dropped=0,
            passed=0,
            rows=[],
        )
        self.assertEqual(metadata["evidence_tier"], "none")
        self.assertEqual(metadata["abstention_reason"], "no_candidates")

    def test_gate_dropped(self) -> None:
        metadata = derive_evidence_metadata(
            query_has_terms=True,
            vector_scores_present=False,
            candidate_count=3,
            gate_dropped=3,
            passed=0,
            rows=[],
        )
        self.assertEqual(metadata["evidence_tier"], "none")
        self.assertEqual(metadata["abstention_reason"], "gate_dropped")
        self.assertEqual(metadata["candidate_count"], 3)
        self.assertIsNone(metadata["top_signal"])

    def test_relative_margin_and_evidence_floor(self) -> None:
        margin = derive_evidence_metadata(
            query_has_terms=True,
            vector_scores_present=True,
            candidate_count=4,
            gate_dropped=0,
            passed=2,
            rows=[],
            margin_dropped=2,
        )
        self.assertEqual(margin["abstention_reason"], "relative_margin")
        floor = derive_evidence_metadata(
            query_has_terms=True,
            vector_scores_present=True,
            candidate_count=2,
            gate_dropped=0,
            passed=0,
            rows=[],
        )
        self.assertEqual(floor["abstention_reason"], "gate_dropped")

    def test_weak_and_strong_rows(self) -> None:
        weak = derive_evidence_metadata(
            query_has_terms=True,
            vector_scores_present=False,
            candidate_count=1,
            gate_dropped=0,
            passed=1,
            rows=[{"match_score": 0.31}],
        )
        self.assertEqual(weak["evidence_tier"], "related")
        self.assertIsNone(weak["abstention_reason"])
        self.assertEqual(weak["top_signal"], 0.31)
        strong = derive_evidence_metadata(
            query_has_terms=True,
            vector_scores_present=True,
            candidate_count=2,
            gate_dropped=0,
            passed=2,
            rows=[{"match_score": 0.25}, {"match_score": 0.72}],
        )
        self.assertEqual(strong["evidence_tier"], "supported")
        self.assertIsNone(strong["abstention_reason"])
        self.assertEqual(strong["top_signal"], 0.72)


class HybridIntegrationTests(unittest.TestCase):
    def test_store_metadata_for_unjudged_none_related_supported_and_gate(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-evidence-") as tmp:
            store = MemoryStore(Path(tmp) / "memory.db")
            try:
                stats: dict = {}
                store.search_hybrid("", stats_out=stats)
                self.assertEqual(stats["evidence_tier"], "unjudged")

                stats = {}
                store.search_hybrid("nothing-here", stats_out=stats)
                self.assertEqual(stats["evidence_tier"], "none")
                self.assertEqual(stats["abstention_reason"], "no_candidates")

                fact = store.add_fact(
                    "Deploy rollback uses blue-green with a verified drill",
                    category="project",
                )
                stats = {}
                store.search_hybrid(
                    "deploy rollback blue-green",
                    min_match_score=0.0,
                    min_vector=0.0,
                    stats_out=stats,
                )
                self.assertEqual(stats["evidence_tier"], "supported")
                self.assertIsNone(stats["abstention_reason"])
                self.assertGreaterEqual(stats["top_signal"], 0.50)

                stats = {}
                store.search_hybrid(
                    "verified drill",
                    min_match_score=0.0,
                    min_vector=0.0,
                    stats_out=stats,
                )
                self.assertEqual(stats["evidence_tier"], "related")
                self.assertLess(stats["top_signal"], 0.50)

                store.record_feedback(
                    int(fact["id"]), "harmful", query="deploy rollback"
                )
                stats = {}
                store.search_hybrid("deploy rollback", stats_out=stats)
                self.assertEqual(stats["evidence_tier"], "none")
                self.assertEqual(stats["abstention_reason"], "gate_dropped")
                self.assertEqual(stats["candidate_count"], 1)
            finally:
                store.close()

    def test_tool_search_output_is_additive_backward_compatible(self) -> None:
        module = _load_provider_module()
        with tempfile.TemporaryDirectory(prefix="lm-evidence-tool-") as tmp:
            home = Path(tmp)
            store = MemoryStore(home / "memory.db")
            store.add_fact(
                "Deploy rollback uses blue-green with a verified drill",
                category="project",
            )
            provider = object.__new__(module.LocalMemoryProvider)
            provider._store = store
            provider._sessions = None
            provider._embedder = None
            provider._embedding_index = None
            provider._config = dict(module.DEFAULT_CONFIG)
            provider._home = home
            provider._peer_id = "local-user"
            provider._workspace_id = "hermes"
            provider._scope_id = ""
            provider._scope_auto_resolved = False
            provider._active_scope = ""
            provider._primary = True
            provider._embedding_failures = 0
            provider._embedding_circuit_open_until = 0.0
            provider._embedding_last_error = ""
            provider._embedding_lock = threading.Lock()
            try:
                payload = json.loads(
                    provider._tool_search({"query": "deploy rollback"})
                )
                self.assertTrue(payload["ok"])
                self.assertIn("mode", payload)
                self.assertIn("count", payload)
                self.assertIn("results", payload)
                self.assertIn("evidence_tier", payload)
                self.assertIn("abstention_reason", payload)
                self.assertIn("candidate_count", payload)
                self.assertIn("top_signal", payload)
                # The lexical-only tool path has no fused match score, so it
                # reports `related` rather than claiming calibrated support.
                self.assertEqual(payload["evidence_tier"], "related")
                self.assertIsNone(payload["top_signal"])

                empty = json.loads(
                    provider._tool_search({"query": "zzqqxx-unfindable"})
                )
                self.assertEqual(empty["count"], 0)
                self.assertEqual(empty["evidence_tier"], "none")
                self.assertEqual(empty["abstention_reason"], "no_candidates")
            finally:
                store.close()


if __name__ == "__main__":
    unittest.main()
