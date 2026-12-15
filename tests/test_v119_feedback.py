"""v1.19.0 deterministic retrieval feedback and bounded ranking calibration."""

from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.store import MemoryStore, _feedback_modifier


def _load_provider_module():
    if "agent.memory_provider" not in sys.modules:
        agent = types.ModuleType("agent")
        memory_provider = types.ModuleType("agent.memory_provider")

        class MemoryProvider:
            pre_compress_checkpoint_api_version = 1

        def spawn_context_thread(fn, name=None, args=()):
            import threading

            return threading.Thread(target=fn, args=args, name=name, daemon=True)

        memory_provider.MemoryProvider = MemoryProvider
        memory_provider.RecallStatus = None
        memory_provider.is_trivial_prompt = lambda text: False
        memory_provider.spawn_context_thread = spawn_context_thread
        sys.modules["agent"] = agent
        sys.modules["agent.memory_provider"] = memory_provider

    path = Path(__file__).resolve().parents[1] / "__init__.py"
    spec = importlib.util.spec_from_file_location(
        "local_memory_v119_feedback_provider",
        path,
        submodule_search_locations=[str(path.parent)],
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules["local_memory_v119_feedback_provider"] = module
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


class FeedbackStoreTests(unittest.TestCase):
    def test_record_validate_summary_and_stats(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-v119-feedback-") as tmp:
            store = MemoryStore(Path(tmp) / "memory.db")
            try:
                fact = store.add_fact("deploy strategy uses blue-green")
                other = store.add_fact("prefers tabs over spaces")
                helpful = store.record_feedback(
                    int(fact["id"]),
                    "helpful",
                    query="deploy strategy",
                    reason="confirmed",
                    source="cli",
                )
                self.assertEqual(helpful["signal"], "helpful")
                self.assertEqual(helpful["source"], "cli")
                store.record_feedback(int(fact["id"]), "stale", reason="outdated")
                store.record_feedback(
                    int(other["id"]), "harmful", source="tui"
                )
                summary = store.feedback_summary(
                    [int(fact["id"]), int(other["id"])]
                )
                self.assertEqual(summary[int(fact["id"])]["helpful"], 1)
                self.assertEqual(summary[int(fact["id"])]["stale"], 1)
                self.assertEqual(summary[int(fact["id"])]["total"], 2)
                self.assertEqual(summary[int(other["id"])]["harmful"], 1)
                self.assertEqual(store.feedback_summary([]), {})
                stats = store.feedback_stats()
                self.assertEqual(stats["total_signals"], 3)
                self.assertEqual(stats["helpful_count"], 1)
                self.assertEqual(stats["harmful_count"], 1)
                self.assertEqual(stats["unhelpful_count"], 0)
                self.assertEqual(stats["flagged_stale_count"], 1)
                self.assertEqual(stats["sources"], {"cli": 2, "tui": 1})
                self.assertEqual(
                    len(store.feedback_for_fact(int(fact["id"]))), 2
                )
                with self.assertRaises(ValueError):
                    store.record_feedback(int(fact["id"]), "bogus")
                with self.assertRaises(ValueError):
                    store.record_feedback(9999, "helpful")
                # Unknown sources degrade to the safe CLI default.
                record = store.record_feedback(
                    int(fact["id"]), "unhelpful", source="mystery"
                )
                self.assertEqual(record["source"], "cli")
            finally:
                store.close()

    def test_feedback_is_redacted_before_storage(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-v119-feedback-secret-") as tmp:
            store = MemoryStore(Path(tmp) / "memory.db")
            try:
                fact = store.add_fact("deploy uses blue-green")
                record = store.record_feedback(
                    int(fact["id"]),
                    "helpful",
                    query="rotate token=abc123456789",
                    reason="password=hunter2secret",
                )
                self.assertNotIn("abc123456789", record["query"])
                self.assertNotIn("hunter2secret", record["reason"])
            finally:
                store.close()

    def test_feedback_modifier_is_bounded_and_deterministic(self) -> None:
        self.assertEqual(_feedback_modifier({}), 0.0)
        self.assertEqual(_feedback_modifier({"helpful": 1}), 0.03)
        self.assertEqual(_feedback_modifier({"helpful": 100}), 0.09)
        self.assertEqual(_feedback_modifier({"unhelpful": 100}), -0.09)
        self.assertEqual(_feedback_modifier({"stale": 1}), -0.01)
        self.assertEqual(_feedback_modifier({"stale": 100}), -0.03)
        mixed = _feedback_modifier({"helpful": 2, "unhelpful": 1})
        self.assertEqual(mixed, 0.03)
        self.assertGreaterEqual(mixed, -0.09)
        self.assertLessEqual(mixed, 0.09)


class FeedbackRankingTests(unittest.TestCase):
    def _store_with_fact(self, tmp: str) -> tuple[MemoryStore, int]:
        store = MemoryStore(Path(tmp) / "memory.db")
        fact = store.add_fact(
            "deploy strategy uses blue-green rollout",
            category="project",
            scope_id="git:alpha",
        )
        return store, int(fact["id"])

    def test_helpful_feedback_raises_score_with_exact_modifier(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-v119-rank-") as tmp:
            store, fact_id = self._store_with_fact(tmp)
            try:
                baseline = store.search_hybrid(
                    "deploy strategy", limit=5, all_scopes=True
                )
                self.assertEqual(len(baseline), 1)
                base_score = float(baseline[0]["match_score"])
                self.assertEqual(baseline[0]["feedback_modifier"], 0.0)
                store.record_feedback(fact_id, "helpful")
                boosted = store.search_hybrid(
                    "deploy strategy", limit=5, all_scopes=True
                )
                self.assertEqual(len(boosted), 1)
                self.assertEqual(boosted[0]["feedback_modifier"], 0.03)
                self.assertAlmostEqual(
                    float(boosted[0]["match_score"]),
                    min(1.0, base_score + 0.03),
                    places=5,
                )
                store.record_feedback(fact_id, "helpful")
                trace: dict = {}
                store.search_hybrid(
                    "deploy strategy", limit=5, all_scopes=True, trace_out=trace
                )
                candidate = next(
                    row
                    for row in trace["candidates"]
                    if row.get("fact_id") == fact_id
                )
                self.assertEqual(candidate["feedback_modifier"], 0.06)
                self.assertEqual(candidate["modifiers"]["feedback"], 0.06)
            finally:
                store.close()

    def test_unhelpful_feedback_penalises_score(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-v119-rank-un-") as tmp:
            store, fact_id = self._store_with_fact(tmp)
            try:
                baseline = store.search_hybrid(
                    "deploy strategy", limit=5, all_scopes=True
                )[0]["match_score"]
                store.record_feedback(fact_id, "unhelpful")
                penalised = store.search_hybrid(
                    "deploy strategy", limit=5, all_scopes=True
                )[0]
                self.assertEqual(penalised["feedback_modifier"], -0.03)
                self.assertAlmostEqual(
                    float(penalised["match_score"]),
                    max(0.0, float(baseline) - 0.03),
                    places=5,
                )
            finally:
                store.close()

    def test_harmful_feedback_is_a_hard_suppression_gate(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-v119-rank-harm-") as tmp:
            store, fact_id = self._store_with_fact(tmp)
            try:
                store.record_feedback(fact_id, "harmful", reason="false claim")
                trace: dict = {}
                results = store.search_hybrid(
                    "deploy strategy", limit=5, all_scopes=True, trace_out=trace
                )
                self.assertEqual(results, [])
                candidate = next(
                    row
                    for row in trace["candidates"]
                    if row.get("fact_id") == fact_id
                )
                self.assertEqual(candidate["status"], "dropped")
                self.assertEqual(candidate["reason"], "harmful_feedback")
                self.assertEqual(trace["passed"], 0)
                self.assertEqual(trace["gate_dropped"], 1)
            finally:
                store.close()

    def test_stale_feedback_flags_fact_and_surfaces_in_quality(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-v119-rank-stale-") as tmp:
            store, fact_id = self._store_with_fact(tmp)
            try:
                store.record_feedback(fact_id, "stale")
                results = store.search_hybrid(
                    "deploy strategy", limit=5, all_scopes=True
                )
                self.assertEqual(len(results), 1)
                self.assertTrue(results[0]["flagged_stale"])
                self.assertEqual(results[0]["feedback_modifier"], -0.01)
                quality = store.quality_report()
                self.assertEqual(quality["flagged_stale_count"], 1)
                self.assertEqual(quality["helpful_count"], 0)
                self.assertEqual(quality["harmful_count"], 0)
                scoped = store.quality_report(
                    scope_ids=["git:alpha"], all_scopes=False
                )
                self.assertEqual(scoped["flagged_stale_count"], 1)
                empty_scope = store.quality_report(
                    scope_ids=["agent:nobody"], all_scopes=False
                )
                self.assertEqual(empty_scope["flagged_stale_count"], 0)
            finally:
                store.close()

    def test_hybrid_search_stays_llm_free_with_feedback(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-v119-rank-llm-") as tmp:
            store, fact_id = self._store_with_fact(tmp)
            try:
                store.record_feedback(fact_id, "helpful")
                trace: dict = {}
                store.search_hybrid(
                    "deploy strategy", limit=5, all_scopes=True, trace_out=trace
                )
                self.assertIn("feedback_modifier", trace["candidates"][0])
                self.assertNotIn("llm", json.dumps(trace).lower())
            finally:
                store.close()


class FeedbackProviderTests(unittest.TestCase):
    def test_internal_handler_records_agent_feedback(self) -> None:
        module = _load_provider_module()
        with tempfile.TemporaryDirectory(prefix="lm-v119-tool-") as tmp:
            store = MemoryStore(Path(tmp) / "memory.db")
            try:
                fact = store.add_fact("tool fact about deploys")
                provider = object.__new__(module.LocalMemoryProvider)
                provider._store = store
                provider._config = dict(module.DEFAULT_CONFIG)
                payload = json.loads(
                    provider.handle_tool_call(
                        "local_memory_feedback",
                        {
                            "fact_id": int(fact["id"]),
                            "signal": "helpful",
                            "query": "deploys",
                        },
                    )
                )
                self.assertTrue(payload["ok"])
                self.assertEqual(payload["feedback"]["source"], "agent")
                self.assertEqual(
                    store.feedback_summary([int(fact["id"])])[
                        int(fact["id"])
                    ]["helpful"],
                    1,
                )
                error = json.loads(
                    provider.handle_tool_call(
                        "local_memory_feedback",
                        {"fact_id": int(fact["id"]), "signal": "nope"},
                    )
                )
                self.assertIn("error", error)
            finally:
                store.close()

    def test_default_surface_stays_at_seven_tools(self) -> None:
        module = _load_provider_module()
        provider = object.__new__(module.LocalMemoryProvider)
        provider._config = {}
        names = {schema["name"] for schema in provider.get_tool_schemas()}
        self.assertEqual(len(names), 7)
        self.assertNotIn("local_memory_feedback", names)
        provider._config = {"expose_operator_tools": True}
        names = {schema["name"] for schema in provider.get_tool_schemas()}
        self.assertIn("local_memory_feedback", names)
        self.assertIn("local_memory_health", names)
        self.assertIn("local_memory_review", names)
        self.assertEqual(len(names), 12)


if __name__ == "__main__":
    unittest.main()
