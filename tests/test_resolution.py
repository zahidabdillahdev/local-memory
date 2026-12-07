"""Tests for Mem0-style decision parsing and application."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from core.resolution import apply_mem0_decisions, build_mem0_input, parse_mem0_decisions
from core.store import MemoryStore


class ResolutionTests(unittest.TestCase):
    def test_parse_rejects_target_outside_candidates(self) -> None:
        observations = [{"text": "new", "type": "general", "confidence": 0.9}]
        candidates = {0: [{"id": 10, "text": "old", "category": "general"}]}
        valid = parse_mem0_decisions(
            {"decisions": [{"observation_index": 0, "event": "UPDATE", "target_fact_id": 10, "text": "fixed", "reason": "correction"}]},
            observations,
            candidates,
        )
        self.assertFalse(valid[0]["invalid_target"])
        invalid = parse_mem0_decisions(
            {"decisions": [{"observation_index": 0, "event": "DELETE", "target_fact_id": 99, "reason": "wrong id"}]},
            observations,
            candidates,
        )
        self.assertTrue(invalid[0]["invalid_target"])

    def test_build_input_lists_observation_and_candidates(self) -> None:
        text = build_mem0_input(
            [{"text": "new", "type": "tool", "confidence": 0.9}],
            {0: [{"id": 10, "text": "old", "category": "tool"}]},
        )
        self.assertIn("[0] text='new'", text)
        self.assertIn("[10] (tool) old", text)

    def test_apply_add_update_delete_noop(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            store = MemoryStore(Path(temp) / "memory.db")
            try:
                update_target = store.add_fact("User uses VSCode", category="tool")["id"]
                delete_target = store.add_fact("User uses old editor", category="tool")["id"]
                rows = [
                    store.add_observation("s", "User uses Zed", confidence=0.95),
                    store.add_observation("s", "User uses VSCode", confidence=0.95),
                    store.add_observation("s", "User stopped using old editor", confidence=0.95),
                    store.add_observation("s", "User uses Zed", confidence=0.95),
                ]
                observations = [
                    {"text": row["text"], "type": "tool", "confidence": 0.95}
                    for row in rows
                ]
                pairs = list(zip(rows, observations, strict=False))
                decisions = {
                    0: {"event": "ADD", "target_fact_id": None, "text": "", "reason": "new editor"},
                    1: {"event": "UPDATE", "target_fact_id": update_target, "text": "User uses Zed", "reason": "switch"},
                    2: {"event": "DELETE", "target_fact_id": delete_target, "text": "", "reason": "stopped"},
                    3: {"event": "NOOP", "target_fact_id": None, "text": "", "reason": "covered"},
                }
                fallback_calls = []
                refreshes = []
                outcome = apply_mem0_decisions(
                    store,
                    pairs,
                    decisions,
                    peer_id="local-user",
                    workspace_id="hermes",
                    scope_id="",
                    candidate_ids_by_index={
                        0: set(), 1: {update_target}, 2: {delete_target}, 3: set()
                    },
                    fallback=lambda row, obs: fallback_calls.append(row["id"]),
                    refresh=lambda: refreshes.append(True),
                )
                self.assertEqual(outcome["applied"], 4)
                self.assertEqual(outcome["fallbacks"], 0)
                self.assertIsNone(store.get_fact(update_target))
                self.assertIsNone(store.get_fact(delete_target))
                active_texts = {fact["text"] for fact in store.list_active_facts()}
                self.assertIn("User uses Zed", active_texts)
                self.assertEqual(store.get_observation(rows[0]["id"])["status"], "accepted")
                self.assertEqual(store.get_observation(rows[2]["id"])["status"], "resolved")
                self.assertEqual(store.get_observation(rows[3]["id"])["status"], "resolved")
                self.assertEqual(fallback_calls, [])
                self.assertTrue(refreshes)
            finally:
                store.close()

    def test_invalid_target_falls_back_without_mutation(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            store = MemoryStore(Path(temp) / "memory.db")
            try:
                target = store.add_fact("User uses VSCode", category="tool")["id"]
                row = store.add_observation("s", "User uses Zed", confidence=0.95)
                fallback_calls = []
                decisions = {
                    0: {"event": "UPDATE", "target_fact_id": 9999, "text": "User uses Zed", "reason": "bad id", "invalid_target": False}
                }
                apply_mem0_decisions(
                    store,
                    [(row, {"text": "User uses Zed", "type": "tool", "confidence": 0.95})],
                    decisions,
                    peer_id="local-user",
                    workspace_id="hermes",
                    scope_id="",
                    candidate_ids_by_index={0: {target}},
                    fallback=lambda row, obs: fallback_calls.append(row["id"]),
                )
                self.assertIsNotNone(store.get_fact(target))
                self.assertEqual(fallback_calls, [row["id"]])
            finally:
                store.close()
