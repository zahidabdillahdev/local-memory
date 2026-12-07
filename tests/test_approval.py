"""Tests for the Phase 2C approval queue and promotion target mapping."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from core.extraction import ObservationResolver
from core.promotion import target_for_fact
from core.store import MemoryStore


class ApprovalTests(unittest.TestCase):
    def test_pending_observation_can_be_approved_or_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            store = MemoryStore(Path(temp) / "memory.db")
            try:
                resolver = ObservationResolver(store)
                approved = store.add_observation(
                    "s1",
                    "User prefers short answers",
                    type="preference",
                    confidence=0.9,
                )
                rejected = store.add_observation(
                    "s2",
                    "Transient test fact",
                    type="general",
                    confidence=0.7,
                )
                pending = store.list_observations(status="candidate")
                self.assertEqual(len(pending), 2)

                result = resolver.resolve(approved)
                self.assertEqual(result["status"], "created")
                store.resolve_observation(rejected["id"], "rejected")

                self.assertEqual(store.observation_stats().get("accepted"), 1)
                self.assertEqual(store.observation_stats().get("rejected"), 1)
                self.assertEqual(store.list_observations(status="candidate"), [])
            finally:
                store.close()

    def test_promotion_target_mapping(self) -> None:
        self.assertEqual(
            target_for_fact({"category": "user_pref"}, "auto"), "user"
        )
        self.assertEqual(
            target_for_fact({"category": "project"}, "auto"), "memory"
        )
        self.assertEqual(
            target_for_fact({"category": "project"}, "user"), "user"
        )


if __name__ == "__main__":
    unittest.main()
