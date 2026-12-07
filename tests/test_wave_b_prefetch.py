"""Wave B: prefetch noise reduction and profile rendering polish."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.consolidation import Consolidator, _shorten_profile_item
from core.recall import (
    build_prefetch_block,
    select_sessions_for_prefetch,
)


def _session(
    session_id: str,
    *,
    title: str = "",
    summary: str = "",
    card: str = "",
    chunk: str = "",
) -> dict:
    return {
        "session_id": session_id,
        "title": title or session_id,
        "summary": summary,
        "card": card,
        "started_at": "2026-12-01T10:00:00Z",
        "updated_at": "2026-12-01T10:00:00Z",
        "match_score": 0.9,
        "best_turn_chunk": {
            "content": chunk,
            "turn_score": 0.9,
            "turn_anchor_hits": 1.0,
            "turn_vector": 0.0,
            "role": "user",
            "created_at": "2026-12-01T10:00:00Z",
        }
        if chunk
        else None,
    }


class WaveBPrefetchTests(unittest.TestCase):
    def test_active_session_is_excluded(self) -> None:
        live = _session("live", summary="Live conversation summary")
        old = _session("old", summary="Older conversation summary")
        selected = select_sessions_for_prefetch(
            [live, old], session_limit=5, exclude_session_id="live"
        )
        self.assertEqual([row["session_id"] for row in selected], ["old"])
        block, _ = build_prefetch_block(
            [],
            [live, old],
            session_limit=5,
            exclude_session_id="live",
            budget=3000,
        )
        self.assertNotIn("Live conversation summary", block)
        self.assertIn("Older conversation summary", block)

    def test_event_excerpt_is_deduped_against_summary(self) -> None:
        repeated = _session(
            "s1",
            summary="We decided to use PostgreSQL and run migrations slowly.",
            chunk="We decided to use PostgreSQL and run migrations slowly.",
        )
        fresh = _session(
            "s2",
            summary="Unrelated summary about deployment.",
            chunk="Exact raw wording about the deployment window.",
        )
        block, _ = build_prefetch_block(
            [], [repeated, fresh], session_limit=5, budget=4000
        )
        self.assertEqual(
            block.count("We decided to use PostgreSQL and run migrations slowly."),
            1,
        )
        self.assertIn("Exact raw wording about the deployment window.", block)

    def test_include_fact_ids_marks_prefetched_facts(self) -> None:
        fact = {
            "id": 42,
            "text": "User prefers compact answers",
            "category": "user_pref",
            "created_at": "2026-12-01T00:00:00Z",
            "trust": 0.9,
        }
        block, _ = build_prefetch_block(
            [fact], [], budget=2000, include_fact_ids=True
        )
        self.assertIn("[F#42]", block)
        self.assertIn("User prefers compact answers", block)

    def test_profile_skips_builtin_mirrors_when_configured(self) -> None:
        facts = [
            {
                "id": 1,
                "category": "user_pref",
                "text": "Normal profile preference",
                "source": "agent",
                "trust": 0.9,
            },
            {
                "id": 2,
                "category": "user_pref",
                "text": "Builtin mirror preference",
                "source": "builtin-memory",
                "trust": 0.9,
            },
        ]
        consolidator = Consolidator(None, config={"skip_builtin_mirrors": True})
        text = consolidator._build_representation(
            facts, peer_id="local-user", max_facts=10
        )
        self.assertIn("Normal profile preference", text)
        self.assertNotIn("Builtin mirror preference", text)

        keep = Consolidator(None, config={"skip_builtin_mirrors": False})
        keep_text = keep._build_representation(
            facts, peer_id="local-user", max_facts=10
        )
        self.assertIn("Builtin mirror preference", keep_text)

    def test_profile_marks_pinned_items_and_cuts_cleanly(self) -> None:
        pinned_text = (
            "Pinned rule: keep complete sentences. "
            "Never silently clip a preference in the middle of a word."
        )
        facts = [
            {
                "id": 7,
                "category": "user_pref",
                "text": pinned_text,
                "pinned": True,
                "trust": 0.9,
            }
        ]
        consolidator = Consolidator(None, config={})
        text = consolidator._build_representation(
            facts, peer_id="local-user", max_facts=10
        )
        self.assertIn("[pinned]", text)
        self.assertIn(pinned_text, text)

        long_text = (
            "First complete sentence stays readable. "
            "This second sentence is intentionally much longer than the profile "
            "line limit so the renderer must choose a clean boundary."
        )
        shortened = _shorten_profile_item(long_text, limit=55)
        self.assertLessEqual(len(shortened), 55)
        self.assertTrue(shortened.endswith("..."))
        self.assertFalse(shortened.startswith("First complete sentenc..."))
        self.assertTrue(shortened.startswith("First complete sentence stays readable."))


if __name__ == "__main__":
    unittest.main()
