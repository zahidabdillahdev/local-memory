"""Tests for temporal intent and query-profile retrieval experiments."""

from __future__ import annotations

import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from core.retrieval import classify_query_profile, suggest_rrf_weights
from core.store import MemoryStore
from core.temporal import (
    classify_temporal_intent,
    fact_temporal_score,
)


class TemporalIntentTests(unittest.TestCase):
    def test_classifies_historical_current_change_and_window_queries(self) -> None:
        ref = datetime(2024, 6, 15, tzinfo=timezone.utc)
        historical = classify_temporal_intent("What did we use before?", ref)
        self.assertEqual(historical.kind, "historical")
        self.assertTrue(historical.historical)

        current = classify_temporal_intent("database sekarang", ref)
        self.assertEqual(current.kind, "current")
        self.assertFalse(current.historical)

        change = classify_temporal_intent(
            "apa yang berubah setelah migrasi", ref
        )
        self.assertEqual(change.kind, "change")
        self.assertTrue(change.historical)

        windowed = classify_temporal_intent(
            "What happened last week?", ref
        )
        self.assertEqual(windowed.kind, "date_range")
        self.assertTrue(windowed.historical)
        self.assertIsNotNone(windowed.window)
        self.assertEqual(windowed.label, "last week")

        general = classify_temporal_intent("random unrelated query", ref)
        self.assertEqual(general.kind, "general")
        self.assertFalse(general.historical)

    def test_handles_out_of_range_dates_and_preserves_historical_cue(self) -> None:
        ref = datetime(2024, 6, 15, tzinfo=timezone.utc)
        huge = classify_temporal_intent("1000000000 days ago", ref)
        self.assertIsNotNone(huge)
        before_today = classify_temporal_intent(
            "What database did we use before today?", ref
        )
        self.assertTrue(before_today.historical)

    def test_fact_temporal_score_respects_intent_and_window(self) -> None:
        ref = datetime(2024, 6, 15, tzinfo=timezone.utc)
        historical = classify_temporal_intent("what did we use before?", ref)
        active = {"text": "active", "valid_to": None}
        retired = {
            "text": "retired",
            "superseded_at": "2024-06-01T00:00:00+00:00",
            "superseded_by": 2,
        }
        self.assertEqual(fact_temporal_score(retired, historical), 1.0)
        self.assertEqual(fact_temporal_score(active, historical), 0.25)

        change = classify_temporal_intent("what changed to SQLite?", ref)
        self.assertEqual(fact_temporal_score(retired, change), 1.0)
        self.assertEqual(fact_temporal_score(active, change), 0.75)

        windowed = classify_temporal_intent("What happened last week?", ref)
        in_window = {
            "text": "in window",
            "occurred_at": "2024-06-10T10:00:00+00:00",
        }
        out_window = {
            "text": "out window",
            "occurred_at": "2024-05-01T10:00:00+00:00",
        }
        self.assertEqual(fact_temporal_score(in_window, windowed), 1.0)
        self.assertEqual(fact_temporal_score(out_window, windowed), 0.0)

    def test_query_profile_and_suggested_weights(self) -> None:
        self.assertEqual(
            classify_query_profile("schema v22"), "identifier"
        )
        self.assertEqual(
            classify_query_profile("preferensi arsitektur efisiensi"),
            "conceptual",
        )
        self.assertEqual(
            classify_query_profile("what did we use before?"), "temporal"
        )
        self.assertEqual(
            classify_query_profile("mengapa fitur ini terkait vector search?"),
            "relationship",
        )
        identifier = suggest_rrf_weights("schema v22")
        self.assertEqual(identifier["bm25"], 0.45)
        self.assertEqual(identifier["vector"], 0.30)
        conceptual = suggest_rrf_weights("preferensi arsitektur efisiensi")
        self.assertEqual(conceptual["vector"], 0.55)
        self.assertEqual(conceptual["bm25"], 0.20)
        temporal = suggest_rrf_weights("what did we use before?")
        self.assertEqual(temporal["recency"], 0.15)
        self.assertAlmostEqual(sum(temporal.values()), 1.0)


class TemporalStoreTests(unittest.TestCase):
    def setUp(self) -> None:
        self._temp = tempfile.TemporaryDirectory()
        self.db_path = Path(self._temp.name) / "memory.db"
        self.store = MemoryStore(self.db_path)

    def tearDown(self) -> None:
        self.store.close()
        self._temp.cleanup()

    def test_search_rows_include_event_dates_for_temporal_scoring(self) -> None:
        self.store.add_fact(
            "Event date fact",
            source="user",
            occurred_at="2024-06-10T10:00:00+00:00",
            learned_at="2024-06-11T10:00:00+00:00",
        )
        rows = self.store.search_hybrid(
            "event date fact",
            limit=5,
            min_match_score=0.0,
            min_vector=0.0,
        )
        self.assertTrue(rows)
        self.assertEqual(
            rows[0].get("occurred_at"), "2024-06-10T10:00:00+00:00"
        )
        self.assertEqual(
            rows[0].get("learned_at"), "2024-06-11T10:00:00+00:00"
        )

    def test_temporal_weight_boosts_historical_evidence(self) -> None:
        old = self.store.add_fact(
            "Database sebelumnya memakai PostgreSQL", source="user"
        )
        new = self.store.add_fact(
            "Database sekarang memakai SQLite", source="user"
        )
        self.store.supersede_fact(old["id"], new["id"])
        stats: dict[str, Any] = {}
        rows = self.store.search_hybrid(
            "database sebelumnya",
            limit=5,
            include_superseded=True,
            temporal_weight=0.5,
            diagnostics=True,
            stats_out=stats,
            min_match_score=0.0,
            min_vector=0.0,
        )
        self.assertEqual(stats["temporal_intent"]["kind"], "historical")
        by_id = {int(row["id"]): row for row in rows}
        self.assertIn(old["id"], by_id)
        self.assertEqual(by_id[old["id"]]["temporal_score"], 1.0)
        self.assertTrue(by_id[old["id"]]["signals"]["temporal_match"])

    def test_change_query_adds_supersession_lineage(self) -> None:
        old = self.store.add_fact(
            "Legacy database uses PostgreSQL", source="user"
        )
        new = self.store.add_fact(
            "Current database uses SQLite", source="user"
        )
        self.store.supersede_fact(old["id"], new["id"])
        stats: dict[str, Any] = {}
        rows = self.store.search_hybrid(
            "what changed to SQLite",
            limit=5,
            include_superseded=True,
            temporal_weight=0.5,
            diagnostics=True,
            stats_out=stats,
            min_match_score=0.0,
            min_vector=0.0,
        )
        self.assertEqual(stats["temporal_intent"]["kind"], "change")
        self.assertGreaterEqual(int(stats["supersession_added"]), 1)
        by_id = {int(row["id"]): row for row in rows}
        self.assertIn(old["id"], by_id)
        self.assertEqual(by_id[old["id"]]["supersession_of"], new["id"])
        self.assertTrue(by_id[old["id"]]["evidence"]["superseded"])

    def test_adaptive_weights_are_opt_in_and_keep_results(self) -> None:
        self.store.add_fact("SQLite database utama", source="user")
        baseline = self.store.search_hybrid(
            "SQLite",
            limit=5,
            min_match_score=0.0,
            min_vector=0.0,
        )
        adaptive = self.store.search_hybrid(
            "SQLite",
            limit=5,
            min_match_score=0.0,
            min_vector=0.0,
            adaptive_weights=True,
        )
        self.assertTrue(baseline)
        self.assertEqual(
            [row["id"] for row in adaptive],
            [row["id"] for row in baseline],
        )


if __name__ == "__main__":
    unittest.main()
