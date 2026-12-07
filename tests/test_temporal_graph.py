"""Tests for the v1.11 temporal and entity-graph retrieval arms."""

from __future__ import annotations

import sys
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.sessions import SessionRecall
from core.store import MemoryStore
from core.temporal import parse_temporal_window, select_with_temporal_coverage


class TemporalParserTests(unittest.TestCase):
    def test_english_and_indonesian_windows(self) -> None:
        ref = datetime(2024, 6, 15, tzinfo=timezone.utc)
        cases = {
            "What happened in March 2023?": ("2023-03-01", "2023-03-31"),
            "What did I do last week?": ("2024-06-08", "2024-06-15"),
            "Apa yang terjadi minggu lalu?": ("2024-06-08", "2024-06-15"),
            "Maret lalu saya ke mana?": ("2024-03-01", "2024-03-31"),
            "hari Senin saya di klinik": ("2024-06-10", "2024-06-10"),
            "2 weeks ago": ("2024-06-01", "2024-06-01"),
            "kemarin": ("2024-06-14", "2024-06-14"),
        }
        for query, (start, end) in cases.items():
            window = parse_temporal_window(query, ref)
            self.assertIsNotNone(window, query)
            self.assertEqual(window.start.date().isoformat(), start)
            self.assertEqual(window.end.date().isoformat(), end)

    def test_duration_questions_do_not_create_windows(self) -> None:
        ref = datetime(2024, 6, 15, tzinfo=timezone.utc)
        self.assertIsNone(
            parse_temporal_window("How many months ago did I attend?", ref)
        )
        self.assertIsNone(parse_temporal_window("May I help you?", ref))

    def test_temporal_coverage_spreads_across_buckets(self) -> None:
        rows = [
            {"id": "a", "date": datetime(2024, 1, 1, tzinfo=timezone.utc), "score": 0.9},
            {"id": "b", "date": datetime(2024, 1, 2, tzinfo=timezone.utc), "score": 0.8},
            {"id": "c", "date": datetime(2024, 6, 1, tzinfo=timezone.utc), "score": 0.7},
            {"id": "d", "date": datetime(2024, 6, 2, tzinfo=timezone.utc), "score": 0.6},
        ]
        selected = select_with_temporal_coverage(
            rows,
            datetime(2024, 1, 1, tzinfo=timezone.utc),
            datetime(2024, 6, 30, tzinfo=timezone.utc),
            3,
            buckets=2,
            date_getter=lambda row: row["date"],
            relevance_getter=lambda row: row["score"],
        )
        self.assertEqual([row["id"] for row in selected], ["a", "c", "b"])


class TemporalGraphRetrievalTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tempdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tempdir.name) / "memory.db"
        self.store = MemoryStore(self.db_path)
        self.sessions = SessionRecall(self.db_path, store=self.store)

    def tearDown(self) -> None:
        self.sessions.close()
        self.store.close()
        self.tempdir.cleanup()

    def _summary(
        self,
        session_id: str,
        text: str,
        *,
        title: str,
        card: str,
        started_at: str,
    ) -> None:
        self.sessions.upsert_summary(
            session_id,
            text,
            title=title,
            started_at=started_at,
            ended_at=started_at,
            card=card,
        )

    def test_temporal_arm_adds_in_window_session(self) -> None:
        self._summary(
            "s1",
            "Alice discussed Apollo.",
            title="Apollo",
            card="Dates: 2024-06-10 | Entities: Alice, Apollo",
            started_at="2024-06-10T10:00:00+00:00",
        )
        self._summary(
            "s2",
            "Alice discussed Apollo again.",
            title="Apollo follow-up",
            card="Dates: 2024-06-12 | Entities: Alice, Apollo",
            started_at="2024-06-12T10:00:00+00:00",
        )
        self._summary(
            "s3",
            "Alice discussed Apollo in May.",
            title="May Apollo",
            card="Dates: 2024-05-01 | Entities: Alice, Apollo",
            started_at="2024-05-01T10:00:00+00:00",
        )
        rows = self.sessions.search_summaries_hybrid(
            "What did Alice discuss last week?",
            limit=5,
            min_match_score=0.0,
            min_vector=0.0,
            temporal_arm_weight=0.5,
        )
        by_id = {row["session_id"]: row for row in rows}
        self.assertIn("s1", by_id)
        self.assertIn("s2", by_id)
        self.assertGreater(by_id["s1"]["temporal_score"], 0.0)
        self.assertGreater(by_id["s2"]["temporal_score"], 0.0)
        self.assertEqual(by_id["s3"]["temporal_score"], 0.0)

    def test_entity_graph_boosts_connected_session(self) -> None:
        self._summary(
            "s1",
            "Alice and Bob planned Apollo.",
            title="Apollo planning",
            card="Dates: 2024-06-10 | Entities: Alice, Bob, Apollo",
            started_at="2024-06-10T10:00:00+00:00",
        )
        self._summary(
            "s2",
            "Bob presented the rollout with Carol.",
            title="Rollout",
            card="Dates: 2024-06-11 | Entities: Bob, Carol",
            started_at="2024-06-11T10:00:00+00:00",
        )
        self._summary(
            "s3",
            "Gardening notes.",
            title="Garden",
            card="Dates: 2024-06-12 | Entities: Plants",
            started_at="2024-06-12T10:00:00+00:00",
        )
        rows = self.sessions.search_summaries_hybrid(
            "What did Alice plan?",
            limit=5,
            min_match_score=0.0,
            min_vector=0.0,
            entity_graph_weight=0.5,
            entity_graph_seed_limit=1,
        )
        by_id = {row["session_id"]: row for row in rows}
        self.assertIn("s2", by_id)
        self.assertGreater(by_id["s2"]["graph_score"], 0.0)
        self.assertEqual(by_id["s3"]["graph_score"], 0.0)

    def test_graph_schema_is_lazy_until_enabled(self) -> None:
        row = self.sessions._conn.execute(
            "SELECT name FROM sqlite_master "
            "WHERE type='table' AND name='session_entities'"
        ).fetchone()
        self.assertIsNone(row)
        self._summary(
            "s1",
            "Alice planned Apollo.",
            title="Apollo",
            card="Dates: 2024-06-10 | Entities: Alice, Apollo",
            started_at="2024-06-10T10:00:00+00:00",
        )
        self.sessions.search_summaries_hybrid(
            "What did Alice plan?",
            limit=5,
            min_match_score=0.0,
            min_vector=0.0,
            entity_graph_weight=0.2,
        )
        row = self.sessions._conn.execute(
            "SELECT name FROM sqlite_master "
            "WHERE type='table' AND name='session_entities'"
        ).fetchone()
        self.assertIsNotNone(row)

    def test_temporal_prefers_occurred_at_over_updated_at(self) -> None:
        self._summary(
            "s1",
            "Alice discussed Apollo.",
            title="Apollo",
            card="Dates: 2024-05-01 | Entities: Alice, Apollo",
            started_at="2024-05-01T10:00:00+00:00",
        )
        with self.sessions._lock, self.sessions._conn:
            self.sessions._conn.execute(
                "UPDATE session_summaries SET occurred_at=?, started_at=?, "
                "updated_at=? WHERE session_id='s1'",
                (
                    "2024-05-01T10:00:00+00:00",
                    "2024-05-01T10:00:00+00:00",
                    "2024-06-12T10:00:00+00:00",
                ),
            )
        window = parse_temporal_window(
            "What happened last week?",
            datetime(2024, 6, 15, tzinfo=timezone.utc),
        )
        self.assertIsNotNone(window)
        rows = self.sessions._temporal_candidates(
            window,
            vector_scores={},
        )
        self.assertEqual(rows, [])

    def test_dual_timestamps_are_written(self) -> None:
        self._summary(
            "s1",
            "A fact with a timestamp.",
            title="Timestamp",
            card="Dates: 2024-06-10 | Entities: Alice",
            started_at="2024-06-10T10:00:00+00:00",
        )
        fact = self.store.add_fact(
            "Alice likes tea",
            occurred_at="2024-06-01T00:00:00+00:00",
            learned_at="2024-06-10T00:00:00+00:00",
        )
        row = self.store.get_fact(int(fact["id"]))
        self.assertEqual(row["occurred_at"], "2024-06-01T00:00:00+00:00")
        self.assertEqual(row["learned_at"], "2024-06-10T00:00:00+00:00")
        summary = self.sessions.get_summary("s1")
        self.assertEqual(summary["occurred_at"], "2024-06-10T10:00:00+00:00")
        self.assertTrue(summary["learned_at"])


if __name__ == "__main__":
    unittest.main()