"""Tests for the opt-in Indonesian semantic fallback."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.retrieval import is_indonesian_query, semantic_fallback_admits
from core.sessions import SessionRecall
from core.store import MemoryStore


class MultilingualDetectionTests(unittest.TestCase):
    def test_indonesian_and_english_queries(self) -> None:
        self.assertTrue(
            is_indonesian_query("Berapa banyak akuarium yang saya miliki?")
        )
        self.assertTrue(is_indonesian_query("Apa yang terjadi minggu lalu?"))
        self.assertTrue(is_indonesian_query("Siapa nama hamster saya?"))
        self.assertTrue(
            is_indonesian_query(
                "Saya excited untuk kunjungan ke toko musik akhir pekan ini."
            )
        )
        self.assertFalse(is_indonesian_query("How many tanks do I have?"))
        self.assertFalse(is_indonesian_query("What happened last week?"))
        self.assertFalse(is_indonesian_query("May I help you?"))

    def test_semantic_admission_bands(self) -> None:
        self.assertTrue(semantic_fallback_admits(0.36, 0.41))
        self.assertTrue(semantic_fallback_admits(0.41, 0.31))
        self.assertFalse(semantic_fallback_admits(0.34, 0.41))
        self.assertFalse(semantic_fallback_admits(0.41, 0.29))


class MultilingualRetrievalTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tempdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tempdir.name) / "memory.db"
        self.store = MemoryStore(self.db_path)
        self.sessions = SessionRecall(self.db_path, store=self.store)
        self.sessions.upsert_summary(
            "s1",
            "The user owns three aquariums and keeps tropical fish.",
            title="Aquarium care",
            card="Dates: 2024-06-10 | Entities: Aquarium",
            started_at="2024-06-10T10:00:00+00:00",
        )
        self.sessions.upsert_summary(
            "s2",
            "The user prefers green tea in the morning.",
            title="Tea preference",
            card="Dates: 2024-06-11 | Entities: Tea",
            started_at="2024-06-11T10:00:00+00:00",
        )

    def tearDown(self) -> None:
        self.sessions.close()
        self.store.close()
        self.tempdir.cleanup()

    def _search(
        self,
        query: str,
        *,
        fallback: bool,
        vector_scores: dict[str, float] | None = None,
    ) -> list[dict]:
        return self.sessions.search_summaries_hybrid(
            query,
            vector_scores=(
                {"s1": 0.42, "s2": 0.10}
                if vector_scores is None
                else vector_scores
            ),
            limit=5,
            min_match_score=0.45,
            min_vector=0.30,
            multilingual_fallback=fallback,
        )

    def test_indonesian_fallback_admits_semantic_match(self) -> None:
        query = "Berapa banyak akuarium yang saya miliki?"
        self.assertEqual(self._search(query, fallback=False), [])
        rows = self._search(query, fallback=True)
        self.assertTrue(rows)
        self.assertEqual(rows[0]["session_id"], "s1")

    def test_english_path_is_unchanged(self) -> None:
        query = "How many aquariums do I have?"
        without = self._search(query, fallback=False)
        with_fallback = self._search(query, fallback=True)
        self.assertEqual(
            [row["session_id"] for row in without],
            [row["session_id"] for row in with_fallback],
        )

    def test_missing_vectors_use_lexical_path(self) -> None:
        query = "Berapa banyak akuarium yang saya miliki?"
        stats: dict = {}
        self.sessions.search_summaries_hybrid(
            query,
            vector_scores=None,
            limit=5,
            min_match_score=0.45,
            min_vector=0.30,
            multilingual_fallback=True,
            stats_out=stats,
        )
        self.assertFalse(stats["multilingual_fallback"])


if __name__ == "__main__":
    unittest.main()