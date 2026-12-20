"""Tests for evidence-aware retrieval metadata and selection."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from core.retrieval import estimate_context_tokens, evidence_source_kind
from core.store import MemoryStore


class EvidenceRetrievalTests(unittest.TestCase):
    def setUp(self) -> None:
        self._temp = tempfile.TemporaryDirectory()
        self.db_path = Path(self._temp.name) / "memory.db"
        self.store = MemoryStore(self.db_path)

    def tearDown(self) -> None:
        self.store.close()
        self._temp.cleanup()

    def test_diagnostics_include_signal_and_source_evidence(self) -> None:
        user = self.store.add_fact(
            "User memakai SQLite untuk database utama", source="user"
        )
        agent = self.store.add_fact(
            "Agent menyarankan SQLite untuk laporan", source="agent"
        )
        stats: dict[str, object] = {}
        rows = self.store.search_hybrid(
            "SQLite database",
            limit=5,
            min_match_score=0.0,
            min_vector=0.0,
            diagnostics=True,
            stats_out=stats,
        )
        self.assertEqual(stats.get("historical_query"), False)
        by_id = {int(row["id"]): row for row in rows}
        self.assertIn(user["id"], by_id)
        self.assertIn(agent["id"], by_id)
        self.assertEqual(by_id[user["id"]]["evidence"]["source_kind"], "user")
        self.assertEqual(by_id[agent["id"]]["evidence"]["source_kind"], "agent")
        self.assertTrue(by_id[user["id"]]["evidence"]["valid"])
        signals = by_id[user["id"]]["signals"]
        self.assertIn("semantic_rank", signals)
        self.assertIn("keyword_rank", signals)
        self.assertIn("graph_rank", signals)
        self.assertIsNone(signals["temporal_match"])

        plain = self.store.search("SQLite", limit=5)
        self.assertTrue(plain)
        self.assertNotIn("signals", plain[0])
        self.assertNotIn("evidence", plain[0])

    def test_near_duplicate_facts_are_deduped_without_reordering(self) -> None:
        self.store.add_fact(
            "Pengguna memakai SQLite untuk database utama", source="user"
        )
        self.store.add_fact(
            "Untuk database utama Pengguna memakai SQLite", source="agent"
        )
        self.store.add_fact(
            "Pengguna memakai SQLite untuk laporan bulanan", source="user"
        )
        rows = self.store.search_hybrid(
            "Pengguna memakai SQLite",
            limit=5,
            min_match_score=0.0,
            min_vector=0.0,
        )
        texts = [row["text"] for row in rows]
        self.assertEqual(len(texts), 2)
        self.assertTrue(any("database utama" in text for text in texts))
        self.assertTrue(any("laporan bulanan" in text for text in texts))

    def test_token_budget_limits_context(self) -> None:
        self.store.add_fact("SQLite database utama", source="user")
        self.store.add_fact("SQLite laporan bulanan", source="user")
        self.store.add_fact("SQLite cadangan harian", source="user")
        rows = self.store.search_hybrid(
            "SQLite",
            limit=5,
            token_budget=4,
            min_match_score=0.0,
            min_vector=0.0,
        )
        self.assertEqual(len(rows), 1)
        self.assertLessEqual(
            sum(estimate_context_tokens(row["text"]) for row in rows), 4
        )

    def test_historical_diagnostics_mark_superseded_evidence(self) -> None:
        old = self.store.add_fact(
            "Database sebelumnya memakai PostgreSQL", source="user"
        )
        new = self.store.add_fact(
            "Database sekarang memakai SQLite", source="user"
        )
        self.store.supersede_fact(old["id"], new["id"])
        stats: dict[str, object] = {}
        rows = self.store.search_hybrid(
            "database sebelumnya",
            limit=5,
            include_superseded=True,
            diagnostics=True,
            stats_out=stats,
            min_match_score=0.0,
            min_vector=0.0,
        )
        self.assertEqual(stats.get("historical_query"), True)
        by_id = {int(row["id"]): row for row in rows}
        self.assertIn(old["id"], by_id)
        self.assertTrue(by_id[old["id"]]["evidence"]["superseded"])
        self.assertTrue(by_id[old["id"]]["signals"]["temporal_match"])

    def test_source_kind_classification(self) -> None:
        self.assertEqual(evidence_source_kind("user"), "user")
        self.assertEqual(evidence_source_kind("llm-extraction"), "agent")
        self.assertEqual(evidence_source_kind("builtin-memory"), "agent")
        self.assertEqual(evidence_source_kind(""), "other")


if __name__ == "__main__":
    unittest.main()
