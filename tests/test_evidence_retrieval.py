"""Tests for evidence-aware retrieval metadata and selection."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from core.retrieval import (
    estimate_context_tokens,
    evidence_source_kind,
    select_evidence_rows,
)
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
            "Pengguna memakai SQLite untuk database utama",
            source="user",
        )
        self.store.add_fact(
            "pengguna memakai sqlite untuk database utama!",
            source="agent",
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

    def test_long_facts_with_meaningful_difference_are_preserved(self) -> None:
        rows = [
            {
                "id": 1,
                "text": (
                    "alpha beta gamma delta epsilon zeta eta theta iota "
                    "kappa lambda mu"
                ),
                "source": "user",
            },
            {
                "id": 2,
                "text": (
                    "omega beta gamma delta epsilon zeta eta theta iota "
                    "kappa lambda mu"
                ),
                "source": "user",
            },
        ]
        selected, _ = select_evidence_rows(rows, limit=10)
        self.assertEqual([row["id"] for row in selected], [1, 2])

    def test_dedup_preserves_order_and_negation_differences(self) -> None:
        rows = [
            {"id": 1, "text": "Alice reports to Bob", "source": "user"},
            {"id": 2, "text": "Bob reports to Alice", "source": "user"},
            {
                "id": 3,
                "text": (
                    "The user never shares the production database password "
                    "with anyone in the team"
                ),
                "source": "user",
            },
            {
                "id": 4,
                "text": (
                    "The user shares the production database password "
                    "with anyone in the team"
                ),
                "source": "user",
            },
        ]
        selected, _ = select_evidence_rows(rows, limit=10)
        self.assertEqual([row["id"] for row in selected], [1, 2, 3, 4])

    def test_pinned_rule_is_not_dropped_for_unpinned_duplicate(self) -> None:
        rows = [
            {
                "id": 1,
                "text": "Never share the production database password with anyone",
                "pinned": False,
                "source": "agent",
            },
            {
                "id": 2,
                "text": "Never share the production database password with anyone",
                "pinned": True,
                "source": "user",
            },
        ]
        selected, _ = select_evidence_rows(rows, limit=1, token_budget=8)
        self.assertEqual(selected[0]["id"], 2)
        self.assertTrue(selected[0]["pinned"])
        self.assertLessEqual(
            sum(estimate_context_tokens(row["text"]) for row in selected), 8
        )

    def test_pinned_too_large_does_not_evict_fitting_rows(self) -> None:
        twenty = " ".join(f"kata{i}" for i in range(1, 21))
        rows = [
            {"id": 1, "text": twenty, "pinned": False, "source": "user"},
            {"id": 2, "text": "alpha", "pinned": False, "source": "user"},
            {
                "id": 3,
                "text": twenty + " kata21 kata22",
                "pinned": True,
                "source": "user",
            },
        ]
        selected, stats = select_evidence_rows(rows, limit=2, token_budget=21)
        self.assertEqual([row["id"] for row in selected], [1, 2])
        self.assertLessEqual(stats["tokens"], 21)

    def test_stale_first_result_is_replaced_after_limit_fills(self) -> None:
        rows = [
            {
                "id": 1,
                "text": "Same fact text",
                "superseded_at": "2024-01-01T00:00:00+00:00",
                "superseded_by": 9,
                "source": "user",
            },
            {"id": 2, "text": "Same fact text", "source": "user"},
            {"id": 3, "text": "Other distinct fact", "source": "user"},
        ]
        selected, _ = select_evidence_rows(rows, limit=1)
        self.assertEqual([row["id"] for row in selected], [2])

    def test_search_fetches_more_candidates_for_budget_filters(self) -> None:
        self.store.add_fact(
            "SQLite SQLite SQLite database database database laporan bulanan",
            source="user",
        )
        self.store.add_fact("SQLite data", source="user")
        rows = self.store.search("SQLite", limit=1, token_budget=3)
        self.assertTrue(rows)
        self.assertEqual(rows[0]["text"], "SQLite data")

    def test_lexical_diagnostics_report_stale_and_quarantine(self) -> None:
        flagged = self.store.add_fact("Fact flagged as stale", source="user")
        self.store.record_feedback(flagged["id"], "stale")
        quarantined = self.store.add_fact(
            "Fact quarantined from use",
            source="user",
            quarantine_reason="conflict",
        )
        rows = self.store.search(
            "fact flagged stale quarantined use",
            limit=5,
            diagnostics=True,
        )
        by_id = {int(row["id"]): row for row in rows}
        self.assertTrue(by_id[flagged["id"]]["evidence"]["flagged_stale"])
        self.assertFalse(by_id[flagged["id"]]["evidence"]["valid"])
        self.assertIn(quarantined["id"], by_id)
        self.assertTrue(by_id[quarantined["id"]]["evidence"]["quarantined"])
        self.assertFalse(by_id[quarantined["id"]]["evidence"]["valid"])

    def test_tui_source_is_direct_user(self) -> None:
        self.assertEqual(evidence_source_kind("tui"), "user")

    def test_future_valid_to_is_not_reported_as_superseded(self) -> None:
        self.store.add_fact(
            "Time bound fact remains active",
            source="user",
            valid_to="2099-01-01T00:00:00+00:00",
        )
        rows = self.store.search(
            "time bound fact remains active",
            limit=5,
            diagnostics=True,
        )
        self.assertTrue(rows)
        evidence = rows[0]["evidence"]
        self.assertFalse(evidence["superseded"])
        self.assertFalse(evidence["expired"])
        self.assertTrue(evidence["valid"])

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
