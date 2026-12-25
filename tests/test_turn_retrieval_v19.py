"""Tests for MaxP turn-to-session fusion and turn-evidence prefetch."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from test_prefetch import _load_provider_module

from core.embeddings import pack_vector
from core.recall import build_prefetch_block
from core.sessions import SessionRecall
from core.store import MemoryStore


class TurnFusionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tempdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tempdir.name) / "memory.db"
        self.store = MemoryStore(self.db_path)
        self.recall = SessionRecall(self.db_path, store=self.store)

    def tearDown(self) -> None:
        self.recall.close()
        self.store.close()
        self.tempdir.cleanup()

    def set_chunk_vector(self, session_id: str, vector, model: str = "test") -> None:
        rows = self.store._conn.execute(
            "SELECT id FROM event_chunks WHERE session_id = ?",
            (session_id,),
        ).fetchall()
        with self.store._lock, self.store._conn:
            for row in rows:
                self.store._conn.execute(
                    "UPDATE event_chunks SET embedding = ?, embedding_model = ?, "
                    "embedding_dim = ? WHERE id = ?",
                    (pack_vector(vector), model, len(vector), int(row["id"])),
                )

    def test_turn_chunk_rescues_session_missing_from_summary_pool(self) -> None:
        self.recall.upsert_summary(
            "s-rescued",
            "We discussed the project.",
            title="Project chat",
            topics="project",
        )
        self.store.archive_turn(
            "s-rescued",
            "User deployed ZephyrDB 2.4 on 2024-05-01 for analytics.",
            "Noted.",
            turn_id="t1",
        )
        self.recall.upsert_summary(
            "s-neighbor",
            "We discussed ZephyrDB deployment and analytics.",
            title="ZephyrDB chat",
            topics="zephyrdb deployment",
        )
        self.set_chunk_vector("s-rescued", [1.0, 0.0])
        rows = self.recall.search_summaries_hybrid(
            "ZephyrDB deployment",
            vector_scores={"s-neighbor": 0.8},
            limit=5,
            min_match_score=0.45,
            min_vector=0.30,
            query_vector=[1.0, 0.0],
            turn_retrieval_enabled=True,
            turn_limit=40,
            turn_embedding_model="test",
        )
        self.assertTrue(rows)
        by_id = {row["session_id"]: row for row in rows}
        self.assertEqual(set(by_id), {"s-rescued", "s-neighbor"})
        rescued = by_id["s-rescued"]
        self.assertTrue(rescued["rescued_by_turn"])
        self.assertIsNotNone(rescued["best_turn_chunk"])
        self.assertIn("ZephyrDB 2.4", rescued["best_turn_chunk"]["content"])
        self.assertEqual(rescued["turn_hits"], 1)

    def test_maxp_corroboration_and_no_penalty_fallback(self) -> None:
        self.store.archive_turn(
            "s-multi",
            "ZephyrDB deployment details for the analytics cluster.",
            "We also discussed ZephyrDB replication for analytics.",
            turn_id="t1",
        )
        self.store.archive_turn(
            "s-multi",
            "Another ZephyrDB deployment note for the same analytics cluster.",
            "Noted.",
            turn_id="t2",
        )
        self.store.archive_turn(
            "s-single",
            "ZephyrDB deployment details for the analytics cluster.",
            "Noted.",
            turn_id="t3",
        )
        self.recall.upsert_summary(
            "s-multi", "ZephyrDB deployment notes.", title="Multi", topics="misc"
        )
        self.recall.upsert_summary(
            "s-single", "ZephyrDB deployment notes.", title="Single", topics="misc"
        )
        self.recall.upsert_summary(
            "s-none", "ZephyrDB deployment notes.", title="None", topics="misc"
        )
        self.set_chunk_vector("s-multi", [0.8, 0.6])
        self.set_chunk_vector("s-single", [0.8, 0.6])

        query = "ZephyrDB deployment"
        rows = self.recall.search_summaries_hybrid(
            query,
            vector_scores={},
            limit=5,
            min_match_score=0.0,
            min_vector=0.0,
            query_vector=[1.0, 0.0],
            turn_retrieval_enabled=True,
            turn_limit=40,
            turn_embedding_model="test",
        )
        by_id = {row["session_id"]: row for row in rows}
        self.assertGreater(
            by_id["s-multi"]["turn_maxp_score"],
            by_id["s-single"]["turn_maxp_score"],
        )
        self.assertGreaterEqual(by_id["s-multi"]["turn_hits"], 2)
        self.assertEqual(by_id["s-single"]["turn_hits"], 1)
        self.assertLess(by_id["s-multi"]["match_score"], 1.0)

        baseline = self.recall.search_summaries_hybrid(
            query,
            vector_scores={},
            limit=5,
            min_match_score=0.0,
            min_vector=0.0,
            query_vector=[1.0, 0.0],
            turn_retrieval_enabled=False,
        )
        baseline_by_id = {row["session_id"]: row for row in baseline}
        self.assertEqual(
            by_id["s-none"]["match_score"],
            baseline_by_id["s-none"]["match_score"],
        )
        self.assertEqual(by_id["s-none"]["turn_maxp_score"], 0.0)

    def test_gate_uses_turn_anchor_and_rejects_topical_abstention(self) -> None:
        self.store.archive_turn(
            "s-exact",
            "Lisinopril 10mg was prescribed by Dr. Smith for blood pressure.",
            "Noted.",
            turn_id="t1",
        )
        self.recall.upsert_summary(
            "s-exact",
            "We discussed a prescription.",
            title="Prescription",
            topics="health",
        )
        self.recall.upsert_summary(
            "s-topical",
            "We discussed blood pressure medication and healthy habits.",
            title="Health chat",
            topics="health",
        )
        self.set_chunk_vector("s-exact", [1.0, 0.0])
        rows = self.recall.search_summaries_hybrid(
            "What is the dosage of my Lisinopril 10mg prescription from Dr. Smith?",
            vector_scores={"s-topical": 0.45},
            limit=5,
            min_match_score=0.45,
            min_vector=0.30,
            query_vector=[1.0, 0.0],
            turn_retrieval_enabled=True,
            turn_limit=40,
            turn_embedding_model="test",
        )
        self.assertEqual([row["session_id"] for row in rows], ["s-exact"])
        self.assertGreater(rows[0]["turn_maxp_score"], 0.0)

    def test_turn_retrieval_toggle_defaults_and_coerces(self) -> None:
        module = _load_provider_module()
        self.assertTrue(module._coerce_config({})["turn_retrieval_enabled"])
        self.assertFalse(
            module._coerce_config({"turn_retrieval_enabled": False})[
                "turn_retrieval_enabled"
            ]
        )


class TurnEvidencePrefetchTests(unittest.TestCase):
    def _facts(self) -> list[dict]:
        return [
            {
                "text": f"Fact {index} " + "x" * 400,
                "category": "general",
                "created_at": "2026-01-01",
                "trust": 0.9,
            }
            for index in range(12)
        ]

    def _sessions(self, *, evidence_score: float = 0.8) -> list[dict]:
        rows = []
        for index in range(5):
            rows.append(
                {
                    "title": f"S{index}",
                    "summary": f"Summary {index} " + "y" * 300,
                    "card": (
                        f"Dates: 2024-0{index + 1}-01 | "
                        f"Entities: Project{index}"
                    ),
                    "started_at": f"2024-0{index + 1}-01T10:00:00Z",
                    "updated_at": f"2024-0{index + 1}-01T10:00:00Z",
                    "match_score": 0.90 - index * 0.02,
                    "anchor_score": 0.8,
                    "best_turn_chunk": {
                        "event_id": index,
                        "chunk_index": 0,
                        "role": "user",
                        "content": (
                            "User deployed ZephyrDB 2.4 on 2024-05-01 "
                            "for analytics. " + "z" * 400
                        ),
                        "created_at": "2024-05-01T10:00:00Z",
                        "turn_score": evidence_score,
                        "turn_vector": 0.9,
                        "turn_anchor_hits": 1.0,
                    },
                }
            )
        return rows

    def test_evidence_snippets_fit_without_displacing_sessions(self) -> None:
        block, _count = build_prefetch_block(
            self._facts(),
            self._sessions(),
            budget=6000,
            query="What version of ZephyrDB did we deploy on 2024-05-01?",
            session_limit=3,
            max_sessions=5,
        )
        self.assertLessEqual(len(block), 6000)
        for index in range(5):
            self.assertIn(f"S{index}", block)
        self.assertIn("[S0]", block)
        self.assertIn("ZephyrDB 2.4", block)

    def test_low_signal_turn_chunks_do_not_render_evidence(self) -> None:
        block, _count = build_prefetch_block(
            self._facts(),
            self._sessions(evidence_score=0.2),
            budget=6000,
            query="What version of ZephyrDB did we deploy on 2024-05-01?",
            session_limit=3,
            max_sessions=5,
        )
        self.assertNotIn("[S0]", block)


if __name__ == "__main__":
    unittest.main()