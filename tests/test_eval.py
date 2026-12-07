"""Smoke test for the small recall evaluation harness."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from core.eval_recall import Case, run_cases
from core.sessions import SessionRecall
from core.store import MemoryStore


class EvalTests(unittest.TestCase):
    def test_eval_scores_a_known_fact_and_summary(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            db_path = Path(temp) / "memory.db"
            store = MemoryStore(db_path)
            sessions = SessionRecall(db_path)
            try:
                store.add_fact("User menyimpan plugin di ~/.hermes")
                sessions.upsert_summary(
                    "s1",
                    "Sesi membahas Ujian 2026",
                    title="Ujian 2026",
                    topics="ujian",
                )
            finally:
                sessions.close()
                store.close()

            result = run_cases(
                db_path,
                [
                    Case("di mana plugin disimpan?", "~/.hermes"),
                    Case("sesi Ujian", "Ujian 2026", kind="session"),
                ],
                k=5,
            )
            self.assertEqual(result["recall@1"], 1.0)
            self.assertEqual(result["mrr"], 1.0)


if __name__ == "__main__":
    unittest.main()
