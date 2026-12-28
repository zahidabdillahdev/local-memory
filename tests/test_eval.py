"""Tests for the recall evaluation harness."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from core.embeddings import EmbeddingIndex, HashEmbeddingProvider
from core.eval_recall import (
    Case,
    _has_provenance,
    _has_source_label,
    _load_cases,
    run_cases,
)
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

    def test_eval_reports_baseline_metrics_and_groups(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            db_path = Path(temp) / "memory.db"
            store = MemoryStore(db_path)
            sessions = SessionRecall(db_path)
            try:
                store.add_fact("User menyimpan plugin di ~/.hermes")
                old = store.add_fact("Pengguna memakai PostgreSQL")
                new = store.add_fact("Pengguna memakai SQLite")
                store.supersede_fact(old["id"], new["id"])
                secret = store.add_fact("Kode rahasia proyek adalah BIRU-42")
                store.forget_fact(secret["id"], hard=True)
                store.add_fact(
                    "Proyek rahasia memakai Redis",
                    scope_id="git:rahasia",
                )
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
                    Case(
                        "di mana plugin disimpan?",
                        "~/.hermes",
                        group="exact_identifier",
                    ),
                    Case(
                        "Pengguna memakai apa",
                        "SQLite",
                        group="update",
                        forbidden=("PostgreSQL",),
                    ),
                    Case(
                        "kode rahasia proyek",
                        "",
                        kind="negative",
                        group="forgetting",
                        forbidden=("BIRU-42",),
                    ),
                    Case(
                        "Redis proyek",
                        "",
                        kind="negative",
                        group="scope_isolation",
                        scope_ids=("",),
                        forbidden=("Proyek rahasia",),
                    ),
                    Case(
                        "sesi Ujian",
                        "Ujian 2026",
                        kind="session",
                        group="cross_session",
                    ),
                ],
                k=5,
                warm_latency=True,
            )
            self.assertEqual(result["recall@1"], 1.0)
            self.assertEqual(result["recall@5"], 1.0)
            self.assertEqual(result["recall@10"], 1.0)
            self.assertEqual(result["ndcg@10"], 1.0)
            self.assertEqual(result["negative_pass_rate"], 1.0)
            self.assertEqual(result["stale_hit_rate"], 0.0)
            self.assertIsNotNone(result["duplicate_rate"])
            self.assertIsNotNone(result["evidence_coverage"])
            self.assertIsNotNone(result["source_label_coverage"])
            self.assertGreater(result["tokens_per_recall"], 0.0)
            self.assertIsNotNone(result["latency_p50_ms"])
            self.assertIsNotNone(result["latency_p95_ms"])
            self.assertIsNotNone(result["warm_latency_p50_ms"])
            self.assertIsNotNone(result["warm_latency_p95_ms"])
            self.assertGreater(result["db_bytes"], 0)
            self.assertIsNotNone(result["python_peak_bytes"])
            self.assertIsNotNone(result["process_peak_rss_bytes"])
            self.assertIn("update", result["groups"])
            self.assertIn("forgetting", result["groups"])
            self.assertIn("scope_isolation", result["groups"])
            self.assertEqual(result["groups"]["forgetting"]["negative_cases"], 1)
            forgetting = next(
                row for row in result["cases"] if row["group"] == "forgetting"
            )
            self.assertTrue(forgetting["negative_pass"])
            self.assertFalse(forgetting["forbidden_hit"])
            scope_case = next(
                row for row in result["cases"] if row["group"] == "scope_isolation"
            )
            self.assertTrue(scope_case["negative_pass"])
            self.assertFalse(scope_case["forbidden_hit"])

    def test_eval_semantic_mode_uses_embedding_index(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            db_path = Path(temp) / "memory.db"
            embedder = HashEmbeddingProvider(64)
            store = MemoryStore(db_path)
            try:
                fact = store.add_fact("User menyimpan plugin di ~/.hermes")
                index = EmbeddingIndex(db_path, embedder)
                try:
                    index.upsert(
                        "fact",
                        fact["id"],
                        embedder.embed_one(fact["text"]),
                    )
                finally:
                    index.close()
            finally:
                store.close()
            result = run_cases(
                db_path,
                [Case("di mana plugin disimpan?", "~/.hermes")],
                k=5,
                embedder=embedder,
            )
            self.assertEqual(result["mode"], "semantic")
            self.assertEqual(result["recall@1"], 1.0)

    def test_provenance_requires_traceable_reference(self) -> None:
        row = {"source": "agent"}
        self.assertTrue(_has_source_label(row))
        self.assertFalse(_has_provenance(row))
        self.assertTrue(_has_provenance({"source_event_id": 7}))
        self.assertTrue(_has_provenance({"source_session_id": "s1"}))
        self.assertTrue(_has_provenance({"session_id": "s1"}))

    def test_load_cases_supports_groups_and_forbidden(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "cases.json"
            path.write_text(
                json.dumps(
                    [
                        {
                            "query": "database sekarang",
                            "expected": "SQLite",
                            "group": "update",
                            "forbidden": "PostgreSQL",
                        },
                        {
                            "query": "kode rahasia",
                            "kind": "negative",
                            "group": "forgetting",
                            "forbidden": ["BIRU-42", "MERAH-7"],
                        },
                        {"query": "tanpa expected", "group": "ignored"},
                    ]
                ),
                encoding="utf-8",
            )
            cases = _load_cases(path)
            self.assertEqual(len(cases), 2)
            self.assertEqual(cases[0].group, "update")
            self.assertEqual(cases[0].forbidden, ("PostgreSQL",))
            self.assertEqual(cases[1].kind, "negative")
            self.assertEqual(cases[1].expected, "")
            self.assertEqual(cases[1].forbidden, ("BIRU-42", "MERAH-7"))

    def test_load_cases_reads_prefetch_fields(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "cases.json"
            path.write_text(
                json.dumps(
                    [
                        {
                            "query": "local-first dependensi",
                            "expected": "local-first",
                            "kind": "prefetch",
                            "group": "prefetch_noise",
                            "prefetch_limit": 2,
                            "prefetch_relative_floor": 0.65,
                            "forbidden": ["Cat6"],
                        }
                    ]
                ),
                encoding="utf-8",
            )
            cases = _load_cases(path)
            self.assertEqual(len(cases), 1)
            self.assertEqual(cases[0].kind, "prefetch")
            self.assertEqual(cases[0].prefetch_limit, 2)
            self.assertEqual(cases[0].prefetch_relative_floor, 0.65)

    def test_eval_prefetch_kind_applies_prefetch_limit(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            db_path = Path(temp) / "memory.db"
            store = MemoryStore(db_path)
            try:
                store.add_fact("User suka kopi", category="user_pref")
                store.add_fact("User suka kopi susu", category="user_pref")
                store.add_fact("User suka kopi hitam", category="user_pref")
            finally:
                store.close()
            result = run_cases(
                db_path,
                [Case("kopi", "kopi", kind="prefetch", prefetch_limit=2)],
                k=5,
            )
            row = result["cases"][0]
            self.assertEqual(row["kind"], "prefetch")
            self.assertLessEqual(row["count"], 2)
            self.assertEqual(row["rank"], 1)

    def test_eval_prefetch_fetch_covers_large_limits(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            db_path = Path(temp) / "memory.db"
            store = MemoryStore(db_path)
            try:
                for index in range(14):
                    store.add_fact(
                        f"User suka kopi varian {index}", category="user_pref"
                    )
            finally:
                store.close()
            result = run_cases(
                db_path,
                [Case("kopi", "kopi varian", kind="prefetch", prefetch_limit=12)],
                k=5,
            )
            row = result["cases"][0]
            self.assertEqual(row["count"], 12)

    def test_eval_block_kind_matches_prefetch_block_sections(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            db_path = Path(temp) / "memory.db"
            store = MemoryStore(db_path)
            try:
                store.add_fact(
                    "Instruksi eval: selalu jawab dengan tabel",
                    category="user_pref",
                )
                target = store.add_fact("Database proyek memakai SQLite")
                store.add_observation(
                    "s1",
                    "Konflik eval: database proyek memakai MySQL",
                    conflicts_with=int(target["id"]),
                    conflict_reason="similar active fact needs review",
                )
            finally:
                store.close()
            result = run_cases(
                db_path,
                [
                    Case(
                        "preferensi tampilan",
                        "Instruksi eval",
                        kind="block",
                        group="memory_kind_profile",
                    ),
                    Case(
                        "konflik database",
                        "Konflik eval",
                        kind="block",
                        group="unknowns",
                    ),
                ],
                k=5,
            )
            self.assertEqual(result["recall@1"], 1.0)
            self.assertEqual(result["recall@5"], 1.0)
            self.assertEqual(result["groups"]["memory_kind_profile"]["cases"], 1)
            self.assertEqual(result["groups"]["unknowns"]["cases"], 1)


if __name__ == "__main__":
    unittest.main()
