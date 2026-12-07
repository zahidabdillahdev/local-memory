import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.store import MemoryStore, looks_like_secret, query_terms, redact_secrets


class MemoryStoreTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tempdir = tempfile.TemporaryDirectory()
        self.path = Path(self.tempdir.name) / "memory.db"
        self.store = MemoryStore(self.path)

    def tearDown(self) -> None:
        self.store.close()
        self.tempdir.cleanup()

    def test_add_and_search_indonesian(self) -> None:
        result = self.store.add_fact(
            "User suka warna biru",
            category="user_pref",
            keywords=["warna", "biru"],
        )
        self.assertEqual(result["status"], "created")
        rows = self.store.search("warna favorit User")
        self.assertEqual(rows[0]["id"], result["id"])
        self.assertIn("biru", rows[0]["text"])

    def test_duplicate_add_is_idempotent(self) -> None:
        first = self.store.add_fact("User memakai Hermes di Mac")
        second = self.store.add_fact("User memakai Hermes di Mac")
        self.assertEqual(second["status"], "duplicate")
        self.assertEqual(first["id"], second["id"])
        self.assertEqual(self.store.stats()["facts_active"], 1)

    def test_supersede_hides_old_fact(self) -> None:
        old = self.store.add_fact("User tinggal di Jakarta")
        new = self.store.add_fact(
            "User tinggal di Bandung", supersedes_id=old["id"]
        )
        self.assertEqual(new["status"], "superseded")
        rows = self.store.search("tinggal")
        self.assertEqual([row["id"] for row in rows], [new["id"]])

    def test_similar_fact_detection_ignores_identity_words(self) -> None:
        first = self.store.add_fact("User suka warna biru")
        hit = self.store.find_similar_fact("Saya suka warna biru")
        self.assertIsNotNone(hit)
        assert hit is not None
        self.assertEqual(hit["id"], first["id"])
        self.assertGreaterEqual(hit["similarity"], 0.8)

    def test_negated_preference_is_not_a_duplicate(self) -> None:
        self.store.add_fact("User suka kopi")
        self.assertIsNone(self.store.find_similar_fact("Aku tidak suka kopi"))

    def test_soft_and_hard_forget(self) -> None:
        soft = self.store.add_fact("Rahasia proyek adalah kopi")
        retired = self.store.forget_fact(soft["id"])
        self.assertEqual(self.store.search("rahasia"), [])
        self.assertEqual(retired["status"], "forgotten")
        self.assertEqual(retired["text"], "Rahasia proyek adalah kopi")
        self.assertEqual(list(retired)[:3], ["status", "id", "text"])

        hard = self.store.add_fact("Fakta sementara untuk dihapus")
        deleted = self.store.forget_fact(hard["id"], hard=True)
        self.assertEqual(self.store.stats()["facts_active"], 0)
        self.assertEqual(self.store.stats()["facts_total"], 1)
        self.assertEqual(deleted["status"], "hard_deleted")
        self.assertEqual(deleted["text"], "Fakta sementara untuk dihapus")
        self.assertEqual(list(deleted)[:3], ["status", "id", "text"])

    def test_event_archive_is_deduplicated(self) -> None:
        messages = [
            {"role": "user", "content": "Halo"},
            {"role": "assistant", "content": "Hai"},
        ]
        first = self.store.archive_events("s1", messages, turn_id="t1")
        second = self.store.archive_events("s1", messages, turn_id="t1")
        self.assertEqual(first, 2)
        self.assertEqual(second, 0)
        self.assertEqual(self.store.stats()["events"], 2)

    def test_archive_redacts_secret(self) -> None:
        self.store.archive_turn(
            "s1", "API_KEY=sk-abcdefghijklmnop", "Baik"
        )
        with self.store._lock:
            row = self.store._conn.execute(
                "SELECT content FROM events WHERE role = 'user'"
            ).fetchone()
        self.assertIn("[REDACTED]", row["content"])

    def test_fact_secret_is_refused(self) -> None:
        self.assertTrue(looks_like_secret("API_KEY=sk-abcdefghijklmnop"))
        with self.assertRaises(ValueError):
            self.store.add_fact("API_KEY=sk-abcdefghijklmnop")

    def test_redaction_and_terms_helpers(self) -> None:
        text = "token=abc123456789 and password=hunter2"
        self.assertIn("[REDACTED]", redact_secrets(text))
        self.assertEqual(query_terms("yang dan User suka biru"), ["user", "suka", "biru"])

    def test_search_includes_source(self) -> None:
        self.store.add_fact("Fakta dengan sumber", source="builtin-memory")
        rows = self.store.search("fakta sumber")
        self.assertEqual(rows[0]["source"], "builtin-memory")


    def test_derive_keywords_and_automatic_fallback(self) -> None:
        from core.store import derive_keywords

        keywords = derive_keywords(
            "laptop 16GB macOS gateway dashboard", "general"
        )
        self.assertIn("laptop", keywords)
        self.assertIn("macos", keywords)
        fact_id = self.store.add_fact("laptop 16GB macOS gateway")["id"]
        fact = self.store.get_fact(fact_id)
        self.assertTrue(fact["keywords"])
        self.assertIn("laptop", fact["keywords"])

    def test_update_keywords_refreshes_fts(self) -> None:
        fact_id = self.store.add_fact("Client expert writer on Project Alpha")["id"]
        self.store.update_keywords(
            fact_id, "client project alpha rate gaji honor recorder"
        )
        rows = self.store.search("gaji", limit=5)
        self.assertEqual([row["id"] for row in rows], [fact_id])
        fact = self.store.get_fact(fact_id)
        self.assertIn("recorder", fact["keywords"])


    def test_recall_metrics_ring_buffer_and_stats(self) -> None:
        for index in range(5):
            self.store.record_recall_metric(
                "prefetch",
                f"query {index}",
                latency_ms=float(index * 10),
                candidates=5,
                passed=2,
                gate_dropped=3,
                top_score=0.5,
                injected=1,
                facts=1,
                mode="hybrid",
                max_rows=3,
            )
        stats = self.store.recall_metrics_stats(max_rows=3)
        self.assertEqual(stats["count"], 3)
        self.assertGreaterEqual(stats["latency_ms_p50"], 20.0)
        self.assertEqual(stats["avg_candidates"], 5.0)
        self.assertEqual(self.store.stats()["recall_metrics"], 3)

    def test_reinforce_fact_bumps_recall_and_caps_importance(self) -> None:
        fact = self.store.add_fact(
            "User memakai Zed",
            category="tool",
            importance=0.99,
        )["id"]
        first = self.store.reinforce_fact(fact, importance_bump=0.05)
        second = self.store.reinforce_fact(fact, importance_bump=0.05)
        self.assertEqual(first["status"], "reinforced")
        self.assertEqual(first["recall_count"], 1)
        self.assertEqual(second["recall_count"], 2)
        self.assertEqual(second["importance"], 1.0)

    def test_recall_metrics_track_cold_and_warm_latency(self) -> None:
        self.store.record_recall_metric(
            "prefetch", "cold query", latency_ms=1000.0, cold=True
        )
        self.store.record_recall_metric(
            "prefetch", "warm query", latency_ms=10.0, cold=False
        )
        stats = self.store.recall_metrics_stats()
        self.assertEqual(stats["cold_runs"], 1)
        self.assertEqual(stats["warm_latency_ms_p50"], 10.0)

    def test_hybrid_search_reports_diagnostics(self) -> None:
        fact_id = self.store.add_fact("User likes green")["id"]
        diag = {}
        rows = self.store.search_hybrid(
            "green",
            vector_scores={str(fact_id): 0.8},
            min_match_score=0.1,
            min_vector=0.3,
            stats_out=diag,
        )
        self.assertEqual([row["id"] for row in rows], [fact_id])
        self.assertGreaterEqual(diag["candidates"], 1)
        self.assertGreaterEqual(diag["passed"], 1)
        self.assertGreaterEqual(diag["top_score"], 0.1)

    def test_stats_shape(self) -> None:
        self.store.add_fact("Fakta satu", category="project")
        stats = self.store.stats()
        self.assertEqual(stats["facts_active"], 1)
        self.assertTrue(Path(stats["db_path"]).exists())
        self.assertGreaterEqual(stats["db_bytes"], 0)
        self.assertEqual(stats["categories"][0]["category"], "project")

    def test_stats_split_builtin_and_dynamic(self) -> None:
        self.store.add_fact(
            "User prefers dark mode", source="builtin-import", category="user_pref"
        )
        dynamic_id = self.store.add_fact(
            "User sedang belajar Rust", source="agent", category="project"
        )["id"]
        self.store.forget_fact(dynamic_id)
        stats = self.store.stats()
        self.assertEqual(stats["facts_total"], 2)
        self.assertEqual(stats["facts_active"], 1)
        self.assertEqual(stats["facts_retired"], 1)
        self.assertEqual(stats["facts_builtin_mirrors"], 1)
        self.assertEqual(stats["facts_dynamic"], 0)
        self.assertTrue(Path(stats["db_path"]).exists())
        self.assertGreaterEqual(stats["db_bytes"], 0)
        self.assertIn("events", stats)
        self.assertIn("embeddings", stats)
        self.assertIn("jobs_queued", stats)
        self.assertIn("observations_candidate", stats)
        self.assertIn("consolidation_runs", stats)
        self.assertIn("representations", stats)

    def test_profile_intent_uses_lower_match_floor(self) -> None:
        fact_id = self.store.add_fact("25.", category="user_pref")["id"]
        # Vector 0.328 and a hybrid score around 0.36 would fail the normal
        # 0.45 injection gate, but should be allowed for an explicit profile
        # question.
        rows = self.store.search_hybrid(
            "Siapa pacar User?",
            vector_scores={str(fact_id): 0.328},
            min_match_score=0.45,
            min_vector=0.30,
            user_pref_min_vector=0.45,
            profile_intent=True,
            profile_min_match_score=0.20,
        )
        self.assertEqual([row["id"] for row in rows], [fact_id])
        self.assertEqual(
            self.store.search_hybrid(
                "Siapa pacar User?",
                vector_scores={str(fact_id): 0.328},
                min_match_score=0.45,
                min_vector=0.30,
                user_pref_min_vector=0.45,
                profile_intent=False,
            ),
            [],
        )

    def test_relevance_gate_drops_weak_general_fact(self) -> None:
        fact_id = self.store.add_fact("Wants deep AI mastery for Indonesia.")["id"]
        self.assertEqual(
            self.store.search_hybrid(
                "siapa presiden Indonesia?",
                vector_scores={str(fact_id): 0.20},
                min_match_score=0.45,
                min_vector=0.30,
            ),
            [],
        )
        self.assertEqual(
            self.store.search_hybrid(
                "apa target jangka panjang?",
                vector_scores={str(fact_id): 1.0},
                min_match_score=0.45,
                min_vector=0.30,
            )[0]["id"],
            fact_id,
        )

    def test_relevance_gate_drops_weak_user_pref_and_honors_profile_intent(self) -> None:
        fact_id = self.store.add_fact(
            "User likes coffee", category="user_pref"
        )["id"]
        weak = {str(fact_id): 0.2}
        self.assertEqual(
            self.store.search_hybrid(
                "presiden Indonesia",
                vector_scores=weak,
                min_match_score=0.45,
                profile_intent=False,
            ),
            [],
        )
        self.assertEqual(
            self.store.search_hybrid(
                "apa preferensi user?",
                vector_scores={str(fact_id): 0.6},
                min_match_score=0.45,
                profile_intent=True,
            )[0]["id"],
            fact_id,
        )


if __name__ == "__main__":
    unittest.main()
