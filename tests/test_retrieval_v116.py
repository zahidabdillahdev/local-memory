"""v1.16 retrieval-arm, starvation, historical, and conflict-scale tests."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_prefetch import _load_provider_module

from core.conflict import ConflictDetector
from core.embeddings import EmbeddingIndex, HashEmbeddingProvider
from core.sessions import SessionRecall
from core.store import MemoryStore, utc_now

A_SCOPE = "git:alpha-11111111"
B_SCOPE = "git:beta-22222222"


def _provider(module, store, *, scope=A_SCOPE, sessions=None):
    provider = object.__new__(module.LocalMemoryProvider)
    provider._store = store
    provider._sessions = sessions
    provider._config = dict(module.DEFAULT_CONFIG)
    provider._config["temporal_arm_weight"] = 0.4
    provider._peer_id = "local-user"
    provider._workspace_id = "hermes"
    provider._scope_id = ""
    provider._active_scope = scope
    provider._scope_context = None
    provider._scope_auto_resolved = True
    provider._embedding_index = None
    provider._embedder = None
    return provider


class TemporalAdmissionV116Tests(unittest.TestCase):
    def test_temporal_sql_match_survives_without_query_vector(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-v116-temporal-") as tmp:
            db_path = Path(tmp) / "memory.db"
            store = MemoryStore(db_path)
            sessions = SessionRecall(db_path, store=store)
            try:
                sessions.upsert_summary(
                    "in-window",
                    "Release deployment completed for the analytics project",
                    title="Release deployment",
                    occurred_at="2026-03-12T12:00:00+00:00",
                    scope_id=A_SCOPE,
                )
                sessions.upsert_summary(
                    "out-window",
                    "Unrelated old billing migration",
                    title="Billing migration",
                    occurred_at="2025-01-01T00:00:00+00:00",
                    scope_id=A_SCOPE,
                )
                stats: dict = {}
                rows = sessions.search_summaries_hybrid(
                    "what happened last week",
                    vector_scores=None,
                    limit=3,
                    scope_ids=["", A_SCOPE],
                    min_match_score=0.45,
                    min_vector=0.30,
                    temporal_arm_weight=0.4,
                    temporal_reference="2026-03-15T00:00:00+00:00",
                    stats_out=stats,
                )
                self.assertTrue(rows)
                self.assertEqual(rows[0]["session_id"], "in-window")
                self.assertNotIn(
                    "out-window",
                    {row["session_id"] for row in rows},
                )
                self.assertEqual(stats.get("temporal_window"), "last week")
            finally:
                sessions.close()
                store.close()


class FactMultilingualV116Tests(unittest.TestCase):
    def test_fact_level_fallback_admits_cross_lingual_vector(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-v116-multilingual-") as tmp:
            store = MemoryStore(Path(tmp) / "memory.db")
            try:
                fact = store.add_fact(
                    "Project database uses PostgreSQL for orders",
                    category="project",
                    scope_id=A_SCOPE,
                    importance=0.9,
                )
                fact_id = int(fact["id"])
                kwargs = dict(
                    vector_scores={str(fact_id): 0.32},
                    limit=3,
                    scope_ids=["", A_SCOPE],
                    min_match_score=0.45,
                    min_vector=0.45,
                )
                baseline = store.search_hybrid(
                    "PostgreSQL untuk data proyek ini", **kwargs
                )
                self.assertEqual(baseline, [])

                fallback = store.search_hybrid(
                    "PostgreSQL untuk data proyek ini",
                    multilingual_fallback=True,
                    multilingual_min_vector=0.36,
                    multilingual_min_match=0.37,
                    multilingual_high_vector=0.40,
                    multilingual_high_vector_match=0.30,
                    multilingual_lexical_floor=0.40,
                    multilingual_lexical_min_vector=0.30,
                    multilingual_candidate_match=0.20,
                    multilingual_candidate_vector=0.05,
                    stats_out={},
                    **kwargs,
                )
                self.assertEqual([int(row["id"]) for row in fallback], [fact_id])

                # The final multilingual evidence gate must score the ranked
                # top-K, not insertion-ordered candidate rows.  The relevant
                # fact is inserted last and therefore used to be dropped when
                # lower-vector decoys occupied the first three slots.
                for number in range(3):
                    store.add_fact(
                        f"Noise project fact {number}",
                        category="project",
                        scope_id=A_SCOPE,
                        importance=1.0,
                        trust=1.0,
                    )
                timezone = store.add_fact(
                    "User's timezone is Asia/Jakarta",
                    category="project",
                    scope_id=A_SCOPE,
                )
                timezone_id = int(timezone["id"])
                decoys = {
                    str(int(row["id"])): 0.20
                    for row in store.list_active_facts(
                        scope_ids=["", A_SCOPE], limit=50
                    )
                    if "Noise project fact" in str(row["text"])
                }
                decoys[str(timezone_id)] = 0.56
                ranked = store.search_hybrid(
                    "zona waktu saya apa",
                    vector_scores=decoys,
                    limit=1,
                    scope_ids=["", A_SCOPE],
                    min_match_score=0.45,
                    min_vector=0.30,
                    multilingual_fallback=True,
                    multilingual_min_vector=0.36,
                    multilingual_min_match=0.37,
                    multilingual_high_vector=0.40,
                    multilingual_high_vector_match=0.10,
                    multilingual_candidate_match=0.20,
                    multilingual_candidate_vector=0.05,
                )
                self.assertEqual([int(row["id"]) for row in ranked], [timezone_id])
            finally:
                store.close()


class HistoricalRankingV116Tests(unittest.TestCase):
    def test_include_superseded_excludes_trash(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-v116-historical-") as tmp:
            store = MemoryStore(Path(tmp) / "memory.db")
            try:
                old = store.add_fact(
                    "PostgreSQL database old version",
                    category="project",
                    scope_id=A_SCOPE,
                )
                active = store.add_fact(
                    "PostgreSQL database current version",
                    category="project",
                    scope_id=A_SCOPE,
                    supersedes_id=int(old["id"]),
                )
                trashed = store.add_fact(
                    "PostgreSQL database trash-only fact",
                    category="project",
                    scope_id=A_SCOPE,
                )
                store.forget_fact(int(trashed["id"]))
                rows = store.search(
                    "PostgreSQL database",
                    scope_ids=["", A_SCOPE],
                    include_superseded=True,
                    limit=10,
                )
                ids = {int(row["id"]) for row in rows}
                self.assertIn(int(active["id"]), ids)
                self.assertIn(int(old["id"]), ids)
                self.assertNotIn(int(trashed["id"]), ids)
            finally:
                store.close()

    def test_retired_facts_are_relevance_ranked_not_blindly_prepended(self) -> None:
        module = _load_provider_module()
        with tempfile.TemporaryDirectory(prefix="lm-v116-historical-rank-") as tmp:
            store = MemoryStore(Path(tmp) / "memory.db")
            try:
                old = store.add_fact(
                    "PostgreSQL legacy configuration note",
                    category="project",
                    scope_id=A_SCOPE,
                    importance=0.1,
                )
                active = store.add_fact(
                    "PostgreSQL current project database",
                    category="project",
                    scope_id=A_SCOPE,
                    supersedes_id=int(old["id"]),
                    importance=0.9,
                )
                irrelevant = store.add_fact(
                    "User prefers blue notebooks",
                    category="user_pref",
                    importance=0.9,
                )
                provider = _provider(module, store, sessions=None)
                facts = [
                    {"id": int(irrelevant["id"]), "text": irrelevant["text"],
                     "match_score": 0.05, "importance": 0.9},
                    {"id": int(active["id"]), "text": active["text"],
                     "match_score": 0.90, "importance": 0.9},
                ]
                merged = provider._with_historical_facts(
                    facts,
                    "PostgreSQL previously",
                    limit=5,
                    read_scope={"scope_ids": ["", A_SCOPE]},
                )
                self.assertEqual(int(merged[0]["id"]), int(active["id"]))
                self.assertEqual(int(merged[-1]["id"]), int(irrelevant["id"]))
            finally:
                store.close()


class SemanticStarvationV116Tests(unittest.TestCase):
    def test_scope_filters_before_vector_topk(self) -> None:
        module = _load_provider_module()
        with tempfile.TemporaryDirectory(prefix="lm-v116-starve-") as tmp:
            db_path = Path(tmp) / "memory.db"
            store = MemoryStore(db_path)
            embedder = HashEmbeddingProvider(128)
            index = EmbeddingIndex(db_path, embedder)
            try:
                for number in range(12):
                    fact = store.add_fact(
                        f"Shared database vector fact {number}",
                        category="project",
                        scope_id=B_SCOPE,
                    )
                    index.upsert(
                        "fact", int(fact["id"]), embedder.embed_one(fact["text"])
                    )
                own = store.add_fact(
                    "Shared database vector fact",
                    category="project",
                    scope_id=A_SCOPE,
                )
                index.upsert(
                    "fact", int(own["id"]), embedder.embed_one(own["text"])
                )
                trashed = store.add_fact(
                    "Shared database vector fact trashed",
                    category="project",
                    scope_id=A_SCOPE,
                )
                index.upsert(
                    "fact", int(trashed["id"]), embedder.embed_one(trashed["text"])
                )
                store.forget_fact(int(trashed["id"]))

                provider = _provider(module, store, sessions=None)
                provider._embedding_index = index
                provider._embedder = embedder
                scores = provider._embedding_scores(
                    "fact",
                    embedder.embed_one("Shared database vector fact"),
                    limit=1,
                )
                self.assertEqual(list(scores), [str(own["id"])])
            finally:
                index.close()
                store.close()


    def test_summary_scope_filters_before_vector_topk(self) -> None:
        module = _load_provider_module()
        with tempfile.TemporaryDirectory(prefix="lm-v116-summary-starve-") as tmp:
            db_path = Path(tmp) / "memory.db"
            store = MemoryStore(db_path)
            sessions = SessionRecall(db_path, store=store)
            embedder = HashEmbeddingProvider(128)
            index = EmbeddingIndex(db_path, embedder)
            try:
                for number in range(12):
                    session_id = f"beta-{number}"
                    sessions.upsert_summary(
                        session_id,
                        f"Shared summary vector fact {number}",
                        title=f"Beta summary {number}",
                        scope_id=B_SCOPE,
                    )
                    index.upsert(
                        "summary",
                        session_id,
                        embedder.embed_one(f"Shared summary vector fact {number}"),
                    )
                sessions.upsert_summary(
                    "alpha",
                    "Shared summary vector fact",
                    title="Alpha summary",
                    scope_id=A_SCOPE,
                )
                index.upsert(
                    "summary",
                    "alpha",
                    embedder.embed_one("Shared summary vector fact"),
                )
                provider = _provider(module, store, sessions=sessions)
                provider._embedding_index = index
                provider._embedder = embedder
                scores = provider._embedding_scores(
                    "summary",
                    embedder.embed_one("Shared summary vector fact"),
                    limit=1,
                )
                self.assertEqual(list(scores), ["alpha"])
            finally:
                index.close()
                sessions.close()
                store.close()


class ConflictScaleV116Tests(unittest.TestCase):
    def test_conflict_candidates_beyond_oldest_thousand(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-v116-conflict-") as tmp:
            store = MemoryStore(Path(tmp) / "memory.db")
            embedder = HashEmbeddingProvider(256)
            index = EmbeddingIndex(store.db_path, embedder)
            try:
                now = utc_now()
                rows = [
                    (
                        "project",
                        "local-user",
                        "hermes",
                        A_SCOPE,
                        f"Historical noise fact number {index}",
                        "",
                        0.3,
                        0.5,
                        0.5,
                        now,
                        "test",
                        now,
                        now,
                        now,
                        now,
                    )
                    for index in range(1200)
                ]
                with store._conn:
                    store._conn.executemany(
                        """
                        INSERT INTO facts (
                            category, peer_id, workspace_id, scope_id, text,
                            keywords, importance, confidence, trust, valid_from,
                            source, created_at, updated_at, occurred_at, learned_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        rows,
                    )
                target = store.add_fact(
                    "Project database is PostgreSQL",
                    category="project",
                    scope_id=A_SCOPE,
                    importance=0.8,
                )
                target_id = int(target["id"])
                self.assertGreater(target_id, 1000)
                index.upsert(
                    "fact", target_id, embedder.embed_one(target["text"])
                )
                detector = ConflictDetector(
                    store,
                    embedder=embedder,
                    embeddings=index,
                    config={},
                )
                decision = detector.detect(
                    "Project database is MySQL",
                    category="project",
                    peer_id="local-user",
                    workspace_id="hermes",
                    scope_id=A_SCOPE,
                )
                self.assertEqual(decision.action, "supersede")
                self.assertEqual(decision.fact_id, target_id)

                complement = detector.detect(
                    "Project uses Redis for cache",
                    category="project",
                    peer_id="local-user",
                    workspace_id="hermes",
                    scope_id=A_SCOPE,
                )
                self.assertNotEqual(complement.action, "supersede")
            finally:
                index.close()
                store.close()


if __name__ == "__main__":
    unittest.main()
