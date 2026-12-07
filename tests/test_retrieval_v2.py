"""Unit tests for Retrieval v2 cards, fusion, gates, and runtime contract."""

from __future__ import annotations

import importlib.util
import sqlite3
import sys
import tempfile
import threading
import types
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import core.runtime as runtime
from core.recall import build_prefetch_block, select_sessions_for_prefetch
from core.retrieval import (
    anchor_coverage,
    answer_type_satisfied,
    evidence_coverage,
    extract_query_anchors,
    is_advice_query,
    query_coverage,
)
from core.sessions import SessionRecall
from core.store import MemoryStore
from core.summarization import (
    MAX_CARD_CHARS,
    build_session_card,
    build_session_index_text,
)

OLD_SUMMARY_SCHEMA = """
CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE session_summaries (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id    TEXT NOT NULL UNIQUE,
    title         TEXT NOT NULL DEFAULT '',
    summary       TEXT NOT NULL,
    topics        TEXT NOT NULL DEFAULT '',
    message_count INTEGER NOT NULL DEFAULT 0,
    started_at    TEXT,
    ended_at      TEXT,
    updated_at    TEXT NOT NULL,
    source        TEXT NOT NULL DEFAULT 'auto'
);
CREATE VIRTUAL TABLE session_summaries_fts USING fts5(
    title, summary, topics,
    content='session_summaries', content_rowid='id',
    tokenize='unicode61 remove_diacritics 2'
);
CREATE TRIGGER session_summaries_fts_ai AFTER INSERT ON session_summaries BEGIN
    INSERT INTO session_summaries_fts(rowid, title, summary, topics)
    VALUES (new.id, new.title, new.summary, new.topics);
END;
CREATE TRIGGER session_summaries_fts_ad AFTER DELETE ON session_summaries BEGIN
    INSERT INTO session_summaries_fts(session_summaries_fts, rowid, title, summary, topics)
    VALUES ('delete', old.id, old.title, old.summary, old.topics);
END;
CREATE TRIGGER session_summaries_fts_au AFTER UPDATE ON session_summaries BEGIN
    INSERT INTO session_summaries_fts(session_summaries_fts, rowid, title, summary, topics)
    VALUES ('delete', old.id, old.title, old.summary, old.topics);
    INSERT INTO session_summaries_fts(rowid, title, summary, topics)
    VALUES (new.id, new.title, new.summary, new.topics);
END;
"""


def _load_provider_module():
    if "agent.memory_provider" not in sys.modules:
        agent = types.ModuleType("agent")
        memory_provider = types.ModuleType("agent.memory_provider")

        class MemoryProvider:
            pre_compress_checkpoint_api_version = 2

        class RecallStatus:
            def __init__(self, label: str, count: int) -> None:
                self.label = label
                self.count = count

        def is_trivial_prompt(text: str) -> bool:
            return False

        def spawn_context_thread(fn, name=None, args=()):
            return threading.Thread(target=fn, args=args, name=name, daemon=True)

        memory_provider.MemoryProvider = MemoryProvider
        memory_provider.RecallStatus = RecallStatus
        memory_provider.is_trivial_prompt = is_trivial_prompt
        memory_provider.spawn_context_thread = spawn_context_thread
        sys.modules["agent"] = agent
        sys.modules["agent.memory_provider"] = memory_provider

    path = Path(__file__).resolve().parents[1] / "__init__.py"
    spec = importlib.util.spec_from_file_location(
        "local_memory_retrieval_v2_test",
        path,
        submodule_search_locations=[str(path.parent)],
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules["local_memory_retrieval_v2_test"] = module
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


class Schema11CardTests(unittest.TestCase):
    def test_schema_10_to_11_preserves_rows_and_indexes_card(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            db_path = Path(temp) / "old.db"
            conn = sqlite3.connect(db_path)
            conn.executescript(OLD_SUMMARY_SCHEMA)
            conn.execute(
                "INSERT INTO session_summaries "
                "(session_id, title, summary, topics, updated_at) "
                "VALUES (?, ?, ?, ?, ?)",
                (
                    "old-1",
                    "Legacy session",
                    "We used PostgreSQL 16 on 2024-05-01",
                    "postgres",
                    "2024-05-01T00:00:00+00:00",
                ),
            )
            conn.commit()
            conn.close()

            store = MemoryStore(db_path)
            try:
                self.assertEqual(
                    store._conn.execute("PRAGMA user_version").fetchone()[0], 21
                )
                columns = {
                    row["name"]
                    for row in store._conn.execute(
                        "PRAGMA table_info(session_summaries)"
                    )
                }
                self.assertIn("card", columns)
            finally:
                store.close()

            recall = SessionRecall(db_path)
            try:
                row = recall.get_summary("old-1")
                self.assertIsNotNone(row)
                assert row is not None
                self.assertEqual(row["summary"], "We used PostgreSQL 16 on 2024-05-01")
                self.assertIn("PostgreSQL", row["card"])
                self.assertIn("2024-05-01", row["card"])
                fts_columns = {
                    item["name"]
                    for item in recall._conn.execute(
                        "PRAGMA table_info(session_summaries_fts)"
                    )
                }
                self.assertIn("card", fts_columns)
                self.assertEqual(
                    [r["session_id"] for r in recall.search_summaries("PostgreSQL")],
                    ["old-1"],
                )
                self.assertEqual(
                    [r["session_id"] for r in recall.search_summaries("2024-05-01")],
                    ["old-1"],
                )
            finally:
                recall.close()


class CardBuilderTests(unittest.TestCase):
    def test_card_is_deterministic_and_preserves_concrete_anchors(self) -> None:
        events = [
            {
                "role": "user",
                "content": (
                    "On 2024-05-01 User switched from PostgreSQL 15.2 to "
                    "PostgreSQL 16.3 because he prefers faster queries. "
                    "Budget was $250."
                ),
                "created_at": "2024-05-01T10:30:00+00:00",
            },
            {
                "role": "assistant",
                "content": "We can migrate the analytics database.",
            },
            {
                "role": "user",
                "content": "What version should I use for the new project?",
            },
        ]
        first = build_session_card(
            title="Database upgrade",
            summary="We discussed the migration.",
            topics="postgres database",
            events=events,
        )
        second = build_session_card(
            title="Database upgrade",
            summary="We discussed the migration.",
            topics="postgres database",
            events=events,
        )
        self.assertEqual(first, second)
        self.assertLessEqual(len(first), MAX_CARD_CHARS)
        self.assertIn("2024-05-01", first)
        self.assertIn("User", first)
        self.assertIn("PostgreSQL", first)
        self.assertIn("15.2", first)
        self.assertIn("16.3", first)
        self.assertIn("$250", first)
        self.assertIn("prefer", first.lower())
        self.assertIn("What version", first)

        index_text = build_session_index_text(
            "Database upgrade", first, "We discussed the migration."
        )
        self.assertTrue(index_text.startswith("Database upgrade\n"))
        self.assertIn(first, index_text)


class HybridRetrievalTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tempdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tempdir.name) / "memory.db"
        self.store = MemoryStore(self.db_path)
        self.recall = SessionRecall(self.db_path)

    def tearDown(self) -> None:
        self.recall.close()
        self.store.close()
        self.tempdir.cleanup()

    def test_rrf_and_exact_anchor_boost_beat_generic_semantic_neighbor(self) -> None:
        self.recall.upsert_summary(
            "s-generic",
            "We discussed database setup and performance.",
            title="Database chat",
            topics="database",
        )
        self.recall.upsert_summary(
            "s-entity",
            "We migrated PostgreSQL 16 on 2024-05-01 for analytics.",
            title="PostgreSQL migration",
            topics="postgres",
        )
        rows = self.recall.search_summaries_hybrid(
            "How do I fix PostgreSQL 16 migration on 2024-05-01?",
            vector_scores={"s-generic": 0.85, "s-entity": 0.45},
            limit=5,
            min_match_score=0.45,
            min_vector=0.30,
        )
        self.assertTrue(rows)
        self.assertEqual(rows[0]["session_id"], "s-entity")
        self.assertGreater(rows[0]["anchor_score"], 0.0)
        self.assertGreater(rows[0]["rrf_score"], 0.0)

    def test_signal_gate_rejects_topical_only_abstention(self) -> None:
        self.recall.upsert_summary(
            "s-topical",
            "We discussed blood pressure medication and healthy habits.",
            title="Health chat",
            topics="health",
        )
        self.recall.upsert_summary(
            "s-exact",
            "Lisinopril 10mg was prescribed by Dr. Smith for blood pressure.",
            title="Prescription",
            topics="lisinopril",
        )
        rows = self.recall.search_summaries_hybrid(
            "What is the dosage of my Lisinopril 10mg prescription from Dr. Smith?",
            vector_scores={"s-topical": 0.45, "s-exact": 0.40},
            limit=5,
            min_match_score=0.45,
            min_vector=0.30,
        )
        self.assertEqual([row["session_id"] for row in rows], ["s-exact"])

    def test_fact_search_uses_same_rrf_and_anchor_design(self) -> None:
        generic = self.store.add_fact("Database performance tuning") ["id"]
        exact = self.store.add_fact(
            "PostgreSQL 16 migration on 2024-05-01 for analytics"
        )["id"]
        rows = self.store.search_hybrid(
            "PostgreSQL 16 migration 2024-05-01",
            vector_scores={str(generic): 0.80, str(exact): 0.40},
            limit=5,
            min_match_score=0.45,
            min_vector=0.30,
        )
        self.assertTrue(rows)
        self.assertEqual(rows[0]["id"], exact)
        self.assertGreater(rows[0]["anchor_score"], 0.0)

        topical = self.store.add_fact(
            "We talked about blood pressure and healthy habits"
        )["id"]
        specific = self.store.add_fact(
            "Lisinopril 10mg was prescribed by Dr. Smith"
        )["id"]
        gated = self.store.search_hybrid(
            "What is the dosage of my Lisinopril 10mg prescription from Dr. Smith?",
            vector_scores={str(topical): 0.45, str(specific): 0.40},
            limit=5,
            min_match_score=0.45,
            min_vector=0.30,
        )
        self.assertEqual([row["id"] for row in gated], [specific])


class PrefetchBudgetTests(unittest.TestCase):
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

    def _sessions(self) -> list[dict]:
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
                }
            )
        return rows

    def test_session_budget_is_reserved_with_twelve_long_facts(self) -> None:
        block, _count = build_prefetch_block(
            self._facts(),
            self._sessions(),
            budget=6000,
            query="How many projects were started before and after 2024?",
            session_limit=3,
            max_sessions=5,
        )
        self.assertLessEqual(len(block), 6000)
        self.assertIn("Historical session summaries (may be outdated):", block)
        self.assertIn("Anchors:", block)
        self.assertGreaterEqual(block.count("Anchors:"), 1)

    def test_adaptive_expansion_uses_five_for_aggregation_intent(self) -> None:
        block, _count = build_prefetch_block(
            self._facts(),
            self._sessions(),
            budget=6000,
            query="How many projects were started before and after 2024?",
            session_limit=3,
            max_sessions=5,
        )
        self.assertEqual(block.count("Anchors:"), 5)

    def test_generic_query_expands_only_for_clean_high_signal_ranks(self) -> None:
        sessions = self._sessions()
        sessions[3]["match_score"] = 0.50
        sessions[4]["match_score"] = 0.40
        selected = select_sessions_for_prefetch(
            sessions,
            query="Tell me about the project",
            session_limit=3,
            max_sessions=5,
        )
        self.assertEqual([row["title"] for row in selected], ["S0", "S1", "S2"])

        sessions[3]["match_score"] = 0.85
        sessions[4]["match_score"] = 0.80
        selected = select_sessions_for_prefetch(
            sessions,
            query="Tell me about the project",
            session_limit=3,
            max_sessions=5,
        )
        self.assertEqual(len(selected), 5)

    def test_unused_session_budget_flows_back_to_facts(self) -> None:
        sessions = self._sessions()[:1]
        block, _count = build_prefetch_block(
            self._facts(),
            sessions,
            budget=6000,
            query="Tell me about the project",
            session_limit=3,
            max_sessions=5,
        )
        self.assertLessEqual(len(block), 6000)
        self.assertIn("Anchors:", block)
        self.assertGreater(block.count("[general]"), 8)


class RuntimeContractTests(unittest.TestCase):
    def test_on_pre_compress_skips_compressed_summary_messages(self) -> None:
        module = _load_provider_module()
        with tempfile.TemporaryDirectory() as temp:
            store = MemoryStore(Path(temp) / "memory.db")
            try:
                provider = object.__new__(module.LocalMemoryProvider)
                provider._store = store
                provider._session_id = "s1"
                provider._peer_id = "local-user"
                provider._workspace_id = "hermes"
                provider._scope_id = ""
                messages = [
                    {"role": "user", "content": "raw question"},
                    {"role": "assistant", "content": "raw answer"},
                    {
                        "role": "system",
                        "content": "derived summary",
                        "_compressed_summary": True,
                    },
                    {
                        "role": "system",
                        "content": "derived metadata summary",
                        "metadata": {"type": "compressed_summary"},
                    },
                ]
                provider.on_pre_compress(messages, require_checkpoint=True)
                provider.on_pre_compress(messages, require_checkpoint=True)
                count = store._conn.execute(
                    "SELECT COUNT(*) FROM events"
                ).fetchone()[0]
                self.assertEqual(count, 2)
            finally:
                store.close()

    def test_system_prompt_block_is_stable(self) -> None:
        module = _load_provider_module()
        provider = object.__new__(module.LocalMemoryProvider)
        self.assertEqual(provider.system_prompt_block(), provider.system_prompt_block())
        self.assertNotIn("2026-", provider.system_prompt_block())

    def test_spawn_context_thread_uses_hermes_when_available(self) -> None:
        calls: list[dict] = []

        def fake_spawner(target, *, name=None, args=(), kwargs=None, daemon=True):
            calls.append(
                {"name": name, "args": args, "kwargs": kwargs, "daemon": daemon}
            )
            return threading.Thread(
                target=target, args=args, kwargs=kwargs, name=name, daemon=daemon
            )

        with mock.patch.object(runtime, "_load_hermes_spawner", return_value=fake_spawner):
            thread = runtime.spawn_context_thread(
                lambda: None, name="worker", args=(1,), kwargs={"x": 2}
            )
        self.assertIsInstance(thread, threading.Thread)
        self.assertEqual(calls[0]["name"], "worker")
        self.assertEqual(calls[0]["args"], (1,))
        self.assertEqual(calls[0]["kwargs"], {"x": 2})

    def test_spawn_context_thread_falls_back_without_hermes(self) -> None:
        seen: list[int] = []
        with mock.patch.object(runtime, "_load_hermes_spawner", return_value=None):
            thread = runtime.spawn_context_thread(
                lambda: seen.append(1), name="fallback"
            )
        thread.start()
        thread.join(timeout=2.0)
        self.assertEqual(seen, [1])


class EvidenceSufficiencyTests(unittest.TestCase):
    def test_advice_queries_are_distinguished_from_factual_questions(self) -> None:
        self.assertTrue(is_advice_query("Can you recommend a good hotel?"))
        self.assertTrue(is_advice_query("Any tips for my trip?"))
        self.assertTrue(is_advice_query("Do you think it might be my living room?"))
        self.assertFalse(
            is_advice_query("Remind me of the venue you recommended last time.")
        )
        self.assertFalse(is_advice_query("How many days did I spend in Korea?"))

    def test_answer_type_requires_requested_evidence(self) -> None:
        self.assertFalse(
            answer_type_satisfied(
                "How long was I in Korea for?",
                "I visited Korea and the DMZ was interesting.",
            )
        )
        self.assertTrue(
            answer_type_satisfied(
                "How long was I in Korea for?",
                "I spent 2 weeks in Korea.",
            )
        )
        self.assertFalse(
            answer_type_satisfied(
                "How often do I see Dr. Johnson?",
                "I see Dr. Johnson.",
            )
        )
        self.assertTrue(
            answer_type_satisfied(
                "How often do I see Dr. Johnson?",
                "I see Dr. Johnson every week.",
            )
        )

    def test_contractions_do_not_become_phrase_anchors(self) -> None:
        anchors = extract_query_anchors(
            "I'm going back to our previous conversation about the children's book."
        )
        self.assertFalse(any(anchor.kind == "phrase" for anchor in anchors))
        quoted = extract_query_anchors("What is the 'best' choice?")
        self.assertTrue(
            any(
                anchor.kind == "phrase" and anchor.text == "best"
                for anchor in quoted
            )
        )

    def test_evidence_coverage_uses_anchors_then_content_terms(self) -> None:
        self.assertEqual(
            anchor_coverage("How long was I in Korea for?", "I visited Japan."),
            0.0,
        )
        self.assertEqual(
            anchor_coverage("How long was I in Korea for?", "I visited Korea."),
            1.0,
        )
        self.assertGreater(
            query_coverage(
                "How many tomato plants did I grow?",
                "I planted 5 tomato plants.",
            ),
            0.5,
        )
        self.assertEqual(
            evidence_coverage("How many days in Paris?", "I was in Paris."),
            1.0,
        )


if __name__ == "__main__":
    unittest.main()