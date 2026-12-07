import sqlite3
import sys
import tempfile
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.sessions import SessionRecall
from core.store import MemoryStore
from core.summary import (
    build_summary,
    clean_messages,
    summarize_with_llm,
    title_from_messages,
)


class SessionRecallTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tempdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tempdir.name) / "memory.db"
        self.store = MemoryStore(self.db_path)

    def tearDown(self) -> None:
        if hasattr(self, "recall"):
            self.recall.close()
        self.store.close()
        self.tempdir.cleanup()

    def test_fts_rebuilds_existing_events(self) -> None:
        self.store.archive_turn(
            "s1", "Aku memakai Hermes di Mac", "Baik, dicatat."
        )
        self.recall = SessionRecall(self.db_path)
        rows = self.recall.search_events("Hermes")
        self.assertEqual(len(rows), 1)
        self.assertIn("Hermes", rows[0]["snippet"])

    def test_fts_triggers_index_new_events(self) -> None:
        self.recall = SessionRecall(self.db_path)
        self.store.archive_turn(
            "s2", "Kita bahas SQLite FTS5", "Siap."
        )
        rows = self.recall.search_events("SQLite")
        self.assertTrue(rows)
        self.assertEqual(rows[0]["session_id"], "s2")

    def test_summary_upsert_and_search(self) -> None:
        self.recall = SessionRecall(self.db_path)
        summary, topics = build_summary(
            [
                {"role": "user", "content": "Kita setup local memory pakai SQLite."},
                {"role": "assistant", "content": "Siap, aku bantu."},
            ],
            title="Local memory",
        )
        self.assertIn("Topik:", summary)
        self.recall.upsert_summary(
            "s3",
            summary,
            title="Local memory",
            topics=topics,
            message_count=2,
            source="test",
        )
        rows = self.recall.search_summaries("SQLite")
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["session_id"], "s3")
        self.assertEqual(self.recall.stats()["session_summaries"], 1)


    def test_summary_hybrid_returns_vector_only_match(self) -> None:
        self.recall = SessionRecall(self.db_path)
        self.recall.upsert_summary(
            "s-vector",
            "We discussed macOS Homebrew setup.",
            title="macOS setup",
            topics="macos homebrew",
            message_count=2,
            source="test",
        )
        rows = self.recall.search_summaries_hybrid(
            "alpha",
            vector_scores={"s-vector": 1.0},
            limit=3,
            min_match_score=0.20,
            min_vector=0.30,
            global_coverage_gate=0.0,
            global_coverage_drop=False,
            global_answer_type_gate=False,
            global_gate_skip_advice=False,
        )
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["session_id"], "s-vector")
        self.assertEqual(rows[0]["vector_score"], 1.0)

    def test_backfill_state_db(self) -> None:
        state_path = Path(self.tempdir.name) / "state.db"
        state = sqlite3.connect(state_path)
        state.executescript(
            """
            CREATE TABLE sessions (
                id TEXT PRIMARY KEY,
                title TEXT,
                started_at REAL,
                ended_at REAL,
                last_activity_at REAL
            );
            CREATE TABLE messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT,
                role TEXT,
                content TEXT,
                timestamp REAL,
                active INTEGER DEFAULT 1
            );
            """
        )
        now = time.time()
        state.execute(
            "INSERT INTO sessions VALUES (?, ?, ?, ?, ?)",
            ("old1", "Setup memory", now - 10, now, now),
        )
        state.execute(
            "INSERT INTO sessions VALUES (?, ?, ?, ?, ?)",
            ("old2", "", now - 5, now, now),
        )
        state.executemany(
            "INSERT INTO messages (session_id, role, content, timestamp) VALUES (?, ?, ?, ?)",
            [
                ("old1", "user", "Kita bahas setup local memory", now - 9),
                ("old1", "assistant", "Siap, pakai SQLite", now - 8),
                ("old2", "user", "Besok lanjut workflow", now - 4),
                ("old2", "assistant", "Baik", now - 3),
            ],
        )
        state.commit()
        state.close()

        self.recall = SessionRecall(self.db_path)
        result = self.recall.backfill_state_db(state_path)
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["events_inserted"], 4)
        self.assertEqual(result["summaries"], 2)

        rows = self.recall.search_events("SQLite")
        self.assertTrue(rows)
        summaries = self.recall.search_summaries("memory")
        self.assertTrue(summaries)

        again = self.recall.backfill_state_db(state_path)
        self.assertEqual(again["status"], "already_backfilled")

    def test_title_fallback_and_secret_redaction(self) -> None:
        title = title_from_messages(
            [{"role": "user", "content": "Halo"}, {"role": "user", "content": "Bahas FTS5"}]
        )
        self.assertEqual(title, "Bahas FTS5")
        self.recall = SessionRecall(self.db_path)
        self.recall.upsert_summary(
            "s4",
            "API_KEY=sk-abcdefghijklmnop",
            title="secret",
            source="test",
        )
        row = self.recall.get_summary("s4")
        self.assertIsNotNone(row)
        assert row is not None
        self.assertIn("[REDACTED]", row["summary"])


    def test_clean_messages_filters_compaction_and_redacts(self) -> None:
        messages = [
            {"role": "user", "content": "[CONTEXT COMPACTION — REFERENCE ONLY] old stuff"},
            {"role": "user", "content": "Kunci API_KEY=sk-test-secret jangan disimpan"},
        ]
        clean = clean_messages(messages)
        self.assertEqual(len(clean), 1)
        self.assertIn("[REDACTED]", clean[0]["content"])

    def test_purge_session_keeps_durable_facts_by_default(self) -> None:
        self.recall = SessionRecall(self.db_path)
        self.store.archive_turn(
            "keep", "Pesan yang harus tetap ada", "Baik."
        )
        self.store.archive_turn(
            "drop", "Aku suka kopi", "Dicatat.", turn_id="drop-turn"
        )
        event_id = self.store.find_event_id("drop", "drop-turn")
        self.store.add_fact("Aku suka kopi", source_event_id=event_id)
        self.recall.upsert_summary("drop", "Ringkasan sesi drop", title="drop")
        result = self.recall.purge_session("drop")
        self.assertEqual(result["events_deleted"], 2)
        self.assertEqual(result["summaries_deleted"], 1)
        self.assertEqual(result["facts_deleted"], 0)
        self.assertEqual(self.recall.search_summaries("drop"), [])
        self.assertTrue(self.store.list_facts(limit=10))

    def test_purge_session_can_hard_delete_linked_facts(self) -> None:
        self.recall = SessionRecall(self.db_path)
        self.store.archive_turn(
            "drop", "Aku suka kopi", "Dicatat.", turn_id="drop-turn"
        )
        event_id = self.store.find_event_id("drop", "drop-turn")
        self.store.add_fact("Aku suka kopi", source_event_id=event_id)
        self.recall.upsert_summary("drop", "Ringkasan sesi drop", title="drop")
        result = self.recall.purge_session("drop", include_facts=True)
        self.assertEqual(result["facts_deleted"], 1)
        self.assertEqual(self.store.list_facts(limit=10), [])

    def test_prune_events_by_cap(self) -> None:
        for index in range(3):
            self.store.archive_turn(
                f"s{index}", f"Pesan {index}", "Balasan."
            )
        self.recall = SessionRecall(self.db_path)
        result = self.recall.prune_events(max_events=2)
        self.assertEqual(result["events_deleted"], 4)
        self.assertEqual(self.recall.stats()["events"], 2)

    def test_llm_summary_uses_plugin_llm_surface(self) -> None:
        from types import SimpleNamespace

        class FakeLlm:
            def __init__(self) -> None:
                self.calls = []

            def complete(self, **kwargs):
                self.calls.append(kwargs)
                return SimpleNamespace(text="Ringkasan bersih.")

        fake = FakeLlm()
        text = summarize_with_llm(
            [
                {"role": "user", "content": "Kita bahas local memory."},
                {"role": "assistant", "content": "Siap."},
            ],
            llm=fake,
        )
        self.assertEqual(text, "Ringkasan bersih.")
        self.assertEqual(fake.calls[0]["task"], "local_memory_summary")
        self.assertEqual(fake.calls[0]["purpose"], "local-memory.session-summary")


if __name__ == "__main__":
    unittest.main()
