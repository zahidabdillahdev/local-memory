"""Defensive session purge regressions: orphan chunks and partial sessions."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.sessions import SessionRecall
from core.store import MemoryStore

USER_TURN = (
    "I prefer PostgreSQL 16 for the analytics project and keep migration "
    "notes in the local archive for later retrieval."
)
ASSISTANT_TURN = "Noted; PostgreSQL 16 works for the new analytics service."


class DefensiveSessionPurgeTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tempdir = tempfile.TemporaryDirectory(prefix="lm-session-purge-")
        self.db_path = Path(self.tempdir.name) / "memory.db"
        self.store = MemoryStore(self.db_path)
        self.recall: SessionRecall | None = None

    def tearDown(self) -> None:
        if self.recall is not None:
            self.recall.close()
        self.store.close()
        self.tempdir.cleanup()

    def _archive(self, session_id: str, turn_id: str) -> int:
        self.store.archive_turn(
            session_id, USER_TURN, ASSISTANT_TURN, turn_id=turn_id
        )
        event_id = self.store.find_event_id(session_id, turn_id, "user")
        assert event_id is not None
        return event_id

    def _count(self, sql: str, params: tuple = ()) -> int:
        return int(
            self.store._conn.execute(sql, params).fetchone()[0]
        )

    def _orphan_chunk_count(self) -> int:
        return self._count(
            "SELECT COUNT(*) FROM event_chunks "
            "WHERE event_id NOT IN (SELECT id FROM events)"
        )

    def _insert_orphan_chunk(self) -> None:
        # Simulate a chunk left behind by an older bug or a crash. The FK is
        # temporarily disabled so the row can be created without an event.
        self.store._conn.execute("PRAGMA foreign_keys=OFF")
        try:
            self.store._conn.execute(
                "INSERT INTO event_chunks ("
                "event_id, session_id, chunk_index, role, content, "
                "created_at, content_hash) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    999999,
                    "ghost",
                    0,
                    "user",
                    "orphan chunk that must be cleaned explicitly",
                    "2026-01-01T00:00:00+00:00",
                    "orphan-hash",
                ),
            )
            self.store._conn.commit()
        finally:
            self.store._conn.execute("PRAGMA foreign_keys=ON")

    def test_purge_deletes_chunk_whose_session_id_mismatches_its_event(self) -> None:
        event_id = self._archive("s1", "t1")
        self.assertGreater(
            self._count(
                "SELECT COUNT(*) FROM event_chunks WHERE event_id = ?",
                (event_id,),
            ),
            0,
        )
        self.store._conn.execute(
            "UPDATE event_chunks SET session_id = 'mismatched' "
            "WHERE event_id = ?",
            (event_id,),
        )
        self.store._conn.commit()

        self.recall = SessionRecall(self.db_path)
        # Prove the cleanup does not rely on SQLite's ON DELETE CASCADE.
        self.recall._conn.execute("PRAGMA foreign_keys=OFF")
        result = self.recall.purge_session("s1")

        self.assertTrue(result["session_found"])
        self.assertEqual(result["events_deleted"], 2)
        self.assertGreaterEqual(result["turn_chunks_deleted"], 1)
        self.assertEqual(
            self._count(
                "SELECT COUNT(*) FROM event_chunks WHERE event_id = ?",
                (event_id,),
            ),
            0,
        )
        self.assertEqual(result["orphans"], 0)

    def test_purge_chunk_and_observation_only_session(self) -> None:
        self._archive("owner", "t1")
        self.store._conn.execute(
            "UPDATE event_chunks SET session_id = 's2' "
            "WHERE session_id = 'owner'"
        )
        self.store.add_observation(
            "s2", "Observation for a session with no events or summary"
        )
        self.store._conn.commit()

        self.recall = SessionRecall(self.db_path, store=self.store)
        result = self.recall.purge_session("s2")

        self.assertTrue(result["session_found"])
        self.assertEqual(result["events_deleted"], 0)
        self.assertEqual(result["summaries_deleted"], 0)
        self.assertGreaterEqual(result["turn_chunks_deleted"], 1)
        self.assertEqual(result["observations_deleted"], 1)
        self.assertEqual(
            self._count(
                "SELECT COUNT(*) FROM event_chunks WHERE session_id = 's2'"
            ),
            0,
        )
        self.assertEqual(
            self._count(
                "SELECT COUNT(*) FROM observations WHERE session_id = 's2'"
            ),
            0,
        )

    def test_purge_sessions_counts_non_event_non_summary_deletions(self) -> None:
        self._archive("owner", "t1")
        self.store._conn.execute(
            "UPDATE event_chunks SET session_id = 's3' "
            "WHERE session_id = 'owner'"
        )
        self.store.add_observation(
            "s3", "Observation-only session must still count as purged"
        )
        self.store._conn.commit()

        self.recall = SessionRecall(self.db_path, store=self.store)
        result = self.recall.purge_sessions(["s3"])

        self.assertEqual(result["sessions"], 1)
        self.assertEqual(result["events_deleted"], 0)
        self.assertEqual(result["summaries_deleted"], 0)
        self.assertGreaterEqual(result["turn_chunks_deleted"], 1)
        self.assertEqual(result["observations_deleted"], 1)

    def test_purge_sessions_counts_observation_only_session(self) -> None:
        self.store.add_observation(
            "obs-only", "No event, summary, chunk, or learning exists"
        )
        self.recall = SessionRecall(self.db_path, store=self.store)
        result = self.recall.purge_sessions(["obs-only"])
        self.assertEqual(result["sessions"], 1)
        self.assertEqual(result["sessions_found"], 1)
        self.assertEqual(result["observations_deleted"], 1)

    def test_purge_reports_session_found_and_orphans(self) -> None:
        self._archive("s1", "t1")
        self._insert_orphan_chunk()

        # Opening a session index and serving reads must not silently repair
        # orphan chunks; only the explicit helper may do that.
        self.recall = SessionRecall(self.db_path, store=self.store)
        self.assertEqual(self.recall.stats()["events"], 2)
        self.assertEqual(self._orphan_chunk_count(), 1)

        missing = self.recall.purge_session("does-not-exist")
        self.assertFalse(missing["session_found"])
        self.assertEqual(missing["orphans"], 1)

        found = self.recall.purge_session("s1")
        self.assertTrue(found["session_found"])
        self.assertEqual(found["orphans"], 1)

    def test_cleanup_orphan_chunks_is_explicit_and_reports_orphans(self) -> None:
        self._archive("s1", "t1")
        self._insert_orphan_chunk()
        self.recall = SessionRecall(self.db_path, store=self.store)

        self.assertEqual(self._orphan_chunk_count(), 1)
        result = self.recall.cleanup_orphan_chunks()
        self.assertEqual(result["orphan_chunks_deleted"], 1)
        self.assertEqual(result["orphans"], 0)
        self.assertEqual(self._orphan_chunk_count(), 0)
        # Real events and their chunks are untouched.
        self.assertEqual(self._count("SELECT COUNT(*) FROM events"), 2)
        self.assertGreater(
            self._count("SELECT COUNT(*) FROM event_chunks"), 0
        )

    def test_purge_removes_learnings_watermarks_and_session_jobs(self) -> None:
        event_id = self._archive("s1", "t1")
        self.store.add_session_learning(
            session_id="s1",
            text="User prefers PostgreSQL 16",
            content_hash="learning-hash",
            watermark="wm-1",
        )
        self.store.set_session_learning_watermark("s1", "wm-1")
        self.store.enqueue_job(
            "extract_turn",
            {
                "session_id": "s1",
                "event_id": event_id,
                "user": "redacted",
            },
        )
        self.recall = SessionRecall(self.db_path, store=self.store)

        result = self.recall.purge_session("s1")

        self.assertEqual(result["learnings_deleted"], 1)
        self.assertEqual(result["learning_watermarks_deleted"], 1)
        self.assertEqual(result["jobs_deleted"], 1)
        self.assertEqual(
            self._count("SELECT COUNT(*) FROM session_learnings"), 0
        )
        self.assertEqual(
            self._count(
                "SELECT COUNT(*) FROM session_learning_watermarks"
            ),
            0,
        )
        self.assertEqual(self._count("SELECT COUNT(*) FROM jobs"), 0)

    def test_purge_include_facts_matches_source_session_id(self) -> None:
        fact = self.store.add_fact(
            "Fact promoted from a session learning",
            source_session_id="s1",
        )
        fact_id = int(fact["id"])
        self.recall = SessionRecall(self.db_path, store=self.store)

        preview = self.recall.purge_session("s1", include_facts=False)
        self.assertEqual(preview["facts_deleted"], 0)
        self.assertEqual(self._count("SELECT COUNT(*) FROM facts"), 1)

        result = self.recall.purge_session("s1", include_facts=True)
        self.assertEqual(result["facts_deleted"], 1)
        self.assertEqual(
            self._count("SELECT COUNT(*) FROM facts WHERE id = ?", (fact_id,)),
            0,
        )

    def test_purge_session_requires_a_session_id(self) -> None:
        self.recall = SessionRecall(self.db_path, store=self.store)
        with self.assertRaises(ValueError):
            self.recall.purge_session("  ")


if __name__ == "__main__":
    unittest.main()
