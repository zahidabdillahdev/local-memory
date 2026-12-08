"""Phase 2: table-driven session purge contract across every owned table."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.embeddings import pack_vector  # noqa: E402
from core.sessions import SessionRecall, preview_session_purge  # noqa: E402
from core.store import MemoryStore  # noqa: E402

USER_TURN = (
    "I prefer PostgreSQL 16 for the analytics project and keep the migration "
    "notes in the local archive for later retrieval."
)
ASSISTANT_TURN = "Noted; PostgreSQL 16 works for the new analytics service."


class SessionPurgeContractTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tempdir = tempfile.TemporaryDirectory(prefix="lm-session-contract-")
        self.home = Path(self.tempdir.name)
        self.db_path = self.home / "memory.db"

    def tearDown(self) -> None:
        self.tempdir.cleanup()

    def _seed(self) -> dict[str, object]:
        store = MemoryStore(self.db_path)
        recall = SessionRecall(self.db_path, store=store)
        store.archive_turn("s1", USER_TURN, ASSISTANT_TURN, turn_id="t1")
        event_id = store.find_event_id("s1", "t1", "user")
        assert event_id is not None

        direct = store.add_fact(
            "Direct fact sourced from this session", source_event_id=event_id
        )
        linked = store.add_fact("Fact linked through a session learning")
        external = store.add_fact("External fact that must survive purge")
        learning = store.add_session_learning(
            session_id="s1",
            text="Learning that links a durable fact",
            content_hash="learning-contract-hash",
            watermark="wm-contract",
            source_event_id=event_id,
            fact_id=int(linked["id"]),
        )
        store.add_observation(
            "s1", "Observation owned by the session", event_id=event_id
        )
        store.set_session_learning_watermark("s1", "wm-contract")
        store._conn.execute(
            "INSERT INTO session_scopes "
            "(session_id, scope_id, workspace_id, created_at) "
            "VALUES (?, ?, ?, ?)",
            ("s1", "git:contract", "hermes", "2026-01-01T00:00:00+00:00"),
        )
        session_job_a = store.enqueue_job(
            "extract_turn", {"session_id": "s1", "event_id": event_id}
        )
        session_job_b = store.enqueue_job(
            "extract_turn", {"sessionId": "s1"}
        )
        external_job = store.enqueue_job("extract_turn", {"session_id": "other"})
        recall.upsert_summary("s1", "Session summary for the contract", title="t")
        summary = recall.get_summary("s1")
        assert summary is not None
        summary_id = int(summary["id"])

        vector = pack_vector([1.0, 0.0])
        for owner_type, owner_id in (
            ("summary", "s1"),
            ("fact", str(direct["id"])),
            ("fact", str(linked["id"])),
            ("fact", str(external["id"])),
        ):
            store._conn.execute(
                "INSERT INTO embeddings "
                "(owner_type, owner_id, model, dim, vector, norm, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    owner_type,
                    owner_id,
                    "contract-model",
                    2,
                    vector,
                    1.0,
                    "2026-01-01T00:00:00+00:00",
                ),
            )
        direct_feedback = store.record_feedback(
            int(direct["id"]), "helpful", query="direct session query"
        )
        linked_feedback = store.record_feedback(
            int(linked["id"]), "helpful", query="learning linked query"
        )
        external_feedback = store.record_feedback(
            int(external["id"]), "helpful", query="external query"
        )
        store._conn.execute(
            "INSERT INTO recall_metrics "
            "(created_at, kind, query_hash, query_chars, mode) "
            "VALUES (?, ?, ?, ?, ?)",
            ("2026-01-01T00:00:00+00:00", "search", "hash", 12, "lexical"),
        )
        store._conn.commit()
        result = {
            "store": store,
            "recall": recall,
            "event_id": event_id,
            "direct_id": int(direct["id"]),
            "linked_id": int(linked["id"]),
            "external_id": int(external["id"]),
            "learning_id": int(learning["id"]),
            "summary_id": summary_id,
            "session_jobs": (session_job_a, session_job_b),
            "external_job": external_job,
            "direct_feedback": int(direct_feedback["id"]),
            "linked_feedback": int(linked_feedback["id"]),
            "external_feedback": int(external_feedback["id"]),
        }
        return result

    def _table_zero_checks(
        self, ids: dict[str, object], include_facts: bool
    ) -> list[tuple[str, str, tuple]]:
        event_id = int(ids["event_id"])
        summary_id = int(ids["summary_id"])
        direct_id = int(ids["direct_id"])
        linked_id = int(ids["linked_id"])
        checks: list[tuple[str, str, tuple]] = [
            ("events", "SELECT COUNT(*) FROM events WHERE session_id = ?", ("s1",)),
            (
                "event_chunks",
                "SELECT COUNT(*) FROM event_chunks "
                "WHERE session_id = ? OR event_id = ?",
                ("s1", event_id),
            ),
            (
                "session_summaries",
                "SELECT COUNT(*) FROM session_summaries WHERE session_id = ?",
                ("s1",),
            ),
            (
                "observations",
                "SELECT COUNT(*) FROM observations WHERE session_id = ?",
                ("s1",),
            ),
            (
                "session_scopes",
                "SELECT COUNT(*) FROM session_scopes WHERE session_id = ?",
                ("s1",),
            ),
            (
                "session_learning_watermarks",
                "SELECT COUNT(*) FROM session_learning_watermarks "
                "WHERE session_id = ?",
                ("s1",),
            ),
            (
                "session_learnings",
                "SELECT COUNT(*) FROM session_learnings WHERE session_id = ?",
                ("s1",),
            ),
            (
                "jobs",
                "SELECT COUNT(*) FROM jobs WHERE id IN (?, ?)",
                tuple(int(job_id) for job_id in ids["session_jobs"]),
            ),
            ("events_fts", "SELECT COUNT(*) FROM events_fts WHERE session_id = ?", ("s1",)),
            (
                "event_chunks_fts",
                "SELECT COUNT(*) FROM event_chunks_fts WHERE session_id = ?",
                ("s1",),
            ),
            (
                "session_summaries_fts",
                "SELECT COUNT(*) FROM session_summaries_fts WHERE rowid = ?",
                (summary_id,),
            ),
            (
                "embeddings_summary",
                "SELECT COUNT(*) FROM embeddings "
                "WHERE owner_type = 'summary' AND owner_id = ?",
                ("s1",),
            ),
        ]
        if include_facts:
            checks.extend(
                [
                    (
                        "facts",
                        "SELECT COUNT(*) FROM facts WHERE id IN (?, ?)",
                        (direct_id, linked_id),
                    ),
                    (
                        "fact_history",
                        "SELECT COUNT(*) FROM fact_history WHERE fact_id IN (?, ?)",
                        (direct_id, linked_id),
                    ),
                    (
                        "facts_fts",
                        "SELECT COUNT(*) FROM facts_fts WHERE rowid IN (?, ?)",
                        (direct_id, linked_id),
                    ),
                    (
                        "embeddings_facts",
                        "SELECT COUNT(*) FROM embeddings "
                        "WHERE owner_type = 'fact' AND owner_id IN (?, ?)",
                        (str(direct_id), str(linked_id)),
                    ),
                    (
                        "retrieval_feedback",
                        "SELECT COUNT(*) FROM retrieval_feedback WHERE id IN (?, ?)",
                        (
                            int(ids["direct_feedback"]),
                            int(ids["linked_feedback"]),
                        ),
                    ),
                ]
            )
        return checks

    def _run_contract(self, include_facts: bool) -> None:
        ids = self._seed()
        store = ids["store"]
        recall = ids["recall"]
        assert isinstance(store, MemoryStore)
        assert isinstance(recall, SessionRecall)
        try:
            preview = preview_session_purge(
                self.db_path, "s1", include_facts=include_facts
            )
            self.assertTrue(preview["session_found"])
            counts = preview["counts"]
            self.assertEqual(counts["events"], 2)
            self.assertEqual(counts["summaries"], 1)
            self.assertGreaterEqual(counts["chunks"], 1)
            self.assertEqual(counts["observations"], 1)
            self.assertEqual(counts["session_scopes"], 1)
            self.assertEqual(counts["learnings"], 1)
            self.assertEqual(counts["learning_watermarks"], 1)
            self.assertEqual(counts["jobs"], 2)
            self.assertEqual(counts["events_fts"], 2)
            self.assertGreaterEqual(counts["event_chunks_fts"], 1)
            self.assertEqual(counts["session_summaries_fts"], 1)
            self.assertEqual(counts["retrieval_feedback"], 2 if include_facts else 0)

            result = recall.purge_session("s1", include_facts=include_facts)
            self.assertTrue(result["session_found"])
            self.assertEqual(result["events_deleted"], counts["events"])
            self.assertEqual(result["summaries_deleted"], counts["summaries"])
            self.assertEqual(
                result["turn_chunks_deleted"], counts["chunks"]
            )
            self.assertEqual(
                result["observations_deleted"], counts["observations"]
            )
            self.assertEqual(
                result["session_scopes_deleted"], counts["session_scopes"]
            )
            self.assertEqual(result["jobs_deleted"], counts["jobs"])
            self.assertEqual(result["events_fts_deleted"], counts["events_fts"])
            self.assertEqual(
                result["session_summaries_fts_deleted"],
                counts["session_summaries_fts"],
            )
            self.assertEqual(result["orphans"], 0)

            for table, sql, params in self._table_zero_checks(ids, include_facts):
                remaining = int(
                    store._conn.execute(sql, params).fetchone()[0]
                )
                self.assertEqual(remaining, 0, table)

            external_id = int(ids["external_id"])
            direct_id = int(ids["direct_id"])
            linked_id = int(ids["linked_id"])
            external = store.get_fact(external_id)
            self.assertIsNotNone(external)
            direct = store.get_fact(direct_id)
            linked = store.get_fact(linked_id)
            if include_facts:
                self.assertIsNone(direct)
                self.assertIsNone(linked)
                self.assertEqual(
                    int(
                        store._conn.execute(
                            "SELECT COUNT(*) FROM retrieval_feedback "
                            "WHERE id = ?",
                            (int(ids["external_feedback"]),),
                        ).fetchone()[0]
                    ),
                    1,
                )
            else:
                self.assertIsNotNone(direct)
                self.assertIsNotNone(linked)
            self.assertEqual(
                int(
                    store._conn.execute(
                        "SELECT COUNT(*) FROM retrieval_feedback "
                        "WHERE id IN (?, ?, ?)",
                        (
                            int(ids["direct_feedback"]),
                            int(ids["linked_feedback"]),
                            int(ids["external_feedback"]),
                        ),
                    ).fetchone()[0]
                ),
                3 if not include_facts else 1,
            )
            self.assertEqual(
                int(
                    store._conn.execute(
                        "SELECT COUNT(*) FROM recall_metrics"
                    ).fetchone()[0]
                ),
                1,
                "aggregate recall metrics are retained",
            )
            self.assertEqual(
                int(
                    store._conn.execute(
                        "SELECT COUNT(*) FROM jobs WHERE id = ?",
                        (int(ids["external_job"]),),
                    ).fetchone()[0]
                ),
                1,
                "unrelated job is retained",
            )
        finally:
            recall.close()
            store.close()

    def test_purge_removes_every_session_bound_table_without_facts(self) -> None:
        self._run_contract(include_facts=False)

    def test_purge_removes_every_session_bound_table_with_facts(self) -> None:
        self._run_contract(include_facts=True)

    def test_purge_handles_camel_case_job_payload(self) -> None:
        store = MemoryStore(self.db_path)
        try:
            store.enqueue_job("extract_turn", {"sessionId": "camel-session"})
            recall = SessionRecall(self.db_path, store=store)
            try:
                result = recall.purge_session("camel-session")
            finally:
                recall.close()
            self.assertEqual(result["jobs_deleted"], 1)
            self.assertEqual(
                int(store._conn.execute("SELECT COUNT(*) FROM jobs").fetchone()[0]),
                0,
            )
        finally:
            store.close()

    def test_purge_ignores_malformed_job_payloads(self) -> None:
        store = MemoryStore(self.db_path)
        try:
            store._conn.execute(
                "INSERT INTO jobs (kind, payload, status, attempts, "
                "max_attempts, run_after, created_at) "
                "VALUES ('extract_turn', '{malformed', 'queued', 0, 3, ?, ?)",
                ("2026-01-01T00:00:00+00:00", "2026-01-01T00:00:00+00:00"),
            )
            store._conn.commit()
            recall = SessionRecall(self.db_path, store=store)
            try:
                result = recall.purge_session("s1")
            finally:
                recall.close()
            self.assertEqual(result["jobs_deleted"], 0)
            self.assertEqual(
                int(store._conn.execute("SELECT COUNT(*) FROM jobs").fetchone()[0]),
                1,
            )
        finally:
            store.close()

    def test_purge_retains_foreign_key_clean_database(self) -> None:
        ids = self._seed()
        store = ids["store"]
        recall = ids["recall"]
        assert isinstance(store, MemoryStore)
        assert isinstance(recall, SessionRecall)
        try:
            result = recall.purge_session("s1", include_facts=True)
            self.assertEqual(result["orphans"], 0)
            self.assertEqual(
                store._conn.execute("PRAGMA foreign_key_check").fetchall(), []
            )
        finally:
            recall.close()
            store.close()


if __name__ == "__main__":
    unittest.main()
