"""LM-02: purge-source removes linked metadata and redacts shared events safely."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
TESTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(TESTS_DIR))

from test_retrieval_v2 import _load_provider_module  # noqa: E402

from core.sessions import SessionRecall  # noqa: E402
from core.store import MemoryStore  # noqa: E402

plugin = _load_provider_module()


def _seed_event_fact(
    store: MemoryStore,
    *,
    text: str,
    session_id: str = "s1",
    turn_id: str = "t1",
) -> tuple[int, int]:
    store.archive_turn(
        session_id,
        "A sufficiently long user message that should produce an event chunk "
        "for the purge test, including a distinctive phrase purge-source-alpha.",
        "A sufficiently long assistant response for the purge test.",
        turn_id=turn_id,
    )
    event_id = store.find_event_id(session_id, turn_id, "user")
    assert event_id is not None
    fact = store.add_fact(
        text,
        source_event_id=event_id,
        scope_id="",
    )
    observation = store.add_observation(
        session_id,
        "Candidate observation for purge test",
        event_id=event_id,
    )
    store._conn.execute(
        "UPDATE observations SET resolved_fact_id = ? WHERE id = ?",
        (int(fact["id"]), int(observation["id"])),
    )
    store._conn.commit()
    store.enqueue_job(
        "extract_turn",
        {
            "event_id": event_id,
            "session_id": session_id,
            "user": "raw user text for purge",
            "assistant": "raw assistant text for purge",
        },
    )
    return event_id, int(fact["id"])


class ForgetPurgeTests(unittest.TestCase):
    def test_hard_purge_source_removes_unshared_event_and_job_payloads(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-purge-source-") as tmp:
            store = MemoryStore(Path(tmp) / "memory.db")
            sessions = SessionRecall(store.db_path, store=store)
            try:
                event_id, fact_id = _seed_event_fact(
                    store, text="Purge source fact with a distinctive marker"
                )
                chunks_before = store._conn.execute(
                    "SELECT COUNT(*) FROM event_chunks WHERE event_id = ?",
                    (event_id,),
                ).fetchone()[0]
                self.assertGreater(chunks_before, 0)
                result = store.forget_fact(
                    fact_id, hard=True, purge_source=True
                )
                self.assertEqual(
                    list(result)[:4], ["status", "id", "text", "purged"]
                )
                purged = result["purged"]
                self.assertEqual(purged["facts"], 1)
                self.assertEqual(purged["events_deleted"], 1)
                self.assertEqual(purged["observations"], 1)
                self.assertEqual(purged["jobs_redacted"], 1)
                self.assertEqual(result["source_event_id"], event_id)
                self.assertFalse(result["source_event_retained"])
                self.assertFalse(result["source_event_shared"])
                self.assertFalse(result["source_event_redacted"])
                self.assertTrue(result["source_event_purged"])
                self.assertEqual(
                    store._conn.execute(
                        "SELECT COUNT(*) FROM events WHERE id = ?", (event_id,)
                    ).fetchone()[0],
                    0,
                )
                self.assertEqual(
                    store._conn.execute(
                        "SELECT COUNT(*) FROM event_chunks WHERE event_id = ?",
                        (event_id,),
                    ).fetchone()[0],
                    0,
                )
                payload = json.loads(
                    store._conn.execute(
                        "SELECT payload FROM jobs ORDER BY id DESC LIMIT 1"
                    ).fetchone()["payload"]
                )
                self.assertEqual(payload["user"], "[REDACTED]")
                self.assertEqual(payload["assistant"], "[REDACTED]")
                self.assertEqual(payload["event_id"], event_id)
            finally:
                sessions.close()
                store.close()

    def test_hard_delete_cleans_feedback_conflicts_and_source_refs(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-purge-residual-") as tmp:
            store = MemoryStore(Path(tmp) / "memory.db")
            sessions = SessionRecall(store.db_path, store=store)
            try:
                event_id, fact_id = _seed_event_fact(
                    store, text="Residual reference fact"
                )
                store._conn.execute(
                    "INSERT INTO retrieval_feedback "
                    "(fact_id, query, signal, reason, source, created_at) "
                    "VALUES (?, ?, ?, ?, ?, ?)",
                    (fact_id, "residual", "helpful", "", "test", "2026-01-01"),
                )
                store._conn.execute(
                    "INSERT INTO conflict_resolutions "
                    "(fact_id, conflicting_fact_id, resolution, reason, "
                    "resolved_by, resolved_at, created_at) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (fact_id, None, "accepted", "", "test", "2026-01-01", "2026-01-01"),
                )
                store._conn.commit()

                result = store.forget_fact(
                    fact_id, hard=True, purge_source=True
                )

                self.assertEqual(result["purged"]["retrieval_feedback"], 1)
                self.assertEqual(result["purged"]["conflict_resolutions"], 1)
                self.assertEqual(result["purged"]["observations"], 1)
                self.assertEqual(result["purged"]["events_deleted"], 1)
                for table in ("retrieval_feedback", "conflict_resolutions"):
                    count = store._conn.execute(
                        f"SELECT COUNT(*) FROM {table}"
                    ).fetchone()[0]
                    self.assertEqual(count, 0, table)
            finally:
                sessions.close()
                store.close()


    def test_hard_purge_source_redacts_shared_event(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-purge-shared-") as tmp:
            store = MemoryStore(Path(tmp) / "memory.db")
            sessions = SessionRecall(store.db_path, store=store)
            try:
                event_id, fact_id = _seed_event_fact(
                    store, text="Shared event fact one"
                )
                other = store.add_fact(
                    "Shared event fact two", source_event_id=event_id
                )
                result = store.forget_fact(
                    fact_id, hard=True, purge_source=True
                )
                self.assertEqual(result["purged"]["events_deleted"], 0)
                self.assertEqual(result["purged"]["events_redacted"], 1)
                self.assertEqual(result["source_event_id"], event_id)
                self.assertTrue(result["source_event_retained"])
                self.assertTrue(result["source_event_shared"])
                self.assertTrue(result["source_event_redacted"])
                self.assertFalse(result["source_event_purged"])
                self.assertEqual(
                    store.get_fact(int(other["id"]))["scope_id"], ""
                )
                event = store._conn.execute(
                    "SELECT content FROM events WHERE id = ?", (event_id,)
                ).fetchone()
                self.assertEqual(event["content"], "[REDACTED]")
                chunks = store._conn.execute(
                    "SELECT content FROM event_chunks WHERE event_id = ?",
                    (event_id,),
                ).fetchall()
                self.assertTrue(chunks)
                self.assertTrue(all(row["content"] == "[REDACTED]" for row in chunks))
            finally:
                sessions.close()
                store.close()

    def test_hard_delete_without_purge_reports_retained_source_event(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-purge-retained-") as tmp:
            store = MemoryStore(Path(tmp) / "memory.db")
            sessions = SessionRecall(store.db_path, store=store)
            try:
                event_id, fact_id = _seed_event_fact(
                    store, text="Retained source event fact"
                )
                result = store.forget_fact(fact_id, hard=True)
                self.assertNotIn("purged", result)
                self.assertEqual(result["source_event_id"], event_id)
                self.assertTrue(result["source_event_retained"])
                self.assertFalse(result["source_event_shared"])
                self.assertFalse(result["source_event_redacted"])
                self.assertFalse(result["source_event_purged"])
                self.assertIsNotNone(
                    store._conn.execute(
                        "SELECT content FROM events WHERE id = ?", (event_id,)
                    ).fetchone()
                )
            finally:
                sessions.close()
                store.close()

    def test_soft_forget_does_not_purge_source(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-purge-soft-") as tmp:
            store = MemoryStore(Path(tmp) / "memory.db")
            sessions = SessionRecall(store.db_path, store=store)
            try:
                event_id, fact_id = _seed_event_fact(
                    store, text="Soft forget source fact"
                )
                result = store.forget_fact(
                    fact_id, hard=False, purge_source=True
                )
                self.assertNotIn("purged", result)
                self.assertIsNotNone(
                    store._conn.execute(
                        "SELECT content FROM events WHERE id = ?", (event_id,)
                    ).fetchone()
                )
            finally:
                sessions.close()
                store.close()

    def test_tool_schema_and_payload_expose_purge_source(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-purge-tool-") as tmp:
            store = MemoryStore(Path(tmp) / "memory.db")
            sessions = SessionRecall(store.db_path, store=store)
            provider = object.__new__(plugin.LocalMemoryProvider)
            provider._store = store
            provider._peer_id = "local-user"
            provider._workspace_id = "hermes"
            provider._scope_id = ""
            provider._scope_auto_resolved = False
            provider._active_scope = ""
            try:
                schema = next(
                    item
                    for item in provider._all_tool_schemas()
                    if item["name"] == "local_memory_forget"
                )
                self.assertIn("purge_source", schema["parameters"]["properties"])
                event_id, fact_id = _seed_event_fact(
                    store, text="Tool purge source fact"
                )
                with mock.patch.object(
                    plugin.LocalMemoryProvider, "_refresh_representation"
                ):
                    payload = json.loads(
                        provider._tool_forget(
                            {
                                "fact_id": fact_id,
                                "hard": True,
                                "purge_source": True,
                            }
                        )
                    )
                self.assertEqual(
                    list(payload)[:4], ["status", "id", "text", "purged"]
                )
                self.assertEqual(payload["purged"]["events_deleted"], 1)
                self.assertTrue(payload["ok"])
                self.assertGreaterEqual(event_id, 1)
            finally:
                sessions.close()
                store.close()

    def test_purge_source_requires_hard_in_tool(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-purge-tool-invalid-") as tmp:
            store = MemoryStore(Path(tmp) / "memory.db")
            provider = object.__new__(plugin.LocalMemoryProvider)
            provider._store = store
            provider._peer_id = "local-user"
            provider._workspace_id = "hermes"
            provider._scope_id = ""
            provider._scope_auto_resolved = False
            provider._active_scope = ""
            fact = store.add_fact("Tool invalid purge fact")
            try:
                payload = json.loads(
                    provider._tool_forget(
                        {"fact_id": fact["id"], "purge_source": True}
                    )
                )
                self.assertIn("hard=true", payload["error"])
            finally:
                store.close()


if __name__ == "__main__":
    unittest.main()
