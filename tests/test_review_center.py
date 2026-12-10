import argparse
import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.cli import _review
from core.review import apply_review_action, build_review_queue
from core.store import MemoryStore


class ReviewCenterTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tempdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tempdir.name) / "memory.db"
        self.store = MemoryStore(self.db_path)

    def tearDown(self) -> None:
        self.store.close()
        self.tempdir.cleanup()

    def _queue(self) -> dict:
        return build_review_queue(
            self.store,
            workspace_id="",
            scope_ids=[""],
            facts_limit=100,
            max_pairs=1000,
        )

    def _conflict_item(self) -> dict:
        self.store.add_fact("The API port is 8080", category="tool")
        self.store.add_fact("The API port is 9090", category="tool")
        queue = self._queue()
        return next(item for item in queue["items"] if item["kind"] == "conflict")

    def test_queue_aggregates_existing_signals_without_writes(self) -> None:
        self.store.add_fact("The API port is 8080", category="tool")
        self.store.add_fact("The API port is 9090", category="tool")
        stale = self.store.add_fact(
            "Old low value note about a cafe",
            category="general",
            importance=0.1,
        )
        with self.store._lock, self.store._conn:
            old = (datetime.now(timezone.utc) - timedelta(days=200)).isoformat()
            self.store._conn.execute(
                "UPDATE facts SET created_at = ? WHERE id = ?",
                (old, int(stale["id"])),
            )
        harmful = self.store.add_fact(
            "The user likes pineapple pizza", category="general"
        )
        self.store.record_feedback(
            int(harmful["id"]), "harmful", reason="wrong", source="test"
        )
        self.store.add_observation("session-1", "The user prefers dark mode")
        self.store.add_session_learning(
            session_id="session-1",
            text="Use the preview before a live restore",
            content_hash="lesson-1",
            watermark="1",
            workspace_id="hermes",
            scope_id="",
        )

        before = len(self.store.list_active_facts(limit=50))
        queue = self._queue()
        self.assertTrue(queue["read_only"])
        self.assertEqual(queue["counts"]["conflict"], 1)
        self.assertEqual(queue["counts"]["pending"], 2)
        self.assertEqual(queue["counts"]["feedback"], 1)
        self.assertEqual(queue["counts"]["stale"], 1)
        self.assertEqual(len(self.store.list_active_facts(limit=50)), before)
        kinds = [item["kind"] for item in queue["items"]]
        self.assertEqual(kinds[0], "conflict")
        self.assertIn("pending", kinds)

    def test_conflict_keep_left_retires_right_and_records_resolution(self) -> None:
        item = self._conflict_item()
        result = apply_review_action(
            self.store, item, "keep_left", workspace_id=""
        )
        self.assertEqual(result["status"], "kept")
        facts = self.store.list_active_facts(limit=20)
        self.assertEqual([fact["text"] for fact in facts], ["The API port is 8080"])
        resolutions = self.store.conflict_resolutions_for_fact(1)
        self.assertEqual(resolutions[0]["resolution"], "keep_left")

    def test_conflict_coexist_keeps_both_facts(self) -> None:
        item = self._conflict_item()
        result = apply_review_action(
            self.store, item, "coexist", workspace_id=""
        )
        self.assertEqual(result["status"], "coexist")
        self.assertEqual(len(self.store.list_active_facts(limit=20)), 2)
        queue = self._queue()
        self.assertEqual(queue["counts"]["conflict"], 0)

    def test_feedback_archive_removes_fact(self) -> None:
        fact = self.store.add_fact("A bad memory", category="general")
        self.store.record_feedback(
            int(fact["id"]), "harmful", reason="wrong", source="test"
        )
        item = next(
            item for item in self._queue()["items"] if item["kind"] == "feedback"
        )
        result = apply_review_action(
            self.store, item, "archive", workspace_id=""
        )
        self.assertEqual(result["status"], "archived")
        self.assertEqual(self.store.list_active_facts(limit=20), [])

    def test_approve_and_reject_pending_observation(self) -> None:
        row = self.store.add_observation(
            "session-1", "The user prefers dark mode"
        )
        self.assertTrue(row["id"])
        item = next(
            item
            for item in self._queue()["items"]
            if item["kind"] == "pending" and item["subkind"] == "observation"
        )
        result = apply_review_action(
            self.store, item, "approve", workspace_id=""
        )
        self.assertEqual(result["status"], "approved")
        self.assertEqual(
            self.store.list_observations(status="candidate", limit=10),
            [],
        )

        second = self.store.add_observation("session-1", "The user uses zsh")
        item = next(
            item
            for item in self._queue()["items"]
            if item["kind"] == "pending"
            and item["subkind"] == "observation"
            and int(item["pending"]["id"]) == int(second["id"])
        )
        result = apply_review_action(
            self.store, item, "reject", workspace_id=""
        )
        self.assertEqual(result["status"], "rejected")
        self.assertEqual(
            self.store.list_observations(status="candidate", limit=10),
            [],
        )

    def test_approve_pending_session_lesson(self) -> None:
        self.store.add_session_learning(
            session_id="session-1",
            text="Use the preview before a live restore",
            content_hash="lesson-1",
            watermark="1",
            workspace_id="hermes",
            scope_id="",
        )
        item = next(
            item
            for item in self._queue()["items"]
            if item["kind"] == "pending" and item["subkind"] == "lesson"
        )
        result = apply_review_action(
            self.store, item, "approve", workspace_id=""
        )
        self.assertEqual(result["status"], "approved")
        self.assertEqual(result["result"]["status"], "durable")


    def test_review_queue_isolates_pending_by_peer_workspace_and_scope(self) -> None:
        alpha = "git:alpha"
        beta = "git:beta"
        self.store.add_observation(
            "s1", "Alpha observation", scope_id=alpha
        )
        self.store.add_observation(
            "s2", "Beta observation", scope_id=beta
        )
        self.store.add_observation(
            "s3",
            "Other peer observation",
            peer_id="peer-b",
            scope_id=alpha,
        )
        self.store.add_observation(
            "s4",
            "Other workspace observation",
            workspace_id="other",
            scope_id=alpha,
        )
        self.store.add_session_learning(
            session_id="s1",
            text="Alpha lesson",
            content_hash="c-alpha",
            watermark="1",
            workspace_id="hermes",
            scope_id=alpha,
        )
        self.store.add_session_learning(
            session_id="s2",
            text="Beta lesson",
            content_hash="c-beta",
            watermark="1",
            workspace_id="hermes",
            scope_id=beta,
        )
        self.store.add_session_learning(
            session_id="s3",
            text="Other peer lesson",
            content_hash="c-peer",
            watermark="1",
            peer_id="peer-b",
            workspace_id="hermes",
            scope_id=alpha,
        )
        self.store.add_session_learning(
            session_id="s4",
            text="Other workspace lesson",
            content_hash="c-workspace",
            watermark="1",
            workspace_id="other",
            scope_id=alpha,
        )
        queue = build_review_queue(
            self.store,
            workspace_id="hermes",
            scope_ids=["", alpha],
            facts_limit=100,
            max_pairs=1000,
        )
        pending_texts = [
            item["pending"]["text"]
            for item in queue["items"]
            if item["kind"] == "pending"
        ]
        self.assertIn("Alpha observation", pending_texts)
        self.assertIn("Alpha lesson", pending_texts)
        self.assertNotIn("Beta observation", pending_texts)
        self.assertNotIn("Beta lesson", pending_texts)
        self.assertNotIn("Other peer observation", pending_texts)
        self.assertNotIn("Other peer lesson", pending_texts)
        self.assertNotIn("Other workspace observation", pending_texts)
        self.assertNotIn("Other workspace lesson", pending_texts)

    def test_one_conflicting_approval_writes_one_audit_row(self) -> None:
        target = self.store.add_fact("The API port is 8080", category="tool")
        observation = self.store.add_observation(
            "s1",
            "The API port is 9090",
            conflicts_with=int(target["id"]),
        )
        item = next(
            item
            for item in self._queue()["items"]
            if item["kind"] == "pending"
            and item["subkind"] == "observation"
        )
        result = apply_review_action(
            self.store,
            item,
            "approve",
            workspace_id="",
            actor="tui-review",
        )
        self.assertEqual(result["status"], "approved")
        resolutions = self.store.conflict_resolutions_for_fact(
            int(target["id"])
        )
        self.assertEqual(len(resolutions), 1)
        resolution = resolutions[0]
        self.assertEqual(resolution["resolved_by"], "tui-review")
        self.assertEqual(
            int(resolution["fact_id"]),
            int(result["result"]["fact_id"]),
        )
        self.assertEqual(
            int(resolution["conflicting_fact_id"]), int(target["id"])
        )
        stored = self.store.get_observation(int(observation["id"]))
        self.assertEqual(stored["status"], "accepted")

    def test_rejected_observation_records_target_without_self_pair(self) -> None:
        target = self.store.add_fact("The API port is 8080", category="tool")
        self.store.add_observation(
            "s1",
            "The API port is 9090",
            conflicts_with=int(target["id"]),
        )
        item = next(
            item
            for item in self._queue()["items"]
            if item["kind"] == "pending"
            and item["subkind"] == "observation"
        )
        result = apply_review_action(
            self.store,
            item,
            "reject",
            workspace_id="",
            actor="tui-review",
        )
        self.assertEqual(result["status"], "rejected")
        resolutions = self.store.conflict_resolutions_for_fact(
            int(target["id"])
        )
        self.assertEqual(len(resolutions), 1)
        resolution = resolutions[0]
        self.assertIsNone(resolution["fact_id"])
        self.assertEqual(
            int(resolution["conflicting_fact_id"]), int(target["id"])
        )
        self.assertEqual(resolution["resolution"], "rejected")
        self.assertEqual(resolution["resolved_by"], "tui-review")
        self.assertEqual(len(self.store.list_active_facts(limit=10)), 1)

    def test_pinned_keep_returns_failed_with_reason(self) -> None:
        left = self.store.add_fact("The API port is 8080", category="tool")
        right = self.store.add_fact("The API port is 9090", category="tool")
        item = next(
            item for item in self._queue()["items"] if item["kind"] == "conflict"
        )
        if int(item["left"]["id"]) == int(left["id"]):
            action = "keep_left"
        else:
            action = "keep_right"
        # Simulate a stale queue: the loser is pinned after the queue was built.
        self.store.set_fact_pinned(int(right["id"]), True)
        result = apply_review_action(
            self.store, item, action, workspace_id=""
        )
        self.assertEqual(result["status"], "failed")
        self.assertIn("pinned", str(result.get("reason") or "").lower())
        self.assertEqual(len(self.store.list_active_facts(limit=10)), 2)
        self.assertEqual(
            self.store.conflict_resolutions_for_fact(int(left["id"])), []
        )

    def test_pinned_archive_returns_failed_with_reason(self) -> None:
        fact = self.store.add_fact("A harmful pinned memory", category="general")
        self.store.record_feedback(
            int(fact["id"]), "harmful", reason="wrong", source="test"
        )
        item = next(
            item for item in self._queue()["items"] if item["kind"] == "feedback"
        )
        # Simulate a stale queue: the fact is pinned after the queue was built.
        self.store.set_fact_pinned(int(fact["id"]), True)
        result = apply_review_action(self.store, item, "archive", workspace_id="")
        self.assertEqual(result["status"], "failed")
        self.assertIn("pinned", str(result.get("reason") or "").lower())
        self.assertEqual(len(self.store.list_active_facts(limit=10)), 1)


class ReviewCliTests(unittest.TestCase):
    def test_review_json_reports_queue_read_only(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            store = MemoryStore(home / "local_memory.db")
            store.add_fact("The API port is 8080", category="tool")
            store.add_fact("The API port is 9090", category="tool")
            store.close()

            args = argparse.Namespace(
                json=True,
                workspace=None,
                peer=None,
                scope=None,
                limit=60,
                facts_limit=500,
                max_pairs=15000,
            )
            output = io.StringIO()
            with patch("core.cli._home", return_value=home):
                with redirect_stdout(output):
                    code = _review(args)
            self.assertEqual(code, 0)
            payload = json.loads(output.getvalue())
            self.assertTrue(payload["ok"])
            self.assertTrue(payload["read_only"])
            self.assertEqual(payload["counts"]["conflict"], 1)
            self.assertEqual(payload["items"][0]["kind"], "conflict")

    def test_review_scope_alpha_excludes_beta_pending_signals(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            store = MemoryStore(home / "local_memory.db")
            store.add_observation(
                "s1", "Alpha observation", scope_id="git:alpha"
            )
            store.add_observation(
                "s2", "Beta observation", scope_id="git:beta"
            )
            store.add_observation(
                "s3",
                "Other workspace observation",
                workspace_id="other",
                scope_id="git:alpha",
            )
            store.add_session_learning(
                session_id="s1",
                text="Alpha lesson",
                content_hash="c-alpha",
                watermark="1",
                workspace_id="hermes",
                scope_id="git:alpha",
            )
            store.add_session_learning(
                session_id="s2",
                text="Beta lesson",
                content_hash="c-beta",
                watermark="1",
                workspace_id="hermes",
                scope_id="git:beta",
            )
            store.close()

            args = argparse.Namespace(
                json=True,
                workspace=None,
                peer=None,
                scope="git:alpha",
                limit=60,
                facts_limit=500,
                max_pairs=15000,
            )
            output = io.StringIO()
            with patch("core.cli._home", return_value=home):
                with redirect_stdout(output):
                    code = _review(args)
            self.assertEqual(code, 0)
            payload = json.loads(output.getvalue())
            pending_texts = [
                item["pending"]["text"]
                for item in payload["items"]
                if item["kind"] == "pending"
            ]
            self.assertIn("Alpha observation", pending_texts)
            self.assertIn("Alpha lesson", pending_texts)
            self.assertNotIn("Beta observation", pending_texts)
            self.assertNotIn("Beta lesson", pending_texts)
            self.assertNotIn("Other workspace observation", pending_texts)


if __name__ == "__main__":
    unittest.main()
