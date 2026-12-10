import argparse
import inspect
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

import core.cli as cli_module
from core.cli import _candidate_batches, _pending, _resolve_one, _review
from core.review import (
    apply_review_action,
    build_review_queue,
    format_review_coverage,
)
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


    def test_coverage_reports_shown_totals_and_partial(self) -> None:
        for index in range(5):
            self.store.add_fact(f"Fact number {index}", category="general")
        for index in range(3):
            self.store.add_observation("s", f"Observation {index}")
        for index in range(3):
            self.store.add_session_learning(
                session_id="s",
                text=f"Lesson {index}",
                content_hash=f"c-{index}",
                watermark="1",
            )
        queue = build_review_queue(
            self.store,
            workspace_id="",
            scope_ids=[""],
            item_limit=2,
            facts_limit=2,
            max_pairs=1000,
        )
        coverage = queue["coverage"]
        self.assertEqual(coverage["facts"], {"shown": 2, "total": 5})
        self.assertEqual(coverage["pending"], {"shown": 2, "total": 3})
        self.assertEqual(coverage["lessons"], {"shown": 2, "total": 3})
        self.assertEqual(coverage["pairs"], {"scanned": 1, "total": 1})
        self.assertTrue(coverage["partial"])
        # counts stays additive and unchanged in shape.
        self.assertEqual(
            set(queue["counts"]),
            {"conflict", "pending", "feedback", "stale", "total"},
        )

    def test_coverage_is_complete_for_a_small_queue(self) -> None:
        self.store.add_fact("The API port is 8080", category="tool")
        self.store.add_fact("The API port is 9090", category="tool")
        self.store.add_observation("s", "The user prefers dark mode")
        queue = build_review_queue(
            self.store,
            workspace_id="",
            scope_ids=[""],
            facts_limit=100,
            max_pairs=1000,
        )
        coverage = queue["coverage"]
        self.assertEqual(coverage["facts"], {"shown": 2, "total": 2})
        self.assertEqual(coverage["pending"], {"shown": 1, "total": 1})
        self.assertEqual(coverage["lessons"], {"shown": 0, "total": 0})
        self.assertEqual(coverage["pairs"], {"scanned": 1, "total": 1})
        self.assertFalse(coverage["partial"])
        self.assertFalse(queue["audit"]["truncated"])
        self.assertEqual(queue["audit"]["pairs_total"], 1)

    def test_truncated_pair_audit_marks_partial(self) -> None:
        for index in range(5):
            self.store.add_fact(f"Distinct fact {index}", category="general")
        queue = build_review_queue(
            self.store,
            workspace_id="",
            scope_ids=[""],
            facts_limit=100,
            max_pairs=3,
        )
        self.assertTrue(queue["audit"]["truncated"])
        self.assertEqual(queue["audit"]["pairs_scanned"], 3)
        self.assertEqual(queue["audit"]["pairs_total"], 10)
        self.assertEqual(
            queue["coverage"]["pairs"], {"scanned": 3, "total": 10}
        )
        self.assertTrue(queue["coverage"]["partial"])

    def test_review_queue_default_audits_all_pairs(self) -> None:
        default = inspect.signature(
            build_review_queue
        ).parameters["max_pairs"].default
        self.assertIsNone(default)
        for index in range(20):
            self.store.add_fact(
                f"Note{index} zebra quokka{index}", category="general"
            )
        queue = build_review_queue(
            self.store,
            workspace_id="",
            scope_ids=[""],
            facts_limit=100,
        )
        self.assertEqual(queue["audit"]["pairs_total"], 190)
        self.assertEqual(queue["audit"]["pairs_scanned"], 190)
        self.assertEqual(
            queue["coverage"]["pairs"], {"scanned": 190, "total": 190}
        )
        self.assertFalse(queue["audit"]["truncated"])

    def test_default_review_finds_conflict_after_thirty_thousand_pairs(
        self,
    ) -> None:
        for index in range(1, 249):
            self.store.add_fact(
                f"Note{index} zebra quokka{index}", category="general"
            )
        old = self.store.add_fact(
            "The deployment port is 8080", category="tool"
        )
        new = self.store.add_fact(
            "The deployment port is 9090", category="tool"
        )
        queue = build_review_queue(
            self.store,
            workspace_id="",
            scope_ids=[""],
            facts_limit=500,
        )
        pairs_total = 250 * 249 // 2
        self.assertGreater(pairs_total, 30000)
        self.assertEqual(queue["audit"]["pairs_total"], pairs_total)
        self.assertEqual(queue["audit"]["pairs_scanned"], pairs_total)
        self.assertFalse(queue["audit"]["truncated"])
        self.assertEqual(
            queue["coverage"]["pairs"],
            {"scanned": pairs_total, "total": pairs_total},
        )
        self.assertFalse(queue["coverage"]["partial"])
        conflict_pairs = {
            frozenset(
                (int(item["left"]["id"]), int(item["right"]["id"]))
            )
            for item in queue["items"]
            if item["kind"] == "conflict"
        }
        self.assertIn(
            frozenset((int(old["id"]), int(new["id"]))), conflict_pairs
        )

    def test_review_explicit_max_pairs_still_truncates(self) -> None:
        for index in range(5):
            self.store.add_fact(
                f"Note{index} zebra quokka{index}", category="general"
            )
        queue = build_review_queue(
            self.store,
            workspace_id="",
            scope_ids=[""],
            facts_limit=100,
            max_pairs=3,
        )
        self.assertEqual(queue["audit"]["pairs_scanned"], 3)
        self.assertEqual(queue["audit"]["pairs_total"], 10)
        self.assertTrue(queue["audit"]["truncated"])
        self.assertEqual(
            queue["coverage"]["pairs"], {"scanned": 3, "total": 10}
        )
        self.assertTrue(queue["coverage"]["partial"])

    def test_format_review_coverage_line_is_ascii(self) -> None:
        line = format_review_coverage(
            {
                "facts": {"shown": 2, "total": 5},
                "pending": {"shown": 2, "total": 3},
                "lessons": {"shown": 1, "total": 1},
                "pairs": {"scanned": 1, "total": 10},
                "partial": True,
            }
        )
        self.assertEqual(
            line,
            "facts 2/5 | pending 2/3 | lessons 1/1 | pairs 1/10 | partial",
        )
        self.assertTrue(line.isascii())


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
            self.assertEqual(
                payload["coverage"]["facts"], {"shown": 2, "total": 2}
            )
            self.assertEqual(
                payload["coverage"]["pairs"], {"scanned": 1, "total": 1}
            )
            self.assertFalse(payload["coverage"]["partial"])

    def test_review_human_output_prints_coverage_line(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            store = MemoryStore(home / "local_memory.db")
            store.add_fact("The API port is 8080", category="tool")
            store.add_fact("The API port is 9090", category="tool")
            store.close()

            args = argparse.Namespace(
                json=False,
                workspace=None,
                peer=None,
                scope=None,
                limit=60,
                facts_limit=500,
                max_pairs=30000,
            )
            output = io.StringIO()
            with patch("core.cli._home", return_value=home):
                with redirect_stdout(output):
                    code = _review(args)
            self.assertEqual(code, 0)
            text = output.getvalue()
            self.assertIn("coverage", text)
            self.assertIn(
                "facts 2/2 | pending 0/0 | lessons 0/0 | pairs 1/1", text
            )
            self.assertIn("1/1 pairs", text)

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


    def test_cli_approval_writes_one_resolution_row_with_actor(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = MemoryStore(Path(tmp) / "memory.db")
            try:
                target = store.add_fact(
                    "The API port is 8080", category="tool"
                )
                observation = store.add_observation(
                    "s1",
                    "The API port is 9090",
                    conflicts_with=int(target["id"]),
                )
                result = _resolve_one(
                    store,
                    int(observation["id"]),
                    resolved_by="tui-review",
                    resolution_reason="cli approval",
                )
                self.assertTrue(result.get("fact_id"))
                resolutions = store.conflict_resolutions_for_fact(
                    int(target["id"])
                )
                self.assertEqual(len(resolutions), 1)
                resolution = resolutions[0]
                self.assertEqual(resolution["resolved_by"], "tui-review")
                self.assertEqual(
                    int(resolution["fact_id"]), int(result["fact_id"])
                )
                self.assertEqual(
                    int(resolution["conflicting_fact_id"]),
                    int(target["id"]),
                )
                stored = store.get_observation(int(observation["id"]))
                self.assertEqual(stored["status"], "accepted")
            finally:
                store.close()

    def test_cli_resolve_one_preserves_missing_and_non_candidate_results(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = MemoryStore(Path(tmp) / "memory.db")
            try:
                self.assertEqual(
                    _resolve_one(store, 999)["status"], "not_found"
                )
                observation = store.add_observation(
                    "s1", "The user prefers dark mode"
                )
                store.resolve_observation(
                    int(observation["id"]), "rejected"
                )
                result = _resolve_one(store, int(observation["id"]))
                self.assertEqual(result["status"], "skipped")
                self.assertIn("status is rejected", result["reason"])
            finally:
                store.close()


    def test_pending_cli_filters_by_peer_and_workspace(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            store = MemoryStore(home / "local_memory.db")
            store.add_observation(
                "s1", "Alpha observation", peer_id="alpha"
            )
            store.add_observation("s2", "Beta observation", peer_id="beta")
            store.add_observation(
                "s3",
                "Other workspace alpha observation",
                peer_id="alpha",
                workspace_id="other",
            )
            store.close()

            args = argparse.Namespace(
                json=True,
                workspace=None,
                peer="alpha",
                scope="",
                all_scopes=False,
                limit=50,
                verbose=False,
            )
            output = io.StringIO()
            with patch("core.cli._home", return_value=home):
                with redirect_stdout(output):
                    code = _pending(args)
            self.assertEqual(code, 0)
            payload = json.loads(output.getvalue())
            self.assertEqual(
                [row["text"] for row in payload["observations"]],
                ["Alpha observation"],
            )

            args.workspace = "other"
            output = io.StringIO()
            with patch("core.cli._home", return_value=home):
                with redirect_stdout(output):
                    code = _pending(args)
            self.assertEqual(code, 0)
            payload = json.loads(output.getvalue())
            self.assertEqual(
                [row["text"] for row in payload["observations"]],
                ["Other workspace alpha observation"],
            )

    def test_candidate_batches_filter_by_peer(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = MemoryStore(Path(tmp) / "memory.db")
            try:
                store.add_observation(
                    "s1", "Alpha observation", peer_id="alpha"
                )
                store.add_observation(
                    "s2", "Beta observation", peer_id="beta"
                )
                rows = [
                    row
                    for batch in _candidate_batches(
                        store,
                        workspace="hermes",
                        scope={"scope_ids": [""]},
                        peer_id="alpha",
                    )
                    for row in batch
                ]
                self.assertEqual(
                    [row["text"] for row in rows], ["Alpha observation"]
                )
            finally:
                store.close()


class ReviewCliFlagTests(unittest.TestCase):
    def _parser(self) -> argparse.ArgumentParser:
        parser = argparse.ArgumentParser(prog="hermes")
        subs = parser.add_subparsers()
        local_memory = subs.add_parser("local-memory")
        cli_module.register_cli(local_memory)
        return parser

    def test_pending_parses_peer_and_workspace(self) -> None:
        args = self._parser().parse_args(
            [
                "local-memory",
                "pending",
                "--peer",
                "alpha",
                "--workspace",
                "other",
            ]
        )
        self.assertEqual(args.peer, "alpha")
        self.assertEqual(args.workspace, "other")

    def test_approve_and_reject_parse_peer_and_workspace(self) -> None:
        for command in ("approve", "reject"):
            args = self._parser().parse_args(
                [
                    "local-memory",
                    command,
                    "--all",
                    "--peer",
                    "alpha",
                    "--workspace",
                    "other",
                ]
            )
            self.assertEqual(args.peer, "alpha")
            self.assertEqual(args.workspace, "other")
            self.assertTrue(args.all)

    def test_pending_defaults_to_local_user_peer(self) -> None:
        args = self._parser().parse_args(["local-memory", "pending"])
        self.assertEqual(args.peer, "local-user")
        self.assertIsNone(args.workspace)


class ReviewPairCapTests(unittest.TestCase):
    def _parser(self) -> argparse.ArgumentParser:
        parser = argparse.ArgumentParser(prog="hermes")
        subs = parser.add_subparsers()
        local_memory = subs.add_parser("local-memory")
        cli_module.register_cli(local_memory)
        return parser

    def test_review_default_pair_cap_is_auto(self) -> None:
        args = self._parser().parse_args(["local-memory", "review"])
        self.assertIsNone(args.max_pairs)

    def test_review_explicit_pair_cap_still_wins(self) -> None:
        args = self._parser().parse_args(
            ["local-memory", "review", "--max-pairs", "5000"]
        )
        self.assertEqual(args.max_pairs, 5000)

    def test_conflicts_default_pair_cap_stays_fifty_thousand(self) -> None:
        args = self._parser().parse_args(["local-memory", "conflicts"])
        self.assertEqual(args.max_pairs, 50000)


if __name__ == "__main__":
    unittest.main()
