"""Reliability release phase 3: safe observation conflict review."""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import core.cli as cli  # noqa: E402
from core.extraction import approve_observation  # noqa: E402
from core.review import (  # noqa: E402
    apply_review_action,
    revalidate_observation_conflicts,
)
from core.store import MemoryStore, ReadOnlyStore  # noqa: E402


def _snapshot(store: MemoryStore) -> dict[str, list[dict]]:
    return {
        "facts": [
            dict(row)
            for row in store._conn.execute("SELECT * FROM facts ORDER BY id").fetchall()
        ],
        "observations": [
            dict(row)
            for row in store._conn.execute(
                "SELECT * FROM observations ORDER BY id"
            ).fetchall()
        ],
        "resolutions": [
            dict(row)
            for row in store._conn.execute(
                "SELECT * FROM conflict_resolutions ORDER BY id"
            ).fetchall()
        ],
    }


class ObservationConflictPhase3Tests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory(prefix="lm-p3-observations-")
        self.home = Path(self.tmp.name)
        (self.home / "local_memory.json").write_text("{}", encoding="utf-8")
        self.store = MemoryStore(self.home / "local_memory.db")

    def tearDown(self) -> None:
        self.store.close()
        self.tmp.cleanup()

    def _run_cli(self, *argv: str) -> tuple[int, str, str]:
        parser = argparse.ArgumentParser(prog="hermes")
        subs = parser.add_subparsers()
        local_memory = subs.add_parser("local-memory")
        cli.register_cli(local_memory)
        args = parser.parse_args(["local-memory", *argv])
        stdout, stderr = io.StringIO(), io.StringIO()
        with mock.patch.object(cli, "_home", return_value=self.home):
            with contextlib.redirect_stdout(stdout):
                with contextlib.redirect_stderr(stderr):
                    code = args.func(args)
        return code, stdout.getvalue(), stderr.getvalue()

    def _seed_fixture(self) -> dict[str, int]:
        """Seed stale+duplicate, stale+new, exact-duplicate, and valid cases."""

        old_dup_target = self.store.add_fact(
            "Deployment target uses port 8080", category="tool"
        )
        duplicate_fact = self.store.add_fact(
            "Deployment target uses port 9090",
            category="tool",
            supersedes_id=int(old_dup_target["id"]),
        )
        stale_dup_obs = self.store.add_observation(
            "s1",
            "Deployment target uses port 9090",
            type="tool",
            conflicts_with=int(old_dup_target["id"]),
            conflict_reason="similar active fact needs review before replacement",
        )

        old_new_target = self.store.add_fact(
            "Legacy release channel uses nightly builds", category="project"
        )
        self.store.add_fact(
            "Release channel uses signed stable builds",
            category="project",
            supersedes_id=int(old_new_target["id"]),
        )
        stale_new_obs = self.store.add_observation(
            "s2",
            "Release signing requires an offline verification step",
            type="project",
            conflicts_with=int(old_new_target["id"]),
            conflict_reason="similar active fact needs review before replacement",
        )

        valid_target = self.store.add_fact(
            "CLI credential lookup uses the profile secret scope",
            category="tool",
        )
        valid_obs = self.store.add_observation(
            "s3",
            "CLI credential lookup reads only the active profile secret scope",
            type="tool",
            conflicts_with=int(valid_target["id"]),
            conflict_reason="similar active fact needs review before replacement",
        )

        other_target = self.store.add_fact(
            "Lightweight search defaults to the local index", category="project"
        )
        exact_target_obs = self.store.add_observation(
            "s4",
            "Lightweight search defaults to the local index",
            type="project",
            conflicts_with=int(other_target["id"]),
            conflict_reason="dream_duplicate: near-duplicate",
        )
        return {
            "old_dup_target": int(old_dup_target["id"]),
            "duplicate_fact": int(duplicate_fact["id"]),
            "stale_dup_obs": int(stale_dup_obs["id"]),
            "old_new_target": int(old_new_target["id"]),
            "stale_new_obs": int(stale_new_obs["id"]),
            "valid_target": int(valid_target["id"]),
            "valid_obs": int(valid_obs["id"]),
            "other_target": int(other_target["id"]),
            "exact_target_obs": int(exact_target_obs["id"]),
        }

    def test_dry_run_classifies_without_writing(self) -> None:
        ids = self._seed_fixture()
        before = _snapshot(self.store)
        report = revalidate_observation_conflicts(self.store, apply=False)
        self.assertTrue(report["read_only"])
        self.assertTrue(report["dry_run"])
        self.assertFalse(report["applied"])
        self.assertEqual(report["candidate_observations"], 4)
        self.assertEqual(report["annotated_observations"], 4)
        self.assertEqual(report["stale_annotations"], 2)
        self.assertEqual(report["exact_duplicates"], 2)
        self.assertEqual(report["valid"], 1)
        self.assertEqual(report["counts"]["stale_also_exact_duplicate"], 1)
        self.assertEqual(report["counts"]["exclusive"]["exact_duplicate"], 1)
        self.assertEqual(report["cleared"], 0)
        self.assertEqual(report["cleared_ids"], [])
        records = {item["id"]: item for item in report["observations"]}
        stale_dup = records[ids["stale_dup_obs"]]
        self.assertEqual(stale_dup["classification"], "stale_annotation")
        self.assertTrue(stale_dup["stale_annotation"])
        self.assertTrue(stale_dup["exact_duplicate"])
        self.assertEqual(stale_dup["duplicate_fact_id"], ids["duplicate_fact"])
        self.assertEqual(stale_dup["target_status"], "retired")
        self.assertEqual(records[ids["stale_new_obs"]]["classification"], "stale_annotation")
        self.assertFalse(records[ids["stale_new_obs"]]["exact_duplicate"])
        self.assertEqual(records[ids["valid_obs"]]["classification"], "valid")
        self.assertEqual(records[ids["exact_target_obs"]]["classification"], "exact_duplicate")
        self.assertFalse(records[ids["exact_target_obs"]]["stale_annotation"])

        # The read-only store path produces the same classification.
        with ReadOnlyStore(self.store.db_path) as readonly:
            readonly_report = readonly.revalidate_observation_conflicts()
        self.assertEqual(readonly_report["counts"], report["counts"])
        with ReadOnlyStore(self.store.db_path) as readonly:
            with self.assertRaises(ValueError):
                readonly.revalidate_observation_conflicts(apply=True)

        self.assertEqual(_snapshot(self.store), before)

    def test_maintain_observations_dry_run_then_apply_clears_only_stale(self) -> None:
        ids = self._seed_fixture()
        before = _snapshot(self.store)
        code, out, err = self._run_cli(
            "maintain", "--observations", "--dry-run", "--json"
        )
        self.assertEqual(code, 0, err)
        payload = json.loads(out)
        self.assertTrue(payload["dry_run"])
        action = payload["actions"]["observations"]
        self.assertEqual(action["stale_annotations"], 2)
        self.assertEqual(action["exact_duplicates"], 2)
        self.assertEqual(action["valid"], 1)
        self.assertEqual(action["cleared"], 0)
        self.assertEqual(_snapshot(self.store), before)

        # --dry-run wins over --yes.
        code, out, err = self._run_cli(
            "maintain", "--observations", "--dry-run", "--yes", "--json"
        )
        self.assertEqual(code, 0, err)
        self.assertEqual(
            json.loads(out)["actions"]["observations"]["cleared"], 0
        )
        self.assertEqual(_snapshot(self.store), before)

        code, out, err = self._run_cli(
            "maintain", "--observations", "--yes", "--json"
        )
        self.assertEqual(code, 0, err)
        applied = json.loads(out)
        action = applied["actions"]["observations"]
        self.assertFalse(applied["dry_run"])
        self.assertFalse(action["read_only"])
        self.assertEqual(action["cleared"], 2)
        self.assertEqual(
            action["cleared_ids"],
            sorted([ids["stale_dup_obs"], ids["stale_new_obs"]]),
        )
        for stale_id in (ids["stale_dup_obs"], ids["stale_new_obs"]):
            row = self.store.get_observation(stale_id)
            self.assertIsNone(row["conflicts_with"])
            self.assertEqual(row["conflict_reason"], "stale conflict target")
            self.assertEqual(row["status"], "candidate")
        for untouched_id in (ids["valid_obs"], ids["exact_target_obs"]):
            row = self.store.get_observation(untouched_id)
            self.assertIsNotNone(row["conflicts_with"])
        self.assertEqual(
            self.store.count_observations(status="candidate"), 4
        )
        after = _snapshot(self.store)
        fact_signature = (
            "id",
            "text",
            "valid_to",
            "superseded_by",
            "updated_at",
        )
        self.assertEqual(
            [
                tuple(row[field] for field in fact_signature)
                for row in after["facts"]
            ],
            [
                tuple(row[field] for field in fact_signature)
                for row in before["facts"]
            ],
        )
        self.assertEqual(after["resolutions"], before["resolutions"])

        # Idempotent: a second apply clears nothing.
        code, out, err = self._run_cli(
            "maintain", "--observations", "--yes", "--json"
        )
        self.assertEqual(code, 0, err)
        second = json.loads(out)["actions"]["observations"]
        self.assertEqual(second["cleared"], 0)
        self.assertEqual(second["stale_annotations"], 0)
        self.assertEqual(second["exact_duplicates"], 1)
        self.assertEqual(
            self.store.count_observations(status="candidate"), 4
        )

    def test_approve_stale_observation_with_exact_duplicate_reinforces(self) -> None:
        ids = self._seed_fixture()
        duplicate_before = self.store.get_fact(ids["duplicate_fact"])
        active_before = {
            int(fact["id"])
            for fact in self.store.list_active_facts(limit=50)
        }
        facts_before = self.store._conn.execute(
            "SELECT COUNT(*) FROM facts"
        ).fetchone()[0]
        row = self.store.get_observation(ids["stale_dup_obs"])
        item = {
            "kind": "pending",
            "key": f"pending:observation:{ids['stale_dup_obs']}",
            "pending": {**row, "_kind": "observation"},
            "actions": ["approve", "reject"],
        }
        result = apply_review_action(
            self.store, item, "approve", actor="tui-review"
        )
        self.assertEqual(result["status"], "approved")
        self.assertEqual(
            self.store._conn.execute("SELECT COUNT(*) FROM facts").fetchone()[0],
            facts_before,
        )
        active_ids = {
            int(fact["id"])
            for fact in self.store.list_active_facts(limit=50)
        }
        self.assertEqual(active_ids, active_before)
        self.assertIn(ids["duplicate_fact"], active_ids)
        duplicate_after = self.store.get_fact(ids["duplicate_fact"])
        self.assertEqual(
            duplicate_after["recall_count"],
            duplicate_before["recall_count"] + 1,
        )
        self.assertGreater(duplicate_after["trust"], duplicate_before["trust"])
        stored = self.store.get_observation(ids["stale_dup_obs"])
        self.assertEqual(stored["status"], "resolved")
        self.assertEqual(stored["resolved_fact_id"], ids["duplicate_fact"])
        self.assertIsNone(stored["conflicts_with"])
        resolutions = self.store.conflict_resolutions_for_fact(
            ids["duplicate_fact"]
        )
        self.assertEqual(len(resolutions), 1)
        self.assertEqual(resolutions[0]["fact_id"], ids["duplicate_fact"])
        self.assertEqual(
            resolutions[0]["conflicting_fact_id"], ids["old_dup_target"]
        )
        self.assertEqual(resolutions[0]["resolved_by"], "tui-review")

    def test_approve_stale_observation_with_new_text_creates_one_fact(self) -> None:
        target = self.store.add_fact(
            "Service listens on legacy port 7000", category="tool"
        )
        replacement = self.store.add_fact(
            "Service listens on current port 7001",
            category="tool",
            supersedes_id=int(target["id"]),
        )
        observation = self.store.add_observation(
            "s-new",
            "Service readiness checks hit the internal health endpoint",
            type="tool",
            conflicts_with=int(target["id"]),
            conflict_reason="similar active fact needs review before replacement",
        )
        facts_before = self.store._conn.execute(
            "SELECT COUNT(*) FROM facts"
        ).fetchone()[0]
        result = approve_observation(
            self.store,
            observation,
            actor="tui",
            reason="approved in Pending",
        )
        self.assertEqual(result["status"], "created")
        new_id = int(result["fact_id"])
        self.assertNotEqual(new_id, int(replacement["id"]))
        self.assertEqual(
            self.store._conn.execute("SELECT COUNT(*) FROM facts").fetchone()[0],
            facts_before + 1,
        )
        created = self.store.get_fact(new_id)
        self.assertIsNotNone(created)
        self.assertEqual(
            created["text"],
            "Service readiness checks hit the internal health endpoint",
        )
        stored = self.store.get_observation(int(observation["id"]))
        self.assertEqual(stored["status"], "accepted")
        self.assertEqual(stored["resolved_fact_id"], new_id)
        self.assertIsNone(stored["conflicts_with"])
        resolutions = self.store.conflict_resolutions_for_fact(new_id)
        self.assertEqual(len(resolutions), 1)
        self.assertEqual(resolutions[0]["resolved_by"], "tui")
        self.assertEqual(
            resolutions[0]["conflicting_fact_id"], int(target["id"])
        )
        # The retired target is untouched and the replacement stays active.
        self.assertIsNone(self.store.get_fact(int(target["id"])))
        self.assertIsNotNone(self.store.get_fact(int(replacement["id"])))

    def test_approve_valid_target_supersedes_and_writes_one_row(self) -> None:
        target = self.store.add_fact(
            "The API port is 8080", category="tool"
        )
        observation = self.store.add_observation(
            "s1",
            "The API port is 9090",
            type="tool",
            conflicts_with=int(target["id"]),
            conflict_reason="similar active fact needs review before replacement",
        )
        result = approve_observation(
            self.store,
            observation,
            actor="tui-review",
            reason="approved in Review",
        )
        self.assertEqual(result["status"], "superseded")
        new_id = int(result["fact_id"])
        self.assertIsNone(self.store.get_fact(int(target["id"])))
        retired_row = self.store.get_fact_any_state(int(target["id"]))
        self.assertEqual(retired_row["superseded_by"], new_id)
        self.assertEqual(
            [fact["text"] for fact in self.store.list_active_facts(limit=20)],
            ["The API port is 9090"],
        )
        stored = self.store.get_observation(int(observation["id"]))
        self.assertEqual(stored["status"], "accepted")
        self.assertEqual(stored["resolved_fact_id"], new_id)
        resolutions = self.store.conflict_resolutions_for_fact(new_id)
        self.assertEqual(len(resolutions), 1)
        self.assertEqual(resolutions[0]["resolved_by"], "tui-review")
        self.assertEqual(
            resolutions[0]["conflicting_fact_id"], int(target["id"])
        )
        # A stale widget row approved twice must not create a second fact or a
        # second resolution row.
        facts_after_first = self.store._conn.execute(
            "SELECT COUNT(*) FROM facts"
        ).fetchone()[0]
        second = approve_observation(
            self.store,
            observation,
            actor="tui-review",
            reason="approved in Review",
        )
        self.assertIn(second["status"], {"duplicate", "created"})
        self.assertEqual(
            self.store._conn.execute("SELECT COUNT(*) FROM facts").fetchone()[0],
            facts_after_first,
        )
        self.assertEqual(
            len(self.store.conflict_resolutions_for_fact(new_id)), 1
        )

    def test_quality_splits_fact_conflicts_from_observation_conflicts(self) -> None:
        left = self.store.add_fact("The API port is 8080", category="tool")
        right = self.store.add_fact("The API port is 9090", category="tool")
        self.store.add_observation(
            "s1",
            "The API port is 9191",
            type="tool",
            conflicts_with=int(left["id"]),
        )
        quality = self.store.quality_report()
        self.assertEqual(quality["open_conflicts"], 1)
        self.assertEqual(quality["pending_observation_conflicts"], 1)
        self.assertFalse(quality["open_conflicts_truncated"])

        # A coexist resolution closes the fact-level conflict.
        self.store.record_conflict_resolution(
            fact_id=int(left["id"]),
            conflicting_fact_id=int(right["id"]),
            resolution="coexist",
            reason="kept both facts after Review",
            resolved_by="tui-review",
        )
        resolved_quality = self.store.quality_report()
        self.assertEqual(resolved_quality["open_conflicts"], 0)
        self.assertEqual(resolved_quality["pending_observation_conflicts"], 1)

        code, out, err = self._run_cli("quality", "--json")
        self.assertEqual(code, 0, err)
        payload = json.loads(out)
        self.assertIn("open_conflicts", payload)
        self.assertIn("pending_observation_conflicts", payload)
        self.assertEqual(payload["open_conflicts"], 0)
        self.assertEqual(payload["pending_observation_conflicts"], 1)

        code, human, err = self._run_cli("quality")
        self.assertEqual(code, 0, err)
        self.assertIn("conflicts=0", human)
        self.assertIn("obs_conflicts=1", human)


if __name__ == "__main__":
    unittest.main()
