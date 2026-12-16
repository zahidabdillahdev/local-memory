"""Phase A review center: queue completeness, triage, and duplicate cleanup."""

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
TESTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(TESTS_DIR))

import core.cli as cli  # noqa: E402
from core.extraction import (  # noqa: E402
    resolve_exact_duplicate_observations,
    revalidate_observation_conflicts,
)
from core.review import build_review_queue  # noqa: E402
from core.store import MemoryStore, ReadOnlyStore  # noqa: E402


def _snapshot(store: MemoryStore) -> dict[str, list[dict]]:
    """Return deep copies of the tables Phase A cleanup must never mutate."""

    def rows(table: str) -> list[dict]:
        return [
            dict(row)
            for row in store._conn.execute(
                f"SELECT * FROM {table} ORDER BY id"
            ).fetchall()
        ]

    return {
        "facts": rows("facts"),
        "observations": rows("observations"),
        "conflict_resolutions": rows("conflict_resolutions"),
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="hermes")
    subs = parser.add_subparsers()
    local_memory = subs.add_parser("local-memory")
    cli.register_cli(local_memory)
    return parser


class PhaseAReviewTestBase(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="lm-review-phase-a-")
        self.home = Path(self._tmp.name)
        (self.home / "local_memory.json").write_text("{}", encoding="utf-8")
        self.store = MemoryStore(self.home / "local_memory.db")

    def tearDown(self) -> None:
        self.store.close()
        self._tmp.cleanup()

    def _cli(self, *argv: str) -> tuple[int, str, str]:
        parser = _build_parser()
        args = parser.parse_args(["local-memory", *argv])
        stdout, stderr = io.StringIO(), io.StringIO()
        with mock.patch.object(cli, "_home", return_value=self.home):
            with contextlib.redirect_stdout(stdout):
                with contextlib.redirect_stderr(stderr):
                    code = args.func(args)
        return code, stdout.getvalue(), stderr.getvalue()

    def _seed_observations(self, count: int) -> list[int]:
        ids: list[int] = []
        for index in range(count):
            row = self.store.add_observation(
                "s",
                f"Pending observation {index:03d}",
            )
            ids.append(int(row["id"]))
        return ids

    def _seed_triage_fixture(self) -> dict[str, int]:
        """Seed every triage bucket plus the stale+duplicate overlap."""

        active = self.store.add_fact(
            "The user prefers dark mode", category="general"
        )
        retired = self.store.add_fact(
            "The deployment port is 8080", category="tool"
        )
        replacement = self.store.add_fact(
            "The deployment port is 9090",
            category="tool",
            supersedes_id=int(retired["id"]),
        )
        ids = {
            "active_a": int(active["id"]),
            "retired_r": int(retired["id"]),
            "replacement_a2": int(replacement["id"]),
        }
        ids["stale_only"] = int(
            self.store.add_observation(
                "s-stale",
                "The deployment port is 7070",
                type="tool",
                conflicts_with=int(retired["id"]),
                conflict_reason="stale annotation",
            )["id"]
        )
        ids["annotated_duplicate"] = int(
            self.store.add_observation(
                "s-ann-dup",
                "The user prefers dark mode",
                type="general",
                conflicts_with=int(active["id"]),
                conflict_reason="annotation duplicate",
            )["id"]
        )
        ids["annotated_conflict"] = int(
            self.store.add_observation(
                "s-ann-conflict",
                "The user prefers light mode",
                type="general",
                conflicts_with=int(active["id"]),
                conflict_reason="annotation conflict",
            )["id"]
        )
        ids["unannotated_duplicate"] = int(
            self.store.add_observation(
                "s-unann-dup",
                "The user prefers dark mode",
                type="general",
            )["id"]
        )
        ids["unannotated_new"] = int(
            self.store.add_observation(
                "s-unann-new",
                "The user uses zsh",
                type="tool",
            )["id"]
        )
        ids["stale_duplicate"] = int(
            self.store.add_observation(
                "s-stale-dup",
                "The user prefers dark mode",
                type="general",
                conflicts_with=int(retired["id"]),
                conflict_reason="stale duplicate annotation",
            )["id"]
        )
        return ids


class ReviewQueueCompletenessTests(PhaseAReviewTestBase):
    def test_build_review_queue_returns_all_235_pending_observations(self) -> None:
        observation_ids = self._seed_observations(235)
        queue = build_review_queue(
            self.store,
            workspace_id="",
            scope_ids=[""],
            item_limit=500,
        )
        self.assertEqual(len(queue["items"]), 235)
        self.assertEqual(queue["counts"]["pending"], 235)
        self.assertEqual(queue["counts"]["total"], 235)
        self.assertEqual(
            queue["coverage"]["pending"], {"shown": 235, "total": 235}
        )
        self.assertFalse(queue["coverage"]["partial"])
        self.assertEqual(queue["limits"]["item_limit"], 500)
        self.assertEqual(queue["limits"]["requested_item_limit"], 500)
        self.assertFalse(queue["limits"]["item_limit_capped"])
        item_ids = {
            int(item["pending"]["id"])
            for item in queue["items"]
            if item["kind"] == "pending"
        }
        self.assertEqual(item_ids, set(observation_ids))
        self.assertEqual(
            queue["triage"]["counts"]["unannotated_pending_observation"], 235
        )
        self.assertEqual(queue["triage"]["counts"]["total"], 235)

    def test_cli_review_limit_500_returns_all_235_items(self) -> None:
        observation_ids = self._seed_observations(235)
        code, out, err = self._cli("review", "--limit", "500", "--json")
        self.assertEqual(code, 0, err)
        self.assertEqual(err, "")
        payload = json.loads(out)
        self.assertTrue(payload["ok"])
        self.assertTrue(payload["read_only"])
        self.assertEqual(len(payload["items"]), 235)
        self.assertEqual(payload["counts"]["pending"], 235)
        self.assertEqual(payload["counts"]["total"], 235)
        self.assertEqual(
            payload["coverage"]["pending"], {"shown": 235, "total": 235}
        )
        self.assertFalse(payload["coverage"]["partial"])
        self.assertEqual(payload["limits"]["item_limit"], 500)
        self.assertFalse(payload["limits"]["item_limit_capped"])
        self.assertEqual(payload["triage"]["counts"]["total"], 235)
        self.assertEqual(
            {
                int(item["pending"]["id"])
                for item in payload["items"]
                if item["kind"] == "pending"
            },
            set(observation_ids),
        )

        code, human, err = self._cli("review", "--limit", "500")
        self.assertEqual(code, 0, err)
        self.assertIn(
            "triage        stale_annotation 0 | exact_duplicate 0 | "
            "annotated_conflict_candidate 0 | "
            "unannotated_pending_observation 235",
            human,
        )
        self.assertIn("pending 235/235", human)

    def test_limit_500_truncates_501_pending_observations_truthfully(self) -> None:
        self._seed_observations(501)
        self.assertEqual(
            len(self.store.list_observations(status="candidate", limit=500)),
            500,
        )
        queue = build_review_queue(
            self.store,
            workspace_id="",
            scope_ids=[""],
            item_limit=500,
        )
        self.assertEqual(len(queue["items"]), 500)
        self.assertEqual(queue["counts"]["pending"], 500)
        self.assertEqual(
            queue["coverage"]["pending"], {"shown": 500, "total": 501}
        )
        self.assertTrue(queue["coverage"]["partial"])
        self.assertEqual(queue["limits"]["item_limit"], 500)
        self.assertFalse(queue["limits"]["item_limit_capped"])
        self.assertEqual(
            queue["coverage"]["triage"],
            {"scanned": 501, "total": 501, "partial": False},
        )

        code, out, err = self._cli("review", "--limit", "500", "--json")
        self.assertEqual(code, 0, err)
        payload = json.loads(out)
        self.assertEqual(len(payload["items"]), 500)
        self.assertEqual(payload["counts"]["pending"], 500)
        self.assertEqual(
            payload["coverage"]["pending"], {"shown": 500, "total": 501}
        )
        self.assertTrue(payload["coverage"]["partial"])
        self.assertEqual(
            len(
                {
                    int(item["pending"]["id"])
                    for item in payload["items"]
                    if item["kind"] == "pending"
                }
            ),
            500,
        )

    def test_list_session_learnings_limit_500_honors_more_than_200(self) -> None:
        for index in range(235):
            self.store.add_session_learning(
                session_id="s",
                text=f"Session lesson {index:03d}",
                content_hash=f"lesson-{index:03d}",
                watermark="1",
            )
        self.assertEqual(
            len(
                self.store.list_session_learnings(
                    status="candidate", limit=500
                )
            ),
            235,
        )
        self.assertEqual(
            len(
                self.store.list_session_learnings(
                    status="candidate", limit=200
                )
            ),
            200,
        )
        queue = build_review_queue(
            self.store,
            workspace_id="",
            scope_ids=[""],
            item_limit=500,
        )
        self.assertEqual(len(queue["items"]), 235)
        self.assertEqual(queue["counts"]["pending"], 235)
        self.assertEqual(
            queue["coverage"]["lessons"], {"shown": 235, "total": 235}
        )
        self.assertFalse(queue["coverage"]["partial"])
        lesson_items = [
            item
            for item in queue["items"]
            if item["kind"] == "pending" and item["subkind"] == "lesson"
        ]
        self.assertEqual(len(lesson_items), 235)
        self.assertEqual(
            lesson_items[0]["reason"], "session lesson needs a decision"
        )

    def test_item_limit_200_keeps_tui_cap_and_reports_partial(self) -> None:
        self._seed_observations(235)
        queue = build_review_queue(
            self.store,
            workspace_id="",
            scope_ids=[""],
            item_limit=200,
        )
        self.assertEqual(len(queue["items"]), 200)
        self.assertEqual(queue["counts"]["pending"], 200)
        self.assertEqual(
            queue["coverage"]["pending"], {"shown": 200, "total": 235}
        )
        self.assertTrue(queue["coverage"]["partial"])
        self.assertEqual(queue["limits"]["item_limit"], 200)
        self.assertFalse(queue["limits"]["item_limit_capped"])
        # TUI keeps its explicit 200-row cap even though review's cap moved.
        tui_source = (ROOT / "tui" / "data.py").read_text(encoding="utf-8")
        self.assertRegex(tui_source, r"item_limit\s*=\s*200\b")

    def test_review_limit_above_5000_caps_and_warns(self) -> None:
        self._seed_observations(3)
        queue = build_review_queue(
            self.store,
            workspace_id="",
            scope_ids=[""],
            item_limit=10000,
        )
        self.assertEqual(queue["limits"]["item_limit"], 5000)
        self.assertEqual(queue["limits"]["requested_item_limit"], 10000)
        self.assertTrue(queue["limits"]["item_limit_capped"])
        self.assertEqual(queue["limits"]["max_item_limit"], 5000)

        code, out, err = self._cli("review", "--limit", "10000", "--json")
        self.assertEqual(code, 0, err)
        payload = json.loads(out)
        self.assertEqual(payload["limits"]["item_limit"], 5000)
        self.assertEqual(payload["limits"]["requested_item_limit"], 10000)
        self.assertTrue(payload["limits"]["item_limit_capped"])
        self.assertEqual(payload["limits"]["max_item_limit"], 5000)

        code, human, err = self._cli("review", "--limit", "10000")
        self.assertEqual(code, 0, err)
        self.assertIn("limit capped", human)
        self.assertIn("requested 10000", human)
        self.assertIn("max 5000", human)

    def test_human_review_limit_500_shows_triage_and_cleanup_hint(self) -> None:
        ids = self._seed_triage_fixture()
        code, human, err = self._cli("review", "--limit", "500")
        self.assertEqual(code, 0, err)
        self.assertIn("triage", human)
        self.assertIn("stale_annotation 2", human)
        self.assertIn("exact_duplicate 2", human)
        self.assertIn("annotated_conflict_candidate 1", human)
        self.assertIn("unannotated_pending_observation 1", human)
        self.assertIn("cleanup", human)
        self.assertIn("3 exact duplicate observation(s)", human)
        self.assertIn("--resolve-exact-duplicates", human)
        self.assertIn("[exact_duplicate]", human)
        self.assertIn("[stale_annotation]", human)
        self.assertIn(
            f"exact duplicate of active fact #{ids['active_a']}", human
        )

    def test_review_facts_limit_above_2000_caps_and_warns(self) -> None:
        self._seed_triage_fixture()
        code, out, err = self._cli(
            "review", "--facts-limit", "3000", "--json"
        )
        self.assertEqual(code, 0, err)
        limits = json.loads(out)["limits"]
        self.assertEqual(limits["facts_limit"], 2000)
        self.assertEqual(limits["requested_facts_limit"], 3000)
        self.assertTrue(limits["facts_limit_capped"])

        code, human, err = self._cli("review", "--facts-limit", "3000")
        self.assertEqual(code, 0, err)
        self.assertIn("limit capped", human)
        self.assertIn("facts requested 3000", human)
        self.assertIn("max 2000", human)


class ObservationTriageTests(PhaseAReviewTestBase):
    def test_triage_groups_partition_candidates_deterministically(self) -> None:
        ids = self._seed_triage_fixture()
        queue = build_review_queue(
            self.store,
            workspace_id="",
            scope_ids=[""],
            item_limit=500,
        )
        triage = queue["triage"]
        self.assertEqual(triage["source"], "revalidate_observation_conflicts")
        self.assertEqual(
            list(triage["groups"]),
            [
                "stale_annotation",
                "exact_duplicate",
                "annotated_conflict_candidate",
                "unannotated_pending_observation",
            ],
        )
        self.assertEqual(
            triage["counts"],
            {
                "stale_annotation": 2,
                "exact_duplicate": 2,
                "annotated_conflict_candidate": 1,
                "unannotated_pending_observation": 1,
                "total": 6,
            },
        )
        self.assertEqual(
            triage["groups"]["stale_annotation"]["ids"],
            [ids["stale_only"], ids["stale_duplicate"]],
        )
        self.assertEqual(
            triage["groups"]["exact_duplicate"]["ids"],
            [ids["annotated_duplicate"], ids["unannotated_duplicate"]],
        )
        self.assertEqual(
            triage["groups"]["annotated_conflict_candidate"]["ids"],
            [ids["annotated_conflict"]],
        )
        self.assertEqual(
            triage["groups"]["unannotated_pending_observation"]["ids"],
            [ids["unannotated_new"]],
        )
        for group in triage["groups"].values():
            self.assertEqual(group["count"], len(group["ids"]))
            self.assertEqual(
                [item["observation_id"] for item in group["items"]],
                group["ids"],
            )
        stale_items = {
            item["observation_id"]: item
            for item in triage["groups"]["stale_annotation"]["items"]
        }
        self.assertEqual(
            stale_items[ids["stale_only"]]["target_status"], "retired"
        )
        self.assertIsNone(
            stale_items[ids["stale_only"]]["duplicate_fact_id"]
        )
        self.assertEqual(
            stale_items[ids["stale_duplicate"]]["duplicate_fact_id"],
            ids["active_a"],
        )
        self.assertEqual(
            stale_items[ids["stale_duplicate"]]["target_status"], "retired"
        )
        self.assertEqual(
            triage["observations"],
            {"scanned": 6, "total": 6, "partial": False},
        )
        self.assertFalse(triage["partial"])
        self.assertEqual(
            triage["overlap"],
            {"stale_annotation_and_exact_duplicate": 1},
        )
        cleanup = triage["exact_duplicate_cleanup"]
        self.assertEqual(cleanup["eligible"], 3)
        self.assertEqual(
            cleanup["eligible_ids"],
            [
                ids["annotated_duplicate"],
                ids["unannotated_duplicate"],
                ids["stale_duplicate"],
            ],
        )
        self.assertIn("--resolve-exact-duplicates", cleanup["command"])
        self.assertEqual(queue["counts"]["pending"], 6)
        self.assertFalse(queue["coverage"]["partial"])
        self.assertEqual(
            queue["coverage"]["triage"],
            {"scanned": 6, "total": 6, "partial": False},
        )

    def test_pending_items_expose_triage_fields_and_reasons(self) -> None:
        ids = self._seed_triage_fixture()
        queue = build_review_queue(
            self.store,
            workspace_id="",
            scope_ids=[""],
            item_limit=500,
        )
        pending = {
            int(item["pending"]["id"]): item
            for item in queue["items"]
            if item["kind"] == "pending"
            and item["subkind"] == "observation"
        }
        observation_keys = (
            "stale_only",
            "annotated_duplicate",
            "annotated_conflict",
            "unannotated_duplicate",
            "unannotated_new",
            "stale_duplicate",
        )
        self.assertEqual(set(pending), {ids[key] for key in observation_keys})
        for item in pending.values():
            for field in (
                "triage_group",
                "classification",
                "cleanup_eligible",
                "duplicate_fact_id",
            ):
                self.assertIn(field, item)

        expected = {
            "stale_only": (
                "stale_annotation",
                "stale_annotation",
                False,
                None,
                "retired",
                "stale conflict annotation; target is no longer active",
            ),
            "stale_duplicate": (
                "stale_annotation",
                "stale_annotation",
                True,
                ids["active_a"],
                "retired",
                "stale conflict annotation; target is no longer active",
            ),
            "annotated_duplicate": (
                "exact_duplicate",
                "exact_duplicate",
                True,
                ids["active_a"],
                "active",
                f"exact duplicate of active fact #{ids['active_a']}",
            ),
            "unannotated_duplicate": (
                "exact_duplicate",
                "exact_duplicate",
                True,
                ids["active_a"],
                "unannotated",
                f"exact duplicate of active fact #{ids['active_a']}",
            ),
            "annotated_conflict": (
                "annotated_conflict_candidate",
                "valid",
                False,
                None,
                "active",
                "possible conflict with an existing fact",
            ),
            "unannotated_new": (
                "unannotated_pending_observation",
                "unannotated",
                False,
                None,
                "unannotated",
                "observation needs a decision",
            ),
        }
        for key, values in expected.items():
            item = pending[ids[key]]
            (
                triage_group,
                classification,
                cleanup_eligible,
                duplicate_fact_id,
                target_status,
                reason,
            ) = values
            self.assertEqual(item["triage_group"], triage_group, key)
            self.assertEqual(item["classification"], classification, key)
            self.assertEqual(
                item["cleanup_eligible"], cleanup_eligible, key
            )
            self.assertEqual(
                item["duplicate_fact_id"], duplicate_fact_id, key
            )
            self.assertEqual(
                item["conflict_target_status"], target_status, key
            )
            self.assertEqual(item["reason"], reason, key)

    def test_review_cli_json_includes_triage_and_limits(self) -> None:
        ids = self._seed_triage_fixture()
        code, out, err = self._cli("review", "--limit", "500", "--json")
        self.assertEqual(code, 0, err)
        payload = json.loads(out)
        self.assertIn("triage", payload)
        self.assertIn("limits", payload)
        self.assertEqual(payload["limits"]["item_limit"], 500)
        self.assertFalse(payload["limits"]["item_limit_capped"])
        self.assertEqual(
            payload["triage"]["counts"],
            {
                "stale_annotation": 2,
                "exact_duplicate": 2,
                "annotated_conflict_candidate": 1,
                "unannotated_pending_observation": 1,
                "total": 6,
            },
        )
        self.assertEqual(
            payload["triage"]["observations"],
            {"scanned": 6, "total": 6, "partial": False},
        )
        self.assertEqual(
            payload["triage"]["overlap"],
            {"stale_annotation_and_exact_duplicate": 1},
        )
        cleanup = payload["triage"]["exact_duplicate_cleanup"]
        self.assertEqual(cleanup["eligible"], 3)
        self.assertEqual(
            cleanup["eligible_ids"],
            [
                ids["annotated_duplicate"],
                ids["unannotated_duplicate"],
                ids["stale_duplicate"],
            ],
        )
        pending = {
            int(item["pending"]["id"]): item
            for item in payload["items"]
            if item["kind"] == "pending"
        }
        self.assertEqual(payload["counts"]["pending"], 6)
        self.assertEqual(
            pending[ids["stale_duplicate"]]["triage_group"],
            "stale_annotation",
        )
        self.assertTrue(
            pending[ids["stale_duplicate"]]["cleanup_eligible"]
        )
        self.assertEqual(
            pending[ids["unannotated_duplicate"]]["triage_group"],
            "exact_duplicate",
        )
        self.assertIsNone(
            pending[ids["stale_only"]]["duplicate_fact_id"]
        )

    def test_revalidate_candidates_default_and_legacy_scan(self) -> None:
        ids = self._seed_triage_fixture()
        default_scan = revalidate_observation_conflicts(self.store)
        explicit_full = revalidate_observation_conflicts(
            self.store, include_unannotated=True
        )
        for report in (default_scan, explicit_full):
            self.assertTrue(report["read_only"])
            self.assertFalse(report["applied"])
            self.assertEqual(report["candidate_observations"], 6)
            self.assertEqual(report["candidates_scanned"], 6)
            self.assertEqual(report["annotated_observations"], 4)
            self.assertEqual(report["unannotated_pending"], 1)
            self.assertEqual(report["stale_annotations"], 2)
            self.assertEqual(report["exact_duplicates"], 3)
            self.assertEqual(report["valid"], 1)
            self.assertFalse(report["partial"])
            self.assertEqual(
                report["stale_annotation_ids"],
                [ids["stale_only"], ids["stale_duplicate"]],
            )
            self.assertEqual(
                report["exact_duplicate_ids"],
                [
                    ids["annotated_duplicate"],
                    ids["unannotated_duplicate"],
                    ids["stale_duplicate"],
                ],
            )
            self.assertEqual(
                report["valid_ids"], [ids["annotated_conflict"]]
            )
            self.assertEqual(
                report["unannotated_pending_ids"], [ids["unannotated_new"]]
            )
            self.assertEqual(
                report["counts"]["exclusive"],
                {
                    "stale_annotation": 2,
                    "exact_duplicate": 2,
                    "valid": 1,
                    "annotated_conflict_candidate": 1,
                    "unannotated_pending_observation": 1,
                },
            )
            self.assertEqual(
                report["counts"]["stale_also_exact_duplicate"], 1
            )
            self.assertEqual(report["triage"]["counts"]["total"], 6)
            self.assertEqual(
                report["triage"]["observations"],
                {"scanned": 6, "total": 6, "partial": False},
            )
            self.assertEqual(
                report["triage"]["overlap"],
                {"stale_annotation_and_exact_duplicate": 1},
            )
        self.assertEqual(default_scan["counts"], explicit_full["counts"])
        self.assertEqual(
            default_scan["triage"]["counts"],
            explicit_full["triage"]["counts"],
        )

        # Legacy annotation audit remains reachable and truthful.
        annotated_only = revalidate_observation_conflicts(
            self.store, include_unannotated=False
        )
        self.assertEqual(annotated_only["candidate_observations"], 6)
        self.assertEqual(annotated_only["candidates_scanned"], 4)
        self.assertEqual(annotated_only["annotated_observations"], 4)
        self.assertEqual(annotated_only["unannotated_pending"], 0)
        self.assertEqual(annotated_only["stale_annotations"], 2)
        self.assertEqual(annotated_only["exact_duplicates"], 2)
        self.assertEqual(annotated_only["valid"], 1)
        self.assertTrue(annotated_only["partial"])
        self.assertEqual(
            annotated_only["counts"]["exclusive"],
            {
                "stale_annotation": 2,
                "exact_duplicate": 1,
                "valid": 1,
                "annotated_conflict_candidate": 1,
                "unannotated_pending_observation": 0,
            },
        )
        self.assertEqual(
            annotated_only["exact_duplicate_ids"],
            [ids["annotated_duplicate"], ids["stale_duplicate"]],
        )
        self.assertEqual(annotated_only["unannotated_pending_ids"], [])
        annotated_ids = [
            record["observation_id"]
            for record in annotated_only["observations"]
        ]
        self.assertEqual(
            annotated_ids,
            [
                ids["stale_only"],
                ids["annotated_duplicate"],
                ids["annotated_conflict"],
                ids["stale_duplicate"],
            ],
        )
        self.assertTrue(
            all(
                record["annotated"]
                for record in annotated_only["observations"]
            )
        )
        self.assertEqual(
            annotated_only["triage"]["observations"],
            {"scanned": 4, "total": 6, "partial": True},
        )
        self.assertTrue(annotated_only["triage"]["partial"])
        self.assertEqual(annotated_only["triage"]["counts"]["total"], 4)

    def test_triage_and_queue_isolate_peer_workspace_and_scope(self) -> None:
        def seed_boundary(
            prefix: str,
            *,
            peer: str = "local-user",
            workspace: str = "hermes",
            scope: str = "",
        ) -> dict[str, int]:
            active = self.store.add_fact(
                f"{prefix} active fact",
                peer_id=peer,
                workspace_id=workspace,
                scope_id=scope,
            )
            retired = self.store.add_fact(
                f"{prefix} retired fact",
                peer_id=peer,
                workspace_id=workspace,
                scope_id=scope,
            )
            replacement = self.store.add_fact(
                f"{prefix} replacement fact",
                peer_id=peer,
                workspace_id=workspace,
                scope_id=scope,
                supersedes_id=int(retired["id"]),
            )
            duplicate = self.store.add_observation(
                f"{prefix}-dup",
                f"{prefix} active fact",
                peer_id=peer,
                workspace_id=workspace,
                scope_id=scope,
            )
            stale = self.store.add_observation(
                f"{prefix}-stale",
                f"{prefix} stale text",
                peer_id=peer,
                workspace_id=workspace,
                scope_id=scope,
                conflicts_with=int(retired["id"]),
                conflict_reason="stale annotation",
            )
            return {
                "active": int(active["id"]),
                "retired": int(retired["id"]),
                "replacement": int(replacement["id"]),
                "duplicate": int(duplicate["id"]),
                "stale": int(stale["id"]),
            }

        in_scope = seed_boundary("InScope")
        beta_scope = seed_boundary("BetaScope", scope="git:beta")
        other_workspace = seed_boundary(
            "OtherWorkspace", workspace="other"
        )
        other_peer = seed_boundary("PeerB", peer="peer-b")

        queue = build_review_queue(
            self.store,
            peer_id="local-user",
            workspace_id="hermes",
            scope_ids=[""],
            item_limit=500,
        )
        pending_ids = {
            int(item["pending"]["id"])
            for item in queue["items"]
            if item["kind"] == "pending"
        }
        self.assertEqual(
            pending_ids,
            {in_scope["duplicate"], in_scope["stale"]},
        )
        self.assertEqual(queue["counts"]["pending"], 2)
        self.assertEqual(
            queue["coverage"]["pending"], {"shown": 2, "total": 2}
        )
        self.assertFalse(queue["coverage"]["partial"])
        self.assertEqual(
            queue["triage"]["counts"],
            {
                "stale_annotation": 1,
                "exact_duplicate": 1,
                "annotated_conflict_candidate": 0,
                "unannotated_pending_observation": 0,
                "total": 2,
            },
        )
        triage_ids = {
            item["observation_id"]
            for group in queue["triage"]["groups"].values()
            for item in group["items"]
        }
        self.assertEqual(
            triage_ids,
            {in_scope["duplicate"], in_scope["stale"]},
        )
        out_of_scope_ids = {
            boundary["duplicate"]
            for boundary in (beta_scope, other_workspace, other_peer)
        } | {
            boundary["stale"]
            for boundary in (beta_scope, other_workspace, other_peer)
        }
        self.assertTrue(pending_ids.isdisjoint(out_of_scope_ids))
        self.assertTrue(triage_ids.isdisjoint(out_of_scope_ids))

        report = revalidate_observation_conflicts(
            self.store,
            include_unannotated=True,
            peer_id="local-user",
            workspace_id="hermes",
            scope_ids=[""],
        )
        self.assertEqual(report["candidate_observations"], 2)
        self.assertEqual(report["candidates_scanned"], 2)
        self.assertEqual(report["triage"]["counts"]["total"], 2)

        expanded = build_review_queue(
            self.store,
            peer_id="local-user",
            workspace_id="hermes",
            scope_ids=["", "git:beta"],
            item_limit=500,
        )
        self.assertEqual(expanded["counts"]["pending"], 4)
        self.assertEqual(
            expanded["triage"]["counts"],
            {
                "stale_annotation": 2,
                "exact_duplicate": 2,
                "annotated_conflict_candidate": 0,
                "unannotated_pending_observation": 0,
                "total": 4,
            },
        )

        all_scopes = build_review_queue(
            self.store,
            peer_id="local-user",
            workspace_id="",
            all_scopes=True,
            item_limit=500,
        )
        self.assertEqual(all_scopes["counts"]["pending"], 6)
        self.assertEqual(all_scopes["triage"]["counts"]["total"], 6)

        peer_queue = build_review_queue(
            self.store,
            peer_id="peer-b",
            workspace_id="hermes",
            scope_ids=[""],
            item_limit=500,
        )
        self.assertEqual(peer_queue["counts"]["pending"], 2)
        self.assertEqual(
            {
                int(item["pending"]["id"])
                for item in peer_queue["items"]
                if item["kind"] == "pending"
            },
            {other_peer["duplicate"], other_peer["stale"]},
        )

        code, out, err = self._cli(
            "review",
            "--workspace",
            "hermes",
            "--scope",
            "",
            "--peer",
            "local-user",
            "--json",
        )
        self.assertEqual(code, 0, err)
        payload = json.loads(out)
        self.assertEqual(payload["counts"]["pending"], 2)
        self.assertEqual(payload["triage"]["counts"]["total"], 2)
        self.assertEqual(
            {
                int(item["pending"]["id"])
                for item in payload["items"]
                if item["kind"] == "pending"
            },
            {in_scope["duplicate"], in_scope["stale"]},
        )


class DuplicateCleanupTests(PhaseAReviewTestBase):
    def test_cleanup_dry_run_default_writes_nothing(self) -> None:
        ids = self._seed_triage_fixture()
        before = _snapshot(self.store)
        code, out, err = self._cli(
            "maintain",
            "--observations",
            "--resolve-exact-duplicates",
            "--json",
        )
        self.assertEqual(code, 0, err)
        self.assertEqual(err, "")
        payload = json.loads(out)
        self.assertTrue(payload["dry_run"])
        self.assertTrue(payload["read_only"])
        action = payload["actions"]["observations"]
        self.assertEqual(action["cleared"], 0)
        cleanup = action["duplicate_cleanup"]
        self.assertTrue(cleanup["dry_run"])
        self.assertEqual(cleanup["eligible"], 3)
        self.assertEqual(cleanup["would_resolve"], 3)
        self.assertEqual(cleanup["resolved"], 0)
        self.assertEqual(cleanup["resolved_ids"], [])
        self.assertEqual(
            cleanup["eligible_ids"],
            [
                ids["annotated_duplicate"],
                ids["unannotated_duplicate"],
                ids["stale_duplicate"],
            ],
        )
        self.assertEqual(len(cleanup["items"]), 3)
        self.assertTrue(
            all(item["status"] == "proposed" for item in cleanup["items"])
        )
        self.assertTrue(
            all(item["resolved"] is False for item in cleanup["items"])
        )
        self.assertTrue(
            all(
                f"exact duplicate of active fact #{ids['active_a']}"
                in item["resolution_reason"]
                for item in cleanup["items"]
            )
        )
        self.assertEqual(_snapshot(self.store), before)

        code, out, err = self._cli(
            "maintain",
            "--observations",
            "--resolve-exact-duplicates",
            "--dry-run",
            "--yes",
            "--json",
        )
        self.assertEqual(code, 0, err)
        dry_yes = json.loads(out)
        self.assertTrue(dry_yes["dry_run"])
        dry_cleanup = dry_yes["actions"]["observations"]["duplicate_cleanup"]
        self.assertTrue(dry_cleanup["dry_run"])
        self.assertEqual(dry_cleanup["resolved"], 0)
        self.assertEqual(dry_cleanup["resolved_ids"], [])
        self.assertEqual(_snapshot(self.store), before)

    def test_cleanup_yes_resolves_only_exact_duplicates_with_audit(self) -> None:
        ids = self._seed_triage_fixture()
        # A pre-existing resolution row proves cleanup leaves the table alone.
        self.store.record_conflict_resolution(
            fact_id=ids["active_a"],
            conflicting_fact_id=ids["retired_r"],
            resolution="keep_left",
            reason="phase-a baseline row",
            resolved_by="fixture",
        )
        before = _snapshot(self.store)
        code, out, err = self._cli(
            "maintain",
            "--observations",
            "--resolve-exact-duplicates",
            "--yes",
            "--by",
            "review-bot",
            "--reason",
            "phase-a dedupe",
            "--json",
        )
        self.assertEqual(code, 0, err)
        self.assertEqual(err, "")
        payload = json.loads(out)
        self.assertFalse(payload["dry_run"])
        self.assertFalse(payload["read_only"])
        action = payload["actions"]["observations"]
        self.assertEqual(action["cleared"], 2)
        self.assertEqual(
            sorted(action["cleared_ids"]),
            sorted([ids["stale_only"], ids["stale_duplicate"]]),
        )
        self.assertEqual(action["resolved_duplicates"], 3)
        cleanup = action["duplicate_cleanup"]
        self.assertFalse(cleanup["dry_run"])
        self.assertEqual(cleanup["eligible"], 3)
        self.assertEqual(cleanup["resolved"], 3)
        self.assertEqual(cleanup["would_resolve"], 0)
        self.assertEqual(
            cleanup["resolved_ids"],
            [
                ids["annotated_duplicate"],
                ids["unannotated_duplicate"],
                ids["stale_duplicate"],
            ],
        )
        self.assertEqual(
            cleanup["eligible_ids"], cleanup["resolved_ids"]
        )
        self.assertEqual(cleanup["actor"], "review-bot")
        self.assertEqual(cleanup["reason"], "phase-a dedupe")
        self.assertEqual(cleanup["skipped"], [])
        self.assertEqual(cleanup["errors"], [])
        self.assertTrue(
            all(item["status"] == "resolved" for item in cleanup["items"])
        )
        for item in cleanup["items"]:
            self.assertIn("phase-a dedupe", item["resolution_reason"])
            self.assertIn(
                f"exact duplicate of active fact #{ids['active_a']}",
                item["resolution_reason"],
            )

        for observation_id in (
            ids["annotated_duplicate"],
            ids["unannotated_duplicate"],
            ids["stale_duplicate"],
        ):
            row = self.store.get_observation(observation_id)
            self.assertEqual(row["status"], "resolved")
            self.assertEqual(row["resolved_fact_id"], ids["active_a"])
            self.assertEqual(row["resolved_by"], "review-bot")
            self.assertIn("phase-a dedupe", row["resolution_reason"])
            self.assertIn(
                f"exact duplicate of active fact #{ids['active_a']}",
                row["resolution_reason"],
            )
            self.assertIsNone(row["conflicts_with"])
            self.assertIsNone(row["conflict_reason"])
            self.assertTrue(row["resolved_at"])

        stale_only = self.store.get_observation(ids["stale_only"])
        self.assertEqual(stale_only["status"], "candidate")
        self.assertIsNone(stale_only["conflicts_with"])
        self.assertEqual(
            stale_only["conflict_reason"], "stale conflict target"
        )
        self.assertIsNone(stale_only["resolved_fact_id"])
        self.assertIsNone(stale_only["resolved_by"])
        self.assertIsNone(stale_only["resolution_reason"])
        self.assertIn(ids["stale_only"], action["cleared_ids"])

        annotated_conflict = self.store.get_observation(
            ids["annotated_conflict"]
        )
        self.assertEqual(annotated_conflict["status"], "candidate")
        self.assertEqual(
            annotated_conflict["conflicts_with"], ids["active_a"]
        )
        self.assertEqual(
            annotated_conflict["conflict_reason"], "annotation conflict"
        )
        self.assertIsNone(annotated_conflict["resolved_fact_id"])

        unannotated_new = self.store.get_observation(
            ids["unannotated_new"]
        )
        self.assertEqual(unannotated_new["status"], "candidate")
        self.assertIsNone(unannotated_new["conflicts_with"])
        self.assertIsNone(unannotated_new["resolved_fact_id"])
        self.assertIsNone(unannotated_new["resolved_by"])
        self.assertIsNone(unannotated_new["resolution_reason"])

        self.assertEqual(
            self.store.count_observations(status="accepted"), 0
        )
        self.assertEqual(
            self.store.count_observations(status="resolved"), 3
        )
        self.assertEqual(
            self.store.count_observations(status="candidate"), 3
        )
        stats = self.store.observation_stats()
        self.assertNotIn("accepted", stats)
        self.assertEqual(stats.get("resolved"), 3)
        self.assertEqual(stats.get("candidate"), 3)

        after = _snapshot(self.store)
        self.assertEqual(after["facts"], before["facts"])
        self.assertEqual(
            after["conflict_resolutions"], before["conflict_resolutions"]
        )
        self.assertEqual(len(after["conflict_resolutions"]), 1)

        # A second apply is idempotent and leaves every row as-is.
        code, out, err = self._cli(
            "maintain",
            "--observations",
            "--resolve-exact-duplicates",
            "--yes",
            "--json",
        )
        self.assertEqual(code, 0, err)
        second = json.loads(out)["actions"]["observations"]
        second_cleanup = second["duplicate_cleanup"]
        self.assertEqual(second["cleared"], 0)
        self.assertEqual(second["resolved_duplicates"], 0)
        self.assertEqual(second_cleanup["eligible"], 0)
        self.assertEqual(second_cleanup["resolved"], 0)
        self.assertEqual(second_cleanup["resolved_ids"], [])
        self.assertEqual(
            self.store.count_observations(status="candidate"), 3
        )
        self.assertEqual(
            self.store.count_observations(status="resolved"), 3
        )
        self.assertEqual(_snapshot(self.store), after)

    def test_cleanup_without_flag_clears_stale_annotations_only(self) -> None:
        ids = self._seed_triage_fixture()
        before = _snapshot(self.store)
        code, out, err = self._cli(
            "maintain", "--observations", "--yes", "--json"
        )
        self.assertEqual(code, 0, err)
        action = json.loads(out)["actions"]["observations"]
        self.assertNotIn("duplicate_cleanup", action)
        self.assertNotIn("resolved_duplicates", action)
        self.assertEqual(action["cleared"], 2)
        self.assertEqual(
            sorted(action["cleared_ids"]),
            sorted([ids["stale_only"], ids["stale_duplicate"]]),
        )
        self.assertEqual(action["counts"]["candidates_scanned"], 4)
        self.assertEqual(
            self.store.count_observations(status="candidate"), 6
        )
        for observation_id in (ids["stale_only"], ids["stale_duplicate"]):
            row = self.store.get_observation(observation_id)
            self.assertEqual(row["status"], "candidate")
            self.assertIsNone(row["conflicts_with"])
            self.assertEqual(
                row["conflict_reason"], "stale conflict target"
            )
        for observation_id in (
            ids["annotated_duplicate"],
            ids["unannotated_duplicate"],
            ids["stale_duplicate"],
        ):
            row = self.store.get_observation(observation_id)
            self.assertEqual(row["status"], "candidate")
            self.assertIsNone(row["resolved_fact_id"])
            self.assertIsNone(row["resolved_by"])
        annotated_duplicate = self.store.get_observation(
            ids["annotated_duplicate"]
        )
        self.assertEqual(
            annotated_duplicate["conflicts_with"], ids["active_a"]
        )
        self.assertEqual(
            annotated_duplicate["conflict_reason"], "annotation duplicate"
        )
        annotated_conflict = self.store.get_observation(
            ids["annotated_conflict"]
        )
        self.assertEqual(annotated_conflict["status"], "candidate")
        self.assertEqual(
            annotated_conflict["conflicts_with"], ids["active_a"]
        )
        unannotated_new = self.store.get_observation(
            ids["unannotated_new"]
        )
        self.assertEqual(unannotated_new["status"], "candidate")
        self.assertEqual(
            self.store.count_observations(status="resolved"), 0
        )
        self.assertEqual(
            self.store.count_observations(status="accepted"), 0
        )
        after = _snapshot(self.store)
        self.assertEqual(after["facts"], before["facts"])
        self.assertEqual(
            after["conflict_resolutions"], before["conflict_resolutions"]
        )

    def test_resolve_exact_duplicates_requires_observations(self) -> None:
        self._seed_triage_fixture()
        before = _snapshot(self.store)
        code, out, err = self._cli(
            "maintain",
            "--resolve-exact-duplicates",
            "--yes",
            "--json",
        )
        self.assertEqual(code, 2)
        self.assertEqual(out, "")
        self.assertIn("requires --observations", err)
        self.assertEqual(_snapshot(self.store), before)

    def test_human_cleanup_output_reports_counts_and_actor(self) -> None:
        self._seed_triage_fixture()
        before = _snapshot(self.store)
        code, out, err = self._cli(
            "maintain", "--observations", "--resolve-exact-duplicates"
        )
        self.assertEqual(code, 0, err)
        self.assertIn("local-memory maintain (dry-run)", out)
        self.assertIn("3 eligible", out)
        self.assertIn("0 resolved", out)
        self.assertIn("would resolve with --yes", out)
        self.assertIn("actor cli-maintain", out)
        self.assertEqual(_snapshot(self.store), before)

        code, out, err = self._cli(
            "maintain",
            "--observations",
            "--resolve-exact-duplicates",
            "--yes",
            "--by",
            "review-bot",
            "--reason",
            "phase-a dedupe",
        )
        self.assertEqual(code, 0, err)
        self.assertIn("local-memory maintain (applied)", out)
        self.assertIn("3 eligible", out)
        self.assertIn("3 resolved", out)
        self.assertIn("actor review-bot", out)

    def test_resolve_exact_duplicate_observations_readonly_store(self) -> None:
        ids = self._seed_triage_fixture()
        before = _snapshot(self.store)
        with ReadOnlyStore(self.store.db_path) as readonly:
            dry = resolve_exact_duplicate_observations(
                readonly, apply=False
            )
            self.assertTrue(dry["dry_run"])
            self.assertEqual(dry["eligible"], 3)
            self.assertEqual(dry["would_resolve"], 3)
            self.assertEqual(dry["resolved"], 0)
            self.assertEqual(dry["resolved_ids"], [])
            self.assertEqual(
                dry["eligible_ids"],
                [
                    ids["annotated_duplicate"],
                    ids["unannotated_duplicate"],
                    ids["stale_duplicate"],
                ],
            )
            self.assertTrue(
                all(item["status"] == "proposed" for item in dry["items"])
            )
            with self.assertRaises(ValueError) as captured:
                resolve_exact_duplicate_observations(readonly, apply=True)
            self.assertIn(
                "resolve_duplicate_observation",
                str(captured.exception),
            )
        self.assertEqual(_snapshot(self.store), before)


class ReviewTriageResponseBoundsTests(PhaseAReviewTestBase):
    def test_revalidate_response_bounds_text_and_group_preview(self) -> None:
        long_text = "The user prefers dark mode. " * 35
        self.store.add_fact(long_text, category="general")
        long_id = int(
            self.store.add_observation("s-long", long_text)["id"]
        )
        for index in range(120):
            self.store.add_observation(
                "s-many",
                f"Unique observation {index:03d} "
                + "The user uses zsh. " * 35,
            )
        report = self.store.revalidate_observation_conflicts(
            apply=False,
            all_scopes=True,
        )
        long_record = next(
            item
            for item in report["observations"]
            if item["observation_id"] == long_id
        )
        self.assertTrue(long_record["text_truncated"])
        self.assertLessEqual(len(long_record["text"]), 160)
        group = report["triage"]["groups"]["unannotated_pending_observation"]
        self.assertEqual(group["count"], 120)
        self.assertEqual(len(group["ids"]), 120)
        self.assertEqual(len(group["items"]), 100)
        self.assertEqual(group["items_limit"], 100)
        self.assertTrue(group["items_truncated"])
        self.assertNotIn("text", report["unannotated_pending_items"][0])
        self.assertLess(len(json.dumps(report)), 300_000)


class AgentReviewToolTests(PhaseAReviewTestBase):
    def _provider(self):
        from test_prefetch import _load_provider_module

        plugin = _load_provider_module()
        provider = object.__new__(plugin.LocalMemoryProvider)
        provider._store = self.store
        provider._peer_id = "local-user"
        provider._workspace_id = "hermes"
        provider._scope_id = ""
        provider._config = dict(plugin.DEFAULT_CONFIG)
        return provider

    def test_review_tool_reports_capped_limit_and_full_triage(self) -> None:
        self._seed_triage_fixture()
        provider = self._provider()
        listed = json.loads(
            provider.handle_tool_call(
                "local_memory_review",
                {"action": "list", "all_scopes": True, "limit": 6000},
            )
        )
        self.assertTrue(listed["ok"])
        self.assertEqual(listed["limits"]["item_limit"], 5000)
        self.assertEqual(listed["limits"]["requested_item_limit"], 6000)
        self.assertTrue(listed["limits"]["item_limit_capped"])
        self.assertEqual(listed["triage"]["counts"]["exact_duplicate"], 2)
        self.assertEqual(listed["triage"]["observations"]["scanned"], 6)

        before = _snapshot(self.store)
        revalidated = json.loads(
            provider.handle_tool_call(
                "local_memory_review",
                {"action": "revalidate", "apply": True},
            )
        )
        self.assertTrue(revalidated["read_only"])
        self.assertTrue(revalidated["dry_run"])
        self.assertFalse(revalidated["applied"])
        self.assertEqual(revalidated["candidates_scanned"], 6)
        self.assertEqual(revalidated["unannotated_pending"], 1)
        self.assertEqual(revalidated["triage"]["counts"]["total"], 6)
        self.assertEqual(_snapshot(self.store), before)

    def test_review_tool_revalidate_respects_agent_scope(self) -> None:
        scope_a = self.store.add_observation(
            "s-scope-a",
            "Scoped alpha observation",
            scope_id="project-a",
        )
        scope_b = self.store.add_observation(
            "s-scope-b",
            "Scoped beta secret observation",
            scope_id="project-b",
        )
        provider = self._provider()
        provider._scope_id = "project-a"
        revalidated = json.loads(
            provider.handle_tool_call(
                "local_memory_review",
                {"action": "revalidate"},
            )
        )
        self.assertTrue(revalidated["ok"])
        self.assertEqual(revalidated["candidates_scanned"], 1)
        self.assertEqual(
            [item["observation_id"] for item in revalidated["observations"]],
            [int(scope_a["id"])],
        )
        self.assertNotIn(
            int(scope_b["id"]),
            [item["observation_id"] for item in revalidated["observations"]],
        )
        self.assertNotIn("Scoped beta secret observation", json.dumps(revalidated))

    def test_review_tool_schema_limits_move_to_5000(self) -> None:
        from test_prefetch import _load_provider_module

        plugin = _load_provider_module()
        provider = object.__new__(plugin.LocalMemoryProvider)
        provider._config = {"expose_operator_tools": True}
        advertised = {
            item["name"]: item for item in provider.get_tool_schemas()
        }
        properties = advertised["local_memory_review"]["parameters"][
            "properties"
        ]
        self.assertEqual(properties["limit"]["maximum"], 5000)
        self.assertEqual(properties["facts_limit"]["maximum"], 2000)


class CleanupConservativeGuardTests(PhaseAReviewTestBase):
    def test_store_skips_when_active_fact_retires_before_resolution(self) -> None:
        active = self.store.add_fact(
            "Active fact before retirement", category="tool"
        )
        observation = self.store.add_observation(
            "s", "Active fact before retirement"
        )
        self.store.add_fact(
            "Replacement fact after retirement",
            category="tool",
            supersedes_id=int(active["id"]),
        )
        before = _snapshot(self.store)
        result = self.store.resolve_duplicate_observation(
            int(observation["id"]),
            int(active["id"]),
            actor="bot",
            reason="cleanup",
        )
        self.assertFalse(result["resolved"])
        self.assertEqual(result["status"], "skipped")
        self.assertIn("no active fact", result["reason"])
        row = self.store.get_observation(int(observation["id"]))
        self.assertEqual(row["status"], "candidate")
        self.assertIsNone(row["resolved_fact_id"])
        self.assertIsNone(row["resolved_by"])
        self.assertEqual(_snapshot(self.store), before)

    def test_store_rebuilds_resolution_reason_after_target_retarget(self) -> None:
        active = self.store.add_fact(
            "The deployment port is 8080", category="tool"
        )
        observation = self.store.add_observation(
            "s", "The deployment port is 8080", type="tool"
        )
        self.store.add_fact(
            "The deployment port is 9090",
            category="tool",
            supersedes_id=int(active["id"]),
        )
        replacement = self.store.add_fact(
            "The deployment port is 8080", category="tool"
        )
        result = self.store.resolve_duplicate_observation(
            int(observation["id"]),
            int(active["id"]),
            actor="bot",
            reason=(
                f"cleanup (exact duplicate of active fact #{int(active['id'])})"
            ),
        )
        self.assertTrue(result["resolved"])
        self.assertEqual(result["fact_id"], int(replacement["id"]))
        self.assertEqual(result["resolved_fact_id"], int(replacement["id"]))
        self.assertTrue(result["resolution_reason"].startswith("cleanup"))
        self.assertIn(
            f"exact duplicate of active fact #{int(replacement['id'])}",
            result["resolution_reason"],
        )
        self.assertNotIn(
            f"exact duplicate of active fact #{int(active['id'])}",
            result["resolution_reason"],
        )

    def test_store_does_not_resolve_non_duplicate_observations(self) -> None:
        active = self.store.add_fact("Only active fact", category="tool")
        observation = self.store.add_observation(
            "s", "Different pending text"
        )
        before = _snapshot(self.store)
        result = self.store.resolve_duplicate_observation(
            int(observation["id"]),
            int(active["id"]),
            actor="bot",
        )
        self.assertFalse(result["resolved"])
        self.assertEqual(result["status"], "skipped")
        row = self.store.get_observation(int(observation["id"]))
        self.assertEqual(row["status"], "candidate")
        self.assertEqual(_snapshot(self.store), before)


class MaintainFailureExitTests(PhaseAReviewTestBase):
    def test_maintain_reports_job_failure_and_exits_nonzero(self) -> None:
        with mock.patch.object(
            MemoryStore,
            "prune_jobs",
            return_value={
                "ok": False,
                "errors": [{"error": "job cleanup failed"}],
                "eligible": 0,
                "eligible_bytes": 0,
                "deleted": 0,
                "keep": 1000,
            },
        ):
            code, stdout, stderr = self._cli(
                "maintain", "--jobs", "--yes", "--json"
            )
        self.assertEqual(code, 1)
        payload = json.loads(stdout)
        self.assertFalse(payload["ok"])
        self.assertIn("jobs", payload["failed_actions"])
        self.assertEqual(payload["errors"][0]["action"], "jobs")
        self.assertEqual(stderr, "")

    def test_maintain_folds_duplicate_cleanup_failure_into_exit(self) -> None:
        self._seed_triage_fixture()
        with mock.patch.object(
            MemoryStore,
            "resolve_duplicate_observation",
            side_effect=RuntimeError("duplicate cleanup failed"),
        ):
            code, stdout, _ = self._cli(
                "maintain",
                "--observations",
                "--resolve-exact-duplicates",
                "--yes",
                "--json",
            )
        self.assertEqual(code, 1)
        payload = json.loads(stdout)
        self.assertFalse(payload["ok"])
        self.assertIn("duplicate_cleanup", payload["failed_actions"])
        self.assertFalse(payload["actions"]["observations"]["ok"])
        cleanup = payload["actions"]["observations"]["duplicate_cleanup"]
        self.assertFalse(cleanup["ok"])
        self.assertIn("duplicate cleanup failed", cleanup["errors"][0]["error"])


class PhaseACliParserTests(unittest.TestCase):
    def _parser(self) -> argparse.ArgumentParser:
        return _build_parser()

    def test_review_accepts_limit_500(self) -> None:
        args = self._parser().parse_args(
            ["local-memory", "review", "--limit", "500"]
        )
        self.assertEqual(args.limit, 500)

    def test_maintain_accepts_resolve_exact_duplicates_flags(self) -> None:
        args = self._parser().parse_args(
            [
                "local-memory",
                "maintain",
                "--observations",
                "--resolve-exact-duplicates",
                "--by",
                "bot",
                "--reason",
                "why",
            ]
        )
        self.assertTrue(args.observations)
        self.assertTrue(args.resolve_exact_duplicates)
        self.assertEqual(args.by, "bot")
        self.assertEqual(args.reason, "why")

    def test_maintain_resolve_exact_duplicates_is_opt_in(self) -> None:
        args = self._parser().parse_args(
            ["local-memory", "maintain", "--observations"]
        )
        self.assertFalse(args.resolve_exact_duplicates)
        self.assertEqual(args.by, "cli-maintain")
        self.assertEqual(args.reason, "")


if __name__ == "__main__":
    unittest.main()
