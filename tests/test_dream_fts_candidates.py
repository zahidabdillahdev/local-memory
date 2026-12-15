"""Bounded FTS5 candidate recall for Dreamer.run (Phase 2)."""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import core.cli as cli
import core.config as config
import core.config_schema as config_schema
from core.dream import Dreamer
from core.stages import record_stage, stage_from_dream
from core.store import MemoryStore

SCOPE_A = "git:alpha-11111111"
SCOPE_B = "git:beta-22222222"


def _add_similar_facts(store: MemoryStore, count: int) -> list[dict]:
    return [
        store.add_fact(
            f"PostgreSQL migration uses alembic item {index}",
            category="project",
            scope_id=SCOPE_A,
        )
        for index in range(count)
    ]


class DreamCandidateConfigTests(unittest.TestCase):
    def test_candidate_limit_default_bounds_and_schema(self) -> None:
        self.assertEqual(config._coerce_config({})["dream_candidate_limit"], 200)
        self.assertEqual(
            config._coerce_config({"dream_candidate_limit": 0})[
                "dream_candidate_limit"
            ],
            0,
        )
        self.assertEqual(
            config._coerce_config({"dream_candidate_limit": "12"})[
                "dream_candidate_limit"
            ],
            12,
        )
        self.assertEqual(
            config._coerce_config({"dream_candidate_limit": -5})[
                "dream_candidate_limit"
            ],
            0,
        )
        self.assertEqual(
            config._coerce_config({"dream_candidate_limit": 99999})[
                "dream_candidate_limit"
            ],
            5000,
        )
        self.assertEqual(
            config._coerce_config({"dream_candidate_limit": "invalid"})[
                "dream_candidate_limit"
            ],
            200,
        )
        keys = {field.key for field in config_schema.CONFIG_SCHEMA.fields}
        self.assertIn("dream_candidate_limit", keys)

    def test_stage_report_and_pipeline_details_surface_candidates(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-dream-stage-") as tmp:
            store = MemoryStore(Path(tmp) / "memory.db")
            try:
                report = stage_from_dream(
                    {
                        "mode": "apply",
                        "facts_scanned": 4,
                        "candidates_scanned": 9,
                        "full_scan": True,
                    },
                    3.0,
                )
                self.assertEqual(report.details["candidates_scanned"], 9)
                self.assertIs(report.details["full_scan"], True)
                record_stage(store, report)
                run = store.recent_pipeline_runs(limit=1, kind="dream")[0]
                self.assertEqual(run["details"]["candidates_scanned"], 9)
                self.assertIs(run["details"]["full_scan"], True)
            finally:
                store.close()


class DreamCandidateRecallTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory(prefix="lm-dream-recall-")
        self.store = MemoryStore(Path(self.tmp.name) / "memory.db")

    def tearDown(self) -> None:
        self.store.close()
        self.tmp.cleanup()

    def test_fts_recall_caps_candidates_per_fact(self) -> None:
        _add_similar_facts(self.store, 12)
        settings = {
            "dream_candidate_limit": 4,
            "dream_max_facts_per_run": 1000,
            "zettelkasten_max_degree": 8,
        }
        calls: list[dict] = []
        original = self.store._fts_search

        def _record_search(terms, **kwargs):
            calls.append(kwargs)
            return original(terms, **kwargs)

        with mock.patch.object(
            self.store, "_fts_search", side_effect=_record_search
        ):
            bounded = Dreamer(self.store, config=settings).run(
                scope_id=SCOPE_A, mode="dry_run", full=True
            )
        self.assertFalse(bounded["full_scan"])
        self.assertEqual(bounded["facts_scanned"], 12)
        self.assertEqual(bounded["candidates_scanned"], 12 * 4)
        self.assertEqual(len(calls), 12)
        for call in calls:
            self.assertEqual(call["peer_id"], "local-user")
            self.assertEqual(call["workspace_id"], "hermes")
            self.assertEqual(call["scope_ids"], [SCOPE_A])

        full = Dreamer(
            self.store,
            config={**settings, "dream_candidate_limit": 0},
        ).run(scope_id=SCOPE_A, mode="dry_run", full=True)
        self.assertTrue(full["full_scan"])
        self.assertEqual(full["candidates_scanned"], 12 * 11)
        self.assertGreater(
            full["candidates_scanned"], bounded["candidates_scanned"]
        )

    def test_zero_limit_and_unavailable_fts_fall_back_deterministically(
        self,
    ) -> None:
        _add_similar_facts(self.store, 5)
        settings = {
            "dream_max_facts_per_run": 1000,
            "zettelkasten_max_degree": 8,
        }
        full = Dreamer(
            self.store,
            config={**settings, "dream_candidate_limit": 0},
        ).run(scope_id=SCOPE_A, mode="dry_run", full=True)
        self.assertTrue(full["full_scan"])
        self.assertEqual(full["candidates_scanned"], 5 * 4)

        with mock.patch.object(
            self.store,
            "_fts_search",
            side_effect=sqlite3.OperationalError("fts5 unavailable"),
        ):
            fallback = Dreamer(
                self.store,
                config={**settings, "dream_candidate_limit": 3},
            ).run(scope_id=SCOPE_A, mode="dry_run", full=True)
        self.assertTrue(fallback["full_scan"])
        self.assertEqual(
            fallback["candidates_scanned"], full["candidates_scanned"]
        )
        for key in ("links", "conflicts", "duplicates", "stale"):
            self.assertEqual(fallback[key], full[key], key)

    def test_bounded_recall_preserves_guards_and_audits(self) -> None:
        base = self.store.add_fact(
            "PostgreSQL migration uses alembic for orders",
            category="project",
            scope_id=SCOPE_A,
        )
        pinned = self.store.add_fact(
            "PostgreSQL migration uses alembic for orders pinned",
            category="project",
            scope_id=SCOPE_A,
            pinned=True,
            trust_tier="human_direct",
        )
        contradiction = self.store.add_fact(
            "PostgreSQL migration not uses alembic for orders",
            category="project",
            scope_id=SCOPE_A,
        )
        near_dup = self.store.add_fact(
            "PostgreSQL migration uses alembic for orders please",
            category="project",
            scope_id=SCOPE_A,
        )
        other_scope = self.store.add_fact(
            "PostgreSQL migration uses alembic for orders",
            category="project",
            scope_id=SCOPE_B,
        )
        other_peer = self.store.add_fact(
            "PostgreSQL migration uses alembic for orders",
            category="project",
            scope_id=SCOPE_A,
            peer_id="other-peer",
        )
        other_workspace = self.store.add_fact(
            "PostgreSQL migration uses alembic for orders",
            category="project",
            scope_id=SCOPE_A,
            workspace_id="other-workspace",
        )
        retired = self.store.add_fact(
            "PostgreSQL migration uses alembic for orders retired",
            category="project",
            scope_id=SCOPE_A,
        )
        self.assertEqual(
            self.store.forget_fact(
                int(retired["id"]), reason="phase2 guard test"
            )["status"],
            "forgotten",
        )
        result = Dreamer(
            self.store,
            config={
                "dream_candidate_limit": 10,
                "dream_max_facts_per_run": 1000,
                "zettelkasten_max_degree": 8,
            },
        ).run(scope_id=SCOPE_A, mode="apply", full=True)
        self.assertFalse(result["full_scan"])
        self.assertGreater(result["candidates_scanned"], 0)

        observations = self.store.list_observations(
            status="candidate", limit=50, scope_ids=[SCOPE_A]
        )
        reasons = {row.get("conflict_reason") for row in observations}
        self.assertIn(
            f"dream_conflict: conflicts with #{base['id']}", reasons
        )
        self.assertIn(
            f"dream_duplicate: near-duplicate of #{base['id']}", reasons
        )
        self.assertFalse(
            any(str(row.get("scope_id") or "") == SCOPE_B for row in observations)
        )
        self.assertFalse(
            any(
                int(row.get("conflicts_with") or 0)
                in {
                    int(pinned["id"]),
                    int(other_peer["id"]),
                    int(other_workspace["id"]),
                    int(retired["id"]),
                }
                for row in observations
            )
        )

        guarded_ids = {
            int(pinned["id"]),
            int(other_scope["id"]),
            int(other_peer["id"]),
            int(other_workspace["id"]),
            int(retired["id"]),
        }
        link_endpoints = {
            int(link["source"]) for link in result["links"]
        } | {int(link["target"]) for link in result["links"]}
        self.assertFalse(link_endpoints & guarded_ids)
        for link in result["links"]:
            self.assertNotEqual(
                {int(link["source"]), int(link["target"])},
                {int(base["id"]), int(contradiction["id"])},
            )
        self.assertIn(int(base["id"]), link_endpoints)
        self.assertIn(int(near_dup["id"]), link_endpoints)
        self.assertTrue(bool(self.store.get_fact(int(pinned["id"]))["pinned"]))
        self.assertEqual(self.store.get_fact_links(int(pinned["id"])), [])
        self.assertEqual(self.store.get_fact_links(int(other_scope["id"])), [])
        self.assertEqual(self.store.get_fact_links(int(other_peer["id"])), [])
        self.assertEqual(
            self.store.get_fact_links(int(other_workspace["id"])), []
        )


class DreamFtsCLITests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory(prefix="lm-dream-cli-")
        self.home = Path(self.tmp.name)
        (self.home / "local_memory.json").write_text("{}", encoding="utf-8")
        store = MemoryStore(self.home / "local_memory.db")
        try:
            _add_similar_facts(store, 8)
        finally:
            store.close()

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _run(self, *argv: str) -> tuple[int, str]:
        parser = argparse.ArgumentParser(prog="hermes")
        subs = parser.add_subparsers()
        local_memory = subs.add_parser("local-memory")
        cli.register_cli(local_memory)
        args = parser.parse_args(["local-memory", *argv])
        stdout = io.StringIO()
        with mock.patch.object(cli, "_home", return_value=self.home):
            with contextlib.redirect_stdout(stdout):
                code = args.func(args)
        return code, stdout.getvalue()

    def _digest(self) -> str:
        return hashlib.sha256(
            (self.home / "local_memory.db").read_bytes()
        ).hexdigest()

    def _pipeline_count(self) -> int:
        store = MemoryStore(self.home / "local_memory.db")
        try:
            return len(store.recent_pipeline_runs(limit=200, kind="dream"))
        finally:
            store.close()

    def test_dry_run_human_and_json_surface_metrics_without_writes(self) -> None:
        before_pipelines = self._pipeline_count()
        before_digest = self._digest()
        code, human = self._run(
            "dream", "--dry-run", "--full", "--scope", SCOPE_A
        )
        self.assertEqual(code, 0)
        self.assertIn("local-memory dream (dry run)", human)
        self.assertIn("candidates_scanned", human)
        self.assertIn("full_scan", human)
        self.assertFalse(human.lstrip().startswith("{"))

        code, payload = self._run(
            "dream",
            "--dry-run",
            "--full",
            "--scope",
            SCOPE_A,
            "--json",
        )
        self.assertEqual(code, 0)
        plan = json.loads(payload)
        self.assertEqual(plan["mode"], "dry_run")
        self.assertEqual(plan["facts_scanned"], 8)
        self.assertFalse(plan["full_scan"])
        self.assertEqual(plan["candidates_scanned"], 8 * 7)
        self.assertEqual(self._digest(), before_digest)
        self.assertEqual(self._pipeline_count(), before_pipelines)

    def test_cli_candidate_limit_zero_reports_full_scan(self) -> None:
        (self.home / "local_memory.json").write_text(
            json.dumps({"dream_candidate_limit": 0}), encoding="utf-8"
        )
        code, payload = self._run(
            "dream",
            "--dry-run",
            "--full",
            "--scope",
            SCOPE_A,
            "--json",
        )
        self.assertEqual(code, 0)
        plan = json.loads(payload)
        self.assertTrue(plan["full_scan"])
        self.assertEqual(plan["candidates_scanned"], 8 * 7)

    def test_apply_persists_candidate_metrics_in_stage_details(self) -> None:
        code, payload = self._run(
            "dream",
            "--apply",
            "--full",
            "--scope",
            SCOPE_A,
            "--json",
        )
        self.assertEqual(code, 0)
        plan = json.loads(payload)
        store = MemoryStore(self.home / "local_memory.db")
        try:
            run = store.recent_pipeline_runs(limit=1, kind="dream")[0]
        finally:
            store.close()
        self.assertEqual(run["status"], "completed")
        self.assertEqual(
            run["details"]["candidates_scanned"],
            plan["candidates_scanned"],
        )
        self.assertEqual(run["details"]["full_scan"], plan["full_scan"])
        self.assertFalse(run["details"]["full_scan"])


if __name__ == "__main__":
    unittest.main()
