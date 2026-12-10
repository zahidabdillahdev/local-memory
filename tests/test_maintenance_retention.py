"""Explicit retention/cleanup maintenance tests (temp dirs only)."""

from __future__ import annotations

import argparse
import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import core.cli as cli_module
from core.cli import _maintain
from core.sessions import SessionRecall
from core.store import (
    WAL_AUTOCHECKPOINT_PAGES,
    WAL_JOURNAL_SIZE_LIMIT_BYTES,
    MemoryStore,
)

OLD_STAMP = "2020-01-01T00:00:00+00:00"


class JobRetentionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tempdir = tempfile.TemporaryDirectory()
        self.store = MemoryStore(Path(self.tempdir.name) / "memory.db")

    def tearDown(self) -> None:
        self.store.close()
        self.tempdir.cleanup()

    def _finished_job(
        self, *, finished_at: str = OLD_STAMP, payload: dict | None = None
    ) -> int:
        job_id = self.store.enqueue_job(
            "extract_turn", payload or {"session_id": "s1"}
        )
        self.store.claim_job()
        self.store.complete_job(job_id)
        with self.store._conn:
            self.store._conn.execute(
                "UPDATE jobs SET finished_at = ? WHERE id = ?",
                (finished_at, job_id),
            )
        return job_id

    def test_complete_job_trims_payload(self) -> None:
        job_id = self.store.enqueue_job(
            "extract_turn", {"session_id": "s1", "text": "some turn text"}
        )
        claimed = self.store.claim_job()
        self.assertEqual(claimed["payload"]["session_id"], "s1")
        self.store.complete_job(job_id)
        stored = self.store.get_job(job_id)
        self.assertEqual(stored["status"], "done")
        self.assertEqual(json.loads(stored["payload"]), {})

    def test_preview_and_prune_jobs(self) -> None:
        for _ in range(5):
            self._finished_job()
        queued = self.store.enqueue_job("consolidate", {})

        preview = self.store.job_retention_preview(older_than_days=1, keep=2)
        self.assertEqual(preview["terminal_rows"], 5)
        self.assertEqual(preview["eligible"], 3)

        dry = self.store.prune_jobs(older_than_days=1, keep=2, dry_run=True)
        self.assertTrue(dry["dry_run"])
        self.assertEqual(dry["deleted"], 0)
        self.assertEqual(
            self.store._conn.execute("SELECT COUNT(*) FROM jobs").fetchone()[0], 6
        )

        applied = self.store.prune_jobs(older_than_days=1, keep=2, dry_run=False)
        self.assertEqual(applied["deleted"], 3)
        remaining = self.store._conn.execute(
            "SELECT COUNT(*) FROM jobs WHERE status = 'done'"
        ).fetchone()[0]
        self.assertEqual(remaining, 2)
        self.assertIsNotNone(self.store.get_job(queued))

    def test_prune_respects_age_and_keep(self) -> None:
        self._finished_job(finished_at="2099-01-01T00:00:00+00:00")
        preview = self.store.job_retention_preview(older_than_days=30, keep=1000)
        self.assertEqual(preview["eligible"], 0)
        applied = self.store.prune_jobs(
            older_than_days=30, keep=1000, dry_run=False
        )
        self.assertEqual(applied["deleted"], 0)


class ProvenanceCleanupTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tempdir = tempfile.TemporaryDirectory()
        self.store = MemoryStore(Path(self.tempdir.name) / "memory.db")

    def tearDown(self) -> None:
        self.store.close()
        self.tempdir.cleanup()

    def test_preview_and_cleanup_dangling_refs(self) -> None:
        fact = self.store.add_fact("The API port is 8080", category="tool")
        observation = self.store.add_observation(
            "s1", "The API port is 9090"
        )
        with self.store._conn:
            self.store._conn.execute(
                "UPDATE facts SET source_event_id = ? WHERE id = ?",
                (999999, int(fact["id"])),
            )
            self.store._conn.execute(
                "UPDATE observations SET resolved_fact_id = ? WHERE id = ?",
                (999999, int(observation["id"])),
            )
        preview = self.store.dangling_provenance_preview()
        self.assertEqual(preview["facts_source_events"], 1)
        self.assertEqual(preview["observations_resolved_facts"], 1)

        dry = self.store.cleanup_dangling_provenance(dry_run=True)
        self.assertEqual(dry["facts_cleared"], 0)

        applied = self.store.cleanup_dangling_provenance(dry_run=False)
        self.assertEqual(applied["facts_cleared"], 1)
        self.assertEqual(applied["observations_cleared"], 1)
        self.assertEqual(
            self.store.dangling_provenance_preview(),
            {
                "facts_source_events": 0,
                "observations_resolved_facts": 0,
                "observations_events": 0,
            },
        )
        again = self.store.cleanup_dangling_provenance(dry_run=False)
        self.assertEqual(again["facts_cleared"], 0)
        self.assertEqual(again["observations_cleared"], 0)


class WalHygieneTests(unittest.TestCase):
    def test_connection_caps_wal_size(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            store = MemoryStore(Path(temp) / "memory.db")
            try:
                self.assertEqual(
                    int(
                        store._conn.execute(
                            "PRAGMA journal_size_limit"
                        ).fetchone()[0]
                    ),
                    WAL_JOURNAL_SIZE_LIMIT_BYTES,
                )
                self.assertEqual(
                    int(
                        store._conn.execute(
                            "PRAGMA wal_autocheckpoint"
                        ).fetchone()[0]
                    ),
                    WAL_AUTOCHECKPOINT_PAGES,
                )
                for index in range(80):
                    store.add_fact(
                        f"Fat payload fact {index} " + "x" * 4000,
                        category="general",
                    )
                checkpoint = store.wal_checkpoint("PASSIVE")
                self.assertEqual(checkpoint["mode"], "PASSIVE")
                wal_path = Path(str(store.db_path) + "-wal")
                if wal_path.exists():
                    self.assertLessEqual(
                        wal_path.stat().st_size,
                        WAL_JOURNAL_SIZE_LIMIT_BYTES,
                    )
            finally:
                store.close()

    def test_wal_checkpoint_rejects_unknown_mode(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            store = MemoryStore(Path(temp) / "memory.db")
            try:
                self.assertEqual(
                    store.wal_checkpoint("nonsense")["mode"], "PASSIVE"
                )
            finally:
                store.close()


class ProvenanceHealthAndPurgeTests(unittest.TestCase):
    def test_overview_reports_dangling_provenance(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            store = MemoryStore(Path(temp) / "memory.db")
            try:
                fact = store.add_fact("The API port is 8080", category="tool")
                with store._conn:
                    store._conn.execute(
                        "UPDATE facts SET source_event_id = 999999 WHERE id = ?",
                        (int(fact["id"]),),
                    )
                overview = store.database_overview()
                health = overview["health"]
                self.assertEqual(health["dangling_source_events"], 1)
                self.assertEqual(health["dangling_observation_facts"], 0)
                self.assertEqual(health["dangling_observation_events"], 0)
                self.assertFalse(health["healthy"])
                store.cleanup_dangling_provenance(dry_run=False)
                self.assertTrue(store.database_overview()["health"]["healthy"])
            finally:
                store.close()

    def test_purge_session_detaches_provenance_refs(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            store = MemoryStore(Path(temp) / "memory.db")
            sessions = SessionRecall(store.db_path, store=store)
            try:
                store.archive_turn(
                    "s-purge",
                    "The deployment uses a long-lived feature branch.",
                    "Confirmed with enough text to stay substantive.",
                    turn_id="t-purge",
                )
                event_id = int(
                    store._conn.execute(
                        "SELECT id FROM events ORDER BY id LIMIT 1"
                    ).fetchone()["id"]
                )
                fact = store.add_fact("Deployment branch is stable", category="tool")
                store.add_observation(
                    "s-other", "Observation from another session", event_id=event_id
                )
                with store._conn:
                    store._conn.execute(
                        "UPDATE facts SET source_event_id = ? WHERE id = ?",
                        (event_id, int(fact["id"])),
                    )
                result = sessions.purge_session("s-purge")
                self.assertGreaterEqual(result["facts_unlinked"], 1)
                surviving_fact = store.get_fact(int(fact["id"]))
                self.assertIsNotNone(surviving_fact)
                self.assertIsNone(surviving_fact["source_event_id"])
            finally:
                sessions.close()
                store.close()

    def test_prune_events_detaches_provenance_refs(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            store = MemoryStore(Path(temp) / "memory.db")
            sessions = SessionRecall(store.db_path, store=store)
            try:
                store.archive_turn(
                    "s-prune",
                    "The analytics job uses a nightly schedule.",
                    "Confirmed with enough text to stay substantive.",
                    turn_id="t-prune",
                )
                event_id = int(
                    store._conn.execute(
                        "SELECT id FROM events ORDER BY id LIMIT 1"
                    ).fetchone()["id"]
                )
                fact = store.add_fact("Nightly schedule is stable", category="tool")
                observation = store.add_observation(
                    "s-other", "Follow-up observation", event_id=event_id
                )
                with store._conn:
                    store._conn.execute(
                        "UPDATE facts SET source_event_id = ? WHERE id = ?",
                        (event_id, int(fact["id"])),
                    )
                    store._conn.execute(
                        "UPDATE events SET created_at = ?", (OLD_STAMP,)
                    )
                result = sessions.prune_events(
                    older_than_days=1, summarize_missing=False
                )
                self.assertGreaterEqual(result["events_deleted"], 1)
                self.assertGreaterEqual(result["facts_unlinked"], 1)
                self.assertGreaterEqual(result["observations_unlinked"], 1)
                self.assertIsNone(
                    store.get_fact(int(fact["id"]))["source_event_id"]
                )
                row = store._conn.execute(
                    "SELECT event_id FROM observations WHERE id = ?",
                    (int(observation["id"]),),
                ).fetchone()
                self.assertIsNone(row["event_id"])
            finally:
                sessions.close()
                store.close()


class MaintainCliTests(unittest.TestCase):
    def _parser(self) -> argparse.ArgumentParser:
        parser = argparse.ArgumentParser(prog="hermes")
        subs = parser.add_subparsers()
        local_memory = subs.add_parser("local-memory")
        cli_module.register_cli(local_memory)
        return parser

    def test_parser_flags(self) -> None:
        args = self._parser().parse_args(
            [
                "local-memory",
                "maintain",
                "--jobs",
                "--events",
                "--provenance",
                "--older-than-days",
                "90",
                "--keep",
                "500",
                "--max-events",
                "50000",
                "--yes",
                "--json",
            ]
        )
        self.assertTrue(args.jobs)
        self.assertTrue(args.events)
        self.assertTrue(args.provenance)
        self.assertTrue(args.yes)
        self.assertTrue(args.json)
        self.assertEqual(args.older_than_days, 90)
        self.assertEqual(args.keep, 500)
        self.assertEqual(args.max_events, 50000)
        defaults = self._parser().parse_args(["local-memory", "maintain"])
        self.assertFalse(defaults.yes)
        self.assertFalse(defaults.dry_run)
        self.assertEqual(defaults.older_than_days, 30)
        self.assertEqual(defaults.keep, 1000)

    def _home_with_jobs(self) -> tempfile.TemporaryDirectory:
        tempdir = tempfile.TemporaryDirectory()
        home = Path(tempdir.name)
        store = MemoryStore(home / "local_memory.db")
        try:
            for _ in range(3):
                job_id = store.enqueue_job("extract_turn", {"session_id": "s1"})
                store.claim_job()
                store.complete_job(job_id)
                with store._conn:
                    store._conn.execute(
                        "UPDATE jobs SET finished_at = ? WHERE id = ?",
                        (OLD_STAMP, job_id),
                    )
        finally:
            store.close()
        return tempdir

    def _run(self, home: Path, **overrides) -> tuple[int, str, str]:
        args = argparse.Namespace(
            jobs=False,
            events=False,
            provenance=False,
            dry_run=False,
            yes=False,
            older_than_days=30,
            keep=1000,
            max_events=0,
            json=True,
        )
        for key, value in overrides.items():
            setattr(args, key, value)
        out, err = io.StringIO(), io.StringIO()
        with patch("core.cli._home", return_value=home):
            with redirect_stdout(out), redirect_stderr(err):
                code = _maintain(args)
        return code, out.getvalue(), err.getvalue()

    def test_maintain_requires_an_action(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            code, _out, err = self._run(Path(temp))
        self.assertEqual(code, 2)
        self.assertIn("choose --jobs", err)

    def test_maintain_defaults_to_dry_run_and_writes_nothing(self) -> None:
        tempdir = self._home_with_jobs()
        try:
            home = Path(tempdir.name)
            code, out, _err = self._run(home, jobs=True, older_than_days=1, keep=1)
            self.assertEqual(code, 0)
            payload = json.loads(out)
            self.assertTrue(payload["dry_run"])
            self.assertEqual(payload["actions"]["jobs"]["deleted"], 0)
            store = MemoryStore(home / "local_memory.db")
            try:
                count = store._conn.execute("SELECT COUNT(*) FROM jobs").fetchone()[0]
            finally:
                store.close()
            self.assertEqual(count, 3)
        finally:
            tempdir.cleanup()

    def test_maintain_yes_applies_jobs_prune(self) -> None:
        tempdir = self._home_with_jobs()
        try:
            home = Path(tempdir.name)
            code, out, _err = self._run(
                home, jobs=True, older_than_days=1, keep=1, yes=True
            )
            self.assertEqual(code, 0)
            payload = json.loads(out)
            self.assertFalse(payload["dry_run"])
            self.assertEqual(payload["actions"]["jobs"]["deleted"], 2)
            store = MemoryStore(home / "local_memory.db")
            try:
                count = store._conn.execute("SELECT COUNT(*) FROM jobs").fetchone()[0]
            finally:
                store.close()
            self.assertEqual(count, 1)
        finally:
            tempdir.cleanup()

    def test_maintain_events_dry_run_then_apply(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            home = Path(temp)
            store = MemoryStore(home / "local_memory.db")
            sessions = SessionRecall(store.db_path, store=store)
            try:
                store.archive_turn(
                    "s-old",
                    "This is an old turn long enough to be indexed.",
                    "Acknowledged with enough text to stay substantive.",
                    turn_id="t-old",
                )
                with store._conn:
                    store._conn.execute(
                        "UPDATE events SET created_at = ?", (OLD_STAMP,)
                    )
            finally:
                sessions.close()
                store.close()

            code, out, _err = self._run(
                home, events=True, older_than_days=1, json=True
            )
            self.assertEqual(code, 0)
            payload = json.loads(out)
            self.assertTrue(payload["dry_run"])
            self.assertGreater(payload["actions"]["events"]["events_eligible"], 0)
            self.assertEqual(
                payload["actions"]["events"]["events_deleted"], 0
            )

            code, out, _err = self._run(
                home, events=True, older_than_days=1, yes=True, json=True
            )
            self.assertEqual(code, 0)
            payload = json.loads(out)
            self.assertFalse(payload["dry_run"])
            self.assertGreater(payload["actions"]["events"]["events_deleted"], 0)
            store = MemoryStore(home / "local_memory.db")
            try:
                remaining = store._conn.execute(
                    "SELECT COUNT(*) FROM events"
                ).fetchone()[0]
            finally:
                store.close()
            self.assertEqual(remaining, 0)


if __name__ == "__main__":
    unittest.main()
