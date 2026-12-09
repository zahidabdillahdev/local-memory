"""First-class ``session`` CLI: read-only previews and explicit purge."""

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

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import core.cli as cli
from core.sessions import SessionRecall
from core.store import MemoryStore

USER_TURN = (
    "I prefer PostgreSQL 16 for the analytics project and want to keep "
    "the migration notes in the local archive."
)
ASSISTANT_TURN = "Noted; we can use PostgreSQL 16 for the new analytics service."


class SessionCLITests(unittest.TestCase):
    def setUp(self) -> None:
        self.tempdir = tempfile.TemporaryDirectory(prefix="lm-session-cli-")
        self.home = Path(self.tempdir.name)
        (self.home / "local_memory.json").write_text("{}", encoding="utf-8")
        self.db_path = self.home / "local_memory.db"
        store = MemoryStore(self.db_path)
        sessions = SessionRecall(self.db_path, store=store)
        try:
            store.archive_turn(
                "s1", USER_TURN, ASSISTANT_TURN, turn_id="t1"
            )
            event_id = store.find_event_id("s1", "t1", "user")
            assert event_id is not None
            store.add_fact(
                "User prefers PostgreSQL 16 for analytics",
                source_event_id=event_id,
            )
            sessions.upsert_summary(
                "s1",
                "Discussed the PostgreSQL 16 analytics migration.",
                title="Postgres migration",
                message_count=2,
                source="test",
            )
            store.add_observation(
                "s1", "User prefers PostgreSQL 16", type="project"
            )
            store.add_session_learning(
                session_id="s1",
                text="User prefers PostgreSQL 16 for analytics",
                content_hash="learning-hash-1",
                watermark="wm-1",
            )
            store.set_session_learning_watermark("s1", "wm-1")
            store._conn.execute(
                "INSERT INTO session_scopes "
                "(session_id, scope_id, workspace_id, created_at) "
                "VALUES (?, ?, ?, ?)",
                ("s1", "git:cli", "hermes", "2026-01-01T00:00:00+00:00"),
            )
            store.enqueue_job(
                "extract_turn",
                {
                    "session_id": "s1",
                    "event_id": event_id,
                    "user": "redacted payload",
                },
            )
        finally:
            sessions.close()
            store.close()

    def tearDown(self) -> None:
        self.tempdir.cleanup()

    def _run(self, *argv: str) -> tuple[int, str, str]:
        parser = argparse.ArgumentParser(prog="hermes")
        subs = parser.add_subparsers()
        local_memory = subs.add_parser("local-memory")
        cli.register_cli(local_memory)
        args = parser.parse_args(["local-memory", *argv])
        stdout = io.StringIO()
        stderr = io.StringIO()
        with mock.patch.object(cli, "_home", return_value=self.home):
            with contextlib.redirect_stdout(stdout):
                with contextlib.redirect_stderr(stderr):
                    code = args.func(args)
        return code, stdout.getvalue(), stderr.getvalue()

    def _table_count(self, sql: str, params: tuple = ()) -> int:
        store = MemoryStore(self.db_path)
        try:
            return int(store._conn.execute(sql, params).fetchone()[0])
        finally:
            store.close()

    def test_session_list_is_human_and_json(self) -> None:
        code, human, _ = self._run("session", "list")
        self.assertEqual(code, 0)
        self.assertIn("Sessions (1)", human)
        self.assertIn("s1", human)
        self.assertIn("Postgres migration", human)

        code, payload, _ = self._run("session", "list", "--json")
        self.assertEqual(code, 0)
        data = json.loads(payload)
        self.assertEqual(data["count"], 1)
        row = data["sessions"][0]
        self.assertEqual(row["session_id"], "s1")
        self.assertEqual(row["title"], "Postgres migration")
        self.assertEqual(row["events"], 2)
        self.assertGreaterEqual(row["chunks"], 1)
        self.assertEqual(row["observations"], 1)
        self.assertEqual(row["learnings"], 1)

    def test_session_show_reports_counts_and_linked_facts(self) -> None:
        code, human, _ = self._run("session", "show", "s1")
        self.assertEqual(code, 0)
        self.assertIn("Session s1", human)
        self.assertIn("events", human)

        code, payload, _ = self._run("session", "show", "s1", "--json")
        self.assertEqual(code, 0)
        data = json.loads(payload)
        self.assertTrue(data["found"])
        self.assertEqual(data["summary"]["title"], "Postgres migration")
        self.assertEqual(data["counts"]["events"], 2)
        self.assertEqual(data["counts"]["summaries"], 1)
        self.assertGreaterEqual(data["counts"]["chunks"], 1)
        self.assertEqual(data["counts"]["observations"], 1)
        self.assertEqual(data["counts"]["learnings"], 1)
        self.assertEqual(data["counts"]["jobs"], 1)
        self.assertEqual(data["counts"]["facts"], 0)
        self.assertEqual(data["linked_facts"], 1)
        self.assertTrue(data["recent_events"])

    def test_session_purge_defaults_to_read_only_dry_run(self) -> None:
        before = {
            "events": self._table_count("SELECT COUNT(*) FROM events"),
            "summaries": self._table_count(
                "SELECT COUNT(*) FROM session_summaries"
            ),
            "facts": self._table_count("SELECT COUNT(*) FROM facts"),
            "observations": self._table_count(
                "SELECT COUNT(*) FROM observations"
            ),
            "learnings": self._table_count(
                "SELECT COUNT(*) FROM session_learnings"
            ),
            "jobs": self._table_count("SELECT COUNT(*) FROM jobs"),
        }

        code, human, _ = self._run("session", "purge", "s1")
        self.assertEqual(code, 0)
        for key in (
            "events",
            "summaries",
            "chunks",
            "observations",
            "embeddings",
            "facts",
            "learnings",
            "jobs",
        ):
            self.assertIn(key, human)
        self.assertIn("dry-run", human)
        self.assertIn("no rows written", human)

        code, payload, _ = self._run("session", "purge", "s1", "--json")
        self.assertEqual(code, 0)
        data = json.loads(payload)
        self.assertTrue(data["dry_run"])
        self.assertTrue(data["session_found"])
        self.assertEqual(data["status"], "dry_run")
        self.assertEqual(data["counts"]["events"], 2)
        self.assertEqual(data["counts"]["summaries"], 1)
        self.assertGreaterEqual(data["counts"]["chunks"], 1)
        self.assertEqual(data["counts"]["observations"], 1)
        self.assertEqual(data["counts"]["learnings"], 1)
        self.assertEqual(data["counts"]["jobs"], 1)
        self.assertEqual(data["counts"]["facts"], 0)
        self.assertEqual(data["counts"]["session_scopes"], 1)
        self.assertEqual(data["counts"]["learning_watermarks"], 1)
        self.assertEqual(data["counts"]["events_fts"], 2)
        self.assertGreaterEqual(data["counts"]["event_chunks_fts"], 1)
        self.assertEqual(data["counts"]["session_summaries_fts"], 1)
        self.assertEqual(data["events"], 2)

        after = {
            "events": self._table_count("SELECT COUNT(*) FROM events"),
            "summaries": self._table_count(
                "SELECT COUNT(*) FROM session_summaries"
            ),
            "facts": self._table_count("SELECT COUNT(*) FROM facts"),
            "observations": self._table_count(
                "SELECT COUNT(*) FROM observations"
            ),
            "learnings": self._table_count(
                "SELECT COUNT(*) FROM session_learnings"
            ),
            "jobs": self._table_count("SELECT COUNT(*) FROM jobs"),
        }
        self.assertEqual(before, after)

        # ``--include-facts`` is still a read-only preview without --yes.
        code, payload, _ = self._run(
            "session", "purge", "s1", "--include-facts", "--json"
        )
        self.assertEqual(code, 0)
        data = json.loads(payload)
        self.assertEqual(data["counts"]["facts"], 1)
        self.assertEqual(self._table_count("SELECT COUNT(*) FROM facts"), 1)

    def _seed_old_session(self, session_id: str = "s-old") -> None:
        store = MemoryStore(self.db_path)
        try:
            store.archive_turn(
                session_id, USER_TURN, ASSISTANT_TURN, turn_id="old-turn"
            )
            store._conn.execute(
                "UPDATE events SET created_at = ? WHERE session_id = ?",
                ("2020-01-01T00:00:00+00:00", session_id),
            )
            store._conn.commit()
        finally:
            store.close()

    def test_session_prune_dry_run_reports_without_writes(self) -> None:
        self._seed_old_session()
        before = self._table_count("SELECT COUNT(*) FROM events")

        code, human, _ = self._run(
            "session", "prune", "--older-than", "30", "--dry-run"
        )
        self.assertEqual(code, 0)
        self.assertIn("session prune (dry-run)", human)
        self.assertIn("no summary", human)
        self.assertIn("no rows written", human)
        self.assertNotIn("backup", human)

        code, payload, _ = self._run(
            "session", "prune", "--older-than", "30", "--json"
        )
        self.assertEqual(code, 0)
        data = json.loads(payload)
        self.assertTrue(data["dry_run"])
        self.assertEqual(data["status"], "dry_run")
        self.assertEqual(data["events"], 2)
        self.assertEqual(data["sessions"], 1)
        self.assertEqual(data["sessions_without_summary"], 1)
        self.assertNotIn("backup_path", data)
        self.assertEqual(
            self._table_count("SELECT COUNT(*) FROM events"), before
        )

    def test_session_prune_summarize_first_creates_backup_and_summary(self) -> None:
        self._seed_old_session()

        code, payload, _ = self._run(
            "session",
            "prune",
            "--older-than",
            "30",
            "--summarize-first",
            "--yes",
            "--json",
        )
        self.assertEqual(code, 0)
        data = json.loads(payload)
        self.assertFalse(data["dry_run"])
        self.assertEqual(data["status"], "pruned")
        self.assertEqual(data["events_deleted"], 2)
        self.assertEqual(data["summaries_created"], 1)
        self.assertTrue(Path(data["backup_path"]).is_file())
        self.assertTrue(data["backup_checksum"])

        store = MemoryStore(self.db_path)
        sessions = SessionRecall(self.db_path, store=store)
        try:
            summary = sessions.get_summary("s-old")
            self.assertIsNotNone(summary)
            assert summary is not None
            self.assertEqual(summary["source"], "heuristic-prune")
            self.assertTrue(summary["summary"])
            self.assertEqual(
                store._conn.execute(
                    "SELECT COUNT(*) FROM events WHERE session_id = ?", ("s-old",)
                ).fetchone()[0],
                0,
            )
        finally:
            sessions.close()
            store.close()

    def test_session_prune_human_output_names_backup(self) -> None:
        self._seed_old_session()
        code, human, _ = self._run(
            "session", "prune", "--older-than", "30", "--yes"
        )
        self.assertEqual(code, 0)
        self.assertIn("session prune (pruned)", human)
        self.assertIn("backup", human)
        self.assertIn("summaries", human)

    def test_session_prune_max_events_summarizes_before_deleting(self) -> None:
        self._seed_old_session()
        store = MemoryStore(self.db_path)
        try:
            store.archive_turn("s-new", USER_TURN, ASSISTANT_TURN, turn_id="new-turn")
        finally:
            store.close()

        code, payload, _ = self._run(
            "session", "prune", "--max-events", "2", "--yes", "--json"
        )
        self.assertEqual(code, 0)
        data = json.loads(payload)
        self.assertEqual(data["events_deleted"], 4)
        self.assertEqual(data["summaries_created"], 1)
        self.assertTrue(Path(data["backup_path"]).is_file())

        store = MemoryStore(self.db_path)
        sessions = SessionRecall(self.db_path, store=store)
        try:
            summary = sessions.get_summary("s-old")
            self.assertIsNotNone(summary)
            assert summary is not None
            self.assertEqual(summary["source"], "heuristic-prune")
            self.assertEqual(
                store._conn.execute(
                    "SELECT COUNT(*) FROM events WHERE session_id = ?", ("s-old",)
                ).fetchone()[0],
                0,
            )
        finally:
            sessions.close()
            store.close()

    def test_session_purge_requires_yes_and_keeps_facts_by_default(self) -> None:
        code, payload, _ = self._run(
            "session", "purge", "s1", "--yes", "--json"
        )
        self.assertEqual(code, 0)
        data = json.loads(payload)
        self.assertFalse(data["dry_run"])
        self.assertTrue(data["session_found"])
        self.assertEqual(data["status"], "purged")
        self.assertEqual(data["events"], 2)
        self.assertEqual(data["summaries"], 1)
        self.assertGreaterEqual(data["chunks"], 1)
        self.assertEqual(data["observations"], 1)
        self.assertEqual(data["learnings"], 1)
        self.assertEqual(data["jobs"], 1)
        self.assertEqual(data["facts"], 0)
        self.assertEqual(data["facts_deleted"], 0)

        self.assertEqual(self._table_count("SELECT COUNT(*) FROM events"), 0)
        self.assertEqual(
            self._table_count("SELECT COUNT(*) FROM session_summaries"), 0
        )
        self.assertEqual(
            self._table_count("SELECT COUNT(*) FROM event_chunks"), 0
        )
        self.assertEqual(
            self._table_count("SELECT COUNT(*) FROM observations"), 0
        )
        self.assertEqual(
            self._table_count("SELECT COUNT(*) FROM session_learnings"), 0
        )
        self.assertEqual(self._table_count("SELECT COUNT(*) FROM jobs"), 0)
        self.assertEqual(self._table_count("SELECT COUNT(*) FROM facts"), 1)

    def test_session_purge_include_facts_deletes_linked_facts(self) -> None:
        code, payload, _ = self._run(
            "session",
            "purge",
            "s1",
            "--yes",
            "--include-facts",
            "--json",
        )
        self.assertEqual(code, 0)
        data = json.loads(payload)
        self.assertTrue(data["include_facts"])
        self.assertEqual(data["facts"], 1)
        self.assertEqual(data["facts_deleted"], 1)
        self.assertEqual(self._table_count("SELECT COUNT(*) FROM facts"), 0)

    def test_session_purge_unknown_session_is_safe(self) -> None:
        code, payload, _ = self._run(
            "session", "purge", "does-not-exist", "--json"
        )
        self.assertEqual(code, 0)
        data = json.loads(payload)
        self.assertFalse(data["session_found"])
        self.assertEqual(data["status"], "not_found")
        self.assertEqual(sum(data["counts"].values()), 0)

    def test_session_purge_never_passes_db_path_through_argv(self) -> None:
        fake_argv = [
            "hermes",
            "local-memory",
            "session",
            "purge",
            "s1",
            "--json",
        ]
        with mock.patch.object(sys, "argv", list(fake_argv)):
            code, payload, _ = self._run(
                "session", "purge", "s1", "--json"
            )
            self.assertEqual(code, 0)
            self.assertEqual(sys.argv, fake_argv)
            self.assertNotIn(str(self.db_path), sys.argv)
            self.assertNotIn("--db", sys.argv)
        self.assertIn("counts", json.loads(payload))

    def test_session_purge_has_no_db_argument(self) -> None:
        parser = argparse.ArgumentParser(prog="hermes")
        subs = parser.add_subparsers()
        local_memory = subs.add_parser("local-memory")
        cli.register_cli(local_memory)
        with self.assertRaises(SystemExit):
            with contextlib.redirect_stderr(io.StringIO()):
                parser.parse_args(
                    [
                        "local-memory",
                        "session",
                        "purge",
                        "s1",
                        "--db",
                        str(self.db_path),
                    ]
                )

    def test_missing_database_stays_read_only(self) -> None:
        self.db_path.unlink()
        code, payload, _ = self._run("session", "list", "--json")
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(payload)["count"], 0)
        self.assertFalse(self.db_path.exists())

        code, payload, _ = self._run(
            "session", "purge", "s1", "--yes", "--json"
        )
        self.assertEqual(code, 0)
        data = json.loads(payload)
        self.assertFalse(data["session_found"])
        self.assertEqual(data["status"], "not_found")
        self.assertFalse(self.db_path.exists())


if __name__ == "__main__":
    unittest.main()
