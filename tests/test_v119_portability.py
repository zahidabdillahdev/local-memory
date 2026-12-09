"""v1.19.0 portable JSONL/Markdown export and idempotent import."""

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
from core.portability import (
    FORMAT_VERSION,
    import_export,
    render_markdown,
    write_export,
)
from core.scoping import make_agent_scope
from core.store import MemoryStore


def _seed(store: MemoryStore) -> dict[str, int]:
    base = store.add_fact(
        "Alpha deploys with blue-green",
        category="project",
        scope_id="git:alpha",
        importance=0.8,
        trust=0.9,
        reference_time="2025-01-01T00:00:00+00:00",
    )
    decision = store.add_fact(
        "Rollback is one command",
        category="decision",
        scope_id="git:alpha",
    )
    global_fact = store.add_fact(
        "User prefers concise answers", category="user_pref", scope_id=""
    )
    agent_fact = store.add_fact(
        "Agent found a flaky retry test",
        category="tool",
        scope_id=make_agent_scope("researcher"),
    )
    retired = store.add_fact(
        "Old deploy used FTP", category="project", scope_id="git:alpha"
    )
    store.forget_fact(int(retired["id"]), reason="superseded by blue-green")
    store.add_link(
        int(base["id"]),
        int(decision["id"]),
        relation="related",
        weight=0.7,
        scope_id="git:alpha",
    )
    store.record_outcome(
        "rollback verified",
        outcome_status="success",
        related_to=int(decision["id"]),
        scope_id="git:alpha",
        evidence_summary="ran in staging",
        evidence_exit_code=0,
    )
    store.add_session_learning(
        session_id="s1",
        text="Prefer blue-green for zero downtime",
        content_hash="hash-1",
        watermark="wm-1",
        scope_id="git:alpha",
        status="accepted",
    )
    return {
        "base": int(base["id"]),
        "decision": int(decision["id"]),
        "global": int(global_fact["id"]),
        "agent": int(agent_fact["id"]),
        "retired": int(retired["id"]),
    }


class ExportFormatTests(unittest.TestCase):
    def test_jsonl_export_header_records_and_mode(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-v119-export-") as tmp:
            home = Path(tmp)
            store = MemoryStore(home / "memory.db")
            ids = _seed(store)
            output = home / "export.jsonl"
            result = write_export(
                store,
                output,
                output_format="jsonl",
                include_deleted=True,
                include_learnings=True,
            )
            store.close()
            self.assertTrue(result["ok"])
            self.assertEqual(result["record_counts"]["facts"], 6)
            self.assertEqual(result["record_counts"]["session_learnings"], 1)
            self.assertEqual(output.stat().st_mode & 0o777, 0o600)
            lines = [json.loads(line) for line in output.read_text().splitlines()]
            header = lines[0]
            self.assertEqual(header["type"], "meta")
            self.assertEqual(header["format_version"], FORMAT_VERSION)
            self.assertEqual(header["plugin_version"], "1.1.0")
            self.assertEqual(header["schema_version"], 21)
            self.assertEqual(header["scope_filter"], "all")
            self.assertTrue(header["exported_at"])
            self.assertEqual(
                {record["type"] for record in lines[1:]},
                {"fact", "link", "outcome", "session_learning"},
            )
            retired = next(
                record
                for record in lines[1:]
                if record["type"] == "fact"
                and record["export_id"] == ids["retired"]
            )
            self.assertIsNotNone(retired["valid_to"])

    def test_markdown_export_is_readable_with_tags_and_mode(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-v119-md-") as tmp:
            home = Path(tmp)
            store = MemoryStore(home / "memory.db")
            _seed(store)
            output = home / "export.md"
            write_export(
                store, output, output_format="markdown", include_deleted=True
            )
            store.close()
            self.assertEqual(output.stat().st_mode & 0o777, 0o600)
            text = output.read_text()
            self.assertTrue(text.startswith("---"))
            self.assertIn("format_version: 1", text)
            self.assertIn("## Scope: git:alpha", text)
            self.assertIn("## Scope: Global", text)
            self.assertIn("## Scope: Agent: researcher", text)
            self.assertIn("[current]", text)
            self.assertIn("[superseded; valid_to", text)
            self.assertIn("## Fact Links", text)
            self.assertIn("## Session Learnings", text)

    def test_redact_secrets_hides_values_on_export(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-v119-redact-") as tmp:
            home = Path(tmp)
            store = MemoryStore(home / "memory.db")
            store._conn.execute(
                "INSERT INTO facts (category, peer_id, workspace_id, scope_id, "
                "text, keywords, importance, confidence, trust, valid_from, "
                "source, created_at, updated_at, trust_tier, pinned) VALUES "
                "('general','local-user','hermes','','rotate token=abc123456789',"
                "'rotate',0.6,0.7,0.7,'2025-01-01T00:00:00+00:00','test',"
                "'2025-01-01T00:00:00+00:00','2025-01-01T00:00:00+00:00',"
                "'agent_extracted',0)"
            )
            store._conn.commit()
            plain = home / "plain.jsonl"
            redacted = home / "redacted.jsonl"
            write_export(store, plain, output_format="jsonl")
            write_export(
                store, redacted, output_format="jsonl", redact=True
            )
            store.close()
            self.assertIn("abc123456789", plain.read_text())
            self.assertNotIn("abc123456789", redacted.read_text())

    def test_unknown_format_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-v119-export-bad-") as tmp:
            store = MemoryStore(Path(tmp) / "memory.db")
            try:
                with self.assertRaises(ValueError):
                    write_export(
                        store, Path(tmp) / "x.txt", output_format="yaml"
                    )
            finally:
                store.close()


class ImportRoundTripTests(unittest.TestCase):
    def _export(self, home: Path, *, include_deleted: bool = True) -> Path:
        store = MemoryStore(home / "memory.db")
        _seed(store)
        output = home / "export.jsonl"
        write_export(
            store,
            output,
            output_format="jsonl",
            include_deleted=include_deleted,
            include_learnings=True,
        )
        store.close()
        return output

    def test_round_trip_preserves_data_and_reimport_is_idempotent(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-v119-rt-") as tmp:
            home = Path(tmp)
            output = self._export(home)
            fresh = MemoryStore(home / "fresh.db")
            try:
                summary = import_export(fresh, output)
                self.assertTrue(summary["ok"], summary["errors"])
                self.assertEqual(summary["imported"], 6)
                self.assertEqual(summary["links_restored"], 2)
                self.assertEqual(summary["outcomes_restored"], 1)
                self.assertEqual(summary["learnings_imported"], 1)
                facts = {
                    row["text"]: row
                    for row in fresh._conn.execute(
                        "SELECT * FROM facts ORDER BY id"
                    ).fetchall()
                }
                self.assertEqual(len(facts), 6)
                deploy = facts["Alpha deploys with blue-green"]
                self.assertEqual(deploy["scope_id"], "git:alpha")
                self.assertEqual(deploy["importance"], 0.8)
                self.assertEqual(
                    deploy["valid_from"], "2025-01-01T00:00:00+00:00"
                )
                self.assertIsNotNone(
                    facts["Old deploy used FTP"]["valid_to"]
                )
                self.assertIn(
                    "user_pref",
                    {
                        row["category"]
                        for row in facts.values()
                        if row["scope_id"] == ""
                    },
                )
                self.assertTrue(
                    any(
                        row["scope_id"] == "agent:researcher"
                        for row in facts.values()
                    )
                )
                self.assertEqual(
                    fresh._conn.execute(
                        "SELECT COUNT(*) FROM fact_links"
                    ).fetchone()[0],
                    2,
                )
                learning = fresh._conn.execute(
                    "SELECT status, scope_id FROM session_learnings"
                ).fetchone()
                self.assertEqual(learning["status"], "accepted")
                self.assertEqual(learning["scope_id"], "git:alpha")

                second = import_export(fresh, output)
                self.assertEqual(second["imported"], 0)
                self.assertEqual(second["skipped_duplicate"], 6)
                self.assertEqual(second["links_restored"], 0)
                self.assertEqual(second["learnings_imported"], 0)
                self.assertFalse(second["errors"])
                self.assertEqual(
                    fresh._conn.execute(
                        "SELECT COUNT(*) FROM facts"
                    ).fetchone()[0],
                    6,
                )
            finally:
                fresh.close()

    def test_conflict_policy_stage_queues_pending_review(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-v119-stage-") as tmp:
            home = Path(tmp)
            export = self._export(home)
            target = MemoryStore(home / "target.db")
            try:
                target.add_fact(
                    "Alpha deploys with blue-green today",
                    category="project",
                    scope_id="git:alpha",
                )
                summary = import_export(
                    target, export, conflict_policy="stage"
                )
                self.assertGreaterEqual(summary["staged_conflict"], 1)
                self.assertFalse(summary["errors"])
                pending = target._conn.execute(
                    "SELECT COUNT(*) FROM observations WHERE status='candidate' "
                    "AND conflicts_with IS NOT NULL"
                ).fetchone()[0]
                self.assertGreaterEqual(pending, 1)
                # The pre-existing active fact was not clobbered.
                kept = target.find_active_by_text(
                    "Alpha deploys with blue-green today",
                    scope_id="git:alpha",
                )
                self.assertIsNotNone(kept)
            finally:
                target.close()

    def test_conflict_policy_skip_keeps_existing_fact(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-v119-skip-") as tmp:
            home = Path(tmp)
            export = self._export(home)
            target = MemoryStore(home / "target.db")
            try:
                target.add_fact(
                    "Alpha deploys with blue-green today",
                    category="project",
                    scope_id="git:alpha",
                )
                summary = import_export(
                    target, export, conflict_policy="skip"
                )
                self.assertGreaterEqual(summary["skipped_conflict"], 1)
                self.assertEqual(
                    target._conn.execute(
                        "SELECT COUNT(*) FROM observations"
                    ).fetchone()[0],
                    0,
                )
                self.assertIsNotNone(
                    target.find_active_by_text(
                        "Alpha deploys with blue-green today",
                        scope_id="git:alpha",
                    )
                )
            finally:
                target.close()

    def test_conflict_policy_overwrite_supersedes_existing_fact(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-v119-overwrite-") as tmp:
            home = Path(tmp)
            export = self._export(home)
            target = MemoryStore(home / "target.db")
            try:
                existing = target.add_fact(
                    "Alpha deploys with blue-green today",
                    category="project",
                    scope_id="git:alpha",
                )
                summary = import_export(
                    target, export, conflict_policy="overwrite"
                )
                self.assertGreaterEqual(summary["imported"], 1)
                retired = target._conn.execute(
                    "SELECT valid_to, superseded_by FROM facts WHERE id = ?",
                    (int(existing["id"]),),
                ).fetchone()
                self.assertIsNotNone(retired["valid_to"])
                self.assertIsNotNone(retired["superseded_by"])
                imported = target._conn.execute(
                    "SELECT id, valid_to FROM facts WHERE id = ?",
                    (int(retired["superseded_by"]),),
                ).fetchone()
                self.assertIsNotNone(imported)
                self.assertIsNone(imported["valid_to"])
            finally:
                target.close()

    def test_dry_run_and_scope_override_write_nothing(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-v119-dry-") as tmp:
            home = Path(tmp)
            export = self._export(home)
            target = MemoryStore(home / "target.db")
            try:
                before = target._conn.execute(
                    "SELECT COUNT(*) FROM facts"
                ).fetchone()[0]
                summary = import_export(
                    target,
                    export,
                    dry_run=True,
                    scope_override="agent:importer",
                )
                self.assertTrue(summary["dry_run"])
                self.assertGreater(summary["imported"], 0)
                self.assertEqual(
                    target._conn.execute(
                        "SELECT COUNT(*) FROM facts"
                    ).fetchone()[0],
                    before,
                )
                applied = import_export(
                    target, export, scope_override="agent:importer"
                )
                self.assertFalse(applied["errors"])
                scopes = {
                    row["scope_id"]
                    for row in target._conn.execute(
                        "SELECT DISTINCT scope_id FROM facts"
                    ).fetchall()
                }
                self.assertEqual(scopes, {"agent:importer"})
            finally:
                target.close()

    def test_invalid_export_files_raise_clean_errors(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-v119-bad-") as tmp:
            home = Path(tmp)
            empty = home / "empty.jsonl"
            empty.write_text("")
            bad_header = home / "bad.jsonl"
            bad_header.write_text('{"type": "fact"}\n')
            future = home / "future.jsonl"
            future.write_text(
                json.dumps(
                    {
                        "type": "meta",
                        "format_version": FORMAT_VERSION + 1,
                        "format": "hermes-local-memory",
                    }
                )
                + "\n"
            )
            store = MemoryStore(home / "memory.db")
            try:
                with self.assertRaises(ValueError):
                    import_export(store, empty)
                with self.assertRaises(ValueError):
                    import_export(store, bad_header)
                with self.assertRaises(ValueError):
                    import_export(store, future)
            finally:
                store.close()

    def test_parse_errors_are_reported_without_aborting_valid_rows(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-v119-parse-") as tmp:
            home = Path(tmp)
            export = self._export(home)
            mixed = home / "mixed.jsonl"
            lines = export.read_text().splitlines()
            mixed.write_text(
                "\n".join(lines + ['{"type": "mystery"}', "not json"]) + "\n"
            )
            target = MemoryStore(home / "target.db")
            try:
                summary = import_export(target, mixed)
                self.assertFalse(summary["ok"])
                self.assertEqual(len(summary["errors"]), 2)
                self.assertGreater(summary["imported"], 0)
            finally:
                target.close()

    def test_markdown_rendering_is_deterministic(self) -> None:
        metadata = {
            "format": "hermes-local-memory",
            "format_version": 1,
            "plugin_version": "1.1.0",
            "schema_version": 21,
            "exported_at": "2026-01-01T00:00:00+00:00",
            "scope_filter": "all",
            "record_counts": {"facts": 1},
        }
        records = [
            {
                "type": "fact",
                "export_id": 1,
                "scope_id": "agent:x",
                "category": "tool",
                "text": "agent finding",
                "valid_to": None,
                "valid_from": "2026-01-01T00:00:00+00:00",
                "source": "agent",
                "importance": 0.6,
                "trust": 0.7,
                "created_at": "2026-01-01T00:00:00+00:00",
            }
        ]
        first = render_markdown(metadata, records)
        second = render_markdown(metadata, records)
        self.assertEqual(first, second)
        self.assertIn("Agent: x", first)


class PortabilityCLITests(unittest.TestCase):
    def setUp(self) -> None:
        self.tempdir = tempfile.TemporaryDirectory(prefix="lm-v119-cli-")
        self.home = Path(self.tempdir.name)
        store = MemoryStore(self.home / "local_memory.db")
        fact = store.add_fact(
            "cron finding about flaky retry", category="tool", scope_id="task:nightly"
        )
        store.close()
        self.fact_id = int(fact["id"])

    def tearDown(self) -> None:
        self.tempdir.cleanup()

    def _run(self, *argv: str) -> tuple[int, str, str]:
        parser = argparse.ArgumentParser(prog="hermes")
        subs = parser.add_subparsers()
        local_memory = subs.add_parser("local-memory")
        cli.register_cli(local_memory)
        args = parser.parse_args(["local-memory", *argv])
        stdout, stderr = io.StringIO(), io.StringIO()
        with mock.patch.object(cli, "_home", return_value=self.home):
            with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(
                stderr
            ):
                code = args.func(args)
        return code, stdout.getvalue(), stderr.getvalue()

    def test_scopes_and_promote_scope_cli(self) -> None:
        code, output, _ = self._run("scopes", "--json")
        self.assertEqual(code, 0)
        payload = json.loads(output)
        self.assertEqual(payload["total"], 2)
        scopes = {row["scope_id"] for row in payload["scopes"]}
        self.assertIn("task:nightly", scopes)
        code, output, _ = self._run(
            "promote-scope", str(self.fact_id), "--to", "global", "--reason", "useful"
        )
        self.assertEqual(code, 0)
        self.assertIn("promoted", output)
        code, output, _ = self._run("scopes", "--json")
        payload = json.loads(output)
        global_row = next(
            row for row in payload["scopes"] if row["scope_id"] == ""
        )
        self.assertEqual(global_row["facts_active"], 1)

    def test_export_and_import_cli_round_trip(self) -> None:
        export_path = self.home / "archive.jsonl"
        code, output, _ = self._run(
            "export",
            "--format",
            "jsonl",
            "--output",
            str(export_path),
            "--include-learnings",
        )
        self.assertEqual(code, 0)
        self.assertTrue(export_path.exists())
        self.assertEqual(export_path.stat().st_mode & 0o777, 0o600)
        fresh_home = self.home / "fresh"
        fresh_home.mkdir()
        parser = argparse.ArgumentParser(prog="hermes")
        subs = parser.add_subparsers()
        local_memory = subs.add_parser("local-memory")
        cli.register_cli(local_memory)
        args = parser.parse_args(
            ["local-memory", "import", str(export_path), "--json"]
        )
        stdout = io.StringIO()
        with mock.patch.object(cli, "_home", return_value=fresh_home):
            with contextlib.redirect_stdout(stdout):
                code = args.func(args)
        self.assertEqual(code, 0)
        summary = json.loads(stdout.getvalue())
        self.assertEqual(summary["imported"], 1)
        self.assertEqual(summary["errors"], [])

    def test_feedback_cli_records_signal(self) -> None:
        code, output, _ = self._run(
            "feedback",
            str(self.fact_id),
            "--signal",
            "helpful",
            "--query",
            "flaky retry",
            "--json",
        )
        self.assertEqual(code, 0)
        payload = json.loads(output)
        self.assertEqual(payload["feedback"]["signal"], "helpful")
        store = MemoryStore(self.home / "local_memory.db")
        try:
            self.assertEqual(store.feedback_stats()["helpful_count"], 1)
        finally:
            store.close()
        code, _, stderr = self._run(
            "feedback", "9999", "--signal", "helpful"
        )
        self.assertEqual(code, 1)
        self.assertIn("does not exist", stderr)


if __name__ == "__main__":
    unittest.main()
