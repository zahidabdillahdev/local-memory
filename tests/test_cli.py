"""Human-readable CLI output and stable JSON compatibility."""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import core.cli as cli
from core.embeddings import EmbeddingIndex, HashEmbeddingProvider
from core.hardening import checksum_path_for
from core.maintenance import backup_if_due
from core.store import MemoryStore


class CLITests(unittest.TestCase):
    def setUp(self) -> None:
        self.tempdir = tempfile.TemporaryDirectory(prefix="lm-cli-")
        self.home = Path(self.tempdir.name)
        (self.home / "local_memory.json").write_text("{}", encoding="utf-8")
        store = MemoryStore(self.home / "local_memory.db")
        store.add_fact(
            "User suka kopi tanpa gula",
            category="user_pref",
            importance=0.8,
            source="test",
        )
        store.add_observation(
            "s1",
            "User sedang mencoba Textual",
            type="project",
            confidence=0.82,
            evidence="chat",
        )
        store.close()

    def tearDown(self) -> None:
        self.tempdir.cleanup()

    def _run(
        self, *argv: str, home: Path | None = None
    ) -> tuple[int, str]:
        parser = argparse.ArgumentParser(prog="hermes")
        subs = parser.add_subparsers()
        local_memory = subs.add_parser("local-memory")
        cli.register_cli(local_memory)
        args = parser.parse_args(["local-memory", *argv])
        stdout = io.StringIO()
        target_home = self.home if home is None else home
        with mock.patch.object(cli, "_home", return_value=target_home):
            with contextlib.redirect_stdout(stdout):
                code = args.func(args)
        return code, stdout.getvalue()

    def _help_text(self, *, styled: bool) -> str:
        parser = argparse.ArgumentParser(prog="hermes")
        subs = parser.add_subparsers()
        local_memory = subs.add_parser("local-memory")
        cli.register_cli(local_memory)
        with mock.patch.object(cli, "_help_color_enabled", return_value=styled):
            return local_memory.format_help()

    def test_help_has_exact_description_groups_guide_and_examples(self) -> None:
        help_text = self._help_text(styled=False)
        self.assertIn(cli.LOCAL_MEMORY_DESCRIPTION, help_text)
        headings = (
            "Memory & Facts:",
            "Sessions & Scopes:",
            "Knowledge Graph & Consolidation:",
            "Search, Trace & Quality:",
            "Maintenance & Backup:",
            "Setup, Health & UI:",
        )
        positions = [help_text.index(heading) for heading in headings]
        self.assertEqual(positions, sorted(positions))
        self.assertIn("stats", help_text)
        self.assertIn("conflicts", help_text)
        for line in (
            "Guide:",
            "  Start with 'hermes local-memory doctor' to verify your runtime and database, or open 'hermes local-memory tui' for an interactive view.",
            "  Session prunes and purges default to dry-run; pass --yes to apply changes.",
            "Examples:",
            "  hermes local-memory tui",
            "  hermes local-memory doctor",
            '  hermes local-memory search "release checklist"',
            "  hermes local-memory session list",
            "  hermes local-memory session prune --older-than 90 --dry-run",
            "  hermes local-memory session purge <session_id> --yes",
        ):
            self.assertIn(line, help_text)
        self.assertNotIn("\033[", help_text)

    def test_help_color_falls_back_without_tty_or_when_disabled(self) -> None:
        class TTY(io.StringIO):
            def isatty(self) -> bool:
                return True

        with mock.patch.object(
            cli.sys, "stdout", io.StringIO()
        ), mock.patch.object(cli.sys, "__stdout__", io.StringIO()):
            self.assertFalse(cli._help_color_enabled())
        with mock.patch.object(
            cli.sys, "stdout", TTY()
        ), mock.patch.dict(os.environ, {"TERM": "xterm-256color"}, clear=False):
            os.environ.pop("NO_COLOR", None)
            self.assertTrue(cli._help_color_enabled())
        with mock.patch.object(
            cli.sys, "stdout", TTY()
        ), mock.patch.dict(os.environ, {"NO_COLOR": "1"}, clear=False):
            self.assertFalse(cli._help_color_enabled())
        with mock.patch.object(
            cli.sys, "stdout", TTY()
        ), mock.patch.dict(os.environ, {"TERM": "dumb"}, clear=False):
            os.environ.pop("NO_COLOR", None)
            self.assertFalse(cli._help_color_enabled())

    def test_help_colors_survive_hermes_speculative_stdout_redirect(self) -> None:
        class TTY(io.StringIO):
            def isatty(self) -> bool:
                return True

        parser = argparse.ArgumentParser(prog="hermes")
        subs = parser.add_subparsers()
        local_memory = subs.add_parser("local-memory")
        cli.register_cli(local_memory)
        with mock.patch.object(
            cli.sys, "stdout", io.StringIO()
        ), mock.patch.object(
            cli.sys, "__stdout__", TTY()
        ), mock.patch.dict(
            os.environ, {"TERM": "xterm-256color"}, clear=False
        ):
            os.environ.pop("NO_COLOR", None)
            help_text = local_memory.format_help()
        self.assertIn("\033[38;2;184;187;38m", help_text)
        self.assertIn(
            "\033[2m\033[38;2;146;131;116mGuide:\033[0m", help_text
        )

    def test_help_uses_gruvbox_colors_when_styled(self) -> None:
        help_text = self._help_text(styled=True)
        self.assertIn(
            "\033[38;2;184;187;38m" + cli.LOCAL_MEMORY_DESCRIPTION,
            help_text,
        )
        self.assertIn(
            "\033[2m\033[38;2;146;131;116mGuide:\033[0m", help_text
        )
        self.assertIn(
            "\033[2m\033[38;2;146;131;116mExamples:\033[0m", help_text
        )
        self.assertIn("\033[38;2;250;189;47m", help_text)
        self.assertIn("\033[38;2;235;219;178m", help_text)
        self.assertIn("\033[38;2;142;192;124m", help_text)
        self.assertIn("\033[38;2;211;134;155m", help_text)

    def test_help_has_no_ansi_for_non_tty_or_no_color(self) -> None:
        class TTY(io.StringIO):
            def isatty(self) -> bool:
                return True

        parser = argparse.ArgumentParser(prog="hermes")
        subs = parser.add_subparsers()
        local_memory = subs.add_parser("local-memory")
        cli.register_cli(local_memory)

        with mock.patch.object(
            cli.sys, "stdout", io.StringIO()
        ), mock.patch.object(cli.sys, "__stdout__", io.StringIO()):
            plain = local_memory.format_help()
        self.assertNotIn("\033[", plain)

        with mock.patch.object(cli.sys, "stdout", TTY()), mock.patch.dict(
            os.environ, {"NO_COLOR": "1", "TERM": "xterm-256color"}, clear=False
        ):
            no_color = local_memory.format_help()
        self.assertNotIn("\033[", no_color)

    def test_setup_prints_active_ready_message(self) -> None:
        code, output = self._run("setup", "--embedding", "fts-only")
        self.assertEqual(code, 0)
        self.assertIn(cli.ACTIVE_READY_MESSAGE, output)

    def test_first_setup_prints_initialization_message(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-first-setup-") as tmp:
            fake_home = Path(tmp) / "home"
            home = fake_home / ".hermes"
            home.mkdir(parents=True)
            (home / "local_memory.json").write_text("{}", encoding="utf-8")
            with mock.patch.object(
                cli.Path, "home", return_value=fake_home
            ):
                code, output = self._run(
                    "setup", "--embedding", "fts-only", home=home
                )
        self.assertEqual(code, 0)
        self.assertIn(
            "Initialized local-memory at ~/.hermes/local_memory.db. "
            "Your local-memory is active and ready.",
            output,
        )

    def test_status_is_human_by_default_and_json_on_request(self) -> None:
        code, human = self._run("status")
        self.assertEqual(code, 0)
        self.assertIn("local-memory status", human)
        self.assertIn("facts", human.lower())
        self.assertNotIn('"db_path":', human)

        code, payload = self._run("status", "--json")
        self.assertEqual(code, 0)
        data = json.loads(payload)
        self.assertEqual(data["facts_active"], 1)
        self.assertIn("latest_consolidation", data)

    def test_status_verbose_shows_diagnostics(self) -> None:
        code, output = self._run("status", "-v")
        self.assertEqual(code, 0)
        self.assertIn("db_path", output)

    def test_list_is_human_and_json(self) -> None:
        code, human = self._run("list")
        self.assertEqual(code, 0)
        self.assertIn("User suka kopi tanpa gula", human)
        self.assertNotIn('"facts":', human)

        code, verbose = self._run("list", "--verbose")
        self.assertEqual(code, 0)
        self.assertIn("source", verbose.lower())

        code, payload = self._run("list", "--json")
        data = json.loads(payload)
        self.assertEqual(data["count"], 1)
        self.assertEqual(data["facts"][0]["text"], "User suka kopi tanpa gula")

    def test_search_is_human_and_json(self) -> None:
        code, human = self._run("search", "kopi")
        self.assertEqual(code, 0)
        self.assertIn("kopi", human)
        self.assertIn("User suka kopi tanpa gula", human)

        code, payload = self._run("search", "kopi", "--json")
        data = json.loads(payload)
        self.assertEqual(data["count"], 1)
        self.assertEqual(data["results"][0]["text"], "User suka kopi tanpa gula")

    def test_search_adaptive_weights_works_without_embeddings(self) -> None:
        code, payload = self._run(
            "search", "kopi", "--adaptive-weights", "--json"
        )
        self.assertEqual(code, 0)
        data = json.loads(payload)
        self.assertEqual(data["count"], 1)
        self.assertEqual(
            data["results"][0]["text"], "User suka kopi tanpa gula"
        )

    def test_pending_is_human_and_json(self) -> None:
        code, human = self._run("pending")
        self.assertEqual(code, 0)
        self.assertIn("Pending observations", human)
        self.assertIn("User sedang mencoba Textual", human)

        code, payload = self._run("pending", "--json")
        data = json.loads(payload)
        self.assertEqual(data["count"], 1)
        self.assertEqual(data["observations"][0]["type"], "project")


    def test_restore_reembeds_a_soft_deleted_fact(self) -> None:
        (self.home / "local_memory.json").write_text(
            json.dumps(
                {
                    "semantic_recall": True,
                    "embedding_provider": "hash",
                    "embedding_dimensions": 128,
                }
            ),
            encoding="utf-8",
        )
        store = MemoryStore(self.home / "local_memory.db")
        try:
            fact_id = int(
                store.add_fact("User likes jasmine tea", category="user_pref")["id"]
            )
            store.forget_fact(fact_id)
        finally:
            store.close()

        code, output = self._run("restore", str(fact_id))
        self.assertEqual(code, 0)
        data = json.loads(output)
        self.assertEqual(data["status"], "restored")
        self.assertTrue(data["embedding_queued"])

        store = MemoryStore(self.home / "local_memory.db")
        embedder = HashEmbeddingProvider(128)
        index = EmbeddingIndex(store.db_path, embedder)
        try:
            self.assertEqual(index.count("fact"), 1)
            scores = index.scores(embedder.embed_one("jasmine tea"), "fact")
            self.assertIn(str(fact_id), scores)
        finally:
            index.close()
            store.close()

    def test_health_exit_is_nonzero_on_attention(self) -> None:
        backup_dir = self.home / "backups" / "local-memory"
        result = backup_if_due(
            self.home / "local_memory.db", backup_dir, interval_hours=0
        )
        checksum_path_for(result["path"]).unlink()
        code, payload = self._run("health", "--json")
        self.assertEqual(code, 1)
        data = json.loads(payload)
        self.assertEqual(data["backup"]["checksum_status"], "missing_checksum")

    def test_approve_all_processes_more_than_one_batch(self) -> None:
        store = MemoryStore(self.home / "local_memory.db")
        try:
            for index in range(205):
                store.add_observation(
                    "s1",
                    f"Unique project fact number {index} about topic{index}",
                    type="project",
                    confidence=0.9,
                )
        finally:
            store.close()
        code, output = self._run("approve", "--all")
        self.assertEqual(code, 0)
        results = json.loads(output)
        self.assertEqual(len(results), 206)
        store = MemoryStore(self.home / "local_memory.db")
        try:
            remaining = store.list_observations(status="candidate", limit=200)
        finally:
            store.close()
        self.assertEqual(remaining, [])

    def test_reject_all_processes_more_than_one_batch(self) -> None:
        store = MemoryStore(self.home / "local_memory.db")
        try:
            for index in range(205):
                store.add_observation(
                    "s1",
                    f"Reject candidate number {index}",
                    type="project",
                    confidence=0.9,
                )
        finally:
            store.close()
        code, output = self._run("reject", "--all")
        self.assertEqual(code, 0)
        self.assertIn("Rejected 206", output)
        store = MemoryStore(self.home / "local_memory.db")
        try:
            remaining = store.list_observations(status="candidate", limit=200)
        finally:
            store.close()
        self.assertEqual(remaining, [])

    def test_conflicts_json_and_human_are_read_only(self) -> None:
        store = MemoryStore(self.home / "local_memory.db")
        try:
            store.add_fact(
                "Aku pakai model Qwen3 Embedding",
                category="tool",
                scope_id="git:alpha",
            )
            store.add_fact(
                "Aku pakai model BGE-M3",
                category="tool",
                scope_id="git:alpha",
            )
            store.add_fact(
                "User suka kopi tanpa gula",
                category="project",
                scope_id="git:alpha",
            )
        finally:
            store.close()
        code, payload = self._run("conflicts", "--json")
        self.assertEqual(code, 0)
        data = json.loads(payload)
        self.assertTrue(data["read_only"])
        self.assertEqual(data["totals"]["duplicate"], 1)
        self.assertGreaterEqual(data["totals"]["conflict"], 1)
        groups = {
            (group["kind"], group["scope_relation"], group["category_relation"])
            for group in data["groups"]
        }
        self.assertIn(("duplicate", "cross_scope", "cross_category"), groups)
        code, human = self._run("conflicts")
        self.assertEqual(code, 0)
        self.assertIn("local-memory conflicts (read-only)", human)
        self.assertIn("duplicate", human)
        self.assertIn("conflict", human)
        store = MemoryStore(self.home / "local_memory.db")
        try:
            facts = store.list_active_facts(all_scopes=True)
        finally:
            store.close()
        self.assertEqual(len(facts), 4)

    def test_health_is_human_and_json(self) -> None:
        code, human = self._run("health")
        self.assertEqual(code, 0)
        self.assertIn("local-memory health", human)
        self.assertIn("quick_check", human)

        code, payload = self._run("health", "--json")
        data = json.loads(payload)
        self.assertEqual(data["quick_check"], "ok")
        self.assertEqual(data["schema_version"], 23)
        self.assertIn("backup", data)
        self.assertIn("checksum_status", data["backup"])


if __name__ == "__main__":
    unittest.main()