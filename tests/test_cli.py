"""Human-readable CLI output and stable JSON compatibility."""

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

    def test_health_is_human_and_json(self) -> None:
        code, human = self._run("health")
        self.assertEqual(code, 0)
        self.assertIn("local-memory health", human)
        self.assertIn("quick_check", human)

        code, payload = self._run("health", "--json")
        data = json.loads(payload)
        self.assertEqual(data["quick_check"], "ok")
        self.assertEqual(data["schema_version"], 21)
        self.assertIn("backup", data)
        self.assertIn("checksum_status", data["backup"])


if __name__ == "__main__":
    unittest.main()