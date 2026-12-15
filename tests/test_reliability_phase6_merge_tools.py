"""Reliability release phase 6: safe merge and read-only operator tools."""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
TESTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(TESTS_DIR))

from test_prefetch import _load_provider_module  # noqa: E402

import core.cli as cli  # noqa: E402
from core.review import (  # noqa: E402
    merge_pending_observation,
)
from core.store import MemoryStore  # noqa: E402

plugin = _load_provider_module()


def _run_cli(home: Path, *argv: str) -> tuple[int, str, str]:
    parser = argparse.ArgumentParser(prog="hermes")
    subs = parser.add_subparsers()
    local_memory = subs.add_parser("local-memory")
    cli.register_cli(local_memory)
    args = parser.parse_args(["local-memory", *argv])
    stdout, stderr = io.StringIO(), io.StringIO()
    with mock.patch.object(cli, "_home", return_value=home):
        with contextlib.redirect_stdout(stdout):
            with contextlib.redirect_stderr(stderr):
                code = args.func(args)
    return code, stdout.getvalue(), stderr.getvalue()


def _snapshot(store: MemoryStore) -> dict[str, list[tuple]]:
    return {
        "facts": store._conn.execute(
            "SELECT id, text, valid_to, superseded_by, source_event_id "
            "FROM facts ORDER BY id"
        ).fetchall(),
        "observations": store._conn.execute(
            "SELECT id, status, resolved_fact_id, resolved_by, conflicts_with "
            "FROM observations ORDER BY id"
        ).fetchall(),
        "resolutions": store._conn.execute(
            "SELECT id, fact_id, conflicting_fact_id, resolution, resolved_by "
            "FROM conflict_resolutions ORDER BY id"
        ).fetchall(),
        "links": store._conn.execute(
            "SELECT id, source_fact_id, target_fact_id, relation, valid_to "
            "FROM fact_links ORDER BY id"
        ).fetchall(),
        "history": store._conn.execute(
            "SELECT id, fact_id, action FROM fact_history ORDER BY id"
        ).fetchall(),
    }


class MergePendingObservationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory(prefix="lm-p6-merge-")
        self.store = MemoryStore(Path(self.tmp.name) / "memory.db")

    def tearDown(self) -> None:
        self.store.close()
        self.tmp.cleanup()

    def _seed_merge(self, *, linked: bool = False) -> dict[str, int]:
        self.store.archive_turn(
            "s-old",
            "The deployment target used port 8080 for the previous release.",
            "Confirmed the previous deployment target port.",
            turn_id="t-old",
        )
        self.store.archive_turn(
            "s-new",
            "The deployment target moved to port 9090 for the new release.",
            "Confirmed the new deployment target port.",
            turn_id="t-new",
        )
        event_rows = self.store._conn.execute(
            "SELECT id FROM events ORDER BY id"
        ).fetchall()
        self.assertGreaterEqual(len(event_rows), 2)
        target_event = int(event_rows[-2]["id"])
        observation_event = int(event_rows[-1]["id"])
        target = self.store.add_fact(
            "Deployment target uses port 8080",
            category="project",
            source_event_id=target_event,
            source_session_id="s-old",
        )
        if linked:
            neighbor = self.store.add_fact(
                "Release checklist verifies the deployment target",
                category="project",
            )
            self.store.add_link(
                int(target["id"]),
                int(neighbor["id"]),
                relation="related",
            )
        observation = self.store.add_observation(
            "s-new",
            "Deployment target uses port 9090",
            type="project",
            event_id=observation_event,
            conflicts_with=int(target["id"]),
            conflict_reason="similar active fact needs review before replacement",
        )
        return {
            "target": int(target["id"]),
            "observation": int(observation["id"]),
            "target_event": target_event,
            "observation_event": observation_event,
        }

    def test_merge_dry_run_writes_nothing_and_proposes_fact(self) -> None:
        ids = self._seed_merge(linked=True)
        before = _snapshot(self.store)
        merged_text = "Deployment target uses port 9090, verified by release checks"
        result = merge_pending_observation(
            self.store,
            ids["observation"],
            merged_text,
            actor="cli-review",
            dry_run=True,
        )
        self.assertTrue(result["ok"])
        self.assertEqual(result["status"], "dry_run")
        self.assertTrue(result["dry_run"])
        self.assertFalse(result["applied"])
        self.assertEqual(result["merged_fact"]["text"], merged_text)
        self.assertEqual(result["merged_fact"]["supersedes_id"], ids["target"])
        self.assertEqual(
            result["merged_fact"]["source_event_id"],
            ids["observation_event"],
        )
        write_keys = {
            (item["table"], item["action"]) for item in result["writes"]
        }
        self.assertIn(("facts", "insert"), write_keys)
        self.assertIn(("facts", "supersede"), write_keys)
        self.assertIn(("observations", "resolve"), write_keys)
        self.assertIn(("conflict_resolutions", "insert"), write_keys)
        self.assertEqual(_snapshot(self.store), before)

    def test_merge_apply_is_atomic_and_preserves_provenance(self) -> None:
        ids = self._seed_merge(linked=True)
        before = _snapshot(self.store)
        merged_text = "Deployment target uses port 9090, verified by release checks"
        result = self.store.merge_pending_observation(
            ids["observation"],
            merged_text,
            actor="cli-review",
        )
        self.assertTrue(result["ok"])
        self.assertEqual(result["status"], "merged")
        self.assertFalse(result["dry_run"])
        self.assertTrue(result["applied"])
        new_id = int(result["fact_id"])
        self.assertNotEqual(new_id, ids["target"])

        facts_after = self.store._conn.execute(
            "SELECT COUNT(*) FROM facts"
        ).fetchone()[0]
        self.assertEqual(facts_after, len(before["facts"]) + 1)
        new_fact = self.store.get_fact(new_id)
        self.assertIsNotNone(new_fact)
        self.assertEqual(new_fact["text"], merged_text)
        self.assertEqual(new_fact["category"], "project")
        self.assertEqual(new_fact["source_event_id"], ids["observation_event"])
        self.assertEqual(new_fact["source_session_id"], "s-new")
        self.assertEqual(new_fact["trust_tier"], "human_direct")
        self.assertEqual(new_fact["source"], "review-merge")

        target_row = self.store.get_fact_any_state(ids["target"])
        self.assertIsNotNone(target_row["valid_to"])
        self.assertEqual(target_row["superseded_by"], new_id)
        self.assertEqual(target_row["supersede_reason"], "merged in review")
        self.assertIsNone(self.store.get_fact(ids["target"]))

        stored = self.store.get_observation(ids["observation"])
        self.assertEqual(stored["status"], "accepted")
        self.assertEqual(stored["resolved_fact_id"], new_id)
        self.assertEqual(stored["resolved_by"], "cli-review")
        self.assertEqual(stored["resolution_reason"], "merged in review")
        self.assertIsNotNone(stored["resolved_at"])

        resolutions = [
            dict(row)
            for row in self.store._conn.execute(
                "SELECT * FROM conflict_resolutions ORDER BY id"
            ).fetchall()
        ]
        self.assertEqual(len(resolutions), 1)
        self.assertEqual(resolutions[0]["fact_id"], new_id)
        self.assertEqual(resolutions[0]["conflicting_fact_id"], ids["target"])
        self.assertEqual(resolutions[0]["resolved_by"], "cli-review")
        self.assertEqual(resolutions[0]["resolution"], "accepted")

        # Existing links are repointed from the retired target to the new fact.
        links = self.store.get_fact_links(new_id)
        self.assertEqual(len(links), 1)
        self.assertEqual(links[0]["origin"], "manual")
        self.assertEqual(self.store.get_fact_links(ids["target"]), [])
        history = [
            dict(row)
            for row in self.store._conn.execute(
                "SELECT * FROM fact_history WHERE fact_id = ?", (new_id,)
            ).fetchall()
        ]
        self.assertEqual(len(history), 1)
        self.assertEqual(history[0]["action"], "supersede")

    def test_merge_rejects_empty_and_oversize_text(self) -> None:
        ids = self._seed_merge()
        before = _snapshot(self.store)
        empty = merge_pending_observation(
            self.store, ids["observation"], "   \n", dry_run=False
        )
        self.assertFalse(empty["ok"])
        self.assertEqual(empty["status"], "rejected")
        self.assertIn("empty", empty["reason"])
        oversize = merge_pending_observation(
            self.store,
            ids["observation"],
            "x" * 9000,
            dry_run=False,
        )
        self.assertFalse(oversize["ok"])
        self.assertEqual(oversize["status"], "rejected")
        self.assertIn("maximum fact length", oversize["reason"])
        self.assertEqual(_snapshot(self.store), before)

    def test_merge_rolls_back_fully_on_error(self) -> None:
        ids = self._seed_merge(linked=True)
        before = _snapshot(self.store)

        def boom(*_args, **_kwargs):
            raise RuntimeError("injected merge failure")

        with mock.patch.object(self.store, "_repoint_links_locked", side_effect=boom):
            with self.assertRaises(RuntimeError):
                self.store.merge_pending_observation(
                    ids["observation"],
                    "Deployment target uses port 9090, verified by release checks",
                    actor="cli-review",
                )
        self.assertEqual(_snapshot(self.store), before)
        self.assertEqual(
            self.store.get_observation(ids["observation"])["status"], "candidate"
        )
        self.assertIsNotNone(self.store.get_fact(ids["target"]))


class MergeCliTests(unittest.TestCase):
    def test_review_merge_cli_dry_run_apply_and_empty(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-p6-cli-") as tmp:
            home = Path(tmp)
            (home / "local_memory.json").write_text("{}", encoding="utf-8")
            store = MemoryStore(home / "local_memory.db")
            try:
                target = store.add_fact(
                    "Deployment target uses port 8080",
                    category="project",
                )
                observation = store.add_observation(
                    "s1",
                    "Deployment target uses port 9090",
                    type="project",
                    conflicts_with=int(target["id"]),
                    conflict_reason="similar active fact needs review",
                )
                before = _snapshot(store)
            finally:
                store.close()
            merged_text = "Deployment target uses port 9090, verified by release checks"
            text_file = home / "merged.txt"
            text_file.write_text(merged_text, encoding="utf-8")

            code, out, err = _run_cli(
                home,
                "review",
                "--merge",
                f"pending:observation:{int(observation['id'])}",
                "--text-file",
                str(text_file),
                "--dry-run",
            )
            self.assertEqual(code, 0, err)
            self.assertIn("dry-run", out)
            self.assertIn(merged_text, out)
            self.assertIn("proposed writes", out)
            self.assertIn("conflict_resolutions", out)
            store = MemoryStore(home / "local_memory.db")
            try:
                self.assertEqual(_snapshot(store), before)
            finally:
                store.close()

            # Default without --yes is also dry-run.
            code, out, err = _run_cli(
                home,
                "review",
                "--merge",
                str(int(observation["id"])),
                "--text-file",
                str(text_file),
                "--json",
            )
            self.assertEqual(code, 0, err)
            payload = json.loads(out)
            self.assertTrue(payload["dry_run"])
            self.assertFalse(payload["applied"])
            self.assertEqual(payload["merged_fact"]["text"], merged_text)

            empty_file = home / "empty.txt"
            empty_file.write_text("  \n", encoding="utf-8")
            code, out, err = _run_cli(
                home,
                "review",
                "--merge",
                str(int(observation["id"])),
                "--text-file",
                str(empty_file),
                "--yes",
            )
            self.assertNotEqual(code, 0)
            self.assertIn("empty", err.lower())
            store = MemoryStore(home / "local_memory.db")
            try:
                self.assertEqual(_snapshot(store), before)
            finally:
                store.close()

            code, out, err = _run_cli(
                home,
                "review",
                "--merge",
                str(int(observation["id"])),
                "--text-file",
                str(text_file),
                "--yes",
                "--json",
            )
            self.assertEqual(code, 0, err)
            applied = json.loads(out)
            self.assertTrue(applied["ok"])
            self.assertEqual(applied["status"], "merged")
            self.assertTrue(applied["applied"])
            self.assertEqual(applied["actor"], "cli-review")
            new_id = int(applied["fact_id"])
            store = MemoryStore(home / "local_memory.db")
            try:
                self.assertEqual(
                    [fact["text"] for fact in store.list_active_facts(limit=20)],
                    [merged_text],
                )
                self.assertEqual(
                    store.get_fact_any_state(int(target["id"]))["superseded_by"],
                    new_id,
                )
                stored = store.get_observation(int(observation["id"]))
                self.assertEqual(stored["status"], "accepted")
                self.assertEqual(stored["resolved_fact_id"], new_id)
                self.assertEqual(stored["resolved_by"], "cli-review")
                resolutions = store.conflict_resolutions_for_fact(new_id)
                self.assertEqual(len(resolutions), 1)
                self.assertEqual(resolutions[0]["resolved_by"], "cli-review")
            finally:
                store.close()


class AgentOperatorToolsTests(unittest.TestCase):
    def _provider(self, home: Path):
        store = MemoryStore(home / "local_memory.db")
        provider = object.__new__(plugin.LocalMemoryProvider)
        provider._store = store
        provider._sessions = None
        provider._embedder = None
        provider._embedding_index = None
        provider._config = dict(plugin.DEFAULT_CONFIG)
        provider._config.update(
            {
                "expose_operator_tools": True,
                "semantic_recall": False,
                "embedding_provider": "none",
            }
        )
        provider._home = home
        provider._peer_id = "local-user"
        provider._workspace_id = "hermes"
        provider._scope_id = ""
        provider._scope_auto_resolved = False
        provider._active_scope = ""
        provider._embedding_lock = threading.Lock()
        provider._embedding_failures = 0
        provider._embedding_circuit_open_until = 0.0
        provider._embedding_last_error = ""
        provider._llm = None
        return provider, store

    def test_operator_tool_schemas_are_read_only(self) -> None:
        provider = object.__new__(plugin.LocalMemoryProvider)
        provider._config = {}
        self.assertEqual(len(provider.get_tool_schemas()), 7)
        names = {item["name"] for item in provider._all_tool_schemas()}
        self.assertIn("local_memory_health", names)
        self.assertIn("local_memory_review", names)
        provider._config = {"expose_operator_tools": True}
        advertised = {
            item["name"]: item for item in provider.get_tool_schemas()
        }
        self.assertIn("local_memory_health", advertised)
        self.assertIn("local_memory_review", advertised)
        self.assertEqual(len(advertised), 12)
        health = advertised["local_memory_health"]
        review = advertised["local_memory_review"]
        self.assertIn("read-only", health["description"].lower())
        self.assertIn("read-only", review["description"].lower())
        review_props = review["parameters"]["properties"]
        self.assertEqual(review_props["action"]["enum"], ["list", "revalidate"])
        for forbidden in ("apply", "approve", "reject", "merge"):
            self.assertNotIn(forbidden, review_props)
            self.assertNotIn(forbidden, health["parameters"]["properties"])

    def test_health_and_review_tools_are_read_only(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-p6-tools-") as tmp:
            home = Path(tmp)
            provider, store = self._provider(home)
            try:
                target = store.add_fact(
                    "The API port is 8080", category="tool"
                )
                store._conn.execute(
                    "UPDATE facts SET source_event_id = 999999 WHERE id = ?",
                    (int(target["id"]),),
                )
                store._conn.commit()
                store.add_observation(
                    "s1",
                    "The API port is 9090",
                    type="tool",
                    conflicts_with=int(target["id"]),
                )
                before = _snapshot(store)

                health = json.loads(
                    provider.handle_tool_call("local_memory_health", {})
                )
                self.assertTrue(health["ok"])
                self.assertTrue(health["read_only"])
                self.assertIn("db", health)
                self.assertIn("health", health)
                self.assertIn("retrieval", health)
                self.assertIn("review", health)
                self.assertIn("counts", health["review"])
                self.assertEqual(health["pending_observation_conflicts"], 1)
                self.assertEqual(
                    health["dangling_provenance"]["facts_source_events"], 1
                )
                self.assertEqual(health["dangling_provenance"]["total"], 1)
                self.assertFalse(health["health"]["healthy"])
                self.assertEqual(
                    health["retrieval"]["coverage_status"], "semantic_off"
                )

                listing = json.loads(
                    provider.handle_tool_call(
                        "local_memory_review", {"action": "list", "limit": 10}
                    )
                )
                self.assertTrue(listing["ok"])
                self.assertTrue(listing["read_only"])
                self.assertEqual(listing["action"], "list")
                self.assertEqual(listing["counts"]["pending"], 1)
                self.assertEqual(len(listing["items"]), 1)

                revalidated = json.loads(
                    provider.handle_tool_call(
                        "local_memory_review",
                        {"action": "revalidate", "apply": True},
                    )
                )
                self.assertTrue(revalidated["ok"])
                self.assertEqual(revalidated["action"], "revalidate")
                self.assertTrue(revalidated["read_only"])
                self.assertTrue(revalidated["dry_run"])
                self.assertFalse(revalidated["applied"])
                self.assertEqual(revalidated["valid"], 1)
                self.assertEqual(_snapshot(store), before)
            finally:
                store.close()

    def test_review_tool_applies_scope_and_limit_filters(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-p6-tools-scope-") as tmp:
            home = Path(tmp)
            provider, store = self._provider(home)
            try:
                store.add_observation(
                    "s1", "Alpha project observation", scope_id="git:alpha"
                )
                store.add_observation(
                    "s2", "Beta project observation", scope_id="git:beta"
                )
                alpha = json.loads(
                    provider.handle_tool_call(
                        "local_memory_review",
                        {
                            "action": "list",
                            "scope_id": "git:alpha",
                            "limit": 5,
                        },
                    )
                )
                texts = [item["text"] for item in alpha["items"]]
                self.assertIn("Alpha project observation", texts)
                self.assertNotIn("Beta project observation", texts)
                every = json.loads(
                    provider.handle_tool_call(
                        "local_memory_review",
                        {"action": "list", "all_scopes": True, "limit": 5},
                    )
                )
                all_texts = [item["text"] for item in every["items"]]
                self.assertIn("Alpha project observation", all_texts)
                self.assertIn("Beta project observation", all_texts)
            finally:
                store.close()


if __name__ == "__main__":
    unittest.main()
