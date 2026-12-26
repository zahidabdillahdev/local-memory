"""Phase C: post-write evolution coverage, enqueue safety, and observability."""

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

from test_retrieval_v2 import _load_provider_module  # noqa: E402

import core.cli as cli  # noqa: E402
from core.builtin_import import import_builtin_memories  # noqa: E402
from core.evolution import enqueue_fact_evolution  # noqa: E402
from core.extraction import ObservationResolver, approve_observation  # noqa: E402
from core.portability import import_export, write_export  # noqa: E402
from core.resolution import apply_mem0_decisions  # noqa: E402
from core.sessions import SessionRecall  # noqa: E402
from core.store import MemoryStore  # noqa: E402

plugin = _load_provider_module()


def run_cli(home: Path, *argv: str) -> tuple[int, str, str]:
    parser = argparse.ArgumentParser(prog="hermes")
    subs = parser.add_subparsers()
    lm = subs.add_parser("local-memory")
    cli.register_cli(lm)
    args = parser.parse_args(["local-memory", *argv])
    out, err = io.StringIO(), io.StringIO()
    with mock.patch.object(cli, "_home", return_value=home):
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = args.func(args)
    return code, out.getvalue(), err.getvalue()


def make_provider(store: MemoryStore, sessions=None, home=None, **overrides):
    p = object.__new__(plugin.LocalMemoryProvider)
    p._store = store
    p._home = home
    p._sessions = sessions
    p._embedder = None
    p._embedding_index = None
    p._config = dict(plugin.DEFAULT_CONFIG)
    p._config.update(overrides)
    p._peer_id = "local-user"
    p._workspace_id = "hermes"
    p._scope_id = ""
    p._active_scope = ""
    p._scope_auto_resolved = False
    p._scope_context = None
    p._session_id = "s-new"
    p._primary = True
    p._llm = None
    p._turn_memory_written = False
    p._embedding_failures = 0
    p._embedding_circuit_open_until = 0.0
    p._embedding_last_error = ""
    p._embedding_lock = threading.Lock()
    return p


def evolve_jobs(store: MemoryStore) -> list[dict]:
    rows = store._conn.execute(
        "SELECT payload, status FROM jobs WHERE kind = 'evolve_fact' ORDER BY id"
    ).fetchall()
    return [
        {"payload": json.loads(row["payload"]), "status": row["status"]}
        for row in rows
    ]


def evolve_fact_ids(store: MemoryStore) -> list[int]:
    return [int(job["payload"]["fact_id"]) for job in evolve_jobs(store)]


class HelperTests(unittest.TestCase):
    def test_helper_eligibility_and_failure(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = MemoryStore(Path(tmp) / "m.db")
            try:
                active = store.add_fact("Active helper fact")
                self.assertTrue(
                    enqueue_fact_evolution(
                        store,
                        active["id"],
                        config={},
                        session_id="s1",
                        scope_id="git:demo",
                    )
                )
                jobs = evolve_jobs(store)
                self.assertEqual(len(jobs), 1)
                self.assertEqual(
                    jobs[0]["payload"],
                    {
                        "fact_id": int(active["id"]),
                        "source_session_id": "s1",
                        "scope": "git:demo",
                    },
                )
                self.assertFalse(
                    enqueue_fact_evolution(
                        store,
                        active["id"],
                        config={"proactive_evolution_enabled": False},
                    )
                )
                pinned = store.add_fact("Pinned helper fact", pinned=True)
                self.assertFalse(
                    enqueue_fact_evolution(store, pinned["id"], config={})
                )
                self.assertFalse(enqueue_fact_evolution(store, 999999, config={}))
                retired = store.add_fact("Retired helper fact")
                store.forget_fact(retired["id"])
                self.assertFalse(
                    enqueue_fact_evolution(store, retired["id"], config={})
                )
                with mock.patch.object(
                    store, "enqueue_job", side_effect=RuntimeError("boom")
                ):
                    with self.assertLogs("core.evolution", level="WARNING"):
                        self.assertFalse(
                            enqueue_fact_evolution(store, active["id"], config={})
                        )
                self.assertEqual(len(evolve_jobs(store)), 1)
            finally:
                store.close()


class WritePathTests(unittest.TestCase):
    def test_cli_add_and_record_outcome(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            (home / "local_memory.json").write_text("{}", encoding="utf-8")
            code, out, err = run_cli(home, "add", "CLI evolution fact")
            self.assertEqual(code, 0, err)
            fact_id = int(json.loads(out)["id"])
            code, out, err = run_cli(home, "add", "CLI evolution fact")
            self.assertEqual(code, 0, err)
            self.assertEqual(json.loads(out)["status"], "duplicate")
            code, out, err = run_cli(
                home, "record-outcome", "CLI outcome", "--status", "success"
            )
            self.assertEqual(code, 0, err)
            outcome_id = int(json.loads(out)["id"])
            store = MemoryStore(home / "local_memory.db")
            try:
                self.assertEqual(
                    sorted(evolve_fact_ids(store)), sorted([fact_id, outcome_id])
                )
            finally:
                store.close()
            (home / "local_memory.json").write_text(
                json.dumps({"proactive_evolution_enabled": False}),
                encoding="utf-8",
            )
            code, out, err = run_cli(home, "add", "Disabled CLI fact")
            self.assertEqual(code, 0, err)
            store = MemoryStore(home / "local_memory.db")
            try:
                self.assertEqual(len(evolve_jobs(store)), 2)
            finally:
                store.close()

    def test_provider_add_update_and_on_memory_write(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = MemoryStore(Path(tmp) / "m.db")
            provider = make_provider(store)
            try:
                with mock.patch.object(
                    plugin.LocalMemoryProvider, "_refresh_representation"
                ):
                    added = json.loads(
                        provider._tool_add({"text": "Provider evolution fact"})
                    )
                self.assertEqual(added["status"], "created")
                self.assertEqual(evolve_fact_ids(store), [int(added["id"])])
                with mock.patch.object(
                    plugin.LocalMemoryProvider, "_refresh_representation"
                ):
                    updated = json.loads(
                        provider._tool_update(
                            {
                                "fact_id": added["id"],
                                "text": "Provider evolution fact updated",
                            }
                        )
                    )
                self.assertTrue(updated["ok"], updated)
                new_id = int(updated["new_fact_id"])
                self.assertNotEqual(new_id, int(added["id"]))
                self.assertEqual(
                    evolve_fact_ids(store), [int(added["id"]), new_id]
                )
                store.add_fact(
                    "Builtin old memory", category="general", source="builtin-memory"
                )
                provider.on_memory_write(
                    "replace",
                    "memory",
                    "Builtin new memory",
                    {"previous_content": "Builtin old memory"},
                )
                replaced_id = store.find_active_by_text(
                    "Builtin new memory", peer_id="local-user"
                )
                self.assertIsNotNone(replaced_id)
                self.assertEqual(
                    evolve_fact_ids(store)[-1], int(replaced_id)
                )
                before = len(evolve_jobs(store))
                provider.on_memory_write(
                    "remove",
                    "memory",
                    "",
                    {"previous_content": "Builtin new memory"},
                )
                self.assertEqual(len(evolve_jobs(store)), before)
            finally:
                store.close()

    def test_observation_approval_and_resolution(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = MemoryStore(Path(tmp) / "m.db")
            try:
                obs = store.add_observation(
                    "s1", "User prefers dark mode", confidence=0.9
                )
                result = approve_observation(store, obs, actor="tester")
                self.assertEqual(result["status"], "created")
                created_id = int(result["fact_id"])
                self.assertEqual(evolve_fact_ids(store), [created_id])
                dup = store.add_observation(
                    "s1", "User prefers dark mode", confidence=0.9
                )
                duplicate = approve_observation(store, dup, actor="tester")
                self.assertEqual(duplicate["status"], "duplicate")
                self.assertEqual(len(evolve_jobs(store)), 1)

                target = store.add_fact("User uses VSCode", category="tool")
                row_add = store.add_observation(
                    "s", "User uses Zed", confidence=0.95
                )
                row_upd = store.add_observation(
                    "s", "User uses VSCode", confidence=0.95
                )
                row_del = store.add_observation(
                    "s", "User stopped using old editor", confidence=0.95
                )
                row_noop = store.add_observation(
                    "s", "covered", confidence=0.95
                )
                rows = [row_add, row_upd, row_del, row_noop]
                observations = [
                    {
                        "text": row["text"],
                        "type": "tool",
                        "confidence": 0.95,
                    }
                    for row in rows
                ]
                delete_target = store.add_fact(
                    "User uses old editor", category="tool"
                )
                decisions = {
                    0: {
                        "event": "ADD",
                        "target_fact_id": None,
                        "text": "",
                        "reason": "new",
                    },
                    1: {
                        "event": "UPDATE",
                        "target_fact_id": int(target["id"]),
                        "text": "User uses Zed",
                        "reason": "switch",
                    },
                    2: {
                        "event": "DELETE",
                        "target_fact_id": int(delete_target["id"]),
                        "text": "",
                        "reason": "remove",
                    },
                    3: {
                        "event": "NOOP",
                        "target_fact_id": None,
                        "text": "",
                        "reason": "covered",
                    },
                }
                outcome = apply_mem0_decisions(
                    store,
                    list(zip(rows, observations, strict=False)),
                    decisions,
                    peer_id="local-user",
                    workspace_id="hermes",
                    scope_id="",
                    candidate_ids_by_index={
                        0: set(),
                        1: {int(target["id"])},
                        2: {int(delete_target["id"])},
                        3: set(),
                    },
                )
                self.assertEqual(outcome["applied"], 4)
                ids = evolve_fact_ids(store)
                self.assertEqual(len(ids), 3)
                self.assertEqual(ids[0], created_id)
                # The approval, ADD, and UPDATE fact ids are distinct new facts.
                self.assertEqual(len(set(ids)), 3)
                self.assertNotEqual(ids[1], ids[2])
            finally:
                store.close()

    def test_builtin_import_merge_and_portable_import(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = MemoryStore(Path(tmp) / "m.db")
            try:
                imported = import_builtin_memories(
                    store,
                    entries={
                        "memory": ["Hermes runs locally on macOS."],
                        "user": ["User prefers short answers."],
                    },
                )
                self.assertEqual(imported["imported"], 2)
                self.assertEqual(len(evolve_jobs(store)), 2)
                again = import_builtin_memories(
                    store,
                    entries={
                        "memory": ["Hermes runs locally on macOS."],
                        "user": ["User prefers short answers."],
                    },
                )
                self.assertEqual(again["imported"], 0)
                self.assertEqual(len(evolve_jobs(store)), 2)
                dry = import_builtin_memories(
                    store,
                    entries={"memory": ["Dry run fact"]},
                    dry_run=True,
                )
                self.assertEqual(dry["imported"], 1)
                self.assertEqual(len(evolve_jobs(store)), 2)

                target = store.add_fact(
                    "Deployment target uses port 8080", category="project"
                )
                observation = store.add_observation(
                    "s1",
                    "Deployment target uses port 9090",
                    type="project",
                    conflicts_with=int(target["id"]),
                    conflict_reason="similar",
                )
                before = len(evolve_jobs(store))
                dry_merge = store.merge_pending_observation(
                    int(observation["id"]),
                    "Deployment target uses port 9090, verified",
                    actor="cli-review",
                    dry_run=True,
                )
                self.assertTrue(dry_merge["dry_run"])
                self.assertEqual(len(evolve_jobs(store)), before)
                merged = store.merge_pending_observation(
                    int(observation["id"]),
                    "Deployment target uses port 9090, verified",
                    actor="cli-review",
                )
                self.assertTrue(merged["evolution_queued"])
                self.assertEqual(len(evolve_jobs(store)), before + 1)
                self.assertEqual(evolve_fact_ids(store)[-1], int(merged["fact_id"]))

                export_path = Path(tmp) / "export.jsonl"
                write_export(
                    store,
                    export_path,
                    output_format="jsonl",
                    include_deleted=True,
                    include_learnings=True,
                )
                fresh = MemoryStore(Path(tmp) / "fresh.db")
                try:
                    summary = import_export(fresh, export_path)
                    self.assertGreater(summary["imported"], 0)
                    self.assertGreater(summary["evolution_queued"], 0)
                    self.assertEqual(
                        len(evolve_jobs(fresh)), summary["evolution_queued"]
                    )
                    second = import_export(fresh, export_path)
                    self.assertEqual(second["imported"], 0)
                    self.assertEqual(second["evolution_queued"], 0)
                    self.assertEqual(
                        len(evolve_jobs(fresh)), summary["evolution_queued"]
                    )
                    dry_store = MemoryStore(Path(tmp) / "dry.db")
                    try:
                        dry_summary = import_export(
                            dry_store, export_path, dry_run=True
                        )
                        self.assertEqual(dry_summary["evolution_queued"], 0)
                        self.assertEqual(evolve_jobs(dry_store), [])
                    finally:
                        dry_store.close()
                finally:
                    fresh.close()
            finally:
                store.close()

    def test_cli_approve_lesson_promotion_merge_and_import(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            (home / "local_memory.json").write_text("{}", encoding="utf-8")
            store = MemoryStore(home / "local_memory.db")
            try:
                obs = store.add_observation(
                    "s1", "CLI approval creates fact", confidence=0.9
                )
                learning = store.add_session_learning(
                    session_id="s1",
                    text="Session lesson promoted from CLI",
                    content_hash="cli-lesson-hash",
                    watermark="wm-cli",
                )
                target = store.add_fact(
                    "CLI merge target port 8080", category="project"
                )
                merge_obs = store.add_observation(
                    "s1",
                    "CLI merge target port 9090",
                    type="project",
                    conflicts_with=int(target["id"]),
                    conflict_reason="similar",
                )
            finally:
                store.close()
            code, out, err = run_cli(home, "approve", str(obs["id"]))
            self.assertEqual(code, 0, err)
            code, out, err = run_cli(
                home, "resolve", str(learning["id"]), "--kind", "lesson"
            )
            self.assertEqual(code, 0, err)
            merged_text = home / "merged.txt"
            merged_text.write_text(
                "CLI merge target port 9090, verified", encoding="utf-8"
            )
            code, out, err = run_cli(
                home,
                "review",
                "--merge",
                str(merge_obs["id"]),
                "--text-file",
                str(merged_text),
                "--yes",
                "--json",
            )
            self.assertEqual(code, 0, err)
            merge_payload = json.loads(out)
            self.assertTrue(merge_payload["evolution_queued"])

            store = MemoryStore(home / "local_memory.db")
            try:
                ids = evolve_fact_ids(store)
                self.assertEqual(len(ids), 3)
                self.assertEqual(
                    ids[-1], int(merge_payload["fact_id"])
                )
            finally:
                store.close()

    def test_enqueue_failure_never_breaks_write(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = MemoryStore(Path(tmp) / "m.db")
            provider = make_provider(store)
            try:
                with mock.patch.object(
                    store, "enqueue_job", side_effect=RuntimeError("queue down")
                ):
                    with self.assertLogs("core.evolution", level="WARNING"):
                        added = json.loads(
                            provider._tool_add({"text": "Queue failure fact"})
                        )
                self.assertTrue(added["ok"], added)
                self.assertIsNotNone(
                    store.find_active_by_text("Queue failure fact")
                )
                with mock.patch.object(
                    store, "enqueue_job", side_effect=RuntimeError("queue down")
                ):
                    observation = store.add_observation(
                        "s1", "Queue failure approval", confidence=0.9
                    )
                    with self.assertLogs("core.evolution", level="WARNING"):
                        approved = approve_observation(
                            store, observation, actor="tester"
                        )
                self.assertEqual(approved["status"], "created")
                with mock.patch.object(
                    store, "enqueue_job", side_effect=RuntimeError("queue down")
                ):
                    with self.assertLogs("core.evolution", level="WARNING"):
                        imported = import_builtin_memories(
                            store,
                            entries={"memory": ["Queue failure import fact"]},
                        )
                self.assertEqual(imported["imported"], 1)
                self.assertEqual(evolve_jobs(store), [])
            finally:
                store.close()


class WorkerAndObservabilityTests(unittest.TestCase):
    def test_pinned_and_ineligible_never_modified(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = MemoryStore(Path(tmp) / "m.db")
            sessions = SessionRecall(store.db_path, store=store)
            try:
                pinned = store.add_fact(
                    "Pinned operating rule",
                    category="user_pref",
                    pinned=True,
                    evolution_config={},
                )
                self.assertEqual(evolve_jobs(store), [])
                quarantined = store.add_fact(
                    "Quarantined fact for evolution",
                    quarantine_reason="guard",
                    evolution_config={},
                )
                self.assertEqual(evolve_jobs(store), [])
                retired = store.add_fact(
                    "Already retired fact",
                    valid_to="2020-01-01T00:00:00+00:00",
                    evolution_config={},
                )
                self.assertEqual(evolve_jobs(store), [])
                self.assertIsNotNone(quarantined.get("id"))
                self.assertIsNotNone(retired.get("id"))
                # Defensive job handler skip for manually queued pinned work.
                job_id = store.enqueue_job(
                    "evolve_fact", {"fact_id": int(pinned["id"])}
                )
                claimed = store.claim_job()
                provider = make_provider(store, sessions)
                provider._handle_evolve_fact_job(claimed["payload"], claimed)
                store.complete_job(job_id)
                self.assertEqual(
                    store._conn.execute(
                        "SELECT COUNT(*) FROM fact_links"
                    ).fetchone()[0],
                    0,
                )
                self.assertEqual(
                    store._conn.execute(
                        "SELECT COUNT(*) FROM fact_history WHERE action='evolve'"
                    ).fetchone()[0],
                    0,
                )
            finally:
                sessions.close()
                store.close()

    def test_worker_links_and_observability_before_after(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = MemoryStore(Path(tmp) / "m.db")
            sessions = SessionRecall(store.db_path, store=store)
            provider = make_provider(
                store,
                sessions,
                conflict_detection=False,
                proactive_evolution_min_similarity=0.1,
                proactive_evolution_lexical_min_similarity=0.1,
                proactive_evolution_refresh_summary=False,
            )
            try:
                before = store.evolution_health()
                self.assertEqual(before["jobs"], {"queued": 0, "running": 0, "done": 0, "failed": 0})
                self.assertEqual(before["facts_with_history"], 0)
                self.assertIsNone(before["latest_at"])
                older = store.add_fact(
                    "Release checklist requires a verified checksum before publish",
                    category="decision",
                    source_session_id="s-old",
                )
                store._conn.execute(
                    "UPDATE facts SET created_at = ? WHERE id = ?",
                    ("2026-01-01T00:00:00+00:00", int(older["id"])),
                )
                store._conn.commit()
                with mock.patch.object(
                    plugin.LocalMemoryProvider, "_refresh_representation"
                ):
                    added = json.loads(
                        provider._tool_add(
                            {
                                "text": "Release checklist requires a verified checksum and signed tag before publish",
                                "category": "decision",
                                "session_id": "s-new",
                            }
                        )
                    )
                self.assertEqual(added["status"], "created", added)
                self.assertEqual(store.evolution_health()["jobs"]["queued"], 1)
                claimed = store.claim_job()
                self.assertEqual(claimed["kind"], "evolve_fact")
                provider._handle_evolve_fact_job(claimed["payload"], claimed)
                store.complete_job(int(claimed["id"]))
                after = store.evolution_health()
                self.assertEqual(after["jobs"]["done"], 1)
                self.assertEqual(after["jobs"]["queued"], 0)
                self.assertEqual(after["facts_with_history"], 1)
                self.assertGreaterEqual(
                    sum(after["links_by_relation"].values()), 1
                )
                self.assertTrue(after["latest_at"])
                self.assertTrue(after["latest_history_at"])
                self.assertTrue(after["latest_job_finished_at"])
                self.assertEqual(store.job_health()["evolve_fact"]["done"], 1)
                self.assertEqual(store.schema_version(), 23)
            finally:
                sessions.close()
                store.close()

    def test_cli_and_provider_observability_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            (home / "local_memory.json").write_text("{}", encoding="utf-8")
            store = MemoryStore(home / "local_memory.db")
            sessions = SessionRecall(store.db_path, store=store)
            try:
                with mock.patch.object(
                    plugin.LocalMemoryProvider, "_refresh_representation"
                ):
                    provider = make_provider(store, sessions, home=home)
                    provider._tool_add({"text": "Observability fact"})
            finally:
                sessions.close()
                store.close()
            code, out, err = run_cli(home, "stats", "--json")
            self.assertEqual(code, 0, err)
            stats = json.loads(out)
            self.assertIn("evolution", stats)
            self.assertEqual(stats["evolution"]["jobs"]["queued"], 1)
            code, out, err = run_cli(home, "health", "--json")
            self.assertEqual(code, 0, err)
            health = json.loads(out)
            self.assertIn("evolution", health)
            self.assertEqual(health["job_health"]["evolve_fact"]["queued"], 1)
            self.assertEqual(health["schema_version"], 23)
            code, out, err = run_cli(home, "status", "--json")
            self.assertEqual(code, 0, err)
            self.assertIn("evolution", json.loads(out))

            store = MemoryStore(home / "local_memory.db")
            sessions = SessionRecall(store.db_path, store=store)
            try:
                provider = make_provider(store, sessions, home=home)
                tool_stats = json.loads(provider._tool_stats())
                self.assertIn("evolution", tool_stats)
                self.assertIn("evolve_fact", tool_stats["job_health"])
                tool_health = json.loads(provider._tool_health({}))
                self.assertIn("evolution", tool_health)
            finally:
                sessions.close()
                store.close()

class AdditionalCoverageTests(unittest.TestCase):
    def test_direct_add_fact_opt_in_and_ineligible(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = MemoryStore(Path(tmp) / "m.db")
            try:
                no_cfg = store.add_fact("No config fact")
                self.assertIsNotNone(no_cfg["id"])
                self.assertEqual(evolve_jobs(store), [])
                enabled = store.add_fact("Enabled config fact", evolution_config={})
                self.assertEqual(evolve_fact_ids(store), [int(enabled["id"])])
                disabled = store.add_fact(
                    "Disabled config fact",
                    evolution_config={"proactive_evolution_enabled": False},
                )
                self.assertIsNotNone(disabled["id"])
                self.assertEqual(len(evolve_jobs(store)), 1)
                for kwargs in (
                    {"pinned": True},
                    {"quarantine_reason": "guard"},
                    {"valid_to": "2020-01-01T00:00:00+00:00"},
                ):
                    with self.subTest(kwargs=kwargs):
                        store.add_fact(
                            f"Ineligible {kwargs}", evolution_config={}, **kwargs
                        )
                self.assertEqual(len(evolve_jobs(store)), 1)
            finally:
                store.close()

    def test_provider_conflict_paths_update_pinned_and_disabled(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = MemoryStore(Path(tmp) / "m.db")
            provider = make_provider(store)
            disabled_provider = make_provider(
                store, proactive_evolution_enabled=False
            )
            try:
                with mock.patch.object(
                    plugin.LocalMemoryProvider, "_refresh_representation"
                ):
                    result = provider._store_fact_with_conflict(
                        "Provider conflict path fact",
                        category="general",
                        session_id="s1",
                    )
                self.assertEqual(result["status"], "created")
                self.assertEqual(evolve_fact_ids(store), [int(result["id"])])
                duplicate = provider._store_fact_with_conflict(
                    "Provider conflict path fact",
                    category="general",
                )
                self.assertEqual(duplicate["status"], "duplicate")
                self.assertEqual(len(evolve_jobs(store)), 1)
                with mock.patch.object(
                    plugin.LocalMemoryProvider, "_refresh_representation"
                ):
                    disabled = disabled_provider._store_fact_with_conflict(
                        "Disabled provider fact", category="general"
                    )
                self.assertEqual(disabled["status"], "created")
                self.assertEqual(len(evolve_jobs(store)), 1)

                pinned = store.add_fact(
                    "Pinned provider rule", category="user_pref", pinned=True
                )
                with mock.patch.object(
                    plugin.LocalMemoryProvider, "_refresh_representation"
                ):
                    rejected = json.loads(
                        provider._tool_update(
                            {
                                "fact_id": int(pinned["id"]),
                                "text": "Attempt to update pinned",
                            }
                        )
                    )
                self.assertFalse(rejected["ok"])
                self.assertEqual(rejected.get("error_code"), "FACT_PINNED")
                self.assertEqual(len(evolve_jobs(store)), 1)

                old = store.add_fact("Old supersede target", category="general")
                with mock.patch.object(
                    plugin.LocalMemoryProvider, "_refresh_representation"
                ):
                    replaced = json.loads(
                        provider._tool_update(
                            {
                                "fact_id": int(old["id"]),
                                "text": "New superseding target",
                            }
                        )
                    )
                self.assertTrue(replaced["ok"], replaced)
                self.assertEqual(
                    evolve_fact_ids(store)[-1], int(replaced["new_fact_id"])
                )
                self.assertEqual(len(evolve_jobs(store)), 2)

                with mock.patch.object(
                    plugin.LocalMemoryProvider, "_refresh_representation"
                ):
                    provider.on_memory_write(
                        "add", "user", "Provider memory write add"
                    )
                self.assertEqual(len(evolve_jobs(store)), 3)
                before = len(evolve_jobs(store))
                disabled_provider.on_memory_write(
                    "add", "user", "Disabled provider memory write"
                )
                self.assertEqual(len(evolve_jobs(store)), before)
            finally:
                store.close()

    def test_cli_supersede_and_command_disabled_configs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            (home / "local_memory.json").write_text("{}", encoding="utf-8")
            _, out, _ = run_cli(home, "add", "CLI supersede old fact")
            old_id = int(json.loads(out)["id"])
            code, out, err = run_cli(
                home,
                "add",
                "CLI supersede new fact",
                "--supersedes-id",
                str(old_id),
            )
            self.assertEqual(code, 0, err)
            new_id = int(json.loads(out)["id"])
            store = MemoryStore(home / "local_memory.db")
            try:
                self.assertEqual(evolve_fact_ids(store), [old_id, new_id])
                approved_obs = store.add_observation(
                    "s1", "CLI approval before disabled config", confidence=0.9
                )
                lesson = store.add_session_learning(
                    session_id="s1",
                    text="CLI lesson before disabled config",
                    content_hash="cli-lesson-disabled",
                    watermark="wm-disabled",
                )
            finally:
                store.close()
            (home / "local_memory.json").write_text(
                json.dumps({"proactive_evolution_enabled": False}),
                encoding="utf-8",
            )
            code, out, err = run_cli(home, "add", "CLI disabled fact")
            self.assertEqual(code, 0, err)
            code, out, err = run_cli(home, "approve", str(approved_obs["id"]))
            self.assertEqual(code, 0, err)
            code, out, err = run_cli(
                home, "resolve", str(lesson["id"]), "--kind", "lesson"
            )
            self.assertEqual(code, 0, err)
            store = MemoryStore(home / "local_memory.db")
            try:
                self.assertEqual(len(evolve_jobs(store)), 2)
            finally:
                store.close()

    def test_import_conflict_policies_and_failure(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            source = MemoryStore(Path(tmp) / "source.db")
            try:
                source.add_fact(
                    "Alpha deploys with blue-green strategy",
                    category="project",
                )
                export_path = Path(tmp) / "one.jsonl"
                write_export(source, export_path, output_format="jsonl")
            finally:
                source.close()
            for policy, expected_jobs in (
                ("skip", 0),
                ("stage", 0),
                ("overwrite", 1),
            ):
                with self.subTest(policy=policy):
                    target = MemoryStore(Path(tmp) / f"{policy}.db")
                    try:
                        target.add_fact(
                            "Alpha deploys with blue-green strategy today",
                            category="project",
                        )
                        summary = import_export(
                            target,
                            export_path,
                            conflict_policy=policy,
                        )
                        self.assertEqual(
                            summary["evolution_queued"], expected_jobs
                        )
                        self.assertEqual(
                            len(evolve_jobs(target)), expected_jobs
                        )
                    finally:
                        target.close()
            failed = MemoryStore(Path(tmp) / "failed-enqueue.db")
            try:
                with mock.patch.object(
                    failed, "enqueue_job", side_effect=RuntimeError("queue down")
                ):
                    with self.assertLogs("core.evolution", level="WARNING"):
                        summary = import_export(failed, export_path)
                self.assertEqual(summary["imported"], 1)
                self.assertEqual(summary["evolution_queued"], 0)
                self.assertEqual(len(evolve_jobs(failed)), 0)
            finally:
                failed.close()

    def test_import_pinned_and_retired_do_not_enqueue(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = MemoryStore(Path(tmp) / "m.db")
            try:
                result = store.import_bundle(
                    {
                        "facts": [
                            {
                                "export_id": 1,
                                "text": "Imported active fact",
                                "category": "general",
                            },
                            {
                                "export_id": 2,
                                "text": "Imported pinned fact",
                                "category": "user_pref",
                                "pinned": 1,
                            },
                            {
                                "export_id": 3,
                                "text": "Imported retired fact",
                                "category": "general",
                                "valid_to": "2020-01-01T00:00:00+00:00",
                            },
                        ]
                    }
                )
                self.assertEqual(result["imported"], 3)
                self.assertEqual(result["evolution_queued"], 1)
                ids = evolve_fact_ids(store)
                self.assertEqual(len(ids), 1)
                self.assertEqual(
                    store.get_fact(ids[0])["text"], "Imported active fact"
                )
            finally:
                store.close()

    def test_merge_and_resolution_dry_run_read_only_do_not_enqueue(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = MemoryStore(Path(tmp) / "m.db")
            try:
                target = store.add_fact(
                    "Deployment target port 8080", category="project"
                )
                obs = store.add_observation(
                    "s1",
                    "Deployment target port 9090",
                    type="project",
                    conflicts_with=int(target["id"]),
                    conflict_reason="similar",
                )
                before = len(evolve_jobs(store))
                dry = store.merge_pending_observation(
                    int(obs["id"]),
                    "Deployment target port 9090 verified",
                    actor="cli-review",
                    dry_run=True,
                )
                self.assertTrue(dry["dry_run"])
                self.assertEqual(len(evolve_jobs(store)), before)
                # ReadOnlyStore dry-run path used by the CLI.
                ro = __import__("core.store", fromlist=["ReadOnlyStore"]).ReadOnlyStore(
                    store.db_path
                )
                try:
                    dry_ro = ro.merge_pending_observation(
                        int(obs["id"]),
                        "Deployment target port 9090 verified",
                        actor="cli-review",
                        dry_run=True,
                    )
                finally:
                    ro.close()
                self.assertTrue(dry_ro["dry_run"])
                self.assertEqual(len(evolve_jobs(store)), before)
                # Retired target cannot merge; no job.
                store.supersede_fact(
                    int(target["id"]),
                    int(
                        store.add_fact(
                            "Deployment target port 8081",
                            category="project",
                        )["id"]
                    ),
                )
                rejected = store.merge_pending_observation(
                    int(obs["id"]),
                    "Deployment target port 9090 verified",
                    actor="cli-review",
                )
                self.assertFalse(rejected["ok"])
                self.assertEqual(len(evolve_jobs(store)), before)
            finally:
                store.close()

    def test_provider_import_builtin_and_tool_approve(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = MemoryStore(Path(tmp) / "m.db")
            provider = make_provider(store)
            try:
                entries = {
                    "memory": ["Provider imported memory fact"],
                    "user": ["Provider imported user fact"],
                }
                with mock.patch.dict(
                    plugin.import_builtin_memories.__globals__,
                    {"load_builtin_entries": lambda: entries},
                ):
                    payload = json.loads(provider._tool_import_builtin({}))
                self.assertTrue(payload["ok"], payload)
                self.assertEqual(payload["imported"], 2)
                self.assertEqual(len(evolve_jobs(store)), 2)
                with mock.patch.dict(
                    plugin.import_builtin_memories.__globals__,
                    {"load_builtin_entries": lambda: entries},
                ):
                    again = json.loads(provider._tool_import_builtin({}))
                self.assertEqual(again["imported"], 0)
                self.assertEqual(len(evolve_jobs(store)), 2)

                provider._resolver = ObservationResolver(
                    store, evolution_config=provider._config
                )
                observation = store.add_observation(
                    "s1", "Provider tool approval fact", confidence=0.9
                )
                result = provider._approve_one(int(observation["id"]))
                self.assertEqual(result["status"], "created")
                self.assertEqual(
                    evolve_fact_ids(store)[-1], int(result["fact_id"])
                )
                self.assertEqual(len(evolve_jobs(store)), 3)
            finally:
                store.close()

    def test_observability_read_only_keys_and_schema(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = MemoryStore(Path(tmp) / "m.db")
            try:
                store.add_fact("Observability baseline")
                tables = (
                    "facts",
                    "jobs",
                    "fact_links",
                    "fact_history",
                    "observations",
                )
                before = {
                    table: store._conn.execute(
                        f"SELECT COUNT(*) FROM {table}"
                    ).fetchone()[0]
                    for table in tables
                }
                jh = store.job_health()
                for key in (
                    "queued",
                    "running",
                    "done",
                    "failed",
                    "stale_running",
                    "oldest_queued_age_seconds",
                    "evolve_fact",
                ):
                    self.assertIn(key, jh)
                for key in ("queued", "running", "done", "failed"):
                    self.assertIn(key, jh["evolve_fact"])
                stats = store.stats()
                overview = store.database_overview()
                evo = store.evolution_health()
                for block in (stats["evolution"], overview["evolution"], evo):
                    self.assertEqual(
                        set(block["jobs"]),
                        {"queued", "running", "done", "failed"},
                    )
                    for relation in (
                        "related",
                        "refines",
                        "supports",
                        "mitigates",
                    ):
                        self.assertIn(relation, block["links_by_relation"])
                    self.assertIn("facts_with_history", block)
                    self.assertIn("latest_at", block)
                self.assertIsNone(evo["latest_at"])
                after = {
                    table: store._conn.execute(
                        f"SELECT COUNT(*) FROM {table}"
                    ).fetchone()[0]
                    for table in tables
                }
                self.assertEqual(before, after)
                self.assertEqual(store.schema_version(), 23)
            finally:
                store.close()


class EdgeCoverageTests(unittest.TestCase):
    def test_disabled_config_across_core_helpers(self) -> None:
        off = {"proactive_evolution_enabled": False}
        with tempfile.TemporaryDirectory() as tmp:
            store = MemoryStore(Path(tmp) / "m.db")
            try:
                store.add_fact("Disabled add", evolution_config=off)
                store.record_outcome(
                    "Disabled outcome",
                    outcome_status="success",
                    evolution_config=off,
                )
                learning = store.add_session_learning(
                    session_id="s1",
                    text="Disabled lesson",
                    content_hash="disabled-lesson",
                    watermark="wm-disabled",
                )
                promoted = store.promote_session_learning(
                    int(learning["id"]), evolution_config=off
                )
                self.assertEqual(promoted["status"], "durable")
                target = store.add_fact(
                    "Disabled merge target", category="project"
                )
                observation = store.add_observation(
                    "s1",
                    "Disabled merge target updated",
                    type="project",
                    conflicts_with=int(target["id"]),
                    conflict_reason="similar",
                )
                merged = store.merge_pending_observation(
                    int(observation["id"]),
                    "Disabled merge target updated and verified",
                    actor="cli-review",
                    evolution_config=off,
                )
                self.assertFalse(merged["evolution_queued"])
                imported = store.import_bundle(
                    {
                        "facts": [
                            {
                                "export_id": 1,
                                "text": "Disabled import fact",
                                "category": "general",
                            }
                        ]
                    },
                    evolution_config=off,
                )
                self.assertEqual(imported["imported"], 1)
                self.assertEqual(imported["evolution_queued"], 0)
                observation2 = store.add_observation(
                    "s1", "Disabled resolver fact", confidence=0.9
                )
                resolved = ObservationResolver(
                    store, evolution_config=off
                ).resolve(observation2, peer_id="local-user")
                self.assertEqual(resolved["status"], "created")
                row = store.add_observation(
                    "s1", "Disabled mem0 fact", confidence=0.9
                )
                outcome = apply_mem0_decisions(
                    store,
                    [
                        (
                            row,
                            {
                                "text": row["text"],
                                "type": "general",
                                "confidence": 0.9,
                            },
                        )
                    ],
                    {
                        0: {
                            "event": "ADD",
                            "target_fact_id": None,
                            "text": "",
                            "reason": "new",
                        }
                    },
                    peer_id="local-user",
                    workspace_id="hermes",
                    scope_id="",
                    candidate_ids_by_index={0: set()},
                    evolution_config=off,
                )
                self.assertEqual(outcome["applied"], 1)
                builtin = import_builtin_memories(
                    store,
                    entries={"memory": ["Disabled builtin import fact"]},
                    evolution_config=off,
                )
                self.assertEqual(builtin["imported"], 1)
                self.assertEqual(evolve_jobs(store), [])
            finally:
                store.close()

    def test_resolver_rejected_duplicate_and_pending_do_not_enqueue(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = MemoryStore(Path(tmp) / "m.db")
            try:
                resolver = ObservationResolver(store, evolution_config={})
                rejected = resolver.resolve({"id": 0, "text": ""})
                self.assertEqual(rejected["status"], "rejected")
                existing = store.add_fact("Exact duplicate resolver fact")
                duplicate_observation = store.add_observation(
                    "s1", "Exact duplicate resolver fact", confidence=0.9
                )
                duplicate = resolver.resolve(
                    duplicate_observation, peer_id="local-user"
                )
                self.assertEqual(duplicate["status"], "duplicate")
                target = store.add_fact("Pending conflict target fact")
                pending_observation = store.add_observation(
                    "s1",
                    "Pending conflict candidate fact",
                    conflicts_with=int(target["id"]),
                    conflict_reason="needs review",
                )
                pending = resolver.resolve(
                    pending_observation,
                    peer_id="local-user",
                    approve_conflict=False,
                )
                self.assertEqual(pending["status"], "pending_conflict")
                self.assertEqual(evolve_jobs(store), [])
                created_observation = store.add_observation(
                    "s1", "Fresh resolver fact", confidence=0.9
                )
                created = resolver.resolve(
                    created_observation, peer_id="local-user"
                )
                self.assertEqual(created["status"], "created")
                self.assertEqual(
                    evolve_fact_ids(store), [int(created["fact_id"])]
                )
                self.assertEqual(
                    int(existing["id"]), int(duplicate["fact_id"])
                )
            finally:
                store.close()

    def test_provider_disabled_update_and_import_builtin(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = MemoryStore(Path(tmp) / "m.db")
            provider = make_provider(
                store, home=Path(tmp), proactive_evolution_enabled=False
            )
            try:
                old = store.add_fact("Disabled update old fact")
                with mock.patch.object(
                    plugin.LocalMemoryProvider, "_refresh_representation"
                ):
                    updated = json.loads(
                        provider._tool_update(
                            {
                                "fact_id": int(old["id"]),
                                "text": "Disabled update new fact",
                            }
                        )
                    )
                self.assertTrue(updated["ok"], updated)
                entries = {"memory": ["Disabled provider builtin fact"]}
                with mock.patch.dict(
                    plugin.import_builtin_memories.__globals__,
                    {"load_builtin_entries": lambda: entries},
                ):
                    payload = json.loads(provider._tool_import_builtin({}))
                self.assertTrue(payload["ok"], payload)
                self.assertEqual(payload["imported"], 1)
                self.assertEqual(evolve_jobs(store), [])
                self.assertEqual(evolve_fact_ids(store), [])
            finally:
                store.close()

    def test_cli_import_dry_run_disabled_and_enabled(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            source = MemoryStore(base / "source.db")
            try:
                source.add_fact("CLI portable import fact", category="general")
                export_path = base / "export.jsonl"
                write_export(source, export_path, output_format="jsonl")
            finally:
                source.close()

            disabled_home = base / "disabled"
            disabled_home.mkdir()
            (disabled_home / "local_memory.json").write_text(
                json.dumps({"proactive_evolution_enabled": False}),
                encoding="utf-8",
            )
            code, out, err = run_cli(
                disabled_home,
                "import",
                str(export_path),
                "--dry-run",
                "--json",
            )
            self.assertEqual(code, 0, err)
            self.assertEqual(json.loads(out)["evolution_queued"], 0)
            code, out, err = run_cli(
                disabled_home, "import", str(export_path), "--json"
            )
            self.assertEqual(code, 0, err)
            payload = json.loads(out)
            self.assertGreater(payload["imported"], 0)
            self.assertEqual(payload["evolution_queued"], 0)
            store = MemoryStore(disabled_home / "local_memory.db")
            try:
                self.assertEqual(evolve_jobs(store), [])
            finally:
                store.close()

            enabled_home = base / "enabled"
            enabled_home.mkdir()
            (enabled_home / "local_memory.json").write_text(
                "{}", encoding="utf-8"
            )
            code, out, err = run_cli(
                enabled_home, "import", str(export_path), "--json"
            )
            self.assertEqual(code, 0, err)
            payload = json.loads(out)
            self.assertEqual(
                payload["evolution_queued"], payload["imported"]
            )
            store = MemoryStore(enabled_home / "local_memory.db")
            try:
                self.assertEqual(
                    len(evolve_jobs(store)), payload["evolution_queued"]
                )
            finally:
                store.close()

    def test_cli_review_merge_dry_run_and_disabled(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            (home / "local_memory.json").write_text("{}", encoding="utf-8")
            store = MemoryStore(home / "local_memory.db")
            try:
                target = store.add_fact(
                    "Merge target port 8080", category="project"
                )
                observation = store.add_observation(
                    "s1",
                    "Merge target port 9090",
                    type="project",
                    conflicts_with=int(target["id"]),
                    conflict_reason="similar",
                )
            finally:
                store.close()
            text_file = home / "merged.txt"
            text_file.write_text(
                "Merge target port 9090, verified", encoding="utf-8"
            )
            code, out, err = run_cli(
                home,
                "review",
                "--merge",
                str(observation["id"]),
                "--text-file",
                str(text_file),
                "--dry-run",
                "--json",
            )
            self.assertEqual(code, 0, err)
            self.assertTrue(json.loads(out)["dry_run"])
            (home / "local_memory.json").write_text(
                json.dumps({"proactive_evolution_enabled": False}),
                encoding="utf-8",
            )
            code, out, err = run_cli(
                home,
                "review",
                "--merge",
                str(observation["id"]),
                "--text-file",
                str(text_file),
                "--yes",
                "--json",
            )
            self.assertEqual(code, 0, err)
            payload = json.loads(out)
            self.assertTrue(payload["ok"], payload)
            self.assertFalse(payload["evolution_queued"])
            store = MemoryStore(home / "local_memory.db")
            try:
                self.assertEqual(evolve_jobs(store), [])
            finally:
                store.close()

    def test_restore_unsupersede_and_pure_supersede_do_not_enqueue(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = MemoryStore(Path(tmp) / "m.db")
            try:
                first = store.add_fact(
                    "Restore lifecycle fact", evolution_config={}
                )
                second = store.add_fact(
                    "Restore lifecycle fact replacement",
                    supersedes_id=int(first["id"]),
                    evolution_config={},
                )
                self.assertEqual(
                    evolve_fact_ids(store),
                    [int(first["id"]), int(second["id"])],
                )
                store.unsupersede_fact(int(second["id"]))
                self.assertEqual(len(evolve_jobs(store)), 2)

                unrelated = store.add_fact(
                    "Pure supersede unrelated fact", evolution_config={}
                )
                store.supersede_fact(
                    int(unrelated["id"]), int(second["id"])
                )
                self.assertEqual(len(evolve_jobs(store)), 3)

                trashed = store.add_fact(
                    "Restore lifecycle archived fact", evolution_config={}
                )
                store.forget_fact(int(trashed["id"]))
                restored = store.restore_fact(int(trashed["id"]))
                self.assertEqual(restored.get("status"), "restored")
                self.assertEqual(len(evolve_jobs(store)), 4)
            finally:
                store.close()

    def test_failed_evolve_job_observability(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = MemoryStore(Path(tmp) / "m.db")
            try:
                fact = store.add_fact("Failed job fact")
                job_id = store.enqueue_job(
                    "evolve_fact",
                    {"fact_id": int(fact["id"])},
                    max_attempts=1,
                )
                claimed = store.claim_job()
                self.assertEqual(int(claimed["id"]), int(job_id))
                store.fail_job(int(job_id), "simulated failure")
                evo = store.evolution_health()
                self.assertEqual(evo["jobs"]["failed"], 1)
                self.assertEqual(evo["jobs"]["done"], 0)
                self.assertIsNone(evo["latest_at"])
                self.assertIsNone(evo["latest_job_finished_at"])
                self.assertEqual(
                    store.job_health()["evolve_fact"]["failed"], 1
                )
                self.assertIn("done", store.job_health())
                self.assertEqual(store.schema_version(), 23)
            finally:
                store.close()


if __name__ == "__main__":
    unittest.main()
