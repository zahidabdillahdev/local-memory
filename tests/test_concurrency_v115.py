"""v1.15 concurrency, migration, and job-health regressions."""

from __future__ import annotations

import json
import os
import sqlite3
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_migrations import V1_SCHEMA

from core.config import _coerce_config
from core.jobs import JobWorker
from core.store import MemoryStore, SchemaVersionError

ROOT = Path(__file__).resolve().parents[1]
START_ENV = "LM_V115_START"


def _run_children(script: str, count: int, **env_extra: str) -> list[dict]:
    """Run identical child scripts behind a shared start barrier."""

    start = time.time() + 0.5
    env = os.environ.copy()
    env.update(env_extra)
    env[START_ENV] = f"{start:.6f}"
    env["LM_V115_ROOT"] = str(ROOT)
    processes = [
        subprocess.Popen(
            [sys.executable, "-c", script],
            cwd=str(ROOT),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        for _ in range(count)
    ]
    results: list[dict] = []
    for process in processes:
        stdout, stderr = process.communicate(timeout=60)
        if process.returncode != 0:
            raise AssertionError(
                f"child failed ({process.returncode}): {stderr.strip()}"
            )
        lines = [line for line in stdout.strip().splitlines() if line.strip()]
        results.append(json.loads(lines[-1]))
    return results


_PRELUDE = """
import json, os, sys, time
sys.path.insert(0, os.environ["LM_V115_ROOT"])
start = float(os.environ["LM_V115_START"])
while time.time() < start:
    time.sleep(0.001)
"""


class MigrationConcurrencyV115Tests(unittest.TestCase):
    def test_simultaneous_open_and_migration_has_no_duplicate_column(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-v115-migrate-") as tmp:
            db_path = Path(tmp) / "memory.db"
            conn = sqlite3.connect(db_path)
            conn.executescript(V1_SCHEMA)
            conn.execute(
                "INSERT INTO facts (category, text, valid_from, created_at, updated_at) "
                "VALUES ('general', 'preserved fact', '2026-01-01', "
                "'2026-01-01', '2026-01-01')"
            )
            conn.commit()
            conn.close()

            script = _PRELUDE + """
from core.sessions import SessionRecall
from core.store import MemoryStore
store = MemoryStore(os.environ["LM_V115_DB"])
sessions = SessionRecall(store.db_path, store=store)
sessions.close()
store.close()
print(json.dumps({"ok": True}))
"""
            results = _run_children(script, 4, LM_V115_DB=str(db_path))
            self.assertEqual(results, [{"ok": True}] * 4)

            store = MemoryStore(db_path)
            try:
                self.assertEqual(store.schema_version(), 21)
                self.assertEqual(
                    store._conn.execute("PRAGMA user_version").fetchone()[0], 21
                )
                facts = store.list_active_facts()
                self.assertEqual([row["text"] for row in facts], ["preserved fact"])
            finally:
                store.close()

    def test_current_schema_fast_path_skips_migration_ddl(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-v115-fast-") as tmp:
            db_path = Path(tmp) / "memory.db"
            MemoryStore(db_path).close()
            with mock.patch.object(
                MemoryStore,
                "_migrate",
                side_effect=AssertionError("migration ran on a current schema"),
            ):
                store = MemoryStore(db_path)
                store.close()

    def test_forward_version_is_refused_without_mutation(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-v115-future-") as tmp:
            db_path = Path(tmp) / "memory.db"
            store = MemoryStore(db_path)
            store.close()
            conn = sqlite3.connect(db_path)
            conn.execute("PRAGMA user_version=22")
            conn.execute(
                "UPDATE meta SET value='22' WHERE key='schema_version'"
            )
            conn.commit()
            conn.close()

            with self.assertRaisesRegex(SchemaVersionError, "newer"):
                MemoryStore(db_path)
            conn = sqlite3.connect(db_path)
            try:
                self.assertEqual(
                    conn.execute("PRAGMA user_version").fetchone()[0], 22
                )
            finally:
                conn.close()


class FactWriteConcurrencyV115Tests(unittest.TestCase):
    def test_concurrent_duplicate_add_has_one_winner(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-v115-add-") as tmp:
            db_path = Path(tmp) / "memory.db"
            MemoryStore(db_path).close()
            text = "Concurrent shared fact about SQLite WAL"
            script = _PRELUDE + """
from core.store import MemoryStore
store = MemoryStore(os.environ["LM_V115_DB"])
result = store.add_fact(os.environ["LM_V115_TEXT"], category="project")
store.close()
print(json.dumps({"status": result["status"], "id": result["id"]}))
"""
            results = _run_children(
                script, 4, LM_V115_DB=str(db_path), LM_V115_TEXT=text
            )
            created = [row for row in results if row["status"] == "created"]
            duplicates = [row for row in results if row["status"] == "duplicate"]
            self.assertEqual(len(created), 1)
            self.assertEqual(len(duplicates), 3)
            winner = created[0]["id"]
            self.assertEqual({row["id"] for row in results}, {winner})

            store = MemoryStore(db_path)
            try:
                active = store._conn.execute(
                    "SELECT COUNT(*) FROM facts WHERE text = ? AND valid_to IS NULL",
                    (text,),
                ).fetchone()[0]
                self.assertEqual(active, 1)
            finally:
                store.close()

    def test_concurrent_supersede_has_a_single_successor(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-v115-supersede-") as tmp:
            db_path = Path(tmp) / "memory.db"
            store = MemoryStore(db_path)
            old_id = store.add_fact(
                "Original concurrent preference", category="project"
            )["id"]
            store.close()

            script = _PRELUDE + """
from core.store import MemoryStore
store = MemoryStore(os.environ["LM_V115_DB"])
try:
    result = store.add_fact(
        os.environ["LM_V115_TEXT"],
        category="project",
        supersedes_id=int(os.environ["LM_V115_OLD"]),
    )
    print(json.dumps({"status": result["status"], "id": result["id"]}))
except Exception as exc:
    print(json.dumps({"error": type(exc).__name__, "message": str(exc)}))
finally:
    store.close()
"""
            env = {
                "LM_V115_DB": str(db_path),
                "LM_V115_OLD": str(old_id),
            }
            start = time.time() + 0.5
            env[START_ENV] = f"{start:.6f}"
            env["LM_V115_ROOT"] = str(ROOT)
            processes = [
                subprocess.Popen(
                    [sys.executable, "-c", script],
                    cwd=str(ROOT),
                    env={**os.environ, **env, "LM_V115_TEXT": f"Successor {i}"},
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                )
                for i in range(3)
            ]
            results = []
            for process in processes:
                stdout, stderr = process.communicate(timeout=60)
                if process.returncode != 0:
                    raise AssertionError(f"child failed: {stderr.strip()}")
                results.append(
                    json.loads(
                        [line for line in stdout.splitlines() if line.strip()][-1]
                    )
                )

            winners = [row for row in results if row.get("status") == "superseded"]
            self.assertEqual(len(winners), 1)
            for row in results:
                if row.get("status") != "superseded":
                    self.assertEqual(row.get("error"), "ValueError")
                    self.assertIn("retired", row.get("message", "").lower())

            store = MemoryStore(db_path)
            try:
                old = store._conn.execute(
                    "SELECT valid_to, superseded_by FROM facts WHERE id = ?",
                    (old_id,),
                ).fetchone()
                self.assertIsNotNone(old["valid_to"])
                self.assertEqual(int(old["superseded_by"]), winners[0]["id"])
                active = store._conn.execute(
                    "SELECT COUNT(*) FROM facts WHERE valid_to IS NULL"
                ).fetchone()[0]
                self.assertEqual(active, 1)
            finally:
                store.close()


class JobHealthV115Tests(unittest.TestCase):
    def test_exhausted_stale_job_is_dead_lettered(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-v115-jobs-") as tmp:
            store = MemoryStore(Path(tmp) / "memory.db")
            try:
                job_id = store.enqueue_job("noop", max_attempts=1)
                job = store.claim_job(lease_seconds=60)
                self.assertIsNotNone(job)
                with store._conn:
                    store._conn.execute(
                        "UPDATE jobs SET lease_until = ? WHERE id = ?",
                        ("2000-01-01T00:00:00+00:00", job_id),
                    )
                self.assertEqual(store.reclaim_stale_jobs(), 1)
                row = store.get_job(job_id)
                self.assertEqual(row["status"], "failed")
                self.assertIn("dead-letter", row["error"])
                self.assertIsNone(store.claim_job())
            finally:
                store.close()

    def test_heartbeat_is_clamped_below_lease(self) -> None:
        config = _coerce_config(
            {"job_lease_seconds": 10, "job_heartbeat_seconds": 600}
        )
        self.assertEqual(config["job_lease_seconds"], 10)
        self.assertEqual(config["job_heartbeat_seconds"], 3)
        self.assertLessEqual(
            config["job_heartbeat_seconds"], config["job_lease_seconds"] // 3
        )

        with tempfile.TemporaryDirectory(prefix="lm-v115-heartbeat-") as tmp:
            store = MemoryStore(Path(tmp) / "memory.db")
            try:
                worker = JobWorker(
                    store,
                    lease_seconds=10,
                    heartbeat_interval=600,
                )
                self.assertLessEqual(worker._heartbeat_interval, 10 / 3)
            finally:
                store.close()


if __name__ == "__main__":
    unittest.main()
