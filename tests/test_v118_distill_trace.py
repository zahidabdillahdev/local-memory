"""v1.18.0: schema v20, gated distillation, trace, quality, and TUI parity."""

from __future__ import annotations

import argparse
import contextlib
import importlib.util
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import core.cli as cli  # noqa: E402
from core.distill import Distiller, DistillOptions  # noqa: E402
from core.sessions import SessionRecall  # noqa: E402
from core.stages import StageReport, record_stage  # noqa: E402
from core.store import MemoryStore  # noqa: E402
from tui.data import smoke_test  # noqa: E402

try:
    from tui.app import MemoryTUIApp
    from tui.screens import TraceScreen

    TEXTUAL_AVAILABLE = True
except ImportError:
    TEXTUAL_AVAILABLE = False


class FakeLLM:
    def __init__(self, lessons: list[dict] | None = None) -> None:
        self.calls = 0
        self.lessons = lessons or []

    def complete(self, **kwargs):
        self.calls += 1
        return SimpleNamespace(
            text=json.dumps({"lessons": self.lessons})
        )


def run_cli(home: Path, *argv: str) -> tuple[int, str, str]:
    parser = argparse.ArgumentParser(prog="hermes")
    subs = parser.add_subparsers()
    local_memory = subs.add_parser("local-memory")
    cli.register_cli(local_memory)
    args = parser.parse_args(["local-memory", *argv])
    stdout, stderr = io.StringIO(), io.StringIO()
    with mock.patch.object(cli, "_home", return_value=home), contextlib.redirect_stdout(
        stdout
    ), contextlib.redirect_stderr(stderr):
        code = args.func(args)
    return code, stdout.getvalue(), stderr.getvalue()


class SchemaV20Tests(unittest.TestCase):
    def test_v19_to_v20_adds_tables_and_preserves_rows(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-v118-schema-") as tmp:
            db = Path(tmp) / "memory.db"
            store = MemoryStore(db)
            fact = store.add_fact("existing v19 fact", category="project")
            store.close()
            import sqlite3

            conn = sqlite3.connect(db)
            for table in (
                "pipeline_runs",
                "session_learnings",
                "session_learning_watermarks",
                "conflict_resolutions",
            ):
                conn.execute(f"DROP TABLE IF EXISTS {table}")
            conn.execute("DELETE FROM schema_migrations WHERE version = 20")
            conn.execute("PRAGMA user_version=19")
            conn.execute("UPDATE meta SET value='19' WHERE key='schema_version'")
            conn.commit()
            conn.close()

            reopened = MemoryStore(db)
            try:
                self.assertEqual(reopened.schema_version(), 23)
                for table in (
                    "pipeline_runs",
                    "session_learnings",
                    "session_learning_watermarks",
                    "conflict_resolutions",
                ):
                    self.assertTrue(reopened._table_exists(table), table)
                self.assertIsNotNone(reopened.get_fact(int(fact["id"])))
                migrations = {
                    int(row["version"])
                    for row in reopened._conn.execute(
                        "SELECT version FROM schema_migrations"
                    )
                }
                self.assertIn(19, migrations)
                self.assertIn(20, migrations)
            finally:
                reopened.close()

    def test_v18_chain_reaches_v20(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-v118-chain-") as tmp:
            db = Path(tmp) / "memory.db"
            store = MemoryStore(db)
            fact = store.add_fact("chain fact")
            store.close()
            import sqlite3

            conn = sqlite3.connect(db)
            conn.execute("PRAGMA foreign_keys=OFF")
            conn.execute("DROP INDEX IF EXISTS idx_fact_links_active_unique")
            conn.execute("DROP TABLE fact_links")
            conn.execute(
                "CREATE TABLE fact_links (id INTEGER PRIMARY KEY, "
                "source_fact_id INTEGER NOT NULL, target_fact_id INTEGER NOT NULL, "
                "relation TEXT NOT NULL, weight REAL DEFAULT 0.5, "
                "confidence REAL DEFAULT 0.5, origin TEXT DEFAULT 'manual', "
                "peer_id TEXT, workspace_id TEXT, scope_id TEXT, valid_from TEXT, "
                "valid_to TEXT, recorded_at TEXT, superseded_at TEXT, "
                "created_at TEXT, updated_at TEXT, last_reinforced_at TEXT, "
                "reinforcement_count INTEGER DEFAULT 0, reason TEXT, "
                "UNIQUE(source_fact_id, target_fact_id, relation))"
            )
            conn.execute("DELETE FROM schema_migrations WHERE version IN (19, 20)")
            conn.execute("PRAGMA user_version=18")
            conn.execute("UPDATE meta SET value='18' WHERE key='schema_version'")
            conn.commit()
            conn.close()
            reopened = MemoryStore(db)
            try:
                self.assertEqual(reopened.schema_version(), 23)
                self.assertIsNotNone(reopened.get_fact(int(fact["id"])))
                self.assertIn(
                    "idx_fact_links_active_unique",
                    {
                        row["name"]
                        for row in reopened._conn.execute(
                            "SELECT name FROM sqlite_master WHERE type='index' "
                            "AND tbl_name='fact_links'"
                        )
                    },
                )
            finally:
                reopened.close()


class DistillationTests(unittest.TestCase):
    def _session(self, store: MemoryStore, sessions: SessionRecall, sid: str, text: str) -> None:
        store.archive_events(
            sid,
            [{"role": "user", "content": text}],
        )
        sessions.upsert_summary(
            sid,
            text,
            title="Preferences",
            scope_id="",
        )

    def test_gated_candidate_idempotence_and_auto_accept(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-v118-distill-") as tmp:
            store = MemoryStore(Path(tmp) / "memory.db")
            sessions = SessionRecall(store.db_path, store=store)
            try:
                self._session(
                    store,
                    sessions,
                    "s1",
                    "I prefer dark mode and always want concise answers.",
                )
                llm = FakeLLM(
                    [
                        {
                            "text": "User prefers dark mode and concise answers.",
                            "evidence": "user said so",
                            "turn_ids": [1],
                            "confidence": 0.92,
                        }
                    ]
                )
                distiller = Distiller(store, sessions, llm=llm)
                first = distiller.run(DistillOptions(session_id="s1", budget=5))
                self.assertEqual(first["overall"]["status"], "completed")
                self.assertEqual(first["overall"]["llm_calls"], 1)
                candidates = store.list_session_learnings(status="candidate")
                self.assertEqual(len(candidates), 1)
                self.assertEqual(candidates[0]["turn_ids"], [1])
                self.assertEqual(candidates[0]["source_event_id"], 1)

                second = distiller.run(DistillOptions(session_id="s1", budget=5))
                self.assertEqual(second["overall"]["status"], "already_completed")
                self.assertEqual(second["runs"][0]["status"], "already_completed")
                self.assertEqual(llm.calls, 1)

                store.reject_session_learning(
                    int(candidates[0]["id"]), resolution_reason="not durable"
                )
                third = distiller.run(DistillOptions(session_id="s1", budget=5))
                self.assertEqual(third["runs"][0]["status"], "already_completed")
                self.assertEqual(
                    store.list_session_learnings(status="candidate"), []
                )
                self.assertEqual(
                    len(store.list_session_learnings(status="rejected")), 1
                )

                self._session(
                    store,
                    sessions,
                    "s2",
                    "From now on always use PostgreSQL for this project.",
                )
                auto_llm = FakeLLM(
                    [
                        {
                            "text": "Project uses PostgreSQL.",
                            "evidence": "explicit project rule",
                            "turn_ids": [2],
                            "confidence": 0.9,
                        }
                    ]
                )
                auto = Distiller(store, sessions, llm=auto_llm).run(
                    DistillOptions(session_id="s2", budget=5, auto_accept=True)
                )
                durable = store.list_session_learnings(status="durable")
                self.assertEqual(len(durable), 1)
                staged = store.add_session_learning(
                    session_id="s3",
                    text="Always stage this",
                    content_hash="stage",
                    watermark="stage",
                    status="session_only",
                )
                promoted = store.promote_session_learning(
                    int(staged["id"]), resolved_by="tester"
                )
                self.assertEqual(promoted["status"], "durable")
                self.assertEqual(
                    promoted["learning"]["status"], "durable"
                )
                self.assertIsNotNone(store.get_fact(int(durable[0]["fact_id"])))
                self.assertEqual(auto["overall"]["status"], "completed")
            finally:
                sessions.close()
                store.close()

    def test_dry_run_and_stage_report_persistence(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-v118-stage-") as tmp:
            store = MemoryStore(Path(tmp) / "memory.db")
            sessions = SessionRecall(store.db_path, store=store)
            try:
                self._session(store, sessions, "s1", "Always use uv for Python.")
                result = Distiller(store, sessions).run(
                    DistillOptions(session_id="s1", dry_run=True)
                )
                self.assertEqual(result["overall"]["status"], "dry_run")
                self.assertEqual(
                    store.list_session_learnings(status="candidate"), []
                )
                runs = store.recent_pipeline_runs(limit=5, kind="improve")
                self.assertTrue(runs)
                self.assertEqual(runs[0]["status"], "dry_run")
                report = StageReport(
                    kind="consolidate",
                    stage="consolidate",
                    status="completed",
                    items_in=2,
                    items_out=1,
                    llm_calls=0,
                    duration_ms=3.0,
                    watermark="w1",
                )
                record_stage(store, report)
                self.assertTrue(store.pipeline_summary()["by_kind"])
            finally:
                sessions.close()
                store.close()


class StageAndConflictTests(unittest.TestCase):
    def test_consolidate_and_dream_write_stage_reports(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-v118-runs-") as tmp:
            home = Path(tmp)
            store = MemoryStore(home / "local_memory.db")
            store.add_fact("PostgreSQL migration uses alembic", category="project")
            store.add_fact("PostgreSQL migration uses alembic notes", category="project")
            store.close()
            code, _, err = run_cli(home, "consolidate", "--dry-run")
            self.assertEqual(code, 0, err)
            code, _, err = run_cli(home, "dream", "--apply", "--scope", "")
            self.assertEqual(code, 0, err)
            reopened = MemoryStore(home / "local_memory.db")
            try:
                summary = reopened.pipeline_summary(limit=10)["by_kind"]
                self.assertIn("consolidate", summary)
                self.assertIn("dream", summary)
                self.assertEqual(summary["consolidate"]["last_status"], "dry_run")
                self.assertEqual(summary["dream"]["last_status"], "completed")
            finally:
                reopened.close()

    def test_conflict_resolution_metadata_and_temporal_labels(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-v118-conflict-") as tmp:
            store = MemoryStore(Path(tmp) / "memory.db")
            try:
                old = store.add_fact("Deploy target is staging", category="project")
                new = store.add_fact("Deploy target is production", category="project")
                observation = store.add_observation(
                    "s1",
                    "Deploy target is production",
                    type="project",
                    confidence=0.9,
                    conflicts_with=int(old["id"]),
                    conflict_reason="deployment target changed",
                )
                result = store.resolve_observation(
                    int(observation["id"]),
                    "accepted",
                    resolved_fact_id=int(new["id"]),
                    resolved_by="tester",
                    resolution_reason="production confirmed",
                )
                self.assertEqual(result["resolved_by"], "tester")
                lineage = store.fact_lineage(int(new["id"]))
                self.assertTrue(lineage["conflicts"])
                self.assertEqual(
                    lineage["conflicts"][0]["resolution_reason"],
                    "production confirmed",
                )
                block, _ = __import__("core.recall", fromlist=["build_prefetch_block"]).build_prefetch_block(
                    [
                        {
                            "id": old["id"],
                            "text": "Deploy target is staging",
                            "category": "project",
                            "created_at": "2026-01-01T00:00:00+00:00",
                            "valid_to": "2026-02-01T00:00:00+00:00",
                            "trust": 0.8,
                            "importance": 0.5,
                            "trust_tier": "agent_extracted",
                        }
                    ],
                    [],
                    budget=2000,
                )
                self.assertIn("[superseded; valid_to 2026-02-01]", block)
            finally:
                store.close()

    def test_operator_tools_stay_opt_in(self) -> None:
        spec = importlib.util.spec_from_file_location(
            "lm_v118_provider",
            ROOT / "__init__.py",
            submodule_search_locations=[str(ROOT)],
        )
        module = importlib.util.module_from_spec(spec)
        sys.modules["lm_v118_provider"] = module
        assert spec.loader is not None
        spec.loader.exec_module(module)
        provider = object.__new__(module.LocalMemoryProvider)
        provider._config = {}
        names = {schema["name"] for schema in provider.get_tool_schemas()}
        self.assertEqual(len(names), 7)
        provider._config = {"expose_operator_tools": True}
        names = {schema["name"] for schema in provider.get_tool_schemas()}
        self.assertIn("local_memory_explain", names)
        self.assertIn("local_memory_improve", names)
        self.assertIn("local_memory_feedback", names)
        self.assertIn("local_memory_health", names)
        self.assertIn("local_memory_review", names)
        self.assertEqual(len(names), 12)


class TraceAndQualityTests(unittest.TestCase):
    def test_trace_cli_and_quality_cli(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-v118-trace-") as tmp:
            home = Path(tmp)
            store = MemoryStore(home / "local_memory.db")
            store.add_fact("User prefers dark mode", category="user_pref")
            store.record_recall_metric(
                "prefetch",
                "dark mode",
                latency_ms=12.0,
                candidates=2,
                gate_dropped=1,
                injected=1,
                mode="lexical",
            )
            store.add_session_learning(
                session_id="s1",
                text="Candidate lesson",
                content_hash="x",
                watermark="w",
            )
            store.close()

            code, out, err = run_cli(home, "trace", "dark mode", "--json")
            self.assertEqual(code, 0, err)
            data = json.loads(out)
            self.assertIn("fusion", data)
            self.assertIn("packing", data)
            self.assertIn("embedding", data)
            self.assertGreater(data["gates"]["fact_candidate_count"], 0)
            self.assertTrue(data["fusion"]["facts"])
            self.assertIn("reason", data["fusion"]["facts"][0])

            code, out, err = run_cli(home, "quality", "--since", "7d", "--json")
            self.assertEqual(code, 0, err)
            quality = json.loads(out)
            self.assertEqual(quality["total_recalls"], 1)
            self.assertEqual(quality["pending_session_learnings"], 1)
            self.assertIn("latency_ms_p95", quality)

    def test_resolve_cli_promotes_lesson(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-v118-resolve-") as tmp:
            home = Path(tmp)
            store = MemoryStore(home / "local_memory.db")
            store.add_session_learning(
                session_id="s1",
                text="Always keep backups",
                content_hash="y",
                watermark="w2",
            )
            store.close()
            code, out, err = run_cli(
                home,
                "resolve",
                "1",
                "--kind",
                "lesson",
                "--decision",
                "approve",
                "--json",
            )
            self.assertEqual(code, 0, err)
            data = json.loads(out)
            self.assertEqual(data["status"], "durable")


    def test_trace_in_fts_only_mode_passes_lexical_facts(self) -> None:
        """Zero-download mode has no vector channel; trace must not drop facts.

        Regression for v1.0.1: ``trace`` applied the hybrid semantic floor with
        no vectors available, reporting ``facts=0/N`` even though prefetch's
        lexical recall returns facts in the same setup.
        """

        with tempfile.TemporaryDirectory(prefix="lm-v101-trace-") as tmp:
            home = Path(tmp)
            store = MemoryStore(home / "local_memory.db")
            store.add_fact(
                "Deploy rollback uses blue-green with a verified drill",
                category="project",
            )
            store.add_fact("PostgreSQL is the primary datastore", category="project")
            store.close()

            code, out, err = run_cli(
                home, "trace", "deploy rollback", "--all-scopes", "--json"
            )
            self.assertEqual(code, 0, err)
            data = json.loads(out)
            self.assertEqual(data["embedding"]["status"], "fts_only")
            self.assertGreaterEqual(data["gates"]["fact_candidate_count"], 1)
            self.assertGreaterEqual(data["gates"]["fact_passed"], 1)
            self.assertEqual(data["gates"]["fact_gate_dropped"], 0)
            self.assertTrue(data["fusion"]["selected_fact_ids"])
            self.assertGreater(data["packing"]["recalled"], 0)


class TUIParityTests(unittest.TestCase):
    def test_headless_smoke_covers_lessons_trace_and_scopes(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-v118-tui-") as tmp:
            result = smoke_test(Path(tmp) / "memory.db")
            self.assertEqual(result["status"], "ok")
            self.assertTrue(result["lesson_reviewed"])
            self.assertGreaterEqual(result["trace_facts"], 1)
            self.assertIn("improve_status", result)

    @unittest.skipUnless(TEXTUAL_AVAILABLE, "textual is not installed")
    def test_trace_modal_opens(self) -> None:
        import asyncio

        with tempfile.TemporaryDirectory(prefix="lm-v118-tui-modal-") as tmp:
            app = MemoryTUIApp(
                Path(tmp) / "memory.db",
                home=tmp,
                config_path=Path(tmp) / "local_memory.json",
            )

            async def exercise() -> None:
                async with app.run_test(size=(100, 32)) as pilot:
                    await pilot.pause()
                    app.model.query = "dark mode"
                    app.action_trace_inspector()
                    await pilot.pause()
                    self.assertIsInstance(app.screen, TraceScreen)

            try:
                asyncio.run(exercise())
            finally:
                app.model.close()


if __name__ == "__main__":
    unittest.main()
