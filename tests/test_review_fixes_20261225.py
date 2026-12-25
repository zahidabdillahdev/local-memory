"""Regression tests for the 2026-12-25 read-only review fixes."""

from __future__ import annotations

import argparse
import contextlib
import importlib.util
import io
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

from core.config import _coerce_config, _resolve_db_path
from core.doctor import collect_checks
from core.embeddings import EmbeddingIndex, HashEmbeddingProvider
from core.hardening import sqlite_readonly_uri
from core.maintenance import backup_if_due, inspect_backup
from core.sessions import SessionRecall
from core.store import MemoryStore


class SqliteReadonlyUriTests(unittest.TestCase):
    def test_helper_percent_encodes_special_characters(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-uri-") as tmp:
            path = Path(tmp) / "space #?% ü.db"
            uri = sqlite_readonly_uri(path)
            self.assertTrue(uri.startswith("file://"))
            self.assertTrue(uri.endswith("?mode=ro"))
            self.assertIn("%20", uri)
            self.assertIn("%23", uri)
            self.assertIn("%3F", uri)
            self.assertIn("%25", uri)
            self.assertIn("%C3%BC", uri)

    def test_backup_escapes_special_character_paths(self) -> None:
        names = (
            "plain.db",
            "hash#name.db",
            "query?x.db",
            "pct%20name.db",
            "space name.db",
            "non-ascii-é.db",
        )
        for index, name in enumerate(names):
            with self.subTest(name=name):
                with tempfile.TemporaryDirectory(prefix=f"lm-uri-{index}-") as tmp:
                    case_dir = Path(tmp)
                    db_path = case_dir / name
                    store = MemoryStore(db_path)
                    try:
                        store.add_fact("Path-safe fact", category="general")
                    finally:
                        store.close()
                    result = backup_if_due(db_path, case_dir / "backups")
                    self.assertEqual(result.get("status"), "created")
                    inspection = inspect_backup(
                        result["path"], allow_unverified=True
                    )
                    self.assertEqual(inspection.get("status"), "ok")
                    self.assertEqual(int(inspection.get("facts") or 0), 1)
                    allowed = {
                        name,
                        f"{name}-wal",
                        f"{name}-shm",
                        "backups",
                    }
                    self.assertEqual(
                        {entry.name for entry in case_dir.iterdir()} - allowed,
                        set(),
                    )

    def test_doctor_reads_special_character_path_without_creating_files(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-doctor-") as tmp:
            case_dir = Path(tmp)
            db_path = case_dir / "space #?% ü.db"
            store = MemoryStore(db_path)
            try:
                store.add_fact("Doctor-safe fact", category="general")
            finally:
                store.close()
            before = {entry.name for entry in case_dir.iterdir()}
            config = _coerce_config({})
            config["hermes_home"] = str(case_dir)
            report = collect_checks(
                case_dir,
                config,
                db_path=db_path,
                backup_dir=case_dir / "backups",
                cache_dir=case_dir / "hf",
                check_network=False,
            )
            after = {entry.name for entry in case_dir.iterdir()}
            self.assertEqual(
                after - before - {f"{db_path.name}-wal", f"{db_path.name}-shm"},
                set(),
            )
            schema_check = next(
                check for check in report.checks if check.id == "database:schema"
            )
            self.assertNotEqual(schema_check.status, "fail")
            self.assertEqual(
                [
                    check.id
                    for check in report.checks
                    if check.status == "fail"
                    and check.id.startswith("database:")
                ],
                [],
            )


def _load_provider_module():
    if "agent.memory_provider" not in sys.modules:
        agent = types.ModuleType("agent")
        memory_provider = types.ModuleType("agent.memory_provider")

        class MemoryProvider:
            pre_compress_checkpoint_api_version = 1

        class RecallStatus:
            def __init__(self, label: str, count: int) -> None:
                self.label = label
                self.count = count

        memory_provider.MemoryProvider = MemoryProvider
        memory_provider.RecallStatus = RecallStatus
        memory_provider.is_trivial_prompt = lambda text: not str(text or "").strip()
        sys.modules["agent"] = agent
        sys.modules["agent.memory_provider"] = memory_provider

    name = "local_memory_review_fixes_provider"
    if name in sys.modules:
        return sys.modules[name]
    path = Path(__file__).resolve().parents[1] / "__init__.py"
    spec = importlib.util.spec_from_file_location(
        name,
        path,
        submodule_search_locations=[str(path.parent)],
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _make_provider(store: MemoryStore, *, scope_id: str = ""):
    module = _load_provider_module()
    provider = object.__new__(module.LocalMemoryProvider)
    provider._store = store
    provider._peer_id = "local-user"
    provider._workspace_id = "hermes"
    provider._scope_id = scope_id
    provider._active_scope = scope_id
    provider._scope_auto_resolved = False
    provider._config = dict(module.DEFAULT_CONFIG)
    provider._session_id = "review-fix-test"
    provider._embedding_index = None
    provider._embedder = None
    provider._llm = None
    return provider


class ToolBooleanArgsTests(unittest.TestCase):
    def test_false_strings_do_not_hard_delete(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-bool-") as tmp:
            store = MemoryStore(Path(tmp) / "memory.db")
            provider = _make_provider(store)
            try:
                for raw in ("false", "0", "no", "False", " off "):
                    with self.subTest(raw=raw):
                        fact = store.add_fact(
                            f"Soft forget candidate {raw}", category="general"
                        )
                        payload = json.loads(
                            provider._tool_forget(
                                {"fact_id": int(fact["id"]), "hard": raw}
                            )
                        )
                        self.assertEqual(payload.get("status"), "forgotten")
                        self.assertIsNotNone(
                            store.get_fact_any_state(int(fact["id"]))
                        )
                        self.assertIsNone(store.get_fact(int(fact["id"])))
            finally:
                store.close()

    def test_true_strings_still_hard_delete(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-bool-") as tmp:
            store = MemoryStore(Path(tmp) / "memory.db")
            provider = _make_provider(store)
            try:
                for raw in ("true", "1", "yes"):
                    with self.subTest(raw=raw):
                        fact = store.add_fact(
                            f"Hard forget candidate {raw}", category="general"
                        )
                        payload = json.loads(
                            provider._tool_forget(
                                {"fact_id": int(fact["id"]), "hard": raw}
                            )
                        )
                        self.assertEqual(payload.get("status"), "hard_deleted")
                        self.assertIsNone(
                            store.get_fact_any_state(int(fact["id"]))
                        )
            finally:
                store.close()

    def test_scope_move_requires_consent_for_false_strings(self) -> None:
        scope = "git:demo-12345678"
        with tempfile.TemporaryDirectory(prefix="lm-bool-") as tmp:
            store = MemoryStore(Path(tmp) / "memory.db")
            provider = _make_provider(store, scope_id=scope)
            try:
                for raw in ("false", "0", "no"):
                    with self.subTest(raw=raw):
                        fact = store.add_fact(
                            f"Scoped update candidate {raw}",
                            category="project",
                            scope_id=scope,
                        )
                        payload = json.loads(
                            provider._tool_update(
                                {
                                    "fact_id": int(fact["id"]),
                                    "text": f"Updated scoped fact {raw}",
                                    "scope_id": "",
                                    "allow_scope_move": raw,
                                }
                            )
                        )
                        self.assertIs(payload.get("ok"), False)
                        self.assertEqual(
                            payload.get("error_code"),
                            "SCOPE_MOVE_REQUIRES_CONSENT",
                        )
                        self.assertIsNotNone(store.get_fact(int(fact["id"])))
            finally:
                store.close()

    def test_scope_move_true_string_allows_move(self) -> None:
        scope = "git:demo-12345678"
        with tempfile.TemporaryDirectory(prefix="lm-bool-") as tmp:
            store = MemoryStore(Path(tmp) / "memory.db")
            provider = _make_provider(store, scope_id=scope)
            try:
                fact = store.add_fact(
                    "Scoped update true candidate",
                    category="project",
                    scope_id=scope,
                )
                payload = json.loads(
                    provider._tool_update(
                        {
                            "fact_id": int(fact["id"]),
                            "text": "Updated scoped fact true",
                            "scope_id": "",
                            "allow_scope_move": "true",
                        }
                    )
                )
                self.assertIs(payload.get("ok"), True)
                new_fact = store.get_fact(int(payload["new_fact_id"]))
                self.assertEqual(new_fact.get("scope_id"), "")
            finally:
                store.close()

    def test_diagnostics_false_string_does_not_attach_signals(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-bool-") as tmp:
            store = MemoryStore(Path(tmp) / "memory.db")
            provider = _make_provider(store)
            try:
                store.add_fact("Boolean diagnostics candidate", category="general")
                payload = json.loads(
                    provider._tool_search(
                        {"query": "boolean diagnostics", "diagnostics": "false"}
                    )
                )
                self.assertEqual(payload.get("count"), 1)
                row = payload["results"][0]
                self.assertNotIn("signals", row)
                self.assertNotIn("evidence", row)
            finally:
                store.close()


class MissingVectorFallbackTests(unittest.TestCase):
    def _make_provider(self, base: Path):
        from core.preview import _provider_class

        config = _coerce_config(
            {
                "semantic_recall": True,
                "embedding_provider": "hash",
                "embedding_dimensions": 64,
                "auto_scope": False,
            }
        )
        db_path = _resolve_db_path(base, config)
        store = MemoryStore(db_path)
        try:
            store.add_fact(
                "Kopi strong preference for espresso",
                category="user_pref",
                peer_id="local-user",
            )
        finally:
            store.close()
        return _provider_class().for_preview(
            home=base, db_path=db_path, config=config, session_id=""
        )

    def test_prefetch_and_ask_fall_back_without_stored_vectors(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-prev-") as tmp:
            provider = self._make_provider(Path(tmp))
            try:
                provider._sessions.upsert_summary(
                    "s1",
                    "Kopi brewing notes for espresso",
                    title="Kopi session",
                    peer_id="local-user",
                    workspace_id="hermes",
                    scope_id="",
                )
                block = provider.prefetch("kopi espresso")
                self.assertIn("Kopi strong preference for espresso", block)
                self.assertIn("Kopi session", block)

                facts = provider._ask_retrieve("kopi espresso", 5)[0]
                self.assertTrue(
                    any(
                        "Kopi strong preference for espresso" in str(fact.get("text"))
                        for fact in facts
                    )
                )

                class FakeLlm:
                    model = "fake"

                    def complete(self, **kwargs):
                        return types.SimpleNamespace(
                            text="Jawaban [F1] tentang kopi espresso"
                        )

                provider._llm = FakeLlm()
                payload = json.loads(
                    provider._tool_ask({"question": "kopi espresso"})
                )
                self.assertIs(payload.get("ok"), True)
                self.assertGreaterEqual(int(payload.get("evidence_count") or 0), 1)
            finally:
                provider.shutdown()


class ConsolidationScopeTests(unittest.TestCase):
    def test_representation_is_saved_to_requested_scope(self) -> None:
        from core.consolidation import Consolidator

        project_scope = "git:demo-12345678"
        with tempfile.TemporaryDirectory(prefix="lm-consol-") as tmp:
            store = MemoryStore(Path(tmp) / "memory.db")
            try:
                store.add_fact(
                    "Global fact: user prefers concise answers",
                    category="user_pref",
                    peer_id="local-user",
                    workspace_id="hermes",
                    scope_id="",
                )
                store.add_fact(
                    "Project fact: project uses PostgreSQL",
                    category="project",
                    peer_id="local-user",
                    workspace_id="hermes",
                    scope_id=project_scope,
                )
                result = Consolidator(
                    store, config=_coerce_config({})
                ).run(
                    peer_id="local-user",
                    workspace_id="hermes",
                    scope_id="",
                    dry_run=False,
                )
                self.assertEqual(result.get("scope_id"), "")
                rows = store._conn.execute(
                    "SELECT scope_id, text FROM representations ORDER BY id"
                ).fetchall()
                self.assertEqual(len(rows), 1)
                self.assertEqual(rows[0]["scope_id"], "")
                self.assertIn("concise", rows[0]["text"])
                self.assertNotIn("PostgreSQL", rows[0]["text"])
                latest = store.latest_representation(
                    peer_id="local-user",
                    workspace_id="hermes",
                    scope_id="",
                )
                self.assertIsNotNone(latest)
            finally:
                store.close()


class SessionTurnVectorRankTests(unittest.TestCase):
    def test_turn_ranking_does_not_erase_session_vector_rank(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-turnrank-") as tmp:
            db_path = Path(tmp) / "memory.db"
            store = MemoryStore(db_path)
            recall = SessionRecall(db_path, store=store)
            try:
                recall.upsert_summary(
                    "s1",
                    "Kopi brewing notes and coffee ratios",
                    title="Kopi",
                    topics="kopi",
                )
                recall.upsert_summary(
                    "s2",
                    "PostgreSQL backup strategy",
                    title="PG",
                    topics="postgres",
                )

                class FakeTurnStore:
                    def search_turn_chunks(self, *args, **kwargs):
                        return [
                            {
                                "session_id": "s1",
                                "event_id": 1,
                                "chunk_index": 0,
                                "role": "user",
                                "content": "kopi",
                                "created_at": "2026-12-20T00:00:00+00:00",
                                "vector_score": 0.9,
                                "bm25_score": 0.5,
                                "lexical_anchor_score": 0.0,
                            }
                        ]

                recall._turn_store_obj = FakeTurnStore()
                trace: dict = {}
                rows = recall.search_summaries_hybrid(
                    "kopi",
                    vector_scores={"s1": 0.9, "s2": 0.8},
                    limit=2,
                    trace_out=trace,
                    turn_retrieval_enabled=True,
                )
                by_id = {row["session_id"]: row for row in rows}
                self.assertGreater(by_id["s2"]["rrf_score"], 0.0)
                candidates = {
                    item["session_id"]: item for item in trace["candidates"]
                }
                self.assertEqual(
                    candidates["s1"]["channels"]["vector_rank"], 1
                )
                self.assertEqual(
                    candidates["s2"]["channels"]["vector_rank"], 2
                )
            finally:
                recall.close()
                store.close()


class PreviewReadOnlyTests(unittest.TestCase):
    def test_preview_and_explain_do_not_update_recall_counters(self) -> None:
        from core.preview import _provider_class

        with tempfile.TemporaryDirectory(prefix="lm-prev-") as tmp:
            base = Path(tmp)
            config = _coerce_config(
                {
                    "semantic_recall": True,
                    "embedding_provider": "hash",
                    "embedding_dimensions": 64,
                    "auto_scope": False,
                }
            )
            db_path = _resolve_db_path(base, config)
            store = MemoryStore(db_path)
            embedder = HashEmbeddingProvider(64)
            index = EmbeddingIndex(db_path, embedder)
            try:
                fact = store.add_fact(
                    "Kopi strong preference for espresso",
                    category="user_pref",
                    peer_id="local-user",
                )
                index.upsert(
                    "fact",
                    int(fact["id"]),
                    embedder.embed_one(str(fact["text"])),
                )
            finally:
                index.close()
                store.close()

            provider = _provider_class().for_preview(
                home=base, db_path=db_path, config=config, session_id=""
            )
            try:
                payload = provider.preview_context("kopi espresso")
                self.assertIs(payload.get("empty"), False)
                self.assertIn(
                    "Kopi strong preference for espresso",
                    str(payload.get("block") or ""),
                )
                provider.explain_query("kopi espresso")
            finally:
                provider.shutdown()

            store = MemoryStore(db_path)
            try:
                after = store.get_fact(int(fact["id"]))
                self.assertEqual(int(after.get("recall_count") or 0), 0)
                self.assertIsNone(after.get("last_recalled_at"))
                rows = store.search_hybrid(
                    "kopi espresso",
                    vector_scores={str(fact["id"]): 0.99},
                    record_recall=False,
                )
                self.assertEqual(len(rows), 1)
                after_direct = store.get_fact(int(fact["id"]))
                self.assertEqual(int(after_direct.get("recall_count") or 0), 0)
                self.assertIsNone(after_direct.get("last_recalled_at"))
            finally:
                store.close()

    def test_cli_trace_does_not_update_recall_counters(self) -> None:
        import core.cli as cli

        with tempfile.TemporaryDirectory(prefix="lm-trace-") as tmp:
            base = Path(tmp)
            db_path = base / "local_memory.db"
            store = MemoryStore(db_path)
            try:
                fact = store.add_fact(
                    "Trace read-only fact about coffee",
                    category="general",
                    peer_id="local-user",
                )
            finally:
                store.close()

            with mock.patch.object(cli, "_home", return_value=base):
                parser = argparse.ArgumentParser()
                cli.register_cli(parser)
                args = parser.parse_args(["trace", "coffee", "--json"])
                with contextlib.redirect_stdout(io.StringIO()):
                    rc = args.func(args)
            self.assertEqual(rc, 0)

            store = MemoryStore(db_path)
            try:
                row = store.get_fact(int(fact["id"]))
                self.assertEqual(int(row.get("recall_count") or 0), 0)
                self.assertIsNone(row.get("last_recalled_at"))
            finally:
                store.close()


if __name__ == "__main__":
    unittest.main()
