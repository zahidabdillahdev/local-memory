"""Regression tests for the third wave of review fixes."""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import sqlite3
import struct
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

from core.accel import optional_numpy
from core.config import DEFAULT_CONFIG, _coerce_config
from core.config_schema import CONFIG_SCHEMA
from core.preview import _provider_class
from core.sessions import SessionRecall
from core.store import MemoryStore
from core.summary import transcript_for_llm
from core.vector_search import build_vector_matrix


def _provider(store: MemoryStore, sessions: SessionRecall | None = None):
    module = _provider_class()
    provider = object.__new__(module)
    provider._store = store
    provider._sessions = sessions
    provider._home = store.db_path.parent
    provider._peer_id = "local-user"
    provider._workspace_id = "hermes"
    provider._scope_id = ""
    provider._active_scope = ""
    provider._scope_auto_resolved = False
    provider._config = dict(DEFAULT_CONFIG)
    provider._session_id = "wave3-test"
    provider._embedding_index = None
    provider._embedder = None
    provider._embedding_lock = threading.Lock()
    provider._embedding_failures = 0
    provider._embedding_circuit_open_until = 0.0
    provider._embedding_last_error = ""
    provider._last_recall_count = 0
    provider._llm = None
    provider._resolver = None
    return provider


def _run_cli(base: Path, argv: list[str]) -> tuple[int, str, str]:
    import core.cli as cli

    parser = argparse.ArgumentParser()
    cli.register_cli(parser)
    args = parser.parse_args(argv)
    stdout = io.StringIO()
    stderr = io.StringIO()
    with mock.patch.object(cli, "_home", return_value=base):
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            rc = args.func(args)
    return int(rc), stdout.getvalue(), stderr.getvalue()


class CliErrorHandlingTests(unittest.TestCase):
    def test_date_errors_return_clean_message_and_nonzero_code(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-cli-errors-") as tmp:
            base = Path(tmp)
            rc, out, err = _run_cli(
                base, ["trace", "hello", "--as-of", "not-a-date"]
            )
            self.assertEqual(rc, 2)
            self.assertEqual(out, "")
            self.assertIn(
                "local-memory trace: invalid ISO-8601 timestamp: 'not-a-date'",
                err,
            )
            self.assertNotIn("Traceback", err)

            rc, out, err = _run_cli(
                base, ["trace", "hello", "--as-of", "not-a-date", "--json"]
            )
            self.assertEqual(rc, 2)
            payload = json.loads(out)
            self.assertEqual(payload.get("ok"), False)
            self.assertEqual(payload.get("command"), "local-memory trace")
            self.assertIn("invalid ISO-8601 timestamp", payload.get("error", ""))

            rc, _out, err = _run_cli(base, ["quality", "--since", "garbage"])
            self.assertEqual(rc, 2)
            self.assertIn("local-memory quality:", err)
            self.assertIn("--since must be an ISO timestamp", err)
            self.assertNotIn("Traceback", err)

            rc, _out, err = _run_cli(base, ["improve", "--since", "garbage"])
            self.assertEqual(rc, 2)
            self.assertIn("local-memory improve:", err)
            self.assertIn("--since must be an ISO timestamp", err)
            self.assertNotIn("Traceback", err)

    def test_storage_error_returns_json_and_nonzero_code(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-cli-storage-") as tmp:
            base = Path(tmp)
            (base / "local_memory.json").write_text(
                json.dumps({"db_path": "bad.db", "auto_scope": False}),
                encoding="utf-8",
            )
            (base / "bad.db").mkdir()
            rc, out, err = _run_cli(base, ["list", "--json"])
            self.assertEqual(rc, 1)
            payload = json.loads(out)
            self.assertEqual(payload.get("ok"), False)
            self.assertEqual(payload.get("command"), "local-memory list")
            self.assertTrue(payload.get("error"))
            self.assertEqual(err, "")

    def test_schema_error_returns_clean_json_error(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-cli-schema-") as tmp:
            base = Path(tmp)
            db_path = base / "local_memory.db"
            conn = sqlite3.connect(db_path)
            try:
                conn.execute("PRAGMA user_version=99")
                conn.execute("CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT)")
                conn.execute(
                    "INSERT INTO meta (key, value) VALUES ('schema_version', '99')"
                )
                conn.commit()
            finally:
                conn.close()
            rc, out, err = _run_cli(base, ["list", "--json"])
            self.assertEqual(rc, 1)
            payload = json.loads(out)
            self.assertEqual(payload.get("ok"), False)
            self.assertEqual(payload.get("command"), "local-memory list")
            self.assertIn("newer than supported", payload.get("error", ""))
            self.assertNotIn("Traceback", err)


class ToolUntrustedNoticeTests(unittest.TestCase):
    def _setup(self, base: Path):
        db_path = base / "memory.db"
        store = MemoryStore(db_path)
        sessions = SessionRecall(db_path, store=store)
        fact = store.add_fact("Coffee stored fact", category="general")
        store.archive_turn(
            "s-coffee", "Coffee event content", "Noted.", turn_id="t1"
        )
        sessions.upsert_summary(
            "s-coffee",
            "Coffee session summary",
            title="Coffee session",
            topics="coffee",
        )
        observation = store.add_observation(
            "s-coffee", "Coffee pending observation"
        )
        return store, sessions, int(fact["id"]), int(observation["id"])

    def test_report_tools_include_untrusted_notice(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-notice-") as tmp:
            store, sessions, fact_id, observation_id = self._setup(Path(tmp))
            provider = _provider(store, sessions)
            try:
                payloads = {
                    "search": provider._tool_search({"query": "Coffee"}),
                    "list": provider._tool_list({}),
                    "search_events": provider._tool_search_events(
                        {"query": "Coffee"}
                    ),
                    "search_sessions": provider._tool_search_sessions(
                        {"query": "Coffee"}
                    ),
                    "observations": provider._tool_observations({}),
                    "pending": provider._tool_pending({}),
                    "health": provider._tool_health({}),
                    "review": provider._tool_review({}),
                    "profile": provider._tool_profile(),
                    "inspect_fact": provider._tool_inspect_fact(
                        {"fact_id": fact_id}
                    ),
                }
                for name, raw in payloads.items():
                    with self.subTest(tool=name):
                        payload = json.loads(raw)
                        self.assertIn("untrusted_notice", payload)
                        self.assertTrue(
                            str(payload["untrusted_notice"]).startswith(
                                "[Local Memory]"
                            )
                        )

                forgotten = json.loads(
                    provider._tool_forget({"fact_id": fact_id})
                )
                self.assertIn("untrusted_notice", forgotten)
                restored = json.loads(
                    provider._tool_restore({"fact_id": fact_id})
                )
                self.assertIn("untrusted_notice", restored)

                extra_fact = json.loads(
                    provider._tool_add({"text": "Second stored fact"})
                )
                self.assertIn("untrusted_notice", extra_fact)
                updated = json.loads(
                    provider._tool_update(
                        {
                            "fact_id": int(extra_fact["id"]),
                            "text": "Updated stored fact",
                        }
                    )
                )
                self.assertIn("untrusted_notice", updated)
                outcome = json.loads(
                    provider._tool_record_outcome(
                        {
                            "text": "Stored outcome fact",
                            "outcome_status": "success",
                        }
                    )
                )
                self.assertIn("untrusted_notice", outcome)
                explained = json.loads(
                    provider.handle_tool_call(
                        "local_memory_explain", {"query": "Coffee"}
                    )
                )
                self.assertIn("untrusted_notice", explained)
                stats = json.loads(provider._tool_stats())
                self.assertIn("untrusted_notice", stats)
                improved = json.loads(
                    provider._tool_improve({"dry_run": True})
                )
                self.assertIn("untrusted_notice", improved)
                consolidated = json.loads(
                    provider._tool_consolidate({"dry_run": True})
                )
                self.assertIn("untrusted_notice", consolidated)

                provider._resolver = __import__(
                    "core.extraction", fromlist=["ObservationResolver"]
                ).ObservationResolver(store)
                approved = json.loads(
                    provider._tool_approve({"id": observation_id})
                )
                self.assertIn("untrusted_notice", approved)
            finally:
                sessions.close()
                store.close()

    def test_tools_without_stored_text_do_not_add_notice(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-notice-") as tmp:
            store, sessions, fact_id, observation_id = self._setup(Path(tmp))
            provider = _provider(store, sessions)
            try:
                feedback = json.loads(
                    provider._tool_feedback(
                        {"fact_id": fact_id, "signal": "helpful"}
                    )
                )
                self.assertNotIn("untrusted_notice", feedback)
                rejected = json.loads(
                    provider._tool_reject({"id": observation_id})
                )
                self.assertNotIn("untrusted_notice", rejected)
                purged = json.loads(
                    provider._tool_purge_session({"session_id": "s-coffee"})
                )
                self.assertNotIn("untrusted_notice", purged)
            finally:
                sessions.close()
                store.close()


class OperatorToolDocsTests(unittest.TestCase):
    def test_operator_tool_lists_match_runtime(self) -> None:
        root = Path(__file__).resolve().parents[1]
        operator_tools = {
            "local_memory_explain",
            "local_memory_health",
            "local_memory_review",
            "local_memory_feedback",
            "local_memory_improve",
        }
        for name in ("README.md", "llms.txt"):
            text = (root / name).read_text(encoding="utf-8")
            for tool in operator_tools:
                with self.subTest(doc=name, tool=tool):
                    self.assertIn(tool, text)
        field = next(
            item
            for item in CONFIG_SCHEMA.fields
            if item.key == "expose_operator_tools"
        )
        for tool in operator_tools:
            self.assertIn(tool, field.description)

        module = _provider_class()
        provider = object.__new__(module)
        provider._config = dict(DEFAULT_CONFIG)
        default_names = {item["name"] for item in provider.get_tool_schemas()}
        self.assertEqual(len(default_names), 7)
        self.assertTrue(operator_tools.isdisjoint(default_names))
        provider._config["expose_operator_tools"] = True
        operator_names = {item["name"] for item in provider.get_tool_schemas()}
        self.assertEqual(len(operator_names), 12)
        self.assertTrue(operator_tools.issubset(operator_names))


class LatentFixesTests(unittest.TestCase):
    def test_explain_reports_embedding_fallback_without_vectors(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-explain-") as tmp:
            base = Path(tmp)
            db_path = base / "memory.db"
            store = MemoryStore(db_path)
            try:
                store.add_fact("Coffee explained fact", category="general")
            finally:
                store.close()
            provider = _provider_class().for_preview(
                home=base,
                db_path=db_path,
                config=_coerce_config(
                    {"semantic_recall": False, "auto_scope": False}
                ),
                session_id="",
            )
            try:
                payload = provider.explain_query("coffee")
                self.assertEqual(
                    payload["embedding"]["fallback"], "fts_only"
                )
            finally:
                provider.shutdown()

    def test_explain_reports_timeout_without_provider_failure(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-explain-") as tmp:
            base = Path(tmp)
            store = MemoryStore(base / "memory.db")
            try:
                store.add_fact("Coffee timeout fact", category="general")
                provider = _provider(store)
                provider._config = _coerce_config(
                    {
                        "semantic_recall": True,
                        "embedding_provider": "hash",
                        "embedding_dimensions": 64,
                        "auto_scope": False,
                    }
                )
                provider_module = sys.modules[provider.__class__.__module__]
                timeout_error = provider_module.EmbeddingTimeoutError

                class TimeoutEmbedder:
                    model = "timeout-test"

                    def is_available(self) -> bool:
                        return True

                    def embed_query(self, text, *, timeout=None):
                        raise timeout_error("deadline exceeded")

                    def embed_one(self, text, *, timeout=None):
                        raise timeout_error("deadline exceeded")

                class FakeIndex:
                    dimension_mismatch = False

                provider._embedder = TimeoutEmbedder()
                provider._embedding_index = FakeIndex()
                payload = provider.explain_query("coffee")
                self.assertEqual(
                    payload["embedding"]["fallback"], "fts_fallback_timeout"
                )
                self.assertEqual(provider._embedding_failures, 0)
                self.assertEqual(provider._embedding_last_error, "")
            finally:
                store.close()

    def test_build_vector_matrix_decodes_container_float32(self) -> None:
        if optional_numpy() is None:
            self.skipTest("numpy not installed")
        raw = struct.pack("<3f", 0.25, -0.5, 1.0)
        container = (
            struct.pack("<4sBBI", b"LMVQ", 1, 1, 3)
            + struct.pack("<3f", 0.25, -0.5, 1.0)
        )
        rows = [
            {"id": "raw", "vector": raw, "dim": 3},
            {"id": "container", "vector": container, "dim": 3},
        ]
        result = build_vector_matrix(
            rows,
            id_key="id",
            blob_key="vector",
            dim_key="dim",
            expected_dim=3,
            strict=True,
        )
        self.assertIsNotNone(result)
        ids, matrix = result
        self.assertEqual(ids, ["raw", "container"])
        for row in matrix:
            self.assertEqual(
                [round(float(value), 6) for value in row],
                [0.25, -0.5, 1.0],
            )

    def test_transcript_for_llm_does_not_duplicate_opening_messages(self) -> None:
        short = [
            {"role": "user", "content": "first"},
            {"role": "assistant", "content": "second"},
            {"role": "user", "content": "third"},
        ]
        rendered = transcript_for_llm(short)
        self.assertEqual(rendered.count("USER: first"), 1)
        self.assertEqual(rendered.count("ASSISTANT: second"), 1)
        self.assertEqual(rendered.count("USER: third"), 1)

        long_messages = [
            {
                "role": "user" if index % 2 == 0 else "assistant",
                "content": f"m{index}",
            }
            for index in range(30)
        ]
        lines = transcript_for_llm(long_messages).split("\n\n")
        self.assertEqual(len(lines), 26)
        self.assertTrue(lines[0].endswith("m0"))
        self.assertTrue(lines[1].endswith("m1"))
        self.assertTrue(lines[-1].endswith("m29"))
        self.assertFalse(any(line.endswith("m2") for line in lines))


if __name__ == "__main__":
    unittest.main()
