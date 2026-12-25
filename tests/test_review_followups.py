"""Regression tests for the second wave of review fixes."""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from core.config import _coerce_config, _load_config
from core.doctor import collect_checks
from core.embeddings import (
    EmbeddingConfig,
    EmbeddingIndex,
    HashEmbeddingProvider,
    _redact_error_text,
    _safe_url,
    build_embedder,
)
from core.sessions import SessionRecall
from core.store import MemoryStore
from core.temporal import classify_temporal_intent, parse_temporal_window
from tui.cli import build_parser as build_tui_parser
from tui.cli import resolve_runtime
from tui.data import MemoryTUI, TUIStartupError


def _write_config(base: Path, payload: dict) -> None:
    (base / "local_memory.json").write_text(
        json.dumps(payload), encoding="utf-8"
    )


def _run_cli(base: Path, argv: list[str]) -> tuple[int, str]:
    import core.cli as cli

    parser = argparse.ArgumentParser()
    cli.register_cli(parser)
    args = parser.parse_args(argv)
    output = io.StringIO()
    with mock.patch.object(cli, "_home", return_value=base):
        with contextlib.redirect_stdout(output):
            rc = args.func(args)
    return int(rc), output.getvalue()


class PeerConfigCliTuiTests(unittest.TestCase):
    def _setup_store(self, base: Path) -> dict[str, int]:
        _write_config(base, {"peer_id": "custom-peer", "auto_scope": False})
        db_path = base / "local_memory.db"
        store = MemoryStore(db_path)
        try:
            custom = store.add_fact(
                "Custom peer coffee fact",
                category="general",
                peer_id="custom-peer",
                scope_id="",
            )
            other = store.add_fact(
                "Other peer coffee fact",
                category="general",
                peer_id="other-peer",
                scope_id="",
            )
            local = store.add_fact(
                "Local peer coffee fact",
                category="general",
                peer_id="local-user",
                scope_id="",
            )
            return {
                "custom": int(custom["id"]),
                "other": int(other["id"]),
                "local": int(local["id"]),
            }
        finally:
            store.close()

    def test_search_list_and_pin_use_configured_peer(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-peer-cli-") as tmp:
            base = Path(tmp)
            ids = self._setup_store(base)
            rc, output = _run_cli(base, ["search", "coffee", "--json"])
            self.assertEqual(rc, 0)
            search_payload = json.loads(output)
            self.assertEqual(search_payload.get("count"), 1)
            self.assertEqual(
                [row["text"] for row in search_payload["results"]],
                ["Custom peer coffee fact"],
            )

            rc, output = _run_cli(
                base, ["search", "coffee", "--peer", "local-user", "--json"]
            )
            self.assertEqual(rc, 0)
            self.assertEqual(
                [row["text"] for row in json.loads(output)["results"]],
                ["Local peer coffee fact"],
            )

            rc, output = _run_cli(base, ["search", "coffee", "--peer", "other-peer", "--json"])
            self.assertEqual(rc, 0)
            self.assertEqual(json.loads(output).get("count"), 1)

            rc, output = _run_cli(base, ["list", "--json"])
            self.assertEqual(rc, 0)
            list_payload = json.loads(output)
            self.assertEqual(
                [row["text"] for row in list_payload["facts"]],
                ["Custom peer coffee fact"],
            )

            rc, output = _run_cli(base, ["pin", str(ids["other"])])
            self.assertEqual(rc, 1)
            pin_payload = json.loads(output)
            self.assertEqual(pin_payload.get("status"), "not_found")

    def test_forget_and_restore_are_peer_constrained(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-peer-cli-") as tmp:
            base = Path(tmp)
            ids = self._setup_store(base)

            rc, output = _run_cli(base, ["forget", str(ids["other"])])
            self.assertEqual(rc, 0)
            self.assertEqual(json.loads(output).get("status"), "not_found")

            rc, output = _run_cli(
                base, ["forget", str(ids["other"]), "--peer", "other-peer"]
            )
            self.assertEqual(rc, 0)
            self.assertEqual(json.loads(output).get("status"), "forgotten")

            rc, output = _run_cli(base, ["restore", str(ids["other"])])
            self.assertEqual(rc, 0)
            self.assertEqual(json.loads(output).get("status"), "not_found")

            rc, output = _run_cli(
                base, ["restore", str(ids["other"]), "--peer", "other-peer"]
            )
            self.assertEqual(rc, 0)
            self.assertEqual(json.loads(output).get("status"), "restored")

            rc, output = _run_cli(
                base, ["forget", str(ids["custom"]), "--peer", "other-peer"]
            )
            self.assertEqual(rc, 0)
            self.assertEqual(json.loads(output).get("status"), "not_found")

    def test_tui_runtime_and_model_use_configured_peer(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-peer-tui-") as tmp:
            base = Path(tmp)
            self._setup_store(base)
            db_path = base / "local_memory.db"

            args = build_tui_parser().parse_args(["--home", str(base)])
            runtime = resolve_runtime(args)
            self.assertEqual(runtime.get("peer"), "custom-peer")

            model = MemoryTUI(db_path, home=base, load_review=False)
            try:
                model.load(load_review=False)
                self.assertEqual(model.peer_id, "custom-peer")
                self.assertEqual(
                    [row["text"] for row in model.fact_rows],
                    ["Custom peer coffee fact"],
                )
            finally:
                model.close()

            other_model = MemoryTUI(
                db_path,
                home=base,
                peer_id="other-peer",
                load_review=False,
            )
            try:
                other_model.load(load_review=False)
                self.assertEqual(other_model.peer_id, "other-peer")
                self.assertEqual(
                    [row["text"] for row in other_model.fact_rows],
                    ["Other peer coffee fact"],
                )
            finally:
                other_model.close()


class ScopeStatsPeerTests(unittest.TestCase):
    def test_scope_stats_filters_every_count_by_peer(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-scope-stats-") as tmp:
            db_path = Path(tmp) / "memory.db"
            store = MemoryStore(db_path)
            recall = SessionRecall(db_path, store=store)
            try:
                for peer, scope in (
                    ("peer-a", "git:alpha-12345678"),
                    ("peer-b", "git:beta-12345678"),
                ):
                    store.add_fact(
                        f"{peer} fact",
                        peer_id=peer,
                        workspace_id="hermes",
                        scope_id=scope,
                    )
                    store.archive_turn(
                        f"{peer}-session",
                        f"{peer} turn",
                        "Noted.",
                        peer_id=peer,
                        workspace_id="hermes",
                        scope_id=scope,
                    )
                    store.add_observation(
                        f"{peer}-session",
                        f"{peer} observation",
                        peer_id=peer,
                        workspace_id="hermes",
                        scope_id=scope,
                    )
                    store.add_session_learning(
                        session_id=f"{peer}-session",
                        text=f"{peer} lesson",
                        content_hash=f"{peer}-hash",
                        watermark="1",
                        peer_id=peer,
                        workspace_id="hermes",
                        scope_id=scope,
                    )
                    recall.upsert_summary(
                        f"{peer}-session",
                        f"{peer} summary",
                        title=peer,
                        peer_id=peer,
                        workspace_id="hermes",
                        scope_id=scope,
                    )
                rows = {
                    row["scope_id"]: row
                    for row in store.scope_stats(peer_id="peer-a")
                }
                self.assertNotIn("git:beta-12345678", rows)
                alpha = rows["git:alpha-12345678"]
                self.assertEqual(alpha["facts_total"], 1)
                self.assertEqual(alpha["events"], 2)
                self.assertEqual(alpha["sessions"], 1)
                self.assertEqual(alpha["pending_observations"], 1)
                self.assertEqual(alpha["pending_learnings"], 1)
            finally:
                recall.close()
                store.close()


class ExportFutureValidToTests(unittest.TestCase):
    def test_default_export_includes_active_future_valid_to(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-export-valid-") as tmp:
            store = MemoryStore(Path(tmp) / "memory.db")
            try:
                permanent = store.add_fact("Permanent fact", category="general")
                future = store.add_fact(
                    "Future expiring fact",
                    category="project",
                    valid_to="2030-01-01T00:00:00+00:00",
                )
                expired = store.add_fact(
                    "Expired fact",
                    category="project",
                    valid_to="2020-01-01T00:00:00+00:00",
                )
                self.assertEqual(
                    [row["id"] for row in store.list_active_facts()],
                    [int(permanent["id"]), int(future["id"])],
                )
                bundle = store.export_bundle()
                self.assertEqual(
                    [row["id"] for row in bundle["facts"]],
                    [int(permanent["id"]), int(future["id"])],
                )
                self.assertEqual(store.export_counts()["facts"], 2)
                full = store.export_bundle(include_deleted=True)
                self.assertEqual(
                    [row["id"] for row in full["facts"]],
                    [
                        int(permanent["id"]),
                        int(future["id"]),
                        int(expired["id"]),
                    ],
                )
            finally:
                store.close()


class SafeUrlTests(unittest.TestCase):
    def test_safe_url_returns_placeholder_for_invalid_port(self) -> None:
        self.assertEqual(
            _safe_url("http://localhost:abc/v1"), "<invalid-url>"
        )
        self.assertEqual(
            _safe_url("https://user:pass@example.com:99999/v1"),
            "<invalid-url>",
        )
        self.assertEqual(
            _safe_url("https://user:pass@example.com:8443/v1?x=1#y"),
            "https://example.com:8443/v1",
        )
        self.assertEqual(
            _safe_url("http://[::1]:8000/v1"), "http://[::1]:8000/v1"
        )
        self.assertEqual(
            _redact_error_text("failed http://localhost:abc/v1"),
            "failed <invalid-url>",
        )

    def test_provider_build_and_doctor_report_invalid_url(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-bad-url-") as tmp:
            base = Path(tmp)
            config = _coerce_config(
                {
                    "semantic_recall": True,
                    "embedding_provider": "openai_compatible",
                    "embedding_base_url": "http://localhost:abc/v1",
                    "embedding_model": "text-embedding-3-small",
                    "embedding_api_key_env": "OPENAI_API_KEY",
                }
            )
            self.assertIsNone(build_embedder(config))
            report = collect_checks(
                base,
                config,
                db_path=base / "local_memory.db",
                backup_dir=base / "backups",
                cache_dir=base / "hf",
                check_network=False,
            )
            check = next(
                item for item in report.checks if item.id == "embedding:config"
            )
            self.assertEqual(check.status, "fail")
            self.assertEqual(
                check.message, "embedding_base_url is not a valid URL"
            )
            self.assertEqual(check.details.get("url"), "<invalid-url>")
            self.assertIs(check.details.get("url_valid"), False)


class TemporalOverflowTests(unittest.TestCase):
    def test_extreme_relative_dates_return_no_window(self) -> None:
        for value in (
            "999999999 days ago",
            "999999999999999999999 days ago",
            "1000000 years ago",
            "999999999 weeks ago",
        ):
            with self.subTest(value=value):
                self.assertIsNone(parse_temporal_window(value))
        intent = classify_temporal_intent("999999999 days ago")
        self.assertEqual(intent.kind, "general")
        self.assertFalse(intent.historical)
        self.assertIsNone(intent.window)


class ConfigOverflowTests(unittest.TestCase):
    def test_extreme_numeric_values_fall_back_to_defaults(self) -> None:
        for value in ("1e999", "inf", 10**400):
            with self.subTest(value=repr(value)[:20]):
                config = _coerce_config(
                    {
                        "prefetch_limit": value,
                        "prefetch_relative_floor": value,
                        "embedding_timeout": value,
                    }
                )
                self.assertEqual(config["prefetch_limit"], 5)
                self.assertEqual(config["prefetch_relative_floor"], 0.6)
                self.assertEqual(config["embedding_timeout"], 20.0)

        with tempfile.TemporaryDirectory(prefix="lm-cfg-overflow-") as tmp:
            base = Path(tmp)
            _write_config(
                base,
                {
                    "prefetch_limit": "1e999",
                    "prefetch_relative_floor": "inf",
                    "embedding_timeout": 10**400,
                },
            )
            loaded = _load_config(base)
            self.assertEqual(loaded["prefetch_limit"], 5)
            self.assertEqual(loaded["prefetch_relative_floor"], 0.6)
            self.assertEqual(loaded["embedding_timeout"], 20.0)

        parsed = EmbeddingConfig.from_config(
            {
                "embedding_max_seq_length": "1e999",
                "embedding_local_batch_size": 10**400,
            }
        )
        self.assertEqual(parsed.local_max_seq_length, 1024)
        self.assertEqual(parsed.local_batch_size, 8)

        text_config = _coerce_config(
            {
                "peer_id": "nan",
                "db_path": "inf",
                "embedding_query_prefix": "Infinity",
            }
        )
        self.assertEqual(text_config["peer_id"], "nan")
        self.assertEqual(text_config["db_path"], "inf")
        self.assertEqual(
            text_config["embedding_query_prefix"], "Infinity"
        )


class CandidateIdsFailClosedTests(unittest.TestCase):
    def test_empty_candidate_ids_returns_empty(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-candidate-ids-") as tmp:
            db_path = Path(tmp) / "memory.db"
            store = MemoryStore(db_path)
            embedder = HashEmbeddingProvider(32)
            index = EmbeddingIndex(db_path, embedder)
            try:
                fact = store.add_fact("Alpha fact", category="general")
                vector = embedder.embed_one("Alpha fact")
                index.upsert("fact", int(fact["id"]), vector)
                self.assertIn(
                    str(fact["id"]), index.scores(vector, "fact")
                )
                self.assertIn(
                    str(fact["id"]),
                    index.scores(
                        vector, "fact", candidate_ids=[int(fact["id"])]
                    ),
                )
                self.assertEqual(
                    index.scores(vector, "fact", candidate_ids=[]), {}
                )
                self.assertEqual(
                    index.scores(vector, "fact", candidate_ids=()), {}
                )
            finally:
                index.close()
                store.close()


class TuiSchemaVersionTests(unittest.TestCase):
    def test_newer_schema_wraps_into_tui_startup_error(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-tui-schema-") as tmp:
            db_path = Path(tmp) / "memory.db"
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
            model = MemoryTUI(db_path, deferred=True, load_review=False)
            try:
                with self.assertRaises(TUIStartupError) as ctx:
                    model.load()
                self.assertIn("newer than supported", str(ctx.exception))
            finally:
                model.close()


if __name__ == "__main__":
    unittest.main()
