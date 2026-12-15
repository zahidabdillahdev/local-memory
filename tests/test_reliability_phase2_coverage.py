"""Reliability release phase 2: honest embedding coverage reporting."""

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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import core.cli as cli  # noqa: E402
from core import doctor  # noqa: E402
from core.embeddings import (  # noqa: E402
    chunk_embedding_coverage,
    embedding_index_coverage,
    pack_vector,
)
from core.sessions import SessionRecall  # noqa: E402
from core.store import MemoryStore, _embedding_prune_summary, utc_now  # noqa: E402


def _run_cli(home: Path, *argv: str) -> tuple[int, str]:
    parser = argparse.ArgumentParser(prog="hermes")
    subs = parser.add_subparsers()
    local_memory = subs.add_parser("local-memory")
    cli.register_cli(local_memory)
    args = parser.parse_args(["local-memory", *argv])
    stdout = io.StringIO()
    with mock.patch.object(cli, "_home", return_value=home):
        with contextlib.redirect_stdout(stdout):
            code = args.func(args)
    return code, stdout.getvalue()


def _insert_vector(
    store: MemoryStore,
    owner_type: str,
    owner_id: str | int,
    model: str,
    *,
    dimensions: int = 4,
) -> None:
    store._conn.execute(
        "INSERT OR REPLACE INTO embeddings "
        "(owner_type, owner_id, model, dim, vector, norm, created_at) "
        "VALUES (?, ?, ?, ?, ?, ?, ?)",
        (
            owner_type,
            str(owner_id),
            model,
            dimensions,
            pack_vector([0.1] * dimensions),
            1.0,
            utc_now(),
        ),
    )
    store._conn.commit()


class _OldChunkEmbedder:
    model = "old-chunk-model"

    def embed(self, texts, *, timeout=None):
        return [[0.5, 0.5] for _ in texts]


class SemanticOffCoverageTests(unittest.TestCase):
    def test_semantic_off_reports_zero_coverage_and_preserves_vectors(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-p2-off-") as tmp:
            home = Path(tmp)
            (home / "local_memory.json").write_text("{}", encoding="utf-8")
            store = MemoryStore(home / "local_memory.db")
            sessions = SessionRecall(store.db_path, store=store)
            try:
                first = store.add_fact("Coverage off alpha fact")
                second = store.add_fact("Coverage off beta fact")
                sessions.upsert_summary("coverage-session", "Coverage summary")
                _insert_vector(store, "fact", first["id"], "old-model")
                _insert_vector(store, "fact", second["id"], "old-model")
                _insert_vector(store, "summary", "coverage-session", "old-model")
                store.archive_turn(
                    "chunk-session",
                    "I prefer PostgreSQL 16 for the analytics project.",
                    "We can use it for the new service.",
                    turn_id="turn-1",
                )
                backfilled = store.backfill_turn_embeddings(
                    _OldChunkEmbedder(), limit=10
                )
                self.assertGreater(backfilled["embedded"], 0)

                raw_before = int(
                    store._conn.execute(
                        "SELECT COUNT(*) FROM embeddings"
                    ).fetchone()[0]
                )
                self.assertEqual(raw_before, 3)

                code, out = _run_cli(home, "stats", "--json")
                self.assertEqual(code, 0)
                stats = json.loads(out)
                retrieval = stats["retrieval"]
                self.assertEqual(retrieval["embeddings"], 3)
                self.assertEqual(retrieval["embedding_coverage"], 0.0)
                self.assertEqual(retrieval["coverage_status"], "semantic_off")
                self.assertEqual(retrieval["inactive_vectors"], 3)
                self.assertEqual(retrieval["stale_embedding_vectors"], 0)
                detail = retrieval["embedding_coverage_detail"]
                self.assertEqual(detail["coverage_status"], "semantic_off")
                self.assertEqual(detail["coverage"], 0.0)
                self.assertEqual(detail["active_vectors"], 0)
                self.assertEqual(detail["inactive_vectors"], 3)
                self.assertEqual(detail["stale_vectors"], 0)
                self.assertEqual(detail["total_vectors"], 3)
                self.assertFalse(detail["complete"])

                chunks = retrieval["chunk_embedding_coverage"]
                self.assertEqual(chunks["coverage_status"], "semantic_off")
                self.assertEqual(chunks["current_vectors"], 0)
                self.assertEqual(chunks["coverage"], 0.0)
                self.assertGreater(chunks["inactive_vectors"], 0)
                self.assertEqual(chunks["stale_vectors"], 0)
                self.assertFalse(chunks["complete"])

                code, out = _run_cli(
                    home,
                    "compact",
                    "--dry-run",
                    "--prune-stale-embeddings",
                    "--json",
                )
                self.assertEqual(code, 0)
                compact = json.loads(out)
                self.assertEqual(compact["embedding_coverage"], 0.0)
                self.assertEqual(compact["coverage_status"], "semantic_off")
                self.assertEqual(compact["inactive_embedding_vectors"], 3)
                self.assertEqual(compact["stale_embedding_vectors"], 0)
                self.assertFalse(compact["stale_embedding_prune_eligible"])
                self.assertEqual(compact["stale_embedding_vectors_removed"], 0)

                raw_after = int(
                    store._conn.execute(
                        "SELECT COUNT(*) FROM embeddings"
                    ).fetchone()[0]
                )
                self.assertEqual(raw_after, raw_before)

                direct = embedding_index_coverage(store._conn, "")
                self.assertEqual(direct["coverage_status"], "semantic_off")
                self.assertEqual(direct["coverage"], 0.0)
                self.assertEqual(direct["inactive_vectors"], 3)
                self.assertEqual(direct["stale_vectors"], 0)
                chunk_direct = chunk_embedding_coverage(store._conn, "")
                self.assertEqual(chunk_direct["coverage"], 0.0)
                self.assertEqual(chunk_direct["current_vectors"], 0)
                self.assertGreater(chunk_direct["inactive_vectors"], 0)

                prune = _embedding_prune_summary(direct, "")
                self.assertFalse(prune["stale_embedding_prune_eligible"])
                self.assertEqual(prune["stale_embedding_vectors"], 0)
                self.assertEqual(prune["inactive_embedding_vectors"], 3)
                self.assertEqual(prune["coverage_status"], "semantic_off")
            finally:
                sessions.close()
                store.close()

    def test_doctor_reports_semantic_off_as_a_mode(self) -> None:
        check = doctor._embedding_coverage_check("fts_only", {})
        self.assertEqual(check.status, doctor.OK)
        self.assertIn("mode", check.message.lower())
        self.assertIn("0.0%", check.message)
        self.assertEqual(check.details["coverage_status"], "semantic_off")

        coverage = {
            "available": True,
            "coverage_status": "semantic_off",
            "coverage": 0.0,
            "eligible_total": 2,
            "embedded_total": 0,
            "fact_coverage": 0.0,
            "summary_coverage": 0.0,
            "stale_vectors": 0,
        }
        ready = doctor._embedding_coverage_check("ready", {"coverage": coverage})
        self.assertEqual(ready.status, doctor.OK)
        self.assertIn("semantic off", ready.message.lower())
        self.assertIn("0.0%", ready.message)


class SemanticOnCoverageTests(unittest.TestCase):
    def test_complete_active_model_coverage_reports_one(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-p2-on-") as tmp:
            home = Path(tmp)
            (home / "local_memory.json").write_text(
                json.dumps(
                    {
                        "semantic_recall": True,
                        "embedding_provider": "hash",
                        "embedding_model": "active-model",
                        "embedding_dimensions": 4,
                    }
                ),
                encoding="utf-8",
            )
            store = MemoryStore(home / "local_memory.db")
            sessions = SessionRecall(store.db_path, store=store)
            try:
                first = store.add_fact("Semantic on alpha fact")
                second = store.add_fact("Semantic on beta fact")
                sessions.upsert_summary("active-session", "Semantic summary")
                _insert_vector(store, "fact", first["id"], "active-model")
                _insert_vector(store, "fact", second["id"], "active-model")
                _insert_vector(store, "summary", "active-session", "active-model")

                code, out = _run_cli(home, "stats", "--json")
                self.assertEqual(code, 0)
                stats = json.loads(out)
                retrieval = stats["retrieval"]
                self.assertEqual(retrieval["embeddings"], 3)
                self.assertEqual(retrieval["embedding_coverage"], 1.0)
                self.assertEqual(retrieval["coverage_status"], "complete")
                self.assertEqual(retrieval["inactive_vectors"], 0)
                self.assertEqual(retrieval["stale_embedding_vectors"], 0)
                detail = retrieval["embedding_coverage_detail"]
                self.assertEqual(detail["facts_total"], 2)
                self.assertEqual(detail["fact_vectors"], 2)
                self.assertEqual(detail["summaries_total"], 1)
                self.assertEqual(detail["summary_vectors"], 1)
                self.assertEqual(detail["active_vectors"], 3)
                self.assertEqual(detail["inactive_vectors"], 0)
                self.assertEqual(detail["total_vectors"], 3)
                self.assertTrue(detail["complete"])

                code, out = _run_cli(home, "stats")
                self.assertEqual(code, 0)
                self.assertIn("(100.0% of active facts + summaries)", out)
            finally:
                sessions.close()
                store.close()


if __name__ == "__main__":
    unittest.main()
