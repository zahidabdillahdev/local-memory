"""Phase 1: model-aware embedding coverage and safe stale-vector pruning."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from typing import Sequence

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.doctor import OK, WARN, _embedding_coverage_check  # noqa: E402
from core.embeddings import (  # noqa: E402
    EmbeddingIndex,
    EmbeddingProvider,
    embedding_index_coverage,
    pack_vector,
)
from core.sessions import SessionRecall  # noqa: E402
from core.store import MemoryStore, _embedding_prune_summary, utc_now  # noqa: E402


class FakeProvider(EmbeddingProvider):
    def __init__(self, model: str, dimensions: int = 4) -> None:
        self._model = model
        self._dimensions = dimensions

    @property
    def model(self) -> str:
        return self._model

    @property
    def provider_name(self) -> str:
        return "fake"

    @property
    def dimensions(self) -> int:
        return self._dimensions

    def is_available(self) -> bool:
        return True

    def embed(
        self, texts: Sequence[str], *, timeout: float | None = None
    ) -> list[list[float]]:
        return [[0.1] * self._dimensions for _ in texts]

    def embed_one(self, text: str, *, timeout: float | None = None) -> list[float]:
        return [0.1] * self._dimensions


def _insert_vector(
    store: MemoryStore,
    owner_type: str,
    owner_id: str,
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


class EmbeddingCoverageTests(unittest.TestCase):
    def test_coverage_counts_only_active_rows_for_the_active_model(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-coverage-") as tmp:
            store = MemoryStore(Path(tmp) / "memory.db")
            try:
                first = store.add_fact("Phase one coverage alpha")
                second = store.add_fact("Phase one coverage beta")
                sessions = SessionRecall(store.db_path, store=store)
                sessions.upsert_summary(
                    "coverage-session", "A summary that must be covered too"
                )
                _insert_vector(store, "fact", first["id"], "new-model")
                _insert_vector(store, "summary", "coverage-session", "new-model")
                _insert_vector(store, "fact", second["id"], "old-model")

                coverage = embedding_index_coverage(
                    store._conn, "new-model", provider="fake"
                )
                self.assertTrue(coverage["available"])
                self.assertEqual(coverage["facts_total"], 2)
                self.assertEqual(coverage["fact_vectors"], 1)
                self.assertEqual(coverage["summaries_total"], 1)
                self.assertEqual(coverage["summary_vectors"], 1)
                self.assertEqual(coverage["coverage"], 0.6667)
                self.assertEqual(coverage["fact_coverage"], 0.5)
                self.assertEqual(coverage["summary_coverage"], 1.0)
                self.assertFalse(coverage["complete"])
                self.assertEqual(coverage["stale_vectors"], 1)
                self.assertEqual(
                    sorted(item["model"] for item in coverage["models"]),
                    ["new-model", "old-model"],
                )

                overview = store.database_overview(embedding_model="new-model")
                retrieval = overview["retrieval"]
                self.assertEqual(retrieval["embedding_coverage"], 0.6667)
                self.assertEqual(
                    sorted(
                        item["model"]
                        for item in retrieval["embeddings_by_model"]
                    ),
                    ["new-model", "old-model"],
                )
                self.assertEqual(retrieval["stale_embedding_vectors"], 1)

                prune = _embedding_prune_summary(coverage, "new-model")
                self.assertFalse(prune["stale_embedding_prune_eligible"])
                self.assertIn("100%", prune["stale_embedding_prune_reason"])
            finally:
                store.close()

    def test_compact_prunes_stale_vectors_only_after_full_coverage(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-coverage-compact-") as tmp:
            store = MemoryStore(Path(tmp) / "memory.db")
            try:
                first = store.add_fact("Compact coverage alpha")
                second = store.add_fact("Compact coverage beta")
                sessions = SessionRecall(store.db_path, store=store)
                sessions.upsert_summary(
                    "compact-session", "Compact coverage summary"
                )
                _insert_vector(store, "fact", first["id"], "new-model")
                _insert_vector(store, "summary", "compact-session", "new-model")
                _insert_vector(store, "fact", second["id"], "old-model")

                blocked = store.compact_database(
                    embedding_model="new-model",
                    prune_stale_embeddings=True,
                )
                self.assertEqual(blocked["stale_embedding_vectors_removed"], 0)
                self.assertEqual(
                    store._conn.execute(
                        "SELECT COUNT(*) FROM embeddings WHERE model = 'old-model'"
                    ).fetchone()[0],
                    1,
                )
                self.assertIn("100%", blocked["stale_embedding_prune_reason"])

                _insert_vector(store, "fact", second["id"], "new-model")
                pruned = store.compact_database(
                    embedding_model="new-model",
                    prune_stale_embeddings=True,
                )
                self.assertEqual(pruned["stale_embedding_vectors_removed"], 1)
                self.assertEqual(
                    store._conn.execute(
                        "SELECT COUNT(*) FROM embeddings WHERE model = 'old-model'"
                    ).fetchone()[0],
                    0,
                )
                self.assertEqual(
                    store._conn.execute(
                        "SELECT COUNT(*) FROM embeddings WHERE model = 'new-model'"
                    ).fetchone()[0],
                    3,
                )
            finally:
                store.close()

    def test_index_flags_a_same_dimension_model_change(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-model-change-") as tmp:
            store = MemoryStore(Path(tmp) / "memory.db")
            store.add_fact("Model change detection fact")
            for key, value in {
                "embedding_index_provider": "old-provider",
                "embedding_index_model": "old-model",
                "embedding_index_dimensions": "4",
            }.items():
                store._conn.execute(
                    "INSERT OR REPLACE INTO meta (key, value) VALUES (?, ?)",
                    (key, value),
                )
            store._conn.commit()
            index = EmbeddingIndex(store.db_path, FakeProvider("new-model", 4))
            try:
                self.assertFalse(index.dimension_mismatch)
                self.assertTrue(index.model_changed)
                self.assertTrue(index.provider_changed)
                fingerprint = index.fingerprint()
                self.assertEqual(fingerprint["model"], "new-model")
                self.assertEqual(fingerprint["configured_model"], "old-model")
                self.assertEqual(fingerprint["configured_provider"], "old-provider")
                self.assertTrue(fingerprint["model_changed"])
            finally:
                index.close()
                store.close()

    def test_doctor_coverage_check_warns_below_95_percent(self) -> None:
        details = {
            "meta_model": "active-model",
            "coverage": {
                "available": True,
                "model": "active-model",
                "eligible_total": 10,
                "embedded_total": 9,
                "coverage": 0.9,
                "fact_coverage": 0.9,
                "summary_coverage": 0.9,
                "stale_vectors": 0,
            },
        }
        check = _embedding_coverage_check("ready", details)
        self.assertEqual(check.status, WARN)
        self.assertEqual(check.id, "embedding:coverage")

        details["coverage"]["embedded_total"] = 10
        details["coverage"]["coverage"] = 1.0
        complete = _embedding_coverage_check("ready", details)
        self.assertEqual(complete.status, OK)

        details["coverage"]["stale_vectors"] = 2
        stale_only = _embedding_coverage_check("ready", details)
        self.assertEqual(stale_only.status, WARN)
        self.assertIn("2 vectors for other models", stale_only.message)
        self.assertIn("compact --prune-stale-embeddings", stale_only.message)


if __name__ == "__main__":
    unittest.main()
