"""Tests for the lightweight NumPy vector search cache."""

from __future__ import annotations

import math
import random
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from core.accel import optional_numpy  # noqa: E402
from core.embeddings import (  # noqa: E402
    EmbeddingIndex,
    HashEmbeddingProvider,
    bump_embedding_cache_epoch,
    pack_vector,
    unpack_vector,
)
from core.sessions import SessionRecall  # noqa: E402
from core.store import MemoryStore  # noqa: E402
from core.vector_search import (  # noqa: E402
    VECTOR_FORMAT_FLOAT16,
    VECTOR_FORMAT_FLOAT32,
    VECTOR_FORMAT_INT8,
    EventChunkFilterSnapshot,
    EventChunkMetadataCache,
    VectorSnapshot,
    build_vector_matrix,
    decode_vector_array,
    decode_vector_list,
    encode_vector,
    normalize_vector_format,
    vector_blob_format,
)

NUMPY = optional_numpy()


def _unit_vectors(count: int, dim: int, seed: int = 11) -> list[list[float]]:
    rng = random.Random(seed)
    vectors = []
    for _ in range(count):
        values = [rng.gauss(0.0, 1.0) for _ in range(dim)]
        norm = math.sqrt(sum(value * value for value in values)) or 1.0
        vectors.append([value / norm for value in values])
    return vectors


class VectorCodecTests(unittest.TestCase):
    def test_float32_encoding_is_byte_compatible_with_legacy_pack(self) -> None:
        vector = [0.25, -0.5, 1.0, 0.0]
        self.assertEqual(encode_vector(vector, VECTOR_FORMAT_FLOAT32), pack_vector(vector))
        self.assertEqual(unpack_vector(pack_vector(vector)), vector)
        self.assertEqual(vector_blob_format(pack_vector(vector)), VECTOR_FORMAT_FLOAT32)

    def test_quantized_containers_round_trip_with_expected_sizes(self) -> None:
        vector = [0.2 * ((index % 5) - 2) for index in range(64)]
        for fmt in (VECTOR_FORMAT_FLOAT16, VECTOR_FORMAT_INT8):
            blob = encode_vector(vector, fmt)
            self.assertTrue(blob.startswith(b"LMVQ"))
            self.assertEqual(vector_blob_format(blob), fmt)
            decoded = decode_vector_list(blob, len(vector))
            self.assertEqual(len(decoded), len(vector))
            tolerance = 0.02 if fmt == VECTOR_FORMAT_INT8 else 2e-3
            for before, after in zip(vector, decoded, strict=False):
                self.assertAlmostEqual(before, after, delta=tolerance)
            self.assertLess(len(blob), len(pack_vector(vector)))
        half_size = len(encode_vector(vector, VECTOR_FORMAT_FLOAT16))
        int8_size = len(encode_vector(vector, VECTOR_FORMAT_INT8))
        self.assertLess(int8_size, half_size)

    def test_decode_array_matches_list_decode(self) -> None:
        if NUMPY is None:
            self.skipTest("numpy not installed")
        vector = [0.1, -0.2, 0.3, -0.4]
        for fmt in (VECTOR_FORMAT_FLOAT32, VECTOR_FORMAT_FLOAT16, VECTOR_FORMAT_INT8):
            blob = encode_vector(vector, fmt)
            array_value = decode_vector_array(blob, len(vector))
            self.assertIsNotNone(array_value)
            self.assertEqual(len(array_value.tolist()), len(vector))
            for left, right in zip(
                array_value.tolist(), decode_vector_list(blob, len(vector)), strict=False
            ):
                self.assertAlmostEqual(left, right, delta=1e-6)

    def test_normalize_rejects_unknown_formats(self) -> None:
        self.assertEqual(normalize_vector_format("fp16"), VECTOR_FORMAT_FLOAT16)
        with self.assertRaises(ValueError):
            normalize_vector_format("float64")


@unittest.skipUnless(NUMPY is not None, "numpy not installed")
class VectorSnapshotTests(unittest.TestCase):
    def _snapshot(self, count: int = 80, dim: int = 32, seed: int = 5) -> tuple[VectorSnapshot, list[list[float]]]:
        vectors = _unit_vectors(count, dim, seed)
        matrix = NUMPY.asarray(vectors, dtype=NUMPY.float32)
        snapshot = VectorSnapshot([str(index + 1) for index in range(count)], matrix, dim)
        return snapshot, vectors

    def test_search_returns_sorted_positive_top_k(self) -> None:
        snapshot, vectors = self._snapshot()
        query = vectors[3]
        result = snapshot.search(query, limit=5)
        self.assertEqual(len(result), 5)
        self.assertEqual(next(iter(result)), "4")
        values = list(result.values())
        self.assertEqual(values, sorted(values, reverse=True))
        self.assertTrue(all(value > 0.0 for value in values))

    def test_candidate_filter_and_limit_variants(self) -> None:
        snapshot, vectors = self._snapshot()
        query = vectors[0]
        filtered = snapshot.search(query, candidate_ids=[1, 2, 5, 7], limit=10)
        self.assertTrue(filtered)
        self.assertLessEqual(set(filtered), {"1", "2", "5", "7"})
        self.assertEqual(next(iter(filtered)), "1")
        self.assertEqual(snapshot.search(query, candidate_ids=[], limit=5), {})
        self.assertEqual(snapshot.search([0.0] * 32, limit=5), {})
        all_positive = snapshot.search(query, limit=0)
        limited = snapshot.search(query, limit=3)
        self.assertGreater(len(all_positive), 3)
        self.assertEqual(list(limited), list(all_positive)[:3])

    def test_ties_keep_snapshot_order(self) -> None:
        snapshot = VectorSnapshot(
            ["5", "2", "9"],
            NUMPY.asarray([[1.0, 0.0], [1.0, 0.0], [1.0, 0.0]], dtype=NUMPY.float32),
            2,
        )
        result = snapshot.search([1.0, 0.0], limit=0)
        self.assertEqual(list(result), ["5", "2", "9"])


@unittest.skipUnless(NUMPY is not None, "numpy not installed")
class EmbeddingIndexCacheTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tempdir = tempfile.TemporaryDirectory(prefix="lm-vcache-")
        self.db_path = Path(self.tempdir.name) / "memory.db"
        self.store = MemoryStore(self.db_path)
        self.embedder = HashEmbeddingProvider(32)
        self.index = EmbeddingIndex(self.db_path, self.embedder)

    def tearDown(self) -> None:
        self.index.close()
        self.store.close()
        self.tempdir.cleanup()

    def _fill(self, count: int) -> list[list[float]]:
        vectors = _unit_vectors(count, 32, seed=17)
        for index, vector in enumerate(vectors):
            self.index.upsert("fact", index + 1, vector)
        return vectors

    def test_cache_hits_and_upsert_invalidates(self) -> None:
        vectors = self._fill(96)
        query = vectors[0]
        first = self.index.scores(query, "fact", limit=5)
        second = self.index.scores(query, "fact", limit=5)
        self.assertEqual(list(first), list(second))
        stats = self.index.vector_cache_stats()
        self.assertEqual(stats["builds"], 1)
        self.assertGreaterEqual(stats["hits"], 1)
        new_vector = [0.0] * 32
        new_vector[0] = 1.0
        self.index.upsert("fact", 999, new_vector)
        updated = self.index.scores(new_vector, "fact", limit=5)
        self.assertIn("999", updated)
        self.assertEqual(updated["999"], 1.0)
        self.assertEqual(self.index.vector_cache_stats()["builds"], 2)

    def test_external_connection_change_invalidates_cache(self) -> None:
        vectors = self._fill(96)
        query = vectors[0]
        self.index.scores(query, "fact", limit=5)
        other = EmbeddingIndex(self.db_path, self.embedder)
        try:
            other.upsert("fact", 9999, query)
        finally:
            other.close()
        updated = self.index.scores(query, "fact", limit=5)
        self.assertIn("9999", updated)
        self.assertGreaterEqual(self.index.vector_cache_stats()["builds"], 2)

    def test_unrelated_external_commit_keeps_warm_cache(self) -> None:
        vectors = self._fill(96)
        query = vectors[0]
        self.index.scores(query, "fact", limit=5)
        outside = sqlite3.connect(self.db_path)
        try:
            with outside:
                outside.execute(
                    "INSERT INTO meta (key, value) VALUES ('outside_probe', '1') "
                    "ON CONFLICT(key) DO UPDATE SET value = excluded.value"
                )
        finally:
            outside.close()
        again = self.index.scores(query, "fact", limit=5)
        self.assertTrue(again)
        stats = self.index.vector_cache_stats()
        self.assertEqual(stats["builds"], 1)
        self.assertGreaterEqual(stats["hits"], 1)

    def test_session_purge_invalidates_embedding_cache(self) -> None:
        recall = SessionRecall(self.db_path, store=self.store)
        try:
            vectors = _unit_vectors(70, 32, seed=77)
            for index, vector in enumerate(vectors):
                session_id = f"summary-{index}"
                recall.upsert_summary(
                    session_id,
                    f"Summary {index} for cache purge test",
                    title=f"Summary {index}",
                )
                self.index.upsert("summary", session_id, vector)
            query = vectors[0]
            before = self.index.scores(query, "summary", limit=70)
            self.assertIn("summary-0", before)
            builds_before = self.index.vector_cache_stats()["builds"]
            purged = recall.purge_session("summary-0")
            self.assertGreaterEqual(int(purged.get("embeddings_deleted", 0)), 1)
            after = self.index.scores(query, "summary", limit=70)
            self.assertNotIn("summary-0", after)
            self.assertGreater(
                self.index.vector_cache_stats()["builds"], builds_before
            )
        finally:
            recall.close()

    def test_embedding_cache_budget_falls_back_to_sql_scan(self) -> None:
        vectors = self._fill(96)
        self.index._vector_cache.max_rows = 1
        query = vectors[0]
        result = self.index.scores(query, "fact", limit=5)
        self.assertIn("1", result)
        stats = self.index.vector_cache_stats()
        self.assertEqual(stats["builds"], 0)
        self.assertEqual(stats["skipped_keys"], 1)
        again = self.index.scores(query, "fact", limit=5)
        self.assertIn("1", again)
        self.assertEqual(self.index.vector_cache_stats()["builds"], 0)

    def test_quantized_storage_reduces_size_and_keeps_recall(self) -> None:
        vectors = _unit_vectors(140, 64, seed=29)
        queries = _unit_vectors(20, 64, seed=31)

        def make_index(name: str, fmt: str) -> tuple[EmbeddingIndex, int]:
            db_path = Path(self.tempdir.name) / name
            index = EmbeddingIndex(db_path, HashEmbeddingProvider(64), vector_format=fmt)
            for owner_id, vector in enumerate(vectors, start=1):
                index.upsert("fact", owner_id, vector)
            total = int(
                index._conn.execute(
                    "SELECT COALESCE(SUM(length(vector)), 0) FROM embeddings"
                ).fetchone()[0]
            )
            return index, total

        reference, reference_total = make_index("ref.db", VECTOR_FORMAT_FLOAT32)
        try:
            reference_rankings = [
                list(reference.scores(query, "fact", limit=10)) for query in queries
            ]
            for fmt, max_ratio, min_recall in (
                (VECTOR_FORMAT_FLOAT16, 0.6, 0.95),
                (VECTOR_FORMAT_INT8, 0.35, 0.85),
            ):
                candidate, total = make_index(f"{fmt}.db", fmt)
                try:
                    hits = 0
                    total_k = 0
                    for query, expected in zip(queries, reference_rankings, strict=False):
                        actual = list(candidate.scores(query, "fact", limit=10))
                        hits += len(set(actual) & set(expected))
                        total_k += len(expected)
                    self.assertLess(total / reference_total, max_ratio)
                    self.assertGreaterEqual(hits / total_k, min_recall)
                    row = candidate.get("fact", "1")
                    self.assertIsNotNone(row)
                    self.assertEqual(len(row), 64)
                finally:
                    candidate.close()
        finally:
            reference.close()


class CacheEpochTests(unittest.TestCase):
    class _FailingConnection:
        def __init__(self, exc: Exception) -> None:
            self._exc = exc

        def execute(self, *_args: object, **_kwargs: object) -> object:
            raise self._exc

    def test_missing_meta_table_is_ignored(self) -> None:
        bump_embedding_cache_epoch(
            self._FailingConnection(sqlite3.OperationalError("no such table: meta"))
        )

    def test_real_epoch_errors_are_not_swallowed(self) -> None:
        with self.assertRaises(sqlite3.OperationalError):
            bump_embedding_cache_epoch(
                self._FailingConnection(
                    sqlite3.OperationalError("database is locked")
                )
            )


@unittest.skipUnless(NUMPY is not None, "numpy not installed")
class EventChunkCacheTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tempdir = tempfile.TemporaryDirectory(prefix="lm-chunk-cache-")
        self.db_path = Path(self.tempdir.name) / "memory.db"
        self.store = MemoryStore(self.db_path)
        self.embedder = HashEmbeddingProvider(16)

    def tearDown(self) -> None:
        self.store.close()
        self.tempdir.cleanup()

    def _add_chunks(self, count: int) -> None:
        now = "2026-12-20T00:00:00+00:00"
        vectors = _unit_vectors(count, 16, seed=41)
        with self.store._conn:
            for index, vector in enumerate(vectors):
                session_id = f"s{index}"
                event = self.store._conn.execute(
                    "INSERT INTO events (session_id, turn_id, role, content, content_hash, "
                    "peer_id, workspace_id, scope_id, source, created_at) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        session_id,
                        f"t{index}",
                        "user",
                        f"ZephyrDB chunk {index}",
                        f"h{index}",
                        "local-user",
                        "hermes",
                        "",
                        "turn",
                        now,
                    ),
                )
                self.store._conn.execute(
                    "INSERT INTO event_chunks (event_id, session_id, chunk_index, role, "
                    "content, created_at, content_hash, embedding, embedding_model, embedding_dim) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        event.lastrowid,
                        session_id,
                        0,
                        "user",
                        f"ZephyrDB chunk {index}",
                        now,
                        f"ch{index}",
                        pack_vector(vector),
                        self.embedder.model,
                        16,
                    ),
                )

    def test_event_chunk_scan_uses_cache_and_returns_expected_top_hit(self) -> None:
        self._add_chunks(90)
        query = _unit_vectors(1, 16, seed=41)[0]
        first = self.store.search_turn_chunks(
            "", query_vector=query, limit=3, embedding_model=self.embedder.model
        )
        second = self.store.search_turn_chunks(
            "", query_vector=query, limit=3, embedding_model=self.embedder.model
        )
        self.assertTrue(first)
        self.assertEqual(first[0]["session_id"], second[0]["session_id"])
        stats = self.store.vector_cache_stats()
        self.assertEqual(stats["builds"], 1)
        self.assertGreaterEqual(stats["hits"], 1)
        self.assertAlmostEqual(first[0]["vector_score"], 1.0, places=5)
        metadata = self.store.vector_metadata_cache_stats()
        self.assertEqual(metadata["builds"], 1)
        self.assertGreaterEqual(metadata["hits"], 1)
        self.assertEqual(metadata["rows"], 90)
        self.assertGreater(metadata["estimated_bytes"], 0)

    def test_metadata_cache_respects_deleted_sessions_and_data_version(self) -> None:
        self._add_chunks(30)
        query = _unit_vectors(1, 16, seed=41)[0]
        first = self.store.search_turn_chunks(
            "", query_vector=query, limit=1, embedding_model=self.embedder.model
        )
        self.assertTrue(first)
        removed_session = first[0]["session_id"]
        other = sqlite3.connect(self.db_path)
        try:
            with other:
                other.execute(
                    "INSERT INTO deleted_sessions (session_id, deleted_at) VALUES (?, ?)",
                    (removed_session, "2026-12-20T00:00:00+00:00"),
                )
        finally:
            other.close()
        second = self.store.search_turn_chunks(
            "", query_vector=query, limit=1, embedding_model=self.embedder.model
        )
        self.assertTrue(second)
        self.assertNotEqual(second[0]["session_id"], removed_session)
        self.assertGreaterEqual(self.store.vector_metadata_cache_stats()["builds"], 2)

    def test_metadata_snapshot_filter_semantics(self) -> None:
        if NUMPY is None:
            self.skipTest("numpy not installed")
        rows = [
            {
                "id": 1,
                "session_id": "s1",
                "role": "user",
                "embedding_model": "m1",
                "peer_id": "p1",
                "workspace_id": "w1",
                "scope_id": "git:a",
            },
            {
                "id": 2,
                "session_id": "s2",
                "role": "assistant",
                "embedding_model": "m1",
                "peer_id": "p1",
                "workspace_id": "w1",
                "scope_id": "",
            },
            {
                "id": 3,
                "session_id": "s3",
                "role": "user",
                "embedding_model": "m2",
                "peer_id": "p2",
                "workspace_id": "w1",
                "scope_id": "git:b",
            },
        ]
        snapshot = EventChunkFilterSnapshot(rows)
        self.assertEqual(
            snapshot.candidate_ids(
                role="user",
                embedding_model="m1",
                peer_id="p1",
                workspace_id="w1",
                scope_id="git:a",
            ).tolist(),
            [1],
        )
        self.assertEqual(
            snapshot.candidate_ids(scope_ids=["", "git:b"]).tolist(), [2, 3]
        )
        self.assertEqual(snapshot.candidate_ids(scope_ids=[]).tolist(), [])
        self.assertEqual(
            snapshot.candidate_ids(all_scopes=True, session_id="s2").tolist(), [2]
        )
        self.assertEqual(
            snapshot.candidate_ids(deleted_session_ids=["s1"]).tolist(), [2, 3]
        )
        self.assertEqual(
            snapshot.candidate_ids(role="user", scope_id="missing").tolist(), []
        )

    def test_metadata_cache_respects_row_and_byte_bounds(self) -> None:
        if NUMPY is None:
            self.skipTest("numpy not installed")
        rows = [
            {
                "id": index,
                "session_id": f"s{index}",
                "role": "user",
                "embedding_model": "m",
                "peer_id": "p",
                "workspace_id": "w",
                "scope_id": "",
            }
            for index in range(1, 4)
        ]
        calls: list[int] = []

        def loader() -> list[dict]:
            calls.append(1)
            return rows

        cache = EventChunkMetadataCache(
            self.store._conn, lock=self.store._lock, max_rows=2
        )
        self.assertIsNone(cache.get_or_build(loader))
        self.assertIsNone(cache.get_or_build(loader))
        self.assertEqual(len(calls), 1)
        stats = cache.stats()
        self.assertTrue(stats["skipped"])
        self.assertEqual(stats["rows"], 0)
        self.assertEqual(stats["max_rows"], 2)

        byte_cache = EventChunkMetadataCache(
            self.store._conn, lock=self.store._lock, max_bytes=1
        )
        self.assertIsNone(byte_cache.get_or_build(lambda: rows[:1]))
        self.assertTrue(byte_cache.stats()["skipped"])

    def _add_text_match_competition(
        self, *, high_model: str = "m", target_model: str = "m"
    ) -> list[float]:
        dim = 32
        query = [0.0] * dim
        query[0] = 1.0
        target_vector = [0.0] * dim
        target_vector[0] = 0.8
        target_vector[1] = 0.6
        now = "2026-12-20T00:00:00+00:00"
        with self.store._conn:
            for index in range(40):
                session_id = f"high-{index}"
                content = f"unrelated filler {index}"
                event = self.store._conn.execute(
                    "INSERT INTO events (session_id, turn_id, role, content, content_hash, "
                    "peer_id, workspace_id, scope_id, source, created_at) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        session_id,
                        f"t{index}",
                        "user",
                        content,
                        f"h{index}",
                        "local-user",
                        "hermes",
                        "",
                        "turn",
                        now,
                    ),
                )
                self.store._conn.execute(
                    "INSERT INTO event_chunks (event_id, session_id, chunk_index, role, "
                    "content, created_at, content_hash, embedding, embedding_model, embedding_dim) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        event.lastrowid,
                        session_id,
                        0,
                        "user",
                        content,
                        now,
                        f"ch{index}",
                        pack_vector(query),
                        high_model,
                        dim,
                    ),
                )
            event = self.store._conn.execute(
                "INSERT INTO events (session_id, turn_id, role, content, content_hash, "
                "peer_id, workspace_id, scope_id, source, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    "target",
                    "target-turn",
                    "user",
                    "needle target",
                    "htarget",
                    "local-user",
                    "hermes",
                    "",
                    "turn",
                    now,
                ),
            )
            self.store._conn.execute(
                "INSERT INTO event_chunks (event_id, session_id, chunk_index, role, "
                "content, created_at, content_hash, embedding, embedding_model, embedding_dim) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    event.lastrowid,
                    "target",
                    0,
                    "user",
                    "needle target",
                    now,
                    "chtarget",
                    pack_vector(target_vector),
                    target_model,
                    dim,
                ),
            )
        return query

    def test_text_match_outside_vector_pool_keeps_score_without_numpy(self) -> None:
        query = self._add_text_match_competition()
        with mock.patch("core.store._optional_numpy", return_value=None):
            result = self.store.search_turn_chunks(
                "needle",
                query_vector=query,
                limit=1,
                embedding_model="m",
            )
        self.assertTrue(result)
        self.assertEqual(result[0]["session_id"], "target")
        self.assertGreater(result[0]["vector_score"], 0.5)

    def test_text_match_outside_vector_pool_keeps_score_with_numpy(self) -> None:
        query = self._add_text_match_competition()
        result = self.store.search_turn_chunks(
            "needle",
            query_vector=query,
            limit=1,
            embedding_model="m",
        )
        self.assertTrue(result)
        self.assertEqual(result[0]["session_id"], "target")
        self.assertGreater(result[0]["vector_score"], 0.5)

    def test_old_model_text_match_not_scored_with_filtered_model(self) -> None:
        query = self._add_text_match_competition(
            high_model="m2", target_model="m1"
        )
        result = self.store.search_turn_chunks(
            "needle",
            query_vector=query,
            limit=1,
            embedding_model="m2",
        )
        self.assertTrue(result)
        self.assertTrue(result[0]["session_id"].startswith("high-"))

    def test_narrow_cold_search_skips_full_vector_cache(self) -> None:
        self._add_chunks(90)
        query = _unit_vectors(1, 16, seed=41)[0]
        result = self.store.search_turn_chunks(
            "",
            query_vector=query,
            limit=3,
            session_id="s0",
            embedding_model=self.embedder.model,
        )
        self.assertTrue(result)
        self.assertEqual(result[0]["session_id"], "s0")
        self.assertEqual(self.store.vector_cache_stats()["builds"], 0)
        self.assertEqual(self.store.vector_metadata_cache_stats()["builds"], 1)

    def test_vector_cache_budget_falls_back_to_filtered_scan(self) -> None:
        self._add_chunks(90)
        self.store._turn_vector_cache.max_rows = 1
        query = _unit_vectors(1, 16, seed=41)[0]
        first = self.store.search_turn_chunks(
            "", query_vector=query, limit=3, embedding_model=self.embedder.model
        )
        self.assertTrue(first)
        stats = self.store.vector_cache_stats()
        self.assertEqual(stats["builds"], 0)
        self.assertEqual(stats["skipped_keys"], 1)
        second = self.store.search_turn_chunks(
            "", query_vector=query, limit=3, embedding_model=self.embedder.model
        )
        self.assertTrue(second)
        self.assertEqual(self.store.vector_cache_stats()["builds"], 0)

    def test_deleted_session_read_error_fails_closed(self) -> None:
        self._add_chunks(30)
        query = _unit_vectors(1, 16, seed=41)[0]
        self.store.search_turn_chunks(
            "", query_vector=query, limit=3, embedding_model=self.embedder.model
        )
        with self.store._conn:
            self.store._conn.execute(
                "ALTER TABLE deleted_sessions RENAME TO deleted_sessions_gone"
            )
        with self.assertRaises(sqlite3.Error):
            self.store.search_turn_chunks(
                "",
                query_vector=query,
                limit=3,
                embedding_model=self.embedder.model,
            )

    def test_quantized_narrow_cold_search_uses_container_decoder(self) -> None:
        embedder = HashEmbeddingProvider(16)
        now = "2026-12-20T00:00:00+00:00"
        with self.store._conn:
            for index in range(200):
                session_id = "narrow" if index < 40 else f"other-{index}"
                content = (
                    f"ZephyrDB narrow {index}"
                    if index < 40
                    else f"ZephyrDB other {index}"
                )
                event = self.store._conn.execute(
                    "INSERT INTO events (session_id, turn_id, role, content, content_hash, "
                    "peer_id, workspace_id, scope_id, source, created_at) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        session_id,
                        f"t{index}",
                        "user",
                        content,
                        f"h{index}",
                        "local-user",
                        "hermes",
                        "",
                        "turn",
                        now,
                    ),
                )
                self.store._conn.execute(
                    "INSERT INTO event_chunks (event_id, session_id, chunk_index, role, "
                    "content, created_at, content_hash) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (
                        event.lastrowid,
                        session_id,
                        0,
                        "user",
                        content,
                        now,
                        f"ch{index}",
                    ),
                )
        result = self.store.backfill_turn_embeddings(
            embedder,
            embedding_model=embedder.model,
            limit=200,
            batch_size=64,
            vector_format="int8",
        )
        self.assertEqual(result["embedded"], 200)
        query = embedder.embed(["ZephyrDB narrow 0"])[0]
        hits = self.store.search_turn_chunks(
            "",
            query_vector=query,
            limit=3,
            session_id="narrow",
            embedding_model=embedder.model,
        )
        self.assertTrue(hits)
        self.assertTrue(all(hit["session_id"] == "narrow" for hit in hits))
        self.assertGreater(hits[0]["vector_score"], 0.0)

    def test_backfill_invalidates_turn_cache(self) -> None:
        self._add_chunks(1)
        with self.store._conn:
            self.store._conn.execute("UPDATE event_chunks SET embedding = NULL, embedding_model = '', embedding_dim = 0")
        self.store.backfill_turn_embeddings(
            self.embedder, embedding_model=self.embedder.model
        )
        query = self.embedder.embed(["ZephyrDB chunk 0"])[0]
        result = self.store.search_turn_chunks(
            "", query_vector=query, limit=3, embedding_model=self.embedder.model
        )
        self.assertTrue(result)
        builds_before = self.store.vector_cache_stats()["builds"]
        metadata_builds_before = self.store.vector_metadata_cache_stats()["builds"]
        self.store.backfill_turn_embeddings(
            HashEmbeddingProvider(16), embedding_model="other-model"
        )
        self.store.search_turn_chunks(
            "", query_vector=query, limit=3, embedding_model="other-model"
        )
        self.assertGreater(self.store.vector_cache_stats()["builds"], builds_before)
        self.assertGreater(
            self.store.vector_metadata_cache_stats()["builds"],
            metadata_builds_before,
        )


class BuildMatrixTests(unittest.TestCase):
    def test_strict_declines_malformed_and_lax_skips_it(self) -> None:
        if NUMPY is None:
            self.skipTest("numpy not installed")
        rows = [
            {"id": "1", "vector": pack_vector([1.0, 0.0]), "dim": 2},
            {"id": "2", "vector": b"\x00\x01", "dim": 2},
        ]
        self.assertIsNone(
            build_vector_matrix(
                rows,
                id_key="id",
                blob_key="vector",
                dim_key="dim",
                expected_dim=2,
                strict=True,
            )
        )
        loaded = build_vector_matrix(
            rows,
            id_key="id",
            blob_key="vector",
            dim_key="dim",
            expected_dim=2,
            strict=False,
        )
        self.assertIsNotNone(loaded)
        ids, matrix = loaded
        self.assertEqual(ids, ["1"])
        self.assertEqual(matrix.shape, (1, 2))


if __name__ == "__main__":
    unittest.main()
