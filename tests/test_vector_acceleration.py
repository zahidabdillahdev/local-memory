"""NumPy vector-scoring acceleration tests (with scalar-parity checks)."""

from __future__ import annotations

import random
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import core.embeddings as embeddings  # noqa: E402
from core.accel import optional_numpy  # noqa: E402
from core.embeddings import (  # noqa: E402
    EmbeddingIndex,
    HashEmbeddingProvider,
    pack_vector,
)
from core.store import MemoryStore  # noqa: E402

NUMPY = optional_numpy()


def _row(owner_id: int | str, vector: list[float], dim: int | None = None) -> dict:
    return {
        "owner_id": str(owner_id),
        "vector": pack_vector(vector),
        "dim": len(vector) if dim is None else dim,
    }


class NumpyScoreParityTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tempdir = tempfile.TemporaryDirectory(prefix="lm-accel-")
        self.store = MemoryStore(Path(self.tempdir.name) / "memory.db")
        self.index = EmbeddingIndex(self.store.db_path, HashEmbeddingProvider(32))

    def tearDown(self) -> None:
        self.index.close()
        self.store.close()
        self.tempdir.cleanup()

    def _rows(self, count: int, dimensions: int, seed: int = 7) -> tuple[list[dict], list[float]]:
        rng = random.Random(seed)
        rows = [
            _row(index + 1, [rng.uniform(-1.0, 1.0) for _ in range(dimensions)])
            for index in range(count)
        ]
        query = [rng.uniform(-1.0, 1.0) for _ in range(dimensions)]
        return rows, query

    def _assert_same_ranking(self, left: dict[str, float], right: dict[str, float]) -> None:
        self.assertEqual(list(left), list(right))
        for key in left:
            self.assertAlmostEqual(left[key], right[key], places=12)

    @unittest.skipUnless(NUMPY is not None, "numpy not installed")
    def test_numpy_matches_scalar_ranking_and_scores(self) -> None:
        rows, query = self._rows(64, 24)
        numpy_scores = self.index._scores_numpy(rows, query, 10)
        self.assertIsNotNone(numpy_scores)
        scalar_scores = self.index._scores_scalar(rows, query, 10)
        self._assert_same_ranking(scalar_scores, numpy_scores or {})

    @unittest.skipUnless(NUMPY is not None, "numpy not installed")
    def test_numpy_matches_scalar_for_all_limit_values(self) -> None:
        rows, query = self._rows(48, 16, seed=13)
        for limit in (0, 1, 3, 48, 100):
            numpy_scores = self.index._scores_numpy(rows, query, limit)
            self.assertIsNotNone(numpy_scores)
            scalar_scores = self.index._scores_scalar(rows, query, limit)
            self._assert_same_ranking(scalar_scores, numpy_scores or {})

    @unittest.skipUnless(NUMPY is not None, "numpy not installed")
    def test_empty_and_zero_queries_return_empty(self) -> None:
        rows, _query = self._rows(40, 8)
        self.assertEqual(self.index._scores_numpy(rows, [], 10), {})
        self.assertEqual(self.index._scores_scalar(rows, [], 10), {})
        zero_query = [0.0] * 8
        self.assertEqual(self.index._scores_numpy(rows, zero_query, 10), {})
        self.assertEqual(self.index._scores_scalar(rows, zero_query, 10), {})

    @unittest.skipUnless(NUMPY is not None, "numpy not installed")
    def test_zero_norm_vectors_are_excluded_like_scalar_path(self) -> None:
        rows, query = self._rows(40, 8)
        rows.append(_row(999, [0.0] * 8))
        numpy_scores = self.index._scores_numpy(rows, query, 50)
        scalar_scores = self.index._scores_scalar(rows, query, 50)
        self.assertIsNotNone(numpy_scores)
        self.assertNotIn("999", numpy_scores or {})
        self._assert_same_ranking(scalar_scores, numpy_scores or {})

    @unittest.skipUnless(NUMPY is not None, "numpy not installed")
    def test_dimension_mismatch_rows_are_skipped(self) -> None:
        rows, query = self._rows(40, 16)
        rows.append(_row(500, [0.5] * 8))
        numpy_scores = self.index._scores_numpy(rows, query, 50)
        scalar_scores = self.index._scores_scalar(rows, query, 50)
        self.assertIsNotNone(numpy_scores)
        self.assertNotIn("500", numpy_scores or {})
        self._assert_same_ranking(scalar_scores, numpy_scores or {})

    @unittest.skipUnless(NUMPY is not None, "numpy not installed")
    def test_nan_vectors_are_excluded_like_scalar_path(self) -> None:
        rows, query = self._rows(40, 8)
        rows.append(_row(501, [float("nan")] * 8))
        numpy_scores = self.index._scores_numpy(rows, query, 50)
        scalar_scores = self.index._scores_scalar(rows, query, 50)
        self.assertIsNotNone(numpy_scores)
        self.assertNotIn("501", numpy_scores or {})
        self._assert_same_ranking(scalar_scores, numpy_scores or {})

    @unittest.skipUnless(NUMPY is not None, "numpy not installed")
    def test_tied_scores_keep_stored_row_order(self) -> None:
        vector = [1.0, 0.0, 0.0, 0.0]
        rows = [_row(5, vector), _row(2, vector), _row(9, vector)]
        query = [1.0, 0.0, 0.0, 0.0]
        with mock.patch.object(embeddings, "_NUMPY_SCORE_MIN_ROWS", 0):
            numpy_scores = dict(self.index._scores_numpy(rows, query, 0) or {})
        scalar_scores = self.index._scores_scalar(rows, query, 0)
        self.assertEqual(list(numpy_scores), ["5", "2", "9"])
        self.assertEqual(list(scalar_scores), ["5", "2", "9"])

    @unittest.skipUnless(NUMPY is not None, "numpy not installed")
    def test_malformed_and_oversized_blobs_signal_fallback(self) -> None:
        query = [1.0] * 8
        malformed = [{"owner_id": "1", "vector": b"\x00\x01", "dim": 8}]
        self.assertIsNone(self.index._scores_numpy(malformed, query, 5))
        oversized = [_row(1, [1.0] * 9, dim=8)]
        self.assertIsNone(self.index._scores_numpy(oversized, query, 5))

    def test_scores_fall_back_when_numpy_unavailable(self) -> None:
        _rows, query = self._rows(40, 8)
        with mock.patch.object(embeddings, "optional_numpy", return_value=None):
            result = self.index.scores(query, "fact", limit=5)
        self.assertEqual(result, {})

    def test_scores_fall_back_when_numpy_scan_declines(self) -> None:
        _rows, query = self._rows(40, 8)
        with mock.patch.object(
            self.index, "_scores_numpy", return_value=None
        ) as decline:
            result = self.index.scores(query, "fact", limit=5)
        decline.assert_called_once()
        self.assertEqual(result, {})

    @unittest.skipUnless(NUMPY is not None, "numpy not installed")
    def test_scores_through_sqlite_matches_scalar_rows(self) -> None:
        rng = random.Random(21)
        dimensions = 16
        for index in range(40):
            vector = [rng.uniform(-1.0, 1.0) for _ in range(dimensions)]
            self.index.upsert("fact", index + 1, vector)
        query = [rng.uniform(-1.0, 1.0) for _ in range(dimensions)]
        rows = self.index._conn.execute(
            "SELECT owner_id, vector, dim FROM embeddings WHERE owner_type = ? AND model = ?",
            ("fact", self.index.model),
        ).fetchall()
        scalar_scores = self.index._scores_scalar(rows, query, 5)
        with mock.patch.object(embeddings, "_NUMPY_SCORE_MIN_ROWS", 0):
            accelerated = self.index.scores(query, "fact", limit=5)
        self._assert_same_ranking(scalar_scores, accelerated)

    @unittest.skipUnless(NUMPY is not None, "numpy not installed")
    def test_numpy_scan_respects_row_threshold(self) -> None:
        rows, query = self._rows(8, 8)
        with mock.patch.object(embeddings, "_NUMPY_SCORE_MIN_ROWS", 32):
            self.assertIsNone(self.index._scores_numpy(rows, query, 5))
        with mock.patch.object(embeddings, "_NUMPY_SCORE_MIN_ROWS", 1):
            self.assertIsNotNone(self.index._scores_numpy(rows, query, 5))

    def test_optional_numpy_is_cached(self) -> None:
        self.assertIs(optional_numpy(), optional_numpy())

    @unittest.skipUnless(NUMPY is not None, "numpy not installed")
    def test_candidate_filter_matches_scalar_rows(self) -> None:
        rng = random.Random(33)
        dimensions = 16
        for index in range(40):
            vector = [rng.uniform(-1.0, 1.0) for _ in range(dimensions)]
            self.index.upsert("fact", index + 1, vector)
        query = [rng.uniform(-1.0, 1.0) for _ in range(dimensions)]
        candidate_ids = [index + 1 for index in range(0, 40, 3)]
        placeholders = ",".join("?" for _ in candidate_ids)
        rows = self.index._conn.execute(
            "SELECT owner_id, vector, dim FROM embeddings "
            "WHERE owner_type = ? AND model = ? AND owner_id IN (" + placeholders + ")",
            ("fact", self.index.model, *[str(item) for item in candidate_ids]),
        ).fetchall()
        scalar_scores = self.index._scores_scalar(rows, query, 5)
        with mock.patch.object(embeddings, "_NUMPY_SCORE_MIN_ROWS", 0):
            accelerated = self.index.scores(
                query,
                "fact",
                candidate_ids=candidate_ids,
                limit=5,
            )
        self._assert_same_ranking(scalar_scores, accelerated)
        self.assertLessEqual(set(accelerated), {str(item) for item in candidate_ids})

    @unittest.skipUnless(NUMPY is not None, "numpy not installed")
    def test_negative_limit_returns_all_positive_scores_like_scalar(self) -> None:
        rows, query = self._rows(40, 8, seed=19)
        numpy_scores = self.index._scores_numpy(rows, query, -3)
        self.assertIsNotNone(numpy_scores)
        scalar_scores = self.index._scores_scalar(rows, query, -3)
        self._assert_same_ranking(scalar_scores, numpy_scores or {})

    @unittest.skipUnless(NUMPY is not None, "numpy not installed")
    def test_dimension_mismatch_state_short_circuits_scores(self) -> None:
        rng = random.Random(41)
        dimensions = 8
        for index in range(40):
            vector = [rng.uniform(-1.0, 1.0) for _ in range(dimensions)]
            self.index.upsert("fact", index + 1, vector)
        query = [rng.uniform(-1.0, 1.0) for _ in range(dimensions)]
        self.assertNotEqual(self.index.scores(query, "fact", limit=5), {})
        with mock.patch.object(self.index, "_dimension_mismatch", True):
            self.assertEqual(self.index.scores(query, "fact", limit=5), {})

    @unittest.skipUnless(NUMPY is not None, "numpy not installed")
    def test_unavailable_numpy_falls_back_with_real_vectors(self) -> None:
        rng = random.Random(43)
        dimensions = 8
        for index in range(40):
            vector = [rng.uniform(-1.0, 1.0) for _ in range(dimensions)]
            self.index.upsert("fact", index + 1, vector)
        query = [rng.uniform(-1.0, 1.0) for _ in range(dimensions)]
        rows = self.index._conn.execute(
            "SELECT owner_id, vector, dim FROM embeddings WHERE owner_type = ? AND model = ?",
            ("fact", self.index.model),
        ).fetchall()
        scalar_scores = self.index._scores_scalar(rows, query, 5)
        self.assertTrue(scalar_scores)
        with mock.patch.object(embeddings, "optional_numpy", return_value=None):
            fallback_scores = self.index.scores(query, "fact", limit=5)
        self._assert_same_ranking(scalar_scores, fallback_scores)

    @unittest.skipUnless(NUMPY is not None, "numpy not installed")
    def test_oversized_blob_falls_back_through_scores(self) -> None:
        rng = random.Random(47)
        dimensions = 8
        for index in range(40):
            vector = [rng.uniform(-1.0, 1.0) for _ in range(dimensions)]
            self.index.upsert("fact", index + 1, vector)
        query = [rng.uniform(-1.0, 1.0) for _ in range(dimensions)]
        # A corrupt/oversized blob: dim says 8 but the payload holds 9 floats.
        # The first 8 values equal the query, so the scalar path truncates to
        # dim and scores a perfect cosine; _scores_numpy must decline and hand
        # the whole scan to that same scalar path.
        self.index.upsert("fact", 999, [*query, 99.0])
        with self.index._conn:
            self.index._conn.execute(
                "UPDATE embeddings SET dim = ? WHERE owner_type = 'fact' "
                "AND owner_id = '999' AND model = ?",
                (dimensions, self.index.model),
            )
        rows = self.index._conn.execute(
            "SELECT owner_id, vector, dim FROM embeddings WHERE owner_type = ? AND model = ?",
            ("fact", self.index.model),
        ).fetchall()
        scalar_scores = self.index._scores_scalar(rows, query, 0)
        with mock.patch.object(embeddings, "_NUMPY_SCORE_MIN_ROWS", 0):
            accelerated = self.index.scores(query, "fact", limit=0)
        self._assert_same_ranking(scalar_scores, accelerated)
        self.assertIn("999", accelerated)

    @unittest.skipUnless(NUMPY is not None, "numpy not installed")
    def test_import_failure_is_cached_as_unavailable(self) -> None:
        import core.accel as accel

        original_numpy = accel._NUMPY
        original_tried = accel._NUMPY_TRIED
        real_import = __import__

        def failing_import(name: str, *args: object, **kwargs: object) -> object:
            if name == "numpy":
                raise ImportError("numpy unavailable for test")
            return real_import(name, *args, **kwargs)

        try:
            accel._NUMPY = None
            accel._NUMPY_TRIED = False
            with mock.patch("builtins.__import__", side_effect=failing_import):
                self.assertIsNone(accel.optional_numpy())
            # Cached: a second call must not retry the import.
            with mock.patch(
                "builtins.__import__",
                side_effect=AssertionError("optional_numpy retried the import"),
            ):
                self.assertIsNone(accel.optional_numpy())
        finally:
            accel._NUMPY = original_numpy
            accel._NUMPY_TRIED = original_tried


if __name__ == "__main__":
    unittest.main()
