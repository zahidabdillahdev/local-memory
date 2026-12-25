"""Lightweight in-memory vector search for local-memory.

The module intentionally stays small and dependency-light: SQLite remains the
source of truth, NumPy is optional and loaded lazily, and no native extension
is required.  Stored vectors keep the existing ``float32`` BLOB layout by
default; ``float16`` and ``int8`` BLOBs are opt-in and carry a tiny header so
old databases continue to decode unchanged.

Search is an exact brute-force scan over a cached, normalized ``float32``
matrix.  The cache is rebuilt on explicit local invalidation and, when SQLite
reports an external change through ``PRAGMA data_version``, only if the
relevant change token says the data actually changed.  Vector math stays in
NumPy (BLAS matrix-vector product); SQL is used only for storage and filtering.
"""

from __future__ import annotations

import math
import sqlite3
import struct
import threading
from array import array
from collections import OrderedDict
from typing import Any, Callable, Iterable, Sequence

try:
    from .accel import optional_numpy
except ImportError:  # direct import from the plugin directory
    from core.accel import optional_numpy

VECTOR_FORMAT_FLOAT32 = "float32"
VECTOR_FORMAT_FLOAT16 = "float16"
VECTOR_FORMAT_INT8 = "int8"
VECTOR_FORMATS = (
    VECTOR_FORMAT_FLOAT32,
    VECTOR_FORMAT_FLOAT16,
    VECTOR_FORMAT_INT8,
)

_VECTOR_MAGIC = b"LMVQ"
_VECTOR_CONTAINER_VERSION = 1
_VECTOR_HEADER = struct.Struct("<4sBBI")
_VECTOR_INT8_SCALE = struct.Struct("<f")
_FORMAT_CODES = {
    1: VECTOR_FORMAT_FLOAT32,
    2: VECTOR_FORMAT_FLOAT16,
    3: VECTOR_FORMAT_INT8,
}
_FORMAT_TO_CODE = {value: key for key, value in _FORMAT_CODES.items()}


def normalize_vector_format(value: Any) -> str:
    """Return a supported storage format name, or raise ``ValueError``."""

    text = str(value or VECTOR_FORMAT_FLOAT32).strip().lower()
    aliases = {
        "f32": VECTOR_FORMAT_FLOAT32,
        "fp32": VECTOR_FORMAT_FLOAT32,
        "f16": VECTOR_FORMAT_FLOAT16,
        "fp16": VECTOR_FORMAT_FLOAT16,
        "half": VECTOR_FORMAT_FLOAT16,
        "i8": VECTOR_FORMAT_INT8,
        "s8": VECTOR_FORMAT_INT8,
        "q8": VECTOR_FORMAT_INT8,
    }
    text = aliases.get(text, text)
    if text not in VECTOR_FORMATS:
        raise ValueError(
            f"unsupported vector format {value!r}; expected one of "
            f"{', '.join(VECTOR_FORMATS)}"
        )
    return text


def _parse_container(blob: Any) -> tuple[str, int, int, float | None] | None:
    """Return ``(format, dimension, payload_offset, scale)`` for new BLOBs."""

    if not isinstance(blob, (bytes, bytearray, memoryview)):
        return None
    if len(blob) < _VECTOR_HEADER.size or bytes(blob[:4]) != _VECTOR_MAGIC:
        return None
    magic, version, code, dim = _VECTOR_HEADER.unpack_from(blob, 0)
    if magic != _VECTOR_MAGIC or version != _VECTOR_CONTAINER_VERSION:
        raise ValueError("unsupported vector container version")
    fmt = _FORMAT_CODES.get(int(code))
    if fmt is None:
        raise ValueError("unsupported vector container format")
    offset = _VECTOR_HEADER.size
    scale: float | None = None
    if fmt == VECTOR_FORMAT_INT8:
        if len(blob) < offset + _VECTOR_INT8_SCALE.size:
            raise ValueError("truncated int8 vector container")
        scale = float(_VECTOR_INT8_SCALE.unpack_from(blob, offset)[0])
        offset += _VECTOR_INT8_SCALE.size
    return fmt, int(dim), offset, scale


def is_container_vector_blob(blob: Any) -> bool:
    return (
        isinstance(blob, (bytes, bytearray, memoryview))
        and len(blob) >= _VECTOR_HEADER.size
        and bytes(blob[:4]) == _VECTOR_MAGIC
    )


def vector_blob_format(blob: Any) -> str:
    """Best-effort storage format for diagnostics and loaders."""

    try:
        parsed = _parse_container(blob)
    except ValueError:
        return "unknown"
    return parsed[0] if parsed is not None else VECTOR_FORMAT_FLOAT32


def encode_vector(values: Sequence[float], fmt: str = VECTOR_FORMAT_FLOAT32) -> bytes:
    """Encode one vector BLOB.

    ``float32`` is byte-for-byte compatible with the historical ``array('f')``
    layout.  ``float16`` and ``int8`` add a small versioned header and are only
    used when a caller explicitly opts in.
    """

    format_name = normalize_vector_format(fmt)
    numbers = [float(value) for value in values]
    dimension = len(numbers)
    if format_name == VECTOR_FORMAT_FLOAT32:
        return array("f", numbers).tobytes()
    if dimension <= 0:
        return b""
    if format_name == VECTOR_FORMAT_FLOAT16:
        payload = struct.pack(f"<{dimension}e", *numbers)
        return (
            _VECTOR_HEADER.pack(
                _VECTOR_MAGIC,
                _VECTOR_CONTAINER_VERSION,
                _FORMAT_TO_CODE[format_name],
                dimension,
            )
            + payload
        )
    max_abs = max((abs(value) for value in numbers), default=0.0)
    scale = (max_abs / 127.0) if max_abs > 0.0 else 0.0
    quantized = array("b")
    for value in numbers:
        if scale <= 0.0:
            quantized.append(0)
        else:
            rounded = int(round(value / scale))
            quantized.append(max(-127, min(127, rounded)))
    return (
        _VECTOR_HEADER.pack(
            _VECTOR_MAGIC,
            _VECTOR_CONTAINER_VERSION,
            _FORMAT_TO_CODE[format_name],
            dimension,
        )
        + _VECTOR_INT8_SCALE.pack(scale)
        + quantized.tobytes()
    )


def decode_vector_list(blob: bytes, dim: int | None = None) -> list[float]:
    """Decode a vector BLOB to a Python float list (stdlib only)."""

    parsed = _parse_container(blob)
    if parsed is None:
        values = array("f")
        values.frombytes(blob)
        result = [float(value) for value in values]
        return result[:dim] if dim else result
    fmt, stored_dim, offset, scale = parsed
    payload = blob[offset:]
    if fmt == VECTOR_FORMAT_FLOAT32:
        values = array("f")
        values.frombytes(payload)
        result = [float(value) for value in values]
    elif fmt == VECTOR_FORMAT_FLOAT16:
        result = [
            float(value)
            for value in struct.unpack(f"<{stored_dim}e", payload)
        ]
    else:
        values = array("b")
        values.frombytes(payload)
        factor = float(scale or 0.0)
        result = [float(value) * factor for value in values]
    target = dim if dim else stored_dim
    return result[:target]


def decode_vector_array(blob: bytes, dim: int | None = None) -> Any:
    """Decode a vector BLOB to a NumPy float32 array, or ``None`` without NumPy."""

    numpy = optional_numpy()
    if numpy is None:
        return None
    parsed = _parse_container(blob)
    if parsed is None:
        values = numpy.frombuffer(blob, dtype=numpy.float32)
        return values[:dim] if dim else values
    fmt, stored_dim, offset, scale = parsed
    payload = blob[offset:]
    if fmt == VECTOR_FORMAT_FLOAT32:
        values = numpy.frombuffer(payload, dtype=numpy.float32)
    elif fmt == VECTOR_FORMAT_FLOAT16:
        values = numpy.frombuffer(payload, dtype="<f2").astype(numpy.float32)
    else:
        values = (
            numpy.frombuffer(payload, dtype=numpy.int8).astype(numpy.float32)
            * numpy.float32(scale or 0.0)
        )
    target = dim if dim else stored_dim
    return values[:target]


class VectorSnapshot:
    """One immutable, normalized matrix and its owner-id mapping."""

    __slots__ = ("ids", "positions", "matrix", "dim")

    def __init__(self, ids: Sequence[Any], matrix: Any, dim: int) -> None:
        numpy = optional_numpy()
        if numpy is None:
            raise RuntimeError("NumPy is required for vector snapshots")
        self.ids = [str(item) for item in ids]
        self.positions = {owner_id: index for index, owner_id in enumerate(self.ids)}
        self.dim = int(dim)
        normalized = numpy.ascontiguousarray(matrix, dtype=numpy.float32)
        if normalized.ndim != 2 or int(normalized.shape[1]) != self.dim:
            raise ValueError("vector matrix shape does not match its dimension")
        if normalized.shape[0]:
            norms = numpy.linalg.norm(normalized, axis=1)
            nonzero = numpy.isfinite(norms) & (norms > 0.0)
            if bool(numpy.any(nonzero)):
                normalized[nonzero] /= norms[nonzero, None]
        self.matrix = normalized

    @property
    def rows(self) -> int:
        return int(self.matrix.shape[0])

    @property
    def matrix_bytes(self) -> int:
        return int(self.matrix.nbytes)

    def search(
        self,
        query_vector: Sequence[float],
        *,
        candidate_ids: Sequence[str | int] | None = None,
        limit: int = 50,
    ) -> dict[str, float]:
        numpy = optional_numpy()
        if (
            numpy is None
            or not query_vector
            or len(query_vector) != self.dim
            or self.rows == 0
        ):
            return {}
        query = numpy.asarray(query_vector, dtype=numpy.float32)
        query_norm = float(numpy.linalg.norm(query))
        if not math.isfinite(query_norm) or query_norm <= 0.0:
            return {}
        query = query / query_norm
        base_indices = None
        if candidate_ids is not None:
            positions = sorted(
                {
                    self.positions[str(owner_id)]
                    for owner_id in candidate_ids
                    if str(owner_id) in self.positions
                }
            )
            if not positions:
                return {}
            base_indices = numpy.asarray(positions, dtype=numpy.intp)
            if base_indices.size < self.rows * 0.5:
                scores = self.matrix[base_indices] @ query
            else:
                scores = (self.matrix @ query)[base_indices]
        else:
            scores = self.matrix @ query
        positive = numpy.flatnonzero(scores > 0.0)
        if positive.size == 0:
            return {}
        positive_scores = scores[positive]
        if limit > 0 and positive.size > limit:
            part = numpy.argpartition(-positive_scores, limit - 1)[:limit]
            threshold = positive_scores[part].min()
            tied = numpy.flatnonzero(positive_scores >= threshold)
            order_values = positive[tied]
            order = order_values[
                numpy.lexsort((order_values, -positive_scores[tied]))
            ][:limit]
        else:
            order = positive[numpy.argsort(-positive_scores, kind="stable")]
            if limit > 0:
                order = order[:limit]
        if base_indices is not None:
            return {
                self.ids[int(base_indices[int(index)])]: float(scores[int(index)])
                for index in order
            }
        return {self.ids[int(index)]: float(scores[int(index)]) for index in order}


class VectorCacheBudgetExceeded(RuntimeError):
    """Raised by a loader when a vector snapshot would exceed its budget."""


class VectorMatrixCache:
    """Small cache of normalized vector snapshots with automatic invalidation."""

    def __init__(
        self,
        conn: sqlite3.Connection,
        *,
        name: str = "vectors",
        lock: threading.RLock | None = None,
        max_snapshots: int = 8,
        max_rows: int | None = None,
        max_bytes: int | None = None,
        change_token: Callable[[], Any] | None = None,
    ) -> None:
        self._conn = conn
        self._name = str(name)
        self._lock = lock or threading.RLock()
        self._max_snapshots = max(1, int(max_snapshots))
        self.max_rows = int(max_rows) if max_rows is not None else None
        self.max_bytes = int(max_bytes) if max_bytes is not None else None
        self._change_token = change_token
        self._change_token_value: Any = None
        self._snapshots: OrderedDict[Any, VectorSnapshot] = OrderedDict()
        self._skipped: dict[Any, int | None] = {}
        self._data_version: int | None = None
        self._generation = 0
        self._hits = 0
        self._misses = 0
        self._builds = 0

    def _read_data_version(self) -> int | None:
        try:
            row = self._conn.execute("PRAGMA data_version").fetchone()
        except sqlite3.Error:
            return None
        return int(row[0]) if row is not None else None

    def _read_change_token(self) -> Any:
        if self._change_token is None:
            return None
        try:
            return self._change_token()
        except Exception:
            return None

    def _refresh_data_version(self) -> None:
        current = self._read_data_version()
        if (
            self._snapshots
            and current is not None
            and self._data_version is not None
            and current != self._data_version
        ):
            token = self._read_change_token()
            if (
                self._change_token is not None
                and token is not None
                and token == self._change_token_value
            ):
                self._data_version = current
                return
            self._snapshots.clear()
            self._skipped.clear()
        self._data_version = current

    def invalidate(self) -> None:
        with self._lock:
            self._generation += 1
            self._snapshots.clear()
            self._skipped.clear()
            self._change_token_value = None
            self._data_version = None

    def has(self, key: Any) -> bool:
        with self._lock:
            self._refresh_data_version()
            return key in self._snapshots

    def get_or_build(
        self,
        key: Any,
        loader: Callable[[], tuple[Sequence[Any], Any] | None],
    ) -> VectorSnapshot | None:
        with self._lock:
            self._refresh_data_version()
            snapshot = self._snapshots.get(key)
            if snapshot is not None:
                self._hits += 1
                self._snapshots.move_to_end(key)
                return snapshot
            if (
                key in self._skipped
                and self._data_version is not None
                and self._skipped[key] == self._data_version
            ):
                return None
            self._misses += 1
            token_before = self._read_change_token()
            try:
                loaded = loader()
            except VectorCacheBudgetExceeded:
                self._skipped[key] = self._data_version
                return None
            if loaded is None:
                return None
            ids, matrix = loaded
            if matrix is None:
                return None
            numpy = optional_numpy()
            if numpy is None:
                return None
            if isinstance(matrix, numpy.ndarray):
                dim = int(matrix.shape[1]) if matrix.ndim == 2 else 0
            else:
                return None
            if dim <= 0:
                return None
            if (
                self.max_rows is not None
                and int(matrix.shape[0]) > self.max_rows
            ) or (
                self.max_bytes is not None
                and int(matrix.nbytes) > self.max_bytes
            ):
                self._skipped[key] = self._data_version
                return None
            snapshot = VectorSnapshot(ids, matrix, dim)
            self._builds += 1
            self._snapshots[key] = snapshot
            if self._change_token is not None:
                self._change_token_value = token_before
            while len(self._snapshots) > self._max_snapshots:
                self._snapshots.popitem(last=False)
            return snapshot

    def search(
        self,
        key: Any,
        loader: Callable[[], tuple[Sequence[Any], Any] | None],
        query_vector: Sequence[float],
        *,
        candidate_ids: Sequence[str | int] | None = None,
        limit: int = 50,
    ) -> dict[str, float] | None:
        snapshot = self.get_or_build(key, loader)
        if snapshot is None:
            return None
        return snapshot.search(
            query_vector, candidate_ids=candidate_ids, limit=limit
        )

    def stats(self) -> dict[str, Any]:
        with self._lock:
            return {
                "name": self._name,
                "hits": self._hits,
                "misses": self._misses,
                "builds": self._builds,
                "generation": self._generation,
                "skipped_keys": len(self._skipped),
                "max_rows": self.max_rows,
                "max_bytes": self.max_bytes,
                "snapshots": [
                    {
                        "rows": snapshot.rows,
                        "dim": snapshot.dim,
                        "matrix_bytes": snapshot.matrix_bytes,
                    }
                    for snapshot in self._snapshots.values()
                ],
            }


class EventChunkFilterSnapshot:
    """Compact metadata used to filter embedded event chunks in memory."""

    _FIELDS = (
        "session_id",
        "role",
        "embedding_model",
        "peer_id",
        "workspace_id",
        "scope_id",
    )

    __slots__ = ("ids", "codes", "maps", "rows", "estimated_bytes")

    def __init__(self, rows: Sequence[Any]) -> None:
        numpy = optional_numpy()
        if numpy is None:
            raise RuntimeError("NumPy is required for metadata snapshots")
        self.rows = len(rows)
        self.ids = numpy.fromiter(
            (int(row["id"]) for row in rows),
            dtype=numpy.int64,
            count=self.rows,
        )
        self.codes: dict[str, Any] = {}
        self.maps: dict[str, dict[str, int]] = {}
        for field in self._FIELDS:
            mapping: dict[str, int] = {}
            values = numpy.empty(self.rows, dtype=numpy.int32)
            for index, row in enumerate(rows):
                text = str(row[field] or "")
                code = mapping.get(text)
                if code is None:
                    code = len(mapping)
                    mapping[text] = code
                values[index] = code
            self.maps[field] = mapping
            self.codes[field] = values
        self.estimated_bytes = int(self.ids.nbytes) + sum(
            int(values.nbytes) for values in self.codes.values()
        ) + sum(
            len(key.encode("utf-8")) + 64
            for mapping in self.maps.values()
            for key in mapping
        )

    def candidate_ids(
        self,
        *,
        session_id: str = "",
        role: str = "",
        embedding_model: str = "",
        peer_id: str = "",
        workspace_id: str = "",
        scope_id: str = "",
        scope_ids: Sequence[str] | None = None,
        all_scopes: bool = False,
        deleted_session_ids: Iterable[str] = (),
    ) -> Any:
        """Return the chunk ids matching the same filters as SQL."""

        numpy = optional_numpy()
        if numpy is None or self.rows == 0:
            return numpy.empty(0, dtype=numpy.int64) if numpy is not None else []

        mask = numpy.ones(self.rows, dtype=bool)

        def apply_exact(field: str, value: Any) -> None:
            nonlocal mask
            if not value:
                return
            code = self.maps[field].get(str(value))
            if code is None:
                mask[:] = False
            else:
                mask &= self.codes[field] == code

        apply_exact("session_id", session_id)
        if role in {"user", "assistant"}:
            apply_exact("role", role)
        apply_exact("embedding_model", embedding_model)
        apply_exact("peer_id", peer_id)
        apply_exact("workspace_id", workspace_id)
        if not all_scopes:
            if scope_ids is not None:
                values = list(
                    dict.fromkeys(str(value or "") for value in scope_ids)
                )
                if not values:
                    mask[:] = False
                else:
                    scope_codes = [
                        self.maps["scope_id"][value]
                        for value in values
                        if value in self.maps["scope_id"]
                    ]
                    if not scope_codes:
                        mask[:] = False
                    else:
                        mask &= numpy.isin(self.codes["scope_id"], scope_codes)
            elif scope_id:
                apply_exact("scope_id", scope_id)
        if deleted_session_ids and bool(numpy.any(mask)):
            deleted_codes = [
                self.maps["session_id"][str(value)]
                for value in deleted_session_ids
                if str(value) in self.maps["session_id"]
            ]
            if deleted_codes:
                mask &= ~numpy.isin(self.codes["session_id"], deleted_codes)
        return self.ids[mask]


class EventChunkMetadataCache:
    """Bounded, invalidating cache for embedded event-chunk filter metadata."""

    def __init__(
        self,
        conn: sqlite3.Connection,
        *,
        name: str = "event_chunk_metadata",
        lock: threading.RLock | None = None,
        max_rows: int = 50_000,
        max_bytes: int = 24 * 1024 * 1024,
    ) -> None:
        self._conn = conn
        self._name = str(name)
        self._lock = lock or threading.RLock()
        self.max_rows = max(1, int(max_rows))
        self.max_bytes = max(1, int(max_bytes))
        self._snapshot: EventChunkFilterSnapshot | None = None
        self._data_version: int | None = None
        self._skipped_version: int | None = None
        self._generation = 0
        self._hits = 0
        self._misses = 0
        self._builds = 0
        self._skipped = False

    def _read_data_version(self) -> int | None:
        try:
            row = self._conn.execute("PRAGMA data_version").fetchone()
        except sqlite3.Error:
            return None
        return int(row[0]) if row is not None else None

    def _refresh_data_version(self) -> None:
        current = self._read_data_version()
        if (
            self._snapshot is not None
            and current is not None
            and self._data_version is not None
            and current != self._data_version
        ):
            self._snapshot = None
            self._skipped_version = None
        self._data_version = current

    def invalidate(self) -> None:
        with self._lock:
            self._generation += 1
            self._snapshot = None
            self._skipped_version = None
            self._data_version = None
            self._skipped = False

    def get_or_build(
        self,
        loader: Callable[[], Sequence[Any] | None],
    ) -> EventChunkFilterSnapshot | None:
        with self._lock:
            self._refresh_data_version()
            if self._snapshot is not None:
                self._hits += 1
                return self._snapshot
            if (
                self._skipped
                and self._skipped_version is not None
                and self._skipped_version == self._data_version
            ):
                return None
            self._misses += 1
            rows = loader()
            if rows is None:
                return None
            if len(rows) > self.max_rows:
                self._skipped = True
                self._skipped_version = self._data_version
                return None
            try:
                snapshot = EventChunkFilterSnapshot(rows)
            except Exception:
                return None
            if snapshot.estimated_bytes > self.max_bytes:
                self._skipped = True
                self._skipped_version = self._data_version
                return None
            self._builds += 1
            self._skipped = False
            self._snapshot = snapshot
            return snapshot

    def stats(self) -> dict[str, Any]:
        with self._lock:
            snapshot = self._snapshot
            return {
                "name": self._name,
                "hits": self._hits,
                "misses": self._misses,
                "builds": self._builds,
                "generation": self._generation,
                "skipped": bool(self._skipped),
                "rows": snapshot.rows if snapshot is not None else 0,
                "estimated_bytes": (
                    snapshot.estimated_bytes if snapshot is not None else 0
                ),
                "max_rows": self.max_rows,
                "max_bytes": self.max_bytes,
            }


def build_vector_matrix(
    rows: Iterable[Any],
    *,
    id_key: str,
    blob_key: str,
    dim_key: str | None = None,
    expected_dim: int,
    strict: bool,
) -> tuple[list[str], Any] | None:
    """Decode SQLite rows into ``(ids, float32 matrix)`` for a cache loader.

    ``strict`` mirrors the historical ``EmbeddingIndex._scores_numpy`` contract:
    a malformed or oversized legacy float32 blob declines the whole cache so
    the caller can keep its scalar parity fallback.  Event-chunk scans have
    always skipped malformed rows individually, so they pass ``strict=False``.
    """

    numpy = optional_numpy()
    if numpy is None:
        return None
    ids: list[str] = []
    vectors: list[Any] = []
    for row in rows:
        blob = row[blob_key]
        if not isinstance(blob, (bytes, bytearray, memoryview)):
            if strict:
                return None
            continue
        try:
            fmt = vector_blob_format(blob)
            if fmt == VECTOR_FORMAT_FLOAT32 and not is_container_vector_blob(blob):
                values = numpy.frombuffer(blob, dtype=numpy.float32)
            else:
                values = decode_vector_array(blob, expected_dim)
            if values is None:
                if strict:
                    return None
                continue
            if dim_key is not None:
                stored_dim = int(row[dim_key] or 0)
                if stored_dim and stored_dim != expected_dim:
                    continue
            if int(values.size) != expected_dim:
                if strict:
                    return None
                continue
            ids.append(str(row[id_key]))
            vectors.append(values)
        except Exception:
            if strict:
                return None
            continue
    if not vectors:
        return ids, numpy.empty((0, expected_dim), dtype=numpy.float32)
    return ids, numpy.vstack(vectors).astype(numpy.float32, copy=False)
