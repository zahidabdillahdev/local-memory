"""SQLite fact store for the local-memory Hermes provider.

Phase 1 is deliberately small: SQLite, FTS5, explicit fact writes, raw turn
events, and no third-party dependencies. Embeddings and LLM extraction are
later phases, not hidden requirements.
"""

from __future__ import annotations

try:
    from .store_admin import StoreAdminMixin
    from .store_common import _DRIFT_SCHEMA_RE as _DRIFT_SCHEMA_RE
    from .store_common import _DRIFT_VERSION_RE as _DRIFT_VERSION_RE
    from .store_common import _DRIFT_VERSION_WORD_RE as _DRIFT_VERSION_WORD_RE
    from .store_common import _NEGATIONS as _NEGATIONS
    from .store_common import _RELATED_SNIPPET_CHARS as _RELATED_SNIPPET_CHARS
    from .store_common import _SECRET_PATTERNS as _SECRET_PATTERNS
    from .store_common import _SPACE_RE as _SPACE_RE
    from .store_common import _SQL_IDENTIFIER_RE as _SQL_IDENTIFIER_RE
    from .store_common import _STOPWORDS as _STOPWORDS
    from .store_common import _WORD_RE as _WORD_RE
    from .store_common import (
        ASSOCIATIVE_RELATION_WEIGHTS as ASSOCIATIVE_RELATION_WEIGHTS,
    )
    from .store_common import CANDIDATE_POOL as CANDIDATE_POOL
    from .store_common import CATEGORIES as CATEGORIES
    from .store_common import DEFAULT_TRUST_TIER as DEFAULT_TRUST_TIER
    from .store_common import DELETED_SESSIONS_SQL as DELETED_SESSIONS_SQL
    from .store_common import DREAM_SCHEMA_SQL as DREAM_SCHEMA_SQL
    from .store_common import EMBEDDING_TABLE_SQL as EMBEDDING_TABLE_SQL
    from .store_common import (
        EVENT_CHUNK_VECTOR_MAX_BYTES as EVENT_CHUNK_VECTOR_MAX_BYTES,
    )
    from .store_common import EVENT_CHUNK_VECTOR_MAX_ROWS as EVENT_CHUNK_VECTOR_MAX_ROWS
    from .store_common import EVOLUTION_LINK_RELATIONS as EVOLUTION_LINK_RELATIONS
    from .store_common import EXPIRY_REASON as EXPIRY_REASON
    from .store_common import FACT_MEMORY_KINDS as FACT_MEMORY_KINDS
    from .store_common import FEEDBACK_SIGNALS as FEEDBACK_SIGNALS
    from .store_common import FEEDBACK_SOURCES as FEEDBACK_SOURCES
    from .store_common import LINK_ORIGINS as LINK_ORIGINS
    from .store_common import LINK_RELATIONS as LINK_RELATIONS
    from .store_common import MAX_FACT_CHARS as MAX_FACT_CHARS
    from .store_common import MAX_LIST_LIMIT as MAX_LIST_LIMIT
    from .store_common import MEMORY_KINDS as MEMORY_KINDS
    from .store_common import OUTCOME_STATUSES as OUTCOME_STATUSES
    from .store_common import PROVENANCE_KINDS as PROVENANCE_KINDS
    from .store_common import SCHEMA_SQL as SCHEMA_SQL
    from .store_common import SCHEMA_VERSION as SCHEMA_VERSION
    from .store_common import TRUST_TIERS as TRUST_TIERS
    from .store_common import TURN_SCHEMA_SQL as TURN_SCHEMA_SQL
    from .store_common import V20_SCHEMA_SQL as V20_SCHEMA_SQL
    from .store_common import V21_SCHEMA_SQL as V21_SCHEMA_SQL
    from .store_common import V22_SCHEMA_SQL as V22_SCHEMA_SQL
    from .store_common import VECTOR_FORMAT_FLOAT32 as VECTOR_FORMAT_FLOAT32
    from .store_common import WAL_AUTOCHECKPOINT_PAGES as WAL_AUTOCHECKPOINT_PAGES
    from .store_common import (
        WAL_JOURNAL_SIZE_LIMIT_BYTES as WAL_JOURNAL_SIZE_LIMIT_BYTES,
    )
    from .store_common import Any as Any
    from .store_common import Callable as Callable
    from .store_common import EventChunkMetadataCache as EventChunkMetadataCache
    from .store_common import Iterable as Iterable
    from .store_common import Iterator as Iterator
    from .store_common import Mapping as Mapping
    from .store_common import Path as Path
    from .store_common import PinnedFactError as PinnedFactError
    from .store_common import SchemaVersionError as SchemaVersionError
    from .store_common import Sequence as Sequence
    from .store_common import VectorCacheBudgetExceeded as VectorCacheBudgetExceeded
    from .store_common import VectorMatrixCache as VectorMatrixCache
    from .store_common import _active_fact_sql as _active_fact_sql
    from .store_common import _clamp as _clamp
    from .store_common import _coerce_schema_version as _coerce_schema_version
    from .store_common import _embedding_prune_summary as _embedding_prune_summary
    from .store_common import _execute_script as _execute_script
    from .store_common import _extract_drift_tokens as _extract_drift_tokens
    from .store_common import _fact_visibility_predicate as _fact_visibility_predicate
    from .store_common import _feedback_modifier as _feedback_modifier
    from .store_common import _fts_query as _fts_query
    from .store_common import _guard_verdict as _guard_verdict
    from .store_common import _link_temporal_predicate as _link_temporal_predicate
    from .store_common import _message_text as _message_text
    from .store_common import _optional_numpy as _optional_numpy
    from .store_common import _recency_score as _recency_score
    from .store_common import _redact_json_value as _redact_json_value
    from .store_common import _related_snippet as _related_snippet
    from .store_common import _safe_sql_identifier as _safe_sql_identifier
    from .store_common import _scope_predicate as _scope_predicate
    from .store_common import anchor_match_score as anchor_match_score
    from .store_common import apply_relative_margin as apply_relative_margin
    from .store_common import build_event_chunks as build_event_chunks
    from .store_common import build_vector_matrix as build_vector_matrix
    from .store_common import bump_embedding_cache_epoch as bump_embedding_cache_epoch
    from .store_common import chunk_embedding_coverage as chunk_embedding_coverage
    from .store_common import classify_temporal_intent as classify_temporal_intent
    from .store_common import configure_connection as configure_connection
    from .store_common import content_hash as content_hash
    from .store_common import cosine as cosine
    from .store_common import datetime as datetime
    from .store_common import decode_vector_array as decode_vector_array
    from .store_common import derive_evidence_metadata as derive_evidence_metadata
    from .store_common import derive_keywords as derive_keywords
    from .store_common import embedding_index_coverage as embedding_index_coverage
    from .store_common import encode_vector as encode_vector
    from .store_common import enqueue_fact_evolution as enqueue_fact_evolution
    from .store_common import evidence_coverage as evidence_coverage
    from .store_common import extract_query_anchors as extract_query_anchors
    from .store_common import fact_evidence_metadata as fact_evidence_metadata
    from .store_common import fact_is_active as fact_is_active
    from .store_common import fact_signal_metadata as fact_signal_metadata
    from .store_common import fact_temporal_score as fact_temporal_score
    from .store_common import fused_rrf as fused_rrf
    from .store_common import harden_database as harden_database
    from .store_common import hashlib as hashlib
    from .store_common import is_container_vector_blob as is_container_vector_blob
    from .store_common import is_historical_query as is_historical_query
    from .store_common import is_indonesian_query as is_indonesian_query
    from .store_common import json as json
    from .store_common import logger as logger
    from .store_common import logging as logging
    from .store_common import looks_like_secret as looks_like_secret
    from .store_common import memory_kind_for_category as memory_kind_for_category
    from .store_common import normalize_link_origin as normalize_link_origin
    from .store_common import normalize_link_relation as normalize_link_relation
    from .store_common import normalize_memory_kind as normalize_memory_kind
    from .store_common import normalize_outcome_status as normalize_outcome_status
    from .store_common import normalize_provenance_kind as normalize_provenance_kind
    from .store_common import normalize_temporal_time as normalize_temporal_time
    from .store_common import normalize_text as normalize_text
    from .store_common import normalize_trust_tier as normalize_trust_tier
    from .store_common import normalize_unicode_text as normalize_unicode_text
    from .store_common import normalize_vector_format as normalize_vector_format
    from .store_common import pack_vector as pack_vector
    from .store_common import passes_signal_gate as passes_signal_gate
    from .store_common import provenance_kind_for_source as provenance_kind_for_source
    from .store_common import query_terms as query_terms
    from .store_common import re as re
    from .store_common import redact_for_storage as redact_for_storage
    from .store_common import redact_secrets as redact_secrets
    from .store_common import redacted_text_has_content as redacted_text_has_content
    from .store_common import select_evidence_rows as select_evidence_rows
    from .store_common import semantic_fallback_admits as semantic_fallback_admits
    from .store_common import sqlite3 as sqlite3
    from .store_common import sqlite_readonly_uri as sqlite_readonly_uri
    from .store_common import stale_skip_reason as stale_skip_reason
    from .store_common import stat as stat
    from .store_common import suggest_rrf_weights as suggest_rrf_weights
    from .store_common import threading as threading
    from .store_common import time as time
    from .store_common import timedelta as timedelta
    from .store_common import timezone as timezone
    from .store_common import unpack_vector as unpack_vector
    from .store_common import utc_now as utc_now
    from .store_common import uuid as uuid
    from .store_facts import StoreFactsMixin
    from .store_graph import StoreGraphMixin
    from .store_schema import StoreSchemaMixin
    from .store_search import StoreSearchMixin
except ImportError:  # direct import from the plugin directory
    from core.store_admin import StoreAdminMixin
    from core.store_common import _DRIFT_SCHEMA_RE as _DRIFT_SCHEMA_RE
    from core.store_common import _DRIFT_VERSION_RE as _DRIFT_VERSION_RE
    from core.store_common import _DRIFT_VERSION_WORD_RE as _DRIFT_VERSION_WORD_RE
    from core.store_common import _NEGATIONS as _NEGATIONS
    from core.store_common import _RELATED_SNIPPET_CHARS as _RELATED_SNIPPET_CHARS
    from core.store_common import _SECRET_PATTERNS as _SECRET_PATTERNS
    from core.store_common import _SPACE_RE as _SPACE_RE
    from core.store_common import _SQL_IDENTIFIER_RE as _SQL_IDENTIFIER_RE
    from core.store_common import _STOPWORDS as _STOPWORDS
    from core.store_common import _WORD_RE as _WORD_RE
    from core.store_common import (
        ASSOCIATIVE_RELATION_WEIGHTS as ASSOCIATIVE_RELATION_WEIGHTS,
    )
    from core.store_common import CANDIDATE_POOL as CANDIDATE_POOL
    from core.store_common import CATEGORIES as CATEGORIES
    from core.store_common import DEFAULT_TRUST_TIER as DEFAULT_TRUST_TIER
    from core.store_common import DELETED_SESSIONS_SQL as DELETED_SESSIONS_SQL
    from core.store_common import DREAM_SCHEMA_SQL as DREAM_SCHEMA_SQL
    from core.store_common import EMBEDDING_TABLE_SQL as EMBEDDING_TABLE_SQL
    from core.store_common import (
        EVENT_CHUNK_VECTOR_MAX_BYTES as EVENT_CHUNK_VECTOR_MAX_BYTES,
    )
    from core.store_common import (
        EVENT_CHUNK_VECTOR_MAX_ROWS as EVENT_CHUNK_VECTOR_MAX_ROWS,
    )
    from core.store_common import EVOLUTION_LINK_RELATIONS as EVOLUTION_LINK_RELATIONS
    from core.store_common import EXPIRY_REASON as EXPIRY_REASON
    from core.store_common import FACT_MEMORY_KINDS as FACT_MEMORY_KINDS
    from core.store_common import FEEDBACK_SIGNALS as FEEDBACK_SIGNALS
    from core.store_common import FEEDBACK_SOURCES as FEEDBACK_SOURCES
    from core.store_common import LINK_ORIGINS as LINK_ORIGINS
    from core.store_common import LINK_RELATIONS as LINK_RELATIONS
    from core.store_common import MAX_FACT_CHARS as MAX_FACT_CHARS
    from core.store_common import MAX_LIST_LIMIT as MAX_LIST_LIMIT
    from core.store_common import MEMORY_KINDS as MEMORY_KINDS
    from core.store_common import OUTCOME_STATUSES as OUTCOME_STATUSES
    from core.store_common import PROVENANCE_KINDS as PROVENANCE_KINDS
    from core.store_common import SCHEMA_SQL as SCHEMA_SQL
    from core.store_common import SCHEMA_VERSION as SCHEMA_VERSION
    from core.store_common import TRUST_TIERS as TRUST_TIERS
    from core.store_common import TURN_SCHEMA_SQL as TURN_SCHEMA_SQL
    from core.store_common import V20_SCHEMA_SQL as V20_SCHEMA_SQL
    from core.store_common import V21_SCHEMA_SQL as V21_SCHEMA_SQL
    from core.store_common import V22_SCHEMA_SQL as V22_SCHEMA_SQL
    from core.store_common import VECTOR_FORMAT_FLOAT32 as VECTOR_FORMAT_FLOAT32
    from core.store_common import WAL_AUTOCHECKPOINT_PAGES as WAL_AUTOCHECKPOINT_PAGES
    from core.store_common import (
        WAL_JOURNAL_SIZE_LIMIT_BYTES as WAL_JOURNAL_SIZE_LIMIT_BYTES,
    )
    from core.store_common import Any as Any
    from core.store_common import Callable as Callable
    from core.store_common import EventChunkMetadataCache as EventChunkMetadataCache
    from core.store_common import Iterable as Iterable
    from core.store_common import Iterator as Iterator
    from core.store_common import Mapping as Mapping
    from core.store_common import Path as Path
    from core.store_common import PinnedFactError as PinnedFactError
    from core.store_common import SchemaVersionError as SchemaVersionError
    from core.store_common import Sequence as Sequence
    from core.store_common import VectorCacheBudgetExceeded as VectorCacheBudgetExceeded
    from core.store_common import VectorMatrixCache as VectorMatrixCache
    from core.store_common import _active_fact_sql as _active_fact_sql
    from core.store_common import _clamp as _clamp
    from core.store_common import _coerce_schema_version as _coerce_schema_version
    from core.store_common import _embedding_prune_summary as _embedding_prune_summary
    from core.store_common import _execute_script as _execute_script
    from core.store_common import _extract_drift_tokens as _extract_drift_tokens
    from core.store_common import (
        _fact_visibility_predicate as _fact_visibility_predicate,
    )
    from core.store_common import _feedback_modifier as _feedback_modifier
    from core.store_common import _fts_query as _fts_query
    from core.store_common import _guard_verdict as _guard_verdict
    from core.store_common import _link_temporal_predicate as _link_temporal_predicate
    from core.store_common import _message_text as _message_text
    from core.store_common import _optional_numpy as _optional_numpy
    from core.store_common import _recency_score as _recency_score
    from core.store_common import _redact_json_value as _redact_json_value
    from core.store_common import _related_snippet as _related_snippet
    from core.store_common import _safe_sql_identifier as _safe_sql_identifier
    from core.store_common import _scope_predicate as _scope_predicate
    from core.store_common import anchor_match_score as anchor_match_score
    from core.store_common import apply_relative_margin as apply_relative_margin
    from core.store_common import build_event_chunks as build_event_chunks
    from core.store_common import build_vector_matrix as build_vector_matrix
    from core.store_common import (
        bump_embedding_cache_epoch as bump_embedding_cache_epoch,
    )
    from core.store_common import chunk_embedding_coverage as chunk_embedding_coverage
    from core.store_common import classify_temporal_intent as classify_temporal_intent
    from core.store_common import configure_connection as configure_connection
    from core.store_common import content_hash as content_hash
    from core.store_common import cosine as cosine
    from core.store_common import datetime as datetime
    from core.store_common import decode_vector_array as decode_vector_array
    from core.store_common import derive_evidence_metadata as derive_evidence_metadata
    from core.store_common import derive_keywords as derive_keywords
    from core.store_common import embedding_index_coverage as embedding_index_coverage
    from core.store_common import encode_vector as encode_vector
    from core.store_common import enqueue_fact_evolution as enqueue_fact_evolution
    from core.store_common import evidence_coverage as evidence_coverage
    from core.store_common import extract_query_anchors as extract_query_anchors
    from core.store_common import fact_evidence_metadata as fact_evidence_metadata
    from core.store_common import fact_is_active as fact_is_active
    from core.store_common import fact_signal_metadata as fact_signal_metadata
    from core.store_common import fact_temporal_score as fact_temporal_score
    from core.store_common import fused_rrf as fused_rrf
    from core.store_common import harden_database as harden_database
    from core.store_common import hashlib as hashlib
    from core.store_common import is_container_vector_blob as is_container_vector_blob
    from core.store_common import is_historical_query as is_historical_query
    from core.store_common import is_indonesian_query as is_indonesian_query
    from core.store_common import json as json
    from core.store_common import logger as logger
    from core.store_common import logging as logging
    from core.store_common import looks_like_secret as looks_like_secret
    from core.store_common import memory_kind_for_category as memory_kind_for_category
    from core.store_common import normalize_link_origin as normalize_link_origin
    from core.store_common import normalize_link_relation as normalize_link_relation
    from core.store_common import normalize_memory_kind as normalize_memory_kind
    from core.store_common import normalize_outcome_status as normalize_outcome_status
    from core.store_common import normalize_provenance_kind as normalize_provenance_kind
    from core.store_common import normalize_temporal_time as normalize_temporal_time
    from core.store_common import normalize_text as normalize_text
    from core.store_common import normalize_trust_tier as normalize_trust_tier
    from core.store_common import normalize_unicode_text as normalize_unicode_text
    from core.store_common import normalize_vector_format as normalize_vector_format
    from core.store_common import pack_vector as pack_vector
    from core.store_common import passes_signal_gate as passes_signal_gate
    from core.store_common import (
        provenance_kind_for_source as provenance_kind_for_source,
    )
    from core.store_common import query_terms as query_terms
    from core.store_common import re as re
    from core.store_common import redact_for_storage as redact_for_storage
    from core.store_common import redact_secrets as redact_secrets
    from core.store_common import redacted_text_has_content as redacted_text_has_content
    from core.store_common import select_evidence_rows as select_evidence_rows
    from core.store_common import semantic_fallback_admits as semantic_fallback_admits
    from core.store_common import sqlite3 as sqlite3
    from core.store_common import sqlite_readonly_uri as sqlite_readonly_uri
    from core.store_common import stale_skip_reason as stale_skip_reason
    from core.store_common import stat as stat
    from core.store_common import suggest_rrf_weights as suggest_rrf_weights
    from core.store_common import threading as threading
    from core.store_common import time as time
    from core.store_common import timedelta as timedelta
    from core.store_common import timezone as timezone
    from core.store_common import unpack_vector as unpack_vector
    from core.store_common import utc_now as utc_now
    from core.store_common import uuid as uuid
    from core.store_facts import StoreFactsMixin
    from core.store_graph import StoreGraphMixin
    from core.store_schema import StoreSchemaMixin
    from core.store_search import StoreSearchMixin


class MemoryStore(
    StoreSchemaMixin,
    StoreFactsMixin,
    StoreSearchMixin,
    StoreGraphMixin,
    StoreAdminMixin,
):
    """One SQLite database, safe to call from the provider's threads."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path).expanduser()
        if not self.db_path.is_absolute():
            self.db_path = self.db_path.resolve()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(
            str(self.db_path), check_same_thread=False, timeout=5.0
        )
        self._turn_vector_cache = VectorMatrixCache(
            self._conn,
            name="event_chunks",
            lock=self._lock,
            max_rows=EVENT_CHUNK_VECTOR_MAX_ROWS,
            max_bytes=EVENT_CHUNK_VECTOR_MAX_BYTES,
        )
        self._turn_metadata_cache = EventChunkMetadataCache(
            self._conn, name="event_chunk_metadata", lock=self._lock
        )
        try:
            self._conn.row_factory = sqlite3.Row
            configure_connection(self._conn, foreign_keys=True)
            with self._lock:
                self._ensure_schema()
            harden_database(self.db_path)
        except BaseException:
            # Never leak an open handle when a locked/read-only/corrupt DB or
            # a failed migration aborts construction.
            try:
                self._conn.close()
            except Exception:
                pass
            raise

    _REQUIRED_TABLES = frozenset(
        {
            "meta",
            "schema_migrations",
            "facts",
            "facts_fts",
            "events",
            "observations",
            "jobs",
            "embeddings",
            "fact_links",
            "fact_outcomes",
            "dream_runs",
            "pipeline_runs",
            "session_learnings",
            "session_learning_watermarks",
            "conflict_resolutions",
            "retrieval_feedback",
        }
    )


class ReadOnlyStore:
    """Read-only SQLite view for operator inspection and dry runs.

    Opens ``mode=ro`` with ``query_only=ON`` and deliberately skips WAL
    switching, schema migration, and permission hardening. Missing databases
    raise ``sqlite3.OperationalError``/``OSError`` for callers to report.
    """

    _read_only = True

    def __init__(self, db_path: str | Path, *, timeout: float = 2.0) -> None:
        self.db_path = Path(db_path).expanduser()
        if not self.db_path.is_absolute():
            self.db_path = self.db_path.resolve()
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(
            sqlite_readonly_uri(self.db_path), uri=True, timeout=float(timeout)
        )
        try:
            self._conn.row_factory = sqlite3.Row
            self._conn.execute("PRAGMA query_only=ON")
            self._conn.execute(f"PRAGMA busy_timeout={int(max(1.0, timeout) * 1000)}")
        except BaseException:
            try:
                self._conn.close()
            except Exception:
                pass
            raise

    _table_exists = MemoryStore._table_exists
    schema_version = MemoryStore.schema_version
    database_overview = MemoryStore.database_overview
    get_meta = MemoryStore.get_meta
    evolution_health = MemoryStore.evolution_health
    scope_stats = MemoryStore.scope_stats
    _fts_identity_counts = MemoryStore._fts_identity_counts
    _fill_scope_facts = MemoryStore._fill_scope_facts
    _decorate_outcomes = MemoryStore._decorate_outcomes
    list_active_facts = MemoryStore.list_active_facts
    list_observations = MemoryStore.list_observations
    list_conflicting_observations = MemoryStore.list_conflicting_observations
    list_session_learnings = MemoryStore.list_session_learnings
    count_active_facts = MemoryStore.count_active_facts
    count_observations = MemoryStore.count_observations
    count_session_learnings = MemoryStore.count_session_learnings
    get_fact = MemoryStore.get_fact
    get_fact_any_state = MemoryStore.get_fact_any_state
    get_observation = MemoryStore.get_observation
    find_exact_active_facts = MemoryStore.find_exact_active_facts
    find_link_between = MemoryStore.find_link_between
    revalidate_observation_conflicts = MemoryStore.revalidate_observation_conflicts
    merge_pending_observation = MemoryStore.merge_pending_observation
    drift_audit = MemoryStore.drift_audit
    _fts_search = MemoryStore._fts_search
    feedback_summary = MemoryStore.feedback_summary
    conflict_resolutions_for_fact = MemoryStore.conflict_resolutions_for_fact
    dangling_provenance_preview = MemoryStore.dangling_provenance_preview

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> "ReadOnlyStore":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def compact_dry_run(
        self,
        *,
        embedding_model: str = "",
        prune_stale_embeddings: bool = False,
    ) -> dict[str, Any]:
        """Return what compact would do without opening a write handle."""

        def total_bytes() -> int:
            size = 0
            for suffix in ("", "-wal", "-shm"):
                try:
                    size += int(Path(str(self.db_path) + suffix).stat().st_size)
                except OSError:
                    pass
            return size

        before = total_bytes()
        try:
            wal_size = int(Path(str(self.db_path) + "-wal").stat().st_size)
        except OSError:
            wal_size = 0
        overview = self.database_overview(embedding_model=embedding_model)
        health = overview["health"]
        coverage = overview["retrieval"]["embedding_coverage_detail"]
        prune = _embedding_prune_summary(coverage, embedding_model)
        return {
            "ok": True,
            "dry_run": True,
            "before_bytes": before,
            "after_bytes": before,
            "saved_bytes": 0,
            "wal_bytes_before": wal_size,
            "wal_bytes_after": wal_size,
            "wal_bytes": wal_size,
            "wal_truncated": False,
            "wal_checkpoint": {},
            "orphaned_embeddings": int(health["orphaned_embeddings"]),
            "orphaned_embeddings_removed": 0,
            **prune,
            "stale_embedding_vectors_removed": 0,
            "stale_embedding_vectors_would_remove": (
                int(prune["stale_embedding_vectors"])
                if prune_stale_embeddings
                and prune["stale_embedding_prune_eligible"]
                else 0
            ),
            "stale_embedding_prune_requested": bool(prune_stale_embeddings),
            "fts_optimized": 0,
            "fts_rebuild_recommended": bool(
                int(health.get("fts_missing_rows", 0))
                or int(health.get("fts_orphan_rows", 0))
            ),
            "vacuumed": False,
            "errors": [],
            "warnings": [],
        }


def revalidate_observation_conflicts(
    store: Any,
    *,
    apply: bool = False,
    include_unannotated: bool = True,
    peer_id: str = "",
    workspace_id: str = "",
    scope_id: str = "",
    scope_ids: Sequence[str] | None = None,
    all_scopes: bool = False,
    max_candidates: int | None = None,
) -> dict[str, Any]:
    """Module-level alias for :func:`core.extraction.revalidate_observation_conflicts`."""

    try:
        from .extraction import revalidate_observation_conflicts as _impl
    except ImportError:  # direct import from the plugin directory
        from core.extraction import revalidate_observation_conflicts as _impl
    return _impl(
        store,
        apply=apply,
        include_unannotated=include_unannotated,
        peer_id=peer_id,
        workspace_id=workspace_id,
        scope_id=scope_id,
        scope_ids=scope_ids,
        all_scopes=all_scopes,
        max_candidates=max_candidates,
    )
