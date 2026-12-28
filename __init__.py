"""Hermes memory provider: local SQLite facts with FTS5 recall.

Phase 1 stores explicit facts and a redacted raw turn log. Phase 2 adds FTS5
event recall, session summaries, and an optional end-of-session LLM summary.
It still requires no vector database or cloud service.
"""

from __future__ import annotations

try:
    from .core.provider_common import _ACTIVE_READY_MESSAGE as _ACTIVE_READY_MESSAGE
    from .core.provider_common import _NOISE_TURN_RE as _NOISE_TURN_RE
    from .core.provider_common import _PLUGIN_VERSION as _PLUGIN_VERSION
    from .core.provider_common import _TURN_MESSAGE_MAX_CHARS as _TURN_MESSAGE_MAX_CHARS
    from .core.provider_common import CATEGORIES as CATEGORIES
    from .core.provider_common import CONFIG_FILENAME as CONFIG_FILENAME
    from .core.provider_common import DEFAULT_CONFIG as DEFAULT_CONFIG
    from .core.provider_common import (
        DEFAULT_GLOBAL_CATEGORIES as DEFAULT_GLOBAL_CATEGORIES,
    )
    from .core.provider_common import (
        DEFAULT_PROJECT_CATEGORIES as DEFAULT_PROJECT_CATEGORIES,
    )
    from .core.provider_common import (
        DUPLICATE_IMPORTANCE_BUMP as DUPLICATE_IMPORTANCE_BUMP,
    )
    from .core.provider_common import EXTRACTION_INSTRUCTIONS as EXTRACTION_INSTRUCTIONS
    from .core.provider_common import EXTRACTION_SCHEMA as EXTRACTION_SCHEMA
    from .core.provider_common import (
        MAX_HISTORICAL_PREFETCH_FACTS as MAX_HISTORICAL_PREFETCH_FACTS,
    )
    from .core.provider_common import MEM0_INSTRUCTIONS as MEM0_INSTRUCTIONS
    from .core.provider_common import MEM0_SCHEMA as MEM0_SCHEMA
    from .core.provider_common import OUTCOME_STATUSES as OUTCOME_STATUSES
    from .core.provider_common import PROVIDER_NAME as PROVIDER_NAME
    from .core.provider_common import UNTRUSTED_HEADER as UNTRUSTED_HEADER
    from .core.provider_common import Any as Any
    from .core.provider_common import Callable as Callable
    from .core.provider_common import ConflictDetector as ConflictDetector
    from .core.provider_common import Consolidator as Consolidator
    from .core.provider_common import Distiller as Distiller
    from .core.provider_common import DistillOptions as DistillOptions
    from .core.provider_common import Dreamer as Dreamer
    from .core.provider_common import EmbeddingIndex as EmbeddingIndex
    from .core.provider_common import EmbeddingTimeoutError as EmbeddingTimeoutError
    from .core.provider_common import JobWorker as JobWorker
    from .core.provider_common import MemoryProvider as MemoryProvider
    from .core.provider_common import MemoryStore as MemoryStore
    from .core.provider_common import ObservationResolver as ObservationResolver
    from .core.provider_common import Optional as Optional
    from .core.provider_common import Path as Path
    from .core.provider_common import PinnedFactError as PinnedFactError
    from .core.provider_common import RecallStatus as RecallStatus
    from .core.provider_common import ScopeContext as ScopeContext
    from .core.provider_common import SessionRecall as SessionRecall
    from .core.provider_common import _arg_bool as _arg_bool
    from .core.provider_common import _coerce_bool as _coerce_bool
    from .core.provider_common import _coerce_config as _coerce_config
    from .core.provider_common import _coerce_string_list as _coerce_string_list
    from .core.provider_common import _config_path as _config_path
    from .core.provider_common import _display_path as _display_path
    from .core.provider_common import _error as _error
    from .core.provider_common import _error_meta as _error_meta
    from .core.provider_common import (
        _is_compressed_summary_message as _is_compressed_summary_message,
    )
    from .core.provider_common import _is_noise_turn_text as _is_noise_turn_text
    from .core.provider_common import _json as _json
    from .core.provider_common import _load_config as _load_config
    from .core.provider_common import _resolve_db_path as _resolve_db_path
    from .core.provider_common import _split_turn_text as _split_turn_text
    from .core.provider_common import apply_mem0_decisions as apply_mem0_decisions
    from .core.provider_common import (
        apply_relative_score_floor as apply_relative_score_floor,
    )
    from .core.provider_common import backup_if_due as backup_if_due
    from .core.provider_common import backup_status as backup_status
    from .core.provider_common import build_embedder as build_embedder
    from .core.provider_common import build_extraction_input as build_extraction_input
    from .core.provider_common import build_mem0_input as build_mem0_input
    from .core.provider_common import build_prefetch_block as build_prefetch_block
    from .core.provider_common import build_summary as build_summary
    from .core.provider_common import cap_extraction_input as cap_extraction_input
    from .core.provider_common import category_for_type as category_for_type
    from .core.provider_common import clamp_event_chars as clamp_event_chars
    from .core.provider_common import (
        classify_temporal_intent as classify_temporal_intent,
    )
    from .core.provider_common import clean_messages as clean_messages
    from .core.provider_common import datetime as datetime
    from .core.provider_common import enqueue_fact_evolution as enqueue_fact_evolution
    from .core.provider_common import evidence_span as evidence_span
    from .core.provider_common import evolve_fact_links as evolve_fact_links
    from .core.provider_common import extract_candidates as extract_candidates
    from .core.provider_common import fact_is_active as fact_is_active
    from .core.provider_common import (
        filter_profile_for_prefetch as filter_profile_for_prefetch,
    )
    from .core.provider_common import import_builtin_memories as import_builtin_memories
    from .core.provider_common import importlib as importlib
    from .core.provider_common import is_isolated_scope as is_isolated_scope
    from .core.provider_common import is_profile_query as is_profile_query
    from .core.provider_common import is_trivial_prompt as is_trivial_prompt
    from .core.provider_common import isolated_session_scope as isolated_session_scope
    from .core.provider_common import json as json
    from .core.provider_common import load_raw_config as load_raw_config
    from .core.provider_common import logger as logger
    from .core.provider_common import logging as logging
    from .core.provider_common import looks_like_secret as looks_like_secret
    from .core.provider_common import (
        normalize_embedding_provider as normalize_embedding_provider,
    )
    from .core.provider_common import normalize_preset_config as normalize_preset_config
    from .core.provider_common import normalize_scope_id as normalize_scope_id
    from .core.provider_common import normalize_temporal_time as normalize_temporal_time
    from .core.provider_common import normalize_text as normalize_text
    from .core.provider_common import parse_extraction_result as parse_extraction_result
    from .core.provider_common import parse_mem0_decisions as parse_mem0_decisions
    from .core.provider_common import promote_fact_to_builtin as promote_fact_to_builtin
    from .core.provider_common import promotion_available as promotion_available
    from .core.provider_common import query_terms as query_terms
    from .core.provider_common import re as re
    from .core.provider_common import read_scope_ids as read_scope_ids
    from .core.provider_common import record_stage as record_stage
    from .core.provider_common import redact_for_storage as redact_for_storage
    from .core.provider_common import redact_secrets as redact_secrets
    from .core.provider_common import (
        redacted_text_has_content as redacted_text_has_content,
    )
    from .core.provider_common import replace as replace
    from .core.provider_common import resolve_backup_dir as resolve_backup_dir
    from .core.provider_common import resolve_hermes_home as resolve_hermes_home
    from .core.provider_common import resolve_scope as resolve_scope
    from .core.provider_common import resolve_secret_value as resolve_secret_value
    from .core.provider_common import route_scope as route_scope
    from .core.provider_common import run_lifecycle as run_lifecycle
    from .core.provider_common import save_user_config_keys as save_user_config_keys
    from .core.provider_common import scope_label as scope_label
    from .core.provider_common import select_facts as select_facts
    from .core.provider_common import session_kind as session_kind
    from .core.provider_common import should_extract_turn as should_extract_turn
    from .core.provider_common import spawn_context_thread as spawn_context_thread
    from .core.provider_common import sqlite3 as sqlite3
    from .core.provider_common import (
        stage_from_consolidation as stage_from_consolidation,
    )
    from .core.provider_common import stage_from_dream as stage_from_dream
    from .core.provider_common import summarize_with_llm as summarize_with_llm
    from .core.provider_common import target_for_fact as target_for_fact
    from .core.provider_common import threading as threading
    from .core.provider_common import time as time
    from .core.provider_common import timedelta as timedelta
    from .core.provider_common import timezone as timezone
    from .core.provider_common import title_from_messages as title_from_messages
    from .core.provider_common import utc_now as utc_now
    from .core.provider_common import uuid as uuid
    from .core.provider_config import ProviderConfigMixin
    from .core.provider_tool_schemas import ProviderToolSchemasMixin
    from .core.provider_tools_admin import ProviderAdminToolsMixin
    from .core.provider_tools_facts import ProviderFactsToolsMixin
    from .core.provider_tools_retrieval import ProviderRetrievalToolsMixin
    from .core.provider_tools_review import ProviderReviewToolsMixin
except ImportError:  # direct import from the plugin directory
    from core.provider_common import _ACTIVE_READY_MESSAGE as _ACTIVE_READY_MESSAGE
    from core.provider_common import _NOISE_TURN_RE as _NOISE_TURN_RE
    from core.provider_common import _PLUGIN_VERSION as _PLUGIN_VERSION
    from core.provider_common import _TURN_MESSAGE_MAX_CHARS as _TURN_MESSAGE_MAX_CHARS
    from core.provider_common import CATEGORIES as CATEGORIES
    from core.provider_common import CONFIG_FILENAME as CONFIG_FILENAME
    from core.provider_common import DEFAULT_CONFIG as DEFAULT_CONFIG
    from core.provider_common import (
        DEFAULT_GLOBAL_CATEGORIES as DEFAULT_GLOBAL_CATEGORIES,
    )
    from core.provider_common import (
        DEFAULT_PROJECT_CATEGORIES as DEFAULT_PROJECT_CATEGORIES,
    )
    from core.provider_common import (
        DUPLICATE_IMPORTANCE_BUMP as DUPLICATE_IMPORTANCE_BUMP,
    )
    from core.provider_common import EXTRACTION_INSTRUCTIONS as EXTRACTION_INSTRUCTIONS
    from core.provider_common import EXTRACTION_SCHEMA as EXTRACTION_SCHEMA
    from core.provider_common import (
        MAX_HISTORICAL_PREFETCH_FACTS as MAX_HISTORICAL_PREFETCH_FACTS,
    )
    from core.provider_common import MEM0_INSTRUCTIONS as MEM0_INSTRUCTIONS
    from core.provider_common import MEM0_SCHEMA as MEM0_SCHEMA
    from core.provider_common import OUTCOME_STATUSES as OUTCOME_STATUSES
    from core.provider_common import PROVIDER_NAME as PROVIDER_NAME
    from core.provider_common import UNTRUSTED_HEADER as UNTRUSTED_HEADER
    from core.provider_common import Any as Any
    from core.provider_common import Callable as Callable
    from core.provider_common import ConflictDetector as ConflictDetector
    from core.provider_common import Consolidator as Consolidator
    from core.provider_common import Distiller as Distiller
    from core.provider_common import DistillOptions as DistillOptions
    from core.provider_common import Dreamer as Dreamer
    from core.provider_common import EmbeddingIndex as EmbeddingIndex
    from core.provider_common import EmbeddingTimeoutError as EmbeddingTimeoutError
    from core.provider_common import JobWorker as JobWorker
    from core.provider_common import MemoryProvider as MemoryProvider
    from core.provider_common import MemoryStore as MemoryStore
    from core.provider_common import ObservationResolver as ObservationResolver
    from core.provider_common import Optional as Optional
    from core.provider_common import Path as Path
    from core.provider_common import PinnedFactError as PinnedFactError
    from core.provider_common import RecallStatus as RecallStatus
    from core.provider_common import ScopeContext as ScopeContext
    from core.provider_common import SessionRecall as SessionRecall
    from core.provider_common import _arg_bool as _arg_bool
    from core.provider_common import _coerce_bool as _coerce_bool
    from core.provider_common import _coerce_config as _coerce_config
    from core.provider_common import _coerce_string_list as _coerce_string_list
    from core.provider_common import _config_path as _config_path
    from core.provider_common import _display_path as _display_path
    from core.provider_common import _error as _error
    from core.provider_common import _error_meta as _error_meta
    from core.provider_common import (
        _is_compressed_summary_message as _is_compressed_summary_message,
    )
    from core.provider_common import _is_noise_turn_text as _is_noise_turn_text
    from core.provider_common import _json as _json
    from core.provider_common import _load_config as _load_config
    from core.provider_common import _resolve_db_path as _resolve_db_path
    from core.provider_common import _split_turn_text as _split_turn_text
    from core.provider_common import apply_mem0_decisions as apply_mem0_decisions
    from core.provider_common import (
        apply_relative_score_floor as apply_relative_score_floor,
    )
    from core.provider_common import backup_if_due as backup_if_due
    from core.provider_common import backup_status as backup_status
    from core.provider_common import build_embedder as build_embedder
    from core.provider_common import build_extraction_input as build_extraction_input
    from core.provider_common import build_mem0_input as build_mem0_input
    from core.provider_common import build_prefetch_block as build_prefetch_block
    from core.provider_common import build_summary as build_summary
    from core.provider_common import cap_extraction_input as cap_extraction_input
    from core.provider_common import category_for_type as category_for_type
    from core.provider_common import clamp_event_chars as clamp_event_chars
    from core.provider_common import (
        classify_temporal_intent as classify_temporal_intent,
    )
    from core.provider_common import clean_messages as clean_messages
    from core.provider_common import datetime as datetime
    from core.provider_common import enqueue_fact_evolution as enqueue_fact_evolution
    from core.provider_common import evidence_span as evidence_span
    from core.provider_common import evolve_fact_links as evolve_fact_links
    from core.provider_common import extract_candidates as extract_candidates
    from core.provider_common import fact_is_active as fact_is_active
    from core.provider_common import (
        filter_profile_for_prefetch as filter_profile_for_prefetch,
    )
    from core.provider_common import import_builtin_memories as import_builtin_memories
    from core.provider_common import importlib as importlib
    from core.provider_common import is_isolated_scope as is_isolated_scope
    from core.provider_common import is_profile_query as is_profile_query
    from core.provider_common import is_trivial_prompt as is_trivial_prompt
    from core.provider_common import isolated_session_scope as isolated_session_scope
    from core.provider_common import json as json
    from core.provider_common import load_raw_config as load_raw_config
    from core.provider_common import logger as logger
    from core.provider_common import logging as logging
    from core.provider_common import looks_like_secret as looks_like_secret
    from core.provider_common import (
        normalize_embedding_provider as normalize_embedding_provider,
    )
    from core.provider_common import normalize_preset_config as normalize_preset_config
    from core.provider_common import normalize_scope_id as normalize_scope_id
    from core.provider_common import normalize_temporal_time as normalize_temporal_time
    from core.provider_common import normalize_text as normalize_text
    from core.provider_common import parse_extraction_result as parse_extraction_result
    from core.provider_common import parse_mem0_decisions as parse_mem0_decisions
    from core.provider_common import promote_fact_to_builtin as promote_fact_to_builtin
    from core.provider_common import promotion_available as promotion_available
    from core.provider_common import query_terms as query_terms
    from core.provider_common import re as re
    from core.provider_common import read_scope_ids as read_scope_ids
    from core.provider_common import record_stage as record_stage
    from core.provider_common import redact_for_storage as redact_for_storage
    from core.provider_common import redact_secrets as redact_secrets
    from core.provider_common import (
        redacted_text_has_content as redacted_text_has_content,
    )
    from core.provider_common import replace as replace
    from core.provider_common import resolve_backup_dir as resolve_backup_dir
    from core.provider_common import resolve_hermes_home as resolve_hermes_home
    from core.provider_common import resolve_scope as resolve_scope
    from core.provider_common import resolve_secret_value as resolve_secret_value
    from core.provider_common import route_scope as route_scope
    from core.provider_common import run_lifecycle as run_lifecycle
    from core.provider_common import save_user_config_keys as save_user_config_keys
    from core.provider_common import scope_label as scope_label
    from core.provider_common import select_facts as select_facts
    from core.provider_common import session_kind as session_kind
    from core.provider_common import should_extract_turn as should_extract_turn
    from core.provider_common import spawn_context_thread as spawn_context_thread
    from core.provider_common import sqlite3 as sqlite3
    from core.provider_common import (
        stage_from_consolidation as stage_from_consolidation,
    )
    from core.provider_common import stage_from_dream as stage_from_dream
    from core.provider_common import summarize_with_llm as summarize_with_llm
    from core.provider_common import target_for_fact as target_for_fact
    from core.provider_common import threading as threading
    from core.provider_common import time as time
    from core.provider_common import timedelta as timedelta
    from core.provider_common import timezone as timezone
    from core.provider_common import title_from_messages as title_from_messages
    from core.provider_common import utc_now as utc_now
    from core.provider_common import uuid as uuid
    from core.provider_config import ProviderConfigMixin
    from core.provider_tool_schemas import ProviderToolSchemasMixin
    from core.provider_tools_admin import ProviderAdminToolsMixin
    from core.provider_tools_facts import ProviderFactsToolsMixin
    from core.provider_tools_retrieval import ProviderRetrievalToolsMixin
    from core.provider_tools_review import ProviderReviewToolsMixin


# Release metadata source of truth scanned by doctor's release:metadata check.
_PLUGIN_VERSION = "1.5.0"


class LocalMemoryProvider(
    ProviderFactsToolsMixin,
    ProviderRetrievalToolsMixin,
    ProviderReviewToolsMixin,
    ProviderAdminToolsMixin,
    ProviderToolSchemasMixin,
    ProviderConfigMixin,
    MemoryProvider,
):
    """Local SQLite memory provider for Hermes."""

    pre_compress_checkpoint_api_version = 2

    def __init__(self, ctx: Any = None) -> None:
        self._ctx = ctx
        self._store: Optional[MemoryStore] = None
        self._sessions: Optional[SessionRecall] = None
        self._home: Optional[Path] = None
        self._session_id = ""
        self._active_session_ids: set[str] = set()
        self._session_started = ""
        self._primary = True
        self._config: dict[str, Any] = dict(DEFAULT_CONFIG)
        self._last_recall_count = 0
        self._backfill_thread: Any = None
        self._embedding_thread: Any = None
        self._peer_id = "local-user"
        self._workspace_id = "hermes"
        self._scope_id = ""
        self._active_scope = ""
        self._scope_context = ScopeContext(None, None, "global")
        self._scope_auto_resolved = False
        self._embedder: Any = None
        self._embedding_index: Optional[EmbeddingIndex] = None
        self._embedding_failures = 0
        self._embedding_circuit_open_until = 0.0
        self._embedding_last_error = ""
        self._embedding_lock = threading.Lock()
        self._llm: Any = None
        self._job_worker: Optional[JobWorker] = None
        self._resolver: Optional[ObservationResolver] = None
        self._turn_memory_written = False
        self._stopping = threading.Event()
        self._embedding_workers_lock = threading.Lock()
        self._embedding_workers: set[threading.Thread] = set()
        self._embedding_slots: threading.BoundedSemaphore | None = None
        # Lifecycle invariant: no SQLite resource (_store, _sessions,
        # _embedding_index) is closed while a background worker that may use
        # it is still running.  _stop_workers() joins workers first (never
        # holding _lifecycle_lock), then _close_resources() (always holding
        # _lifecycle_lock) closes the handles.  Worker bodies never take
        # _lifecycle_lock, so there is no lock-order inversion.  Job-worker
        # stop() runs outside the lock so a slow in-flight job cannot block
        # another thread waiting to shut down.
        self._lifecycle_lock = threading.RLock()

    def _stop_workers(self) -> bool:
        # Stop and join every background worker that may touch SQLite
        # resources.  Callers must not hold _lifecycle_lock: worker bodies
        # do not take the lock, but a late worker may still be running when
        # stop() returns False, and _close_resources() must not run under
        # the lock at the same time as an in-flight worker.
        self._stopping.set()
        wait_seconds = max(
            1.0, float(self._config.get("shutdown_wait_seconds", 30))
        )
        deadline = time.monotonic() + wait_seconds

        def remaining() -> float:
            return max(0.1, deadline - time.monotonic())

        job_worker_stopped = True
        if self._job_worker is not None:
            job_worker_stopped = self._job_worker.stop(timeout=remaining())
            if job_worker_stopped:
                self._job_worker = None
            else:
                # Keep the worker object and its store alive; dropping the
                # reference would make a still-running job invisible to the
                # next shutdown and allow a use-after-close.
                logger.warning(
                    "local-memory: job worker did not stop; "
                    "keeping its store open for the in-flight job"
                )

        alive: list[threading.Thread] = []
        for attr in ("_embedding_thread", "_backfill_thread"):
            thread = getattr(self, attr)
            if thread is None:
                continue
            thread.join(timeout=remaining())
            if thread.is_alive():
                alive.append(thread)
            else:
                setattr(self, attr, None)

        with self._embedding_workers_lock:
            workers = list(self._embedding_workers)
        for thread in workers:
            if thread.is_alive():
                thread.join(timeout=remaining())
        still_alive = [thread for thread in workers if thread.is_alive()]
        with self._embedding_workers_lock:
            # Drop completed threads but never a live one.  New registrations
            # are blocked by _stopping while this runs.
            self._embedding_workers = {
                thread
                for thread in self._embedding_workers
                if thread.is_alive()
            }

        if alive or still_alive:
            logger.warning(
                "local-memory: %s background thread(s) still alive after "
                "%.1fs shutdown; leaving shared resources open",
                len(alive) + len(still_alive),
                wait_seconds,
            )
        return job_worker_stopped and not alive and not still_alive

    def _close_resources(self) -> None:
        # Must be called with _lifecycle_lock held and only after
        # _stop_workers() reported every worker stopped.  Handles are closed
        # in reverse dependency order: embedding index, embedder executor,
        # sessions, store.  The shared HF model cache stays loaded so a
        # later session does not reload torch; only the per-instance
        # executor is shut down (idempotently, without waiting).
        if self._embedding_index is not None:
            self._embedding_index.close()
            self._embedding_index = None
        if self._embedder is not None:
            closer = getattr(self._embedder, "close", None)
            if callable(closer):
                try:
                    closer()
                except Exception:
                    logger.debug("local-memory: embedder close failed", exc_info=True)
        if self._sessions is not None:
            self._sessions.close()
            self._sessions = None
        if self._store is not None:
            self._store.close()
            self._store = None

    @classmethod
    def for_preview(
        cls,
        *,
        home: str | Path,
        db_path: str | Path,
        config: dict[str, Any],
        session_id: str = "",
        scope_id: str | None = None,
        peer_id: str | None = None,
        workspace_id: str | None = None,
    ) -> "LocalMemoryProvider":
        """Build a no-worker provider for read-only CLI/TUI previews."""

        provider = cls()
        provider._home = Path(home).expanduser()
        provider._config = dict(config)
        provider._store = MemoryStore(Path(db_path))
        provider._sessions = SessionRecall(
            provider._store.db_path, store=provider._store
        )
        provider._session_id = str(session_id or "")
        provider._active_session_ids = (
            {provider._session_id} if provider._session_id else set()
        )
        provider._session_started = utc_now()
        provider._primary = True
        provider._peer_id = str(
            peer_id
            or config.get("peer_id")
            or "local-user"
        ).strip() or "local-user"
        provider._workspace_id = str(
            workspace_id
            or config.get("workspace_id")
            or "hermes"
        ).strip() or "hermes"
        configured_scope = str(config.get("scope_id") or "").strip()
        provider._scope_id = normalize_scope_id(
            scope_id if scope_id is not None else configured_scope
        )
        provider._active_scope = provider._scope_id
        provider._scope_auto_resolved = False
        provider._scope_context = ScopeContext(None, None, "preview")
        provider._embedder = build_embedder(
            provider._config, hermes_home=str(provider._home)
        )
        provider._embedding_index = (
            EmbeddingIndex(provider._store.db_path, provider._embedder)
            if provider._embedder is not None
            else None
        )
        provider._embedding_lock = threading.Lock()
        provider._embedding_slots = threading.BoundedSemaphore(
            max(1, int(provider._config.get("embedding_concurrency", 4)))
        )
        provider._embedding_workers = set()
        provider._embedding_failures = 0
        provider._embedding_circuit_open_until = 0.0
        provider._embedding_last_error = ""
        provider._llm = None
        provider._last_recall_count = 0
        provider._turn_memory_written = False
        provider._preview_mode = True
        return provider

    @property
    def name(self) -> str:
        return PROVIDER_NAME

    def is_available(self) -> bool:
        return True

    def initialize(self, session_id: str, **kwargs: Any) -> None:
        # Workers are stopped first (without the lifecycle lock), then the
        # close-and-swap of SQLite resources runs under the lock.  Worker
        # bodies never take _lifecycle_lock, so there is no inversion.  If
        # a worker is still running after its join timeout, the old handles
        # stay open: a late close is never safer than a leaked handle.
        if self._stop_workers():
            with self._lifecycle_lock:
                self._close_resources()

            injected_home = kwargs.get("hermes_home")
            self._home = (
                Path(injected_home).expanduser()
                if injected_home
                else resolve_hermes_home()
            )
            self._session_id = str(session_id or "")
            self._active_session_ids = {
                value
                for value in (
                    self._session_id,
                    str(kwargs.get("parent_session_id") or ""),
                )
                if value
            }
            self._session_started = utc_now()
            self._primary = (
                str(kwargs.get("agent_context") or "primary") == "primary"
            )
            self._config = _load_config(self._home)
            self._workspace_id = str(
                kwargs.get("agent_workspace")
                or self._config.get("workspace_id")
                or "hermes"
            ).strip() or "hermes"
            self._scope_id = str(self._config.get("scope_id") or "").strip()
            explicit_scope = (
                kwargs.get("scope_id")
                or kwargs.get("scope_override")
                or kwargs.get("workspace_scope")
                or ""
            )
            configured_scope = str(self._config.get("scope_id") or "").strip()
            if explicit_scope:
                context = resolve_scope(explicit_scope=str(explicit_scope))
            elif configured_scope:
                context = ScopeContext(
                    normalize_scope_id(configured_scope) or None,
                    None,
                    "config",
                )
            elif self._config.get("auto_scope", True):
                context = resolve_scope(
                    cwd=kwargs.get("cwd")
                    or kwargs.get("workdir")
                    or kwargs.get("workspace_root")
                    or kwargs.get("project_root")
                    or None
                )
            else:
                context = ScopeContext(None, None, "global")
            self._configure_session_scopes(
                kwargs, context, explicit_scope, session_id
            )
            self._scope_context = context
            self._active_scope = str(context.scope_id or "")
            self._scope_auto_resolved = True
            configured_peer = (
                str(self._config.get("peer_id") or "local-user").strip()
                or "local-user"
            )
            if self._config.get("multi_user", False):
                self._peer_id = str(
                    kwargs.get("user_id")
                    or kwargs.get("user_id_alt")
                    or kwargs.get("user_name")
                    or configured_peer
                ).strip() or configured_peer
            else:
                self._peer_id = configured_peer
            self._store = MemoryStore(_resolve_db_path(self._home, self._config))
            self._sessions = SessionRecall(self._store.db_path, store=self._store)
            self._embedder = build_embedder(
                self._config, hermes_home=str(self._home)
            )
            self._embedding_index = (
                EmbeddingIndex(self._store.db_path, self._embedder)
                if self._embedder is not None
                else None
            )
            self._stopping.clear()
            self._embedding_slots = threading.BoundedSemaphore(
                max(1, int(self._config.get("embedding_concurrency", 4)))
            )
            with self._embedding_workers_lock:
                self._embedding_workers.clear()
            self._turn_memory_written = False
            self._llm = self._resolve_llm()
            conflict_enabled = bool(self._config.get("conflict_detection", True))
            self._resolver = ObservationResolver(
                self._store,
                embed_fact=self._embed_fact,
                duplicate_check=(
                    None if conflict_enabled else self._find_duplicate_fact
                ),
                conflict_handler=(
                    self._observation_conflict_handler
                    if conflict_enabled
                    else None
                ),
                evolution_config=self._config,
            )
            self._last_recall_count = 0
            self._maybe_backup()

        if self._primary and (
            self._config.get("llm_extraction", False)
            or self._config.get("consolidation_enabled", True)
            or self._config.get("dream_enabled", True)
            or self._config.get("proactive_evolution_enabled", True)
            or self._config.get("lifecycle_expire_enabled", True)
            or self._config.get("lifecycle_decay_enabled", False)
            or self._config.get("auto_backup", True)
            or int(self._config.get("event_retention_days", 0)) > 0
            or int(self._config.get("max_events", 0)) > 0
        ):
            self._job_worker = JobWorker(
                self._store,
                poll_interval=float(self._config.get("job_poll_interval", 1.0)),
                idle_max_interval=float(
                    self._config.get("job_idle_max_interval", 15.0)
                ),
                lease_seconds=float(
                    self._config.get("job_lease_seconds", 300)
                ),
                stale_after_seconds=float(
                    self._config.get("job_stale_after_seconds", 900)
                ),
                heartbeat_interval=float(
                    self._config.get("job_heartbeat_seconds", 30)
                ),
            )
            self._job_worker.register("extract_turn", self._handle_extract_job)
            self._job_worker.register("consolidate", self._handle_consolidate_job)
            self._job_worker.register("dream", self._handle_dream_job)
            self._job_worker.register("evolve_fact", self._handle_evolve_fact_job)
            self._job_worker.register(
                "refresh_summary", self._handle_refresh_summary_job
            )
            self._job_worker.register("maintenance", self._handle_maintenance_job)
            self._job_worker.register("lifecycle", self._handle_lifecycle_job)
            self._job_worker.start()
            self._maybe_enqueue_consolidation()
            self._maybe_enqueue_dream()
            self._maybe_enqueue_maintenance()
            self._maybe_enqueue_lifecycle()

        if self._primary and self._embedding_index is not None:
            self._embedding_thread = spawn_context_thread(
                self._run_embedding_backfill,
                name="local-memory-embeddings",
            )
            self._embedding_thread.start()

        if (
            self._primary
            and self._config.get("auto_backfill", True)
            and (self._home / "state.db").exists()
        ):
            self._backfill_thread = spawn_context_thread(
                self._run_backfill,
                name="local-memory-backfill",
                args=(self._home / "state.db",),
            )
            self._backfill_thread.start()
        else:
            self._maybe_prune()

    def _resolve_llm(self) -> Any:
        """Return the host LLM surface, with a direct PluginLlm fallback.

        The stock memory-provider collector does not expose ``ctx.llm`` even
        though a normal PluginContext does.  Instantiating PluginLlm directly
        keeps summary generation working without asking the user for a second
        API key.  If the import or trust gate changes, summary falls back to the
        deterministic heuristic.
        """
        llm = getattr(self._ctx, "llm", None)
        if llm is not None:
            return llm
        try:
            from agent.plugin_llm import PluginLlm

            return PluginLlm(plugin_id=PROVIDER_NAME)
        except Exception as exc:
            logger.debug("local-memory: no LLM surface available: %s", exc)
            return None

    def _run_embedding_backfill(self) -> None:
        # Bind the index once; if shutdown already closed it (rare join
        # race), the driver raises and we just log instead of using a
        # stale self.* reference that may point at a new connection.
        index = self._embedding_index
        if index is None:
            return
        try:
            result = index.backfill(
                batch_size=int(self._config.get("embedding_batch_size", 32))
            )
            if result.get("facts") or result.get("summaries"):
                logger.info(
                    "local-memory: embedded %s facts and %s summaries",
                    result.get("facts"),
                    result.get("summaries"),
                )
            if (
                self._store is not None
                and self._config.get("turn_retrieval_enabled", True)
                and not self._embedding_circuit_open()
            ):
                embedder = self._embedder
                interactive_getter = getattr(embedder, "interactive_active", None)
                interactive_event = (
                    interactive_getter() if callable(interactive_getter) else None
                )

                def should_pause() -> bool:
                    return bool(
                        interactive_event is not None and interactive_event.is_set()
                    )

                turn_result = self._store.backfill_turn_embeddings(
                    embedder,
                    batch_size=int(self._config.get("embedding_batch_size", 32)),
                    limit=200,
                    timeout=float(self._config.get("embedding_timeout", 20.0)),
                    embedding_model=str(getattr(embedder, "model", "") or ""),
                    should_pause=should_pause,
                )
                if turn_result.get("status") == "error":
                    self._record_embedding_failure(
                        RuntimeError(str(turn_result.get("error") or "turn embed"))
                    )
                elif turn_result.get("embedded"):
                    self._record_embedding_success()
                    logger.info(
                        "local-memory: embedded %s turn chunks",
                        turn_result.get("embedded"),
                    )
                if int(turn_result.get("stale_vectors") or 0) > 0:
                    logger.info(
                        "local-memory: refreshed %s stale turn-chunk vector(s) "
                        "from a previous embedding model",
                        turn_result.get("stale_vectors"),
                    )
            # Preload local model state even when coverage was already
            # complete and the passes above embedded nothing: the first
            # interactive recall must not pay the cold load inside its
            # embedding_prefetch_timeout deadline.  Best-effort only: remote
            # providers are a no-op and failures are logged, never raised.
            if (
                self._config.get("embedding_warmup", True)
                and self._embedder is not None
                and self._can_embed()
                and not self._embedding_circuit_open()
            ):
                try:
                    warmup = getattr(index, "warmup", None)
                    if callable(warmup):
                        warmup()
                    else:
                        embedder_warmup = getattr(self._embedder, "warmup", None)
                        if callable(embedder_warmup):
                            embedder_warmup()
                except Exception as exc:
                    logger.warning(
                        "local-memory: embedding warmup failed: %s", exc
                    )
        except sqlite3.ProgrammingError:
            logger.debug("local-memory: embedding backfill skipped after close")
        except Exception as exc:
            logger.warning("local-memory: embedding backfill failed: %s", exc)

    def _maintenance_trigger_reason(
        self,
        *,
        pending: int,
        threshold: int,
        interval_hours: float,
        last_run_at: str,
        force_interval: bool = False,
    ) -> str:
        """Return ``"count"``, ``"interval"``, or ``""`` for a maintenance job.

        Count-or-time semantics: crossing the pending threshold wakes the job
        immediately; otherwise the configured interval decides, but a
        threshold-enabled job stays idle when there is nothing new to process.
        A threshold of 0 keeps the legacy interval-only schedule (no idle
        skip). ``force_interval`` retries a previously failed run even when
        nothing new is pending.
        """

        try:
            pending = max(0, int(pending))
        except (TypeError, ValueError):
            pending = 0
        try:
            threshold = max(0, int(threshold))
        except (TypeError, ValueError):
            threshold = 0

        if threshold > 0 and pending >= threshold:
            return "count"

        interval_elapsed = False
        if not last_run_at:
            interval_elapsed = True
        else:
            try:
                value = datetime.fromisoformat(
                    str(last_run_at).replace("Z", "+00:00")
                )
                if value.tzinfo is None:
                    value = value.replace(tzinfo=timezone.utc)
                age_hours = (
                    datetime.now(timezone.utc) - value
                ).total_seconds() / 3600.0
                interval_elapsed = age_hours >= max(
                    0.0, float(interval_hours)
                )
            except (TypeError, ValueError, OverflowError):
                interval_elapsed = True
        if not interval_elapsed:
            return ""
        if threshold > 0 and pending <= 0 and not force_interval:
            return ""
        return "interval"

    def _maybe_enqueue_consolidation(self) -> None:
        if not self._store or not self._config.get("consolidation_enabled", True):
            return
        if self._store.has_pending_job("consolidate"):
            return
        last = self._store.latest_consolidation_run(
            peer_id=self._peer_id, workspace_id=self._workspace_id
        )
        last_status = str((last or {}).get("status") or "")
        last_run_at = ""
        if last is not None and last_status != "failed":
            last_run_at = str(
                last.get("started_at") or last.get("finished_at") or ""
            )
        try:
            pending = self._store.count_pending_observations_since(
                last_run_at,
                peer_id=self._peer_id,
                workspace_id=self._workspace_id,
            )
        except Exception:
            logger.debug(
                "local-memory: pending observation count failed",
                exc_info=True,
            )
            pending = 0
        try:
            threshold = max(
                0,
                int(
                    self._config.get(
                        "consolidation_trigger_pending_observations", 50
                    )
                ),
            )
        except (TypeError, ValueError):
            threshold = 50
        try:
            interval_hours = float(
                self._config.get("consolidation_interval_hours", 24)
            )
        except (TypeError, ValueError):
            interval_hours = 24.0
        reason = self._maintenance_trigger_reason(
            pending=pending,
            threshold=threshold,
            interval_hours=interval_hours,
            last_run_at=last_run_at,
            force_interval=last_status == "failed",
        )
        if not reason:
            return
        try:
            self._store.enqueue_job(
                "consolidate",
                {
                    "peer_id": self._peer_id,
                    "workspace_id": self._workspace_id,
                    "scope_id": self._event_scope(),
                    "trigger_reason": reason,
                    "trigger_pending": pending,
                },
            )
        except Exception as exc:
            logger.warning("local-memory: could not enqueue consolidation: %s", exc)

    def _maybe_enqueue_dream(self) -> None:
        if not self._store or not self._config.get("dream_enabled", True):
            return
        if self._store.has_pending_job("dream"):
            return
        last_run_at = self._store.get_meta("dream_last_run_at", "")
        scope = normalize_scope_id(self._event_scope())
        try:
            pending = self._store.count_active_facts_after(
                self._store.dream_cursor(),
                peer_id=self._peer_id,
                workspace_id=self._workspace_id,
                scope_ids=[scope],
            )
        except Exception:
            logger.debug(
                "local-memory: pending dream fact count failed",
                exc_info=True,
            )
            pending = 0
        try:
            threshold = max(
                0,
                int(self._config.get("dream_trigger_pending_facts", 25)),
            )
        except (TypeError, ValueError):
            threshold = 25
        try:
            interval_hours = float(
                self._config.get("dream_interval_hours", 24)
            )
        except (TypeError, ValueError):
            interval_hours = 24.0
        reason = self._maintenance_trigger_reason(
            pending=pending,
            threshold=threshold,
            interval_hours=interval_hours,
            last_run_at=last_run_at,
        )
        if not reason:
            return
        try:
            self._store.enqueue_job(
                "dream",
                {
                    "peer_id": self._peer_id,
                    "workspace_id": self._workspace_id,
                    "scope_id": self._event_scope(),
                    "trigger_reason": reason,
                    "trigger_pending": pending,
                },
            )
        except Exception as exc:
            logger.warning("local-memory: could not enqueue dream: %s", exc)

    def _handle_dream_job(
        self, payload: dict[str, Any], job: dict[str, Any]
    ) -> None:
        del job
        store = self._store
        if not store:
            raise RuntimeError("local memory store is not available; retry the job")
        peer_id = str(payload.get("peer_id") or self._peer_id or "local-user")
        workspace_id = str(
            payload.get("workspace_id") or self._workspace_id or "hermes"
        )
        scope_id = str(payload.get("scope_id") or self._event_scope() or "")
        started = time.perf_counter()
        result = Dreamer(
            store,
            embeddings=self._embedding_index,
            config=self._config,
        ).run(
            peer_id=peer_id,
            workspace_id=workspace_id,
            scope_id=scope_id,
            mode="apply",
            full=bool(payload.get("full", False)),
        )
        record_stage(
            store,
            stage_from_dream(
                result,
                (time.perf_counter() - started) * 1000.0,
                trigger_reason=str(payload.get("trigger_reason") or ""),
            ),
        )
        logger.info(
            "local-memory: dream run=%s facts=%s links=%s reinforced=%s "
            "pruned=%s conflicts=%s stale=%s candidates=%s full_scan=%s",
            result.get("run_id"),
            result.get("facts_scanned"),
            result.get("links_created"),
            result.get("links_reinforced"),
            result.get("links_pruned"),
            result.get("conflicts_queued"),
            result.get("stale_candidates"),
            result.get("candidates_scanned"),
            bool(result.get("full_scan")),
        )

    def _maybe_enqueue_lifecycle(self) -> None:
        if not self._store:
            return
        expire_enabled = bool(self._config.get("lifecycle_expire_enabled", True))
        decay_enabled = bool(self._config.get("lifecycle_decay_enabled", False))
        if not expire_enabled and not decay_enabled:
            return
        if self._store.has_pending_job("lifecycle"):
            return
        expire_due = False
        decay_due = False
        if expire_enabled:
            try:
                expire_interval = float(
                    self._config.get("lifecycle_expire_interval_hours", 1)
                )
            except (TypeError, ValueError):
                expire_interval = 1.0
            expire_due = bool(
                self._maintenance_trigger_reason(
                    pending=0,
                    threshold=0,
                    interval_hours=expire_interval,
                    last_run_at=self._store.get_meta(
                        "lifecycle_last_expire_at", ""
                    ),
                )
            )
        if decay_enabled:
            try:
                decay_interval = float(
                    self._config.get("lifecycle_decay_interval_hours", 24)
                )
            except (TypeError, ValueError):
                decay_interval = 24.0
            decay_due = bool(
                self._maintenance_trigger_reason(
                    pending=0,
                    threshold=0,
                    interval_hours=decay_interval,
                    last_run_at=self._store.get_meta(
                        "lifecycle_last_decay_at", ""
                    ),
                )
            )
        if not expire_due and not decay_due:
            return
        try:
            self._store.enqueue_job(
                "lifecycle",
                {
                    "peer_id": self._peer_id,
                    "workspace_id": self._workspace_id,
                    "trigger_reason": "interval",
                    "expire": expire_due,
                    "decay": decay_due,
                },
            )
        except Exception as exc:
            logger.warning("local-memory: could not enqueue lifecycle: %s", exc)

    def _handle_lifecycle_job(
        self, payload: dict[str, Any], job: dict[str, Any]
    ) -> None:
        del job
        store = self._store
        if not store:
            raise RuntimeError("local memory store is not available; retry the job")
        expire_flag = payload.get("expire")
        decay_flag = payload.get("decay")
        result = run_lifecycle(
            store,
            config=self._config,
            apply=True,
            expire=None if expire_flag is None else bool(expire_flag),
            decay=None if decay_flag is None else bool(decay_flag),
        )
        expire = result.get("expire") or {}
        decay = result.get("decay") or {}
        logger.info(
            "local-memory: lifecycle trigger=%s expired=%s decayed=%s",
            payload.get("trigger_reason"),
            expire.get("expired"),
            sum(int(value or 0) for value in (decay.get("updated") or {}).values()),
        )

    def _enqueue_fact_evolution(
        self,
        fact_id: int,
        *,
        session_id: str = "",
        scope_id: str = "",
    ) -> None:
        """Delegate to the shared post-write evolution enqueue path."""

        enqueue_fact_evolution(
            self._store,
            fact_id,
            config=self._config,
            session_id=session_id,
            scope_id=scope_id,
        )

    def _enqueue_summary_refresh(self, session_id: str) -> None:
        store = self._store
        sid = str(session_id or "")
        if not store or not sid:
            return
        if store.has_pending_job_payload("refresh_summary", "session_id", sid):
            return
        try:
            store.enqueue_job(
                "refresh_summary",
                {"session_id": sid, "reason": "fact_evolution"},
                max_attempts=2,
            )
        except Exception as exc:
            logger.warning(
                "local-memory: could not enqueue summary refresh: %s", exc
            )

    def _handle_evolve_fact_job(
        self, payload: dict[str, Any], job: dict[str, Any]
    ) -> None:
        del job
        store = self._store
        if not store:
            raise RuntimeError(
                "local memory store is not available; retry the job"
            )
        try:
            fact_id = int(payload.get("fact_id"))
        except (TypeError, ValueError):
            return
        result = evolve_fact_links(
            store,
            fact_id=fact_id,
            config=self._config,
            embeddings=self._embedding_index,
            embedder=self._embedder,
        )
        for session_id in result.get("summary_refresh_sessions") or []:
            self._enqueue_summary_refresh(str(session_id))
        if result.get("links"):
            logger.info(
                "local-memory: evolution fact=%s links=%s created=%s "
                "reinforced=%s semantic=%s",
                fact_id,
                len(result.get("links") or []),
                result.get("links_created", 0),
                result.get("links_reinforced", 0),
                result.get("semantic"),
            )

    def _handle_refresh_summary_job(
        self, payload: dict[str, Any], job: dict[str, Any]
    ) -> None:
        del job
        store = self._store
        sessions = self._sessions
        if not store or sessions is None:
            raise RuntimeError(
                "local memory store/sessions are not available; retry the job"
            )
        session_id = str(payload.get("session_id") or "")
        if not session_id:
            return
        result = sessions.refresh_summary_deterministic(session_id)
        logger.info(
            "local-memory: evolution summary refresh session=%s status=%s",
            session_id,
            result.get("status"),
        )

    def _handle_consolidate_job(
        self, payload: dict[str, Any], job: dict[str, Any]
    ) -> None:
        del job
        store = self._store
        if not store:
            raise RuntimeError(
                "local memory store is not available; retry the job"
            )
        peer_id = str(payload.get("peer_id") or self._peer_id or "local-user")
        workspace_id = str(
            payload.get("workspace_id") or self._workspace_id or "hermes"
        )
        scope_id = str(payload.get("scope_id") or self._event_scope() or "")
        started = time.perf_counter()
        result = Consolidator(
            store,
            embeddings=self._embedding_index,
            config=self._config,
            llm=self._llm,
        ).run(
            peer_id=peer_id,
            workspace_id=workspace_id,
            scope_id=scope_id,
        )
        record_stage(
            store,
            stage_from_consolidation(
                result,
                (time.perf_counter() - started) * 1000.0,
                trigger_reason=str(payload.get("trigger_reason") or ""),
            ),
        )
        logger.info(
            "local-memory: consolidation run=%s merged=%s superseded=%s decayed=%s representation=%s",
            result.get("run_id"),
            result.get("merged"),
            result.get("superseded"),
            result.get("decayed"),
            result.get("representations"),
        )

    def _scope_is_auto(self) -> bool:
        return bool(getattr(self, "_scope_auto_resolved", False))

    def _configure_session_scopes(
        self,
        kwargs: dict[str, Any],
        context: ScopeContext,
        explicit_scope: str | None,
        session_id: str,
    ) -> None:
        """Derive the typed ``agent:``/``task:`` write scope for this session.

        Subagent and cron sessions never derive a scope from a sibling: the
        identity is explicit kwargs, then the session title, then the session
        id.  Reads inherit Global (+ parent project) plus the own scope only.
        """

        self._platform = str(kwargs.get("platform") or "").strip()
        self._agent_context = str(
            kwargs.get("agent_context") or "primary"
        ).strip()
        self._session_kind = session_kind(self._platform, self._agent_context)
        typed_explicit = ""
        if explicit_scope:
            typed_explicit = normalize_scope_id(explicit_scope)
        self._parent_scope = str(getattr(context, "scope_id", "") or "")
        self._isolated_scope = ""
        if self._session_kind == "primary":
            return
        identity = str(
            kwargs.get("agent_name")
            or kwargs.get("subagent_name")
            or kwargs.get("task_id")
            or kwargs.get("cron_id")
            or kwargs.get("session_title")
            or session_id
            or ""
        ).strip()
        if is_isolated_scope(typed_explicit):
            own_scope = typed_explicit
        else:
            own_scope = isolated_session_scope(
                self._platform,
                self._agent_context,
                identity=identity,
            )
        isolate_key = (
            "isolate_subagent_writes"
            if self._session_kind == "subagent"
            else "isolate_cron_writes"
        )
        if bool(self._config.get(isolate_key, True)):
            self._isolated_scope = own_scope

    def _capture_allowed(self) -> bool:
        """True when this session may persist memories.

        Primary sessions always can; isolated subagent/cron sessions can only
        when the matching isolation setting is enabled, and then exclusively
        into their own typed scope.
        """

        if getattr(self, "_primary", False):
            return True
        return bool(str(getattr(self, "_isolated_scope", "") or ""))

    def _read_scope_kwargs(
        self,
        *,
        all_scopes: bool = False,
        explicit_scope: str | None = None,
    ) -> dict[str, Any]:
        """Return store scope filters for the active read context.

        Isolated ``agent:``/``task:`` sessions are a hard read boundary:
        neither ``all_scopes`` nor an explicit ``scope_id``/``mode=all`` may
        widen them past Global, their parent project, and their own scope.
        """

        isolated = str(getattr(self, "_isolated_scope", "") or "")
        if isolated:
            allowed = read_scope_ids(
                isolated,
                parent_scope=str(getattr(self, "_parent_scope", "") or ""),
            )
            if explicit_scope is not None:
                target = normalize_scope_id(explicit_scope)
                return {"scope_ids": [target] if target in allowed else []}
            return {"scope_ids": allowed}
        if all_scopes:
            return {"all_scopes": True}
        if explicit_scope is not None:
            return {"scope_ids": [normalize_scope_id(explicit_scope)]}
        if not self._scope_is_auto():
            return {
                "scope_ids": [
                    normalize_scope_id(str(getattr(self, "_scope_id", "") or ""))
                ]
            }
        return {
            "scope_ids": read_scope_ids(
                str(getattr(self, "_active_scope", "") or "")
            )
        }

    def _mutation_scope_kwargs(
        self, args: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        """Scope filters for mutating operations such as approve/reject."""

        isolated = str(getattr(self, "_isolated_scope", "") or "")
        if isolated:
            return {"scope_ids": [isolated]}
        if args is None:
            return self._read_scope_kwargs()
        explicit = args.get("scope_id") if "scope_id" in args else None
        return self._read_scope_kwargs(
            all_scopes=_arg_bool(args, "all_scopes"),
            explicit_scope=str(explicit) if explicit is not None else None,
        )

    def _scope_is_writable(self, scope_id: Any) -> bool:
        isolated = str(getattr(self, "_isolated_scope", "") or "")
        if not isolated:
            return True
        return normalize_scope_id(str(scope_id or "")) == normalize_scope_id(isolated)

    def _write_scope(
        self,
        category: str,
        *,
        explicit_scope: str | None = None,
    ) -> str:
        isolated = str(getattr(self, "_isolated_scope", "") or "")
        if explicit_scope is not None:
            target = normalize_scope_id(explicit_scope)
            if isolated and target != isolated:
                raise ValueError(
                    "isolated session can only write to its own scope"
                )
            return target
        if isolated:
            return isolated
        if not self._scope_is_auto():
            return str(getattr(self, "_scope_id", "") or "")
        context = getattr(self, "_scope_context", None)
        if context is None:
            context = ScopeContext(
                str(getattr(self, "_active_scope", "") or "") or None,
                None,
                "runtime",
            )
        return route_scope(
            context,
            category,
            global_categories=self._config.get(
                "global_categories", list(DEFAULT_GLOBAL_CATEGORIES)
            ),
            project_categories=self._config.get(
                "project_categories", list(DEFAULT_PROJECT_CATEGORIES)
            ),
        )

    def _event_scope(self) -> str:
        """Scope for session events/summaries.

        Auto-scoped sessions belong to the active project, not Global.  Legacy
        unscoped rows stay readable through Global + active-scope recall.
        """

        isolated = str(getattr(self, "_isolated_scope", "") or "")
        if isolated:
            return isolated
        scope = (
            str(getattr(self, "_active_scope", "") or "")
            if self._scope_is_auto()
            else str(getattr(self, "_scope_id", "") or "")
        )
        return normalize_scope_id(scope) if scope else ""

    def _conflict_detector(self) -> ConflictDetector | None:
        store = getattr(self, "_store", None)
        if store is None or not self._config.get("conflict_detection", True):
            return None
        embedder = getattr(self, "_embedder", None)
        embeddings = getattr(self, "_embedding_index", None)
        return ConflictDetector(
            store,
            embedder=embedder,
            embeddings=embeddings,
            config=self._config,
        )

    def _conflict_for_write(
        self,
        text: str,
        *,
        category: str,
        peer_id: str,
        scope_id: str,
        confidence: float | None = None,
        provenance_kind: str = "",
    ) -> Any:
        detector = self._conflict_detector()
        if detector is None:
            return None
        decision = detector.detect(
            text,
            category=category,
            peer_id=peer_id,
            workspace_id=self._workspace_id,
            scope_id=scope_id,
            provenance_kind=provenance_kind,
            confidence=confidence,
        )
        if decision is None or decision.action == "coexist":
            boundary = detector.detect_boundary(
                text,
                category=category,
                peer_id=peer_id,
                workspace_id=self._workspace_id,
                scope_id=scope_id,
            )
            if boundary is not None:
                decision = boundary
        return decision

    def _observation_conflict_handler(
        self,
        text: str,
        category: str,
        scope_id: str,
        peer_id: str,
        confidence: float | None = None,
    ) -> dict[str, Any] | None:
        decision = self._conflict_for_write(
            text,
            category=category,
            peer_id=peer_id,
            scope_id=scope_id,
            confidence=confidence,
            provenance_kind="turn",
        )
        if decision is None:
            return None
        payload = decision.as_dict()
        if (
            payload.get("action") == "ambiguous"
            and self._config.get("conflict_review_mode", "pending") != "pending"
        ):
            payload["action"] = "coexist"
            payload["reason"] = "ambiguous conflict configured to coexist"
        return payload

    def _stage_conflict_observation(
        self,
        text: str,
        *,
        category: str,
        peer_id: str,
        scope_id: str,
        session_id: str = "",
        confidence: float = 0.8,
        evidence: str = "",
        decision: Any,
    ) -> dict[str, Any]:
        return self._store.add_observation(  # type: ignore[union-attr]
            str(session_id or "conflict-review"),
            text,
            peer_id=peer_id,
            type=category,
            confidence=confidence,
            trust=0.8,
            evidence=evidence or decision.reason,
            workspace_id=self._workspace_id,
            scope_id=scope_id,
            conflicts_with=decision.fact_id,
            conflict_reason=decision.reason,
        )

    def _extract_observations(
        self, user_content: str, assistant_content: str
    ) -> list[dict[str, Any]]:
        if self._llm is None:
            raise RuntimeError("LLM extraction surface is not available")
        request = {
            "instructions": EXTRACTION_INSTRUCTIONS,
            "input": [
                {
                    "type": "text",
                    "text": build_extraction_input(user_content, assistant_content),
                }
            ],
            "json_schema": EXTRACTION_SCHEMA,
            "schema_name": "local_memory.extraction",
            "purpose": "local-memory.extraction",
            "temperature": 0,
            "max_tokens": 900,
            "timeout": 45,
        }
        try:
            result = self._llm.complete_structured(
                **request, task="local_memory_extraction"
            )
        except Exception as exc:
            message = str(exc).lower()
            if "task" not in message and "trust" not in message:
                raise
            logger.debug(
                "local-memory: extraction task routing unavailable, using main model: %s",
                exc,
            )
            result = self._llm.complete_structured(**request)

        payload = getattr(result, "parsed", None)
        if payload is None:
            payload = getattr(result, "text", "")
        rows = parse_extraction_result(
            payload,
            max_observations=int(
                self._config.get("llm_extraction_max_observations", 8)
            ),
        )
        minimum = float(
            self._config.get("llm_extraction_min_confidence", 0.65)
        )
        return [row for row in rows if float(row["confidence"]) >= minimum]

    def _mem0_candidates_for_observation(
        self,
        store: Any,
        observation: dict[str, Any],
        peer_id: str,
    ) -> list[dict[str, Any]]:
        if (
            not self._can_embed()
            or self._embedder is None
            or self._embedding_index is None
        ):
            return []
        text = normalize_text(observation.get("text"))
        if not text:
            return []
        try:
            vector = self._embedder.embed_one(text)
            scores = self._embedding_index.scores(vector, "fact", limit=20)
        except Exception:
            logger.debug("local-memory: mem0 candidate retrieval failed", exc_info=True)
            return []
        candidates: list[dict[str, Any]] = []
        scope_kwargs = self._read_scope_kwargs()
        for fact_id, _score in scores.items():
            try:
                fact = store.get_fact(
                    int(fact_id),
                    peer_id=str(peer_id),
                    workspace_id=self._workspace_id,
                    **scope_kwargs,
                )
            except (TypeError, ValueError):
                continue
            if fact is None:
                continue
            if str(fact.get("peer_id") or "") != str(peer_id):
                continue
            candidates.append(fact)
            if len(candidates) >= 5:
                break
        return candidates

    def _resolve_mem0_batch(
        self,
        store: Any,
        resolver: ObservationResolver,
        pairs: list[tuple[dict[str, Any], dict[str, Any]]],
        *,
        peer_id: str,
        workspace_id: str,
        scope_id: str,
        source_event_id: int | None,
    ) -> bool:
        if not pairs or self._llm is None:
            return False
        observations = [observation for _, observation in pairs]
        candidates_by_index: dict[int, list[dict[str, Any]]] = {}
        candidate_ids: dict[int, set[int]] = {}
        for index, (_row, observation) in enumerate(pairs):
            candidates = self._mem0_candidates_for_observation(
                store, observation, peer_id
            )
            candidates_by_index[index] = candidates
            candidate_ids[index] = {
                int(fact["id"]) for fact in candidates if fact.get("id") is not None
            }
        if not any(candidates_by_index.values()):
            return False

        request = {
            "instructions": MEM0_INSTRUCTIONS,
            "input": [
                {
                    "type": "text",
                    "text": build_mem0_input(observations, candidates_by_index),
                }
            ],
            "json_schema": MEM0_SCHEMA,
            "schema_name": "local_memory.decisions",
            "purpose": "local-memory.resolution",
            "temperature": 0,
            "max_tokens": 1200,
            "timeout": 45,
        }
        try:
            result = self._llm.complete_structured(
                **request, task="local_memory_resolution"
            )
        except Exception as exc:
            message = str(exc).lower()
            if "task" not in message and "trust" not in message:
                logger.warning("local-memory: mem0 resolution failed: %s", exc)
                return False
            try:
                result = self._llm.complete_structured(**request)
            except Exception as retry_exc:
                logger.warning("local-memory: mem0 resolution failed: %s", retry_exc)
                return False
        payload = getattr(result, "parsed", None)
        if payload is None:
            payload = getattr(result, "text", "")
        decisions = parse_mem0_decisions(
            payload, observations, candidates_by_index
        )
        if not decisions:
            logger.debug("local-memory: mem0 returned no usable decisions")
            return False

        def fallback(row: dict[str, Any], observation: dict[str, Any]) -> None:
            del observation
            resolver.resolve(
                row,
                peer_id=peer_id,
                workspace_id=workspace_id,
                scope_id=scope_id,
                source_event_id=source_event_id,
            )

        outcome = apply_mem0_decisions(
            store,
            pairs,
            decisions,
            peer_id=peer_id,
            workspace_id=workspace_id,
            scope_id=scope_id,
            source_event_id=source_event_id,
            candidate_ids_by_index=candidate_ids,
            embed_fact=self._embed_fact,
            fallback=fallback,
            refresh=self._refresh_representation,
            evolution_config=self._config,
        )
        logger.info(
            "local-memory: mem0 applied=%s fallbacks=%s changed=%s",
            outcome.get("applied"),
            outcome.get("fallbacks"),
            outcome.get("changed"),
        )
        return True

    def _handle_extract_job(
        self, payload: dict[str, Any], job: dict[str, Any]
    ) -> None:
        store = self._store
        if not store or not self._resolver:
            raise RuntimeError(
                "local memory store/resolver is not available; retry the job"
            )
        raw_user = normalize_text(payload.get("user"))
        raw_assistant = normalize_text(payload.get("assistant"))
        user = redact_secrets(raw_user)
        assistant = redact_secrets(raw_assistant)
        if looks_like_secret(raw_user) and not redacted_text_has_content(user):
            user = ""
        if looks_like_secret(raw_assistant) and not redacted_text_has_content(assistant):
            assistant = ""
        if not user and not assistant:
            return
        session_id = str(payload.get("session_id") or self._session_id or "")
        peer_id = str(payload.get("peer_id") or self._peer_id or "local-user")
        event_id = payload.get("event_id")
        try:
            event_id = int(event_id) if event_id is not None else None
        except (TypeError, ValueError):
            event_id = None

        if self._llm is None:
            if user:
                self._capture_from_user(
                    session_id,
                    user,
                    source_event_id=event_id,
                    peer_id=peer_id,
                )
            return

        try:
            observations = self._extract_observations(user, assistant)
        except Exception as exc:
            attempts = int(job.get("attempts") or 0)
            max_attempts = int(job.get("max_attempts") or 3)
            if attempts >= max_attempts:
                logger.warning(
                    "local-memory: extraction failed permanently, falling back to rules: %s",
                    exc,
                )
                if user:
                    self._capture_from_user(
                        session_id,
                        user,
                        source_event_id=event_id,
                        peer_id=peer_id,
                    )
                return
            raise

        conflict_enabled = bool(self._config.get("conflict_detection", True))
        resolver = ObservationResolver(
            store,
            embed_fact=self._embed_fact,
            duplicate_check=(
                None
                if conflict_enabled
                else lambda text, peer: self._find_duplicate_fact(
                    text, peer, store=store
                )
            ),
            conflict_handler=(
                self._observation_conflict_handler
                if conflict_enabled
                else None
            ),
            evolution_config=self._config,
        )
        auto_accept_min = float(
            self._config.get("llm_auto_accept_min_confidence", 0.85)
        )
        payload_scope = str(payload.get("project_scope") or "")
        scope_routing = bool(payload.get("scope_routing", False))
        pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []
        for observation in observations:
            try:
                safe_observation_text = redact_for_storage(
                    observation.get("text") or "", field="observation text"
                )
            except ValueError:
                continue
            if not safe_observation_text:
                continue
            observation = {**observation, "text": safe_observation_text}
            span_start, span_end = evidence_span(
                user, observation.get("evidence") or ""
            )
            category = category_for_type(
                str(observation.get("type") or "general")
            )
            if scope_routing:
                scope_id = route_scope(
                    ScopeContext(payload_scope or None, None, "job"),
                    category,
                    global_categories=self._config.get(
                        "global_categories", list(DEFAULT_GLOBAL_CATEGORIES)
                    ),
                    project_categories=self._config.get(
                        "project_categories", list(DEFAULT_PROJECT_CATEGORIES)
                    ),
                )
            else:
                scope_id = str(
                    payload.get("scope_id")
                    or payload_scope
                    or self._scope_id
                    or ""
                )
            decision = self._conflict_for_write(
                str(observation.get("text") or ""),
                category=category,
                peer_id=peer_id,
                scope_id=scope_id,
                confidence=float(observation.get("confidence") or 0.0),
                provenance_kind="turn",
            )
            needs_review = bool(
                decision is not None
                and decision.action == "ambiguous"
                and self._config.get("conflict_review_mode", "pending")
                == "pending"
            )
            try:
                row = store.add_observation(
                    session_id,
                    observation["text"],
                    event_id=event_id,
                    peer_id=peer_id,
                    type=observation.get("type") or "general",
                    confidence=observation.get("confidence", 0.7),
                    trust=0.8,
                    evidence=observation.get("evidence") or "",
                    model=str(getattr(self._llm, "model", "") or ""),
                    prompt_version="phase2a-v1",
                    workspace_id=self._workspace_id,
                    scope_id=scope_id,
                    conflicts_with=(
                        decision.fact_id if needs_review and decision is not None else None
                    ),
                    conflict_reason=(
                        decision.reason if needs_review and decision is not None else ""
                    ),
                    valid_to=observation.get("valid_to") or "",
                    memory_kind=observation.get("memory_kind") or "",
                )
            except ValueError as exc:
                logger.debug("local-memory: observation skipped: %s", exc)
                continue
            if span_start is not None:
                row = {
                    **row,
                    "source_span_start": span_start,
                    "source_span_end": span_end,
                }
            if (
                not needs_review
                and self._config.get("llm_auto_accept", True)
                and float(observation.get("confidence") or 0.0) >= auto_accept_min
            ):
                pairs.append((row, observation))

        if not pairs:
            return
        handled = False
        if self._config.get("mem0_resolution_enabled", True) and not self._config.get(
            "conflict_detection", True
        ):
            try:
                handled = self._resolve_mem0_batch(
                    store,
                    resolver,
                    pairs,
                    peer_id=peer_id,
                    workspace_id=self._workspace_id,
                    scope_id=self._event_scope() or self._scope_id,
                    source_event_id=event_id,
                )
            except Exception:
                logger.warning(
                    "local-memory: mem0 batch failed; falling back to duplicate resolver",
                    exc_info=True,
                )
        if handled:
            return
        for row, _observation in pairs:
            scope_id = str(row.get("scope_id") or "")
            resolver.resolve(
                row,
                peer_id=peer_id,
                workspace_id=self._workspace_id,
                scope_id=scope_id,
                source_event_id=event_id,
            )

    def _run_backfill(self, state_db_path: Path) -> None:
        # Bind sessions/index once; if shutdown already closed them the
        # driver raises sqlite3.ProgrammingError, which we treat as a
        # benign late-worker race instead of following a stale self.*.
        sessions = self._sessions
        if sessions is None:
            return
        try:
            result = sessions.backfill_state_db(state_db_path)
            if result.get("status") == "ok":
                logger.info(
                    "local-memory: backfilled %s events and %s session summaries",
                    result.get("events_inserted"),
                    result.get("summaries"),
                )
        except sqlite3.ProgrammingError:
            logger.debug("local-memory: session backfill skipped after close")
        except Exception as exc:
            logger.warning("local-memory: session backfill failed: %s", exc)
        finally:
            index = self._embedding_index
            if index is not None:
                try:
                    index.backfill(
                        target="summaries",
                        batch_size=int(self._config.get("embedding_batch_size", 32)),
                    )
                except sqlite3.ProgrammingError:
                    logger.debug(
                        "local-memory: post-backfill embedding skipped after close"
                    )
                except Exception as exc:
                    logger.debug("local-memory: post-backfill embedding failed: %s", exc)
            self._maybe_prune()

    def _maybe_enqueue_maintenance(self) -> None:
        if not self._store or not self._primary:
            return
        if not self._config.get("auto_backup", True) and not (
            int(self._config.get("event_retention_days", 0)) > 0
            or int(self._config.get("max_events", 0)) > 0
        ):
            return
        if self._store.has_pending_job("maintenance"):
            return
        try:
            self._store.enqueue_job("maintenance", {})
        except Exception as exc:
            logger.warning("local-memory: could not enqueue maintenance: %s", exc)

    def _handle_maintenance_job(
        self, payload: dict[str, Any], job: dict[str, Any]
    ) -> None:
        del payload, job
        store = self._store
        if not store:
            raise RuntimeError(
                "local memory store is not available; retry the job"
            )
        self._maybe_backup()
        self._maybe_prune()
        try:
            store.wal_checkpoint("PASSIVE")
        except Exception as exc:
            logger.debug("local-memory: maintenance WAL checkpoint skipped: %s", exc)
        hours = max(1.0, float(self._config.get("backup_interval_hours", 24)))
        if not store.has_queued_job("maintenance"):
            next_at = (
                datetime.now(timezone.utc) + timedelta(hours=hours)
            ).isoformat(timespec="seconds")
            store.enqueue_job("maintenance", {}, run_after=next_at)
        logger.info("local-memory: maintenance job completed; next in %.0fh", hours)

    def _maybe_backup(self) -> None:
        if not self._store or not self._home or not self._primary:
            return
        if not self._config.get("auto_backup", True):
            return
        try:
            result = backup_if_due(
                self._store.db_path,
                resolve_backup_dir(self._home, self._config.get("backup_dir")),
                interval_hours=float(self._config.get("backup_interval_hours", 24)),
                keep=int(self._config.get("backup_keep", 7)),
            )
            if result.get("status") == "created":
                logger.info("local-memory: backup created at %s", result.get("path"))
        except Exception as exc:
            logger.warning("local-memory: backup failed: %s", exc)

    def _maybe_prune(self) -> None:
        if not self._sessions or not self._primary:
            return
        days = int(self._config.get("event_retention_days", 0))
        max_events = int(self._config.get("max_events", 0))
        if days <= 0 and max_events <= 0:
            return
        try:
            result = self._sessions.prune_events(
                older_than_days=days,
                max_events=max_events,
                summarize_missing=True,
            )
            if result.get("events_deleted"):
                logger.info(
                    "local-memory: pruned %s old events (%s summaries created, %s skipped)",
                    result["events_deleted"],
                    result.get("summaries_created", 0),
                    result.get("summaries_skipped", 0),
                )
        except Exception as exc:
            logger.warning("local-memory: event prune failed: %s", exc)

    def _capture_from_user(
        self,
        session_id: str,
        content: str,
        *,
        source_event_id: int | None = None,
        peer_id: str = "",
    ) -> int:
        if not self._store or not self._config.get("auto_capture", True):
            return 0
        minimum = float(self._config.get("auto_capture_min_confidence", 0.75))
        peer = str(peer_id or self._peer_id or "local-user")
        captured = 0
        for candidate in extract_candidates(content):
            if candidate.confidence < minimum:
                continue
            scope_id = self._write_scope(candidate.category)
            try:
                if not self._config.get("conflict_detection", True):
                    existing = self._find_duplicate_fact(
                        candidate.text,
                        peer,
                        category=candidate.category,
                        scope_id=scope_id,
                    )
                    if existing is not None:
                        self._store.reinforce_fact(
                            existing,
                            importance_bump=0.01,
                            trust_bump=0.01,
                            peer_id=peer,
                            workspace_id=self._workspace_id,
                        )
                        continue
                result = self._store_fact_with_conflict(
                    candidate.text,
                    category=candidate.category,
                    importance=0.65,
                    confidence=candidate.confidence,
                    trust=0.75,
                    source="auto-capture",
                    source_event_id=source_event_id,
                    peer_id=peer,
                    scope_id=scope_id,
                    session_id=session_id,
                )
                if result.get("status") in {"created", "superseded"}:
                    captured += 1
            except ValueError:
                continue
        return captured

    def _can_embed(self) -> bool:
        return (
            self._embedding_index is not None
            and self._embedder is not None
            and self._embedder.is_available()
        )

    def _embedding_circuit_open(self) -> bool:
        with self._embedding_lock:
            return time.monotonic() < self._embedding_circuit_open_until

    def _record_embedding_failure(self, exc: Exception) -> None:
        with self._embedding_lock:
            self._embedding_failures += 1
            self._embedding_last_error = str(exc)[:300]
            threshold = int(self._config.get("embedding_failure_threshold", 3))
            if self._embedding_failures < threshold:
                return
            cooldown = float(self._config.get("embedding_cooldown_seconds", 300))
            self._embedding_circuit_open_until = time.monotonic() + max(5.0, cooldown)
            failures = self._embedding_failures
        logger.warning(
            "local-memory: embedding circuit opened for %ss after %s failure(s): %s",
            int(cooldown),
            failures,
            str(exc)[:200],
        )

    def _record_embedding_success(self) -> None:
        with self._embedding_lock:
            self._embedding_failures = 0
            self._embedding_circuit_open_until = 0.0
            self._embedding_last_error = ""

    def _embedding_is_warm(self) -> bool:
        embedder = self._embedder
        if embedder is None:
            return True
        loaded = getattr(embedder, "loaded", None)
        if loaded is None:
            return True
        try:
            return bool(loaded)
        except Exception:
            return True

    @staticmethod
    def _safe_embedding_text(text: Any, *, field: str = "embedding text") -> str:
        try:
            return redact_for_storage(text, field=field)
        except ValueError:
            return ""

    def _embed_query_with_fallback(self, query: str) -> tuple[list[float], str]:
        if not self._can_embed():
            return [], ""
        if self._embedding_circuit_open():
            return [], ""
        safe_query = self._safe_embedding_text(query, field="query")
        if not safe_query:
            return [], ""
        timeout = float(self._config.get("embedding_prefetch_timeout", 5.0))
        try:
            embed_query = getattr(self._embedder, "embed_query", None)
            vector = (
                embed_query(safe_query, timeout=timeout)
                if embed_query is not None
                else self._embedder.embed_one(safe_query, timeout=timeout)  # type: ignore[union-attr]
            )
            self._record_embedding_success()
            return vector, ""
        except EmbeddingTimeoutError as exc:
            # A deadline/contention timeout is not a provider fault: fall
            # back to lexical recall without tripping the circuit breaker.
            logger.warning(
                "local-memory: interactive embedding timed out; using lexical recall: %s",
                exc,
            )
            return [], "fts_fallback_timeout"
        except Exception as exc:
            logger.debug("local-memory: query embedding failed: %s", exc)
            self._record_embedding_failure(exc)
            return [], "fts_fallback_error"

    def _embed_query(self, query: str) -> list[float]:
        return self._embed_query_with_fallback(query)[0]

    def _embedding_scores(
        self,
        owner_type: str,
        query_vector: list[float],
        *,
        limit: int = 100,
        include_superseded: bool = False,
        as_of: str = "",
        belief_as_of: str = "",
    ) -> dict[str, float]:
        if not query_vector or self._embedding_index is None:
            return {}
        try:
            # Filter scope/active/deleted eligibility BEFORE cosine top-K
            # truncation.  Otherwise out-of-scope or retired vectors crowd
            # valid in-scope candidates out of the semantic pool.
            scope_kwargs = self._read_scope_kwargs()
            candidate_ids: list[int | str] | None = None
            if owner_type == "fact" and self._store is not None:
                get_ids = getattr(self._store, "fact_ids_for_scope", None)
                if callable(get_ids):
                    candidate_ids = get_ids(
                        peer_id=self._peer_id,
                        workspace_id=self._workspace_id,
                        include_superseded=include_superseded,
                        as_of=as_of,
                        belief_as_of=belief_as_of,
                        **scope_kwargs,
                    )
            elif owner_type == "summary" and self._sessions is not None:
                get_summary_ids = getattr(
                    self._sessions, "summary_ids_for_scope", None
                )
                if callable(get_summary_ids):
                    candidate_ids = get_summary_ids(
                        peer_id=self._peer_id,
                        workspace_id=self._workspace_id,
                        **scope_kwargs,
                    )
            if candidate_ids is not None and not candidate_ids:
                return {}
            scores = self._embedding_index.scores(
                query_vector,
                owner_type,
                candidate_ids=candidate_ids,
                limit=limit,
            )
            return dict(list(scores.items())[:limit])
        except Exception as exc:
            logger.debug("local-memory: vector search failed: %s", exc)
            return {}

    def _start_embedding_worker(
        self, name: str, work: Callable[[], Any]
    ) -> threading.Thread | None:
        """Run one embedding task on a bounded, tracked background thread."""

        if self._stopping.is_set():
            return None
        slots = self._embedding_slots
        if slots is not None and not slots.acquire(blocking=False):
            logger.debug(
                "local-memory: embedding queue full; deferring %s", name
            )
            return None

        def runner() -> None:
            try:
                work()
            finally:
                if slots is not None:
                    slots.release()
                with self._embedding_workers_lock:
                    self._embedding_workers.discard(
                        threading.current_thread()
                    )

        thread = spawn_context_thread(runner, name=name, daemon=True)
        with self._embedding_workers_lock:
            if self._stopping.is_set():
                if slots is not None:
                    slots.release()
                return None
            self._embedding_workers.add(thread)
        try:
            thread.start()
        except Exception:
            with self._embedding_workers_lock:
                self._embedding_workers.discard(thread)
            if slots is not None:
                slots.release()
            raise
        return thread

    def _embed_fact(self, fact_id: Any, text: str) -> bool:
        if not self._can_embed() or fact_id is None:
            return False
        try:
            numeric_id = int(fact_id)
        except (TypeError, ValueError):
            return False
        safe_text = self._safe_embedding_text(text, field="fact text")
        if not safe_text:
            return False

        def work() -> None:
            try:
                vector = self._embedder.embed_one(safe_text)  # type: ignore[union-attr]
                if vector and self._embedding_index is not None:
                    self._embedding_index.upsert("fact", numeric_id, vector)
            except Exception as exc:
                logger.debug("local-memory: fact embedding failed: %s", exc)

        return (
            self._start_embedding_worker("local-memory-embed-fact", work)
            is not None
        )

    def _embed_summary(self, session_id: str, text: str = "") -> None:
        if not self._can_embed() or not session_id:
            return
        if self._sessions is not None:
            try:
                text = self._sessions.embedding_text(session_id) or text
            except Exception:
                logger.debug(
                    "local-memory: could not build session index text",
                    exc_info=True,
                )

        safe_text = self._safe_embedding_text(text, field="summary text")
        if not safe_text:
            return

        def work() -> None:
            try:
                vector = self._embedder.embed_one(safe_text)  # type: ignore[union-attr]
                if vector and self._embedding_index is not None:
                    self._embedding_index.upsert("summary", session_id, vector)
            except Exception as exc:
                logger.debug("local-memory: summary embedding failed: %s", exc)

        self._start_embedding_worker("local-memory-embed-summary", work)

    def shutdown(self) -> None:
        # Stop background workers first (without the lifecycle lock), then
        # close SQLite resources under the lock.  If a worker is still
        # running after its join timeout, the handles stay open: a late
        # close is never safer than a leaked handle, and the process will
        # reclaim the OS resources on exit.
        if self._stop_workers():
            with self._lifecycle_lock:
                self._close_resources()

    def system_prompt_block(self) -> str:
        return (
            "Local Memory is active. It stores durable facts in a local SQLite database.\n"
            "- Before answering questions about the user's preferences, projects, tools, "
            "decisions, or past history, call local_memory_search first.\n"
            "- For older conversations, call local_memory_search_sessions for summaries "
            "or local_memory_search_events for exact past wording.\n"
            "- Fact lines include their date. When facts conflict, prefer the newer "
            "fact and verify before relying on an older one.\n"
            "- When the user says 'ingat/remember/catat X', call local_memory_add with one "
            "short self-contained fact.\n"
            "- When the user says 'ubah/update/ganti X menjadi Y', first call "
            "local_memory_search for X, then call local_memory_update with the old fact_id "
            "and corrected text. Do not keep both versions active.\n"
            "- When the user says 'hapus/lupakan/forget X', first call local_memory_search "
            "for X, then call local_memory_forget with that fact id. Use hard=true only when "
            "the user explicitly asks for permanent deletion.\n"
            "- If more than one fact matches an update/delete request, ask which one before "
            "changing it.\n"
            "- Never store API keys, passwords, tokens, private keys, or one-off small talk.\n"
            "- Use 1-3 focused facts per call. Do not dump whole conversations."
        )

    def explain_query(
        self,
        query: str,
        *,
        scope_id: str = "",
        as_of: str = "",
        belief_as_of: str = "",
        top_k: int = 5,
        fact_id: int | None = None,
    ) -> dict[str, Any]:
        """Build a deterministic, operator-facing trace for one query."""

        if not self._store:
            return {"ok": False, "error": "local memory is not initialized"}
        started = time.perf_counter()
        limit = max(1, min(int(top_k), 50))
        raw_query = str(query or "")
        normalized = " ".join(raw_query.split())
        terms = query_terms(normalized, limit=40)
        read_scope = (
            self._read_scope_kwargs(explicit_scope=scope_id)
            if scope_id != ""
            else self._read_scope_kwargs()
        )
        as_of_norm = normalize_temporal_time(as_of, date_end=True) if as_of else ""
        belief_norm = (
            normalize_temporal_time(belief_as_of, date_end=True)
            if belief_as_of
            else ""
        )
        query_vector, embed_fallback = self._embed_query_with_fallback(normalized)
        embedding_status = self._embedding_status()
        try:
            from .core.doctor import embedding_fallback_reason
        except ImportError:
            from core.doctor import embedding_fallback_reason
        fallback = ""
        if not query_vector:
            if embed_fallback:
                fallback = embed_fallback
            elif embedding_status == "fts_only":
                fallback = "fts_only"
            elif embedding_status == "ready":
                fallback = "fts_fallback_error"
            else:
                fallback = embedding_fallback_reason(embedding_status)
        weights = {
            "vector": float(self._config.get("hybrid_vector_weight", 0.45)),
            "bm25": float(self._config.get("hybrid_bm25_weight", 0.30)),
            "importance": float(self._config.get("hybrid_importance_weight", 0.10)),
            "recency": float(self._config.get("hybrid_recency_weight", 0.10)),
            "trust": float(self._config.get("hybrid_trust_weight", 0.05)),
        }
        fact_trace: dict[str, Any] = {}
        fact_diag: dict[str, Any] = {}
        vector_scores = (
            self._embedding_scores(
                "fact", query_vector, limit=max(50, limit * 6),
                include_superseded=bool(as_of_norm or belief_norm),
            )
            if query_vector
            else None
        )
        # Match trace semantics to the actual recall path: with no vector
        # channel (zero-download FTS5) the operator trace must show the lexical
        # candidates instead of dropping them at the semantic floor.
        lexical_only_trace = not vector_scores
        facts = self._store.search_hybrid(
            normalized,
            vector_scores=vector_scores,
            limit=max(limit * 3, limit),
            **self._associative_recall_kwargs(),
            peer_id=self._peer_id,
            workspace_id=self._workspace_id,
            **read_scope,
            include_superseded=bool(as_of_norm or belief_norm),
            record_recall=False,
            weights=weights,
            min_trust=float(self._config.get("min_trust", 0.3)),
            profile_intent=is_profile_query(normalized),
            user_pref_min_vector=float(
                self._config.get("relevance_user_pref_vector", 0.45)
            ),
            min_match_score=(
                0.0
                if lexical_only_trace
                else float(self._config.get("relevance_min_match_score", 0.45))
            ),
            min_vector=(
                0.0
                if lexical_only_trace
                else float(self._config.get("relevance_min_vector", 0.30))
            ),
            profile_min_match_score=float(
                self._config.get("profile_min_match_score", 0.20)
            ),
            as_of=as_of_norm,
            belief_as_of=belief_norm,
            stats_out=fact_diag,
            trace_out=fact_trace,
        )
        try:
            pinned = self._store.list_facts(
                limit=10,
                pinned_only=True,
                peer_id=self._peer_id,
                workspace_id=self._workspace_id,
                **read_scope,
            )
        except Exception:
            pinned = []
        linked_rows = self._expand_linked_facts(
            facts, read_scope=read_scope,
            as_of=as_of_norm, belief_as_of=belief_norm,
            min_trust=float(self._config.get("min_trust", 0.3)),
        )
        graph_channel = [
            {
                "fact_id": int(row.get("id") or 0),
                "relation": str(row.get("linked_relation") or ""),
                "linked": bool(row.get("linked")),
            }
            for row in linked_rows
            if bool(row.get("linked"))
        ]
        session_trace: dict[str, Any] = {}
        summary_diag: dict[str, Any] = {}
        sessions: list[dict[str, Any]] = []
        if self._sessions is not None:
            try:
                summary_scores = (
                    self._embedding_scores(
                        "summary", query_vector, limit=max(30, limit * 6)
                    )
                    if query_vector
                    else None
                )
                sessions = self._sessions.search_summaries_hybrid(
                    normalized,
                    vector_scores=summary_scores,
                    limit=max(1, limit),
                    peer_id=self._peer_id,
                    workspace_id=self._workspace_id,
                    **read_scope,
                    min_match_score=float(
                        self._config.get("relevance_min_match_score", 0.45)
                    ),
                    min_vector=float(self._config.get("relevance_min_vector", 0.30)),
                    stats_out=summary_diag,
                    query_vector=query_vector,
                    turn_retrieval_enabled=bool(
                        self._config.get("turn_retrieval_enabled", True)
                    ),
                    temporal_arm_weight=float(
                        self._config.get("temporal_arm_weight", 0.0)
                    ),
                    entity_graph_weight=float(
                        self._config.get("entity_graph_weight", 0.0)
                    ),
                    trace_out=session_trace,
                )
            except Exception:
                sessions = []
        profile = ""
        if bool(self._config.get("representation_inject", True)) and is_profile_query(
            normalized
        ):
            representation = self._store.latest_representation(
                peer_id=self._peer_id,
                workspace_id=self._workspace_id,
                **read_scope,
            )
            if representation is not None:
                profile = str(representation.get("text") or "")[
                    : int(self._config.get("representation_char_limit", 1400))
                ]
                profile = self._filter_cached_profile(
                    profile, read_scope=read_scope
                )
        instructions, open_questions = self._prefetch_auxiliary_rows(
            read_scope=read_scope,
            min_trust=float(self._config.get("min_trust", 0.3)),
        )
        merged_facts = list(facts)
        seen = {int(row.get("id") or 0) for row in merged_facts}
        for row in pinned:
            if int(row.get("id") or 0) not in seen:
                merged_facts.append(row)
                seen.add(int(row.get("id") or 0))
        merged_facts = self._expand_linked_facts(
            merged_facts,
            read_scope=read_scope,
            as_of=as_of_norm,
            belief_as_of=belief_norm,
            min_trust=float(self._config.get("min_trust", 0.3)),
        )
        try:
            budget = int(self._config.get("prefetch_char_limit", 6000))
        except (TypeError, ValueError):
            budget = 6000
        packing_trace: dict[str, Any] = {}
        block, recalled = build_prefetch_block(
            merged_facts,
            sessions,
            profile=profile,
            instructions=instructions,
            open_questions=open_questions,
            budget=budget,
            query=normalized,
            session_limit=int(self._config.get("session_prefetch_limit", 5)),
            max_sessions=5,
            session_summary_chars=int(self._config.get("session_summary_chars", 300)),
            session_card_chars=int(self._config.get("session_card_chars", 250)),
            session_summary_prefetch_days=int(
                self._config.get("session_summary_prefetch_days", 30)
            ),
            exclude_session_ids=self._prefetch_session_ids(),
            exclude_session_id=str(getattr(self, "_session_id", "") or ""),
            evidence_reserve_chars=int(self._config.get("evidence_reserve_chars", 900)),
            include_ids=True,
            include_fact_ids=True,
            trace_out=packing_trace,
        )
        fact_candidates = list(fact_trace.get("candidates") or [])
        if fact_id is not None:
            fact = self._store.get_fact(
                int(fact_id),
                peer_id=self._peer_id,
                workspace_id=self._workspace_id,
                **read_scope,
            )
            lineage = (
                self._store.fact_lineage(
                    int(fact_id),
                    peer_id=self._peer_id,
                    workspace_id=self._workspace_id,
                    **read_scope,
                )
                if fact is not None
                else {}
            )
            fact_candidates.append(
                {
                    "fact_id": int(fact_id),
                    "status": "deep_inspect",
                    "fact": fact,
                    "lineage": lineage,
                }
            )
        result = {
            "ok": True,
            "query": {
                "raw": raw_query,
                "normalized": normalized,
                "terms": terms,
            },
            "context": {
                "scope": read_scope,
                "as_of": as_of_norm,
                "belief_as_of": belief_norm,
                "peer_id": self._peer_id,
                "workspace_id": self._workspace_id,
            },
            "embedding": {
                "status": embedding_status,
                "used": bool(query_vector),
                "fallback": fallback,
                "fallback_reason": fallback,
                "model": getattr(self._embedder, "model", ""),
                "latency_ms": round(
                    float(fact_diag.get("embed_ms") or 0.0), 3
                ),
            },
            "channels": {
                "fts5": (fact_trace.get("channels") or {}).get("fts5", []),
                "vector": (fact_trace.get("channels") or {}).get("vector", []),
                "associative": (
                    fact_trace.get("associative") or []
                ),
                "graph_links": graph_channel,
                "temporal": (session_trace.get("channels") or {}).get("temporal", []),
                "sessions": {
                    "fts5": (session_trace.get("channels") or {}).get("fts5", []),
                    "vector": (session_trace.get("channels") or {}).get("vector", []),
                    "graph_links": (session_trace.get("channels") or {}).get(
                        "graph_links", []
                    ),
                    "temporal": (session_trace.get("channels") or {}).get(
                        "temporal", []
                    ),
                },
                "profile": bool(profile),
            },
            "fusion": {
                "weights": weights,
                "facts": fact_candidates,
                "sessions": list(session_trace.get("candidates") or []),
                "selected_fact_ids": fact_trace.get("selected_ids", []),
                "selected_session_ids": session_trace.get("selected_ids", []),
            },
            "gates": {
                "fact_candidate_count": int(fact_trace.get("candidate_count") or 0),
                "associative_boosted": sum(
                    1
                    for item in (fact_trace.get("associative") or [])
                    if not item.get("added")
                ),
                "associative_added": sum(
                    1
                    for item in (fact_trace.get("associative") or [])
                    if item.get("added")
                ),
                "fact_passed": int(fact_trace.get("passed") or 0),
                "fact_gate_dropped": int(fact_trace.get("gate_dropped") or 0),
                "session_candidate_count": int(
                    session_trace.get("candidate_count") or 0
                ),
                "session_passed": int(session_trace.get("passed") or 0),
            },
            "feedback": self._feedback_trace(fact_candidates),
            "packing": {
                **packing_trace,
                "recalled": int(recalled),
            },
            "warming": "empty" if not recalled else "",
        }
        if fact_id is not None:
            result["fact_id"] = int(fact_id)
        result["duration_ms"] = round((time.perf_counter() - started) * 1000.0, 3)
        return result

    def _filter_cached_profile(
        self, profile: str, *, read_scope: dict[str, Any]
    ) -> str:
        """Drop stale mirror, expired, and truncated profile bullets."""

        if not profile:
            return filter_profile_for_prefetch(profile)
        rows: list[dict[str, Any]] = []
        expired: list[dict[str, Any]] = []
        if self._store is not None:
            try:
                rows = self._store.list_active_facts(
                    peer_id=self._peer_id,
                    workspace_id=self._workspace_id,
                    limit=5000,
                    **read_scope,
                )
            except Exception:
                rows = []
            try:
                expired = self._store.list_expired_facts(
                    peer_id=self._peer_id,
                    workspace_id=self._workspace_id,
                    limit=1000,
                    **read_scope,
                )
            except Exception:
                expired = []
        mirrors = (
            [
                str(row.get("text") or "")
                for row in rows
                if str(row.get("source") or "") == "builtin-memory"
            ]
            if bool(self._config.get("skip_builtin_mirrors", True))
            else []
        )
        expired_texts = [str(row.get("text") or "") for row in expired]
        return filter_profile_for_prefetch(
            profile,
            mirror_texts=mirrors,
            exclude_texts=expired_texts,
        )

    def _prefetch_session_ids(self) -> list[str]:
        ids = set(getattr(self, "_active_session_ids", set()) or set())
        current = str(getattr(self, "_session_id", "") or "").strip()
        if current:
            ids.add(current)
        return sorted(value for value in ids if value)

    def prefetch(
        self,
        query: str,
        *,
        session_id: str = "",
        trace_out: dict[str, Any] | None = None,
        budget_override: int | None = None,
        scope_override: str | None = None,
        scope_ids_override: Any = None,
        all_scopes_override: bool | None = None,
        historical_override: bool | None = None,
    ) -> str:
        self._last_recall_count = 0
        trace = trace_out if trace_out is not None else {}
        trace.clear()
        trace.update(
            {
                "query": str(query or ""),
                "session_id": str(session_id or getattr(self, "_session_id", "") or ""),
                "preview": bool(getattr(self, "_preview_mode", False)),
            }
        )
        if not self._store:
            trace["empty_reason"] = "local memory is not initialized"
            return ""
        if is_trivial_prompt(query):
            trace["empty_reason"] = "trivial query; prefetch skipped by design"
            return ""

        started = time.perf_counter()
        facts: list[dict[str, Any]] = []
        sessions: list[dict[str, Any]] = []
        fact_diag: dict[str, Any] = {}
        session_diag: dict[str, Any] = {}
        skip_mirrors = bool(self._config.get("skip_builtin_mirrors", True))
        skip_imports = bool(self._config.get("skip_builtin_imports", True))
        limit = 5
        cold = not self._embedding_is_warm()
        query_started = time.perf_counter()
        query_vector = self._embed_query(query)
        embed_ms = (time.perf_counter() - query_started) * 1000.0
        weights = {
            "vector": float(self._config.get("hybrid_vector_weight", 0.45)),
            "bm25": float(self._config.get("hybrid_bm25_weight", 0.30)),
            "importance": float(self._config.get("hybrid_importance_weight", 0.10)),
            "recency": float(self._config.get("hybrid_recency_weight", 0.10)),
            "trust": float(self._config.get("hybrid_trust_weight", 0.05)),
        }
        facts_started = time.perf_counter()
        search_limit = min(50, limit * 3) if skip_mirrors else limit
        if all_scopes_override:
            read_scope = {"all_scopes": True}
        elif scope_ids_override is not None:
            read_scope = {"scope_ids": list(scope_ids_override)}
        elif scope_override is not None:
            read_scope = self._read_scope_kwargs(explicit_scope=scope_override)
        else:
            read_scope = self._read_scope_kwargs()
        temporal_weight = float(
            self._config.get("temporal_arm_weight", 0.0) or 0.0
        )
        query_is_historical = classify_temporal_intent(query).historical
        if historical_override is not None:
            historical_enabled = bool(historical_override)
            historical_reason = (
                "forced ON by preview --historical"
                if historical_enabled
                else "forced OFF by preview"
            )
        else:
            historical_enabled = bool(temporal_weight > 0.0 and query_is_historical)
            if historical_enabled:
                historical_reason = (
                    "ON: temporal arm enabled and query matched a historical cue"
                )
            elif temporal_weight <= 0.0:
                historical_reason = "OFF: temporal arm weight is 0"
            else:
                historical_reason = "OFF: no explicit historical cue in query"
        trace.update(
            {
                "historical_gate": {
                    "enabled": historical_enabled,
                    "status": "ON" if historical_enabled else "OFF",
                    "reason": historical_reason,
                    "temporal_arm_weight": temporal_weight,
                    "query_matched_historical_cue": query_is_historical,
                },
                "excluded_session_ids": sorted(
                    set(self._prefetch_session_ids())
                    | ({str(session_id)} if session_id else set())
                ),
                "scope_override": scope_override,
                "budget_override": budget_override,
            }
        )
        vector_scores: dict[str, float] = {}
        summary_scores: dict[str, float] = {}
        try:
            limit = int(self._config.get("prefetch_limit", 5))
            search_limit = min(50, limit * 3) if skip_mirrors else limit
            if query_vector:
                vector_scores = self._embedding_scores(
                    "fact",
                    query_vector,
                    limit=max(50, limit * 6),
                    include_superseded=False,
                )
                has_vectors = bool(vector_scores)
                facts = self._store.search_hybrid(
                    query,
                    vector_scores=vector_scores,
                    limit=search_limit,
                    record_recall=not getattr(self, "_preview_mode", False),
                    **self._associative_recall_kwargs(),
                    peer_id=self._peer_id,
                    workspace_id=self._workspace_id,
                    **read_scope,
                    include_superseded=False,
                    weights=weights,
                    min_trust=float(self._config.get("min_trust", 0.3)),
                    profile_intent=is_profile_query(query),
                    user_pref_min_vector=float(
                        self._config.get("relevance_user_pref_vector", 0.45)
                    ),
                    min_match_score=(
                        float(
                            self._config.get("relevance_min_match_score", 0.45)
                        )
                        if has_vectors
                        else 0.0
                    ),
                    min_vector=(
                        float(self._config.get("relevance_min_vector", 0.30))
                        if has_vectors
                        else 0.0
                    ),
                    profile_min_match_score=float(
                        self._config.get("profile_min_match_score", 0.20)
                    ),
                    multilingual_fallback=bool(
                        self._config.get("multilingual_fallback", False)
                    ),
                    multilingual_min_vector=float(
                        self._config.get("multilingual_min_vector", 0.36)
                    ),
                    multilingual_min_match=float(
                        self._config.get("multilingual_min_match", 0.37)
                    ),
                    multilingual_high_vector=float(
                        self._config.get("multilingual_high_vector", 0.40)
                    ),
                    multilingual_high_vector_match=float(
                        self._config.get("multilingual_high_vector_match", 0.30)
                    ),
                    multilingual_lexical_floor=float(
                        self._config.get("multilingual_lexical_floor", 0.40)
                    ),
                    multilingual_lexical_min_vector=float(
                        self._config.get("multilingual_lexical_min_vector", 0.30)
                    ),
                    multilingual_candidate_match=float(
                        self._config.get("multilingual_candidate_match", 0.20)
                    ),
                    multilingual_candidate_vector=float(
                        self._config.get("multilingual_candidate_vector", 0.05)
                    ),
                    stats_out=fact_diag,
                    temporal_weight=float(
                        self._config.get("temporal_arm_weight", 0.0) or 0.0
                    ),
                )
            else:
                facts = self._store.search(
                    query,
                    limit=search_limit,
                    peer_id=self._peer_id,
                    workspace_id=self._workspace_id,
                    **read_scope,
                    include_superseded=False,
                    record_recall=not getattr(self, "_preview_mode", False),
                )
        except Exception:
            logger.debug("local-memory: fact prefetch failed", exc_info=True)
        min_trust = float(self._config.get("min_trust", 0.3))
        facts = select_facts(
            facts,
            limit=max(1, len(facts)),
            min_trust=min_trust,
            skip_builtin_mirrors=skip_mirrors,
            skip_builtin_imports=skip_imports,
        )
        try:
            relative_floor = float(
                self._config.get("prefetch_relative_floor", 0.6)
            )
        except (TypeError, ValueError):
            relative_floor = 0.6
        before_floor = len(facts)
        facts = apply_relative_score_floor(facts, ratio=relative_floor)
        trace["prefetch_relative_floor"] = {
            "ratio": relative_floor,
            "before": before_floor,
            "after": len(facts),
        }
        facts = self._with_historical_facts(
            facts,
            query,
            limit=search_limit,
            read_scope=read_scope,
            include_historical=historical_enabled,
        )
        trace["fact_candidates"] = {
            "active": sum(1 for row in facts if not row.get("valid_to")),
            "retired": sum(1 for row in facts if row.get("valid_to")),
            "total": len(facts),
        }
        facts_ms = (time.perf_counter() - facts_started) * 1000.0

        sessions_started = time.perf_counter()
        try:
            session_limit = int(self._config.get("session_prefetch_limit", 5))
        except (TypeError, ValueError):
            session_limit = 5
        try:
            max_sessions = (
                max(session_limit, min(5, session_limit + 2))
                if session_limit > 0
                else 0
            )
            if self._sessions is not None and session_limit > 0:
                if query_vector:
                    summary_scores = self._embedding_scores(
                        "summary",
                        query_vector,
                        limit=max(30, max_sessions * 8),
                    )
                    has_summary_vectors = bool(summary_scores)
                    sessions = self._sessions.search_summaries_hybrid(
                        query,
                        vector_scores=summary_scores,
                        limit=max_sessions,
                        peer_id=self._peer_id,
                        workspace_id=self._workspace_id,
                        **read_scope,
                        min_match_score=(
                            float(
                                self._config.get(
                                    "relevance_min_match_score", 0.45
                                )
                            )
                            if has_summary_vectors
                            else 0.0
                        ),
                        min_vector=(
                            float(
                                self._config.get("relevance_min_vector", 0.30)
                            )
                            if has_summary_vectors
                            else 0.0
                        ),
                        stats_out=session_diag,
                        query_vector=query_vector,
                        turn_retrieval_enabled=bool(
                            self._config.get("turn_retrieval_enabled", True)
                        ),
                        turn_limit=40,
                        turn_embedding_model=str(
                            getattr(self._embedder, "model", "") or ""
                        ),
                        turn_fusion_mode=str(
                            self._config.get("turn_fusion_mode", "adaptive_blend")
                        ),
                        turn_fusion_alpha_strong=float(
                            self._config.get("turn_fusion_alpha_strong", 0.25)
                        ),
                        turn_fusion_alpha_weak=float(
                            self._config.get("turn_fusion_alpha_weak", 0.75)
                        ),
                        turn_strong_summary_threshold=float(
                            self._config.get("turn_strong_summary_threshold", 0.60)
                        ),
                        advice_fusion_alpha=float(
                            self._config.get("advice_fusion_alpha", 0.0)
                        ),
                        global_coverage_gate=float(
                            self._config.get("global_coverage_gate", 0.72)
                        ),
                        global_coverage_drop=bool(
                            self._config.get("global_coverage_drop", True)
                        ),
                        global_answer_type_gate=bool(
                            self._config.get("global_answer_type_gate", True)
                        ),
                        global_answer_type_max_coverage=float(
                            self._config.get(
                                "global_answer_type_max_coverage", 1.0
                            )
                        ),
                        global_answer_type_drop=bool(
                            self._config.get("global_answer_type_drop", False)
                        ),
                        global_gate_skip_advice=bool(
                            self._config.get("global_gate_skip_advice", True)
                        ),
                        global_coverage_drop_top_score=float(
                            self._config.get(
                                "global_coverage_drop_top_score", 0.70
                            )
                        ),
                        global_coverage_borderline_floor=float(
                            self._config.get(
                                "global_coverage_borderline_floor", 0.65
                            )
                        ),
                        global_coverage_borderline_top_score=float(
                            self._config.get(
                                "global_coverage_borderline_top_score", 0.75
                            )
                        ),
                        temporal_arm_weight=float(
                            self._config.get("temporal_arm_weight", 0.0)
                        ),
                        temporal_arm_limit=int(
                            self._config.get("temporal_arm_limit", 10)
                        ),
                        temporal_bucket_count=int(
                            self._config.get("temporal_bucket_count", 8)
                        ),
                        temporal_reference=str(
                            self._config.get("temporal_reference", "")
                        ),
                        entity_graph_weight=float(
                            self._config.get("entity_graph_weight", 0.0)
                        ),
                        entity_graph_hops=int(
                            self._config.get("entity_graph_hops", 2)
                        ),
                        entity_graph_seed_limit=int(
                            self._config.get("entity_graph_seed_limit", 5)
                        ),
                        entity_graph_limit=int(
                            self._config.get("entity_graph_limit", 10)
                        ),
                        multilingual_fallback=bool(
                            self._config.get("multilingual_fallback", False)
                        ),
                        multilingual_min_vector=float(
                            self._config.get("multilingual_min_vector", 0.36)
                        ),
                        multilingual_min_match=float(
                            self._config.get("multilingual_min_match", 0.37)
                        ),
                        multilingual_high_vector=float(
                            self._config.get("multilingual_high_vector", 0.40)
                        ),
                        multilingual_high_vector_match=float(
                            self._config.get(
                                "multilingual_high_vector_match", 0.30
                            )
                        ),
                        multilingual_lexical_floor=float(
                            self._config.get("multilingual_lexical_floor", 0.40)
                        ),
                        multilingual_lexical_min_vector=float(
                            self._config.get(
                                "multilingual_lexical_min_vector", 0.30
                            )
                        ),
                        multilingual_candidate_match=float(
                            self._config.get("multilingual_candidate_match", 0.20)
                        ),
                        multilingual_candidate_vector=float(
                            self._config.get(
                                "multilingual_candidate_vector", 0.05
                            )
                        ),
                    )
                else:
                    sessions = self._sessions.search_summaries(
                        query,
                        limit=max_sessions,
                        peer_id=self._peer_id,
                        workspace_id=self._workspace_id,
                        **read_scope,
                    )
        except Exception:
            logger.debug("local-memory: session prefetch failed", exc_info=True)
        sessions_ms = (time.perf_counter() - sessions_started) * 1000.0

        profile_started = time.perf_counter()
        profile = ""
        if self._config.get("representation_inject", True):
            try:
                representation = self._store.latest_representation(
                    peer_id=self._peer_id,
                    workspace_id=self._workspace_id,
                    **self._read_scope_kwargs(),
                )
                if representation is not None and is_profile_query(query):
                    profile = str(representation.get("text") or "")[
                        : int(self._config.get("representation_char_limit", 1400))
                    ]
                    profile = self._filter_cached_profile(
                        profile, read_scope=read_scope
                    )
            except Exception:
                logger.debug("local-memory: profile prefetch failed", exc_info=True)
        profile_ms = (time.perf_counter() - profile_started) * 1000.0

        instructions, open_questions = self._prefetch_auxiliary_rows(
            read_scope=read_scope, min_trust=min_trust
        )

        facts = select_facts(
            facts,
            limit=limit,
            min_trust=min_trust,
            skip_builtin_mirrors=skip_mirrors,
            skip_builtin_imports=skip_imports,
        )
        if (
            not facts
            and not sessions
            and not profile
            and not instructions
            and not open_questions
        ):
            trace["empty_reason"] = (
                "no matching active facts, session summaries, profile, "
                "instructions, or open questions under the selected scope"
            )
            trace.update(
                {
                    "block": "",
                    "included": 0,
                    "fact_candidates": trace.get("fact_candidates", {}),
                }
            )
            self._record_recall_metric(
                "prefetch",
                query,
                started,
                fact_diag=fact_diag,
                session_diag=session_diag,
                mode=(
                    "hybrid"
                    if (vector_scores or summary_scores)
                    else "lexical"
                ),
                embed_ms=embed_ms,
                facts_ms=facts_ms,
                sessions_ms=sessions_ms,
                profile_ms=profile_ms,
                cold=cold,
            )
            return ""
        try:
            pinned_rows = self._store.list_facts(
                limit=10,
                pinned_only=True,
                peer_id=self._peer_id,
                workspace_id=self._workspace_id,
                **read_scope,
            )
        except Exception:
            pinned_rows = []
            logger.debug("local-memory: pinned prefetch lookup failed", exc_info=True)
        if pinned_rows:
            seen_ids: set[int] = set()
            merged_facts: list[dict[str, Any]] = []
            for row in [*pinned_rows, *facts]:
                row_id = int(row.get("id") or 0)
                if not row_id or row_id in seen_ids:
                    continue
                seen_ids.add(row_id)
                merged_facts.append(row)
            facts = merged_facts
        expand_linked = bool(self._config.get("prefetch_expand_linked", True))
        if expand_linked:
            facts = self._expand_linked_facts(
                facts,
                read_scope=read_scope,
                min_trust=min_trust,
            )
        trace["linked_expansion"] = {"enabled": expand_linked}

        try:
            budget = int(
                budget_override
                if budget_override is not None
                else self._config.get("prefetch_char_limit", 6000)
            )
        except (TypeError, ValueError):
            budget = 6000
        budget = max(1000, min(20000, int(budget)))
        packing_trace: dict[str, Any] = {}
        block, recalled = build_prefetch_block(
            facts,
            sessions,
            profile=profile,
            instructions=instructions,
            open_questions=open_questions,
            budget=budget,
            query=query,
            session_limit=session_limit,
            max_sessions=max_sessions,
            session_summary_chars=int(
                self._config.get("session_summary_chars", 300)
            ),
            session_card_chars=int(
                self._config.get("session_card_chars", 250)
            ),
            session_summary_prefetch_days=int(
                self._config.get("session_summary_prefetch_days", 30)
            ),
            exclude_session_ids=self._prefetch_session_ids(),
            exclude_session_id=str(
                session_id or getattr(self, "_session_id", "") or ""
            ),
            evidence_reserve_chars=int(
                self._config.get("evidence_reserve_chars", 900)
            ),
            include_fact_ids=True,
            trace_out=packing_trace,
        )
        if recalled <= 0:
            trace.update(
                {
                    "block": "",
                    "included": 0,
                    "block_chars": 0,
                    "budget_chars": int(budget),
                    "budget": {
                        "used_chars": 0,
                        "cap_chars": int(budget),
                        "remaining_chars": int(budget),
                    },
                    "sections": packing_trace.get("sections", {}),
                    "omitted": packing_trace.get("omitted", []),
                    "empty_reason": "prefetch block had no context after budget/filters",
                }
            )
            self._record_recall_metric(
                "prefetch",
                query,
                started,
                fact_diag=fact_diag,
                session_diag=session_diag,
                facts=len(facts),
                sessions=len(sessions),
                profile=bool(profile),
                mode=(
                    "hybrid"
                    if (vector_scores or summary_scores)
                    else "lexical"
                ),
                cold=cold,
            )
            return ""
        self._last_recall_count = recalled
        trace.update(
            {
                "block": block,
                "included": int(recalled),
                "block_chars": len(block),
                "budget_chars": int(budget),
                "budget": {
                    "used_chars": len(block),
                    "cap_chars": int(budget),
                    "remaining_chars": max(0, int(budget) - len(block)),
                },
                "sections": packing_trace.get("sections", {}),
                "omitted": packing_trace.get("omitted", []),
                "fact_candidates": trace.get("fact_candidates", {}),
                "profile_included": bool(profile),
            }
        )
        trace.update(packing_trace)
        trace["block"] = block
        self._record_recall_metric(
            "prefetch",
            query,
            started,
            fact_diag=fact_diag,
            session_diag=session_diag,
            facts=len(facts),
            sessions=len(sessions),
            profile=bool(profile),
            injected=recalled,
            mode=(
                "hybrid" if (vector_scores or summary_scores) else "lexical"
            ),
            embed_ms=embed_ms,
            facts_ms=facts_ms,
            sessions_ms=sessions_ms,
            profile_ms=profile_ms,
            cold=cold,
        )
        return block

    def preview_context(
        self,
        query: str = "",
        *,
        session_id: str = "",
        scope_id: str | None = None,
        scope_ids: Any = None,
        all_scopes: bool | None = None,
        budget: int | None = None,
        historical: bool | None = None,
    ) -> dict[str, Any]:
        """Read-only, faithful preview of the next prefetch block."""

        effective_query = str(query or "").strip() or "profile"
        trace: dict[str, Any] = {}
        block = self.prefetch(
            effective_query,
            session_id=session_id,
            trace_out=trace,
            budget_override=budget,
            scope_override=scope_id,
            scope_ids_override=scope_ids,
            all_scopes_override=all_scopes,
            historical_override=historical,
        )
        return {
            "ok": True,
            "query": str(query or ""),
            "effective_query": effective_query,
            "block": block,
            "empty": not bool(block),
            "empty_reason": str(trace.get("empty_reason") or ""),
            "budget": trace.get("budget", {}),
            "sections": trace.get("sections", {}),
            "diagnostics": trace,
        }

    def queue_prefetch(self, query: str, *, session_id: str = "") -> None:
        del query, session_id
        # SQLite FTS5 on a personal-sized store is fast enough to query directly.
        # Keep the hook so a future embedding index can move recall to a worker.
        return None

    def recall_status(self) -> Optional[RecallStatus]:
        if self._last_recall_count <= 0:
            return None
        return RecallStatus("Local Memory", self._last_recall_count)

    def on_turn_start(self, turn_number: int, message: str, **kwargs: Any) -> None:
        del turn_number, message, kwargs
        self._turn_memory_written = False

    def sync_turn(
        self,
        user_content: str,
        assistant_content: str,
        *,
        session_id: str = "",
        messages: Optional[list[dict[str, Any]]] = None,
        turn_author: Optional[dict[str, Any]] = None,
    ) -> None:
        if not self._store or not self._capture_allowed():
            return
        session_key = session_id or self._session_id
        if self._config.get("multi_user", False) and turn_author and turn_author.get("id"):
            peer = str(turn_author["id"])
        else:
            peer = self._peer_id or "local-user"
        if (
            str(getattr(self, "_session_kind", "") or "") == "task"
            or str(getattr(self, "_platform", "") or "").lower()
            in {"cron", "scheduled", "task"}
            or _is_noise_turn_text(user_content)
        ):
            logger.debug("local-memory: sync_turn skipped automated noise turn")
            return
        turn_id = uuid.uuid4().hex
        try:
            user_chunks = _split_turn_text(user_content)
            assistant_chunks = _split_turn_text(assistant_content)
            if len(user_chunks) <= 1 and len(assistant_chunks) <= 1:
                self._store.archive_turn(
                    session_key,
                    user_content,
                    assistant_content,
                    turn_id=turn_id,
                    peer_id=peer,
                    workspace_id=self._workspace_id,
                    scope_id=self._event_scope(),
                )
            else:
                messages = [
                    {"role": "user", "content": chunk}
                    for chunk in user_chunks
                ] + [
                    {"role": "assistant", "content": chunk}
                    for chunk in assistant_chunks
                ]
                self._store.archive_events(
                    session_key,
                    messages,
                    turn_id=turn_id,
                    peer_id=peer,
                    workspace_id=self._workspace_id,
                    scope_id=self._event_scope(),
                )
            source_event_id = self._store.find_event_id(session_key, turn_id)
            if not self._primary:
                # Isolated subagent/cron turns never enqueue the primary
                # session's LLM extraction worker; deterministic rule capture
                # writes into their own typed scope instead.
                self._capture_from_user(
                    session_key,
                    user_content,
                    source_event_id=source_event_id,
                    peer_id=peer,
                )
            elif self._config.get("llm_extraction", False):
                if not self._turn_memory_written:
                    if should_extract_turn(
                        user_content,
                        min_chars=int(
                            self._config.get("extraction_min_user_chars", 15)
                        ),
                    ):
                        self._enqueue_extraction(
                            session_key,
                            user_content,
                            assistant_content,
                            source_event_id=source_event_id,
                            peer_id=peer,
                        )
                    else:
                        # Cheap local rule capture keeps short but explicit
                        # preferences without paying for an LLM extraction call.
                        self._capture_from_user(
                            session_key,
                            user_content,
                            source_event_id=source_event_id,
                            peer_id=peer,
                        )
            else:
                self._capture_from_user(
                    session_key,
                    user_content,
                    source_event_id=source_event_id,
                    peer_id=peer,
                )
        except Exception:
            logger.debug("local-memory: sync_turn archive failed", exc_info=True)
        finally:
            self._turn_memory_written = False

    def _enqueue_extraction(
        self,
        session_id: str,
        user_content: str,
        assistant_content: str,
        *,
        source_event_id: int | None,
        peer_id: str,
    ) -> None:
        if not self._store:
            return
        capped_user, capped_assistant = cap_extraction_input(
            redact_secrets(str(user_content or "")),
            redact_secrets(str(assistant_content or "")),
        )
        payload = {
            "session_id": str(session_id or ""),
            "user": capped_user,
            "assistant": capped_assistant,
            "event_id": source_event_id,
            "peer_id": str(peer_id or "local-user"),
            "project_scope": (
                str(getattr(self, "_active_scope", "") or "")
                if self._scope_is_auto()
                else str(self._scope_id or "")
            ),
            "scope_routing": self._scope_is_auto(),
        }
        try:
            self._store.enqueue_job("extract_turn", payload)
        except Exception as exc:
            logger.warning(
                "local-memory: could not enqueue extraction; falling back to rules: %s",
                exc,
            )
            if user_content:
                self._capture_from_user(
                    session_id,
                    user_content,
                    source_event_id=source_event_id,
                    peer_id=peer_id,
                )

    def on_pre_compress(
        self,
        messages: list[dict[str, Any]],
        *,
        require_checkpoint: bool = False,
        **kwargs: Any,
    ) -> str:
        del kwargs
        if not self._store:
            if require_checkpoint:
                raise RuntimeError("local-memory is not initialized")
            return ""
        try:
            checkpoint_messages = [
                message
                for message in messages
                if not _is_compressed_summary_message(message)
            ]
            self._store.archive_events(
                self._session_id or "unknown-session",
                checkpoint_messages,
                turn_id="pre-compress",
                peer_id=self._peer_id,
                workspace_id=self._workspace_id,
                scope_id=self._event_scope(),
                source="checkpoint",
            )
        except Exception:
            logger.warning("local-memory: pre-compress archive failed", exc_info=True)
            if require_checkpoint:
                raise
        return ""

    def on_session_end(self, messages: list[dict[str, Any]]) -> None:
        store = self._store
        sessions = self._sessions
        llm = self._llm
        config = self._config
        if not store or sessions is None or not self._capture_allowed():
            return
        clean = clean_messages(messages)
        if not clean:
            return
        title = title_from_messages(clean)
        topics = ""
        summary = ""
        source = "heuristic"
        if config.get("session_summary_llm", True):
            try:
                summary = summarize_with_llm(
                    clean,
                    llm=llm,
                    timeout=20.0,
                )
                source = "llm"
            except Exception as exc:
                logger.warning(
                    "local-memory: LLM session summary failed, using heuristic: %s",
                    exc,
                )
        if summary:
            _, topics = build_summary(clean, title=title)
        else:
            summary, topics = build_summary(clean, title=title)
            source = "heuristic"
        if not summary:
            return
        try:
            sessions.upsert_summary(
                self._session_id or "unknown-session",
                summary,
                title=title,
                topics=topics,
                message_count=len(clean),
                started_at=self._session_started,
                ended_at=utc_now(),
                source=source,
                peer_id=self._peer_id,
                workspace_id=self._workspace_id,
                scope_id=self._event_scope(),
            )
            self._embed_summary(
                self._session_id or "unknown-session",
                " ".join(part for part in (title, topics, summary) if part),
            )
        except Exception:
            logger.warning("local-memory: session summary write failed", exc_info=True)

    def on_session_switch(
        self,
        new_session_id: str,
        *,
        parent_session_id: str = "",
        reset: bool = False,
        rewound: bool = False,
        **kwargs: Any,
    ) -> None:
        previous_id = str(self._session_id or "")
        self._session_id = str(new_session_id or "")
        reason = str(kwargs.get("reason") or "").strip().lower()
        continuation = bool(
            rewound
            or reason in {"compression", "rewind", "compaction"}
            or (not reset and not reason)
        )
        if continuation:
            # Compression/rewind keeps the same conversation lineage; only a
            # genuine /new, /resume, /branch boundary resets it.
            for value in (previous_id, self._session_id):
                if value:
                    self._active_session_ids.add(value)
            parent = str(parent_session_id or "").strip()
            if parent:
                self._active_session_ids.add(parent)
        else:
            self._active_session_ids = {
                self._session_id
            } if self._session_id else set()
            self._session_started = utc_now()

    def on_memory_write(
        self,
        action: str,
        target: str,
        content: str,
        metadata: Optional[dict[str, Any]] = None,
    ) -> None:
        if not self._store:
            return
        self._turn_memory_written = True
        category = "user_pref" if str(target or "") == "user" else "general"
        metadata = metadata or {}
        try:
            if action == "add":
                scope_id = self._write_scope(category)
                if not self._config.get("conflict_detection", True):
                    if self._find_duplicate_fact(
                        content,
                        self._peer_id,
                        threshold=0.8,
                        category=category,
                        scope_id=scope_id,
                    ) is not None:
                        return
                self._store_fact_with_conflict(
                    content,
                    category=category,
                    source="builtin-memory",
                    trust=0.85,
                    confidence=0.85,
                    peer_id=self._peer_id,
                    scope_id=scope_id,
                    session_id=self._session_id,
                )
            elif action == "replace":
                previous = metadata.get("previous_content")
                scope_id = self._write_scope(category)
                old_id = self._store.find_active_by_text(
                    previous,
                    peer_id=self._peer_id,
                    workspace_id=self._workspace_id,
                    scope_id=scope_id,
                ) if previous else None
                result = self._store.add_fact(
                    content,
                    category=category,
                    source="builtin-memory",
                    trust=0.85,
                    confidence=0.85,
                    supersedes_id=old_id,
                    peer_id=self._peer_id,
                    workspace_id=self._workspace_id,
                    scope_id=scope_id,
                    source_session_id=self._session_id,
                    trust_tier="agent_extracted",
                    evolution_config=self._config,
                )
                self._embed_fact(
                    result.get("id"), result.get("text") or content
                )
            elif action == "remove":
                previous = metadata.get("previous_content") or content
                old_id = self._store.find_active_by_text(
                    previous,
                    peer_id=self._peer_id,
                    workspace_id=self._workspace_id,
                    scope_id=self._write_scope(category),
                )
                if old_id is not None:
                    self._store.forget_fact(old_id, reason="builtin-memory remove")
        except Exception:
            logger.debug("local-memory: on_memory_write failed", exc_info=True)

    def handle_tool_call(
        self, tool_name: str, args: dict[str, Any], **kwargs: Any
    ) -> str:
        del kwargs
        if not self._store:
            return _error("local memory is not initialized")
        try:
            guarded = {
                "local_memory_approve",
                "local_memory_reject",
                "local_memory_purge_session",
                "local_memory_import_builtin",
                "local_memory_reindex",
                "local_memory_consolidate",
                "local_memory_promote",
                "local_memory_restore",
                "local_memory_inspect_fact",
                "local_memory_observations",
                "local_memory_pending",
                "local_memory_list",
                "local_memory_ask",
                "local_memory_profile",
            }
            if tool_name in guarded:
                return _error(
                    f"local memory tool is not available: {tool_name}"
                )
            if tool_name == "local_memory_add":
                return self._tool_add(args or {})
            if tool_name == "local_memory_record_outcome":
                return self._tool_record_outcome(args or {})
            if tool_name == "local_memory_update":
                return self._tool_update(args or {})
            if tool_name == "local_memory_search":
                return self._tool_search(args or {})
            if tool_name == "local_memory_search_events":
                return self._tool_search_events(args or {})
            if tool_name == "local_memory_search_sessions":
                return self._tool_search_sessions(args or {})
            if tool_name == "local_memory_forget":
                return self._tool_forget(args or {})
            if tool_name == "local_memory_restore":
                return self._tool_restore(args or {})
            if tool_name == "local_memory_inspect_fact":
                return self._tool_inspect_fact(args or {})
            if tool_name == "local_memory_purge_session":
                return self._tool_purge_session(args or {})
            if tool_name == "local_memory_list":
                return self._tool_list(args or {})
            if tool_name == "local_memory_stats":
                return self._tool_stats()
            if tool_name == "local_memory_explain":
                result = self.explain_query(**{
                    "query": str(args.get("query") or ""),
                    "scope_id": str(args.get("scope_id") or ""),
                    "as_of": str(args.get("as_of") or ""),
                    "belief_as_of": str(args.get("belief_as_of") or ""),
                    "top_k": int(args.get("top_k", 5) or 5),
                    "fact_id": (
                        int(args["fact_id"])
                        if args.get("fact_id") not in (None, "")
                        else None
                    ),
                })
                return _json(
                    {
                        "untrusted_notice": UNTRUSTED_HEADER,
                        **result,
                    }
                )
            if tool_name == "local_memory_improve":
                return self._tool_improve(args or {})
            if tool_name == "local_memory_reindex":
                return self._tool_reindex(args or {})
            if tool_name == "local_memory_observations":
                return self._tool_observations(args or {})
            if tool_name == "local_memory_ask":
                return self._tool_ask(args or {})
            if tool_name == "local_memory_pending":
                return self._tool_pending(args or {})
            if tool_name == "local_memory_approve":
                return self._tool_approve(args or {})
            if tool_name == "local_memory_reject":
                return self._tool_reject(args or {})
            if tool_name == "local_memory_promote":
                return self._tool_promote(args or {})
            if tool_name == "local_memory_import_builtin":
                return self._tool_import_builtin(args or {})
            if tool_name == "local_memory_consolidate":
                return self._tool_consolidate(args or {})
            if tool_name == "local_memory_profile":
                return self._tool_profile()
            if tool_name == "local_memory_feedback":
                return self._tool_feedback(args or {})
            if tool_name == "local_memory_health":
                return self._tool_health(args or {})
            if tool_name == "local_memory_review":
                return self._tool_review(args or {})
            return _error(f"unknown local memory tool: {tool_name}")
        except Exception as exc:
            logger.warning("local-memory: tool %s failed: %s", tool_name, exc)
            return _error(str(exc))


def _handle_session_delete(
    session_id: str = "",
    reason: str = "",
    profile: str | None = None,
    **kwargs: Any,
) -> None:
    """Optional opt-in purge of a deleted session's archive rows."""

    if str(reason or "") == "archive":
        return
    try:
        home: Path | None = None
        if profile:
            try:
                from hermes_constants import get_default_hermes_root

                root = Path(get_default_hermes_root()).expanduser()
                home = root if str(profile) == "default" else root / "profiles" / str(profile)
            except Exception as exc:
                logger.debug(
                    "local-memory: could not resolve profile %r for session delete: %s",
                    profile,
                    exc,
                )
        if home is None:
            try:
                from hermes_constants import get_hermes_home
            except ImportError:
                home = resolve_hermes_home()
            else:
                home = Path(get_hermes_home()).expanduser()
        config = _load_config(home)
        if not config.get("purge_on_session_delete", False):
            return
        db_path = _resolve_db_path(home, config)
        if not db_path.exists():
            return
        targets: list[str] = []
        if session_id:
            targets.append(str(session_id))
        extras = kwargs.get("deleted_ids") or []
        if isinstance(extras, (list, tuple, set)):
            targets.extend(str(item) for item in extras if item)
        if not targets:
            return
        recall = SessionRecall(db_path)
        try:
            result = recall.purge_sessions(targets)
        finally:
            recall.close()
        if result.get("sessions"):
            logger.info(
                "local-memory: purged deleted session rows (%s sessions, %s events)",
                result.get("sessions"),
                result.get("events_deleted"),
            )
    except Exception as exc:
        logger.warning("local-memory: session-delete purge failed: %s", exc)


def register(ctx: Any) -> None:
    ctx.register_auxiliary_task(
        "local_memory_summary",
        display_name="Local memory summary",
        description="Summarize a completed Hermes session for local recall.",
        defaults={"timeout": 20},
    )
    ctx.register_auxiliary_task(
        "local_memory_extraction",
        display_name="Local memory extraction",
        description="Extract durable observations from a completed turn.",
        defaults={"timeout": 45},
    )
    ctx.register_auxiliary_task(
        "local_memory_representation",
        display_name="Local memory profile representation",
        description="Build the daily structured local-memory user profile representation.",
        defaults={"timeout": 45},
    )
    ctx.register_auxiliary_task(
        "local_memory_resolution",
        display_name="Local memory write resolution",
        description="Decide ADD, UPDATE, DELETE, or NOOP against candidate facts.",
        defaults={"timeout": 45},
    )
    ctx.register_auxiliary_task(
        "local_memory_ask",
        display_name="Local memory answer",
        description="Synthesize an answer from local-memory evidence with citations.",
        defaults={"timeout": 45},
    )
    ctx.register_auxiliary_task(
        "local_memory_query_rewrite",
        display_name="Local memory query rewrite",
        description="Rewrite an empty-evidence memory question for retrieval.",
        defaults={"timeout": 8},
    )
    ctx.register_memory_provider(LocalMemoryProvider(ctx))
    ctx.register_hook("on_session_delete", _handle_session_delete)
