"""Hermes memory provider: local SQLite facts with FTS5 recall.

Phase 1 stores explicit facts and a redacted raw turn log. Phase 2 adds FTS5
event recall, session summaries, and an optional end-of-session LLM summary.
It still requires no vector database or cloud service.
"""

from __future__ import annotations

import importlib.util
import json
import logging
import re
import sqlite3
import threading
import time
import uuid
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Optional

try:
    from agent.memory_provider import (
        MemoryProvider,
        RecallStatus,
        is_trivial_prompt,
    )
except ImportError:  # standalone use without Hermes core
    class MemoryProvider:
        pre_compress_checkpoint_api_version = 1

    class RecallStatus:
        def __init__(self, label: str, count: int) -> None:
            self.label = label
            self.count = count

    def is_trivial_prompt(text: str) -> bool:
        return not str(text or "").strip()

try:
    from .runtime import spawn_context_thread
except ImportError:  # direct import from the plugin directory
    from core.runtime import spawn_context_thread

from .builtin_import import import_builtin_memories
from .capture import extract_candidates
from .config import (
    CONFIG_FILENAME as CONFIG_FILENAME,
)
from .config import (
    DEFAULT_CONFIG,
    _coerce_config,
    _config_path,
    _load_config,
    _resolve_db_path,
    normalize_preset_config,
    save_user_config_keys,
)
from .config import (
    _coerce_bool as _coerce_bool,
)
from .config import (
    _coerce_string_list as _coerce_string_list,
)
from .config import (
    load_raw_config as load_raw_config,
)
from .config import (
    resolve_hermes_home as resolve_hermes_home,
)
from .conflict import ConflictDetector
from .consolidation import Consolidator
from .distill import Distiller, DistillOptions
from .dream import Dreamer, evolve_fact_links
from .embeddings import (
    EmbeddingIndex,
    EmbeddingTimeoutError,
    build_embedder,
    normalize_embedding_provider,
    resolve_secret_value,
)
from .evolution import enqueue_fact_evolution
from .extraction import (
    EXTRACTION_INSTRUCTIONS,
    EXTRACTION_SCHEMA,
    ObservationResolver,
    build_extraction_input,
    cap_extraction_input,
    category_for_type,
    parse_extraction_result,
    should_extract_turn,
)
from .extraction import evidence_span as evidence_span
from .jobs import JobWorker
from .lifecycle import run_lifecycle as run_lifecycle
from .maintenance import backup_if_due, backup_status, resolve_backup_dir
from .paths import display_path as _display_path
from .promotion import (
    promote_fact_to_builtin,
    promotion_available,
    target_for_fact,
)
from .recall import HEADER as UNTRUSTED_HEADER
from .recall import (
    apply_relative_score_floor,
    build_prefetch_block,
    filter_profile_for_prefetch,
    is_profile_query,
    select_facts,
)
from .resolution import (
    MEM0_INSTRUCTIONS,
    MEM0_SCHEMA,
    apply_mem0_decisions,
    build_mem0_input,
    parse_mem0_decisions,
)
from .scoping import (
    DEFAULT_GLOBAL_CATEGORIES,
    DEFAULT_PROJECT_CATEGORIES,
    ScopeContext,
    is_isolated_scope,
    isolated_session_scope,
    normalize_scope_id,
    read_scope_ids,
    resolve_scope,
    route_scope,
    session_kind,
)
from .scoping import (
    scope_label as scope_label,
)
from .sessions import SessionRecall, clamp_event_chars
from .stages import (
    record_stage,
    stage_from_consolidation,
    stage_from_dream,
)
from .store import (
    CATEGORIES,
    OUTCOME_STATUSES,
    MemoryStore,
    PinnedFactError,
    fact_is_active,
    looks_like_secret,
    normalize_memory_kind,
    normalize_temporal_time,
    normalize_text,
    query_terms,
    redact_for_storage,
    redact_secrets,
    redacted_text_has_content,
    utc_now,
)
from .store import FACT_MEMORY_KINDS as FACT_MEMORY_KINDS
from .store import provenance_kind_for_source as provenance_kind_for_source
from .summary import (
    build_summary,
    clean_messages,
    summarize_with_llm,
    title_from_messages,
)
from .temporal import classify_temporal_intent

logger = logging.getLogger(
    __name__.split(".core.", 1)[0]
    if ".core." in __name__
    else __name__.removesuffix("_common")
)

PROVIDER_NAME = "local-memory"


# Release metadata source of truth for the loaded plugin. doctor's
# release:metadata check compares this literal against plugin.yaml,
# pyproject.toml, and CHANGELOG.md so drift is caught before release.
_PLUGIN_VERSION = "1.5.0"

_ACTIVE_READY_MESSAGE = (
    "Your local-memory is active and ready. Run 'hermes local-memory doctor' "
    "to check your setup or 'hermes local-memory tui' to open the TUI."
)


def _is_compressed_summary_message(message: Any) -> bool:
    """Return True for derived compression summaries, not raw transcript turns."""
    if not isinstance(message, dict):
        return False
    for key in (
        "_compressed_summary",
        "compressed_summary",
        "is_compressed_summary",
    ):
        if message.get(key):
            return True
    if str(message.get("type") or "").lower() in {
        "compressed_summary",
        "compression_summary",
    }:
        return True
    metadata = message.get("metadata")
    if isinstance(metadata, str):
        try:
            metadata = json.loads(metadata)
        except (TypeError, ValueError):
            metadata = None
    if isinstance(metadata, dict):
        for key in (
            "_compressed_summary",
            "compressed_summary",
            "is_compressed_summary",
        ):
            if metadata.get(key):
                return True
        if str(metadata.get("type") or "").lower() in {
            "compressed_summary",
            "compression_summary",
        }:
            return True
    return False


DUPLICATE_IMPORTANCE_BUMP = 0.02
MAX_HISTORICAL_PREFETCH_FACTS = 3


def _json(payload: Any) -> str:
    return json.dumps(payload, ensure_ascii=False)


def _error(message: str) -> str:
    return _json({"error": message})


def _error_meta(
    message: str,
    *,
    code: str = "",
    field: str = "",
    hint: str = "",
    **extra: Any,
) -> str:
    """Readable error plus stable machine-readable siblings.

    ``error`` remains a plain string for backward compatibility; ``ok`` is
    false and ``error_code``/``field``/``hint`` are additive top-level keys.
    """

    payload: dict[str, Any] = {"error": str(message), "ok": False}
    if code:
        payload["error_code"] = str(code)
    if field:
        payload["field"] = str(field)
    if hint:
        payload["hint"] = str(hint)
    for key, value in extra.items():
        if key not in payload:
            payload[key] = value
    return _json(payload)


def _arg_bool(args: dict[str, Any] | None, key: str, default: bool = False) -> bool:
    """Read a JSON tool flag without treating strings like ``"false"`` as true."""

    return _coerce_bool((args or {}).get(key), default)


_NOISE_TURN_RE = re.compile(
    r"^\s*(?:"
    r"\[\s*(?:heartbeat|gateway(?:\s+notification)?|scheduled\s+heartbeat|"
    r"notification|system\s+notification)\b"
    r"|heartbeat\b|gateway\s+notification\b|scheduled\s+heartbeat\b"
    r")",
    re.IGNORECASE,
)
_TURN_MESSAGE_MAX_CHARS = 25_000


def _is_noise_turn_text(text: Any) -> bool:
    return bool(_NOISE_TURN_RE.search(str(text or "")))


def _split_turn_text(text: Any, limit: int = _TURN_MESSAGE_MAX_CHARS) -> list[str]:
    """Split oversized text on paragraph, sentence, then word boundaries."""

    value = str(text or "")
    if not value:
        return []
    limit = max(1000, int(limit))
    if len(value) <= limit:
        return [value]
    prefix = "[continued] "
    chunks: list[str] = []
    remaining = value
    first = True
    while remaining:
        room = limit if first else max(1, limit - len(prefix))
        if len(remaining) <= room:
            piece = remaining if first else prefix + remaining
            chunks.append(piece)
            break
        segment = remaining[:room]
        cut = 0
        for separator in ("\n\n", ". ", " "):
            found = segment.rfind(separator)
            if found >= 0:
                candidate = found + (2 if separator == ". " else 0)
                if candidate >= max(1, int(room * 0.3)):
                    cut = candidate
                    break
        if cut <= 0:
            cut = room
        piece = remaining[:cut].rstrip()
        if not piece:
            piece = remaining[:room]
        if not first:
            piece = prefix + piece
        chunks.append(piece)
        remaining = remaining[cut:].lstrip()
        first = False
    return chunks


__all__ = [
    "Any",
    "CATEGORIES",
    "CONFIG_FILENAME",
    "Callable",
    "ConflictDetector",
    "Consolidator",
    "DEFAULT_CONFIG",
    "DEFAULT_GLOBAL_CATEGORIES",
    "DEFAULT_PROJECT_CATEGORIES",
    "DUPLICATE_IMPORTANCE_BUMP",
    "DistillOptions",
    "Distiller",
    "Dreamer",
    "EXTRACTION_INSTRUCTIONS",
    "EXTRACTION_SCHEMA",
    "FACT_MEMORY_KINDS",
    "EmbeddingIndex",
    "EmbeddingTimeoutError",
    "JobWorker",
    "MAX_HISTORICAL_PREFETCH_FACTS",
    "MEM0_INSTRUCTIONS",
    "MEM0_SCHEMA",
    "MemoryProvider",
    "MemoryStore",
    "OUTCOME_STATUSES",
    "ObservationResolver",
    "Optional",
    "PROVIDER_NAME",
    "Path",
    "PinnedFactError",
    "RecallStatus",
    "ScopeContext",
    "SessionRecall",
    "UNTRUSTED_HEADER",
    "_ACTIVE_READY_MESSAGE",
    "_NOISE_TURN_RE",
    "_PLUGIN_VERSION",
    "_TURN_MESSAGE_MAX_CHARS",
    "_arg_bool",
    "_coerce_bool",
    "_coerce_config",
    "_coerce_string_list",
    "_config_path",
    "_display_path",
    "_error",
    "_error_meta",
    "_is_compressed_summary_message",
    "_is_noise_turn_text",
    "_json",
    "_load_config",
    "_resolve_db_path",
    "_split_turn_text",
    "apply_mem0_decisions",
    "apply_relative_score_floor",
    "backup_if_due",
    "backup_status",
    "build_embedder",
    "build_extraction_input",
    "build_mem0_input",
    "build_prefetch_block",
    "build_summary",
    "cap_extraction_input",
    "category_for_type",
    "clamp_event_chars",
    "classify_temporal_intent",
    "clean_messages",
    "datetime",
    "enqueue_fact_evolution",
    "evidence_span",
    "evolve_fact_links",
    "extract_candidates",
    "fact_is_active",
    "filter_profile_for_prefetch",
    "import_builtin_memories",
    "importlib",
    "is_isolated_scope",
    "is_profile_query",
    "is_trivial_prompt",
    "isolated_session_scope",
    "json",
    "load_raw_config",
    "logger",
    "logging",
    "looks_like_secret",
    "normalize_embedding_provider",
    "normalize_memory_kind",
    "normalize_preset_config",
    "normalize_scope_id",
    "normalize_temporal_time",
    "normalize_text",
    "parse_extraction_result",
    "parse_mem0_decisions",
    "promote_fact_to_builtin",
    "promotion_available",
    "query_terms",
    "re",
    "read_scope_ids",
    "record_stage",
    "redact_for_storage",
    "redact_secrets",
    "redacted_text_has_content",
    "replace",
    "resolve_backup_dir",
    "resolve_hermes_home",
    "resolve_scope",
    "resolve_secret_value",
    "route_scope",
    "save_user_config_keys",
    "scope_label",
    "select_facts",
    "session_kind",
    "should_extract_turn",
    "spawn_context_thread",
    "sqlite3",
    "stage_from_consolidation",
    "stage_from_dream",
    "summarize_with_llm",
    "target_for_fact",
    "threading",
    "time",
    "timedelta",
    "timezone",
    "title_from_messages",
    "utc_now",
    "uuid",
]
