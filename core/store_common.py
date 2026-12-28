"""SQLite fact store for the local-memory Hermes provider.

Phase 1 is deliberately small: SQLite, FTS5, explicit fact writes, raw turn
events, and no third-party dependencies. Embeddings and LLM extraction are
later phases, not hidden requirements.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import sqlite3
import stat
import threading
import time
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Mapping, Sequence

try:
    from .accel import optional_numpy as _optional_numpy
    from .choices import (
        CATEGORIES,
        FACT_MEMORY_KINDS,
        LINK_RELATIONS,
        MEMORY_KINDS,
        OUTCOME_STATUSES,
        PROVENANCE_KINDS,
        memory_kind_for_category,
        normalize_memory_kind,
        normalize_provenance_kind,
        provenance_kind_for_source,
    )
    from .embeddings import (
        EMBEDDING_TABLE_SQL,
        bump_embedding_cache_epoch,
        chunk_embedding_coverage,
        cosine,
        embedding_index_coverage,
        pack_vector,
        unpack_vector,
    )
    from .evolution import (
        EVOLUTION_LINK_RELATIONS,
        enqueue_fact_evolution,
    )
    from .fact_semantics import active_fact_sql as _active_fact_sql
    from .fact_semantics import fact_is_active, utc_now
    from .hardening import (
        harden_database,
        normalize_unicode_text,
        sqlite_readonly_uri,
    )
    from .retrieval import (
        ASSOCIATIVE_RELATION_WEIGHTS,
        CANDIDATE_POOL,
        anchor_match_score,
        apply_relative_margin,
        derive_evidence_metadata,
        evidence_coverage,
        extract_query_anchors,
        fact_evidence_metadata,
        fact_signal_metadata,
        fused_rrf,
        is_indonesian_query,
        passes_signal_gate,
        select_evidence_rows,
        semantic_fallback_admits,
        suggest_rrf_weights,
    )
    from .stale import stale_skip_reason
    from .temporal import (
        classify_temporal_intent,
        fact_temporal_score,
        is_historical_query,
    )
    from .turn_index import build_event_chunks
    from .vector_search import (
        VECTOR_FORMAT_FLOAT32,
        EventChunkMetadataCache,
        VectorCacheBudgetExceeded,
        VectorMatrixCache,
        build_vector_matrix,
        decode_vector_array,
        encode_vector,
        is_container_vector_blob,
        normalize_vector_format,
    )
except ImportError:  # direct import from the plugin directory
    from core.accel import optional_numpy as _optional_numpy
    from core.choices import (
        CATEGORIES,
        FACT_MEMORY_KINDS,
        LINK_RELATIONS,
        MEMORY_KINDS,
        OUTCOME_STATUSES,
        PROVENANCE_KINDS,
        memory_kind_for_category,
        normalize_memory_kind,
        normalize_provenance_kind,
        provenance_kind_for_source,
    )
    from core.embeddings import (
        EMBEDDING_TABLE_SQL,
        bump_embedding_cache_epoch,
        chunk_embedding_coverage,
        cosine,
        embedding_index_coverage,
        pack_vector,  # noqa: F401 - re-exported for older imports
        unpack_vector,
    )
    from core.evolution import (
        EVOLUTION_LINK_RELATIONS,
        enqueue_fact_evolution,
    )
    from core.fact_semantics import active_fact_sql as _active_fact_sql
    from core.fact_semantics import fact_is_active, utc_now
    from core.hardening import (
        harden_database,
        normalize_unicode_text,
        sqlite_readonly_uri,
    )
    from core.retrieval import (
        ASSOCIATIVE_RELATION_WEIGHTS,
        CANDIDATE_POOL,
        anchor_match_score,
        apply_relative_margin,
        derive_evidence_metadata,
        evidence_coverage,
        extract_query_anchors,
        fact_evidence_metadata,
        fact_signal_metadata,
        fused_rrf,
        is_indonesian_query,
        passes_signal_gate,
        select_evidence_rows,
        semantic_fallback_admits,
        suggest_rrf_weights,
    )
    from core.stale import stale_skip_reason
    from core.temporal import (
        classify_temporal_intent,
        fact_temporal_score,
        is_historical_query,
    )
    from core.turn_index import build_event_chunks
    from core.vector_search import (
        VECTOR_FORMAT_FLOAT32,
        EventChunkMetadataCache,
        VectorCacheBudgetExceeded,
        VectorMatrixCache,
        build_vector_matrix,
        decode_vector_array,
        encode_vector,
        is_container_vector_blob,
        normalize_vector_format,
    )

logger = logging.getLogger(__name__.removesuffix("_common"))

SCHEMA_VERSION = 24
MAX_FACT_CHARS = 8000
# In-memory event-chunk vector cache budget.  Above this the search falls back
# to the filtered SQL scan instead of retaining a large matrix.
EVENT_CHUNK_VECTOR_MAX_ROWS = 50_000
EVENT_CHUNK_VECTOR_MAX_BYTES = 64 * 1024 * 1024
# Bounded page size for observation/session-learning lists.  Review surfaces
# request larger pages than the historical 200-row UI cap; ordinary callers
# still pass their own small limits.
MAX_LIST_LIMIT = 5000

FEEDBACK_SIGNALS = ("helpful", "unhelpful", "harmful", "stale")
FEEDBACK_SOURCES = ("cli", "tui", "agent", "operator")

LINK_ORIGINS = frozenset(
    {"deterministic", "dream", "evolution", "manual", "outcome"}
)

TRUST_TIERS = frozenset(
    {"human_direct", "agent_extracted", "external_tool"}
)
DEFAULT_TRUST_TIER = "agent_extracted"


class SchemaVersionError(RuntimeError):
    """Raised when a database was written by a newer local-memory build."""


class PinnedFactError(ValueError):
    """Raised when an operation would alter a human-pinned rule."""


def _coerce_schema_version(value: Any) -> int:
    try:
        return int(value)
    except (TypeError, ValueError, OverflowError):
        return 0


_SQL_IDENTIFIER_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def _safe_sql_identifier(value: Any, *, kind: str = "identifier") -> str:
    """Return a SQL table/column identifier or raise on anything else.

    Dynamic identifiers are only ever internal constants today; this guard
    keeps that an invariant so future refactors cannot interpolate user input
    into SQL text.
    """

    text = str(value or "")
    if not _SQL_IDENTIFIER_RE.match(text):
        raise ValueError(f"unsafe SQL {kind}: {text!r}")
    return text


_DRIFT_VERSION_RE = re.compile(
    r"(?i)(?<![A-Za-z0-9_.])v(\d+\.\d+\.\d+(?:[-+][0-9A-Za-z.-]+)?)"
    r"(?![0-9A-Za-z_])"
)
_DRIFT_VERSION_WORD_RE = re.compile(
    r"(?i)\b(?:versi|version|rilis|release)\s+[`'\"]?v?"
    r"(\d+\.\d+\.\d+(?:[-+][0-9A-Za-z.-]+)?)[`'\"]?"
)
_DRIFT_SCHEMA_RE = re.compile(
    r"(?i)\b(?:schema|skema)\b[^.;\n]{0,80}?[`'\"]?v(\d{1,3})[`'\"]?"
)


def _extract_drift_tokens(text: Any) -> list[tuple[str, str]]:
    """Return deterministic ``(token, kind)`` version/schema mentions."""

    raw = str(text or "")
    found: dict[str, tuple[int, str]] = {}
    for match in _DRIFT_VERSION_RE.finditer(raw):
        token = "v" + match.group(1).lower()
        found.setdefault(token, (match.start(), "version"))
    for match in _DRIFT_VERSION_WORD_RE.finditer(raw):
        token = "v" + match.group(1).lower()
        found.setdefault(token, (match.start(), "version"))
    for match in _DRIFT_SCHEMA_RE.finditer(raw):
        try:
            number = int(match.group(1))
        except (TypeError, ValueError):
            continue
        token = f"schema v{number}"
        found.setdefault(token, (match.start(), "schema"))
    return [
        (token, kind)
        for token, (_, kind) in sorted(
            found.items(), key=lambda item: (item[1][0], item[0])
        )
    ]


def _execute_script(conn: sqlite3.Connection, script: str) -> None:
    """Execute a script one complete statement at a time.

    ``sqlite3.executescript`` performs an implicit COMMIT before it runs, which
    makes it unusable inside the ``BEGIN IMMEDIATE`` migration transaction.
    Splitting with ``sqlite3.complete_statement`` preserves trigger bodies and
    lets every DDL statement participate in the same transaction.
    """

    buffer = ""
    for line in script.splitlines(keepends=True):
        buffer += line
        if sqlite3.complete_statement(buffer):
            statement = buffer.strip()
            if statement:
                conn.execute(statement)
            buffer = ""
    remainder = buffer.strip()
    if remainder:
        conn.execute(remainder)


# Disk hygiene for a local single-file store: cap the WAL so a busy session
# cannot leave a multi-megabyte sidecar behind.  Checkpointing every 500 pages
# (~2 MB) keeps the WAL bounded while NORMAL synchronous mode keeps the extra
# checkpoint cheap; journal_size_limit then trims the file after each
# checkpoint instead of leaving it at its high-water mark.
WAL_AUTOCHECKPOINT_PAGES = 500
WAL_JOURNAL_SIZE_LIMIT_BYTES = 2 * 1024 * 1024


def configure_connection(
    conn: sqlite3.Connection,
    *,
    foreign_keys: bool = False,
    timeout: float = 5.0,
) -> None:
    """Set WAL and pragmas, retrying mode changes under concurrent opens.

    SQLite returns ``database is locked`` immediately for a journal-mode
    change instead of honoring ``busy_timeout``.  A short retry loop lets
    several processes opening the same database serialize instead of failing
    at construction time.
    """

    conn.execute("PRAGMA busy_timeout=5000")
    deadline = time.monotonic() + max(0.1, float(timeout))
    while True:
        try:
            conn.execute("PRAGMA journal_mode=WAL")
            break
        except sqlite3.OperationalError as exc:
            if "locked" not in str(exc).lower() or time.monotonic() >= deadline:
                raise
            time.sleep(0.05)
    conn.execute("PRAGMA synchronous=NORMAL")
    try:
        conn.execute(f"PRAGMA wal_autocheckpoint={WAL_AUTOCHECKPOINT_PAGES}")
        conn.execute(
            f"PRAGMA journal_size_limit={WAL_JOURNAL_SIZE_LIMIT_BYTES}"
        )
    except sqlite3.Error:
        pass
    # Zero freed pages so a hard purge does not leave recoverable plaintext.
    # This is connection-wide and safe for a small local store.
    conn.execute("PRAGMA secure_delete=ON")
    if foreign_keys:
        conn.execute("PRAGMA foreign_keys=ON")
    try:
        for row in conn.execute("PRAGMA database_list").fetchall():
            path = str(row[2] or "")
            if path:
                harden_database(path)
    except sqlite3.Error:
        pass

DELETED_SESSIONS_SQL = """
CREATE TABLE IF NOT EXISTS deleted_sessions (
    session_id   TEXT PRIMARY KEY,
    peer_id      TEXT NOT NULL DEFAULT 'local-user',
    workspace_id TEXT NOT NULL DEFAULT 'hermes',
    scope_id     TEXT NOT NULL DEFAULT '',
    title        TEXT NOT NULL DEFAULT '',
    summary      TEXT NOT NULL DEFAULT '',
    deleted_at   TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_deleted_sessions_scope
    ON deleted_sessions (workspace_id, scope_id, deleted_at);
"""

_STOPWORDS = frozenset(
    """
    yang dan di ke dari untuk dengan pada ini itu adalah ada tidak bukan aku kamu
    saya anda kita kami dia mereka atau juga sudah belum akan bisa harus karena
    jadi jika kalau tapi namun saja lebih paling sangat gimana bagaimana apa siapa
    kapan dimana mana mengapa kenapa tolong coba halo hai ya ok okay the a an and
    or of to in on for with at by from is are was were be been being this that
    these those it its i you he she we they my your his her our their not no yes
    do does did have has had can could should would will shall may might must
    """.split()
)

_NEGATIONS = frozenset(
    {"tidak", "bukan", "jangan", "nggak", "gak", "never", "not", "no"}
)

_WORD_RE = re.compile(r"[^\W_]+", re.UNICODE)
_SPACE_RE = re.compile(r"[ \t\r\f\v]+")

_SECRET_PATTERNS: tuple[re.Pattern[str], ...] = (
    # Private keys must be handled before truncation and before the generic
    # key/value rules below.
    re.compile(
        r"-----BEGIN (?:[A-Z0-9]+ +)*PRIVATE KEY-----.*?"
        r"-----END (?:[A-Z0-9]+ +)*PRIVATE KEY-----",
        re.IGNORECASE | re.DOTALL,
    ),
    re.compile(
        r"-----BEGIN (?:[A-Z0-9]+ +)*PRIVATE KEY-----.*",
        re.IGNORECASE | re.DOTALL,
    ),
    # Authorization schemes first: the generic `authorization: <value>` rule
    # would otherwise consume only the scheme and leave the credential behind.
    re.compile(
        r"(?i)\b(?:Proxy-)?Authorization\s*[:=]\s*Bearer\s+"
        r"[A-Za-z0-9._~+/=-]{20,}"
    ),
    re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+/=-]{20,}\b"),
    re.compile(
        r"(?i)\b(?:Proxy-)?Authorization\s*[:=]\s*Basic\s+"
        r"[A-Za-z0-9+/=]{6,}"
    ),
    # Bare "Basic <value>" only when the value has base64 signals.  Without
    # this guard, ordinary prose such as "Basic training" is misclassified.
    re.compile(
        r"\bBasic\s+(?=[A-Za-z0-9+/=]{6,}\b)(?=[A-Za-z0-9+/=]*[0-9+/=])"
        r"[A-Za-z0-9+/=]{6,}"
    ),
    # JSON/quoted forms: "api_key": "value" or 'token': 'value'.
    re.compile(
        r"(?i)([\"'])(?:api[_ -]?key|client[_ -]?secret|secret|token|"
        r"password|passwd|authorization)\1\s*[:=]\s*"
        r"(?:\"[^\"]*\"|'[^']*')"
    ),
    re.compile(
        r"(?i)\b(?:api[_ -]?key|secret|token|password|passwd|authorization)\b"
        r"\s*[:=]\s*[^\s,;]{6,}"
    ),
    re.compile(
        r"(?i)\b(?:api[_ -]?key|secret|token|password|passwd|authorization)\b"
        r"\s+(?:is|adalah)\s+[^\s,;]{6,}"
    ),
    re.compile(
        r"\b(?:sk|pk|rk|ghp|gho|ghu|ghs|github_pat|xox[baprs]|AKIA|ASIA|"
        r"AIza|hf|npm|glpat)[-_A-Za-z0-9]{12,}\b"
    ),
    re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b"),
    re.compile(r"\b\d{4}[- ]?\d{4}[- ]?\d{4}[- ]?\d{4}\b"),
)


def normalize_text(text: Any) -> str:
    """Redact, trim, collapse horizontal whitespace, drop NULs, cap length.

    Redaction happens before truncation so a secret cannot survive merely
    because its closing marker lies beyond ``MAX_FACT_CHARS``.
    """

    value = normalize_unicode_text(str(text or "").replace("\x00", ""))
    value = redact_secrets(value)
    value = _SPACE_RE.sub(" ", value).strip()
    return value[:MAX_FACT_CHARS]


def content_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def query_terms(text: str, limit: int = 12) -> list[str]:
    """Small, dependency-free tokenizer with Indonesian + English stopwords."""

    terms: list[str] = []
    for raw in _WORD_RE.findall((text or "").lower()):
        if len(raw) < 2 or raw in _STOPWORDS:
            continue
        if raw not in terms:
            terms.append(raw)
        if len(terms) >= limit:
            break
    return terms


def derive_keywords(
    text: Any, category: str = "", limit: int = 8
) -> list[str]:
    """Cheap fallback keywords when the writer did not supply any.

    Frequency-ranked unigrams after the shared Indonesian/English stopword
    filter.  This is deliberately deterministic and dependency-free; curated
    or LLM-generated keywords should still win when available.
    """

    value = normalize_text(text)
    counts: dict[str, int] = {}
    first_seen: dict[str, int] = {}
    for index, raw in enumerate(_WORD_RE.findall(value.lower())):
        token = raw.strip("._-")
        if len(token) < 3 or token in _STOPWORDS:
            continue
        if token.isdigit() and len(token) < 3:
            continue
        counts[token] = counts.get(token, 0) + 1
        first_seen.setdefault(token, index)
    ranked = sorted(
        counts,
        key=lambda token: (
            -counts[token],
            first_seen.get(token, 0),
            -len(token),
            token,
        ),
    )
    result = ranked[: max(1, int(limit))]
    normalized_category = str(category or "").strip().lower()
    if (
        normalized_category in CATEGORIES
        and normalized_category not in result
        and len(result) < limit
    ):
        result.append(normalized_category)
    return result


def looks_like_secret(text: str) -> bool:
    return any(pattern.search(text or "") for pattern in _SECRET_PATTERNS)


def redact_secrets(text: str) -> str:
    """Replace secret-shaped spans with a stable marker.

    The transformation is intentionally deterministic so capture, storage, and
    display paths all produce the same redacted text.  Unicode normalization
    and invisible-character removal happen before matching so a zero-width
    character cannot split a secret or instruction token.
    """

    value = normalize_unicode_text(text or "")
    for pattern in _SECRET_PATTERNS:
        value = pattern.sub("[REDACTED]", value)
    return value


def redacted_text_has_content(text: Any) -> bool:
    """Return whether text still has meaningful content after redaction."""

    remainder = str(text or "").replace("[REDACTED]", "")
    return bool(remainder.strip(" \t\r\n.,;:-_()[]{}'\""))


def redact_for_storage(text: Any, *, field: str = "text") -> str:
    """Normalize and redact text before a SQLite write.

    Secret-only values are rejected instead of being stored as an empty
    ``[REDACTED]`` fact.  Mixed content is preserved with the secret span
    replaced, which keeps the useful, non-sensitive part of a note.
    """

    raw = normalize_unicode_text(str(text or "").replace("\x00", ""))
    if not raw:
        return ""
    # Redact before truncation.  Otherwise a PEM/private-key block whose END
    # marker lies beyond MAX_FACT_CHARS becomes an unterminated block that the
    # full-block regex cannot match, and the truncated key material survives.
    redacted = redact_secrets(raw)
    if redacted != raw and not redacted_text_has_content(redacted):
        if field == "fact text":
            raise ValueError(
                "refusing to store what looks like a secret; "
                "store the env var name only"
            )
        raise ValueError("refusing to store what looks like a secret")
    return normalize_text(redacted)


def _redact_json_value(value: Any) -> Any:
    """Recursively redact strings in JSON-like job/audit payloads."""

    if isinstance(value, str):
        return redact_secrets(value)
    if isinstance(value, list):
        return [_redact_json_value(item) for item in value]
    if isinstance(value, tuple):
        return [_redact_json_value(item) for item in value]
    if isinstance(value, dict):
        return {
            redact_secrets(key) if isinstance(key, str) else key: (
                _redact_json_value(item)
            )
            for key, item in value.items()
        }
    return value


def _feedback_modifier(feedback: dict[str, Any] | None) -> float:
    """Bounded deterministic ranking nudge from aggregated feedback counts.

    Helpful boosts are capped at +0.09, unhelpful/stale penalties at -0.09.
    Harmful signals are gated before this helper runs.
    """

    if not feedback:
        return 0.0
    helpful = max(0, min(3, int(feedback.get("helpful", 0) or 0)))
    unhelpful = max(0, min(3, int(feedback.get("unhelpful", 0) or 0)))
    stale = max(0, min(3, int(feedback.get("stale", 0) or 0)))
    value = 0.03 * helpful - 0.03 * unhelpful - 0.01 * stale
    return round(max(-0.09, min(0.09, value)), 6)


def _clamp(value: Any, low: float, high: float, default: float) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    return max(low, min(high, number))


def _coerce_span_int(value: Any) -> int | None:
    """Return a non-negative character offset or ``None``."""

    if value in (None, ""):
        return None
    try:
        number = int(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if number >= 0 else None


def _normalize_derived_from(value: Any) -> str:
    """Return a JSON array of positive fact ids for ``facts.derived_from``."""

    if isinstance(value, str):
        raw = value.strip()
        if not raw:
            return "[]"
        try:
            value = json.loads(raw)
        except (TypeError, ValueError):
            return "[]"
    items: list[int] = []
    if isinstance(value, (list, tuple, set, frozenset)):
        for item in value:
            try:
                number = int(item)
            except (TypeError, ValueError, OverflowError):
                continue
            if number > 0 and number not in items:
                items.append(number)
    return json.dumps(items)


def _fts_query(terms: Sequence[str]) -> str:
    return " OR ".join(f'"{term}"*' for term in terms)


def _scope_predicate(
    column: str,
    *,
    scope_id: str = "",
    scope_ids: Sequence[str] | None = None,
    all_scopes: bool = False,
) -> tuple[str, list[Any]]:
    """Build a scope filter while preserving the legacy ``scope_id`` API.

    An omitted/empty ``scope_id`` historically meant "no filter" and remains
    that way.  New callers pass ``scope_ids=[""]`` for exact Global, a
    Global-plus-project list, or ``all_scopes=True`` for the old unfiltered
    behavior.
    """

    column_text = str(column or "")
    parts = column_text.split(".")
    if len(parts) > 2 or any(not _SQL_IDENTIFIER_RE.match(part) for part in parts):
        raise ValueError(f"unsafe SQL scope column: {column_text!r}")
    if all_scopes:
        return "", []
    if scope_ids is not None:
        values = list(dict.fromkeys(str(value or "") for value in scope_ids))
        if not values:
            return " AND 0", []
        placeholders = ",".join("?" for _ in values)
        return f" AND {column} IN ({placeholders})", values
    if scope_id:
        return f" AND {column} = ?", [str(scope_id)]
    return "", []


def normalize_trust_tier(value: Any) -> str:
    tier = str(value or DEFAULT_TRUST_TIER).strip().lower()
    return tier if tier in TRUST_TIERS else DEFAULT_TRUST_TIER


def normalize_link_relation(value: Any) -> str:
    relation = str(value or "related").strip().lower()
    if relation not in LINK_RELATIONS:
        raise ValueError(f"unsupported link relation: {relation!r}")
    return relation


def normalize_link_origin(value: Any) -> str:
    origin = str(value or "manual").strip().lower()
    if origin not in LINK_ORIGINS:
        raise ValueError(f"unsupported link origin: {origin!r}")
    return origin


def normalize_outcome_status(value: Any) -> str:
    status = str(value or "").strip().lower()
    if status not in OUTCOME_STATUSES:
        raise ValueError(f"unsupported outcome status: {status!r}")
    return status


def _link_temporal_predicate(
    alias: str,
    *,
    include_inactive: bool = False,
    as_of: str = "",
    belief_as_of: str = "",
) -> tuple[str, list[Any]]:
    clauses: list[str] = []
    params: list[Any] = []
    if as_of:
        clauses.append(
            f"{alias}.valid_from <= ? AND "
            f"({alias}.valid_to IS NULL OR {alias}.valid_to > ?)"
        )
        params.extend([as_of, as_of])
    if belief_as_of:
        clauses.append(
            f"COALESCE({alias}.recorded_at, {alias}.created_at) <= ? AND "
            f"({alias}.superseded_at IS NULL OR {alias}.superseded_at > ?)"
        )
        params.extend([belief_as_of, belief_as_of])
    if not as_of and not belief_as_of and not include_inactive:
        clauses.append(f"{alias}.valid_to IS NULL")
    return (" AND " + " AND ".join(clauses)) if clauses else "", params


_RELATED_SNIPPET_CHARS = 160


def _related_snippet(text: Any, *, limit: int = _RELATED_SNIPPET_CHARS) -> str:
    """Collapse whitespace and trim a related-fact snippet for tool output."""

    clean = " ".join(str(text or "").split())
    limit = max(16, int(limit))
    if len(clean) <= limit:
        return clean
    return clean[: limit - 3].rstrip() + "..."


def normalize_temporal_time(value: Any, *, date_end: bool = False) -> str:
    """Normalize RFC3339/ISO-8601 or YYYY-MM-DD to a UTC second string."""

    text = str(value or "").strip()
    if not text:
        return ""
    try:
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError(f"invalid ISO-8601 timestamp: {text!r}") from exc
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    else:
        parsed = parsed.astimezone(timezone.utc)
    if len(text) == 10:
        parsed = parsed.replace(
            hour=23 if date_end else 0,
            minute=59 if date_end else 0,
            second=59 if date_end else 0,
        )
    return parsed.isoformat(timespec="seconds")


EXPIRY_REASON = "valid_to_expiry"


def _guard_verdict(text: Any, trust_tier: Any) -> Any:
    try:
        from .guard import guard_should_quarantine
    except ImportError:  # direct import from the plugin directory
        from core.guard import guard_should_quarantine
    return guard_should_quarantine(text, trust_tier)


def _fact_visibility_predicate(
    alias: str,
    *,
    include_superseded: bool = False,
    as_of: str = "",
    belief_as_of: str = "",
    now: str = "",
) -> tuple[str, list[Any]]:
    clauses: list[str] = []
    params: list[Any] = []
    current = str(now or utc_now())
    if as_of:
        clauses.append(
            f"{alias}.valid_from <= ? AND "
            f"({alias}.valid_to IS NULL OR {alias}.valid_to > ?)"
        )
        params.extend([as_of, as_of])
    if belief_as_of:
        clauses.append(
            f"COALESCE({alias}.recorded_at, {alias}.created_at) <= ? AND "
            f"({alias}.superseded_at IS NULL OR {alias}.superseded_at > ?)"
        )
        params.extend([belief_as_of, belief_as_of])
    if as_of or belief_as_of:
        # Trash is excluded even when a historical window predates deletion;
        # future time-bound facts remain visible in the present window.
        clauses.append(
            f"({alias}.valid_to IS NULL OR {alias}.valid_to > ? "
            f"OR {alias}.superseded_by IS NOT NULL)"
        )
        params.append(current)
    elif not include_superseded:
        clauses.append(_active_fact_sql(alias))
        params.append(current)
    else:
        clauses.append(
            f"({alias}.valid_to IS NULL OR {alias}.superseded_by IS NOT NULL)"
        )
    return (" AND " + " AND ".join(clauses)) if clauses else "", params


SCHEMA_SQL = DELETED_SESSIONS_SQL + """
CREATE TABLE IF NOT EXISTS meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS schema_migrations (
    version    INTEGER PRIMARY KEY,
    applied_at TEXT NOT NULL
);

INSERT OR IGNORE INTO meta (key, value) VALUES ('schema_version', '9');

CREATE TABLE IF NOT EXISTS events (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id   TEXT NOT NULL,
    turn_id      TEXT NOT NULL,
    role         TEXT NOT NULL,
    content      TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    peer_id      TEXT NOT NULL DEFAULT 'local-user',
    workspace_id TEXT NOT NULL DEFAULT 'hermes',
    scope_id     TEXT NOT NULL DEFAULT '',
    source       TEXT NOT NULL DEFAULT 'turn',
    created_at   TEXT NOT NULL,
    occurred_at  TEXT,
    learned_at   TEXT
);

CREATE UNIQUE INDEX IF NOT EXISTS idx_events_dedup
    ON events (session_id, turn_id, role, content_hash);

CREATE INDEX IF NOT EXISTS idx_events_session
    ON events (session_id, created_at);

CREATE TABLE IF NOT EXISTS facts (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    category        TEXT NOT NULL DEFAULT 'general',
    peer_id         TEXT NOT NULL DEFAULT 'local-user',
    workspace_id    TEXT NOT NULL DEFAULT 'hermes',
    scope_id        TEXT NOT NULL DEFAULT '',
    text            TEXT NOT NULL,
    keywords        TEXT NOT NULL DEFAULT '',
    importance      REAL NOT NULL DEFAULT 0.6,
    confidence      REAL NOT NULL DEFAULT 0.7,
    trust           REAL NOT NULL DEFAULT 0.7,
    valid_from      TEXT NOT NULL,
    valid_to        TEXT,
    superseded_by   INTEGER,
    supersede_reason TEXT,
    source_event_id INTEGER,
    source          TEXT NOT NULL DEFAULT 'agent',
    created_at      TEXT NOT NULL,
    updated_at      TEXT NOT NULL,
    occurred_at     TEXT,
    learned_at      TEXT,
    last_recalled_at TEXT,
    recall_count    INTEGER NOT NULL DEFAULT 0,
    trust_tier      TEXT NOT NULL DEFAULT 'agent_extracted',
    pinned          INTEGER NOT NULL DEFAULT 0,
    quarantine_reason TEXT,
    source_session_id TEXT,
    recorded_at     TEXT,
    superseded_at   TEXT,
    memory_kind     TEXT NOT NULL DEFAULT 'knowledge',
    provenance_kind TEXT NOT NULL DEFAULT 'turn',
    source_span_start INTEGER,
    source_span_end INTEGER,
    derived_from    TEXT NOT NULL DEFAULT '[]'
);

CREATE INDEX IF NOT EXISTS idx_facts_active
    ON facts (valid_to, category);

CREATE INDEX IF NOT EXISTS idx_facts_text
    ON facts (text);

CREATE INDEX IF NOT EXISTS idx_facts_source_event
    ON facts (source_event_id);

CREATE TABLE IF NOT EXISTS fact_history (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    fact_id    INTEGER NOT NULL,
    action     TEXT NOT NULL,
    old_text   TEXT,
    new_text   TEXT,
    created_at TEXT NOT NULL,
    metadata   TEXT
);

CREATE INDEX IF NOT EXISTS idx_fact_history_fact
    ON fact_history (fact_id, created_at);

CREATE TABLE IF NOT EXISTS jobs (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    kind         TEXT NOT NULL,
    payload      TEXT NOT NULL DEFAULT '{}',
    status       TEXT NOT NULL DEFAULT 'queued',
    attempts     INTEGER NOT NULL DEFAULT 0,
    max_attempts INTEGER NOT NULL DEFAULT 3,
    run_after    TEXT NOT NULL,
    created_at   TEXT NOT NULL,
    started_at   TEXT,
    finished_at  TEXT,
    error        TEXT,
    lease_until  TEXT,
    lease_token  TEXT
);

CREATE INDEX IF NOT EXISTS idx_jobs_ready
    ON jobs (status, run_after, id);

CREATE TABLE IF NOT EXISTS recall_metrics (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at   TEXT NOT NULL,
    kind         TEXT NOT NULL,
    query_hash   TEXT NOT NULL,
    query_chars  INTEGER NOT NULL DEFAULT 0,
    latency_ms   REAL NOT NULL DEFAULT 0,
    embed_ms     REAL NOT NULL DEFAULT 0,
    facts_ms     REAL NOT NULL DEFAULT 0,
    sessions_ms  REAL NOT NULL DEFAULT 0,
    profile_ms   REAL NOT NULL DEFAULT 0,
    candidates   INTEGER NOT NULL DEFAULT 0,
    passed       INTEGER NOT NULL DEFAULT 0,
    gate_dropped INTEGER NOT NULL DEFAULT 0,
    top_score    REAL NOT NULL DEFAULT 0,
    injected     INTEGER NOT NULL DEFAULT 0,
    facts        INTEGER NOT NULL DEFAULT 0,
    sessions     INTEGER NOT NULL DEFAULT 0,
    profile      INTEGER NOT NULL DEFAULT 0,
    mode         TEXT NOT NULL DEFAULT '',
    cold         INTEGER NOT NULL DEFAULT 0
);

CREATE INDEX IF NOT EXISTS idx_recall_metrics_created
    ON recall_metrics (created_at DESC);

CREATE TABLE IF NOT EXISTS observations (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id      TEXT NOT NULL,
    event_id        INTEGER,
    peer_id         TEXT NOT NULL DEFAULT 'local-user',
    workspace_id    TEXT NOT NULL DEFAULT 'hermes',
    scope_id        TEXT NOT NULL DEFAULT '',
    text            TEXT NOT NULL,
    type            TEXT NOT NULL DEFAULT 'general',
    confidence      REAL NOT NULL DEFAULT 0.7,
    trust           REAL NOT NULL DEFAULT 0.7,
    evidence        TEXT NOT NULL DEFAULT '',
    status          TEXT NOT NULL DEFAULT 'candidate',
    model           TEXT NOT NULL DEFAULT '',
    prompt_version  TEXT NOT NULL DEFAULT '',
    resolved_fact_id INTEGER,
    conflicts_with  INTEGER,
    conflict_reason TEXT,
    quarantine_reason TEXT,
    valid_to        TEXT,
    created_at      TEXT NOT NULL,
    updated_at      TEXT NOT NULL,
    memory_kind     TEXT NOT NULL DEFAULT ''
);

CREATE INDEX IF NOT EXISTS idx_observations_status
    ON observations (status, created_at);

CREATE INDEX IF NOT EXISTS idx_observations_session
    ON observations (session_id, created_at);

CREATE TABLE IF NOT EXISTS consolidation_runs (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    started_at      TEXT NOT NULL,
    finished_at     TEXT,
    status          TEXT NOT NULL DEFAULT 'running',
    peer_id         TEXT NOT NULL DEFAULT 'local-user',
    workspace_id    TEXT NOT NULL DEFAULT 'hermes',
    facts_scanned   INTEGER NOT NULL DEFAULT 0,
    clusters        INTEGER NOT NULL DEFAULT 0,
    merged          INTEGER NOT NULL DEFAULT 0,
    superseded      INTEGER NOT NULL DEFAULT 0,
    decayed         INTEGER NOT NULL DEFAULT 0,
    representations INTEGER NOT NULL DEFAULT 0,
    details         TEXT NOT NULL DEFAULT '',
    error           TEXT
);

CREATE INDEX IF NOT EXISTS idx_consolidation_runs_started
    ON consolidation_runs (started_at DESC);

CREATE TABLE IF NOT EXISTS representations (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    peer_id       TEXT NOT NULL DEFAULT 'local-user',
    workspace_id  TEXT NOT NULL DEFAULT 'hermes',
    scope_id      TEXT NOT NULL DEFAULT '',
    version       INTEGER NOT NULL,
    text          TEXT NOT NULL,
    model         TEXT NOT NULL DEFAULT 'deterministic',
    source_run_id INTEGER,
    created_at    TEXT NOT NULL,
    UNIQUE(peer_id, version)
);

CREATE INDEX IF NOT EXISTS idx_representations_peer
    ON representations (peer_id, version DESC);

CREATE TABLE IF NOT EXISTS workspaces (
    id         TEXT PRIMARY KEY,
    name       TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS scopes (
    id           TEXT PRIMARY KEY,
    workspace_id TEXT NOT NULL DEFAULT 'hermes',
    name         TEXT NOT NULL DEFAULT '',
    created_at   TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS session_scopes (
    session_id   TEXT NOT NULL,
    scope_id     TEXT NOT NULL,
    workspace_id TEXT NOT NULL DEFAULT 'hermes',
    created_at   TEXT NOT NULL,
    PRIMARY KEY (session_id, scope_id)
);

CREATE VIRTUAL TABLE IF NOT EXISTS facts_fts USING fts5(
    text,
    keywords,
    category,
    content='facts',
    content_rowid='id',
    tokenize='unicode61 remove_diacritics 2'
);

CREATE TRIGGER IF NOT EXISTS facts_ai AFTER INSERT ON facts BEGIN
    INSERT INTO facts_fts (rowid, text, keywords, category)
    VALUES (new.id, new.text, new.keywords, new.category);
END;

CREATE TRIGGER IF NOT EXISTS facts_ad AFTER DELETE ON facts BEGIN
    INSERT INTO facts_fts (facts_fts, rowid, text, keywords, category)
    VALUES ('delete', old.id, old.text, old.keywords, old.category);
END;

CREATE TRIGGER IF NOT EXISTS facts_au AFTER UPDATE OF text, keywords, category ON facts BEGIN
    INSERT INTO facts_fts (facts_fts, rowid, text, keywords, category)
    VALUES ('delete', old.id, old.text, old.keywords, old.category);
    INSERT INTO facts_fts (rowid, text, keywords, category)
    VALUES (new.id, new.text, new.keywords, new.category);
END;

"""

TURN_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS event_chunks (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    event_id        INTEGER NOT NULL,
    session_id      TEXT NOT NULL,
    chunk_index     INTEGER NOT NULL,
    role            TEXT NOT NULL,
    content         TEXT NOT NULL,
    created_at      TEXT NOT NULL,
    occurred_at     TEXT,
    learned_at      TEXT,
    embedding       BLOB,
    embedding_model TEXT NOT NULL DEFAULT '',
    embedding_dim   INTEGER NOT NULL DEFAULT 0,
    content_hash    TEXT NOT NULL,
    FOREIGN KEY (event_id) REFERENCES events(id) ON DELETE CASCADE
);

CREATE UNIQUE INDEX IF NOT EXISTS idx_event_chunks_event_chunk
    ON event_chunks (event_id, chunk_index);

CREATE INDEX IF NOT EXISTS idx_event_chunks_session
    ON event_chunks (session_id, created_at);

CREATE INDEX IF NOT EXISTS idx_event_chunks_hash
    ON event_chunks (content_hash);

CREATE VIRTUAL TABLE IF NOT EXISTS event_chunks_fts USING fts5(
    content,
    role,
    session_id,
    content='event_chunks',
    content_rowid='id',
    tokenize='unicode61 remove_diacritics 2'
);

CREATE TRIGGER IF NOT EXISTS event_chunks_ai AFTER INSERT ON event_chunks BEGIN
    INSERT INTO event_chunks_fts (rowid, content, role, session_id)
    VALUES (new.id, new.content, new.role, new.session_id);
END;

CREATE TRIGGER IF NOT EXISTS event_chunks_ad AFTER DELETE ON event_chunks BEGIN
    INSERT INTO event_chunks_fts (event_chunks_fts, rowid, content, role, session_id)
    VALUES ('delete', old.id, old.content, old.role, old.session_id);
END;

CREATE TRIGGER IF NOT EXISTS event_chunks_au AFTER UPDATE OF content, role, session_id ON event_chunks BEGIN
    INSERT INTO event_chunks_fts (event_chunks_fts, rowid, content, role, session_id)
    VALUES ('delete', old.id, old.content, old.role, old.session_id);
    INSERT INTO event_chunks_fts (rowid, content, role, session_id)
    VALUES (new.id, new.content, new.role, new.session_id);
END;
"""

DREAM_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS fact_links (
    id                    INTEGER PRIMARY KEY AUTOINCREMENT,
    source_fact_id        INTEGER NOT NULL,
    target_fact_id        INTEGER NOT NULL,
    relation              TEXT NOT NULL,
    weight                REAL NOT NULL DEFAULT 0.5,
    confidence            REAL NOT NULL DEFAULT 0.5,
    origin                TEXT NOT NULL DEFAULT 'manual',
    peer_id               TEXT NOT NULL,
    workspace_id          TEXT NOT NULL,
    scope_id              TEXT NOT NULL,
    valid_from            TEXT NOT NULL,
    valid_to              TEXT,
    recorded_at           TEXT NOT NULL,
    superseded_at         TEXT,
    created_at            TEXT NOT NULL,
    updated_at            TEXT NOT NULL,
    last_reinforced_at    TEXT,
    reinforcement_count   INTEGER NOT NULL DEFAULT 0,
    reason                TEXT
);

CREATE UNIQUE INDEX IF NOT EXISTS idx_fact_links_active_unique
    ON fact_links (source_fact_id, target_fact_id, relation)
    WHERE valid_to IS NULL;
CREATE INDEX IF NOT EXISTS idx_fact_links_source
    ON fact_links (source_fact_id, valid_to);
CREATE INDEX IF NOT EXISTS idx_fact_links_target
    ON fact_links (target_fact_id, valid_to);
CREATE INDEX IF NOT EXISTS idx_fact_links_scope
    ON fact_links (scope_id, valid_to);
CREATE INDEX IF NOT EXISTS idx_fact_links_relation
    ON fact_links (relation, valid_to);

CREATE TABLE IF NOT EXISTS fact_outcomes (
    fact_id             INTEGER PRIMARY KEY,
    outcome_status      TEXT NOT NULL,
    evidence_exit_code  INTEGER,
    evidence_summary    TEXT,
    verified_by         TEXT,
    created_at          TEXT NOT NULL,
    updated_at          TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_fact_outcomes_status
    ON fact_outcomes (outcome_status);

CREATE TABLE IF NOT EXISTS dream_runs (
    id                 INTEGER PRIMARY KEY AUTOINCREMENT,
    mode               TEXT NOT NULL,
    scope_id           TEXT,
    facts_scanned      INTEGER NOT NULL DEFAULT 0,
    links_created      INTEGER NOT NULL DEFAULT 0,
    links_reinforced   INTEGER NOT NULL DEFAULT 0,
    links_pruned       INTEGER NOT NULL DEFAULT 0,
    conflicts_queued   INTEGER NOT NULL DEFAULT 0,
    stale_candidates   INTEGER NOT NULL DEFAULT 0,
    cursor_before      INTEGER,
    cursor_after       INTEGER,
    status             TEXT NOT NULL,
    error              TEXT,
    created_at         TEXT NOT NULL
);
"""

V20_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS pipeline_runs (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    kind          TEXT NOT NULL,
    stage         TEXT NOT NULL,
    status        TEXT NOT NULL,
    reason        TEXT NOT NULL DEFAULT '',
    items_in      INTEGER NOT NULL DEFAULT 0,
    items_out     INTEGER NOT NULL DEFAULT 0,
    llm_calls     INTEGER NOT NULL DEFAULT 0,
    duration_ms   REAL NOT NULL DEFAULT 0,
    watermark     TEXT NOT NULL DEFAULT '',
    run_id        INTEGER,
    session_id    TEXT NOT NULL DEFAULT '',
    scope_id      TEXT NOT NULL DEFAULT '',
    workspace_id  TEXT NOT NULL DEFAULT 'hermes',
    peer_id       TEXT NOT NULL DEFAULT 'local-user',
    details       TEXT NOT NULL DEFAULT '{}',
    created_at    TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_pipeline_runs_kind_created
    ON pipeline_runs (kind, created_at DESC);

CREATE TABLE IF NOT EXISTS session_learnings (
    id                INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id        TEXT NOT NULL,
    peer_id           TEXT NOT NULL DEFAULT 'local-user',
    workspace_id      TEXT NOT NULL DEFAULT 'hermes',
    scope_id          TEXT NOT NULL DEFAULT '',
    text              TEXT NOT NULL,
    content_hash      TEXT NOT NULL,
    turn_ids          TEXT NOT NULL DEFAULT '[]',
    source_event_id   INTEGER,
    evidence_summary  TEXT NOT NULL DEFAULT '',
    helpfulness       REAL NOT NULL DEFAULT 0.5,
    watermark         TEXT NOT NULL,
    status            TEXT NOT NULL DEFAULT 'candidate',
    fact_id           INTEGER,
    resolved_at       TEXT,
    resolved_by       TEXT,
    resolution_reason TEXT,
    created_at        TEXT NOT NULL,
    updated_at        TEXT NOT NULL,
    UNIQUE(session_id, watermark, content_hash)
);

CREATE INDEX IF NOT EXISTS idx_session_learnings_status
    ON session_learnings (status, created_at DESC);

CREATE INDEX IF NOT EXISTS idx_session_learnings_session
    ON session_learnings (session_id, created_at DESC);

CREATE TABLE IF NOT EXISTS session_learning_watermarks (
    session_id     TEXT NOT NULL,
    peer_id        TEXT NOT NULL DEFAULT 'local-user',
    workspace_id   TEXT NOT NULL DEFAULT 'hermes',
    scope_id       TEXT NOT NULL DEFAULT '',
    watermark      TEXT NOT NULL,
    last_event_id  INTEGER,
    updated_at     TEXT NOT NULL,
    PRIMARY KEY (session_id, peer_id, workspace_id, scope_id)
);

CREATE TABLE IF NOT EXISTS conflict_resolutions (
    id                    INTEGER PRIMARY KEY AUTOINCREMENT,
    fact_id               INTEGER,
    conflicting_fact_id   INTEGER,
    resolution            TEXT NOT NULL,
    reason                TEXT NOT NULL DEFAULT '',
    resolved_by           TEXT NOT NULL DEFAULT 'local-user',
    resolved_at           TEXT NOT NULL,
    created_at            TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_conflict_resolutions_fact
    ON conflict_resolutions (fact_id, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_conflict_resolutions_conflict
    ON conflict_resolutions (conflicting_fact_id, created_at DESC);
"""

V21_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS retrieval_feedback (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    fact_id    INTEGER NOT NULL,
    query      TEXT NOT NULL DEFAULT '',
    signal     TEXT NOT NULL,
    reason     TEXT NOT NULL DEFAULT '',
    source     TEXT NOT NULL DEFAULT 'cli',
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_retrieval_feedback_fact
    ON retrieval_feedback (fact_id, signal);

CREATE INDEX IF NOT EXISTS idx_retrieval_feedback_created
    ON retrieval_feedback (created_at DESC);
"""

# Schema 22 keeps the FTS mirrors in sync only for the columns they index.
# The pre-v22 triggers fired on any UPDATE, so a recall-counter bump rewrote a
# facts_fts row and an embedding backfill rewrote an event_chunks_fts row.
V22_SCHEMA_SQL = """
DROP TRIGGER IF EXISTS facts_au;

CREATE TRIGGER IF NOT EXISTS facts_au AFTER UPDATE OF text, keywords, category ON facts BEGIN
    INSERT INTO facts_fts (facts_fts, rowid, text, keywords, category)
    VALUES ('delete', old.id, old.text, old.keywords, old.category);
    INSERT INTO facts_fts (rowid, text, keywords, category)
    VALUES (new.id, new.text, new.keywords, new.category);
END;

DROP TRIGGER IF EXISTS event_chunks_au;

CREATE TRIGGER IF NOT EXISTS event_chunks_au AFTER UPDATE OF content, role, session_id ON event_chunks BEGIN
    INSERT INTO event_chunks_fts (event_chunks_fts, rowid, content, role, session_id)
    VALUES ('delete', old.id, old.content, old.role, old.session_id);
    INSERT INTO event_chunks_fts (rowid, content, role, session_id)
    VALUES (new.id, new.content, new.role, new.session_id);
END;
"""

SCHEMA_SQL = (
    SCHEMA_SQL
    + TURN_SCHEMA_SQL
    + DREAM_SCHEMA_SQL
    + V20_SCHEMA_SQL
    + V21_SCHEMA_SQL
)


def _embedding_prune_summary(
    coverage: dict[str, Any], model: str
) -> dict[str, Any]:
    """Describe whether inactive-model vectors may be removed safely.

    Pruning is allowed only when the active model covers every active fact and
    session summary.  Empty databases are not enough: without eligible rows we
    cannot prove that a partial backfill did not leave the active model behind.
    """

    active_model = str(model or "")
    stale_vectors = int(coverage.get("stale_vectors") or 0)
    eligible_total = int(coverage.get("eligible_total") or 0)
    complete = bool(coverage.get("complete"))
    if not active_model:
        reason = "active embedding model is unknown"
    elif not eligible_total:
        reason = "no active facts or summaries to cover"
    elif not complete:
        reason = (
            "active model coverage is "
            f"{float(coverage.get('coverage') or 0.0) * 100:.1f}%; need 100%"
        )
    elif stale_vectors <= 0:
        reason = "no stale embedding vectors"
    else:
        reason = "active model coverage is complete; stale vectors are eligible"
    eligible = bool(active_model and eligible_total and complete and stale_vectors)
    return {
        "active_embedding_model": active_model,
        "coverage_status": str(coverage.get("coverage_status") or ""),
        "embedding_coverage": float(coverage.get("coverage") or 0.0),
        "embedding_coverage_complete": complete,
        "embedding_coverage_facts": float(coverage.get("fact_coverage") or 0.0),
        "embedding_coverage_summaries": float(
            coverage.get("summary_coverage") or 0.0
        ),
        "embedding_eligible_total": eligible_total,
        "embedding_embedded_total": int(coverage.get("embedded_total") or 0),
        "embedding_models": coverage.get("models", []),
        "inactive_embedding_vectors": int(
            coverage.get("inactive_vectors") or 0
        ),
        "stale_embedding_vectors": stale_vectors,
        "stale_embedding_prune_eligible": eligible,
        "stale_embedding_prune_reason": reason,
    }


def _message_text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for part in content:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, dict):
                text = part.get("text")
                if text:
                    parts.append(str(text))
        return "\n".join(parts)
    if isinstance(content, dict):
        text = content.get("text")
        return str(text) if text else ""
    return str(content)

def _recency_score(created_at: Any, now: datetime) -> float:
    """Exponential freshness in [0, 1]; 30-day half-life-ish decay."""
    text = str(created_at or "").strip()
    if not text:
        return 0.5
    try:
        value = datetime.fromisoformat(text.replace("Z", "+00:00"))
        if value.tzinfo is None:
            value = value.replace(tzinfo=timezone.utc)
        age_days = max(0.0, (now - value).total_seconds() / 86400.0)
        return max(0.0, min(1.0, 0.5 ** (age_days / 30.0)))
    except (TypeError, ValueError, OverflowError):
        return 0.5


__all__ = [
    "ASSOCIATIVE_RELATION_WEIGHTS",
    "Any",
    "CANDIDATE_POOL",
    "CATEGORIES",
    "Callable",
    "DEFAULT_TRUST_TIER",
    "DELETED_SESSIONS_SQL",
    "DREAM_SCHEMA_SQL",
    "EMBEDDING_TABLE_SQL",
    "EVENT_CHUNK_VECTOR_MAX_BYTES",
    "EVENT_CHUNK_VECTOR_MAX_ROWS",
    "EVOLUTION_LINK_RELATIONS",
    "EXPIRY_REASON",
    "FACT_MEMORY_KINDS",
    "EventChunkMetadataCache",
    "FEEDBACK_SIGNALS",
    "FEEDBACK_SOURCES",
    "Iterable",
    "Iterator",
    "LINK_ORIGINS",
    "LINK_RELATIONS",
    "MAX_FACT_CHARS",
    "MAX_LIST_LIMIT",
    "MEMORY_KINDS",
    "Mapping",
    "OUTCOME_STATUSES",
    "PROVENANCE_KINDS",
    "Path",
    "PinnedFactError",
    "SCHEMA_SQL",
    "SCHEMA_VERSION",
    "SchemaVersionError",
    "Sequence",
    "TRUST_TIERS",
    "TURN_SCHEMA_SQL",
    "V20_SCHEMA_SQL",
    "V21_SCHEMA_SQL",
    "V22_SCHEMA_SQL",
    "VECTOR_FORMAT_FLOAT32",
    "VectorCacheBudgetExceeded",
    "VectorMatrixCache",
    "WAL_AUTOCHECKPOINT_PAGES",
    "WAL_JOURNAL_SIZE_LIMIT_BYTES",
    "_DRIFT_SCHEMA_RE",
    "_DRIFT_VERSION_RE",
    "_DRIFT_VERSION_WORD_RE",
    "_NEGATIONS",
    "_RELATED_SNIPPET_CHARS",
    "_SECRET_PATTERNS",
    "_SPACE_RE",
    "_SQL_IDENTIFIER_RE",
    "_STOPWORDS",
    "_WORD_RE",
    "_active_fact_sql",
    "_clamp",
    "_coerce_schema_version",
    "_coerce_span_int",
    "_embedding_prune_summary",
    "_execute_script",
    "_extract_drift_tokens",
    "_fact_visibility_predicate",
    "_feedback_modifier",
    "_fts_query",
    "_guard_verdict",
    "_link_temporal_predicate",
    "_message_text",
    "_normalize_derived_from",
    "_optional_numpy",
    "_recency_score",
    "_redact_json_value",
    "_related_snippet",
    "_safe_sql_identifier",
    "_scope_predicate",
    "anchor_match_score",
    "apply_relative_margin",
    "build_event_chunks",
    "build_vector_matrix",
    "bump_embedding_cache_epoch",
    "chunk_embedding_coverage",
    "classify_temporal_intent",
    "configure_connection",
    "content_hash",
    "cosine",
    "datetime",
    "decode_vector_array",
    "derive_evidence_metadata",
    "derive_keywords",
    "embedding_index_coverage",
    "encode_vector",
    "enqueue_fact_evolution",
    "evidence_coverage",
    "extract_query_anchors",
    "fact_evidence_metadata",
    "fact_is_active",
    "fact_signal_metadata",
    "fact_temporal_score",
    "fused_rrf",
    "harden_database",
    "hashlib",
    "is_container_vector_blob",
    "is_historical_query",
    "is_indonesian_query",
    "json",
    "logger",
    "logging",
    "looks_like_secret",
    "memory_kind_for_category",
    "normalize_link_origin",
    "normalize_link_relation",
    "normalize_memory_kind",
    "normalize_outcome_status",
    "normalize_provenance_kind",
    "normalize_temporal_time",
    "normalize_text",
    "normalize_trust_tier",
    "normalize_unicode_text",
    "normalize_vector_format",
    "pack_vector",
    "passes_signal_gate",
    "provenance_kind_for_source",
    "query_terms",
    "re",
    "redact_for_storage",
    "redact_secrets",
    "redacted_text_has_content",
    "select_evidence_rows",
    "semantic_fallback_admits",
    "sqlite3",
    "sqlite_readonly_uri",
    "stale_skip_reason",
    "stat",
    "suggest_rrf_weights",
    "threading",
    "time",
    "timedelta",
    "timezone",
    "unpack_vector",
    "utc_now",
    "uuid",
]
