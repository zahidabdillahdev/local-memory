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
    from .choices import CATEGORIES, LINK_RELATIONS, OUTCOME_STATUSES
    from .embeddings import (
        EMBEDDING_TABLE_SQL,
        bump_embedding_cache_epoch,
        chunk_embedding_coverage,
        cosine,
        embedding_index_coverage,
        pack_vector,  # noqa: F401 - re-exported for older imports
        unpack_vector,
    )
    from .evolution import (
        EVOLUTION_LINK_RELATIONS,
        enqueue_fact_evolution,
    )
    from .fact_semantics import active_fact_sql as _active_fact_sql
    from .fact_semantics import fact_is_active, utc_now  # noqa: F401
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
    from core.choices import CATEGORIES, LINK_RELATIONS, OUTCOME_STATUSES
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
    from core.fact_semantics import fact_is_active, utc_now  # noqa: F401
    from core.hardening import (
        harden_database,
        normalize_unicode_text,
        sqlite_readonly_uri,
    )
    from core.retrieval import (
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

logger = logging.getLogger(__name__)

SCHEMA_VERSION = 23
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
    superseded_at   TEXT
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
    updated_at      TEXT NOT NULL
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


class MemoryStore:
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

    def _schema_state(self) -> tuple[int, int]:
        """Return ``(PRAGMA user_version, meta schema_version)``."""

        user_version = _coerce_schema_version(
            self._conn.execute("PRAGMA user_version").fetchone()[0]
        )
        meta_version = 0
        if self._table_exists("meta"):
            row = self._conn.execute(
                "SELECT value FROM meta WHERE key = 'schema_version'"
            ).fetchone()
            if row is not None:
                meta_version = _coerce_schema_version(row["value"])
        return user_version, meta_version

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

    def _schema_is_current(self, user_version: int, meta_version: int) -> bool:
        if user_version != SCHEMA_VERSION or meta_version != SCHEMA_VERSION:
            return False
        if not all(self._table_exists(table) for table in self._REQUIRED_TABLES):
            return False
        return bool(
            self._conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type = 'index' "
                "AND name = 'idx_fact_links_active_unique'"
            ).fetchone()
        )

    def _ensure_schema(self) -> None:
        """Guard forward versions, fast-path current DBs, then migrate atomically.

        The migration runs under ``BEGIN IMMEDIATE`` so concurrent processes
        serialize before inspecting columns.  A second opener therefore sees
        the first opener's committed columns instead of racing two
        ``ALTER TABLE ... ADD COLUMN`` statements.
        """

        user_version, meta_version = self._schema_state()
        newest = max(user_version, meta_version)
        if newest > SCHEMA_VERSION:
            self._conn.close()
            raise SchemaVersionError(
                f"database schema v{newest} at {self.db_path} is newer than "
                f"supported v{SCHEMA_VERSION}; upgrade local-memory before "
                "opening this database"
            )
        if self._schema_is_current(user_version, meta_version):
            return
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            _execute_script(self._conn, SCHEMA_SQL)
            _execute_script(self._conn, EMBEDDING_TABLE_SQL)
            self._migrate()
            self._conn.commit()
        except Exception:
            self._conn.rollback()
            raise

    def _migrate(self) -> None:
        """Idempotent v1 -> v2 migration for existing profile databases."""
        start_version = max(self._schema_state())
        self._ensure_column("facts", "peer_id", "TEXT NOT NULL DEFAULT 'local-user'")
        self._ensure_column("facts", "workspace_id", "TEXT NOT NULL DEFAULT 'hermes'")
        self._ensure_column("facts", "scope_id", "TEXT NOT NULL DEFAULT ''")
        self._ensure_column("events", "peer_id", "TEXT NOT NULL DEFAULT 'local-user'")
        self._ensure_column("events", "workspace_id", "TEXT NOT NULL DEFAULT 'hermes'")
        self._ensure_column("events", "scope_id", "TEXT NOT NULL DEFAULT ''")
        self._ensure_column("events", "source", "TEXT NOT NULL DEFAULT 'turn'")
        self._ensure_column("events", "occurred_at", "TEXT")
        self._ensure_column("events", "learned_at", "TEXT")
        self._ensure_column("facts", "occurred_at", "TEXT")
        self._ensure_column("facts", "learned_at", "TEXT")
        self._conn.execute(
            "UPDATE events SET source = 'checkpoint' "
            "WHERE turn_id LIKE 'pre-compress%' OR turn_id LIKE 'state:%'"
        )
        self._ensure_column("observations", "workspace_id", "TEXT NOT NULL DEFAULT 'hermes'")
        self._ensure_column("observations", "scope_id", "TEXT NOT NULL DEFAULT ''")
        self._ensure_column("consolidation_runs", "workspace_id", "TEXT NOT NULL DEFAULT 'hermes'")
        self._ensure_column("representations", "workspace_id", "TEXT NOT NULL DEFAULT 'hermes'")
        self._ensure_column("jobs", "lease_until", "TEXT")
        self._ensure_column("jobs", "lease_token", "TEXT")
        self._ensure_column("recall_metrics", "embed_ms", "REAL NOT NULL DEFAULT 0")
        self._ensure_column("recall_metrics", "facts_ms", "REAL NOT NULL DEFAULT 0")
        self._ensure_column("recall_metrics", "sessions_ms", "REAL NOT NULL DEFAULT 0")
        self._ensure_column("recall_metrics", "profile_ms", "REAL NOT NULL DEFAULT 0")
        self._ensure_column("recall_metrics", "cold", "INTEGER NOT NULL DEFAULT 0")
        # session_summaries is owned by sessions.py, but an old database may not
        # have the column yet.  The table is created there; guard for missing table.
        if self._table_exists("session_summaries"):
            self._ensure_column(
                "session_summaries", "peer_id", "TEXT NOT NULL DEFAULT 'local-user'"
            )
            self._ensure_column(
                "session_summaries", "workspace_id", "TEXT NOT NULL DEFAULT 'hermes'"
            )
            self._ensure_column(
                "session_summaries", "scope_id", "TEXT NOT NULL DEFAULT ''"
            )
            self._ensure_column(
                "session_summaries", "card", "TEXT NOT NULL DEFAULT ''"
            )
            self._ensure_column("session_summaries", "deleted_at", "TEXT")
        # Schema 14 adds session tombstones for the Trash workflow.
        _execute_script(self._conn, DELETED_SESSIONS_SQL)
        # Schema 11 added the session card; record that step even when a
        # schema-10 database is opened directly by this schema-12 build.
        self._conn.execute(
            "INSERT OR IGNORE INTO schema_migrations (version, applied_at) "
            "VALUES (11, ?)",
            (utc_now(),),
        )
        # Schema 12 is additive and idempotent: create the selective turn
        # chunk index if it is not present yet.
        _execute_script(self._conn, TURN_SCHEMA_SQL)
        self._conn.execute(
            "INSERT OR IGNORE INTO schema_migrations (version, applied_at) "
            "VALUES (12, ?)",
            (utc_now(),),
        )
        # Schema 13 adds dual timestamps (event time vs. learning time) to
        # events, facts, session summaries, and turn chunks.
        self._ensure_column("event_chunks", "occurred_at", "TEXT")
        self._ensure_column("event_chunks", "learned_at", "TEXT")
        if self._table_exists("session_summaries"):
            self._ensure_column("session_summaries", "occurred_at", "TEXT")
            self._ensure_column("session_summaries", "learned_at", "TEXT")
        self._conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_events_peer ON events (peer_id, created_at)"
        )
        self._conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_facts_peer ON facts (peer_id, valid_to, category)"
        )
        self._conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_facts_workspace ON facts (workspace_id, scope_id, valid_to)"
        )
        self._conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_events_workspace ON events (workspace_id, scope_id, created_at)"
        )
        self._conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_observations_workspace ON observations (workspace_id, scope_id, status)"
        )
        self._conn.execute(
            "INSERT OR IGNORE INTO workspaces (id, name, created_at) VALUES ('hermes', 'Hermes', ?)",
            (utc_now(),),
        )
        # Keep one active singleton job per maintenance/consolidation kind.  Older
        # databases may already contain duplicates, so retire extras before the
        # unique index is created.
        self._conn.execute(
            """
            UPDATE jobs
               SET status = 'failed',
                   finished_at = COALESCE(finished_at, ?),
                   error = COALESCE(error, 'duplicate active job pruned by schema v9 migration')
             WHERE kind IN ('maintenance', 'consolidate', 'dream')
               AND status IN ('queued', 'running')
               AND id NOT IN (
                   SELECT MIN(id) FROM jobs
                    WHERE kind IN ('maintenance', 'consolidate', 'dream')
                      AND status IN ('queued', 'running')
                    GROUP BY kind
               )
            """,
            (utc_now(),),
        )
        self._conn.execute(
            "CREATE UNIQUE INDEX IF NOT EXISTS idx_jobs_singleton_active "
            "ON jobs (kind) WHERE status IN ('queued', 'running') "
            "AND kind IN ('maintenance', 'consolidate', 'dream')"
        )
        self._conn.execute(
            "INSERT OR IGNORE INTO schema_migrations (version, applied_at) VALUES (?, ?)",
            (13, utc_now()),
        )
        # Schema 15 adds conflict lineage/audit fields.  ``superseded_by``
        # already exists in v14, so the migration is additive and preserves
        # all historical rows and payloads.
        self._ensure_column("facts", "supersede_reason", "TEXT")
        self._ensure_column("observations", "conflicts_with", "INTEGER")
        self._ensure_column("observations", "conflict_reason", "TEXT")
        self._conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_facts_superseded_by "
            "ON facts (superseded_by)"
        )
        self._conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_observations_conflicts "
            "ON observations (conflicts_with, status)"
        )
        self._conn.execute(
            "INSERT OR IGNORE INTO schema_migrations (version, applied_at) VALUES (?, ?)",
            (14, utc_now()),
        )
        # Schema 16 scopes persisted representations so a project profile is
        # never injected into another project.
        self._ensure_column(
            "representations", "scope_id", "TEXT NOT NULL DEFAULT ''"
        )
        self._conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_representations_scope "
            "ON representations (peer_id, workspace_id, scope_id, version DESC)"
        )
        self._conn.execute(
            "INSERT OR IGNORE INTO schema_migrations (version, applied_at) VALUES (?, ?)",
            (15, utc_now()),
        )
        self._conn.execute(
            "INSERT OR IGNORE INTO schema_migrations (version, applied_at) VALUES (?, ?)",
            (16, utc_now()),
        )
        if start_version < 17:
            # Schema 17 adds trust/pinning, quarantine metadata, and bi-temporal
            # provenance fields.  All defaults are backward-compatible.
            # ALTER TABLE on an FTS5 external-content table can leave the FTS
            # triggers referencing a stale column layout; drop them for the
            # additive column pass and rebuild after the backfill.
            self._conn.execute("DROP TRIGGER IF EXISTS facts_ai")
            self._conn.execute("DROP TRIGGER IF EXISTS facts_ad")
            self._conn.execute("DROP TRIGGER IF EXISTS facts_au")
            self._conn.execute("DROP TABLE IF EXISTS facts_fts")
            self._ensure_column(
                "facts", "trust_tier", "TEXT NOT NULL DEFAULT 'agent_extracted'"
            )
            self._ensure_column("facts", "pinned", "INTEGER NOT NULL DEFAULT 0")
            self._ensure_column("facts", "quarantine_reason", "TEXT")
            self._ensure_column("facts", "source_session_id", "TEXT")
            self._ensure_column("facts", "recorded_at", "TEXT")
            self._ensure_column("facts", "superseded_at", "TEXT")
            self._ensure_column("observations", "quarantine_reason", "TEXT")
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_facts_temporal "
                "ON facts (valid_from, valid_to, recorded_at, superseded_at)"
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_facts_pinned "
                "ON facts (pinned, valid_to)"
            )
            self._conn.execute(
                "UPDATE facts SET recorded_at = created_at WHERE recorded_at IS NULL"
            )
            self._conn.execute(
                "UPDATE facts SET superseded_at = valid_to "
                "WHERE superseded_at IS NULL AND valid_to IS NOT NULL "
                "AND superseded_by IS NOT NULL"
            )
            self._conn.execute(
                "UPDATE facts SET source_session_id = ("
                "  SELECT e.session_id FROM events e WHERE e.id = facts.source_event_id"
                ") WHERE source_session_id IS NULL AND source_event_id IS NOT NULL"
            )
            _execute_script(self._conn, SCHEMA_SQL)
            self._conn.execute(
                "INSERT INTO facts_fts(facts_fts) VALUES ('rebuild')"
            )
            self._conn.execute(
                "INSERT OR IGNORE INTO schema_migrations (version, applied_at) VALUES (?, ?)",
                (17, utc_now()),
            )
        # Schema 18 adds Zettelkasten links, outcome evidence, and dream-run
        # auditing as additive side tables.  facts and facts_fts are untouched.
        self._conn.execute("DROP INDEX IF EXISTS idx_jobs_singleton_active")
        self._conn.execute(
            "CREATE UNIQUE INDEX IF NOT EXISTS idx_jobs_singleton_active "
            "ON jobs (kind) WHERE status IN ('queued', 'running') "
            "AND kind IN ('maintenance', 'consolidate', 'dream')"
        )
        self._conn.execute(
            "INSERT OR IGNORE INTO schema_migrations (version, applied_at) VALUES (?, ?)",
            (18, utc_now()),
        )
        # Schema 19 rebuilds fact_links with a partial unique index on active
        # rows only.  Retired rows remain immutable history for as_of queries.
        self._rebuild_fact_links_v19()
        self._conn.execute(
            "INSERT OR IGNORE INTO schema_migrations (version, applied_at) VALUES (?, ?)",
            (19, utc_now()),
        )
        # Schema 20 adds pipeline/stage run summaries, gated session
        # learnings, idempotent watermarks, and conflict-resolution metadata.
        self._ensure_column("observations", "resolved_at", "TEXT")
        self._ensure_column("observations", "resolved_by", "TEXT")
        self._ensure_column("observations", "resolution_reason", "TEXT")
        _execute_script(self._conn, V20_SCHEMA_SQL)
        self._conn.execute(
            "INSERT OR IGNORE INTO schema_migrations (version, applied_at) VALUES (?, ?)",
            (20, utc_now()),
        )
        # Schema 21 adds deterministic retrieval feedback used to calibrate
        # hybrid recall ranking and expose staleness to quality reports.
        # Additive table only: facts and their FTS triggers are untouched.
        _execute_script(self._conn, V21_SCHEMA_SQL)
        self._conn.execute(
            "INSERT OR IGNORE INTO schema_migrations (version, applied_at) VALUES (?, ?)",
            (21, utc_now()),
        )
        # Schema 22 scopes the two FTS update triggers to the indexed columns,
        # so recall-counter bumps and chunk embedding backfills stop rewriting
        # FTS rows.  Trigger-only and idempotent: no table is rebuilt, no row
        # is rewritten, and the DROP IF EXISTS makes the step safe to re-run.
        _execute_script(self._conn, V22_SCHEMA_SQL)
        self._conn.execute(
            "INSERT OR IGNORE INTO schema_migrations (version, applied_at) VALUES (?, ?)",
            (22, utc_now()),
        )
        # Schema 23 persists the extracted valid_to on pending observations so
        # it survives the review queue.  Additive only: existing rows keep NULL
        # and are not rewritten.
        self._ensure_column("observations", "valid_to", "TEXT")
        self._conn.execute(
            "INSERT OR IGNORE INTO schema_migrations (version, applied_at) VALUES (?, ?)",
            (23, utc_now()),
        )
        self._conn.execute(
            "INSERT OR REPLACE INTO meta (key, value) VALUES ('schema_version', ?)",
            (str(SCHEMA_VERSION),),
        )
        self._conn.execute(f"PRAGMA user_version={SCHEMA_VERSION}")

    def _rebuild_fact_links_v19(self) -> None:
        row = self._conn.execute(
            "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'fact_links'"
        ).fetchone()
        if row is None:
            return
        table_sql = str(row["sql"] or "")
        if not re.search(r"UNIQUE\s*\(\s*source_fact_id", table_sql, re.IGNORECASE):
            self._conn.execute(
                "CREATE UNIQUE INDEX IF NOT EXISTS idx_fact_links_active_unique "
                "ON fact_links (source_fact_id, target_fact_id, relation) "
                "WHERE valid_to IS NULL"
            )
            return
        self._conn.execute("DROP TABLE IF EXISTS fact_links_v19")
        self._conn.execute(
            """
            CREATE TABLE fact_links_v19 (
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
            )
            """
        )
        self._conn.execute(
            """
            INSERT INTO fact_links_v19 (
                id, source_fact_id, target_fact_id, relation, weight, confidence,
                origin, peer_id, workspace_id, scope_id, valid_from, valid_to,
                recorded_at, superseded_at, created_at, updated_at,
                last_reinforced_at, reinforcement_count, reason
            )
            SELECT
                id, source_fact_id, target_fact_id, relation, weight, confidence,
                origin, peer_id, workspace_id, scope_id, valid_from, valid_to,
                recorded_at, superseded_at, created_at, updated_at,
                last_reinforced_at, reinforcement_count, reason
            FROM fact_links
            """
        )
        self._conn.execute("DROP TABLE fact_links")
        self._conn.execute("ALTER TABLE fact_links_v19 RENAME TO fact_links")
        self._conn.execute(
            "CREATE UNIQUE INDEX IF NOT EXISTS idx_fact_links_active_unique "
            "ON fact_links (source_fact_id, target_fact_id, relation) "
            "WHERE valid_to IS NULL"
        )
        self._conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_fact_links_source "
            "ON fact_links (source_fact_id, valid_to)"
        )
        self._conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_fact_links_target "
            "ON fact_links (target_fact_id, valid_to)"
        )
        self._conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_fact_links_scope "
            "ON fact_links (scope_id, valid_to)"
        )
        self._conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_fact_links_relation "
            "ON fact_links (relation, valid_to)"
        )

    def _table_exists(self, table: str) -> bool:
        row = self._conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table' AND name = ?",
            (table,),
        ).fetchone()
        return row is not None

    def _ensure_column(self, table: str, column: str, definition: str) -> None:
        table_name = _safe_sql_identifier(table, kind="table")
        column_name = _safe_sql_identifier(column, kind="column")
        columns = {
            str(row["name"])
            for row in self._conn.execute(
                f"PRAGMA table_info({table_name})"
            ).fetchall()
        }
        if column_name not in columns:
            self._conn.execute(
                f"ALTER TABLE {table_name} ADD COLUMN {column_name} {definition}"
            )

    # -- lifecycle ---------------------------------------------------------

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def vector_cache_stats(self) -> dict[str, Any]:
        """Return in-memory turn-vector cache counters (diagnostics/tests)."""

        return self._turn_vector_cache.stats()

    def vector_metadata_cache_stats(self) -> dict[str, Any]:
        """Return event-chunk metadata cache counters (diagnostics/tests)."""

        return self._turn_metadata_cache.stats()

    def __enter__(self) -> "MemoryStore":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    # -- facts -------------------------------------------------------------

    def update_keywords(
        self,
        fact_id: int,
        keywords: Iterable[str] | str | None,
        *,
        workspace_id: str = "",
        scope_id: str = "",
    ) -> dict[str, Any]:
        """Replace one fact's keywords; the FTS trigger refreshes the index."""

        if isinstance(keywords, str):
            keyword_list = query_terms(redact_secrets(keywords), 20)
        else:
            keyword_list = []
            for item in keywords or []:
                keyword = redact_secrets(normalize_text(item)).lower()
                if redacted_text_has_content(keyword):
                    keyword_list.append(keyword)
        keywords_text = " ".join(dict.fromkeys(keyword_list))
        with self._lock, self._conn:
            sql = (
                "SELECT id FROM facts "
                "WHERE id = ? AND (valid_to IS NULL OR valid_to > ?)"
            )
            params: list[Any] = [int(fact_id), utc_now()]
            if workspace_id:
                sql += " AND workspace_id = ?"
                params.append(str(workspace_id))
            if scope_id:
                sql += " AND scope_id = ?"
                params.append(str(scope_id))
            row = self._conn.execute(sql, tuple(params)).fetchone()
            if row is None:
                return {"status": "not_found", "id": int(fact_id)}
            self._conn.execute(
                "UPDATE facts SET keywords = ?, updated_at = ? WHERE id = ?",
                (keywords_text, utc_now(), int(fact_id)),
            )
        return {
            "status": "updated",
            "id": int(fact_id),
            "keywords": keywords_text,
        }

    def add_fact(
        self,
        text: Any,
        *,
        category: str = "general",
        keywords: Iterable[str] | str | None = None,
        importance: Any = 0.6,
        confidence: Any = 0.7,
        trust: Any = 0.7,
        source: str = "agent",
        source_event_id: int | None = None,
        supersedes_id: int | None = None,
        reason: str = "",
        supersede_reason: str = "",
        peer_id: str = "local-user",
        workspace_id: str = "hermes",
        scope_id: str = "",
        occurred_at: Any = "",
        learned_at: Any = "",
        valid_to: Any = "",
        allow_scope_move: bool = False,
        trust_tier: str = DEFAULT_TRUST_TIER,
        pinned: bool = False,
        quarantine_reason: str = "",
        source_session_id: str = "",
        reference_time: Any = "",
        allow_pinned_override: bool = False,
        outcome_status: str = "",
        evidence_exit_code: Any = None,
        evidence_summary: Any = "",
        verified_by: Any = "",
        evolution_config: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        clean = redact_for_storage(text, field="fact text")
        if not clean:
            raise ValueError("fact text is empty")

        tier = normalize_trust_tier(trust_tier)
        if pinned:
            tier = "human_direct"
        outcome_status_norm = (
            normalize_outcome_status(outcome_status) if outcome_status else ""
        )
        if outcome_status_norm:
            category = "outcome"
        category = category if category in CATEGORIES else "general"
        exit_code = self._coerce_exit_code(evidence_exit_code)
        outcome_summary = (
            redact_for_storage(evidence_summary, field="outcome evidence")
            if str(evidence_summary or "").strip()
            else ""
        )
        verifier = redact_secrets(str(verified_by or "").strip())[:120]
        if isinstance(keywords, str):
            keyword_list = query_terms(redact_secrets(keywords), 20)
        else:
            keyword_list = []
            for item in keywords or []:
                keyword = redact_secrets(normalize_text(item)).lower()
                if redacted_text_has_content(keyword):
                    keyword_list.append(keyword)
        if not keyword_list:
            keyword_list = derive_keywords(clean, category)
        keywords_text = " ".join(dict.fromkeys(keyword_list))
        importance_f = _clamp(importance, 0.0, 1.0, 0.6)
        confidence_f = _clamp(confidence, 0.0, 1.0, 0.7)
        trust_f = _clamp(trust, 0.0, 1.0, 0.7)
        now = utc_now()
        effective_reason = redact_secrets(
            str(supersede_reason or reason or "")
        )[:500]
        valid_from = normalize_temporal_time(reference_time) or now
        valid_to_time = ""
        if str(valid_to or "").strip():
            valid_to_time = normalize_temporal_time(valid_to)
        if valid_to_time and not effective_reason:
            effective_reason = EXPIRY_REASON
        recorded_at = now
        verdict = _guard_verdict(clean, tier)
        if verdict is not None and not quarantine_reason:
            observation = self.add_observation(
                str(source_session_id or "quarantine"),
                clean,
                event_id=source_event_id,
                peer_id=peer_id,
                type=category,
                confidence=confidence_f,
                trust=trust_f,
                evidence=f"write-gate: {verdict.reason}",
                workspace_id=workspace_id,
                scope_id=scope_id,
                quarantine_reason=verdict.reason,
            )
            return {
                "status": "quarantined",
                "observation_id": int(observation.get("id") or 0),
                "quarantine_reason": verdict.reason,
                "text": clean,
                "trust_tier": tier,
            }

        with self._lock:
            # BEGIN IMMEDIATE takes the write lock before the duplicate and
            # predecessor checks.  Concurrent processes therefore serialize:
            # one inserts, the rest observe the committed row.
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                old_id: int | None = None
                old = None
                if supersedes_id is not None:
                    old = self._conn.execute(
                        "SELECT id, peer_id, workspace_id, scope_id, valid_from, "
                        "pinned, trust_tier FROM facts "
                        "WHERE id = ? AND (valid_to IS NULL OR valid_to > ?)",
                        (int(supersedes_id), now),
                    ).fetchone()
                    if old is None:
                        raise ValueError(
                            f"fact {supersedes_id} does not exist or is already retired"
                        )
                    same_owner = (
                        str(old["peer_id"] or "") == str(peer_id or "local-user")
                        and str(old["workspace_id"] or "")
                        == str(workspace_id or "hermes")
                    )
                    same_scope = str(old["scope_id"] or "") == str(scope_id or "")
                    if not same_owner or (not same_scope and not allow_scope_move):
                        raise ValueError(
                            f"fact {supersedes_id} belongs to another "
                            "peer/workspace/scope; refusing cross-scope supersede"
                        )
                    if bool(old["pinned"]) and not allow_pinned_override:
                        raise PinnedFactError(
                            f"fact {supersedes_id} is a pinned human rule; "
                            "explicit human authorization is required"
                        )
                    old_id = int(old["id"])

                existing_rows = self._conn.execute(
                    "SELECT f.id, f.pinned, f.trust_tier, f.category, "
                    "o.outcome_status AS existing_outcome_status "
                    "FROM facts f LEFT JOIN fact_outcomes o ON o.fact_id = f.id "
                    "WHERE f.text = ? "
                    "AND (f.valid_to IS NULL OR f.valid_to > ?) "
                    "AND f.peer_id = ? AND f.workspace_id = ? AND f.scope_id = ? "
                    "ORDER BY f.pinned DESC, f.id DESC",
                    (
                        clean,
                        now,
                        str(peer_id or "local-user"),
                        str(workspace_id or "hermes"),
                        str(scope_id or ""),
                    ),
                ).fetchall()
                existing = existing_rows[0] if existing_rows else None
                if existing is not None and old_id is None:
                    existing_id = int(existing["id"])
                    existing_category = str(existing["category"] or "general")
                    existing_outcome_status = str(
                        existing["existing_outcome_status"] or ""
                    )
                    distinct_outcome = bool(
                        outcome_status_norm and existing_category != "outcome"
                    )
                    status_conflict = bool(
                        outcome_status_norm
                        and existing_category == "outcome"
                        and existing_outcome_status != outcome_status_norm
                    )
                    if status_conflict and (
                        bool(existing["pinned"]) and not allow_pinned_override
                        or tier != "human_direct"
                    ):
                        self._conn.rollback()
                        observation = self.add_observation(
                            str(source_session_id or "outcome-review"),
                            clean,
                            event_id=source_event_id,
                            peer_id=peer_id,
                            type="outcome",
                            confidence=confidence_f,
                            trust=trust_f,
                            evidence="outcome status conflict",
                            workspace_id=workspace_id,
                            scope_id=scope_id,
                            conflicts_with=existing_id,
                            conflict_reason=(
                                "outcome status change requires human review: "
                                f"{existing_outcome_status or 'unknown'} -> "
                                f"{outcome_status_norm}"
                            ),
                        )
                        return {
                            "id": existing_id,
                            "status": "pending_conflict",
                            "text": clean,
                            "category": "outcome",
                            "conflicts_with": existing_id,
                            "observation_id": int(observation.get("id") or 0),
                            "outcome_status": outcome_status_norm,
                            "reason": "outcome status change requires human review",
                        }
                    if status_conflict:
                        old = self._conn.execute(
                            "SELECT id, peer_id, workspace_id, scope_id, valid_from, "
                            "pinned, trust_tier FROM facts "
                            "WHERE id = ? AND (valid_to IS NULL OR valid_to > ?)",
                            (existing_id, utc_now()),
                        ).fetchone()
                        if old is not None:
                            old_id = existing_id
                    if not distinct_outcome and not status_conflict:
                        duplicate_cleanup = self._retire_duplicate_facts_locked(
                            [int(row["id"]) for row in existing_rows[1:]],
                            existing_id,
                            reason="exact duplicate consolidation",
                            now=now,
                        )
                        if not bool(existing["pinned"]) or allow_pinned_override:
                            self._conn.execute(
                                "UPDATE facts SET trust = MIN(1.0, trust + 0.02), "
                                "importance = MIN(1.0, importance + 0.01), "
                                "recall_count = recall_count + 1, updated_at = ? "
                                "WHERE id = ?",
                                (now, existing_id),
                            )
                            if outcome_status_norm:
                                self._upsert_fact_outcome_locked(
                                    existing_id,
                                    outcome_status=outcome_status_norm,
                                    evidence_exit_code=exit_code,
                                    evidence_summary=outcome_summary,
                                    verified_by=verifier,
                                    now=now,
                                )
                        self._conn.commit()
                        return {
                            "id": existing_id,
                            "status": "duplicate",
                            "text": clean,
                            "category": existing_category,
                            "pinned": bool(existing["pinned"]),
                            "trust_tier": str(existing["trust_tier"] or tier),
                            "outcome_status": outcome_status_norm or None,
                            "duplicates_retired": duplicate_cleanup["retired"],
                            "duplicates_kept": duplicate_cleanup["skipped"],
                        }

                if old_id is not None and not outcome_status_norm:
                    old_outcome = self._conn.execute(
                        "SELECT outcome_status, evidence_exit_code, "
                        "evidence_summary, verified_by FROM fact_outcomes "
                        "WHERE fact_id = ?",
                        (int(old_id),),
                    ).fetchone()
                    if old_outcome is not None:
                        outcome_status_norm = str(old_outcome["outcome_status"])
                        exit_code = old_outcome["evidence_exit_code"]
                        outcome_summary = str(old_outcome["evidence_summary"] or "")
                        verifier = str(old_outcome["verified_by"] or "")
                        category = "outcome"

                cursor = self._conn.execute(
                    """
                    INSERT INTO facts (
                        category, peer_id, workspace_id, scope_id, text, keywords,
                        importance, confidence, trust, valid_from, valid_to,
                        source_event_id, source, created_at, updated_at,
                        occurred_at, learned_at,
                        trust_tier, pinned, quarantine_reason, source_session_id,
                        recorded_at, superseded_at, supersede_reason
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        category,
                        str(peer_id or "local-user"),
                        str(workspace_id or "hermes"),
                        str(scope_id or ""),
                        clean,
                        keywords_text,
                        importance_f,
                        confidence_f,
                        trust_f,
                        valid_from,
                        valid_to_time or None,
                        source_event_id,
                        source,
                        now,
                        now,
                        str(occurred_at or valid_from),
                        str(learned_at or valid_from),
                        tier,
                        int(bool(pinned)),
                        redact_secrets(str(quarantine_reason or ""))[:500] or None,
                        str(source_session_id or ""),
                        recorded_at,
                        None,
                        effective_reason or None,
                    ),
                )
                new_id = int(cursor.lastrowid)
                if outcome_status_norm:
                    self._upsert_fact_outcome_locked(
                        new_id,
                        outcome_status=outcome_status_norm,
                        evidence_exit_code=exit_code,
                        evidence_summary=outcome_summary,
                        verified_by=verifier,
                        now=now,
                    )

                if old_id is not None:
                    old_valid_from = str(old["valid_from"] or "")
                    retire_at = (
                        valid_from
                        if valid_from and valid_from >= old_valid_from
                        else now
                    )
                    retired = self._conn.execute(
                        "UPDATE facts SET valid_to = ?, superseded_by = ?, "
                        "supersede_reason = ?, superseded_at = ?, updated_at = ? "
                        "WHERE id = ? AND (valid_to IS NULL OR valid_to > ?)",
                        (
                            retire_at,
                            new_id,
                            effective_reason,
                            recorded_at,
                            now,
                            old_id,
                            now,
                        ),
                    )
                    if retired.rowcount != 1:
                        # A concurrent writer retired the predecessor between
                        # our check and update.  Roll back the successor so
                        # lineage cannot fork.
                        raise ValueError(
                            f"fact {old_id} was superseded concurrently"
                        )
                    # Keep the retired vector: normal recall filters it out via
                    # valid_to, while historical recall can still find it.
                    self._repoint_links_locked(
                        old_id,
                        new_id,
                        retire_at=retire_at,
                        now=now,
                    )

                self._conn.execute(
                    """
                    INSERT INTO fact_history (
                        fact_id, action, old_text, new_text, created_at, metadata
                    ) VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        new_id,
                        "supersede" if old_id is not None else "add",
                        None,
                        clean,
                        now,
                        json.dumps(
                            {
                                "source": redact_secrets(str(source or "")),
                                "supersedes_id": old_id,
                                "reason": effective_reason,
                                "trust_tier": tier,
                                "pinned": bool(pinned),
                                "source_session_id": str(source_session_id or ""),
                            },
                            ensure_ascii=False,
                        ),
                    ),
                )
                self._conn.commit()
            except Exception:
                self._conn.rollback()
                raise

        # Queue background evolution only after the fact write has committed.
        # ``None`` keeps the low-level primitive opt-in for callers without a
        # runtime config (including direct test/TUI calls); production paths
        # pass their config mapping (which may disable evolution).
        if evolution_config is not None:
            enqueue_fact_evolution(
                self,
                new_id,
                config=evolution_config,
                session_id=str(source_session_id or ""),
                scope_id=str(scope_id or ""),
            )

        return {
            "id": new_id,
            "status": "superseded" if old_id is not None else "created",
            "text": clean,
            "category": category,
            "trust_tier": tier,
            "pinned": bool(pinned),
            "valid_from": valid_from,
            "valid_to": valid_to_time or None,
            "recorded_at": recorded_at,
            "outcome_status": outcome_status_norm or None,
        }

    def record_fact_history(
        self,
        fact_id: int,
        action: str,
        *,
        old_text: str | None = None,
        new_text: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> int:
        """Append an auditable fact-history row (used by background evolution)."""

        payload = json.dumps(
            _redact_json_value(metadata or {}), ensure_ascii=False
        )
        with self._lock, self._conn:
            cursor = self._conn.execute(
                "INSERT INTO fact_history "
                "(fact_id, action, old_text, new_text, created_at, metadata) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (
                    int(fact_id),
                    str(action or "evolve")[:40],
                    old_text,
                    new_text,
                    utc_now(),
                    payload,
                ),
            )
        return int(cursor.lastrowid)

    def record_outcome(
        self,
        text: Any,
        *,
        outcome_status: str,
        related_to: int | None = None,
        relation: str = "",
        category: str = "outcome",
        keywords: Iterable[str] | str | None = None,
        importance: Any = 0.7,
        confidence: Any = 0.8,
        trust: Any = 0.8,
        source: str = "agent",
        source_event_id: int | None = None,
        peer_id: str = "local-user",
        workspace_id: str = "hermes",
        scope_id: str = "",
        source_session_id: str = "",
        trust_tier: str = DEFAULT_TRUST_TIER,
        evidence_exit_code: Any = None,
        evidence_summary: Any = "",
        verified_by: Any = "user",
        evolution_config: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        result = self.add_fact(
            text,
            category=category,
            keywords=keywords,
            importance=importance,
            confidence=confidence,
            trust=trust,
            source=source,
            source_event_id=source_event_id,
            peer_id=peer_id,
            workspace_id=workspace_id,
            scope_id=scope_id,
            source_session_id=source_session_id,
            trust_tier=trust_tier,
            outcome_status=outcome_status,
            evidence_exit_code=evidence_exit_code,
            evidence_summary=evidence_summary,
            verified_by=verified_by,
            evolution_config=(
                evolution_config if evolution_config is not None else {}
            ),
        )
        if (
            related_to is not None
            and result.get("status") in {"created", "duplicate", "superseded"}
            and result.get("id") is not None
        ):
            relation = relation or (
                "mitigates"
                if str(outcome_status).strip().lower() == "workaround"
                else "outcome_of"
            )
            try:
                link = self.add_link(
                    int(result["id"]),
                    int(related_to),
                    relation=relation,
                    weight=0.85,
                    confidence=0.85,
                    origin="outcome",
                    reason="outcome evidence",
                    peer_id=peer_id,
                    workspace_id=workspace_id,
                    scope_id=scope_id,
                )
                result["link"] = link
            except ValueError as exc:
                result["link_error"] = str(exc)
        return result

    def get_fact(
        self,
        fact_id: int,
        *,
        peer_id: str = "",
        workspace_id: str = "",
        scope_id: str = "",
        scope_ids: Sequence[str] | None = None,
        all_scopes: bool = False,
        now: str = "",
    ) -> dict[str, Any] | None:
        sql = f"SELECT * FROM facts WHERE id = ? AND {_active_fact_sql('facts')}"
        params: list[Any] = [int(fact_id), str(now or utc_now())]
        if peer_id:
            sql += " AND peer_id = ?"
            params.append(str(peer_id))
        if workspace_id:
            sql += " AND workspace_id = ?"
            params.append(str(workspace_id))
        scope_sql, scope_params = _scope_predicate(
            "scope_id", scope_id=scope_id, scope_ids=scope_ids, all_scopes=all_scopes
        )
        sql += scope_sql
        params.extend(scope_params)
        with self._lock:
            row = self._conn.execute(sql, tuple(params)).fetchone()
        if row is None:
            return None
        return self._decorate_outcomes([dict(row)])[0]

    def get_fact_any_state(self, fact_id: int) -> dict[str, Any] | None:
        """Return one fact row regardless of active/retired state."""

        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM facts WHERE id = ?", (int(fact_id),)
            ).fetchone()
        return dict(row) if row is not None else None

    def fact_ids_for_scope(
        self,
        *,
        peer_id: str = "",
        workspace_id: str = "",
        scope_id: str = "",
        scope_ids: Sequence[str] | None = None,
        all_scopes: bool = False,
        include_superseded: bool = False,
        as_of: str = "",
        belief_as_of: str = "",
        recorded_as_of: str = "",
        limit: int = 100000,
    ) -> list[int]:
        """Return eligible fact ids for pre-truncation semantic filtering."""

        as_of = normalize_temporal_time(as_of, date_end=True) if as_of else ""
        belief_as_of = (
            normalize_temporal_time(
                belief_as_of or recorded_as_of, date_end=True
            )
            if (belief_as_of or recorded_as_of)
            else ""
        )
        sql = "SELECT id FROM facts WHERE 1=1"
        params: list[Any] = []
        visibility_sql, visibility_params = _fact_visibility_predicate(
            "facts",
            include_superseded=include_superseded,
            as_of=as_of,
            belief_as_of=belief_as_of,
        )
        sql += visibility_sql
        params.extend(visibility_params)
        if peer_id:
            sql += " AND peer_id = ?"
            params.append(str(peer_id))
        if workspace_id:
            sql += " AND workspace_id = ?"
            params.append(str(workspace_id))
        scope_sql, scope_params = _scope_predicate(
            "scope_id", scope_id=scope_id, scope_ids=scope_ids, all_scopes=all_scopes
        )
        sql += scope_sql
        params.extend(scope_params)
        sql += " ORDER BY id DESC LIMIT ?"
        params.append(max(1, int(limit)))
        with self._lock:
            rows = self._conn.execute(sql, tuple(params)).fetchall()
        return [int(row["id"]) for row in rows]

    def conflict_candidate_rows(
        self,
        text: Any,
        *,
        category: str = "general",
        peer_id: str = "local-user",
        workspace_id: str = "hermes",
        scope_id: str = "",
        lexical_limit: int = 200,
        recent_limit: int = 200,
    ) -> list[dict[str, Any]]:
        """Narrow conflict targets without scanning the oldest 1,000 rows.

        FTS provides lexical candidates, while a bounded newest-first window
        keeps recently created single-slot facts visible even when a database
        contains thousands of older active facts.
        """

        terms = query_terms(text)
        rows: list[dict[str, Any]] = []
        if terms:
            try:
                lexical = self._fts_search(
                    terms,
                    limit=max(1, int(lexical_limit)),
                    category=category if category in CATEGORIES else None,
                    peer_id=peer_id,
                    workspace_id=workspace_id,
                    scope_ids=[str(scope_id or "")],
                    include_superseded=False,
                )
            except sqlite3.OperationalError:
                lexical = self._like_search(
                    terms,
                    limit=max(1, int(lexical_limit)),
                    category=category if category in CATEGORIES else None,
                    peer_id=peer_id,
                    workspace_id=workspace_id,
                    scope_ids=[str(scope_id or "")],
                    include_superseded=False,
                )
            rows.extend(dict(row) for row in lexical)
        recent_sql = (
            "SELECT id, category, peer_id, workspace_id, scope_id, text, keywords, "
            "importance, confidence, trust, source, valid_to, superseded_by, "
            "supersede_reason, created_at, updated_at, last_recalled_at, recall_count "
            "FROM facts WHERE (valid_to IS NULL OR valid_to > ?)"
        )
        params: list[Any] = [utc_now()]
        if category in CATEGORIES:
            recent_sql += " AND category = ?"
            params.append(category)
        if peer_id:
            recent_sql += " AND peer_id = ?"
            params.append(str(peer_id))
        if workspace_id:
            recent_sql += " AND workspace_id = ?"
            params.append(str(workspace_id))
        recent_sql += " AND scope_id = ? ORDER BY id DESC LIMIT ?"
        params.extend([str(scope_id or ""), max(1, int(recent_limit))])
        with self._lock:
            recent = self._conn.execute(recent_sql, tuple(params)).fetchall()
        rows.extend(dict(row) for row in recent)
        seen: set[int] = set()
        result: list[dict[str, Any]] = []
        for row in rows:
            fact_id = int(row.get("id") or 0)
            if not fact_id or fact_id in seen:
                continue
            seen.add(fact_id)
            result.append(row)
        return result

    def conflict_boundary_rows(
        self,
        text: Any,
        *,
        category: str = "general",
        peer_id: str = "local-user",
        workspace_id: str = "hermes",
        scope_id: str = "",
        lexical_limit: int = 200,
        recent_limit: int = 200,
    ) -> list[dict[str, Any]]:
        """Return cross-scope/category conflict candidates for review.

        The exact scope/category is deliberately not filtered here: callers
        remove same-boundary rows after inspecting each candidate.  Keeping the
        query broad lets a scoped write notice a conflicting value in another
        project without ever auto-superseding it.
        """

        del category  # category compatibility is decided by ConflictDetector
        terms = query_terms(text)
        rows: list[dict[str, Any]] = []
        if terms:
            try:
                lexical = self._fts_search(
                    terms,
                    limit=max(1, int(lexical_limit)),
                    category=None,
                    peer_id=peer_id,
                    workspace_id=workspace_id,
                    all_scopes=True,
                    include_superseded=False,
                )
            except sqlite3.OperationalError:
                lexical = self._like_search(
                    terms,
                    limit=max(1, int(lexical_limit)),
                    category=None,
                    peer_id=peer_id,
                    workspace_id=workspace_id,
                    all_scopes=True,
                    include_superseded=False,
                )
            rows.extend(dict(row) for row in lexical)
        recent_sql = (
            "SELECT id, category, peer_id, workspace_id, scope_id, text, keywords, "
            "importance, confidence, trust, source, valid_to, superseded_by, "
            "supersede_reason, created_at, updated_at, last_recalled_at, recall_count "
            "FROM facts WHERE (valid_to IS NULL OR valid_to > ?)"
        )
        params: list[Any] = [utc_now()]
        if peer_id:
            recent_sql += " AND peer_id = ?"
            params.append(str(peer_id))
        if workspace_id:
            recent_sql += " AND workspace_id = ?"
            params.append(str(workspace_id))
        recent_sql += " ORDER BY id DESC LIMIT ?"
        params.append(max(1, int(recent_limit)))
        with self._lock:
            recent = self._conn.execute(recent_sql, tuple(params)).fetchall()
        rows.extend(dict(row) for row in recent)
        seen: set[int] = set()
        result: list[dict[str, Any]] = []
        for row in rows:
            fact_id = int(row.get("id") or 0)
            if not fact_id or fact_id in seen:
                continue
            seen.add(fact_id)
            result.append(row)
        return result

    def find_active_by_text(
        self,
        text: Any,
        *,
        peer_id: str = "",
        workspace_id: str = "",
        scope_id: str = "",
    ) -> int | None:
        clean = normalize_text(text)
        if not clean:
            return None
        sql = (
            "SELECT id FROM facts WHERE text = ? "
            "AND (valid_to IS NULL OR valid_to > ?)"
        )
        params: list[Any] = [clean, utc_now()]
        if peer_id:
            sql += " AND peer_id = ?"
            params.append(peer_id)
        if workspace_id:
            sql += " AND workspace_id = ?"
            params.append(workspace_id)
        if scope_id:
            sql += " AND scope_id = ?"
            params.append(scope_id)
        sql += " ORDER BY id DESC LIMIT 1"
        with self._lock:
            row = self._conn.execute(sql, tuple(params)).fetchone()
        return int(row["id"]) if row is not None else None

    def find_event_id(
        self, session_id: str, turn_id: str, role: str = "user"
    ) -> int | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT id FROM events WHERE session_id = ? AND turn_id = ? "
                "AND role = ? ORDER BY id LIMIT 1",
                (str(session_id or ""), str(turn_id or ""), str(role or "user")),
            ).fetchone()
        return int(row["id"]) if row is not None else None

    def find_exact_active_facts(
        self,
        text: Any,
        *,
        peer_id: str = "local-user",
        workspace_id: str = "hermes",
        scope_id: str = "",
        now: str = "",
    ) -> list[int]:
        """Return active fact ids whose normalized text matches exactly.

        Matching is scoped to the same peer/workspace/scope boundary as
        :meth:`add_fact` so a global observation never matches a project fact.
        """

        clean = normalize_text(text)
        if not clean:
            return []
        current = str(now or utc_now())
        sql = (
            "SELECT f.id FROM facts f WHERE f.text = ? AND "
            f"{_active_fact_sql('f')} AND f.superseded_by IS NULL "
            "AND f.peer_id = ? AND f.workspace_id = ? AND f.scope_id = ? "
            "ORDER BY f.pinned DESC, f.id DESC"
        )
        params = (
            clean,
            current,
            str(peer_id or "local-user"),
            str(workspace_id or "hermes"),
            str(scope_id or ""),
        )
        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()
        return [int(row["id"]) for row in rows]

    def find_similar_fact(
        self,
        text: Any,
        *,
        threshold: float = 0.8,
        peer_id: str = "local-user",
        workspace_id: str = "hermes",
        scope_id: str = "",
        scope_ids: Sequence[str] | None = None,
        all_scopes: bool = False,
    ) -> dict[str, Any] | None:
        def content_terms(value: Any) -> set[str]:
            terms = set(query_terms(value, 30))
            # Built-in memory often writes "User ..." while user turns say
            # "aku ..."; ignore those leading identity words when comparing.
            terms.discard("user")
            terms.discard("user")
            # query_terms drops common negation words as stopwords. Keep them
            # as markers so "suka" and "tidak suka" are not treated as equal.
            for raw in re.findall(r"[a-z0-9_]+", str(value or "").lower()):
                if raw in _NEGATIONS:
                    terms.add(f"neg:{raw}")
            return terms

        terms = content_terms(text)
        if not terms:
            return None
        threshold = max(0.5, min(1.0, float(threshold)))
        sql = (
            "SELECT id, text, category FROM facts "
            "WHERE (valid_to IS NULL OR valid_to > ?) "
            "AND peer_id = ? AND workspace_id = ?"
        )
        params: list[Any] = [
            utc_now(),
            str(peer_id or "local-user"),
            str(workspace_id or "hermes"),
        ]
        if scope_ids is None and not all_scopes:
            sql += " AND scope_id = ?"
            params.append(str(scope_id or ""))
        else:
            scope_sql, scope_params = _scope_predicate(
                "scope_id",
                scope_id=scope_id,
                scope_ids=scope_ids,
                all_scopes=all_scopes,
            )
            sql += scope_sql
            params.extend(scope_params)
        sql += " ORDER BY id DESC LIMIT 500"
        with self._lock:
            rows = self._conn.execute(sql, tuple(params)).fetchall()
        for row in rows:
            other = content_terms(row["text"])
            if not other:
                continue
            union = terms | other
            score = len(terms & other) / len(union) if union else 0.0
            if score >= threshold:
                return {
                    "id": int(row["id"]),
                    "text": row["text"],
                    "category": row["category"],
                    "similarity": round(score, 3),
                }
        return None

    def source_event_is_shared(self, fact_id: int) -> bool:
        """True when another fact still cites this fact's source event."""

        with self._lock:
            row = self._conn.execute(
                "SELECT source_event_id FROM facts WHERE id = ?",
                (int(fact_id),),
            ).fetchone()
            if row is None or row["source_event_id"] is None:
                return False
            event_id = int(row["source_event_id"])
            count = self._conn.execute(
                "SELECT COUNT(*) AS n FROM facts "
                "WHERE source_event_id = ? AND id <> ?",
                (event_id, int(fact_id)),
            ).fetchone()["n"]
        return int(count) > 0

    def forget_fact(
        self,
        fact_id: int,
        *,
        hard: bool = False,
        reason: str = "forget",
        actor: str = "",
        stale_only: bool = False,
        peer_id: str = "",
        workspace_id: str = "",
        scope_id: str = "",
        scope_ids: Sequence[str] | None = None,
        all_scopes: bool = False,
        allow_pinned_override: bool = False,
        purge_source: bool = False,
    ) -> dict[str, Any]:
        if stale_only and hard:
            raise ValueError("stale_only archival requires hard=False")
        now = utc_now()
        sql = (
            "SELECT id, text, pinned, source_event_id, category, "
            "recall_count, importance, created_at, valid_to, superseded_by "
            "FROM facts WHERE id = ?"
        )
        params: list[Any] = [int(fact_id)]
        if peer_id:
            sql += " AND peer_id = ?"
            params.append(str(peer_id))
        if workspace_id:
            sql += " AND workspace_id = ?"
            params.append(str(workspace_id))
        scope_sql, scope_params = _scope_predicate(
            "scope_id", scope_id=scope_id, scope_ids=scope_ids, all_scopes=all_scopes
        )
        sql += scope_sql
        params.extend(scope_params)
        with self._lock, self._conn:
            if stale_only:
                # Serialize the stale re-check and soft archive update so a
                # concurrent writer cannot change eligibility between them.
                self._conn.execute("BEGIN IMMEDIATE")
            row = self._conn.execute(sql, tuple(params)).fetchone()
            if row is None:
                return {"status": "not_found", "id": int(fact_id)}
            if stale_only:
                row_data = dict(row)
                if bool(row["pinned"]):
                    return {
                        "status": "skipped",
                        "id": int(fact_id),
                        "reason": "pinned",
                    }
                if not fact_is_active(row_data, now=now):
                    return {
                        "status": "skipped",
                        "id": int(fact_id),
                        "reason": "not_active",
                    }
                skip_reason = stale_skip_reason(row_data, now=now)
                if skip_reason:
                    return {
                        "status": "skipped",
                        "id": int(fact_id),
                        "reason": skip_reason,
                    }
            if bool(row["pinned"]) and not allow_pinned_override:
                raise PinnedFactError(
                    f"fact {fact_id} is a pinned human rule; "
                    "explicit human authorization is required"
                )

            fact_text = str(row["text"] or "")
            if hard:
                purged = self._purge_fact_locked(
                    int(fact_id),
                    source_event_id=(
                        int(row["source_event_id"])
                        if row["source_event_id"] is not None
                        else None
                    ),
                    purge_source=bool(purge_source),
                )
                result: dict[str, Any] = {
                    "status": "hard_deleted",
                    "id": int(fact_id),
                    "text": fact_text,
                }
                if purge_source:
                    result["purged"] = purged
                result["source_event_id"] = (
                    int(row["source_event_id"])
                    if row["source_event_id"] is not None
                    else None
                )
                event_id = result["source_event_id"]
                if event_id is not None:
                    retained = self._conn.execute(
                        "SELECT 1 FROM events WHERE id = ?", (int(event_id),)
                    ).fetchone()
                    shared = self._conn.execute(
                        "SELECT COUNT(*) AS n FROM facts WHERE source_event_id = ?",
                        (int(event_id),),
                    ).fetchone()["n"]
                    result["source_event_retained"] = retained is not None
                    result["source_event_shared"] = int(shared) > 0
                    result["source_event_redacted"] = bool(
                        purged.get("events_redacted", 0)
                    )
                    result["source_event_purged"] = retained is None
                else:
                    result["source_event_retained"] = False
                    result["source_event_shared"] = False
                    result["source_event_redacted"] = False
                    result["source_event_purged"] = False
                return result

            self._conn.execute(
                "UPDATE facts SET valid_to = ?, updated_at = ?, "
                "supersede_reason = CASE WHEN supersede_reason = ? "
                "THEN NULL ELSE supersede_reason END "
                "WHERE id = ? AND (valid_to IS NULL OR valid_to > ?)",
                (now, now, EXPIRY_REASON, int(fact_id), utc_now()),
            )
            self._conn.execute(
                "DELETE FROM embeddings WHERE owner_type = 'fact' AND owner_id = ?",
                (str(int(fact_id)),),
            )
            bump_embedding_cache_epoch(self._conn)
            metadata: dict[str, Any] = {
                "reason": redact_secrets(str(reason or ""))
            }
            actor_text = redact_secrets(str(actor or "")).strip()
            if actor_text:
                metadata["actor"] = actor_text
            self._conn.execute(
                """
                INSERT INTO fact_history (
                    fact_id, action, old_text, new_text, created_at, metadata
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    int(fact_id),
                    "forget",
                    row["text"],
                    None,
                    now,
                    json.dumps(metadata, ensure_ascii=False),
                ),
            )
        return {
            "status": "forgotten",
            "id": int(fact_id),
            "text": fact_text,
        }

    def reinforce_fact(
        self,
        fact_id: int,
        *,
        importance_bump: float = 0.02,
        trust_bump: float = 0.0,
        confidence_bump: float = 0.0,
        peer_id: str = "",
        workspace_id: str = "",
        scope_id: str = "",
        allow_pinned_override: bool = False,
    ) -> dict[str, Any]:
        """Record another explicit user mention without creating a duplicate."""
        now = utc_now()
        sql = (
            "SELECT id, importance, trust, confidence, recall_count, pinned "
            "FROM facts WHERE id = ? AND (valid_to IS NULL OR valid_to > ?)"
        )
        params: list[Any] = [int(fact_id), utc_now()]
        if peer_id:
            sql += " AND peer_id = ?"
            params.append(str(peer_id))
        if workspace_id:
            sql += " AND workspace_id = ?"
            params.append(str(workspace_id))
        if scope_id:
            sql += " AND scope_id = ?"
            params.append(str(scope_id))
        with self._lock, self._conn:
            row = self._conn.execute(sql, tuple(params)).fetchone()
            if row is None:
                return {"status": "not_found", "id": int(fact_id)}
            if bool(row["pinned"]) and not allow_pinned_override:
                return {
                    "status": "pinned",
                    "id": int(fact_id),
                    "reason": "pinned human rule is not modified automatically",
                }
            importance = min(
                1.0,
                max(0.0, float(row["importance"] or 0.0))
                + max(0.0, float(importance_bump)),
            )
            trust = min(
                1.0,
                max(0.0, float(row["trust"] or 0.0))
                + max(0.0, float(trust_bump)),
            )
            confidence = min(
                1.0,
                max(0.0, float(row["confidence"] or 0.0))
                + max(0.0, float(confidence_bump)),
            )
            self._conn.execute(
                "UPDATE facts SET importance = ?, trust = ?, confidence = ?, "
                "recall_count = recall_count + 1, updated_at = ? WHERE id = ?",
                (importance, trust, confidence, now, int(fact_id)),
            )
            updated = self._conn.execute(
                "SELECT id, importance, trust, confidence, recall_count "
                "FROM facts WHERE id = ?",
                (int(fact_id),),
            ).fetchone()
        return {
            "status": "reinforced",
            "id": int(updated["id"]),
            "importance": float(updated["importance"] or 0.0),
            "trust": float(updated["trust"] or 0.0),
            "confidence": float(updated["confidence"] or 0.0),
            "recall_count": int(updated["recall_count"] or 0),
        }

    def search(
        self,
        query: str,
        *,
        limit: int = 5,
        category: str | None = None,
        peer_id: str = "",
        workspace_id: str = "",
        scope_id: str = "",
        scope_ids: Sequence[str] | None = None,
        all_scopes: bool = False,
        include_superseded: bool = False,
        record_recall: bool = True,
        as_of: str = "",
        belief_as_of: str = "",
        recorded_as_of: str = "",
        diagnostics: bool = False,
        token_budget: int | None = None,
    ) -> list[dict[str, Any]]:
        terms = query_terms(query)
        if not terms:
            return []
        limit = max(1, min(int(limit), 50))
        category = category if category in CATEGORIES else None
        as_of = normalize_temporal_time(as_of, date_end=True) if as_of else ""
        belief_as_of = (
            normalize_temporal_time(
                belief_as_of or recorded_as_of, date_end=True
            )
            if (belief_as_of or recorded_as_of)
            else ""
        )

        with self._lock:
            try:
                candidate_limit = min(50, max(limit * 3, limit + 10))
                rows = self._fts_search(
                    terms,
                    limit=candidate_limit,
                    category=category,
                    peer_id=peer_id,
                    workspace_id=workspace_id,
                    scope_id=scope_id,
                    scope_ids=scope_ids,
                    all_scopes=all_scopes,
                    include_superseded=include_superseded,
                    as_of=as_of,
                    belief_as_of=belief_as_of,
                )
            except sqlite3.OperationalError:
                rows = self._like_search(
                    terms,
                    limit=candidate_limit,
                    category=category,
                    peer_id=peer_id,
                    workspace_id=workspace_id,
                    scope_id=scope_id,
                    scope_ids=scope_ids,
                    all_scopes=all_scopes,
                    include_superseded=include_superseded,
                    as_of=as_of,
                    belief_as_of=belief_as_of,
                )

            raw_rows = [dict(row) for row in rows]
            if raw_rows:
                feedback_by_id = self.feedback_summary(
                    [
                        int(row["id"])
                        for row in raw_rows
                        if row.get("id") is not None
                    ]
                )
                for row in raw_rows:
                    feedback = feedback_by_id.get(int(row.get("id") or 0)) or {}
                    row["flagged_stale"] = bool(feedback.get("stale"))
            selected, _selection_stats = select_evidence_rows(
                raw_rows, limit=limit, token_budget=token_budget
            )
            if selected and record_recall:
                ids = [int(row["id"]) for row in selected]
                placeholders = ",".join("?" for _ in ids)
                now = utc_now()
                with self._conn:
                    self._conn.execute(
                        f"UPDATE facts SET last_recalled_at = ?, "
                        f"recall_count = recall_count + 1 WHERE id IN ({placeholders})",
                        (now, *ids),
                    )

        historical_query = is_historical_query(query)
        if diagnostics:
            bm25_ranks = {
                int(row["id"]): index
                for index, row in enumerate(raw_rows, start=1)
                if row.get("id") is not None
            }
            for row in selected:
                fact_id = int(row.get("id") or 0)
                evidence = fact_evidence_metadata(row)
                row["signals"] = fact_signal_metadata(
                    row,
                    keyword_rank=bm25_ranks.get(fact_id),
                    temporal_match=(
                        bool(evidence.get("superseded"))
                        if historical_query
                        else None
                    ),
                )
                row["evidence"] = evidence
        return self._decorate_outcomes(selected)

    def search_hybrid(
        self,
        query: str,
        *,
        vector_scores: dict[str, float] | None = None,
        limit: int = 5,
        category: str | None = None,
        peer_id: str = "",
        workspace_id: str = "",
        scope_id: str = "",
        scope_ids: Sequence[str] | None = None,
        all_scopes: bool = False,
        include_superseded: bool = False,
        record_recall: bool = True,
        weights: dict[str, float] | None = None,
        min_trust: float = 0.0,
        profile_intent: bool = False,
        user_pref_min_vector: float = 0.45,
        min_match_score: float = 0.0,
        min_vector: float = 0.0,
        profile_min_match_score: float = 0.20,
        associative_enabled: bool = False,
        associative_hops: int = 2,
        associative_weight: float = 0.12,
        associative_hop_decay: float = 0.5,
        associative_cross_session_bonus: float = 0.15,
        associative_max_seeds: int = 5,
        associative_max_edges: int = 200,
        multilingual_fallback: bool = False,
        multilingual_min_vector: float = 0.36,
        multilingual_min_match: float = 0.37,
        multilingual_high_vector: float = 0.40,
        multilingual_high_vector_match: float = 0.30,
        multilingual_lexical_floor: float = 0.40,
        multilingual_lexical_min_vector: float = 0.30,
        multilingual_candidate_match: float = 0.20,
        multilingual_candidate_vector: float = 0.05,
        as_of: str = "",
        belief_as_of: str = "",
        recorded_as_of: str = "",
        stats_out: dict[str, Any] | None = None,
        trace_out: dict[str, Any] | None = None,
        diagnostics: bool = False,
        token_budget: int | None = None,
        temporal_weight: float = 0.0,
        adaptive_weights: bool = False,
    ) -> list[dict[str, Any]]:
        """Two-stage hybrid FTS5 + vector search.

        Stage 1 takes separate top-K BM25 and vector candidate pools. Stage 2
        fuses them with RRF, calibrated importance/recency/trust features, and
        a bounded exact lexical anchor boost. The signal-aware gate then keeps
        specific, well-supported facts instead of applying a brittle linear
        cutoff.
        """
        terms = query_terms(query)
        if not terms and not vector_scores:
            if stats_out is not None:
                stats_out.update(
                    {
                        "candidates": 0,
                        "passed": 0,
                        "gate_dropped": 0,
                        "top_score": 0.0,
                        **derive_evidence_metadata(
                            query_has_terms=bool(terms),
                            vector_scores_present=bool(vector_scores),
                            candidate_count=0,
                            gate_dropped=0,
                            passed=0,
                            rows=[],
                        ),
                    }
                )
            return []
        limit = max(1, min(int(limit), 50))
        category = category if category in CATEGORIES else None
        peer_id = str(peer_id or "")
        as_of = normalize_temporal_time(as_of, date_end=True) if as_of else ""
        belief_as_of = (
            normalize_temporal_time(
                belief_as_of or recorded_as_of, date_end=True
            )
            if (belief_as_of or recorded_as_of)
            else ""
        )
        weights = {
            "vector": 0.45,
            "bm25": 0.30,
            "importance": 0.10,
            "recency": 0.10,
            "trust": 0.05,
            **(weights or {}),
        }
        if adaptive_weights:
            weights = suggest_rrf_weights(query, weights)
        temporal_intent = classify_temporal_intent(query)
        temporal_weight = max(0.0, min(1.0, float(temporal_weight or 0.0)))
        trace_candidates = [] if trace_out is not None else None
        trace_channels: dict[str, list[dict[str, Any]]] = {}
        if trace_out is not None:
            trace_channels = {"fts5": [], "vector": []}
            trace_out.update(
                {
                    "weights": dict(weights),
                    "query": query,
                    "channels": trace_channels,
                    "candidates": trace_candidates,
                }
            )
        multilingual = bool(
            multilingual_fallback
            and vector_scores
            and is_indonesian_query(query)
        )

        # Stage 1: independent lexical and semantic candidate pools.
        fts_rows: list[dict[str, Any]] = []
        if terms:
            try:
                rows = self._fts_search(
                    terms,
                    limit=CANDIDATE_POOL,
                    category=category,
                    peer_id=peer_id,
                    workspace_id=workspace_id,
                    scope_id=scope_id,
                    scope_ids=scope_ids,
                    all_scopes=all_scopes,
                    include_superseded=include_superseded,
                    as_of=as_of,
                    belief_as_of=belief_as_of,
                )
            except sqlite3.OperationalError:
                rows = self._like_search(
                    terms,
                    limit=CANDIDATE_POOL,
                    category=category,
                    peer_id=peer_id,
                    workspace_id=workspace_id,
                    scope_id=scope_id,
                    scope_ids=scope_ids,
                    all_scopes=all_scopes,
                    include_superseded=include_superseded,
                    as_of=as_of,
                    belief_as_of=belief_as_of,
                )
            for row in rows:
                item = dict(row)
                if peer_id and str(item.get("peer_id") or "") != peer_id:
                    continue
                if workspace_id and str(item.get("workspace_id") or "") != workspace_id:
                    continue
                if scope_id and str(item.get("scope_id") or "") != scope_id:
                    continue
                fts_rows.append(item)
        if trace_out is not None:
            trace_channels["fts5"] = [
                {
                    "fact_id": int(item.get("id") or 0),
                    "rank": rank,
                    "bm25_rank_magnitude": (
                        round(abs(float(item.get("rank") or 0)), 6)
                        if item.get("rank") is not None
                        else 0.0
                    ),
                }
                for rank, item in enumerate(fts_rows, start=1)
            ]
        vector_rank: dict[int, int] = {}
        if vector_scores:
            ranked_vectors: list[tuple[int, float]] = []
            for key, score in vector_scores.items():
                try:
                    fact_id = int(key)
                except (TypeError, ValueError):
                    continue
                value = max(0.0, float(score))
                if value > 0.0:
                    ranked_vectors.append((fact_id, value))
            ranked_vectors.sort(key=lambda pair: pair[1], reverse=True)
            vector_rank = {
                fact_id: rank
                for rank, (fact_id, _score) in enumerate(
                    ranked_vectors[:CANDIDATE_POOL], start=1
                )
            }
            if trace_out is not None:
                trace_channels["vector"] = [
                    {
                        "fact_id": fact_id,
                        "rank": rank,
                        "score": round(score, 6),
                    }
                    for rank, (fact_id, score) in enumerate(
                        ranked_vectors[:CANDIDATE_POOL], start=1
                    )
                ]
        candidates: dict[int, dict[str, Any]] = {
            int(item["id"]): item for item in fts_rows
        }
        if vector_rank:
            ids = list(vector_rank)
            placeholders = ",".join("?" for _ in ids)
            sql = (
                "SELECT f.id, f.category, f.peer_id, f.workspace_id, f.scope_id, "
                "f.text, f.keywords, f.importance, f.confidence, f.trust, f.source, "
                "f.trust_tier, f.pinned, f.valid_from, f.valid_to, f.superseded_by, "
                "f.supersede_reason, f.recorded_at, f.superseded_at, "
                "f.source_event_id, f.source_session_id, f.created_at, "
                "f.last_recalled_at, f.recall_count, f.quarantine_reason, "
                "f.occurred_at, f.learned_at, NULL AS rank FROM facts f "
                f"WHERE f.id IN ({placeholders})"
            )
            params: list[Any] = list(ids)
            visibility_sql, visibility_params = _fact_visibility_predicate(
                "f",
                include_superseded=include_superseded,
                as_of=as_of,
                belief_as_of=belief_as_of,
            )
            sql += visibility_sql
            params.extend(visibility_params)
            if category:
                sql += " AND f.category = ?"
                params.append(category)
            if peer_id:
                sql += " AND f.peer_id = ?"
                params.append(peer_id)
            if workspace_id:
                sql += " AND f.workspace_id = ?"
                params.append(workspace_id)
            scope_sql, scope_params = _scope_predicate(
                "f.scope_id",
                scope_id=scope_id,
                scope_ids=scope_ids,
                all_scopes=all_scopes,
            )
            sql += scope_sql
            params.extend(scope_params)
            with self._lock:
                rows = self._conn.execute(sql, tuple(params)).fetchall()
            for row in rows:
                candidates.setdefault(int(row["id"]), dict(row))
        if not candidates:
            if stats_out is not None:
                stats_out.update(
                    {
                        "candidates": 0,
                        "passed": 0,
                        "gate_dropped": 0,
                        "top_score": 0.0,
                        **derive_evidence_metadata(
                            query_has_terms=bool(terms),
                            vector_scores_present=bool(vector_scores),
                            candidate_count=0,
                            gate_dropped=0,
                            passed=0,
                            rows=[],
                        ),
                    }
                )
            return []

        # Stage 2: RRF + calibrated features + exact lexical anchors.
        # One indexed aggregate query keeps the hot recall path O(candidates)
        # with no per-fact queries and no LLM involvement.
        feedback_by_id = self.feedback_summary(candidates.keys())
        candidate_count = len(candidates)
        gate_dropped = 0
        now = datetime.now(timezone.utc)
        bm25_rank = {
            int(item["id"]): rank for rank, item in enumerate(fts_rows, start=1)
        }
        fts_magnitudes = [
            abs(float(item["rank"]))
            for item in fts_rows
            if item.get("rank") is not None
        ]
        max_bm25 = max(fts_magnitudes) if fts_magnitudes else 0.0
        anchors = extract_query_anchors(
            query,
            [
                f"{item.get('text') or ''} {item.get('keywords') or ''}"
                for item in candidates.values()
            ],
        )
        scored: list[dict[str, Any]] = []
        for fact_id, item in candidates.items():
            trust = float(item.get("trust") or 0.0)
            if trust < float(min_trust):
                gate_dropped += 1
                if trace_out is not None:
                    trace_candidates.append(
                        {
                            "fact_id": int(fact_id),
                            "status": "dropped",
                            "reason": "below_trust_floor",
                            "trust": round(trust, 6),
                            "min_trust": float(min_trust),
                        }
                    )
                continue
            rank = item.get("rank")
            bm25_score = 0.0
            if rank is not None and max_bm25 > 0.0:
                try:
                    bm25_score = min(1.0, abs(float(rank)) / max_bm25)
                except (TypeError, ValueError):
                    bm25_score = 0.0
            vector_score = (
                max(0.0, float(vector_scores.get(str(fact_id), 0.0)))
                if vector_scores
                else 0.0
            )
            if (
                vector_scores
                and not multilingual
                and not profile_intent
                and str(item.get("category") or "") == "user_pref"
                and vector_score < float(user_pref_min_vector)
                and anchor_match_score(
                    f"{item.get('text') or ''} {item.get('keywords') or ''}",
                    anchors,
                )
                < 0.75
            ):
                gate_dropped += 1
                if trace_out is not None:
                    trace_candidates.append(
                        {
                            "fact_id": int(fact_id),
                            "status": "dropped",
                            "reason": "below_user_pref_vector",
                            "vector_score": round(vector_score, 6),
                            "user_pref_min_vector": float(user_pref_min_vector),
                        }
                    )
                continue
            importance = max(0.0, min(1.0, float(item.get("importance") or 0.0)))
            recency = _recency_score(item.get("created_at"), now)
            rrf_score = fused_rrf(
                vector_rank.get(fact_id),
                bm25_rank.get(fact_id),
                vector_weight=weights["vector"],
                bm25_weight=weights["bm25"],
            )
            anchor_score = anchor_match_score(
                f"{item.get('text') or ''} {item.get('keywords') or ''}",
                anchors,
            )
            base = (
                weights["vector"] * vector_score
                + weights["bm25"] * bm25_score
                + weights["importance"] * importance
                + weights["recency"] * recency
                + weights["trust"] * trust
            )
            match_score = max(
                0.0,
                min(1.0, 0.65 * base + 0.25 * rrf_score + 0.10 * anchor_score),
            )
            feedback = feedback_by_id.get(int(fact_id)) or {}
            if int(feedback.get("harmful", 0) or 0) > 0:
                # Harmful feedback is a hard suppression gate: the fact is
                # deterministic and operator-confirmed as misleading.
                gate_dropped += 1
                if trace_out is not None:
                    trace_candidates.append(
                        {
                            "fact_id": int(fact_id),
                            "status": "dropped",
                            "reason": "harmful_feedback",
                            "feedback": dict(feedback),
                            "match_score": round(match_score, 6),
                            "text": str(item.get("text") or "")[:240],
                        }
                    )
                continue
            feedback_modifier = _feedback_modifier(feedback)
            match_score = max(0.0, min(1.0, match_score + feedback_modifier))
            item["feedback"] = dict(feedback)
            item["feedback_modifier"] = round(feedback_modifier, 6)
            item["flagged_stale"] = bool(feedback.get("stale"))
            item["bm25_score"] = round(bm25_score, 6)
            item["vector_score"] = round(vector_score, 6)
            item["rrf_score"] = round(rrf_score, 6)
            item["anchor_score"] = round(anchor_score, 6)
            item["match_score"] = round(match_score, 6)
            if multilingual:
                candidate_ok = (
                    match_score >= float(multilingual_candidate_match)
                    and vector_score >= float(multilingual_candidate_vector)
                )
            else:
                candidate_ok = passes_signal_gate(
                    match_score=match_score,
                    vector_score=vector_score,
                    anchor_score=anchor_score,
                    anchors=anchors,
                    min_match_score=min_match_score,
                    min_vector=min_vector,
                    profile_intent=profile_intent,
                    profile_min_match_score=profile_min_match_score,
                )
            if trace_out is not None:
                trace_candidates.append(
                    {
                        "fact_id": int(fact_id),
                        "status": "passed" if candidate_ok else "dropped",
                        "reason": (
                            ""
                            if candidate_ok
                            else "below_vector_floor"
                            if vector_score < float(min_vector)
                            else "below_score_floor"
                        ),
                        "channels": {
                            "fts5_rank": bm25_rank.get(fact_id),
                            "vector_rank": vector_rank.get(fact_id),
                            "vector_score": round(vector_score, 6),
                            "bm25_score": round(bm25_score, 6),
                        },
                        "rrf_score": round(rrf_score, 6),
                        "anchor_score": round(anchor_score, 6),
                        "modifiers": {
                            "trust": round(trust, 6),
                            "importance": round(importance, 6),
                            "recency": round(recency, 6),
                            "pin_boost": 0.0,
                            "feedback": round(feedback_modifier, 6),
                        },
                        "feedback_modifier": round(feedback_modifier, 6),
                        "feedback": dict(feedback),
                        "flagged_stale": bool(feedback.get("stale")),
                        "match_score": round(match_score, 6),
                        "pinned": bool(item.get("pinned")),
                        "text": str(item.get("text") or "")[:240],
                        "valid_to": item.get("valid_to"),
                    }
                )
            if not candidate_ok:
                gate_dropped += 1
                continue
            scored.append(item)

        associative_trace: list[dict[str, Any]] = []
        if associative_enabled and scored:
            assoc_weight = max(0.0, min(1.0, float(associative_weight)))
            assoc_hops = max(1, min(2, int(associative_hops)))
            assoc_seeds = max(1, min(10, int(associative_max_seeds)))
            assoc_max_edges = max(0, min(1000, int(associative_max_edges)))
            assoc_decay = max(0.0, min(1.0, float(associative_hop_decay)))
            assoc_cross_bonus = max(
                0.0, min(1.0, float(associative_cross_session_bonus))
            )
            seed_rows = sorted(
                scored,
                key=lambda row: float(row.get("match_score") or 0.0),
                reverse=True,
            )[:assoc_seeds]
            graph_scores = self.associative_scores(
                [int(row["id"]) for row in seed_rows if row.get("id") is not None],
                hops=assoc_hops,
                max_edges=assoc_max_edges,
                hop_decay=assoc_decay,
                cross_session_bonus=assoc_cross_bonus,
                max_seeds=assoc_seeds,
                min_trust=float(min_trust),
                as_of=as_of,
                belief_as_of=belief_as_of,
            )
            if graph_scores:
                by_id = {
                    int(row["id"]): row
                    for row in scored
                    if row.get("id") is not None
                }
                for row in scored:
                    fact_id = int(row.get("id") or 0)
                    info = graph_scores.get(fact_id)
                    if info is None:
                        continue
                    current = float(row.get("match_score") or 0.0)
                    boosted = current + assoc_weight * float(
                        info["graph_score"]
                    ) * (1.0 - current)
                    row["match_score"] = round(
                        min(1.0, max(0.0, boosted)), 6
                    )
                    row["graph_score"] = round(
                        float(info["graph_score"]), 6
                    )
                    row["associative_hop"] = int(info["hop"])
                    row["associative_relation"] = str(info["relation"])
                    associative_trace.append(
                        {
                            "fact_id": fact_id,
                            "graph_score": row["graph_score"],
                            "hop": row["associative_hop"],
                            "relation": row["associative_relation"],
                            "added": False,
                            "match_score": row["match_score"],
                        }
                    )
                missing = [
                    fact_id
                    for fact_id in graph_scores
                    if fact_id not in by_id
                ]
                missing.sort(
                    key=lambda fact_id: float(
                        graph_scores[fact_id]["graph_score"]
                    ),
                    reverse=True,
                )
                missing = missing[: max(1, assoc_seeds) * 2]
                if missing:
                    placeholders = ",".join("?" for _ in missing)
                    graph_sql = (
                        "SELECT f.id, f.category, f.peer_id, "
                        "f.workspace_id, f.scope_id, f.text, f.keywords, "
                        "f.importance, f.confidence, f.trust, f.source, "
                        "f.trust_tier, f.pinned, f.valid_from, f.valid_to, "
                        "f.superseded_by, f.supersede_reason, f.recorded_at, "
                        "f.superseded_at, f.source_event_id, "
                        "f.source_session_id, f.created_at, "
                        "f.last_recalled_at, f.recall_count, "
                        "f.quarantine_reason, f.occurred_at, f.learned_at, "
                        "NULL AS rank FROM facts f "
                        f"WHERE f.id IN ({placeholders})"
                    )
                    graph_params: list[Any] = list(missing)
                    visibility_sql, visibility_params = (
                        _fact_visibility_predicate(
                            "f",
                            include_superseded=include_superseded,
                            as_of=as_of,
                            belief_as_of=belief_as_of,
                        )
                    )
                    graph_sql += visibility_sql
                    graph_params.extend(visibility_params)
                    if category:
                        graph_sql += " AND f.category = ?"
                        graph_params.append(category)
                    if peer_id:
                        graph_sql += " AND f.peer_id = ?"
                        graph_params.append(peer_id)
                    if workspace_id:
                        graph_sql += " AND f.workspace_id = ?"
                        graph_params.append(workspace_id)
                    scope_sql, scope_params = _scope_predicate(
                        "f.scope_id",
                        scope_id=scope_id,
                        scope_ids=scope_ids,
                        all_scopes=all_scopes,
                    )
                    graph_sql += scope_sql
                    graph_params.extend(scope_params)
                    with self._lock:
                        graph_rows = self._conn.execute(
                            graph_sql, tuple(graph_params)
                        ).fetchall()
                    graph_feedback = self.feedback_summary(missing)
                    for graph_row in graph_rows:
                        row = dict(graph_row)
                        fact_id = int(row.get("id") or 0)
                        info = graph_scores.get(fact_id)
                        if info is None or row.get("quarantine_reason"):
                            continue
                        if float(row.get("trust") or 0.0) < float(min_trust):
                            continue
                        feedback = graph_feedback.get(fact_id) or {}
                        if int(feedback.get("harmful", 0) or 0) > 0:
                            continue
                        row["match_score"] = round(
                            min(
                                1.0,
                                assoc_weight
                                * float(info["graph_score"]),
                            ),
                            6,
                        )
                        row["graph_score"] = round(
                            float(info["graph_score"]), 6
                        )
                        row["associative_hop"] = int(info["hop"])
                        row["associative_relation"] = str(info["relation"])
                        row["associative_added"] = True
                        row["vector_score"] = 0.0
                        row["bm25_score"] = 0.0
                        row["rrf_score"] = 0.0
                        row["anchor_score"] = 0.0
                        row["feedback"] = dict(feedback)
                        row["feedback_modifier"] = 0.0
                        scored.append(row)
                        by_id[fact_id] = row
                        associative_trace.append(
                            {
                                "fact_id": fact_id,
                                "graph_score": row["graph_score"],
                                "hop": row["associative_hop"],
                                "relation": row["associative_relation"],
                                "added": True,
                                "match_score": row["match_score"],
                            }
                        )
                if trace_out is not None:
                    associative_trace.sort(
                        key=lambda item: float(
                            item.get("graph_score") or 0.0
                        ),
                        reverse=True,
                    )
                    trace_out["associative"] = associative_trace
                    channels = trace_out.get("channels")
                    if isinstance(channels, dict):
                        channels["associative"] = list(associative_trace)
                    trace_out["associative_enabled"] = True
                    trace_out["associative_seeds"] = [
                        int(row["id"]) for row in seed_rows
                    ]
                    trace_out["associative_hops"] = assoc_hops
                    trace_out["associative_edges_budget"] = assoc_max_edges
        supersession_added = 0
        if (
            temporal_intent.kind == "change"
            and include_superseded
            and scored
        ):
            successor_scores = {
                int(row["id"]): float(row.get("match_score") or 0.0)
                for row in scored
                if row.get("id") is not None
            }
            if successor_scores:
                successor_ids = list(successor_scores)
                placeholders = ",".join("?" for _ in successor_ids)
                predecessor_sql = (
                    "SELECT f.id, f.category, f.peer_id, f.workspace_id, "
                    "f.scope_id, f.text, f.keywords, f.importance, f.confidence, "
                    "f.trust, f.source, f.trust_tier, f.pinned, f.valid_from, "
                    "f.valid_to, f.superseded_by, f.supersede_reason, f.recorded_at, "
                    "f.superseded_at, f.source_event_id, f.source_session_id, "
                    "f.created_at, f.last_recalled_at, f.recall_count, "
                    "f.quarantine_reason, f.occurred_at, f.learned_at, NULL AS rank "
                    f"FROM facts f WHERE f.superseded_by IN ({placeholders})"
                )
                params: list[Any] = list(successor_ids)
                visibility_sql, visibility_params = _fact_visibility_predicate(
                    "f",
                    include_superseded=True,
                    as_of=as_of,
                    belief_as_of=belief_as_of,
                )
                predecessor_sql += visibility_sql
                params.extend(visibility_params)
                if category:
                    predecessor_sql += " AND f.category = ?"
                    params.append(category)
                if peer_id:
                    predecessor_sql += " AND f.peer_id = ?"
                    params.append(peer_id)
                if workspace_id:
                    predecessor_sql += " AND f.workspace_id = ?"
                    params.append(workspace_id)
                scope_sql, scope_params = _scope_predicate(
                    "f.scope_id",
                    scope_id=scope_id,
                    scope_ids=scope_ids,
                    all_scopes=all_scopes,
                )
                predecessor_sql += scope_sql
                params.extend(scope_params)
                with self._lock:
                    predecessors = self._conn.execute(
                        predecessor_sql, tuple(params)
                    ).fetchall()
                predecessor_rows = [dict(row) for row in predecessors]
                predecessor_ids = [
                    int(row["id"])
                    for row in predecessor_rows
                    if row.get("id") is not None
                ]
                predecessor_feedback = (
                    self.feedback_summary(predecessor_ids)
                    if predecessor_ids
                    else {}
                )
                existing_ids = {
                    int(row["id"])
                    for row in scored
                    if row.get("id") is not None
                }
                for row in predecessor_rows:
                    predecessor_id = int(row.get("id") or 0)
                    if not predecessor_id or predecessor_id in existing_ids:
                        continue
                    if row.get("quarantine_reason"):
                        continue
                    if float(row.get("trust") or 0.0) < float(min_trust):
                        continue
                    feedback = predecessor_feedback.get(predecessor_id) or {}
                    if int(feedback.get("harmful", 0) or 0) > 0:
                        continue
                    successor_id = int(row.get("superseded_by") or 0)
                    base_score = float(successor_scores.get(successor_id, 0.0))
                    row["match_score"] = round(
                        min(1.0, max(0.0, base_score * 0.9)), 6
                    )
                    row["bm25_score"] = 0.0
                    row["vector_score"] = 0.0
                    row["rrf_score"] = 0.0
                    row["anchor_score"] = 0.0
                    row["feedback"] = dict(feedback)
                    row["feedback_modifier"] = 0.0
                    row["supersession_of"] = successor_id
                    row["temporal_score"] = 1.0
                    scored.append(row)
                    existing_ids.add(predecessor_id)
                    supersession_added += 1
        if temporal_weight > 0.0 or diagnostics:
            for row in scored:
                t_score = fact_temporal_score(row, temporal_intent)
                if diagnostics or temporal_weight > 0.0:
                    row["temporal_score"] = round(t_score, 6)
                if temporal_weight > 0.0 and t_score > 0.0:
                    current = float(row.get("match_score") or 0.0)
                    row["match_score"] = round(
                        min(
                            1.0,
                            current
                            + temporal_weight * t_score * (1.0 - current),
                        ),
                        6,
                    )
        scored.sort(key=lambda row: row["match_score"], reverse=True)
        max_multilingual_vector = 0.0
        if multilingual and scored:
            top_rows = scored[: max(1, int(limit))]
            max_multilingual_vector = max(
                (float(row.get("vector_score", 0.0)) for row in top_rows),
                default=0.0,
            )
            max_match = max(
                (float(row.get("match_score", 0.0)) for row in top_rows),
                default=0.0,
            )
            semantic_ok = semantic_fallback_admits(
                max_multilingual_vector,
                max_match,
                min_vector=float(multilingual_min_vector),
                min_match=float(multilingual_min_match),
                high_vector=float(multilingual_high_vector),
                high_vector_match=float(multilingual_high_vector_match),
            )
            evidence_text = " ".join(
                f"{row.get('text') or ''} {row.get('keywords') or ''}"
                for row in scored[: max(1, int(limit))]
            )
            lexical_coverage = evidence_coverage(query, evidence_text)
            lexical_ok = (
                lexical_coverage >= float(multilingual_lexical_floor)
                and max_multilingual_vector >= float(multilingual_lexical_min_vector)
            )
            match_ok = max_match >= max(0.0, float(min_match_score))
            if not (semantic_ok or lexical_ok or match_ok):
                scored = []
        elif float(min_match_score) > 0.0 or float(min_vector) > 0.0:
            scored = apply_relative_margin(scored)
        scored.sort(key=lambda row: row["match_score"], reverse=True)
        selected, selection_stats = select_evidence_rows(
            scored, limit=limit, token_budget=token_budget
        )
        historical_query = temporal_intent.historical
        if trace_out is not None:
            if not scored:
                for candidate in trace_candidates:
                    if candidate.get("status") == "passed":
                        candidate["status"] = "dropped"
                        candidate["reason"] = "below_relative_margin"
            trace_out.update(
                {
                    "candidate_count": candidate_count,
                    "passed": len(scored),
                    "gate_dropped": max(0, candidate_count - len(scored)),
                    "duplicates_dropped": selection_stats["duplicates_dropped"],
                    "budget_dropped": selection_stats["budget_dropped"],
                    "tokens": selection_stats["tokens"],
                    "historical_query": historical_query,
                    "temporal_intent": temporal_intent.as_dict(),
                    "supersession_added": supersession_added,
                    "selected_ids": [int(row["id"]) for row in selected],
                    "selected_scores": [
                        {
                            "fact_id": int(row["id"]),
                            "match_score": float(row.get("match_score") or 0.0),
                        }
                        for row in selected
                    ],
                }
            )
        if stats_out is not None:
            metadata = derive_evidence_metadata(
                query_has_terms=bool(terms),
                vector_scores_present=bool(vector_scores),
                candidate_count=candidate_count,
                gate_dropped=max(0, candidate_count - len(scored)),
                passed=len(scored),
                rows=selected,
            )
            stats_out.update(
                {
                    "candidates": candidate_count,
                    "passed": len(scored),
                    "gate_dropped": max(0, candidate_count - len(scored)),
                    "top_score": float(selected[0]["match_score"]) if selected else 0.0,
                    "multilingual_fallback": multilingual,
                    "multilingual_max_vector": (
                        round(max_multilingual_vector, 6)
                        if multilingual
                        else 0.0
                    ),
                    "duplicates_dropped": selection_stats["duplicates_dropped"],
                    "budget_dropped": selection_stats["budget_dropped"],
                    "tokens": selection_stats["tokens"],
                    "historical_query": historical_query,
                    "temporal_intent": temporal_intent.as_dict(),
                    "supersession_added": supersession_added,
                    **metadata,
                }
            )
        if diagnostics:
            graph_ranks: dict[int, int] = {}
            if associative_trace:
                ordered_graph = sorted(
                    associative_trace,
                    key=lambda item: float(item.get("graph_score") or 0.0),
                    reverse=True,
                )
                graph_ranks = {
                    int(item["fact_id"]): index
                    for index, item in enumerate(ordered_graph, start=1)
                }
            for row in selected:
                fact_id = int(row.get("id") or 0)
                evidence = fact_evidence_metadata(row)
                temporal_score = row.get("temporal_score")
                if temporal_score is None:
                    temporal_score = fact_temporal_score(row, temporal_intent)
                    if temporal_weight > 0.0:
                        row["temporal_score"] = round(temporal_score, 6)
                temporal_match = None
                if (
                    historical_query
                    or temporal_intent.kind != "general"
                    or temporal_weight > 0.0
                ):
                    temporal_match = bool(float(temporal_score or 0.0) > 0.0)
                row["signals"] = fact_signal_metadata(
                    row,
                    keyword_rank=bm25_rank.get(fact_id),
                    semantic_rank=vector_rank.get(fact_id),
                    graph_rank=graph_ranks.get(fact_id),
                    temporal_match=temporal_match,
                )
                row["evidence"] = evidence
        if selected and record_recall:
            ids = [int(row["id"]) for row in selected]
            placeholders = ",".join("?" for _ in ids)
            now_text = utc_now()
            with self._lock, self._conn:
                self._conn.execute(
                    f"UPDATE facts SET last_recalled_at = ?, "
                    f"recall_count = recall_count + 1 WHERE id IN ({placeholders})",
                    (now_text, *ids),
                )
        return self._decorate_outcomes(selected)

    def associative_scores(
        self,
        seed_fact_ids: Sequence[int],
        *,
        hops: int = 2,
        max_edges: int = 200,
        hop_decay: float = 0.5,
        cross_session_bonus: float = 0.15,
        max_seeds: int = 5,
        min_trust: float = 0.0,
        as_of: str = "",
        belief_as_of: str = "",
    ) -> dict[int, dict[str, Any]]:
        """Bounded 1–2 hop traversal over active ``fact_links``.

        Returns ``{neighbor_fact_id: {graph_score, hop, relation, path,
        cross_session}}`` for neighbors reachable from *seed_fact_ids*.  The
        traversal only follows active, temporally valid links whose owner and
        scope match the seed fact, respects ``max_edges`` and ``max_seeds``,
        and never mutates anything.
        """

        hops = max(1, min(2, int(hops)))
        max_edges = max(0, min(1000, int(max_edges)))
        max_seeds = max(1, min(10, int(max_seeds)))
        hop_decay = max(0.0, min(1.0, float(hop_decay)))
        cross_session_bonus = max(0.0, min(1.0, float(cross_session_bonus)))
        as_of = normalize_temporal_time(as_of, date_end=True) if as_of else ""
        belief_as_of = (
            normalize_temporal_time(belief_as_of, date_end=True)
            if belief_as_of
            else ""
        )
        seed_ids: list[int] = []
        seen_seeds: set[int] = set()
        for value in seed_fact_ids:
            try:
                fact_id = int(value)
            except (TypeError, ValueError):
                continue
            if fact_id <= 0 or fact_id in seen_seeds:
                continue
            seen_seeds.add(fact_id)
            seed_ids.append(fact_id)
            if len(seed_ids) >= max_seeds:
                break
        if not seed_ids:
            return {}
        placeholders = ",".join("?" for _ in seed_ids)
        visibility_sql, visibility_params = _fact_visibility_predicate(
            "facts", as_of=as_of, belief_as_of=belief_as_of
        )
        with self._lock:
            rows = self._conn.execute(
                f"SELECT * FROM facts WHERE id IN ({placeholders})"
                + visibility_sql,
                tuple(seed_ids) + tuple(visibility_params),
            ).fetchall()
        seeds = {int(row["id"]): dict(row) for row in rows}
        frontier: list[tuple[int, dict[str, Any]]] = [
            (fact_id, seeds[fact_id]) for fact_id in seed_ids if fact_id in seeds
        ]
        if not frontier:
            return {}
        visited: set[int] = set(seeds)
        results: dict[int, dict[str, Any]] = {}
        edges_scanned = 0
        for depth in range(1, hops + 1):
            if not frontier or edges_scanned >= max_edges:
                break
            next_frontier: dict[int, dict[str, Any]] = {}
            for node_id, node in frontier:
                remaining = max_edges - edges_scanned
                if remaining <= 0:
                    break
                try:
                    links = self.get_fact_links(
                        node_id,
                        peer_id=str(node.get("peer_id") or ""),
                        workspace_id=str(node.get("workspace_id") or ""),
                        scope_id=str(node.get("scope_id") or ""),
                        as_of=as_of,
                        belief_as_of=belief_as_of,
                        limit=min(50, remaining),
                    )
                except Exception:
                    continue
                edges_scanned += len(links)
                node_session = str(node.get("source_session_id") or "")
                for link in links:
                    neighbor = dict(link.get("neighbor") or {})
                    neighbor_id = int(neighbor.get("id") or 0)
                    if not neighbor_id or neighbor_id in seeds:
                        continue
                    if neighbor.get("quarantine_reason"):
                        continue
                    try:
                        trust = float(neighbor.get("trust") or 0.0)
                    except (TypeError, ValueError):
                        trust = 0.0
                    if trust < float(min_trust):
                        continue
                    relation = str(link.get("relation") or "related")
                    relation_weight = float(
                        ASSOCIATIVE_RELATION_WEIGHTS.get(relation, 0.5)
                    )
                    try:
                        weight = max(0.0, min(1.0, float(link.get("weight") or 0.0)))
                        confidence = max(
                            0.0, min(1.0, float(link.get("confidence") or 0.0))
                        )
                    except (TypeError, ValueError):
                        weight = confidence = 0.0
                    score = (
                        weight
                        * confidence
                        * relation_weight
                        * (hop_decay ** depth)
                    )
                    neighbor_session = str(
                        neighbor.get("source_session_id") or ""
                    )
                    cross_session = bool(
                        node_session
                        and neighbor_session
                        and node_session != neighbor_session
                    )
                    if cross_session:
                        score += cross_session_bonus
                    score = max(0.0, min(1.0, score))
                    previous = results.get(neighbor_id)
                    if previous is None or score > float(
                        previous.get("graph_score") or 0.0
                    ):
                        results[neighbor_id] = {
                            "graph_score": score,
                            "hop": depth,
                            "relation": relation,
                            "path": [node_id, neighbor_id],
                            "cross_session": cross_session,
                        }
                    if neighbor_id not in visited:
                        next_frontier[neighbor_id] = neighbor
            if not next_frontier:
                break
            visited.update(next_frontier)
            ordered = sorted(
                next_frontier.items(),
                key=lambda item: float(
                    results.get(item[0], {}).get("graph_score") or 0.0
                ),
                reverse=True,
            )[:max_seeds]
            frontier = [(neighbor_id, row) for neighbor_id, row in ordered]
        return results

    def _fts_search(
        self,
        terms: Sequence[str],
        *,
        limit: int,
        category: str | None,
        peer_id: str = "",
        workspace_id: str = "",
        scope_id: str = "",
        scope_ids: Sequence[str] | None = None,
        all_scopes: bool = False,
        include_superseded: bool = False,
        as_of: str = "",
        belief_as_of: str = "",
    ) -> list[sqlite3.Row]:
        sql = """
            SELECT f.id, f.category, f.peer_id, f.workspace_id, f.scope_id,
                   f.text, f.keywords, f.importance,
                   f.confidence, f.trust, f.source, f.trust_tier, f.pinned,
                   f.valid_from, f.valid_to, f.superseded_by,
                   f.supersede_reason, f.recorded_at, f.superseded_at,
                   f.source_event_id, f.source_session_id, f.created_at,
                   f.last_recalled_at, f.recall_count, f.occurred_at,
                   f.learned_at, f.quarantine_reason,
                   bm25(facts_fts) AS rank
            FROM facts_fts
            JOIN facts f ON f.id = facts_fts.rowid
            WHERE facts_fts MATCH ?
        """
        params: list[Any] = [_fts_query(terms)]
        visibility_sql, visibility_params = _fact_visibility_predicate(
            "f",
            include_superseded=include_superseded,
            as_of=as_of,
            belief_as_of=belief_as_of,
        )
        sql += visibility_sql
        params.extend(visibility_params)
        if category:
            sql += " AND f.category = ?"
            params.append(category)
        if peer_id:
            sql += " AND f.peer_id = ?"
            params.append(peer_id)
        if workspace_id:
            sql += " AND f.workspace_id = ?"
            params.append(workspace_id)
        scope_sql, scope_params = _scope_predicate(
            "f.scope_id",
            scope_id=scope_id,
            scope_ids=scope_ids,
            all_scopes=all_scopes,
        )
        sql += scope_sql
        params.extend(scope_params)
        sql += " ORDER BY rank ASC, f.importance DESC, f.created_at DESC LIMIT ?"
        params.append(limit)
        return self._conn.execute(sql, params).fetchall()

    def _like_search(
        self,
        terms: Sequence[str],
        *,
        limit: int,
        category: str | None,
        peer_id: str = "",
        workspace_id: str = "",
        scope_id: str = "",
        scope_ids: Sequence[str] | None = None,
        all_scopes: bool = False,
        include_superseded: bool = False,
        as_of: str = "",
        belief_as_of: str = "",
    ) -> list[sqlite3.Row]:
        clauses = []
        params: list[Any] = []
        for term in terms:
            clauses.append("(f.text LIKE ? OR f.keywords LIKE ?)")
            params.extend([f"%{term}%", f"%{term}%"])
        sql = (
            "SELECT f.id, f.category, f.peer_id, f.workspace_id, f.scope_id, "
            "f.text, f.keywords, f.importance, f.confidence, f.trust, f.source, "
            "f.trust_tier, f.pinned, f.valid_from, f.valid_to, f.superseded_by, "
            "f.supersede_reason, f.recorded_at, f.superseded_at, "
            "f.source_event_id, f.source_session_id, f.created_at, "
            "f.last_recalled_at, f.recall_count, f.occurred_at, "
            "f.learned_at, f.quarantine_reason, 0.0 AS rank "
            "FROM facts f WHERE ("
            + " OR ".join(clauses)
            + ")"
        )
        visibility_sql, visibility_params = _fact_visibility_predicate(
            "f",
            include_superseded=include_superseded,
            as_of=as_of,
            belief_as_of=belief_as_of,
        )
        sql += visibility_sql
        params.extend(visibility_params)
        if category:
            sql += " AND f.category = ?"
            params.append(category)
        if peer_id:
            sql += " AND f.peer_id = ?"
            params.append(peer_id)
        if workspace_id:
            sql += " AND f.workspace_id = ?"
            params.append(workspace_id)
        scope_sql, scope_params = _scope_predicate(
            "f.scope_id",
            scope_id=scope_id,
            scope_ids=scope_ids,
            all_scopes=all_scopes,
        )
        sql += scope_sql
        params.extend(scope_params)
        sql += " ORDER BY f.importance DESC, f.created_at DESC LIMIT ?"
        params.append(limit)
        return self._conn.execute(sql, params).fetchall()

    def list_superseded_facts(
        self,
        *,
        limit: int = 10,
        peer_id: str = "",
        workspace_id: str = "",
        scope_id: str = "",
        scope_ids: Sequence[str] | None = None,
        all_scopes: bool = False,
    ) -> list[dict[str, Any]]:
        """Return retired facts for explicit historical/temporal recall."""

        limit = max(1, min(int(limit), 100))
        sql = (
            "SELECT id, category, peer_id, workspace_id, scope_id, text, keywords, "
            "importance, confidence, trust, trust_tier, pinned, source, valid_from, "
            "valid_to, superseded_by, supersede_reason, recorded_at, superseded_at, "
            "source_event_id, source_session_id, created_at, updated_at, "
            "last_recalled_at, recall_count FROM facts WHERE valid_to IS NOT NULL "
            "AND superseded_by IS NOT NULL"
        )
        params: list[Any] = []
        if peer_id:
            sql += " AND peer_id = ?"
            params.append(str(peer_id))
        if workspace_id:
            sql += " AND workspace_id = ?"
            params.append(str(workspace_id))
        scope_sql, scope_params = _scope_predicate(
            "scope_id", scope_id=scope_id, scope_ids=scope_ids, all_scopes=all_scopes
        )
        sql += scope_sql
        params.extend(scope_params)
        sql += " ORDER BY valid_to DESC, id DESC LIMIT ?"
        params.append(limit)
        with self._lock:
            rows = self._conn.execute(sql, tuple(params)).fetchall()
        return [dict(row) for row in rows]

    def list_facts(
        self,
        *,
        category: str | None = None,
        limit: int = 20,
        peer_id: str = "",
        workspace_id: str = "",
        scope_id: str = "",
        scope_ids: Sequence[str] | None = None,
        all_scopes: bool = False,
        trust_tier: str = "",
        pinned_only: bool = False,
        as_of: str = "",
        belief_as_of: str = "",
        recorded_as_of: str = "",
    ) -> list[dict[str, Any]]:
        limit = max(1, min(int(limit), 100))
        category = category if category in CATEGORIES else None
        as_of = normalize_temporal_time(as_of, date_end=True) if as_of else ""
        belief_as_of = (
            normalize_temporal_time(
                belief_as_of or recorded_as_of, date_end=True
            )
            if (belief_as_of or recorded_as_of)
            else ""
        )
        sql = (
            "SELECT f.id, f.category, f.peer_id, f.workspace_id, f.scope_id, "
            "f.text, f.importance, f.trust, f.trust_tier, f.pinned, "
            "f.quarantine_reason, f.source, f.valid_from, f.valid_to, "
            "f.superseded_by, f.supersede_reason, f.recorded_at, f.superseded_at, "
            "f.source_event_id, f.source_session_id, f.created_at, f.updated_at, "
            "f.last_recalled_at, f.recall_count FROM facts f WHERE 1=1"
        )
        params: list[Any] = []
        visibility_sql, visibility_params = _fact_visibility_predicate(
            "f",
            as_of=as_of,
            belief_as_of=belief_as_of,
        )
        sql += visibility_sql
        params.extend(visibility_params)
        if category:
            sql += " AND f.category = ?"
            params.append(category)
        if peer_id:
            sql += " AND f.peer_id = ?"
            params.append(peer_id)
        if workspace_id:
            sql += " AND f.workspace_id = ?"
            params.append(workspace_id)
        if trust_tier:
            sql += " AND f.trust_tier = ?"
            params.append(normalize_trust_tier(trust_tier))
        if pinned_only:
            sql += " AND f.pinned = 1"
        scope_sql, scope_params = _scope_predicate(
            "f.scope_id", scope_id=scope_id, scope_ids=scope_ids, all_scopes=all_scopes
        )
        sql += scope_sql
        params.extend(scope_params)
        sql += " ORDER BY f.created_at DESC, f.id DESC LIMIT ?"
        params.append(limit)
        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()
        return self._decorate_outcomes([dict(row) for row in rows])

    def set_fact_pinned(
        self,
        fact_id: int,
        pinned: bool,
        *,
        peer_id: str = "",
        trust_tier: str | None = None,
        reason: str = "human pin toggle",
    ) -> dict[str, Any]:
        """Explicit human-only pin/unpin surface."""

        tier = normalize_trust_tier(trust_tier) if trust_tier is not None else None
        now = utc_now()
        sql = (
            "SELECT id, pinned, trust_tier FROM facts "
            "WHERE id = ? AND (valid_to IS NULL OR valid_to > ?)"
        )
        params: list[Any] = [int(fact_id), now]
        if peer_id:
            sql += " AND peer_id = ?"
            params.append(str(peer_id))
        with self._lock, self._conn:
            row = self._conn.execute(sql, tuple(params)).fetchone()
            if row is None:
                return {"status": "not_found", "id": int(fact_id)}
            new_tier = tier or str(row["trust_tier"] or "human_direct")
            if pinned:
                new_tier = tier or "human_direct"
            self._conn.execute(
                "UPDATE facts SET pinned = ?, trust_tier = ?, updated_at = ? "
                "WHERE id = ?",
                (int(bool(pinned)), new_tier, now, int(fact_id)),
            )
            self._conn.execute(
                "INSERT INTO fact_history "
                "(fact_id, action, old_text, new_text, created_at, metadata) "
                "VALUES (?, ?, NULL, NULL, ?, ?)",
                (
                    int(fact_id),
                    "pin" if pinned else "unpin",
                    now,
                    json.dumps(
                        {
                            "reason": redact_secrets(str(reason or ""))[:300],
                            "trust_tier": new_tier,
                        },
                        ensure_ascii=False,
                    ),
                ),
            )
        return {
            "status": "pinned" if pinned else "unpinned",
            "id": int(fact_id),
            "pinned": bool(pinned),
            "trust_tier": new_tier,
        }

    def restore_fact(
        self,
        fact_id: int,
        *,
        peer_id: str = "",
        workspace_id: str = "",
        scope_id: str = "",
        scope_ids: Sequence[str] | None = None,
        all_scopes: bool = False,
        embed_fact: Callable[[int, str], Any] | None = None,
    ) -> dict[str, Any]:
        """Restore a soft-deleted fact and optionally queue a fresh vector.

        Only true Trash rows (``valid_to IS NOT NULL`` and no successor) are
        eligible; superseded lineage must go through un-supersede instead.
        """
        now = utc_now()
        sql = (
            "SELECT id, text FROM facts WHERE id = ? AND valid_to IS NOT NULL "
            "AND superseded_by IS NULL "
            "AND COALESCE(supersede_reason, '') <> 'valid_to_expiry'"
        )
        params: list[Any] = [int(fact_id)]
        if peer_id:
            sql += " AND peer_id = ?"
            params.append(str(peer_id))
        if workspace_id:
            sql += " AND workspace_id = ?"
            params.append(str(workspace_id))
        scope_sql, scope_params = _scope_predicate(
            "scope_id", scope_id=scope_id, scope_ids=scope_ids, all_scopes=all_scopes
        )
        sql += scope_sql
        params.extend(scope_params)
        text = ""
        with self._lock, self._conn:
            row = self._conn.execute(sql, tuple(params)).fetchone()
            if row is None:
                return {"status": "not_found", "id": int(fact_id)}
            text = str(row["text"] or "")
            self._conn.execute(
                "UPDATE facts SET valid_to = NULL, superseded_by = NULL, "
                "supersede_reason = NULL, superseded_at = NULL, "
                "updated_at = ? WHERE id = ?",
                (now, int(fact_id)),
            )
            self._conn.execute(
                """INSERT INTO fact_history (
                    fact_id, action, old_text, new_text, created_at, metadata
                ) VALUES (?, ?, ?, ?, ?, ?)""",
                (
                    int(fact_id),
                    "restore",
                    None,
                    text,
                    now,
                    json.dumps({"source": "restore"}, ensure_ascii=False),
                ),
            )
        embedding_queued = False
        if embed_fact is not None and text:
            try:
                queued = embed_fact(int(fact_id), text)
                embedding_queued = queued is not False
            except Exception:
                logger.debug(
                    "local-memory: restored fact embedding failed",
                    exc_info=True,
                )
        return {
            "status": "restored",
            "id": int(fact_id),
            "text": text,
            "needs_embedding": not embedding_queued,
            "embedding_queued": embedding_queued,
        }

    def record_recall_metric(
        self,
        kind: str,
        query: str,
        *,
        latency_ms: float = 0.0,
        embed_ms: float = 0.0,
        facts_ms: float = 0.0,
        sessions_ms: float = 0.0,
        profile_ms: float = 0.0,
        candidates: int = 0,
        passed: int = 0,
        gate_dropped: int = 0,
        top_score: float = 0.0,
        injected: int = 0,
        facts: int = 0,
        sessions: int = 0,
        profile: bool = False,
        mode: str = "",
        cold: bool = False,
        max_rows: int = 500,
    ) -> None:
        """Append one lightweight recall observation and enforce a ring buffer."""

        query_text = str(query or "")
        query_hash = hashlib.sha256(query_text.encode("utf-8")).hexdigest()[:16]
        max_rows = max(1, int(max_rows))
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT INTO recall_metrics
                    (created_at, kind, query_hash, query_chars, latency_ms,
                     embed_ms, facts_ms, sessions_ms, profile_ms,
                     candidates, passed, gate_dropped, top_score, injected,
                     facts, sessions, profile, mode, cold)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    utc_now(),
                    str(kind or "prefetch"),
                    query_hash,
                    len(query_text),
                    float(latency_ms),
                    float(embed_ms),
                    float(facts_ms),
                    float(sessions_ms),
                    float(profile_ms),
                    int(candidates),
                    int(passed),
                    int(gate_dropped),
                    float(top_score),
                    int(injected),
                    int(facts),
                    int(sessions),
                    1 if profile else 0,
                    str(mode or ""),
                    1 if cold else 0,
                ),
            )
            self._conn.execute(
                "DELETE FROM recall_metrics WHERE id <= "
                "(SELECT COALESCE(MAX(id), 0) - ? FROM recall_metrics)",
                (max_rows,),
            )

    def recall_metrics_stats(self, max_rows: int = 500) -> dict[str, Any]:
        max_rows = max(1, int(max_rows))
        with self._lock:
            rows = [
                dict(row)
                for row in self._conn.execute(
                    "SELECT * FROM recall_metrics ORDER BY id DESC LIMIT ?",
                    (max_rows,),
                ).fetchall()
            ]
        if not rows:
            return {
                "count": 0,
                "latency_ms_p50": 0.0,
                "latency_ms_p95": 0.0,
                "avg_candidates": 0.0,
                "avg_passed": 0.0,
                "avg_gate_dropped": 0.0,
                "avg_top_score": 0.0,
                "avg_embed_ms": 0.0,
                "avg_facts_ms": 0.0,
                "avg_sessions_ms": 0.0,
                "avg_profile_ms": 0.0,
                "cold_runs": 0,
                "warm_latency_ms_p50": 0.0,
                "last_at": "",
            }

        def percentile(values: list[float], p: float) -> float:
            if not values:
                return 0.0
            values = sorted(values)
            index = (len(values) - 1) * p / 100.0
            low = int(index)
            high = min(low + 1, len(values) - 1)
            return values[low] + (values[high] - values[low]) * (index - low)

        latencies = [float(row["latency_ms"] or 0.0) for row in rows]
        return {
            "count": len(rows),
            "latency_ms_p50": round(percentile(latencies, 50), 1),
            "latency_ms_p95": round(percentile(latencies, 95), 1),
            "avg_candidates": round(
                sum(float(row["candidates"] or 0) for row in rows) / len(rows), 1
            ),
            "avg_passed": round(
                sum(float(row["passed"] or 0) for row in rows) / len(rows), 1
            ),
            "avg_gate_dropped": round(
                sum(float(row["gate_dropped"] or 0) for row in rows) / len(rows), 1
            ),
            "avg_top_score": round(
                sum(float(row["top_score"] or 0) for row in rows) / len(rows), 3
            ),
            "avg_embed_ms": round(
                sum(float(row["embed_ms"] or 0) for row in rows) / len(rows), 1
            ),
            "avg_facts_ms": round(
                sum(float(row["facts_ms"] or 0) for row in rows) / len(rows), 1
            ),
            "avg_sessions_ms": round(
                sum(float(row["sessions_ms"] or 0) for row in rows) / len(rows), 1
            ),
            "avg_profile_ms": round(
                sum(float(row["profile_ms"] or 0) for row in rows) / len(rows), 1
            ),
            "cold_runs": sum(1 for row in rows if int(row.get("cold") or 0)),
            "warm_latency_ms_p50": round(
                percentile(
                    [
                        float(row["latency_ms"] or 0.0)
                        for row in rows
                        if not int(row.get("cold") or 0)
                    ],
                    50,
                ),
                1,
            ),
            "last_at": str(rows[0].get("created_at") or ""),
        }

    def quality_report(
        self,
        *,
        since: str = "",
        max_rows: int = 500,
        scope_ids: Sequence[str] | None = None,
        all_scopes: bool = True,
        embedding_status: str = "",
    ) -> dict[str, Any]:
        now = utc_now()
        quality_scope_sql, quality_scope_params = _scope_predicate(
            "scope_id", scope_ids=scope_ids, all_scopes=all_scopes
        )
        fact_scope_sql, fact_scope_params = _scope_predicate(
            "f.scope_id", scope_ids=scope_ids, all_scopes=all_scopes
        )
        rows = self.recent_recall_metrics(since=since, limit=max_rows)
        total = len(rows)

        def pct_of(values: list[float], p: float) -> float:
            if not values:
                return 0.0
            ordered = sorted(values)
            index = (len(ordered) - 1) * p / 100.0
            low = int(index)
            high = min(low + 1, len(ordered) - 1)
            return ordered[low] + (ordered[high] - ordered[low]) * (
                index - low
            )

        if total:
            latencies = [float(row.get("latency_ms") or 0.0) for row in rows]
            empty = sum(1 for row in rows if int(row.get("injected") or 0) == 0)
            lexical = sum(1 for row in rows if str(row.get("mode") or "") == "lexical")
            candidates = sum(int(row.get("candidates") or 0) for row in rows)
            dropped = sum(int(row.get("gate_dropped") or 0) for row in rows)
            result = {
                "total_recalls": total,
                "empty_recalls": empty,
                "empty_rate": round(empty / total, 4),
                "gate_drop_rate": round(dropped / max(1, candidates), 4),
                "embedding_fallback_rate": round(lexical / total, 4),
                "latency_ms_p50": round(pct_of(latencies, 50), 1),
                "latency_ms_p95": round(pct_of(latencies, 95), 1),
            }
        else:
            result = {
                "total_recalls": 0,
                "empty_recalls": 0,
                "empty_rate": 0.0,
                "gate_drop_rate": 0.0,
                "embedding_fallback_rate": 0.0,
                "latency_ms_p50": 0.0,
                "latency_ms_p95": 0.0,
            }
        cutoff = str(since or "")
        with self._lock:
            stale_sql = (
                "SELECT COUNT(*) AS n FROM facts f WHERE "
                f"{_active_fact_sql('f')} AND f.superseded_by IS NULL "
                "AND f.recall_count = 0 AND f.importance < 0.35"
            )
            stale_params: list[Any] = [now]
            if cutoff:
                stale_sql += " AND f.created_at < ?"
                stale_params.append(cutoff)
            stale_sql += fact_scope_sql
            stale_params.extend(fact_scope_params)
            stale = int(self._conn.execute(stale_sql, tuple(stale_params)).fetchone()["n"])
            pending_obs_conflicts = int(
                self._conn.execute(
                    "SELECT COUNT(*) AS n FROM observations WHERE status = 'candidate' "
                    "AND conflicts_with IS NOT NULL"
                    + quality_scope_sql,
                    tuple(quality_scope_params),
                ).fetchone()["n"]
            )
            active_fact_rows = self._conn.execute(
                "SELECT f.id, f.text, f.category, f.scope_id FROM facts f WHERE "
                f"{_active_fact_sql('f')} AND f.superseded_by IS NULL"
                + fact_scope_sql,
                (now, *fact_scope_params),
            ).fetchall()
            coexist_rows = self._conn.execute(
                "SELECT fact_id, conflicting_fact_id FROM conflict_resolutions "
                "WHERE resolution = 'coexist' AND fact_id IS NOT NULL "
                "AND conflicting_fact_id IS NOT NULL"
            ).fetchall()
            pending_lessons = int(
                self._conn.execute(
                    "SELECT COUNT(*) AS n FROM session_learnings "
                    "WHERE status = 'candidate'"
                    + quality_scope_sql,
                    tuple(quality_scope_params),
                ).fetchone()["n"]
            )
            signal_rows = self._conn.execute(
                "SELECT feedback.signal AS signal, "
                "COUNT(DISTINCT feedback.fact_id) AS facts "
                "FROM retrieval_feedback feedback JOIN facts f "
                "ON f.id = feedback.fact_id WHERE 1=1"
                + quality_scope_sql.replace("scope_id", "f.scope_id")
                + " GROUP BY feedback.signal",
                tuple(quality_scope_params),
            ).fetchall()
            stale_feedback = int(
                self._conn.execute(
                    "SELECT COUNT(DISTINCT feedback.fact_id) AS n "
                    "FROM retrieval_feedback feedback JOIN facts f "
                    "ON f.id = feedback.fact_id "
                    "WHERE feedback.signal = 'stale' AND "
                    f"{_active_fact_sql('f')} AND f.superseded_by IS NULL"
                    + quality_scope_sql.replace("scope_id", "f.scope_id"),
                    (now, *quality_scope_params),
                ).fetchone()["n"]
            )
        feedback_counts = {
            str(row["signal"] or "").lower(): int(row["facts"])
            for row in signal_rows
        }
        open_fact_conflicts = 0
        open_conflicts_truncated = False
        if len(active_fact_rows) >= 2:
            try:
                from .conflict import audit_fact_conflicts
            except ImportError:  # direct import from the plugin directory
                from core.conflict import audit_fact_conflicts
            facts_for_audit = [dict(row) for row in active_fact_rows]
            total_pairs = len(facts_for_audit) * (len(facts_for_audit) - 1) // 2
            audit = audit_fact_conflicts(
                facts_for_audit,
                max_pairs=max(1, min(total_pairs, 500_000)),
            )
            open_conflicts_truncated = bool(audit.get("truncated"))
            resolved_pairs = {
                frozenset((int(row["fact_id"]), int(row["conflicting_fact_id"])))
                for row in coexist_rows
            }
            for group in audit.get("groups") or []:
                if str(group.get("kind") or "") not in {"conflict", "duplicate"}:
                    continue
                for pair in group.get("pairs") or []:
                    left = int((pair.get("left") or {}).get("id") or 0)
                    right = int((pair.get("right") or {}).get("id") or 0)
                    if (
                        left
                        and right
                        and frozenset((left, right)) in resolved_pairs
                    ):
                        continue
                    open_fact_conflicts += 1
        raw_status = str(embedding_status or "").strip().lower()
        if raw_status == "fts_only":
            current_mode_name, sample_mode = "fts_only", "lexical"
        elif raw_status == "ready":
            current_mode_name, sample_mode = "hybrid", "hybrid"
        elif raw_status in {
            "missing_api_key",
            "missing_dependencies",
            "incomplete_model_cache",
            "dimension_mismatch",
            "endpoint_error",
        }:
            current_mode_name, sample_mode = "lexical_fallback", "lexical"
        else:
            current_mode_name, sample_mode = "unknown", ""
        current_rows = [
            row
            for row in rows
            if sample_mode and str(row.get("mode") or "") == sample_mode
        ]
        current_latencies = [
            float(row.get("latency_ms") or 0.0) for row in current_rows
        ]
        observed_modes: dict[str, int] = {}
        for row in rows:
            mode_name = str(row.get("mode") or "")
            observed_modes[mode_name] = observed_modes.get(mode_name, 0) + 1
        current_mode = {
            "embedding_status": raw_status,
            "mode": current_mode_name,
            "sample_mode": sample_mode,
            "sample_count": len(current_rows),
            "latency_ms_p50": round(pct_of(current_latencies, 50), 1),
            "latency_ms_p95": round(pct_of(current_latencies, 95), 1),
            "cold_samples": sum(
                1 for row in current_rows if int(row.get("cold") or 0) != 0
            ),
            "warm_samples": sum(
                1 for row in current_rows if int(row.get("cold") or 0) == 0
            ),
            "observed_mode_counts": observed_modes,
            "historical_fallback_rate": result["embedding_fallback_rate"],
            "historical_fallback_rate_label": "historical",
            "historical_fallback_rate_note": (
                "historical lexical share across retained recall_metrics "
                "rows in this window; includes earlier modes and is not a "
                "current-mode fallback rate"
            ),
        }
        return {
            **result,
            "current_mode": current_mode,
            "stale_active_facts": stale,
            "open_conflicts": open_fact_conflicts,
            "open_conflicts_truncated": open_conflicts_truncated,
            "pending_observation_conflicts": pending_obs_conflicts,
            "pending_session_learnings": pending_lessons,
            "helpful_count": feedback_counts.get("helpful", 0),
            "harmful_count": feedback_counts.get("harmful", 0),
            "unhelpful_count": feedback_counts.get("unhelpful", 0),
            "flagged_stale_count": stale_feedback,
            "since": cutoff,
            "scope_filter": (
                None if all_scopes and scope_ids is None else list(scope_ids or [])
            ),
        }

    def drift_audit(
        self,
        *,
        plugin_version: str = "",
        schema_version: int | None = None,
    ) -> dict[str, Any]:
        """Read-only scan for version/schema claims in active facts and pending observations."""

        now = utc_now()
        schema_ref = int(
            SCHEMA_VERSION if schema_version is None else schema_version
        )
        with self._lock:
            fact_rows = [
                dict(row)
                for row in self._conn.execute(
                    "SELECT f.id, f.category, f.scope_id, f.source, "
                    "f.created_at, f.text, f.keywords FROM facts f WHERE "
                    f"{_active_fact_sql('f')} AND f.superseded_by IS NULL "
                    "ORDER BY f.id",
                    (now,),
                ).fetchall()
            ]
            observation_rows = [
                dict(row)
                for row in self._conn.execute(
                    "SELECT id, status, type, scope_id, created_at, text "
                    "FROM observations WHERE status IN ('candidate', 'pending') "
                    "ORDER BY id"
                ).fetchall()
            ]

        def build_section(rows: list[dict[str, Any]]) -> dict[str, Any]:
            claims: list[dict[str, Any]] = []
            group_map: dict[str, dict[str, Any]] = {}
            for row in rows:
                text = str(row.get("text") or "")
                keywords = str(row.get("keywords") or "")
                token_source = f"{text}\n{keywords}" if keywords else text
                tokens = _extract_drift_tokens(token_source)
                if not tokens:
                    continue
                row_id = int(row.get("id") or 0)
                category = str(
                    row.get("category") or row.get("type") or ""
                )
                claim = {
                    "id": row_id,
                    "observation_id": row_id if "status" in row else None,
                    "category": category,
                    "type": str(row.get("type") or ""),
                    "status": str(row.get("status") or ""),
                    "scope_id": str(row.get("scope_id") or ""),
                    "source": str(row.get("source") or ""),
                    "created_at": str(row.get("created_at") or ""),
                    "tokens": [token for token, _ in tokens],
                    "claim": text,
                }
                claims.append(claim)
                for token, kind in tokens:
                    item = group_map.setdefault(
                        token,
                        {
                            "token": token,
                            "kind": kind,
                            "count": 0,
                            "ids": [],
                            "categories": set(),
                            "category_counts": {},
                            "claims": [],
                        },
                    )
                    item["count"] += 1
                    item["ids"].append(row_id)
                    item["categories"].add(category)
                    item["category_counts"][category] = (
                        int(item["category_counts"].get(category, 0)) + 1
                    )
                    item["claims"].append(
                        {
                            "id": row_id,
                            "category": category,
                            "type": str(row.get("type") or ""),
                            "status": str(row.get("status") or ""),
                            "claim": text,
                        }
                    )
            groups: list[dict[str, Any]] = []
            for item in group_map.values():
                item["ids"] = sorted(set(item["ids"]))
                item["categories"] = sorted(item["categories"])
                item["claims"].sort(key=lambda entry: entry["id"])
                groups.append(item)
            groups.sort(
                key=lambda entry: (
                    0 if entry["kind"] == "version" else 1,
                    entry["token"],
                )
            )
            claims.sort(key=lambda entry: entry["id"])
            return {
                "scanned": len(rows),
                "matched": len(claims),
                "ids": sorted({entry["id"] for entry in claims}),
                "claims": claims,
                "groups": groups,
                "token_count": len(groups),
            }

        active_section = build_section(fact_rows)
        pending_section = build_section(observation_rows)
        return {
            "read_only": True,
            "applied": False,
            "writes": 0,
            "reference": {
                "plugin_version": str(plugin_version or ""),
                "schema_version": schema_ref,
            },
            "active_facts": active_section,
            "pending_observations": {
                "statuses": ["candidate", "pending"],
                **pending_section,
            },
            "scanned": active_section["scanned"],
            "matched": active_section["matched"],
            "ids": active_section["ids"],
            "claims": active_section["claims"],
            "groups": active_section["groups"],
            "pending_ids": pending_section["ids"],
            "pending_claims": pending_section["claims"],
            "pending_groups": pending_section["groups"],
        }

    def recent_recall_metrics(
        self, *, since: str = "", limit: int = 500
    ) -> list[dict[str, Any]]:
        limit = max(1, int(limit))
        sql = "SELECT * FROM recall_metrics"
        params: list[Any] = []
        if since:
            sql += " WHERE created_at >= ?"
            params.append(str(since))
        sql += " ORDER BY id DESC LIMIT ?"
        params.append(limit)
        with self._lock:
            rows = self._conn.execute(sql, tuple(params)).fetchall()
        return [dict(row) for row in rows]

    # -- deterministic retrieval feedback (schema v21) ---------------------

    def record_feedback(
        self,
        fact_id: int,
        signal: str,
        *,
        query: str = "",
        reason: str = "",
        source: str = "cli",
        peer_id: str = "",
        workspace_id: str = "",
        scope_id: str = "",
        scope_ids: Sequence[str] | None = None,
        all_scopes: bool = False,
    ) -> dict[str, Any]:
        """Persist one operator/agent feedback signal for a fact."""

        signal_text = str(signal or "").strip().lower()
        if signal_text not in FEEDBACK_SIGNALS:
            raise ValueError(
                f"unknown feedback signal {signal!r}; expected one of "
                f"{', '.join(FEEDBACK_SIGNALS)}"
            )
        source_text = str(source or "cli").strip().lower()
        if source_text not in FEEDBACK_SOURCES:
            source_text = "cli"
        now = utc_now()
        clean_query = redact_secrets(str(query or "").strip())[:500]
        clean_reason = redact_secrets(str(reason or "").strip())[:500]
        with self._lock:
            lookup = "SELECT id FROM facts WHERE id = ?"
            lookup_params: list[Any] = [int(fact_id)]
            if peer_id:
                lookup += " AND peer_id = ?"
                lookup_params.append(str(peer_id))
            if workspace_id:
                lookup += " AND workspace_id = ?"
                lookup_params.append(str(workspace_id))
            scope_sql, scope_params = _scope_predicate(
                "scope_id",
                scope_id=scope_id,
                scope_ids=scope_ids,
                all_scopes=all_scopes,
            )
            lookup += scope_sql
            lookup_params.extend(scope_params)
            row = self._conn.execute(lookup, tuple(lookup_params)).fetchone()
            if row is None:
                raise ValueError(f"fact {fact_id} does not exist")
            with self._conn:
                cursor = self._conn.execute(
                    "INSERT INTO retrieval_feedback "
                    "(fact_id, query, signal, reason, source, created_at) "
                    "VALUES (?, ?, ?, ?, ?, ?)",
                    (
                        int(fact_id),
                        clean_query,
                        signal_text,
                        clean_reason,
                        source_text,
                        now,
                    ),
                )
        return {
            "id": int(cursor.lastrowid),
            "fact_id": int(fact_id),
            "query": clean_query,
            "signal": signal_text,
            "reason": clean_reason,
            "source": source_text,
            "created_at": now,
        }

    def feedback_summary(
        self, fact_ids: Iterable[int] | None = None
    ) -> dict[int, dict[str, int]]:
        """Aggregate feedback counts per fact id in one indexed query."""

        ids = sorted({int(value) for value in (fact_ids or []) if int(value) > 0})
        empty = {signal: 0 for signal in FEEDBACK_SIGNALS}
        if not ids:
            return {}
        placeholders = ",".join("?" for _ in ids)
        with self._lock:
            rows = self._conn.execute(
                f"SELECT fact_id, signal, COUNT(*) AS n FROM retrieval_feedback "
                f"WHERE fact_id IN ({placeholders}) GROUP BY fact_id, signal",
                tuple(ids),
            ).fetchall()
        summary: dict[int, dict[str, int]] = {}
        for row in rows:
            fact_id = int(row["fact_id"])
            bucket = summary.setdefault(fact_id, dict(empty))
            signal = str(row["signal"] or "").lower()
            if signal in bucket:
                bucket[signal] = int(row["n"])
        for bucket in summary.values():
            bucket["total"] = sum(bucket[signal] for signal in FEEDBACK_SIGNALS)
            bucket["net"] = (
                bucket["helpful"]
                - bucket["unhelpful"]
                - 2 * bucket["harmful"]
                - bucket["stale"]
            )
        return summary

    def feedback_for_fact(
        self, fact_id: int, *, limit: int = 50
    ) -> list[dict[str, Any]]:
        """Return the newest feedback rows for one fact."""

        limit = max(1, min(int(limit), 200))
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM retrieval_feedback WHERE fact_id = ? "
                "ORDER BY id DESC LIMIT ?",
                (int(fact_id), limit),
            ).fetchall()
        return [dict(row) for row in rows]

    def feedback_stats(self) -> dict[str, Any]:
        """Return quality-facing aggregate feedback counts.

        ``helpful_count``/``harmful_count``/``flagged_stale_count`` count
        distinct facts carrying that signal; ``total_signals`` counts rows.
        """

        with self._lock:
            signal_rows = self._conn.execute(
                "SELECT signal, COUNT(*) AS n, COUNT(DISTINCT fact_id) AS facts "
                "FROM retrieval_feedback GROUP BY signal"
            ).fetchall()
            source_rows = self._conn.execute(
                "SELECT source, COUNT(*) AS n FROM retrieval_feedback "
                "GROUP BY source"
            ).fetchall()
            stale_active = int(
                self._conn.execute(
                    "SELECT COUNT(DISTINCT feedback.fact_id) AS n "
                    "FROM retrieval_feedback feedback JOIN facts f "
                    "ON f.id = feedback.fact_id "
                    "WHERE feedback.signal = 'stale' AND f.valid_to IS NULL"
                ).fetchone()["n"]
            )
        signals = {signal: 0 for signal in FEEDBACK_SIGNALS}
        fact_counts = {signal: 0 for signal in FEEDBACK_SIGNALS}
        total = 0
        for row in signal_rows:
            signal = str(row["signal"] or "").lower()
            if signal in signals:
                signals[signal] = int(row["n"])
                fact_counts[signal] = int(row["facts"])
                total += int(row["n"])
        return {
            "total_signals": total,
            "helpful_count": fact_counts["helpful"],
            "unhelpful_count": fact_counts["unhelpful"],
            "harmful_count": fact_counts["harmful"],
            "flagged_stale_count": stale_active,
            "signal_counts": signals,
            "sources": {
                str(row["source"] or "cli"): int(row["n"]) for row in source_rows
            },
        }

    def quick_check(self) -> str:
        with self._lock:
            row = self._conn.execute("PRAGMA quick_check").fetchone()
        return str(row[0]) if row else "unknown"

    def schema_version(self) -> int:
        with self._lock:
            row = self._conn.execute("PRAGMA user_version").fetchone()
        return int(row[0]) if row else 0

    def stats(self) -> dict[str, Any]:
        with self._lock:
            total = self._conn.execute("SELECT COUNT(*) AS n FROM facts").fetchone()["n"]
            stat_now = utc_now()
            active = self._conn.execute(
                "SELECT COUNT(*) AS n FROM facts f WHERE "
                f"{_active_fact_sql('f')}",
                (stat_now,),
            ).fetchone()["n"]
            retired = int(total) - int(active)
            builtin_mirrors = self._conn.execute(
                "SELECT COUNT(*) AS n FROM facts f WHERE "
                f"{_active_fact_sql('f')} "
                "AND f.source = 'builtin-import'",
                (stat_now,),
            ).fetchone()["n"]
            dynamic = int(active) - int(builtin_mirrors)
            events = self._conn.execute(
                "SELECT COUNT(*) AS n FROM events "
                "WHERE NOT EXISTS ("
                "SELECT 1 FROM deleted_sessions d "
                "WHERE d.session_id = events.session_id)"
            ).fetchone()["n"]
            embeddings = self._conn.execute(
                "SELECT COUNT(*) AS n FROM embeddings"
            ).fetchone()["n"]
            jobs_queued = self._conn.execute(
                "SELECT COUNT(*) AS n FROM jobs WHERE status = 'queued'"
            ).fetchone()["n"]
            observations_candidate = self._conn.execute(
                "SELECT COUNT(*) AS n FROM observations WHERE status = 'candidate'"
            ).fetchone()["n"]
            observations_conflicts = self._conn.execute(
                "SELECT COUNT(*) AS n FROM observations "
                "WHERE status = 'candidate' AND conflicts_with IS NOT NULL"
            ).fetchone()["n"]
            superseded_facts = self._conn.execute(
                "SELECT COUNT(*) AS n FROM facts "
                "WHERE valid_to IS NOT NULL AND superseded_by IS NOT NULL"
            ).fetchone()["n"]
            consolidation_runs = self._conn.execute(
                "SELECT COUNT(*) AS n FROM consolidation_runs"
            ).fetchone()["n"]
            representations = self._conn.execute(
                "SELECT COUNT(*) AS n FROM representations"
            ).fetchone()["n"]
            recall_metrics = self._conn.execute(
                "SELECT COUNT(*) AS n FROM recall_metrics"
            ).fetchone()["n"]
            fact_links = self._conn.execute(
                "SELECT COUNT(*) AS n FROM fact_links WHERE valid_to IS NULL"
            ).fetchone()["n"]
            fact_outcomes = self._conn.execute(
                "SELECT COUNT(*) AS n FROM fact_outcomes"
            ).fetchone()["n"]
            dream_runs = self._conn.execute(
                "SELECT COUNT(*) AS n FROM dream_runs"
            ).fetchone()["n"]
            categories = [
                dict(row)
                for row in self._conn.execute(
                    "SELECT f.category AS category, COUNT(*) AS count "
                    "FROM facts f WHERE "
                    f"{_active_fact_sql('f')} "
                    "GROUP BY f.category ORDER BY count DESC",
                    (stat_now,),
                ).fetchall()
            ]
            oldest = self._conn.execute(
                "SELECT MIN(f.created_at) AS value FROM facts f WHERE "
                f"{_active_fact_sql('f')}",
                (stat_now,),
            ).fetchone()["value"]
            newest = self._conn.execute(
                "SELECT MAX(f.created_at) AS value FROM facts f WHERE "
                f"{_active_fact_sql('f')}",
                (stat_now,),
            ).fetchone()["value"]

        size_bytes = 0
        for suffix in ("", "-wal", "-shm"):
            candidate = Path(str(self.db_path) + suffix)
            if candidate.exists():
                size_bytes += candidate.stat().st_size

        return {
            "db_path": str(self.db_path),
            "db_bytes": size_bytes,
            "facts_total": int(total),
            "facts_active": int(active),
            "facts_retired": retired,
            "facts_trashed": retired,
            "facts_builtin_mirrors": int(builtin_mirrors),
            "facts_dynamic": dynamic,
            "events": int(events),
            "embeddings": int(embeddings),
            "jobs_queued": int(jobs_queued),
            "observations_candidate": int(observations_candidate),
            "observations_conflicts": int(observations_conflicts),
            "facts_superseded": int(superseded_facts),
            "consolidation_runs": int(consolidation_runs),
            "fact_links": int(fact_links),
            "fact_outcomes": int(fact_outcomes),
            "dream_runs": int(dream_runs),
            "dream_cursor_fact_id": self.dream_cursor(),
            "representations": int(representations),
            "recall_metrics": int(recall_metrics),
            "categories": categories,
            "oldest_active": oldest,
            "newest_active": newest,
            "evolution": self.evolution_health(),
        }

    # -- operator overview & safe compaction ------------------------------

    def _fts_identity_counts(self) -> tuple[int, int]:
        """Return (missing facts in FTS, orphan FTS rows).

        Uses the FTS5 docsize shadow table so a count-preserving index swap is
        still detected. Caller may hold ``self._lock``; the RLock makes nested
        use safe.
        """

        if not self._table_exists("facts_fts_docsize"):
            return (0, 0)
        with self._lock:
            missing = int(
                self._conn.execute(
                    "SELECT COUNT(*) AS n FROM facts f "
                    "LEFT JOIN facts_fts_docsize d ON d.id = f.id "
                    "WHERE d.id IS NULL"
                ).fetchone()["n"]
            )
            orphan = int(
                self._conn.execute(
                    "SELECT COUNT(*) AS n FROM facts_fts_docsize d "
                    "LEFT JOIN facts f ON f.id = d.id "
                    "WHERE f.id IS NULL"
                ).fetchone()["n"]
            )
        return (missing, orphan)

    def database_overview(
        self,
        *,
        embedding_model: str = "",
        embedding_provider: str = "",
    ) -> dict[str, Any]:
        """Read-only storage, memory, and retrieval overview for operators."""

        db_path = self.db_path
        file_paths = {
            "db": Path(str(db_path)),
            "wal": Path(str(db_path) + "-wal"),
            "shm": Path(str(db_path) + "-shm"),
        }

        def file_size(path: Path) -> int:
            try:
                return int(path.stat().st_size)
            except OSError:
                return 0

        def file_mode(path: Path) -> str:
            try:
                return f"{stat.S_IMODE(path.stat().st_mode):04o}"
            except OSError:
                return ""

        sizes = {name: file_size(path) for name, path in file_paths.items()}
        modes = {name: file_mode(path) for name, path in file_paths.items()}
        existing_modes = [mode for name, mode in modes.items() if name == "db" or sizes[name]]
        permissions_secure = bool(
            sizes["db"] and all(mode == "0600" for mode in existing_modes)
        )
        with self._lock:
            now = utc_now()
            journal_row = self._conn.execute("PRAGMA journal_mode").fetchone()
            journal_mode = str(journal_row[0] if journal_row else "").lower()
            schema_version = int(
                self._conn.execute("PRAGMA user_version").fetchone()[0] or 0
            )
            facts_total = int(
                self._conn.execute("SELECT COUNT(*) AS n FROM facts").fetchone()["n"]
            )
            facts_active = int(
                self._conn.execute(
                    "SELECT COUNT(*) AS n FROM facts f WHERE "
                    f"{_active_fact_sql('f')}",
                    (now,),
                ).fetchone()["n"]
            )
            facts_deprecated = max(0, facts_total - facts_active)
            entities = 0
            if self._table_exists("session_entities"):
                entities = int(
                    self._conn.execute(
                        "SELECT COUNT(DISTINCT entity) AS n FROM session_entities"
                    ).fetchone()["n"]
                )
            graph_edges = 0
            if self._table_exists("fact_links"):
                graph_edges = int(
                    self._conn.execute(
                        "SELECT COUNT(*) AS n FROM fact_links "
                        "WHERE valid_to IS NULL"
                    ).fetchone()["n"]
                )
            events = int(
                self._conn.execute("SELECT COUNT(*) AS n FROM events").fetchone()["n"]
            )
            summaries = 0
            if self._table_exists("session_summaries"):
                summaries = int(
                    self._conn.execute(
                        "SELECT COUNT(*) AS n FROM session_summaries"
                    ).fetchone()["n"]
                )
            embeddings = int(
                self._conn.execute("SELECT COUNT(*) AS n FROM embeddings").fetchone()["n"]
            )
            feedback_rows = self._conn.execute(
                "SELECT signal, COUNT(*) AS n FROM retrieval_feedback GROUP BY signal"
            ).fetchall()
            feedback = {"helpful": 0, "harmful": 0, "stale": 0}
            for row in feedback_rows:
                signal = str(row["signal"] or "").lower()
                if signal in feedback:
                    feedback[signal] = int(row["n"])
            recalled_rows = self._conn.execute(
                "SELECT f.id, f.text, f.category, f.scope_id, f.recall_count "
                "FROM facts f WHERE "
                f"{_active_fact_sql('f')} AND f.recall_count > 0 "
                "ORDER BY f.recall_count DESC, f.id DESC LIMIT 5",
                (now,),
            ).fetchall()
            orphaned_embeddings = int(
                self._conn.execute(
                    "SELECT COUNT(*) AS n FROM embeddings "
                    "WHERE owner_type = 'fact' AND CAST(owner_id AS INTEGER) "
                    "NOT IN (SELECT id FROM facts)"
                ).fetchone()["n"]
            )
            dangling_links = int(
                self._conn.execute(
                    "SELECT COUNT(*) AS n FROM fact_links l "
                    "WHERE l.valid_to IS NULL AND ("
                    "NOT EXISTS (SELECT 1 FROM facts f WHERE f.id = "
                    "l.source_fact_id AND "
                    f"{_active_fact_sql('f')}) OR "
                    "NOT EXISTS (SELECT 1 FROM facts f WHERE f.id = "
                    "l.target_fact_id AND "
                    f"{_active_fact_sql('f')}))",
                    (now, now),
                ).fetchone()["n"]
            )
            duplicate_active_facts = int(
                self._conn.execute(
                    "SELECT COALESCE(SUM(cnt - 1), 0) AS n FROM ("
                    "SELECT COUNT(*) AS cnt FROM facts f WHERE "
                    f"{_active_fact_sql('f')} "
                    "GROUP BY f.workspace_id, f.peer_id, f.scope_id, "
                    "lower(trim(f.text)) HAVING COUNT(*) > 1)",
                    (now,),
                ).fetchone()["n"]
            )
            facts_rows = int(
                self._conn.execute("SELECT COUNT(*) AS n FROM facts").fetchone()["n"]
            )
            provenance = self.dangling_provenance_preview()
            fts_missing_rows, fts_orphan_rows = self._fts_identity_counts()
            # External-content FTS5 tables derive COUNT(*) from the source
            # table, so compare the actual indexed-document shadow table when
            # present; fall back to the virtual table for older SQLite builds.
            if self._table_exists("facts_fts_docsize"):
                fts_rows = int(
                    self._conn.execute(
                        "SELECT COUNT(*) AS n FROM facts_fts_docsize"
                    ).fetchone()["n"]
                )
                fts_row_mismatch = fts_missing_rows + fts_orphan_rows
            else:
                fts_rows = int(
                    self._conn.execute(
                        "SELECT COUNT(*) AS n FROM facts_fts"
                    ).fetchone()["n"]
                )
                fts_row_mismatch = abs(facts_rows - fts_rows)
        recalled = [
            {
                "id": int(row["id"]),
                "text": redact_secrets(str(row["text"] or ""))[:160],
                "category": str(row["category"] or ""),
                "scope_id": str(row["scope_id"] or ""),
                "recall_count": int(row["recall_count"] or 0),
            }
            for row in recalled_rows
        ]
        coverage_detail = embedding_index_coverage(
            self._conn,
            embedding_model,
            provider=embedding_provider,
            now=now,
        )
        coverage = float(coverage_detail["coverage"])
        evolution = self.evolution_health()
        return {
            "db": {
                "path": str(db_path),
                "size_bytes": sizes["db"],
                "wal_bytes": sizes["wal"],
                "shm_bytes": sizes["shm"],
                "total_bytes": sum(sizes.values()),
                "journal_mode": journal_mode,
                "modes": modes,
                "permissions_secure": permissions_secure,
                "schema_version": schema_version,
            },
            "memory": {
                "facts_total": facts_total,
                "facts_active": facts_active,
                "facts_deprecated": facts_deprecated,
                "entities": entities,
                "graph_edges": graph_edges,
                "events": events,
                "session_summaries": summaries,
            },
            "retrieval": {
                "embeddings": embeddings,
                "embedding_coverage": round(coverage, 4),
                "coverage_status": coverage_detail.get("coverage_status", ""),
                "embedding_coverage_detail": coverage_detail,
                "chunk_embedding_coverage": chunk_embedding_coverage(
                    self._conn, embedding_model
                ),
                "embeddings_by_model": coverage_detail.get("models", []),
                "inactive_vectors": coverage_detail.get("inactive_vectors", 0),
                "stale_embedding_vectors": coverage_detail.get("stale_vectors", 0),
                "active_embedding_model": embedding_model,
                "feedback": {**feedback, "total": sum(feedback.values())},
                "top_recalled": recalled,
            },
            "health": {
                "orphaned_embeddings": orphaned_embeddings,
                "dangling_links": dangling_links,
                "duplicate_active_facts": duplicate_active_facts,
                "fts_row_mismatch": fts_row_mismatch,
                "fts_missing_rows": fts_missing_rows,
                "fts_orphan_rows": fts_orphan_rows,
                "dangling_source_events": provenance["facts_source_events"],
                "dangling_observation_facts": provenance[
                    "observations_resolved_facts"
                ],
                "dangling_observation_events": provenance["observations_events"],
                "facts_rows": facts_rows,
                "fts_rows": fts_rows,
                "healthy": all(
                    count == 0
                    for count in (
                        orphaned_embeddings,
                        dangling_links,
                        duplicate_active_facts,
                        fts_row_mismatch,
                        provenance["facts_source_events"],
                        provenance["observations_resolved_facts"],
                        provenance["observations_events"],
                    )
                ),
            },
            "evolution": evolution,
        }

    def wal_checkpoint(self, mode: str = "PASSIVE") -> dict[str, Any]:
        """Best-effort WAL checkpoint for maintenance jobs and diagnostics."""

        normalized = str(mode or "PASSIVE").strip().upper()
        if normalized not in {"PASSIVE", "FULL", "RESTART", "TRUNCATE"}:
            normalized = "PASSIVE"
        with self._lock:
            row = self._conn.execute(
                f"PRAGMA wal_checkpoint({normalized})"
            ).fetchone()
        if row is None:
            return {"mode": normalized, "busy": 0, "log": 0, "checkpointed": 0}
        return {
            "mode": normalized,
            "busy": int(row[0] or 0),
            "log": int(row[1] or 0),
            "checkpointed": int(row[2] or 0),
        }

    def compact_database(
        self,
        *,
        dry_run: bool = False,
        vacuum: bool = False,
        embedding_model: str = "",
        prune_stale_embeddings: bool = False,
    ) -> dict[str, Any]:
        """Safely remove orphaned embeddings and compact SQLite storage."""

        db_path = self.db_path

        def total_bytes() -> int:
            size = 0
            for suffix in ("", "-wal", "-shm"):
                try:
                    size += int(Path(str(db_path) + suffix).stat().st_size)
                except OSError:
                    pass
            return size

        def wal_bytes() -> int:
            try:
                return int(Path(str(db_path) + "-wal").stat().st_size)
            except OSError:
                return 0

        before = total_bytes()
        wal_before = wal_bytes()
        errors: list[str] = []
        warnings: list[str] = []
        orphan_sql = (
            "SELECT COUNT(*) AS n FROM embeddings "
            "WHERE owner_type = 'fact' AND CAST(owner_id AS INTEGER) NOT IN "
            "(SELECT id FROM facts)"
        )
        report: dict[str, Any] = {
            "ok": True,
            "dry_run": bool(dry_run),
            "before_bytes": before,
            "after_bytes": before,
            "saved_bytes": 0,
            "wal_bytes_before": wal_before,
            "wal_bytes_after": wal_before,
            "wal_bytes": wal_before,
            "wal_truncated": False,
            "wal_checkpoint": {},
            "orphaned_embeddings_removed": 0,
            "stale_embedding_vectors": 0,
            "stale_embedding_vectors_removed": 0,
            "stale_embedding_vectors_would_remove": 0,
            "stale_embedding_prune_requested": bool(prune_stale_embeddings),
            "stale_embedding_prune_eligible": False,
            "stale_embedding_prune_reason": "",
            "active_embedding_model": str(embedding_model or ""),
            "coverage_status": "",
            "embedding_coverage": 0.0,
            "embedding_coverage_complete": False,
            "embedding_models": [],
            "inactive_embedding_vectors": 0,
            "fts_optimized": 0,
            "fts_rebuild_recommended": False,
            "vacuumed": False,
            "errors": errors,
            "warnings": warnings,
        }
        orphan_count = 0
        try:
            with self._lock:
                orphan_count = int(self._conn.execute(orphan_sql).fetchone()["n"])
                report["orphaned_embeddings"] = orphan_count
                missing, orphan = self._fts_identity_counts()
                report["fts_rebuild_recommended"] = bool(missing or orphan)
                coverage = embedding_index_coverage(
                    self._conn,
                    embedding_model,
                    now=utc_now(),
                )
                prune = _embedding_prune_summary(coverage, embedding_model)
                report.update(prune)
                report["stale_embedding_vectors_would_remove"] = (
                    int(prune["stale_embedding_vectors"])
                    if prune_stale_embeddings
                    and prune["stale_embedding_prune_eligible"]
                    else 0
                )
                if dry_run:
                    return report
                try:
                    with self._conn:
                        cursor = self._conn.execute(
                            "DELETE FROM embeddings WHERE owner_type = 'fact' "
                            "AND CAST(owner_id AS INTEGER) NOT IN "
                            "(SELECT id FROM facts)"
                        )
                        if cursor.rowcount:
                            bump_embedding_cache_epoch(self._conn)
                    report["orphaned_embeddings_removed"] = max(
                        0, int(cursor.rowcount or 0)
                    )
                except sqlite3.Error as exc:
                    errors.append(f"orphan cleanup failed: {exc}")
                if prune_stale_embeddings:
                    if prune["stale_embedding_prune_eligible"]:
                        try:
                            with self._conn:
                                cursor = self._conn.execute(
                                    "DELETE FROM embeddings "
                                    "WHERE COALESCE(model, '') <> ?",
                                    (str(embedding_model),),
                                )
                                if cursor.rowcount:
                                    bump_embedding_cache_epoch(self._conn)
                            report["stale_embedding_vectors_removed"] = max(
                                0, int(cursor.rowcount or 0)
                            )
                        except sqlite3.Error as exc:
                            errors.append(f"stale embedding prune failed: {exc}")
                    else:
                        warnings.append(
                            "stale embedding prune skipped: "
                            + str(prune["stale_embedding_prune_reason"])
                        )
                for fts in (
                    "facts_fts",
                    "events_fts",
                    "session_summaries_fts",
                    "event_chunks_fts",
                ):
                    if not self._table_exists(fts):
                        continue
                    try:
                        self._conn.execute(
                            f"INSERT INTO {fts}({fts}) VALUES ('optimize')"
                        )
                        report["fts_optimized"] = int(report["fts_optimized"]) + 1
                    except sqlite3.Error as exc:
                        errors.append(f"{fts} optimize failed: {exc}")
                self._conn.commit()

                def checkpoint(mode: str) -> dict[str, Any]:
                    row = self._conn.execute(
                        f"PRAGMA wal_checkpoint({mode})"
                    ).fetchone()
                    if row is None:
                        return {"mode": mode, "busy": 0, "log": 0, "checkpointed": 0}
                    return {
                        "mode": mode,
                        "busy": int(row[0] or 0),
                        "log": int(row[1] or 0),
                        "checkpointed": int(row[2] or 0),
                    }

                wal_blocked = False
                try:
                    report["wal_checkpoint"] = checkpoint("PASSIVE")
                except sqlite3.Error as exc:
                    errors.append(f"wal checkpoint failed: {exc}")
                try:
                    self._conn.execute("PRAGMA optimize").fetchall()
                except sqlite3.Error as exc:
                    errors.append(f"pragma optimize failed: {exc}")
                if vacuum:
                    # A truncating checkpoint is best-effort: readers can make
                    # it busy. Fall back to PASSIVE and never fail the command.
                    try:
                        truncate_result = checkpoint("TRUNCATE")
                        report["wal_checkpoint"] = truncate_result
                        wal_blocked = bool(truncate_result.get("busy"))
                        if wal_blocked:
                            warnings.append(
                                "wal truncate checkpoint was blocked by a reader; "
                                "fell back to PASSIVE"
                            )
                            report["wal_checkpoint"] = checkpoint("PASSIVE")
                    except sqlite3.Error as exc:
                        wal_blocked = True
                        warnings.append(
                            f"wal truncate checkpoint failed ({exc}); "
                            "fell back to PASSIVE"
                        )
                        try:
                            report["wal_checkpoint"] = checkpoint("PASSIVE")
                        except sqlite3.Error as fallback_exc:
                            errors.append(
                                f"wal checkpoint fallback failed: {fallback_exc}"
                            )
                    try:
                        self._conn.execute("VACUUM")
                        report["vacuumed"] = True
                    except sqlite3.Error as exc:
                        errors.append(f"vacuum failed: {exc}")
                    # VACUUM can write new WAL pages; truncate again so the
                    # final reported size reflects the post-vacuum state.
                    try:
                        final_result = checkpoint("TRUNCATE")
                        report["wal_checkpoint"] = final_result
                        if bool(final_result.get("busy")):
                            wal_blocked = True
                            warnings.append(
                                "post-vacuum wal truncate was blocked by a reader; "
                                "fell back to PASSIVE"
                            )
                            report["wal_checkpoint"] = checkpoint("PASSIVE")
                        else:
                            wal_blocked = False
                    except sqlite3.Error as exc:
                        wal_blocked = True
                        warnings.append(
                            f"post-vacuum wal truncate failed ({exc}); "
                            "fell back to PASSIVE"
                        )
                        try:
                            report["wal_checkpoint"] = checkpoint("PASSIVE")
                        except sqlite3.Error as fallback_exc:
                            errors.append(
                                f"post-vacuum wal checkpoint fallback failed: "
                                f"{fallback_exc}"
                            )
                report["wal_blocked"] = wal_blocked
        except sqlite3.Error as exc:
            errors.append(f"database unavailable: {exc}")
        after = total_bytes()
        wal_after = wal_bytes()
        report["after_bytes"] = after
        report["saved_bytes"] = max(0, before - after)
        report["wal_bytes_before"] = wal_before
        report["wal_bytes_after"] = wal_after
        report["wal_bytes"] = wal_after
        report["wal_truncated"] = bool(vacuum and wal_after == 0 and not report.get("wal_blocked"))
        report["ok"] = not errors and not report.get("wal_blocked", False)
        return report

    # -- typed scope visibility & promotion -------------------------------

    def scope_stats(
        self, *, peer_id: str = "", workspace_id: str = ""
    ) -> list[dict[str, Any]]:
        """Aggregate per-scope fact, session, and pending counts.

        Read-only and deterministic: the operator/TUI use this to see which
        ``agent:``/``task:``/project scopes exist without inspecting rows.
        """

        totals: dict[str, dict[str, Any]] = {}

        def bucket(scope: str) -> dict[str, Any]:
            scope = str(scope or "")
            return totals.setdefault(
                scope,
                {
                    "scope_id": scope,
                    "facts_total": 0,
                    "facts_active": 0,
                    "events": 0,
                    "sessions": 0,
                    "pending_observations": 0,
                    "pending_learnings": 0,
                    "last_activity": "",
                },
            )

        def count_rows(sql: str, key: str, *, include_last: bool = False,
                       params: tuple[Any, ...] = ()) -> None:
            try:
                rows = self._conn.execute(sql, params).fetchall()
            except sqlite3.OperationalError:
                return
            for row in rows:
                item = bucket(str(row["scope_id"] or ""))
                item[key] = int(row["n"])
                if include_last:
                    stamp = str(row["last"] or "")
                    if stamp > str(item["last_activity"] or ""):
                        item["last_activity"] = stamp

        with self._lock:
            now = utc_now()
            where: list[str] = []
            params: list[Any] = []
            owner_clauses: list[str] = []
            owner_params: list[Any] = []
            if peer_id:
                where.append("f.peer_id = ?")
                params.append(str(peer_id))
                owner_clauses.append("peer_id = ?")
                owner_params.append(str(peer_id))
            if workspace_id:
                where.append("f.workspace_id = ?")
                params.append(str(workspace_id))
                owner_clauses.append("workspace_id = ?")
                owner_params.append(str(workspace_id))

            def owner_sql(*extra: str) -> str:
                clauses = [*owner_clauses, *extra]
                return " WHERE " + " AND ".join(clauses) if clauses else ""

            facts_sql = (
                "SELECT f.scope_id AS scope_id, COUNT(*) AS total, "
                "SUM(CASE WHEN "
                f"{_active_fact_sql('f')} THEN 1 ELSE 0 END) AS active, "
                "MAX(f.created_at) AS last FROM facts f"
            )
            if where:
                facts_sql += " WHERE " + " AND ".join(where)
            facts_sql += " GROUP BY f.scope_id"
            self._fill_scope_facts(
                facts_sql, (now, *params), bucket
            )
            for sql, key, include_last in (
                (
                    "SELECT scope_id, COUNT(*) AS n, MAX(created_at) AS last "
                    f"FROM events{owner_sql()} GROUP BY scope_id",
                    "events",
                    True,
                ),
                (
                    "SELECT scope_id, COUNT(*) AS n "
                    "FROM observations"
                    f"{owner_sql('status = ?')} GROUP BY scope_id",
                    "pending_observations",
                    False,
                ),
                (
                    "SELECT scope_id, COUNT(*) AS n "
                    "FROM session_learnings"
                    f"{owner_sql('status = ?')} GROUP BY scope_id",
                    "pending_learnings",
                    False,
                ),
                (
                    "SELECT scope_id, COUNT(*) AS n "
                    f"FROM session_summaries{owner_sql()} GROUP BY scope_id",
                    "sessions",
                    False,
                ),
            ):
                count_params = tuple(
                    owner_params
                    + (["candidate"] if key in {"pending_observations", "pending_learnings"} else [])
                )
                count_rows(
                    sql,
                    key,
                    include_last=include_last,
                    params=count_params,
                )
        bucket("")
        ordered = sorted(
            totals.values(),
            key=lambda item: (item["scope_id"] != "", str(item["scope_id"]).lower()),
        )
        return ordered

    def _fill_scope_facts(
        self,
        sql: str,
        params: tuple[Any, ...],
        bucket: Any,
    ) -> None:
        try:
            rows = self._conn.execute(sql, params).fetchall()
        except sqlite3.OperationalError:
            return
        for row in rows:
            item = bucket(str(row["scope_id"] or ""))
            item["facts_total"] = int(row["total"] or 0)
            item["facts_active"] = int(row["active"] or 0)
            stamp = str(row["last"] or "")
            if stamp > str(item["last_activity"] or ""):
                item["last_activity"] = stamp

    def promote_fact_scope(
        self,
        fact_id: int,
        target_scope: str,
        *,
        source: str = "operator",
        reason: str = "",
    ) -> dict[str, Any]:
        """Move one fact to another scope while preserving audit provenance."""

        now = utc_now()
        target = str(target_scope or "").strip()
        actor = redact_secrets(str(source or "operator"))[:120]
        note = redact_secrets(str(reason or ""))[:500]
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                row = self._conn.execute(
                    "SELECT id, text, peer_id, workspace_id, scope_id "
                    "FROM facts WHERE id = ?",
                    (int(fact_id),),
                ).fetchone()
                if row is None:
                    raise ValueError(f"fact {fact_id} does not exist")
                old_scope = str(row["scope_id"] or "")
                if old_scope == target:
                    self._conn.rollback()
                    return {
                        "status": "unchanged",
                        "fact_id": int(fact_id),
                        "scope_id": old_scope,
                    }
                duplicate = self._conn.execute(
                    "SELECT id FROM facts WHERE text = ? AND valid_to IS NULL "
                    "AND peer_id = ? AND workspace_id = ? AND scope_id = ? "
                    "ORDER BY id DESC LIMIT 1",
                    (
                        str(row["text"] or ""),
                        str(row["peer_id"] or "local-user"),
                        str(row["workspace_id"] or "hermes"),
                        target,
                    ),
                ).fetchone()
                if duplicate is not None:
                    existing_id = int(duplicate["id"])
                    self._conn.rollback()
                    return {
                        "status": "duplicate",
                        "fact_id": int(fact_id),
                        "existing_fact_id": existing_id,
                        "scope_id": old_scope,
                        "target_scope": target,
                    }
                self._conn.execute(
                    "UPDATE facts SET scope_id = ?, updated_at = ? WHERE id = ?",
                    (target, now, int(fact_id)),
                )
                self._conn.execute(
                    """
                    INSERT INTO fact_history (
                        fact_id, action, old_text, new_text, created_at, metadata
                    ) VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        int(fact_id),
                        "promote_scope",
                        None,
                        None,
                        now,
                        json.dumps(
                            {
                                "from_scope": old_scope,
                                "to_scope": target,
                                "source": actor,
                                "reason": note,
                            },
                            ensure_ascii=False,
                        ),
                    ),
                )
                self._conn.commit()
            except Exception:
                self._conn.rollback()
                raise
        return {
            "status": "promoted",
            "fact_id": int(fact_id),
            "from_scope": old_scope,
            "to_scope": target,
        }

    # -- background jobs ---------------------------------------------------

    def enqueue_job(
        self,
        kind: str,
        payload: dict[str, Any] | None = None,
        *,
        run_after: str | None = None,
        max_attempts: int = 3,
    ) -> int:
        now = utc_now()
        with self._lock, self._conn:
            try:
                cursor = self._conn.execute(
                    """
                    INSERT INTO jobs (kind, payload, status, attempts, max_attempts,
                                      run_after, created_at)
                    VALUES (?, ?, 'queued', 0, ?, ?, ?)
                    """,
                    (
                        str(kind),
                        json.dumps(
                            _redact_json_value(payload or {}),
                            ensure_ascii=False,
                        ),
                        max(1, int(max_attempts)),
                        str(run_after or now),
                        now,
                    ),
                )
            except sqlite3.IntegrityError:
                row = self._conn.execute(
                    "SELECT id FROM jobs WHERE kind = ? "
                    "AND status IN ('queued', 'running') ORDER BY id LIMIT 1",
                    (str(kind),),
                ).fetchone()
                if row is not None:
                    return int(row["id"])
                raise
        return int(cursor.lastrowid)

    def reclaim_stale_jobs(self, *, stale_after_seconds: float = 900.0) -> int:
        """Return expired ``running`` jobs to the queue.

        A worker that dies mid-job leaves ``status='running'`` forever.  The
        lease makes that state recoverable: either the lease expired, or the
        job predates leases (``lease_until IS NULL``) and is older than the
        grace period.
        """

        now_dt = datetime.now(timezone.utc)
        now = now_dt.isoformat(timespec="seconds")
        cutoff = (
            now_dt - timedelta(seconds=max(1.0, float(stale_after_seconds)))
        ).isoformat(timespec="seconds")
        with self._lock, self._conn:
            # Exhausted jobs become terminal failures.  Retrying them forever
            # makes a poison job permanently "running" and hides it from
            # operators; a dead-letter row is visible in job_health().
            dead = self._conn.execute(
                """
                UPDATE jobs
                   SET status = 'failed',
                       finished_at = ?,
                       lease_token = NULL,
                       lease_until = NULL,
                       error = 'dead-letter: stale lease expired after '
                               || attempts || ' attempt(s)'
                 WHERE status = 'running'
                   AND attempts >= max_attempts
                   AND (
                        (lease_until IS NOT NULL AND lease_until < ?)
                        OR (lease_until IS NULL AND started_at IS NOT NULL AND started_at < ?)
                   )
                """,
                (now, now, cutoff),
            )
            requeued = self._conn.execute(
                """
                UPDATE jobs
                   SET status = 'queued',
                       run_after = ?,
                       lease_token = NULL,
                       lease_until = NULL,
                       error = COALESCE(error, '')
                 WHERE status = 'running'
                   AND attempts < max_attempts
                   AND (
                        (lease_until IS NOT NULL AND lease_until < ?)
                        OR (lease_until IS NULL AND started_at IS NOT NULL AND started_at < ?)
                   )
                """,
                (now, now, cutoff),
            )
            return int((dead.rowcount or 0) + (requeued.rowcount or 0))

    def claim_job(
        self,
        kinds: Sequence[str] | None = None,
        *,
        lease_seconds: float = 300.0,
    ) -> dict[str, Any] | None:
        now_dt = datetime.now(timezone.utc)
        now = now_dt.isoformat(timespec="seconds")
        lease_until = (
            now_dt + timedelta(seconds=max(5.0, float(lease_seconds)))
        ).isoformat(timespec="seconds")
        token = uuid.uuid4().hex
        sql = "SELECT * FROM jobs WHERE status = 'queued' AND run_after <= ?"
        params: list[Any] = [now]
        if kinds:
            placeholders = ",".join("?" for _ in kinds)
            sql += f" AND kind IN ({placeholders})"
            params.extend(str(kind) for kind in kinds)
        sql += " ORDER BY id LIMIT 1"
        with self._lock, self._conn:
            row = self._conn.execute(sql, tuple(params)).fetchone()
            if row is None:
                return None
            cursor = self._conn.execute(
                "UPDATE jobs SET status = 'running', attempts = attempts + 1, "
                "started_at = ?, error = NULL, lease_token = ?, lease_until = ? "
                "WHERE id = ? AND status = 'queued'",
                (now, token, lease_until, int(row["id"])),
            )
            if cursor.rowcount == 0:
                return None
            claimed = self._conn.execute(
                "SELECT * FROM jobs WHERE id = ?", (int(row["id"]),)
            ).fetchone()
        item = dict(claimed)
        try:
            item["payload"] = json.loads(item.get("payload") or "{}")
        except json.JSONDecodeError:
            item["payload"] = {}
        return item

    def renew_job_lease(
        self, job_id: int, lease_token: str, *, lease_seconds: float = 300.0
    ) -> bool:
        lease_until = (
            datetime.now(timezone.utc)
            + timedelta(seconds=max(5.0, float(lease_seconds)))
        ).isoformat(timespec="seconds")
        with self._lock, self._conn:
            cursor = self._conn.execute(
                "UPDATE jobs SET lease_until = ? "
                "WHERE id = ? AND status = 'running' AND lease_token = ?",
                (lease_until, int(job_id), str(lease_token)),
            )
            return bool(cursor.rowcount)

    def complete_job(self, job_id: int, lease_token: str | None = None) -> bool:
        # Trim the payload as soon as a job is done: it is only needed while
        # the job is claimable/running, and extract_turn payloads can carry
        # turn-sized text.  Failed jobs keep their payload for retry/debugging.
        sql = (
            "UPDATE jobs SET status = 'done', finished_at = ?, error = NULL, "
            "payload = '{}', lease_token = NULL, lease_until = NULL WHERE id = ?"
        )
        params: list[Any] = [utc_now(), int(job_id)]
        if lease_token is not None:
            sql += " AND status = 'running' AND lease_token = ?"
            params.append(str(lease_token))
        with self._lock, self._conn:
            cursor = self._conn.execute(sql, tuple(params))
            return bool(cursor.rowcount)

    def fail_job(
        self,
        job_id: int,
        error: str,
        lease_token: str | None = None,
    ) -> bool:
        now = utc_now()
        with self._lock, self._conn:
            sql = "SELECT attempts, max_attempts FROM jobs WHERE id = ?"
            params: list[Any] = [int(job_id)]
            if lease_token is not None:
                sql += " AND status = 'running' AND lease_token = ?"
                params.append(str(lease_token))
            row = self._conn.execute(sql, tuple(params)).fetchone()
            if row is None:
                return False
            attempts = int(row["attempts"])
            max_attempts = int(row["max_attempts"])
            if attempts < max_attempts:
                retry_at = (
                    datetime.now(timezone.utc)
                    + timedelta(seconds=min(3600, 30 * attempts))
                ).isoformat(timespec="seconds")
                self._conn.execute(
                    "UPDATE jobs SET status = 'queued', run_after = ?, error = ?, "
                    "lease_token = NULL, lease_until = NULL WHERE id = ?",
                    (retry_at, str(error)[:2000], int(job_id)),
                )
            else:
                self._conn.execute(
                    "UPDATE jobs SET status = 'failed', finished_at = ?, error = ?, "
                    "lease_token = NULL, lease_until = NULL WHERE id = ?",
                    (now, str(error)[:2000], int(job_id)),
                )
            return True

    def job_health(self, *, stale_after_seconds: float = 900.0) -> dict[str, Any]:
        now_dt = datetime.now(timezone.utc)
        with self._lock:
            counts = {
                str(row["status"]): int(row["n"])
                for row in self._conn.execute(
                    "SELECT status, COUNT(*) AS n FROM jobs GROUP BY status"
                ).fetchall()
            }
            for status in ("queued", "running", "done", "failed"):
                counts.setdefault(status, 0)
            stale = self._conn.execute(
                "SELECT COUNT(*) FROM jobs WHERE status = 'running' AND "
                "(lease_until IS NOT NULL AND lease_until < ?)",
                (now_dt.isoformat(timespec="seconds"),),
            ).fetchone()[0]
            oldest = self._conn.execute(
                "SELECT MIN(run_after) FROM jobs WHERE status = 'queued'"
            ).fetchone()[0]
            evolve_rows = self._conn.execute(
                "SELECT status, COUNT(*) AS n FROM jobs "
                "WHERE kind = 'evolve_fact' GROUP BY status"
            ).fetchall()
        evolve_fact = {
            "queued": 0,
            "running": 0,
            "done": 0,
            "failed": 0,
        }
        for row in evolve_rows:
            evolve_fact[str(row["status"])] = int(row["n"] or 0)
        oldest_age = 0
        if oldest:
            try:
                oldest_dt = datetime.fromisoformat(str(oldest))
                oldest_age = max(0, int((now_dt - oldest_dt).total_seconds()))
            except ValueError:
                oldest_age = 0
        return {
            **counts,
            "stale_running": int(stale or 0),
            "oldest_queued_age_seconds": oldest_age,
            "evolve_fact": evolve_fact,
        }

    def evolution_health(self) -> dict[str, Any]:
        """Read-only counter snapshot for the background evolution pipeline.

        Exposes ``evolve_fact`` jobs by status, active evolution links grouped by
        relation, the number of distinct facts with evolution history, and the
        latest evolution activity timestamp.  No schema or data is modified.
        """

        jobs = {"queued": 0, "running": 0, "done": 0, "failed": 0}
        links_by_relation = {
            str(relation): 0 for relation in EVOLUTION_LINK_RELATIONS
        }
        facts_with_history = 0
        latest_history_at: str | None = None
        latest_job_finished_at: str | None = None
        with self._lock:
            if self._table_exists("jobs"):
                for row in self._conn.execute(
                    "SELECT status, COUNT(*) AS n FROM jobs "
                    "WHERE kind = 'evolve_fact' GROUP BY status"
                ).fetchall():
                    status = str(row["status"] or "")
                    if status:
                        jobs[status] = int(row["n"] or 0)
                finished = self._conn.execute(
                    "SELECT MAX(finished_at) AS latest FROM jobs "
                    "WHERE kind = 'evolve_fact' AND status = 'done'"
                ).fetchone()
                if finished is not None and finished["latest"]:
                    latest_job_finished_at = str(finished["latest"])
            if self._table_exists("fact_links"):
                for row in self._conn.execute(
                    "SELECT relation, COUNT(*) AS n FROM fact_links "
                    "WHERE origin = 'evolution' AND valid_to IS NULL "
                    "GROUP BY relation"
                ).fetchall():
                    relation = str(row["relation"] or "")
                    if relation:
                        links_by_relation[relation] = int(row["n"] or 0)
            if self._table_exists("fact_history"):
                row = self._conn.execute(
                    "SELECT COUNT(DISTINCT fact_id) AS facts, "
                    "MAX(created_at) AS latest FROM fact_history "
                    "WHERE action = 'evolve'"
                ).fetchone()
                if row is not None:
                    facts_with_history = int(row["facts"] or 0)
                    if row["latest"]:
                        latest_history_at = str(row["latest"])
        latest_candidates = [
            value
            for value in (latest_history_at, latest_job_finished_at)
            if value
        ]
        return {
            "jobs": jobs,
            "links_by_relation": links_by_relation,
            "facts_with_history": facts_with_history,
            "latest_at": max(latest_candidates) if latest_candidates else None,
            "latest_history_at": latest_history_at,
            "latest_job_finished_at": latest_job_finished_at,
        }

    @staticmethod
    def _job_prune_cutoff(older_than_days: int) -> str:
        days = max(0, int(older_than_days))
        if days <= 0:
            return ""
        return (
            datetime.now(timezone.utc) - timedelta(days=days)
        ).isoformat(timespec="seconds")

    def _job_prune_predicate(
        self, *, older_than_days: int, keep: int
    ) -> tuple[str, list[Any], str]:
        keep = max(0, int(keep))
        cutoff = self._job_prune_cutoff(older_than_days)
        protected = (
            "SELECT id FROM jobs WHERE status IN ('done', 'failed') "
            "ORDER BY COALESCE(finished_at, created_at) DESC, id DESC LIMIT ?"
        )
        where = (
            "status IN ('done', 'failed') "
            f"AND id NOT IN ({protected})"
        )
        params: list[Any] = [keep]
        if cutoff:
            where += " AND COALESCE(finished_at, created_at) < ?"
            params.append(cutoff)
        return where, params, cutoff

    def job_retention_preview(
        self, *, older_than_days: int = 30, keep: int = 1000
    ) -> dict[str, Any]:
        """Read-only preview of finished job rows eligible for pruning."""

        where, params, cutoff = self._job_prune_predicate(
            older_than_days=older_than_days, keep=keep
        )
        with self._lock:
            row = self._conn.execute(
                "SELECT COUNT(*) AS n, COALESCE(SUM(LENGTH(payload)), 0) AS bytes "
                f"FROM jobs WHERE {where}",
                tuple(params),
            ).fetchone()
            terminal = int(
                self._conn.execute(
                    "SELECT COUNT(*) AS n FROM jobs "
                    "WHERE status IN ('done', 'failed')"
                ).fetchone()["n"]
            )
        return {
            "eligible": int(row["n"] or 0) if row is not None else 0,
            "eligible_bytes": int(row["bytes"] or 0) if row is not None else 0,
            "terminal_rows": terminal,
            "keep": max(0, int(keep)),
            "older_than_days": max(0, int(older_than_days)),
            "cutoff": cutoff,
        }

    def prune_jobs(
        self,
        *,
        older_than_days: int = 30,
        keep: int = 1000,
        dry_run: bool = True,
    ) -> dict[str, Any]:
        """Delete old terminal job rows, preserving the newest ``keep``.

        Destructive; callers must opt in explicitly (CLI ``maintain --yes``).
        """

        preview = self.job_retention_preview(
            older_than_days=older_than_days, keep=keep
        )
        preview["dry_run"] = bool(dry_run)
        preview["deleted"] = 0
        if dry_run or not preview["eligible"]:
            return preview
        where, params, _cutoff = self._job_prune_predicate(
            older_than_days=older_than_days, keep=keep
        )
        with self._lock, self._conn:
            cursor = self._conn.execute(
                f"DELETE FROM jobs WHERE {where}", tuple(params)
            )
        preview["deleted"] = max(0, int(cursor.rowcount or 0))
        return preview

    def dangling_provenance_preview(self) -> dict[str, int]:
        """Count provenance references pointing at rows that no longer exist."""

        with self._lock:
            facts = int(
                self._conn.execute(
                    "SELECT COUNT(*) AS n FROM facts f "
                    "WHERE f.source_event_id IS NOT NULL AND NOT EXISTS ("
                    "SELECT 1 FROM events e WHERE e.id = f.source_event_id)"
                ).fetchone()["n"]
            )
            observations = int(
                self._conn.execute(
                    "SELECT COUNT(*) AS n FROM observations o "
                    "WHERE o.resolved_fact_id IS NOT NULL AND NOT EXISTS ("
                    "SELECT 1 FROM facts f WHERE f.id = o.resolved_fact_id)"
                ).fetchone()["n"]
            )
            observation_events = int(
                self._conn.execute(
                    "SELECT COUNT(*) AS n FROM observations o "
                    "WHERE o.event_id IS NOT NULL AND NOT EXISTS ("
                    "SELECT 1 FROM events e WHERE e.id = o.event_id)"
                ).fetchone()["n"]
            )
        return {
            "facts_source_events": facts,
            "observations_resolved_facts": observations,
            "observations_events": observation_events,
        }

    def cleanup_dangling_provenance(
        self, *, dry_run: bool = True
    ) -> dict[str, Any]:
        """Null provenance references whose target row was purged.

        Keeps ``inspect``/lineage/history coherent without deleting facts or
        observations.  Destructive; callers must opt in explicitly.
        """

        preview = self.dangling_provenance_preview()
        report: dict[str, Any] = {
            "dry_run": bool(dry_run),
            **preview,
            "facts_cleared": 0,
            "observations_cleared": 0,
            "observations_events_cleared": 0,
        }
        if dry_run:
            return report
        with self._lock, self._conn:
            cursor = self._conn.execute(
                "UPDATE facts SET source_event_id = NULL, updated_at = ? "
                "WHERE source_event_id IS NOT NULL AND NOT EXISTS ("
                "SELECT 1 FROM events e WHERE e.id = facts.source_event_id)",
                (utc_now(),),
            )
            report["facts_cleared"] = max(0, int(cursor.rowcount or 0))
            cursor = self._conn.execute(
                "UPDATE observations SET resolved_fact_id = NULL, updated_at = ? "
                "WHERE resolved_fact_id IS NOT NULL AND NOT EXISTS ("
                "SELECT 1 FROM facts f WHERE f.id = observations.resolved_fact_id)",
                (utc_now(),),
            )
            report["observations_cleared"] = max(0, int(cursor.rowcount or 0))
            cursor = self._conn.execute(
                "UPDATE observations SET event_id = NULL, updated_at = ? "
                "WHERE event_id IS NOT NULL AND NOT EXISTS ("
                "SELECT 1 FROM events e WHERE e.id = observations.event_id)",
                (utc_now(),),
            )
            report["observations_events_cleared"] = max(
                0, int(cursor.rowcount or 0)
            )
        return report

    def get_job(self, job_id: int) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM jobs WHERE id = ?", (int(job_id),)
            ).fetchone()
        return dict(row) if row is not None else None

    # -- observations (pre-conclusion extraction) --------------------------

    def add_observation(
        self,
        session_id: str,
        text: Any,
        *,
        event_id: int | None = None,
        peer_id: str = "local-user",
        type: str = "general",
        confidence: Any = 0.7,
        trust: Any = 0.7,
        evidence: str = "",
        model: str = "",
        prompt_version: str = "",
        workspace_id: str = "hermes",
        scope_id: str = "",
        conflicts_with: int | None = None,
        conflict_reason: str = "",
        quarantine_reason: str = "",
        valid_to: Any = "",
    ) -> dict[str, Any]:
        clean = redact_for_storage(text, field="observation text")
        if not clean:
            raise ValueError("observation text is empty")
        quarantine = redact_secrets(str(quarantine_reason or ""))[:500]
        if not quarantine:
            verdict = _guard_verdict(clean, DEFAULT_TRUST_TIER)
            if verdict is not None:
                quarantine = verdict.reason
        valid_to_time = ""
        if str(valid_to or "").strip():
            valid_to_time = normalize_temporal_time(valid_to)
        now = utc_now()
        with self._lock, self._conn:
            cursor = self._conn.execute(
                """
                INSERT INTO observations (
                    session_id, event_id, peer_id, workspace_id, scope_id, text,
                    type, confidence, trust, evidence, status, model, prompt_version,
                    resolved_fact_id, conflicts_with, conflict_reason,
                    quarantine_reason, valid_to, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'candidate', ?, ?, NULL,
                          ?, ?, ?, ?, ?, ?)
                """,
                (
                    str(session_id or ""),
                    int(event_id) if event_id is not None else None,
                    str(peer_id or "local-user"),
                    str(workspace_id or "hermes"),
                    str(scope_id or ""),
                    clean,
                    str(type or "general"),
                    _clamp(confidence, 0.0, 1.0, 0.7),
                    _clamp(trust, 0.0, 1.0, 0.7),
                    redact_secrets(normalize_text(evidence)),
                    str(model or ""),
                    str(prompt_version or ""),
                    int(conflicts_with) if conflicts_with is not None else None,
                    redact_secrets(str(conflict_reason or ""))[:500],
                    quarantine or None,
                    valid_to_time or None,
                    now,
                    now,
                ),
            )
        return {
            "id": int(cursor.lastrowid),
            "status": "candidate",
            "session_id": str(session_id or ""),
            "event_id": int(event_id) if event_id is not None else None,
            "peer_id": str(peer_id or "local-user"),
            "workspace_id": str(workspace_id or "hermes"),
            "scope_id": str(scope_id or ""),
            "text": clean,
            "type": str(type or "general"),
            "confidence": _clamp(confidence, 0.0, 1.0, 0.7),
            "trust": _clamp(trust, 0.0, 1.0, 0.7),
            "evidence": normalize_text(evidence),
            "conflicts_with": int(conflicts_with) if conflicts_with is not None else None,
            "conflict_reason": redact_secrets(str(conflict_reason or ""))[:500],
            "quarantine_reason": quarantine,
            "valid_to": valid_to_time or None,
        }

    def get_observation(
        self,
        observation_id: int,
        *,
        peer_id: str = "",
        workspace_id: str = "",
        scope_id: str = "",
        scope_ids: Sequence[str] | None = None,
        all_scopes: bool = False,
    ) -> dict[str, Any] | None:
        sql = "SELECT * FROM observations WHERE id = ?"
        params: list[Any] = [int(observation_id)]
        if peer_id:
            sql += " AND peer_id = ?"
            params.append(str(peer_id))
        if workspace_id:
            sql += " AND workspace_id = ?"
            params.append(str(workspace_id))
        scope_sql, scope_params = _scope_predicate(
            "scope_id", scope_id=scope_id, scope_ids=scope_ids, all_scopes=all_scopes
        )
        sql += scope_sql
        params.extend(scope_params)
        with self._lock:
            row = self._conn.execute(sql, tuple(params)).fetchone()
        return dict(row) if row is not None else None

    def list_observations(
        self,
        *,
        status: str = "",
        limit: int = 50,
        peer_id: str = "",
        workspace_id: str = "",
        scope_id: str = "",
        scope_ids: Sequence[str] | None = None,
        all_scopes: bool = False,
        before_id: int | None = None,
    ) -> list[dict[str, Any]]:
        limit = max(1, min(int(limit), MAX_LIST_LIMIT))
        sql = "SELECT * FROM observations WHERE 1=1"
        params: list[Any] = []
        if status:
            sql += " AND status = ?"
            params.append(str(status))
        if before_id is not None:
            sql += " AND id < ?"
            params.append(int(before_id))
        if peer_id:
            sql += " AND peer_id = ?"
            params.append(str(peer_id))
        if workspace_id:
            sql += " AND workspace_id = ?"
            params.append(str(workspace_id))
        scope_sql, scope_params = _scope_predicate(
            "scope_id", scope_id=scope_id, scope_ids=scope_ids, all_scopes=all_scopes
        )
        sql += scope_sql
        params.extend(scope_params)
        sql += " ORDER BY id DESC LIMIT ?"
        params.append(limit)
        with self._lock:
            rows = self._conn.execute(sql, tuple(params)).fetchall()
        return [dict(row) for row in rows]

    def count_observations(
        self,
        *,
        status: str = "",
        peer_id: str = "",
        workspace_id: str = "",
        scope_id: str = "",
        scope_ids: Sequence[str] | None = None,
        all_scopes: bool = False,
    ) -> int:
        """Count observations with the same filters as ``list_observations``."""

        sql = "SELECT COUNT(*) AS n FROM observations WHERE 1=1"
        params: list[Any] = []
        if status:
            sql += " AND status = ?"
            params.append(str(status))
        if peer_id:
            sql += " AND peer_id = ?"
            params.append(str(peer_id))
        if workspace_id:
            sql += " AND workspace_id = ?"
            params.append(str(workspace_id))
        scope_sql, scope_params = _scope_predicate(
            "scope_id", scope_id=scope_id, scope_ids=scope_ids, all_scopes=all_scopes
        )
        sql += scope_sql
        params.extend(scope_params)
        with self._lock:
            row = self._conn.execute(sql, tuple(params)).fetchone()
        return int(row["n"]) if row is not None else 0

    def list_conflicting_observations(
        self, *, status: str = "candidate"
    ) -> list[dict[str, Any]]:
        """Return every observation carrying a conflict annotation."""

        sql = (
            "SELECT * FROM observations WHERE conflicts_with IS NOT NULL "
            "AND status = ? ORDER BY id"
        )
        with self._lock:
            rows = self._conn.execute(sql, (str(status or "candidate"),)).fetchall()
        return [dict(row) for row in rows]

    def candidate_observation_exists(
        self,
        text: str,
        *,
        conflicts_with: int,
        workspace_id: str = "",
        scope_id: str = "",
    ) -> bool:
        sql = (
            "SELECT 1 FROM observations WHERE status = 'candidate' "
            "AND conflicts_with = ? AND text = ?"
        )
        params: list[Any] = [int(conflicts_with), str(text or "")]
        if workspace_id:
            sql += " AND workspace_id = ?"
            params.append(str(workspace_id))
        sql += " AND scope_id = ?"
        params.append(str(scope_id or ""))
        with self._lock:
            row = self._conn.execute(sql + " LIMIT 1", tuple(params)).fetchone()
        return row is not None

    def annotate_observation_quarantine(
        self, observation_id: int, reason: str
    ) -> dict[str, Any]:
        with self._lock, self._conn:
            self._conn.execute(
                "UPDATE observations SET quarantine_reason = ?, updated_at = ? "
                "WHERE id = ?",
                (
                    redact_secrets(str(reason or ""))[:500] or None,
                    utc_now(),
                    int(observation_id),
                ),
            )
        return {
            "status": "quarantined",
            "id": int(observation_id),
            "quarantine_reason": redact_secrets(str(reason or ""))[:500],
        }

    def resolve_observation(
        self,
        observation_id: int,
        status: str,
        *,
        resolved_fact_id: int | None = None,
        resolved_by: str = "",
        resolution_reason: str = "",
    ) -> dict[str, Any]:
        allowed = {"candidate", "accepted", "rejected", "resolved"}
        status = status if status in allowed else "candidate"
        now = utc_now()
        with self._lock, self._conn:
            observation = self._conn.execute(
                "SELECT status, conflicts_with FROM observations WHERE id = ?",
                (int(observation_id),),
            ).fetchone()
            terminal = {"accepted", "rejected", "resolved"}
            if (
                observation is not None
                and str(observation["status"] or "") in terminal
                and status in terminal
            ):
                # One resolution row per approval: a stale UI row or repeated
                # resolve must not write a second audit row for the same
                # observation.
                return {
                    "status": str(observation["status"] or status),
                    "id": int(observation_id),
                    "resolved_at": None,
                    "resolved_by": str(resolved_by or "") or None,
                    "resolution_reason": str(resolution_reason or "") or None,
                    "idempotent": True,
                }
            self._conn.execute(
                "UPDATE observations SET status = ?, resolved_fact_id = ?, "
                "resolved_at = ?, resolved_by = ?, resolution_reason = ?, "
                "updated_at = ? WHERE id = ?",
                (
                    status,
                    int(resolved_fact_id) if resolved_fact_id is not None else None,
                    now if status in {"accepted", "rejected", "resolved"} else None,
                    str(resolved_by or "")[:120] or None,
                    str(resolution_reason or "")[:500] or None,
                    now,
                    int(observation_id),
                ),
            )
            conflict_id = (
                observation["conflicts_with"] if observation is not None else None
            )
            if conflict_id is not None and status in {"accepted", "rejected", "resolved"}:
                # A rejection has no winning fact: keep fact_id NULL and record
                # the rejected target in conflicting_fact_id.  Falling back to
                # the target for fact_id (the historical behavior) wrote a
                # self-pair that made the audit row meaningless.
                if status == "rejected":
                    resolution_fact_id: int | None = None
                else:
                    resolution_fact_id = int(
                        resolved_fact_id
                        if resolved_fact_id is not None
                        else conflict_id
                    )
                self._conn.execute(
                    """
                    INSERT INTO conflict_resolutions (
                        fact_id, conflicting_fact_id, resolution, reason,
                        resolved_by, resolved_at, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        resolution_fact_id,
                        int(conflict_id),
                        status,
                        str(resolution_reason or "")[:1000],
                        str(resolved_by or "local-user")[:120],
                        now,
                        now,
                    ),
                )
        return {
            "status": status,
            "id": int(observation_id),
            "resolved_at": now if status in {"accepted", "rejected", "resolved"} else None,
            "resolved_by": str(resolved_by or "") or None,
            "resolution_reason": str(resolution_reason or "") or None,
        }

    def merge_pending_observation(
        self,
        observation_id: int,
        merged_text: Any,
        actor: str = "cli-review",
        *,
        dry_run: bool = False,
        evolution_config: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Merge one pending observation into a new fact and retire its target.

        ``merged_text`` is supplied by the caller and is never generated or
        rewritten.  Dry-run validates and returns the proposed fact and writes
        without touching the database.  Apply performs the fact insert, target
        supersede, link repoint, observation resolution, and exactly one
        ``conflict_resolutions`` row in a single transaction; any error rolls
        the whole merge back.
        """

        numeric_observation_id = int(observation_id)
        raw_text = str(merged_text or "")
        if not raw_text.strip():
            return {
                "ok": False,
                "status": "rejected",
                "dry_run": bool(dry_run),
                "applied": False,
                "observation_id": numeric_observation_id,
                "reason": "merged text is empty",
            }
        try:
            clean = redact_for_storage(raw_text, field="fact text")
        except ValueError as exc:
            return {
                "ok": False,
                "status": "rejected",
                "dry_run": bool(dry_run),
                "applied": False,
                "observation_id": numeric_observation_id,
                "reason": str(exc),
            }
        if not clean:
            return {
                "ok": False,
                "status": "rejected",
                "dry_run": bool(dry_run),
                "applied": False,
                "observation_id": numeric_observation_id,
                "reason": "merged text is empty",
            }
        collapsed = " ".join(
            normalize_unicode_text(raw_text).replace("\x00", "").split()
        )
        if len(collapsed) > MAX_FACT_CHARS:
            return {
                "ok": False,
                "status": "rejected",
                "dry_run": bool(dry_run),
                "applied": False,
                "observation_id": numeric_observation_id,
                "reason": (
                    "merged text exceeds maximum fact length "
                    f"({MAX_FACT_CHARS} characters)"
                ),
            }

        observation = self.get_observation(numeric_observation_id)
        if observation is None:
            return {
                "ok": False,
                "status": "not_found",
                "dry_run": bool(dry_run),
                "applied": False,
                "observation_id": numeric_observation_id,
                "reason": "observation not found",
            }
        if str(observation.get("status") or "") != "candidate":
            return {
                "ok": False,
                "status": "skipped",
                "dry_run": bool(dry_run),
                "applied": False,
                "observation_id": numeric_observation_id,
                "reason": f"observation status is {observation.get('status')}",
            }
        target_raw = observation.get("conflicts_with")
        if target_raw in (None, "", 0, "0"):
            return {
                "ok": False,
                "status": "rejected",
                "dry_run": bool(dry_run),
                "applied": False,
                "observation_id": numeric_observation_id,
                "reason": "observation has no active conflict target to merge",
            }
        target_id = int(target_raw)
        obs_peer = str(observation.get("peer_id") or "local-user")
        obs_workspace = str(observation.get("workspace_id") or "hermes")
        obs_scope = str(observation.get("scope_id") or "")
        actor_name = str(actor or "cli-review")[:120] or "cli-review"
        now = utc_now()
        target = self.get_fact_any_state(target_id)
        if target is None or not fact_is_active(target, now=now):
            return {
                "ok": False,
                "status": "rejected",
                "dry_run": bool(dry_run),
                "applied": False,
                "observation_id": numeric_observation_id,
                "target_fact_id": target_id,
                "reason": "conflict target is missing or retired",
            }
        active_target = self.get_fact(
            target_id,
            workspace_id=obs_workspace,
            scope_ids=[obs_scope],
            now=now,
        )
        if (
            active_target is None
            or str(active_target.get("peer_id") or "local-user") != obs_peer
        ):
            return {
                "ok": False,
                "status": "rejected",
                "dry_run": bool(dry_run),
                "applied": False,
                "observation_id": numeric_observation_id,
                "target_fact_id": target_id,
                "reason": "conflict target is not active in the observation scope",
            }
        target = active_target
        category = str(target.get("category") or "general")
        source_event_id = (
            observation.get("event_id")
            if observation.get("event_id") is not None
            else target.get("source_event_id")
        )
        source_session_id = str(
            observation.get("session_id")
            or target.get("source_session_id")
            or ""
        )
        proposal: dict[str, Any] = {
            "text": clean,
            "category": category,
            "peer_id": obs_peer,
            "workspace_id": obs_workspace,
            "scope_id": obs_scope,
            "keywords": " ".join(
                dict.fromkeys(derive_keywords(clean, category))
            ),
            "importance": _clamp(target.get("importance"), 0.0, 1.0, 0.6),
            "confidence": _clamp(target.get("confidence"), 0.0, 1.0, 0.7),
            "trust": _clamp(target.get("trust"), 0.0, 1.0, 0.7),
            "source": "review-merge",
            "source_event_id": (
                int(source_event_id) if source_event_id is not None else None
            ),
            "source_session_id": source_session_id,
            "trust_tier": "human_direct",
            "pinned": bool(target.get("pinned")),
            "valid_to": observation.get("valid_to") or target.get("valid_to"),
            "supersedes_id": target_id,
        }
        merge_reason = "merged in review"

        def build_writes(new_fact_id: int | None) -> list[dict[str, Any]]:
            return [
                {
                    "table": "facts",
                    "action": "insert",
                    "fact_id": new_fact_id,
                    "text": clean,
                    "supersedes_id": target_id,
                    "source_event_id": proposal["source_event_id"],
                },
                {
                    "table": "facts",
                    "action": "supersede",
                    "fact_id": target_id,
                    "superseded_by": new_fact_id,
                    "reason": merge_reason,
                },
                {
                    "table": "fact_links",
                    "action": "repoint",
                    "from_fact_id": target_id,
                    "to_fact_id": new_fact_id,
                },
                {
                    "table": "fact_history",
                    "action": "insert",
                    "fact_id": new_fact_id,
                    "action_name": "supersede",
                },
                {
                    "table": "observations",
                    "action": "resolve",
                    "observation_id": numeric_observation_id,
                    "status": "accepted",
                    "resolved_fact_id": new_fact_id,
                    "resolved_by": actor_name,
                },
                {
                    "table": "conflict_resolutions",
                    "action": "insert",
                    "fact_id": new_fact_id,
                    "conflicting_fact_id": target_id,
                    "resolution": "accepted",
                    "reason": merge_reason,
                    "resolved_by": actor_name,
                },
            ]

        if dry_run:
            return {
                "ok": True,
                "status": "dry_run",
                "dry_run": True,
                "applied": False,
                "actor": actor_name,
                "observation_id": numeric_observation_id,
                "target_fact_id": target_id,
                "merged_fact": proposal,
                "writes": build_writes(None),
                "resolution_row": {
                    "fact_id": None,
                    "conflicting_fact_id": target_id,
                    "resolution": "accepted",
                    "reason": merge_reason,
                    "resolved_by": actor_name,
                },
            }
        if getattr(self, "_read_only", False):
            raise ValueError("merge requires a writable store")

        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                obs_row = self._conn.execute(
                    "SELECT * FROM observations WHERE id = ?",
                    (numeric_observation_id,),
                ).fetchone()
                if obs_row is None or str(obs_row["status"] or "") != "candidate":
                    raise ValueError("observation changed before merge")
                target_row = self._conn.execute(
                    "SELECT * FROM facts WHERE id = ?", (target_id,)
                ).fetchone()
                if target_row is None or not fact_is_active(
                    dict(target_row), now=now
                ):
                    raise ValueError("conflict target changed before merge")
                if (
                    str(target_row["peer_id"] or "local-user") != obs_peer
                    or str(target_row["workspace_id"] or "hermes")
                    != obs_workspace
                    or str(target_row["scope_id"] or "") != obs_scope
                ):
                    raise ValueError(
                        "conflict target moved out of the observation scope"
                    )
                cursor = self._conn.execute(
                    """
                    INSERT INTO facts (
                        category, peer_id, workspace_id, scope_id, text, keywords,
                        importance, confidence, trust, valid_from, valid_to,
                        source_event_id, source, created_at, updated_at,
                        occurred_at, learned_at,
                        trust_tier, pinned, quarantine_reason, source_session_id,
                        recorded_at, superseded_at, supersede_reason
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        category,
                        obs_peer,
                        obs_workspace,
                        obs_scope,
                        clean,
                        proposal["keywords"],
                        proposal["importance"],
                        proposal["confidence"],
                        proposal["trust"],
                        now,
                        proposal["valid_to"] or None,
                        proposal["source_event_id"],
                        proposal["source"],
                        now,
                        now,
                        str(target_row["occurred_at"] or now),
                        str(target_row["learned_at"] or now),
                        proposal["trust_tier"],
                        int(bool(proposal["pinned"])),
                        None,
                        source_session_id,
                        now,
                        None,
                        merge_reason,
                    ),
                )
                new_id = int(cursor.lastrowid)
                outcome_row = self._conn.execute(
                    "SELECT outcome_status, evidence_exit_code, "
                    "evidence_summary, verified_by FROM fact_outcomes "
                    "WHERE fact_id = ?",
                    (target_id,),
                ).fetchone()
                if outcome_row is not None:
                    self._upsert_fact_outcome_locked(
                        new_id,
                        outcome_status=str(outcome_row["outcome_status"] or ""),
                        evidence_exit_code=outcome_row["evidence_exit_code"],
                        evidence_summary=str(
                            outcome_row["evidence_summary"] or ""
                        ),
                        verified_by=str(outcome_row["verified_by"] or ""),
                        now=now,
                    )
                retired = self._conn.execute(
                    "UPDATE facts SET valid_to = ?, superseded_by = ?, "
                    "supersede_reason = ?, superseded_at = ?, updated_at = ? "
                    "WHERE id = ? AND (valid_to IS NULL OR valid_to > ?)",
                    (
                        now,
                        new_id,
                        merge_reason,
                        now,
                        now,
                        target_id,
                        now,
                    ),
                )
                if int(retired.rowcount or 0) != 1:
                    raise ValueError("conflict target was superseded concurrently")
                self._repoint_links_locked(
                    target_id,
                    new_id,
                    retire_at=now,
                    now=now,
                )
                self._conn.execute(
                    """
                    INSERT INTO fact_history (
                        fact_id, action, old_text, new_text, created_at, metadata
                    ) VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        new_id,
                        "supersede",
                        str(target_row["text"] or ""),
                        clean,
                        now,
                        json.dumps(
                            {
                                "source": proposal["source"],
                                "supersedes_id": target_id,
                                "reason": merge_reason,
                                "trust_tier": proposal["trust_tier"],
                                "pinned": bool(proposal["pinned"]),
                                "source_session_id": source_session_id,
                                "merge": True,
                                "observation_id": numeric_observation_id,
                            },
                            ensure_ascii=False,
                        ),
                    ),
                )
                resolved = self._conn.execute(
                    "UPDATE observations SET status = 'accepted', "
                    "resolved_fact_id = ?, resolved_at = ?, resolved_by = ?, "
                    "resolution_reason = ?, updated_at = ? "
                    "WHERE id = ? AND status = 'candidate'",
                    (
                        new_id,
                        now,
                        actor_name,
                        merge_reason,
                        now,
                        numeric_observation_id,
                    ),
                )
                if int(resolved.rowcount or 0) != 1:
                    raise ValueError("observation was resolved concurrently")
                self._conn.execute(
                    """
                    INSERT INTO conflict_resolutions (
                        fact_id, conflicting_fact_id, resolution, reason,
                        resolved_by, resolved_at, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        new_id,
                        target_id,
                        "accepted",
                        merge_reason,
                        actor_name,
                        now,
                        now,
                    ),
                )
                self._conn.commit()
            except ValueError:
                self._conn.rollback()
                raise
            except Exception:
                self._conn.rollback()
                raise
        evolution_queued = enqueue_fact_evolution(
            self,
            new_id,
            config=evolution_config if evolution_config is not None else {},
            session_id=source_session_id,
            scope_id=obs_scope,
        )
        return {
            "ok": True,
            "status": "merged",
            "dry_run": False,
            "applied": True,
            "actor": actor_name,
            "observation_id": numeric_observation_id,
            "target_fact_id": target_id,
            "fact_id": new_id,
            "evolution_queued": evolution_queued,
            "merged_fact": {**proposal, "fact_id": new_id},
            "writes": build_writes(new_id),
            "resolution_row": {
                "fact_id": new_id,
                "conflicting_fact_id": target_id,
                "resolution": "accepted",
                "reason": merge_reason,
                "resolved_by": actor_name,
            },
        }

    def annotate_observation_conflict(
        self,
        observation_id: int,
        conflicts_with: int | None,
        *,
        reason: str = "",
    ) -> dict[str, Any]:
        """Attach (or clear) a pending conflict annotation."""

        with self._lock, self._conn:
            self._conn.execute(
                "UPDATE observations SET conflicts_with = ?, conflict_reason = ?, "
                "updated_at = ? WHERE id = ?",
                (
                    int(conflicts_with) if conflicts_with is not None else None,
                    redact_secrets(str(reason or ""))[:500],
                    utc_now(),
                    int(observation_id),
                ),
            )
        return {
            "status": "annotated",
            "id": int(observation_id),
            "conflicts_with": int(conflicts_with) if conflicts_with is not None else None,
        }

    def revalidate_observation_conflicts(
        self,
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
        """Classify pending observations (read-only by default).

        ``apply=True`` clears stale conflict annotations only; duplicate
        observations are never approved, rejected, or resolved by this path.
        """

        try:
            from .extraction import revalidate_observation_conflicts
        except ImportError:  # direct import from the plugin directory
            from core.extraction import revalidate_observation_conflicts
        return revalidate_observation_conflicts(
            self,
            apply=apply,
            include_unannotated=include_unannotated,
            peer_id=peer_id,
            workspace_id=workspace_id,
            scope_id=scope_id,
            scope_ids=scope_ids,
            all_scopes=all_scopes,
            max_candidates=max_candidates,
        )

    def resolve_duplicate_observation(
        self,
        observation_id: int,
        duplicate_fact_id: int | None = None,
        *,
        actor: str = "cli-maintain",
        reason: str = "",
    ) -> dict[str, Any]:
        """Resolve one pending exact-duplicate observation without touching facts.

        The write is conservative: the observation must still be a candidate
        and its normalized text must still exactly match an active fact in the
        observation's own peer/workspace/scope boundary. Only the observations
        row changes: status becomes ``resolved`` and the existing active fact
        is referenced through ``resolved_fact_id`` with actor/reason audit
        fields. Facts, links, history, and conflict-resolution rows are never
        modified.
        """

        numeric_id = int(observation_id)
        actor_name = (
            " ".join(redact_secrets(str(actor or "cli-maintain")).split())[:120]
            or "cli-maintain"
        )
        now = utc_now()
        result: dict[str, Any] = {}
        with self._lock:
            # Serialize target revalidation and the observation update so a
            # concurrent writer cannot retire the matched fact in between.
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                row = self._conn.execute(
                    "SELECT * FROM observations WHERE id = ?",
                    (numeric_id,),
                ).fetchone()
                if row is None:
                    result = {
                        "status": "not_found",
                        "resolved": False,
                        "id": numeric_id,
                        "observation_id": numeric_id,
                        "reason": "observation not found",
                    }
                else:
                    observation = dict(row)
                    if str(observation.get("status") or "") != "candidate":
                        result = {
                            "status": "skipped",
                            "resolved": False,
                            "id": numeric_id,
                            "observation_id": numeric_id,
                            "reason": (
                                f"status is {observation.get('status')}"
                            ),
                        }
                    else:
                        match_ids = self.find_exact_active_facts(
                            observation.get("text") or "",
                            peer_id=str(
                                observation.get("peer_id") or "local-user"
                            ),
                            workspace_id=str(
                                observation.get("workspace_id") or "hermes"
                            ),
                            scope_id=str(observation.get("scope_id") or ""),
                            now=now,
                        )
                        if not match_ids:
                            result = {
                                "status": "skipped",
                                "resolved": False,
                                "id": numeric_id,
                                "observation_id": numeric_id,
                                "reason": (
                                    "no active fact exactly matches "
                                    "observation text"
                                ),
                            }
                        else:
                            target_id = (
                                int(duplicate_fact_id)
                                if duplicate_fact_id is not None
                                and int(duplicate_fact_id) in match_ids
                                else int(match_ids[0])
                            )
                            reason_text = " ".join(
                                redact_secrets(str(reason or "")).split()
                            )
                            target_reason = (
                                f"exact duplicate of active fact #{target_id}"
                            )
                            if not reason_text:
                                resolution_reason = target_reason
                            else:
                                replaced = re.sub(
                                    r"exact duplicate of active fact #\d+",
                                    target_reason,
                                    reason_text,
                                )
                                if replaced != reason_text:
                                    resolution_reason = replaced[:500]
                                else:
                                    resolution_reason = (
                                        f"{reason_text[:300]} ({target_reason})"
                                    )[:500]
                            raw_conflict = observation.get("conflicts_with")
                            had_conflict = raw_conflict not in (
                                None,
                                "",
                                0,
                                "0",
                            )
                            cursor = self._conn.execute(
                                "UPDATE observations SET status = 'resolved', "
                                "resolved_fact_id = ?, resolved_at = ?, "
                                "resolved_by = ?, resolution_reason = ?, "
                                "conflicts_with = NULL, conflict_reason = NULL, "
                                "updated_at = ? "
                                "WHERE id = ? AND status = 'candidate'",
                                (
                                    target_id,
                                    now,
                                    actor_name,
                                    resolution_reason,
                                    now,
                                    numeric_id,
                                ),
                            )
                            if int(cursor.rowcount or 0) != 1:
                                result = {
                                    "status": "skipped",
                                    "resolved": False,
                                    "id": numeric_id,
                                    "observation_id": numeric_id,
                                    "reason": (
                                        "observation is no longer a candidate"
                                    ),
                                }
                            else:
                                result = {
                                    "status": "resolved",
                                    "resolved": True,
                                    "id": numeric_id,
                                    "observation_id": numeric_id,
                                    "fact_id": target_id,
                                    "duplicate_fact_id": target_id,
                                    "resolved_fact_id": target_id,
                                    "resolved_at": now,
                                    "resolved_by": actor_name,
                                    "resolution_reason": resolution_reason,
                                    "conflicts_cleared": had_conflict,
                                    "previous_conflicts_with": (
                                        int(raw_conflict)
                                        if had_conflict
                                        else None
                                    ),
                                }
                self._conn.commit()
            except Exception:
                self._conn.rollback()
                raise
        return result

    def observation_stats(self) -> dict[str, int]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT status, COUNT(*) AS n FROM observations GROUP BY status"
            ).fetchall()
        return {str(row["status"]): int(row["n"]) for row in rows}

    # -- consolidation / representation -----------------------------------

    def list_active_facts(
        self,
        *,
        peer_id: str = "",
        workspace_id: str = "",
        scope_id: str = "",
        scope_ids: Sequence[str] | None = None,
        all_scopes: bool = False,
        limit: int = 1000,
        as_of: str = "",
        belief_as_of: str = "",
        recorded_as_of: str = "",
        now: str = "",
    ) -> list[dict[str, Any]]:
        limit = max(1, min(int(limit), 5000))
        as_of = normalize_temporal_time(as_of, date_end=True) if as_of else ""
        belief_as_of = (
            normalize_temporal_time(
                belief_as_of or recorded_as_of, date_end=True
            )
            if (belief_as_of or recorded_as_of)
            else ""
        )
        sql = (
            "SELECT f.id, f.category, f.peer_id, f.workspace_id, f.scope_id, "
            "f.text, f.keywords, f.importance, f.confidence, f.trust, f.trust_tier, "
            "f.pinned, f.quarantine_reason, f.source, f.valid_from, f.valid_to, "
            "f.superseded_by, f.supersede_reason, f.recorded_at, f.superseded_at, "
            "f.source_event_id, f.source_session_id, f.created_at, f.updated_at, "
            "f.last_recalled_at, f.recall_count FROM facts f WHERE 1=1"
        )
        params: list[Any] = []
        visibility_sql, visibility_params = _fact_visibility_predicate(
            "f",
            as_of=as_of,
            belief_as_of=belief_as_of,
            now=now,
        )
        sql += visibility_sql
        params.extend(visibility_params)
        if peer_id:
            sql += " AND f.peer_id = ?"
            params.append(str(peer_id))
        if workspace_id:
            sql += " AND f.workspace_id = ?"
            params.append(str(workspace_id))
        scope_sql, scope_params = _scope_predicate(
            "f.scope_id",
            scope_id=scope_id,
            scope_ids=scope_ids,
            all_scopes=all_scopes,
        )
        sql += scope_sql
        params.extend(scope_params)
        sql += " ORDER BY f.id LIMIT ?"
        params.append(limit)
        with self._lock:
            rows = self._conn.execute(sql, tuple(params)).fetchall()
        return self._decorate_outcomes([dict(row) for row in rows])

    def count_active_facts(
        self,
        *,
        peer_id: str = "",
        workspace_id: str = "",
        scope_id: str = "",
        scope_ids: Sequence[str] | None = None,
        all_scopes: bool = False,
    ) -> int:
        """Count active facts with the same filters as ``list_active_facts``."""

        sql = "SELECT COUNT(*) AS n FROM facts f WHERE 1=1"
        params: list[Any] = []
        visibility_sql, visibility_params = _fact_visibility_predicate("f")
        sql += visibility_sql
        params.extend(visibility_params)
        if peer_id:
            sql += " AND f.peer_id = ?"
            params.append(str(peer_id))
        if workspace_id:
            sql += " AND f.workspace_id = ?"
            params.append(str(workspace_id))
        scope_sql, scope_params = _scope_predicate(
            "f.scope_id",
            scope_id=scope_id,
            scope_ids=scope_ids,
            all_scopes=all_scopes,
        )
        sql += scope_sql
        params.extend(scope_params)
        with self._lock:
            row = self._conn.execute(sql, tuple(params)).fetchone()
        return int(row["n"]) if row is not None else 0

    def count_active_facts_after(
        self,
        fact_id: int = 0,
        *,
        peer_id: str = "",
        workspace_id: str = "",
        scope_id: str = "",
        scope_ids: Sequence[str] | None = None,
        all_scopes: bool = False,
    ) -> int:
        """Count active facts above the dream watermark (indexed id range).

        ``fact_id`` is the id watermark of the last successful dream pass
        (:meth:`dream_cursor`). Fact ids are monotonic, so ``id > watermark``
        is exactly the window a new dream run could process, and the predicate
        uses the primary-key index instead of scanning ``created_at``.
        """

        sql = "SELECT COUNT(*) AS n FROM facts f WHERE f.id > ?"
        params: list[Any] = [max(0, int(fact_id))]
        visibility_sql, visibility_params = _fact_visibility_predicate("f")
        sql += visibility_sql
        params.extend(visibility_params)
        if peer_id:
            sql += " AND f.peer_id = ?"
            params.append(str(peer_id))
        if workspace_id:
            sql += " AND f.workspace_id = ?"
            params.append(str(workspace_id))
        scope_sql, scope_params = _scope_predicate(
            "f.scope_id",
            scope_id=scope_id,
            scope_ids=scope_ids,
            all_scopes=all_scopes,
        )
        sql += scope_sql
        params.extend(scope_params)
        with self._lock:
            row = self._conn.execute(sql, tuple(params)).fetchone()
        return int(row["n"]) if row is not None else 0

    def count_pending_observations_since(
        self,
        since: str = "",
        *,
        peer_id: str = "",
        workspace_id: str = "",
    ) -> int:
        """Count candidate observations newer than ``since`` (indexed range).

        ``since`` is the start of the last successful consolidation run; an
        empty or unparseable value counts every pending observation. The
        ``(status, created_at)`` index keeps this a range scan.
        """

        sql = "SELECT COUNT(*) AS n FROM observations WHERE status = 'candidate'"
        params: list[Any] = []
        if since:
            try:
                cutoff = normalize_temporal_time(since)
            except ValueError:
                cutoff = ""
            if cutoff:
                sql += " AND created_at > ?"
                params.append(cutoff)
        if peer_id:
            sql += " AND peer_id = ?"
            params.append(str(peer_id))
        if workspace_id:
            sql += " AND workspace_id = ?"
            params.append(str(workspace_id))
        with self._lock:
            row = self._conn.execute(sql, tuple(params)).fetchone()
        return int(row["n"]) if row is not None else 0

    def list_trashed_facts(
        self,
        *,
        peer_id: str = "",
        workspace_id: str = "",
        scope_id: str = "",
        scope_ids: Sequence[str] | None = None,
        all_scopes: bool = False,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        limit = max(1, min(int(limit), 1000))
        sql = (
            "SELECT * FROM facts WHERE valid_to IS NOT NULL "
            "AND superseded_by IS NULL "
            "AND COALESCE(supersede_reason, '') <> 'valid_to_expiry'"
        )
        params: list[Any] = []
        if peer_id:
            sql += " AND peer_id = ?"
            params.append(str(peer_id))
        if workspace_id:
            sql += " AND workspace_id = ?"
            params.append(str(workspace_id))
        scope_sql, scope_params = _scope_predicate(
            "scope_id", scope_id=scope_id, scope_ids=scope_ids, all_scopes=all_scopes
        )
        sql += scope_sql
        params.extend(scope_params)
        sql += " ORDER BY valid_to DESC, id DESC LIMIT ?"
        params.append(limit)
        with self._lock:
            rows = self._conn.execute(sql, tuple(params)).fetchall()
        return self._decorate_outcomes([dict(row) for row in rows])

    def trashed_fact_count(
        self,
        *,
        peer_id: str = "",
        workspace_id: str = "",
        scope_id: str = "",
        scope_ids: Sequence[str] | None = None,
        all_scopes: bool = False,
    ) -> int:
        sql = (
            "SELECT COUNT(*) AS n FROM facts WHERE valid_to IS NOT NULL "
            "AND superseded_by IS NULL "
            "AND COALESCE(supersede_reason, '') <> 'valid_to_expiry'"
        )
        params: list[Any] = []
        if peer_id:
            sql += " AND peer_id = ?"
            params.append(str(peer_id))
        if workspace_id:
            sql += " AND workspace_id = ?"
            params.append(str(workspace_id))
        scope_sql, scope_params = _scope_predicate(
            "scope_id", scope_id=scope_id, scope_ids=scope_ids, all_scopes=all_scopes
        )
        sql += scope_sql
        params.extend(scope_params)
        with self._lock:
            row = self._conn.execute(sql, tuple(params)).fetchone()
        return int(row["n"] if row is not None else 0)

    def list_expired_facts(
        self,
        *,
        peer_id: str = "",
        workspace_id: str = "",
        scope_id: str = "",
        scope_ids: Sequence[str] | None = None,
        all_scopes: bool = False,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        """Return time-bound facts whose ``valid_to`` has passed.

        Expired facts stay in SQLite and are separate from Trash and from
        superseded lineage, so history and inspection views can find them.
        """

        limit = max(1, min(int(limit), 1000))
        sql = (
            "SELECT * FROM facts WHERE valid_to IS NOT NULL "
            "AND valid_to <= ? AND superseded_by IS NULL "
            "AND COALESCE(supersede_reason, '') = ?"
        )
        params: list[Any] = [utc_now(), EXPIRY_REASON]
        if peer_id:
            sql += " AND peer_id = ?"
            params.append(str(peer_id))
        if workspace_id:
            sql += " AND workspace_id = ?"
            params.append(str(workspace_id))
        scope_sql, scope_params = _scope_predicate(
            "scope_id", scope_id=scope_id, scope_ids=scope_ids, all_scopes=all_scopes
        )
        sql += scope_sql
        params.extend(scope_params)
        sql += " ORDER BY valid_to DESC, id DESC LIMIT ?"
        params.append(limit)
        with self._lock:
            rows = self._conn.execute(sql, tuple(params)).fetchall()
        return self._decorate_outcomes([dict(row) for row in rows])

    def _retire_duplicate_facts_locked(
        self,
        old_ids: Sequence[int],
        new_id: int,
        *,
        reason: str,
        now: str | None = None,
    ) -> dict[str, Any]:
        """Retire every exact duplicate inside the caller's transaction."""

        canonical_id = int(new_id)
        now = str(now or utc_now())
        clean_reason = redact_secrets(str(reason or "duplicate consolidation"))[:500]
        retired: list[int] = []
        skipped: list[dict[str, Any]] = []
        for old_id in [int(item) for item in old_ids if int(item) != canonical_id]:
            row = self._conn.execute(
                "SELECT text, pinned FROM facts "
                "WHERE id = ? AND (valid_to IS NULL OR valid_to > ?)",
                (old_id, now),
            ).fetchone()
            if row is None:
                skipped.append({"id": old_id, "reason": "not_active"})
                continue
            if bool(row["pinned"]):
                skipped.append({"id": old_id, "reason": "pinned"})
                continue
            changed = self._conn.execute(
                "UPDATE facts SET valid_to = ?, superseded_by = ?, "
                "supersede_reason = ?, superseded_at = ?, updated_at = ? "
                "WHERE id = ? AND (valid_to IS NULL OR valid_to > ?)",
                (now, canonical_id, clean_reason, now, now, old_id, now),
            )
            if changed.rowcount != 1:
                skipped.append({"id": old_id, "reason": "raced"})
                continue
            self._repoint_links_locked(
                old_id,
                canonical_id,
                retire_at=now,
                now=now,
            )
            self._conn.execute(
                """
                INSERT INTO fact_history
                    (fact_id, action, old_text, new_text, created_at, metadata)
                VALUES (?, 'supersede', ?, NULL, ?, ?)
                """,
                (
                    old_id,
                    row["text"],
                    now,
                    json.dumps(
                        {
                            "reason": clean_reason,
                            "superseded_by": canonical_id,
                            "duplicate_cleanup": True,
                        },
                        ensure_ascii=False,
                    ),
                ),
            )
            retired.append(old_id)
        return {"retired": retired, "skipped": skipped}

    def retire_duplicate_facts(
        self,
        old_ids: Sequence[int],
        new_id: int,
        *,
        reason: str = "duplicate consolidation",
    ) -> dict[str, Any]:
        """Retire all exact duplicates for ``new_id`` in one transaction."""

        canonical_id = int(new_id)
        now = utc_now()
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                canonical = self._conn.execute(
                    "SELECT id, pinned FROM facts "
                    "WHERE id = ? AND (valid_to IS NULL OR valid_to > ?)",
                    (canonical_id, now),
                ).fetchone()
                if canonical is None:
                    self._conn.rollback()
                    return {
                        "status": "not_found",
                        "id": canonical_id,
                        "retired": [],
                        "skipped": [],
                    }
                result = self._retire_duplicate_facts_locked(
                    old_ids,
                    canonical_id,
                    reason=reason,
                    now=now,
                )
                self._conn.commit()
            except Exception:
                self._conn.rollback()
                raise
        return {
            "status": "retired",
            "id": canonical_id,
            "superseded_by": canonical_id,
            **result,
        }

    def supersede_fact(
        self,
        old_id: int,
        new_id: int,
        *,
        reason: str = "consolidation",
        allow_pinned_override: bool = False,
    ) -> dict[str, Any]:
        old_id, new_id = int(old_id), int(new_id)
        if old_id == new_id:
            return {"status": "noop", "id": old_id}
        now = utc_now()
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                row = self._conn.execute(
                    "SELECT text, pinned FROM facts "
                    "WHERE id = ? AND (valid_to IS NULL OR valid_to > ?)",
                    (old_id, now),
                ).fetchone()
                if row is None:
                    self._conn.rollback()
                    return {"status": "not_found", "id": old_id}
                if bool(row["pinned"]) and not allow_pinned_override:
                    self._conn.rollback()
                    return {
                        "status": "pinned",
                        "id": old_id,
                        "reason": "pinned human rule requires explicit override",
                    }
                self._conn.execute(
                    "UPDATE facts SET valid_to = ?, superseded_by = ?, "
                    "supersede_reason = ?, superseded_at = ?, updated_at = ? "
                    "WHERE id = ? AND (valid_to IS NULL OR valid_to > ?)",
                    (
                        now,
                        new_id,
                        redact_secrets(str(reason or ""))[:500],
                        now,
                        now,
                        old_id,
                        now,
                    ),
                )
                # Retain the retired vector for historical/temporal recall only.
                self._repoint_links_locked(
                    old_id,
                    new_id,
                    retire_at=now,
                    now=now,
                )
                self._conn.execute(
                    """
                    INSERT INTO fact_history
                        (fact_id, action, old_text, new_text, created_at, metadata)
                    VALUES (?, ?, ?, NULL, ?, ?)
                    """,
                    (
                        old_id,
                        "supersede",
                        row["text"],
                        now,
                        json.dumps(
                            {
                                "reason": redact_secrets(str(reason or "")),
                                "superseded_by": new_id,
                            },
                            ensure_ascii=False,
                        ),
                    ),
                )
                self._conn.commit()
            except Exception:
                self._conn.rollback()
                raise
        return {"status": "superseded", "id": old_id, "superseded_by": new_id}

    def fact_lineage(
        self,
        fact_id: int,
        *,
        peer_id: str = "",
        workspace_id: str = "",
        scope_id: str = "",
        scope_ids: Sequence[str] | None = None,
        all_scopes: bool = False,
    ) -> dict[str, Any]:
        """Return predecessor/successor lineage for a fact.

        Optional owner and scope filters bind the lookup to the caller's
        tenant boundary; legacy CLI callers may still pass no filters.
        """

        def _scoped(table: str) -> tuple[str, list[Any]]:
            sql = ""
            params: list[Any] = []
            if peer_id:
                sql += " AND peer_id = ?"
                params.append(str(peer_id))
            if workspace_id:
                sql += " AND workspace_id = ?"
                params.append(str(workspace_id))
            scope_sql, scope_params = _scope_predicate(
                f"{table}.scope_id",
                scope_id=scope_id,
                scope_ids=scope_ids,
                all_scopes=all_scopes,
            )
            return sql + scope_sql, params + scope_params

        with self._lock:
            fact_filter, fact_params = _scoped("facts")
            row = self._conn.execute(
                f"SELECT * FROM facts WHERE id = ?{fact_filter}",
                (int(fact_id), *fact_params),
            ).fetchone()
            if row is None:
                return {"fact": None, "supersedes": [], "superseded_by": None}
            predecessor_filter, predecessor_params = _scoped("facts")
            predecessors = [
                dict(item)
                for item in self._conn.execute(
                    "SELECT * FROM facts WHERE superseded_by = ?"
                    f"{predecessor_filter} ORDER BY id DESC",
                    (int(fact_id), *predecessor_params),
                ).fetchall()
            ]
            successor = None
            if row["superseded_by"] is not None:
                successor_filter, successor_params = _scoped("facts")
                successor_row = self._conn.execute(
                    "SELECT * FROM facts WHERE id = ?" f"{successor_filter}",
                    (int(row["superseded_by"]), *successor_params),
                ).fetchone()
                successor = dict(successor_row) if successor_row is not None else None
            source_event = None
            if row["source_event_id"] is not None:
                event_filter, event_params = _scoped("events")
                event_row = self._conn.execute(
                    "SELECT id, session_id, role, substr(content, 1, 400) AS snippet, "
                    "created_at, occurred_at FROM events WHERE id = ?"
                    f"{event_filter}",
                    (int(row["source_event_id"]), *event_params),
                ).fetchone()
                source_event = dict(event_row) if event_row is not None else None
            source_session_id = str(
                row["source_session_id"]
                or (source_event or {}).get("session_id")
                or ""
            )
            source_session = None
            if source_session_id and self._table_exists("session_summaries"):
                session_scope_sql, session_scope_params = _scope_predicate(
                    "session_summaries.scope_id",
                    scope_id=scope_id,
                    scope_ids=scope_ids,
                    all_scopes=all_scopes,
                )
                session_row = self._conn.execute(
                    "SELECT session_id, title, summary, scope_id, updated_at "
                    "FROM session_summaries WHERE session_id = ?"
                    f"{session_scope_sql}",
                    (source_session_id, *session_scope_params),
                ).fetchone()
                source_session = (
                    dict(session_row) if session_row is not None else None
                )
        status = (
            "active"
            if row["valid_to"] is None and row["superseded_by"] is None
            else "trashed"
            if row["superseded_by"] is None
            else "superseded"
        )
        fact_row = self._decorate_outcomes([dict(row)])[0]
        conflict_rows = self.conflict_resolutions_for_fact(fact_id)
        if conflict_rows:
            fact_row["conflict_status"] = str(
                conflict_rows[0].get("resolution") or "conflicting"
            )
        return {
            "fact": fact_row,
            "status": status,
            "outcome": self.get_fact_outcome(fact_id),
            "links": self.get_fact_links(fact_id, limit=50),
            "conflicts": conflict_rows,
            "conflict_resolutions": conflict_rows,
            "supersedes": predecessors,
            "superseded_by": successor,
            "source_event": source_event,
            "source_session": source_session,
        }

    def unsupersede_fact(self, fact_id: int) -> dict[str, Any]:
        """Reactivate the stale predecessor of ``fact_id`` (or itself).

        The replacement remains intact, so the operation is non-destructive
        and the full lineage remains auditable.
        """

        now = utc_now()
        with self._lock, self._conn:
            row = self._conn.execute(
                "SELECT * FROM facts WHERE id = ?", (int(fact_id),)
            ).fetchone()
            if row is None:
                return {"status": "not_found", "id": int(fact_id)}
            old = row
            if row["valid_to"] is None:
                predecessor = self._conn.execute(
                    "SELECT * FROM facts WHERE superseded_by = ? "
                    "AND valid_to IS NOT NULL ORDER BY valid_to DESC, id DESC LIMIT 1",
                    (int(fact_id),),
                ).fetchone()
                if predecessor is None:
                    return {"status": "noop", "id": int(fact_id)}
                old = predecessor
            if old["valid_to"] is None:
                return {"status": "noop", "id": int(old["id"])}
            replacement_id = old["superseded_by"]
            self._conn.execute(
                "UPDATE facts SET valid_to = NULL, superseded_by = NULL, "
                "supersede_reason = NULL, superseded_at = NULL, "
                "updated_at = ? WHERE id = ?",
                (now, int(old["id"])),
            )
            self._conn.execute(
                """
                INSERT INTO fact_history
                    (fact_id, action, old_text, new_text, created_at, metadata)
                VALUES (?, 'unsupersede', ?, ?, ?, ?)
                """,
                (
                    int(old["id"]),
                    old["text"],
                    old["text"],
                    now,
                    json.dumps(
                        {
                            "replacement_id": int(replacement_id)
                            if replacement_id is not None
                            else None,
                            "reason": "manual un-supersede",
                        },
                        ensure_ascii=False,
                    ),
                ),
            )
        return {
            "status": "restored",
            "id": int(old["id"]),
            "replacement_id": int(replacement_id) if replacement_id is not None else None,
        }

    # -- Zettelkasten links and outcome evidence ---------------------------

    def _decorate_outcomes(
        self, rows: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        ids = [int(row["id"]) for row in rows if row.get("id") is not None]
        if not ids:
            return rows
        placeholders = ",".join("?" for _ in ids)
        with self._lock:
            outcomes = self._conn.execute(
                f"SELECT * FROM fact_outcomes WHERE fact_id IN ({placeholders})",
                tuple(ids),
            ).fetchall()
        by_id = {int(row["fact_id"]): dict(row) for row in outcomes}
        for row in rows:
            outcome = by_id.get(int(row.get("id") or 0))
            if outcome:
                row["outcome_status"] = outcome.get("outcome_status")
                row["evidence_exit_code"] = outcome.get("evidence_exit_code")
                row["evidence_summary"] = outcome.get("evidence_summary")
                row["verified_by"] = outcome.get("verified_by")
                row["outcome"] = outcome
        return rows

    def get_fact_outcome(self, fact_id: int) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM fact_outcomes WHERE fact_id = ?", (int(fact_id),)
            ).fetchone()
        return dict(row) if row is not None else None

    @staticmethod
    def _coerce_exit_code(value: Any) -> int | None:
        if value in (None, ""):
            return None
        try:
            return int(value)
        except (TypeError, ValueError) as exc:
            raise ValueError("evidence_exit_code must be an integer") from exc

    def _upsert_fact_outcome_locked(
        self,
        fact_id: int,
        *,
        outcome_status: str,
        evidence_exit_code: int | None,
        evidence_summary: str,
        verified_by: str,
        now: str,
    ) -> None:
        self._conn.execute(
            """
            INSERT INTO fact_outcomes (
                fact_id, outcome_status, evidence_exit_code, evidence_summary,
                verified_by, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(fact_id) DO UPDATE SET
                outcome_status = excluded.outcome_status,
                evidence_exit_code = excluded.evidence_exit_code,
                evidence_summary = excluded.evidence_summary,
                verified_by = excluded.verified_by,
                updated_at = excluded.updated_at
            """,
            (
                int(fact_id),
                outcome_status,
                evidence_exit_code,
                evidence_summary,
                verified_by,
                now,
                now,
            ),
        )

    def find_link(
        self,
        source_fact_id: int,
        target_fact_id: int,
        *,
        relation: str = "related",
    ) -> dict[str, Any] | None:
        relation = normalize_link_relation(relation)
        source, target = int(source_fact_id), int(target_fact_id)
        if relation == "related" and source > target:
            source, target = target, source
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM fact_links WHERE source_fact_id = ? "
                "AND target_fact_id = ? AND relation = ? AND valid_to IS NULL",
                (source, target, relation),
            ).fetchone()
        return dict(row) if row is not None else None

    def find_link_between(
        self, left_fact_id: int, right_fact_id: int
    ) -> dict[str, Any] | None:
        """Return any active link between two facts, in either direction."""

        left, right = int(left_fact_id), int(right_fact_id)
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM fact_links WHERE valid_to IS NULL AND ("
                "(source_fact_id = ? AND target_fact_id = ?) OR "
                "(source_fact_id = ? AND target_fact_id = ?)) "
                "ORDER BY id LIMIT 1",
                (left, right, right, left),
            ).fetchone()
        return dict(row) if row is not None else None

    def add_link(
        self,
        source_fact_id: int,
        target_fact_id: int,
        *,
        relation: str = "related",
        weight: Any = 0.5,
        confidence: Any = 0.5,
        origin: str = "manual",
        reason: Any = "",
        peer_id: str = "",
        workspace_id: str = "",
        scope_id: str = "",
        valid_from: Any = "",
    ) -> dict[str, Any]:
        relation = normalize_link_relation(relation)
        origin = normalize_link_origin(origin)
        weight_f = _clamp(weight, 0.0, 1.0, 0.5)
        confidence_f = _clamp(confidence, 0.0, 1.0, 0.5)
        source, target = int(source_fact_id), int(target_fact_id)
        if source == target:
            raise ValueError("self-links are not allowed")
        if relation == "related" and source > target:
            source, target = target, source
        now = utc_now()
        valid = normalize_temporal_time(valid_from) or now
        clean_reason = redact_secrets(str(reason or ""))[:500]
        with self._lock, self._conn:
            source_row = self._conn.execute(
                "SELECT id, peer_id, workspace_id, scope_id, valid_to, "
                "superseded_by "
                "FROM facts WHERE id = ?",
                (source,),
            ).fetchone()
            target_row = self._conn.execute(
                "SELECT id, peer_id, workspace_id, scope_id, valid_to, "
                "superseded_by "
                "FROM facts WHERE id = ?",
                (target,),
            ).fetchone()
            if source_row is None or target_row is None:
                raise ValueError("both link endpoints must exist")
            if not fact_is_active(
                dict(source_row), now=now
            ) or not fact_is_active(dict(target_row), now=now):
                raise ValueError("both link endpoints must be active")
            owner = (
                str(source_row["peer_id"] or "local-user"),
                str(source_row["workspace_id"] or "hermes"),
                str(source_row["scope_id"] or ""),
            )
            target_owner = (
                str(target_row["peer_id"] or "local-user"),
                str(target_row["workspace_id"] or "hermes"),
                str(target_row["scope_id"] or ""),
            )
            if owner != target_owner:
                raise ValueError("links must connect facts in the exact same scope")
            if (
                (peer_id and str(peer_id) != owner[0])
                or (workspace_id and str(workspace_id) != owner[1])
                or (scope_id and str(scope_id) != owner[2])
            ):
                raise ValueError("link owner does not match both endpoint facts")
            existing = self._conn.execute(
                "SELECT * FROM fact_links WHERE source_fact_id = ? "
                "AND target_fact_id = ? AND relation = ?",
                (source, target, relation),
            ).fetchone()
            if existing is not None and existing["valid_to"] is None:
                self._conn.execute(
                    "UPDATE fact_links SET weight = MIN(1.0, weight + 0.05), "
                    "confidence = MAX(confidence, ?), "
                    "reinforcement_count = reinforcement_count + 1, "
                    "last_reinforced_at = ?, updated_at = ? WHERE id = ?",
                    (confidence_f, now, now, int(existing["id"])),
                )
                return {
                    "status": "reinforced",
                    "id": int(existing["id"]),
                    "source_fact_id": source,
                    "target_fact_id": target,
                    "relation": relation,
                }
            cursor = self._conn.execute(
                """
                INSERT INTO fact_links (
                    source_fact_id, target_fact_id, relation, weight, confidence,
                    origin, peer_id, workspace_id, scope_id, valid_from,
                    recorded_at, created_at, updated_at, last_reinforced_at,
                    reinforcement_count, reason
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?)
                """,
                (
                    source,
                    target,
                    relation,
                    weight_f,
                    confidence_f,
                    origin,
                    owner[0],
                    owner[1],
                    owner[2],
                    valid,
                    now,
                    now,
                    now,
                    now,
                    clean_reason,
                ),
            )
        return {
            "status": "created",
            "id": int(cursor.lastrowid),
            "source_fact_id": source,
            "target_fact_id": target,
            "relation": relation,
        }

    def _retire_link_locked(
        self,
        link_id: int,
        *,
        reason: str,
        now: str,
        retire_at: str | None = None,
    ) -> bool:
        row = self._conn.execute(
            "SELECT valid_from FROM fact_links WHERE id = ? AND valid_to IS NULL",
            (int(link_id),),
        ).fetchone()
        if row is None:
            return False
        valid_from = str(row["valid_from"] or now)
        cutoff = str(retire_at or now)
        if cutoff < valid_from:
            cutoff = valid_from
        if cutoff > now:
            cutoff = now
        self._conn.execute(
            "UPDATE fact_links SET valid_to = ?, superseded_at = ?, "
            "updated_at = ?, reason = ? WHERE id = ? AND valid_to IS NULL",
            (cutoff, now, now, redact_secrets(str(reason or ""))[:500], int(link_id)),
        )
        return True

    def retire_link(
        self,
        link_id: int,
        *,
        reason: str = "manual unlink",
        allow_manual: bool = True,
    ) -> dict[str, Any]:
        with self._lock, self._conn:
            row = self._conn.execute(
                "SELECT id, origin FROM fact_links WHERE id = ? AND valid_to IS NULL",
                (int(link_id),),
            ).fetchone()
            if row is None:
                return {"status": "not_found", "id": int(link_id)}
            if str(row["origin"] or "") == "manual" and not allow_manual:
                return {
                    "status": "manual",
                    "id": int(link_id),
                    "reason": "manual links are not retired automatically",
                }
            self._retire_link_locked(
                int(link_id), reason=reason, now=utc_now()
            )
        return {"status": "retired", "id": int(link_id)}

    def reinforce_link(
        self,
        link_id: int,
        *,
        weight_bump: float = 0.05,
        confidence_bump: float = 0.02,
    ) -> dict[str, Any]:
        now = utc_now()
        with self._lock, self._conn:
            row = self._conn.execute(
                "SELECT * FROM fact_links WHERE id = ? AND valid_to IS NULL",
                (int(link_id),),
            ).fetchone()
            if row is None:
                return {"status": "not_found", "id": int(link_id)}
            weight = min(
                1.0, max(0.0, float(row["weight"] or 0.0) + float(weight_bump))
            )
            confidence = min(
                1.0,
                max(0.0, float(row["confidence"] or 0.0) + float(confidence_bump)),
            )
            self._conn.execute(
                "UPDATE fact_links SET weight = ?, confidence = ?, "
                "reinforcement_count = reinforcement_count + 1, "
                "last_reinforced_at = ?, updated_at = ? WHERE id = ?",
                (weight, confidence, now, now, int(link_id)),
            )
        return {
            "status": "reinforced",
            "id": int(link_id),
            "weight": weight,
            "confidence": confidence,
        }

    def get_fact_links(
        self,
        fact_id: int,
        *,
        direction: str = "both",
        include_inactive: bool = False,
        as_of: str = "",
        belief_as_of: str = "",
        peer_id: str = "",
        workspace_id: str = "",
        scope_id: str = "",
        scope_ids: Sequence[str] | None = None,
        all_scopes: bool = False,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        fact_id = int(fact_id)
        as_of = normalize_temporal_time(as_of, date_end=True) if as_of else ""
        belief_as_of = (
            normalize_temporal_time(belief_as_of, date_end=True)
            if belief_as_of
            else ""
        )
        if direction not in {"both", "out", "in"}:
            raise ValueError("direction must be both, out, or in")
        sql = (
            "SELECT l.*, CASE WHEN l.source_fact_id = ? "
            "THEN l.target_fact_id ELSE l.source_fact_id END AS neighbor_id "
            "FROM fact_links l WHERE "
        )
        params: list[Any] = [fact_id]
        if direction == "out":
            sql += "l.source_fact_id = ?"
            params.append(fact_id)
        elif direction == "in":
            sql += "l.target_fact_id = ?"
            params.append(fact_id)
        else:
            sql += "(l.source_fact_id = ? OR l.target_fact_id = ?)"
            params.extend([fact_id, fact_id])
        link_sql, link_params = _link_temporal_predicate(
            "l",
            include_inactive=include_inactive,
            as_of=as_of,
            belief_as_of=belief_as_of,
        )
        sql += link_sql
        params.extend(link_params)
        if peer_id:
            sql += " AND l.peer_id = ?"
            params.append(str(peer_id))
        if workspace_id:
            sql += " AND l.workspace_id = ?"
            params.append(str(workspace_id))
        scope_sql, scope_params = _scope_predicate(
            "l.scope_id",
            scope_id=scope_id,
            scope_ids=scope_ids,
            all_scopes=all_scopes,
        )
        sql += scope_sql
        params.extend(scope_params)
        sql += " ORDER BY l.weight DESC, l.id DESC LIMIT ?"
        params.append(max(1, min(500, int(limit))))
        with self._lock:
            links = self._conn.execute(sql, tuple(params)).fetchall()
            neighbor_ids = {int(row["neighbor_id"]) for row in links}
            neighbors: dict[int, dict[str, Any]] = {}
            endpoint_rows: dict[int, dict[str, Any]] = {}
            if neighbor_ids:
                placeholders = ",".join("?" for _ in neighbor_ids)
                neighbor_sql = (
                    f"SELECT * FROM facts WHERE id IN ({placeholders})"
                )
                visibility_sql, visibility_params = _fact_visibility_predicate(
                    "facts", as_of=as_of, belief_as_of=belief_as_of
                )
                neighbor_sql += visibility_sql
                neighbor_rows = self._conn.execute(
                    neighbor_sql, tuple(neighbor_ids) + tuple(visibility_params)
                ).fetchall()
                neighbors = {
                    int(row["id"]): dict(row) for row in neighbor_rows
                }
                endpoint_ids = {
                    int(row["source_fact_id"]) for row in links
                } | {
                    int(row["target_fact_id"]) for row in links
                }
                endpoint_placeholders = ",".join("?" for _ in endpoint_ids)
                endpoint_rows = {
                    int(row["id"]): dict(row)
                    for row in self._conn.execute(
                        f"SELECT id, peer_id, workspace_id, scope_id "
                        f"FROM facts WHERE id IN ({endpoint_placeholders})",
                        tuple(endpoint_ids),
                    ).fetchall()
                }
        self._decorate_outcomes(list(neighbors.values()))
        result: list[dict[str, Any]] = []
        for row in links:
            item = dict(row)
            source_row = endpoint_rows.get(int(item["source_fact_id"]))
            target_row = endpoint_rows.get(int(item["target_fact_id"]))
            if source_row is None or target_row is None:
                continue
            link_owner = (
                str(item["peer_id"] or "local-user"),
                str(item["workspace_id"] or "hermes"),
                str(item["scope_id"] or ""),
            )
            source_owner = (
                str(source_row["peer_id"] or "local-user"),
                str(source_row["workspace_id"] or "hermes"),
                str(source_row["scope_id"] or ""),
            )
            target_owner = (
                str(target_row["peer_id"] or "local-user"),
                str(target_row["workspace_id"] or "hermes"),
                str(target_row["scope_id"] or ""),
            )
            if link_owner != source_owner or link_owner != target_owner:
                continue
            neighbor = neighbors.get(int(item.pop("neighbor_id")))
            if neighbor is None:
                continue
            item["direction"] = (
                "out" if int(item["source_fact_id"]) == fact_id else "in"
            )
            item["neighbor"] = neighbor
            result.append(item)
        return result

    def related_links_for_facts(
        self,
        fact_ids: Sequence[int],
        *,
        limit_per_fact: int = 3,
        include_inactive: bool = False,
        as_of: str = "",
        belief_as_of: str = "",
        peer_id: str = "",
        workspace_id: str = "",
        scope_id: str = "",
        scope_ids: Sequence[str] | None = None,
        all_scopes: bool = False,
        snippet_chars: int = _RELATED_SNIPPET_CHARS,
    ) -> dict[int, list[dict[str, Any]]]:
        """Return compact active-link neighbours for several facts in one pass.

        Batched counterpart of :meth:`get_fact_links` used to render ``related``
        entries on search hits without one query per hit. It applies the same
        active-link temporal semantics, owner equality, scope filter, and fact
        visibility rules, and returns at most ``limit_per_fact`` links per fact
        (max 5), de-duplicated by neighbour id and ordered by link weight. Each
        entry carries ``direction`` (``outgoing``/``incoming`` from the hit's
        perspective), ``relation``, the neighbour ``id``, and a short ``text``
        snippet.
        """

        ids: list[int] = []
        seen_ids: set[int] = set()
        for raw in fact_ids:
            try:
                value = int(raw)
            except (TypeError, ValueError):
                continue
            if value <= 0 or value in seen_ids:
                continue
            seen_ids.add(value)
            ids.append(value)
        if not ids:
            return {}
        try:
            cap = max(1, min(5, int(limit_per_fact)))
        except (TypeError, ValueError):
            cap = 3
        as_of = normalize_temporal_time(as_of, date_end=True) if as_of else ""
        belief_as_of = (
            normalize_temporal_time(belief_as_of, date_end=True)
            if belief_as_of
            else ""
        )
        placeholders = ",".join("?" for _ in ids)
        sql = (
            "SELECT l.* FROM fact_links l "
            f"WHERE (l.source_fact_id IN ({placeholders}) "
            f"OR l.target_fact_id IN ({placeholders}))"
        )
        params: list[Any] = [*ids, *ids]
        link_sql, link_params = _link_temporal_predicate(
            "l",
            include_inactive=include_inactive,
            as_of=as_of,
            belief_as_of=belief_as_of,
        )
        sql += link_sql
        params.extend(link_params)
        if peer_id:
            sql += " AND l.peer_id = ?"
            params.append(str(peer_id))
        if workspace_id:
            sql += " AND l.workspace_id = ?"
            params.append(str(workspace_id))
        scope_sql, scope_params = _scope_predicate(
            "l.scope_id",
            scope_id=scope_id,
            scope_ids=scope_ids,
            all_scopes=all_scopes,
        )
        sql += scope_sql
        params.extend(scope_params)
        sql += " ORDER BY l.weight DESC, l.id DESC LIMIT ?"
        row_limit = max(100, min(2000, len(ids) * (cap * 4 + 4)))
        params.append(row_limit)
        with self._lock:
            links = self._conn.execute(sql, tuple(params)).fetchall()
            if not links:
                return {}
            endpoint_ids = {
                int(row["source_fact_id"]) for row in links
            } | {int(row["target_fact_id"]) for row in links}
            endpoint_placeholders = ",".join("?" for _ in endpoint_ids)
            endpoint_rows = {
                int(row["id"]): dict(row)
                for row in self._conn.execute(
                    f"SELECT id, peer_id, workspace_id, scope_id FROM facts "
                    f"WHERE id IN ({endpoint_placeholders})",
                    tuple(endpoint_ids),
                ).fetchall()
            }
            visibility_sql, visibility_params = _fact_visibility_predicate(
                "facts",
                as_of=as_of,
                belief_as_of=belief_as_of,
            )
            neighbor_rows = self._conn.execute(
                f"SELECT facts.id, facts.text FROM facts WHERE "
                f"facts.id IN ({endpoint_placeholders}){visibility_sql} "
                f"AND facts.superseded_by IS NULL",
                tuple(endpoint_ids) + tuple(visibility_params),
            ).fetchall()
            neighbors = {
                int(row["id"]): str(row["text"] or "")
                for row in neighbor_rows
            }
        owners: dict[int, tuple[str, str, str]] = {
            int(fid): (
                str(row["peer_id"] or "local-user"),
                str(row["workspace_id"] or "hermes"),
                str(row["scope_id"] or ""),
            )
            for fid, row in endpoint_rows.items()
        }
        result: dict[int, list[dict[str, Any]]] = {}
        for row in links:
            source = int(row["source_fact_id"])
            target = int(row["target_fact_id"])
            if source == target:
                continue
            source_owner = owners.get(source)
            target_owner = owners.get(target)
            if source_owner is None or target_owner is None:
                continue
            link_owner = (
                str(row["peer_id"] or "local-user"),
                str(row["workspace_id"] or "hermes"),
                str(row["scope_id"] or ""),
            )
            if link_owner != source_owner or link_owner != target_owner:
                continue
            for owner_id, neighbor_id in ((source, target), (target, source)):
                if owner_id not in seen_ids or neighbor_id not in neighbors:
                    continue
                bucket = result.setdefault(owner_id, [])
                if len(bucket) >= cap:
                    continue
                if any(item["id"] == neighbor_id for item in bucket):
                    continue
                bucket.append(
                    {
                        "direction": (
                            "outgoing" if owner_id == source else "incoming"
                        ),
                        "relation": str(row["relation"] or ""),
                        "id": neighbor_id,
                        "text": _related_snippet(
                            neighbors.get(neighbor_id),
                            limit=snippet_chars,
                        ),
                    }
                )
        return result

    def active_link_degree(self, fact_id: int) -> int:
        with self._lock:
            return int(
                self._conn.execute(
                    "SELECT COUNT(*) FROM fact_links WHERE valid_to IS NULL "
                    "AND (source_fact_id = ? OR target_fact_id = ?)",
                    (int(fact_id), int(fact_id)),
                ).fetchone()[0]
            )

    def enforce_link_degree(
        self,
        fact_id: int,
        *,
        max_degree: int = 8,
        min_weight: float = 0.0,
        reason: str = "degree-cap",
    ) -> dict[str, Any]:
        cap = max(1, int(max_degree))
        floor = _clamp(min_weight, 0.0, 1.0, 0.0)
        retired: list[int] = []
        with self._lock, self._conn:
            rows = self._conn.execute(
                "SELECT id, weight, confidence, reinforcement_count, origin "
                "FROM fact_links WHERE valid_to IS NULL "
                "AND (source_fact_id = ? OR target_fact_id = ?) "
                "ORDER BY weight ASC, confidence ASC, id ASC",
                (int(fact_id), int(fact_id)),
            ).fetchall()
            active = len(rows)
            automatic = [
                row for row in rows if str(row["origin"] or "") != "manual"
            ]
            for row in automatic:
                if active <= cap and float(row["weight"] or 0.0) >= floor:
                    continue
                if self._retire_link_locked(
                    int(row["id"]), reason=reason, now=utc_now()
                ):
                    retired.append(int(row["id"]))
                    active -= 1
        return {
            "status": "ok",
            "degree": active,
            "retired": retired,
            "max_degree": cap,
        }

    def _reactivate_or_insert_link_locked(
        self,
        *,
        source: int,
        target: int,
        relation: str,
        weight: float,
        confidence: float,
        origin: str,
        owner: tuple[str, str, str],
        valid_from: str,
        now: str,
        reason: str,
        last_reinforced_at: str | None,
        reinforcement_count: int,
    ) -> tuple[int, str]:
        existing = self._conn.execute(
            "SELECT id, valid_to FROM fact_links WHERE source_fact_id = ? "
            "AND target_fact_id = ? AND relation = ?",
            (source, target, relation),
        ).fetchone()
        if existing is not None and existing["valid_to"] is None:
            self._conn.execute(
                "UPDATE fact_links SET weight = MAX(weight, ?), "
                "confidence = MAX(confidence, ?), origin = ?, reason = ?, "
                "valid_from = ?, valid_to = NULL, recorded_at = ?, "
                "superseded_at = NULL, updated_at = ?, "
                "last_reinforced_at = ?, "
                "reinforcement_count = MAX(reinforcement_count, ?) WHERE id = ?",
                (
                    weight,
                    confidence,
                    origin,
                    reason,
                    valid_from,
                    now,
                    now,
                    last_reinforced_at or now,
                    int(reinforcement_count),
                    int(existing["id"]),
                ),
            )
            return int(existing["id"]), "reactivated"
        cursor = self._conn.execute(
            """
            INSERT INTO fact_links (
                source_fact_id, target_fact_id, relation, weight, confidence,
                origin, peer_id, workspace_id, scope_id, valid_from,
                recorded_at, created_at, updated_at, last_reinforced_at,
                reinforcement_count, reason
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                source,
                target,
                relation,
                weight,
                confidence,
                origin,
                owner[0],
                owner[1],
                owner[2],
                valid_from,
                now,
                now,
                now,
                last_reinforced_at,
                int(reinforcement_count),
                reason,
            ),
        )
        return int(cursor.lastrowid), "created"

    def _repoint_links_locked(
        self,
        old_id: int,
        new_id: int,
        *,
        retire_at: str,
        now: str,
    ) -> None:
        new_row = self._conn.execute(
            "SELECT peer_id, workspace_id, scope_id FROM facts WHERE id = ?",
            (int(new_id),),
        ).fetchone()
        if new_row is None:
            return
        new_owner = (
            str(new_row["peer_id"] or "local-user"),
            str(new_row["workspace_id"] or "hermes"),
            str(new_row["scope_id"] or ""),
        )
        rows = self._conn.execute(
            "SELECT * FROM fact_links WHERE valid_to IS NULL "
            "AND (source_fact_id = ? OR target_fact_id = ?)",
            (int(old_id), int(old_id)),
        ).fetchall()
        for row in rows:
            link_owner = (
                str(row["peer_id"] or "local-user"),
                str(row["workspace_id"] or "hermes"),
                str(row["scope_id"] or ""),
            )
            if link_owner != new_owner:
                self._retire_link_locked(
                    int(row["id"]),
                    reason="supersede-scope-move",
                    now=now,
                    retire_at=retire_at,
                )
                continue
            other = (
                int(row["target_fact_id"])
                if int(row["source_fact_id"]) == int(old_id)
                else int(row["source_fact_id"])
            )
            if other == int(new_id):
                self._retire_link_locked(
                    int(row["id"]),
                    reason="supersede-self-link",
                    now=now,
                    retire_at=retire_at,
                )
                continue
            source = int(new_id) if int(row["source_fact_id"]) == int(old_id) else other
            target = int(new_id) if int(row["target_fact_id"]) == int(old_id) else other
            relation = normalize_link_relation(row["relation"])
            if relation == "related" and source > target:
                source, target = target, source
            if source == target:
                self._retire_link_locked(
                    int(row["id"]),
                    reason="supersede-self-link",
                    now=now,
                    retire_at=retire_at,
                )
                continue
            active_duplicate = self._conn.execute(
                "SELECT id FROM fact_links WHERE source_fact_id = ? "
                "AND target_fact_id = ? AND relation = ? AND valid_to IS NULL "
                "AND id != ?",
                (source, target, relation, int(row["id"])),
            ).fetchone()
            if active_duplicate is not None:
                self._conn.execute(
                    "UPDATE fact_links SET weight = MAX(weight, ?), "
                    "confidence = MAX(confidence, ?), "
                    "reinforcement_count = reinforcement_count + 1, "
                    "last_reinforced_at = ?, updated_at = ? WHERE id = ?",
                    (
                        float(row["weight"] or 0.0),
                        float(row["confidence"] or 0.0),
                        now,
                        now,
                        int(active_duplicate["id"]),
                    ),
                )
                self._retire_link_locked(
                    int(row["id"]),
                    reason="supersede-duplicate",
                    now=now,
                    retire_at=retire_at,
                )
                continue
            owner = (
                str(row["peer_id"] or "local-user"),
                str(row["workspace_id"] or "hermes"),
                str(row["scope_id"] or ""),
            )
            link_id, _status = self._reactivate_or_insert_link_locked(
                source=source,
                target=target,
                relation=relation,
                weight=float(row["weight"] or 0.0),
                confidence=float(row["confidence"] or 0.0),
                origin=str(row["origin"] or "manual"),
                owner=owner,
                valid_from=max(str(row["valid_from"] or retire_at), retire_at),
                now=now,
                reason=f"repointed from #{int(old_id)}",
                last_reinforced_at=str(row["last_reinforced_at"] or ""),
                reinforcement_count=int(row["reinforcement_count"] or 0),
            )
            self._retire_link_locked(
                int(row["id"]),
                reason=f"repointed to #{int(new_id)}",
                now=now,
                retire_at=retire_at,
            )
            if link_id <= 0:
                continue

    def _delete_count(self, sql: str, params: tuple[Any, ...]) -> int:
        cursor = self._conn.execute(sql, params)
        return max(0, int(cursor.rowcount or 0))

    def _redact_job_payloads_for_event(
        self, event_id: int
    ) -> int:
        """Redact queued/finished extraction payloads referencing one event."""

        redacted = 0
        rows = self._conn.execute("SELECT id, payload FROM jobs").fetchall()
        for row in rows:
            try:
                payload = json.loads(str(row["payload"] or "{}"))
            except (TypeError, ValueError, json.JSONDecodeError):
                continue
            if not isinstance(payload, dict):
                continue
            try:
                payload_event_id = int(payload.get("event_id") or 0)
            except (TypeError, ValueError):
                continue
            if payload_event_id != int(event_id):
                continue
            changed = False
            for key in (
                "user",
                "assistant",
                "user_content",
                "assistant_content",
                "content",
                "text",
            ):
                if key in payload and payload.get(key) not in (None, ""):
                    payload[key] = "[REDACTED]"
                    changed = True
            if changed:
                self._conn.execute(
                    "UPDATE jobs SET payload = ? WHERE id = ?",
                    (json.dumps(payload, ensure_ascii=False), int(row["id"])),
                )
                redacted += 1
        return redacted

    def _purge_fact_locked(
        self,
        fact_id: int,
        *,
        source_event_id: int | None = None,
        purge_source: bool = False,
    ) -> dict[str, int]:
        fact_id = int(fact_id)
        purged = {
            "facts": 1,
            "fact_links": self._delete_count(
                "DELETE FROM fact_links WHERE source_fact_id = ? "
                "OR target_fact_id = ?",
                (fact_id, fact_id),
            ),
            "fact_outcomes": self._delete_count(
                "DELETE FROM fact_outcomes WHERE fact_id = ?", (fact_id,)
            ),
            "fact_history": self._delete_count(
                "DELETE FROM fact_history WHERE fact_id = ?", (fact_id,)
            ),
            "embeddings": self._delete_count(
                "DELETE FROM embeddings WHERE owner_type = 'fact' "
                "AND owner_id = ?",
                (str(fact_id),),
            ),
            "retrieval_feedback": self._delete_count(
                "DELETE FROM retrieval_feedback WHERE fact_id = ?", (fact_id,)
            ),
            "conflict_resolutions": self._delete_count(
                "DELETE FROM conflict_resolutions "
                "WHERE fact_id = ? OR conflicting_fact_id = ?",
                (fact_id, fact_id),
            ),
            "observations": self._delete_count(
                "DELETE FROM observations "
                "WHERE resolved_fact_id = ? OR conflicts_with = ?",
                (fact_id, fact_id),
            ),
        }
        if purged["embeddings"]:
            bump_embedding_cache_epoch(self._conn)
        if purge_source and source_event_id is not None:
            source_event_id = int(source_event_id)
            purged.update(
                {
                    "jobs_redacted": 0,
                    "event_chunks_deleted": 0,
                    "events_deleted": 0,
                    "events_redacted": 0,
                    "event_chunks_redacted": 0,
                }
            )
            purged["observations"] += self._delete_count(
                "DELETE FROM observations WHERE event_id = ?",
                (source_event_id,),
            )
            purged["jobs_redacted"] = self._redact_job_payloads_for_event(
                source_event_id
            )
            shared = self._conn.execute(
                "SELECT COUNT(*) AS n FROM facts "
                "WHERE source_event_id = ? AND id <> ?",
                (source_event_id, fact_id),
            ).fetchone()["n"]
            if shared:
                # Another fact still cites this event: keep the event row for
                # referential integrity, but remove its raw content from the
                # event and chunk tables (triggers update FTS).
                redacted_hash = content_hash("[REDACTED]")
                purged["events_redacted"] = self._delete_count(
                    "UPDATE events SET content = ?, content_hash = ? WHERE id = ?",
                    ("[REDACTED]", redacted_hash, source_event_id),
                )
                purged["event_chunks_redacted"] = self._delete_count(
                    "UPDATE event_chunks SET content = ?, content_hash = ? "
                    "WHERE event_id = ?",
                    ("[REDACTED]", redacted_hash, source_event_id),
                )
            else:
                purged["event_chunks_deleted"] = self._delete_count(
                    "DELETE FROM event_chunks WHERE event_id = ?",
                    (source_event_id,),
                )
                purged["events_deleted"] = self._delete_count(
                    "DELETE FROM events WHERE id = ?", (source_event_id,)
                )
        purged["facts"] = self._delete_count(
            "DELETE FROM facts WHERE id = ?", (fact_id,)
        )
        if purged.get("event_chunks_deleted") or purged.get("events_deleted"):
            self._turn_vector_cache.invalidate()
            self._turn_metadata_cache.invalidate()
        return purged

    # -- v20 stage reports and gated session learnings ---------------------

    def record_pipeline_run(
        self,
        *,
        kind: str,
        stage: str,
        status: str,
        reason: str = "",
        items_in: int = 0,
        items_out: int = 0,
        llm_calls: int = 0,
        duration_ms: float = 0.0,
        watermark: str = "",
        run_id: int | None = None,
        session_id: str = "",
        scope_id: str = "",
        workspace_id: str = "hermes",
        peer_id: str = "local-user",
        details: dict[str, Any] | None = None,
    ) -> int:
        now = utc_now()
        with self._lock, self._conn:
            cursor = self._conn.execute(
                """
                INSERT INTO pipeline_runs (
                    kind, stage, status, reason, items_in, items_out, llm_calls,
                    duration_ms, watermark, run_id, session_id, scope_id,
                    workspace_id, peer_id, details, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    str(kind),
                    str(stage),
                    str(status),
                    str(reason or "")[:1000],
                    max(0, int(items_in)),
                    max(0, int(items_out)),
                    max(0, int(llm_calls)),
                    max(0.0, float(duration_ms)),
                    str(watermark or ""),
                    int(run_id) if run_id is not None else None,
                    str(session_id or ""),
                    str(scope_id or ""),
                    str(workspace_id or "hermes"),
                    str(peer_id or "local-user"),
                    json.dumps(details or {}, ensure_ascii=False, sort_keys=True),
                    now,
                ),
            )
        return int(cursor.lastrowid)

    def recent_pipeline_runs(
        self, *, limit: int = 20, kind: str = ""
    ) -> list[dict[str, Any]]:
        limit = max(1, min(int(limit), 200))
        sql = "SELECT * FROM pipeline_runs"
        params: list[Any] = []
        if kind:
            sql += " WHERE kind = ?"
            params.append(str(kind))
        sql += " ORDER BY id DESC LIMIT ?"
        params.append(limit)
        with self._lock:
            rows = self._conn.execute(sql, tuple(params)).fetchall()
        result: list[dict[str, Any]] = []
        for row in rows:
            item = dict(row)
            try:
                item["details"] = json.loads(str(item.get("details") or "{}"))
            except (TypeError, ValueError):
                item["details"] = {}
            result.append(item)
        return result

    def pipeline_summary(self, *, limit: int = 50) -> dict[str, Any]:
        runs = self.recent_pipeline_runs(limit=limit)
        by_kind: dict[str, dict[str, Any]] = {}
        for run in runs:
            kind = str(run.get("kind") or "unknown")
            item = by_kind.setdefault(
                kind,
                {
                    "last_status": "",
                    "last_reason": "",
                    "last_trigger_reason": "",
                    "last_at": "",
                    "completed": 0,
                    "skipped": 0,
                    "already_completed": 0,
                    "errored": 0,
                },
            )
            if not item["last_at"]:
                item["last_status"] = str(run.get("status") or "")
                item["last_reason"] = str(run.get("reason") or "")
                item["last_at"] = str(run.get("created_at") or "")
                details = run.get("details")
                if isinstance(details, dict):
                    item["last_trigger_reason"] = str(
                        details.get("trigger_reason") or ""
                    )
            status = str(run.get("status") or "")
            if status in item:
                item[status] += 1
        return {"runs": runs, "by_kind": by_kind}

    def add_session_learning(
        self,
        *,
        session_id: str,
        text: str,
        content_hash: str,
        watermark: str,
        turn_ids: Sequence[int] | None = None,
        source_event_id: int | None = None,
        evidence_summary: str = "",
        helpfulness: float = 0.5,
        status: str = "candidate",
        peer_id: str = "local-user",
        workspace_id: str = "hermes",
        scope_id: str = "",
        fact_id: int | None = None,
        resolution_reason: str = "",
    ) -> dict[str, Any]:
        status = status if status in {
            "session_only", "candidate", "accepted", "durable", "rejected"
        } else "candidate"
        now = utc_now()
        with self._lock, self._conn:
            existing = self._conn.execute(
                "SELECT * FROM session_learnings WHERE session_id = ? "
                "AND watermark = ? AND content_hash = ?",
                (str(session_id), str(watermark), str(content_hash)),
            ).fetchone()
            if existing is not None:
                return {**dict(existing), "status": str(existing["status"]), "duplicate": True}
            cursor = self._conn.execute(
                """
                INSERT INTO session_learnings (
                    session_id, peer_id, workspace_id, scope_id, text,
                    content_hash, turn_ids, source_event_id, evidence_summary,
                    helpfulness, watermark, status, fact_id, resolution_reason,
                    created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    str(session_id),
                    str(peer_id or "local-user"),
                    str(workspace_id or "hermes"),
                    str(scope_id or ""),
                    str(text).strip(),
                    str(content_hash),
                    json.dumps([int(item) for item in (turn_ids or [])]),
                    int(source_event_id) if source_event_id is not None else None,
                    str(evidence_summary or "")[:1000],
                    max(0.0, min(1.0, float(helpfulness))),
                    str(watermark),
                    status,
                    int(fact_id) if fact_id is not None else None,
                    str(resolution_reason or "")[:500],
                    now,
                    now,
                ),
            )
        return {
            "id": int(cursor.lastrowid),
            "session_id": str(session_id),
            "text": str(text).strip(),
            "status": status,
            "watermark": str(watermark),
            "duplicate": False,
        }

    def list_session_learnings(
        self,
        *,
        status: str = "",
        session_id: str = "",
        limit: int = 50,
        peer_id: str = "",
        workspace_id: str = "",
        scope_id: str = "",
        scope_ids: Sequence[str] | None = None,
        all_scopes: bool = False,
    ) -> list[dict[str, Any]]:
        limit = max(1, min(int(limit), MAX_LIST_LIMIT))
        sql = "SELECT * FROM session_learnings WHERE 1=1"
        params: list[Any] = []
        if status:
            sql += " AND status = ?"
            params.append(str(status))
        if session_id:
            sql += " AND session_id = ?"
            params.append(str(session_id))
        if peer_id:
            sql += " AND peer_id = ?"
            params.append(str(peer_id))
        if workspace_id:
            sql += " AND workspace_id = ?"
            params.append(str(workspace_id))
        scope_sql, scope_params = _scope_predicate(
            "scope_id", scope_id=scope_id, scope_ids=scope_ids, all_scopes=all_scopes
        )
        sql += scope_sql
        params.extend(scope_params)
        sql += " ORDER BY id DESC LIMIT ?"
        params.append(limit)
        with self._lock:
            rows = self._conn.execute(sql, tuple(params)).fetchall()
        result: list[dict[str, Any]] = []
        for row in rows:
            item = dict(row)
            try:
                item["turn_ids"] = json.loads(str(item.get("turn_ids") or "[]"))
            except (TypeError, ValueError):
                item["turn_ids"] = []
            result.append(item)
        return result

    def count_session_learnings(
        self,
        *,
        status: str = "",
        peer_id: str = "",
        workspace_id: str = "",
        scope_id: str = "",
        scope_ids: Sequence[str] | None = None,
        all_scopes: bool = False,
    ) -> int:
        """Count session learnings with ``list_session_learnings`` filters."""

        sql = "SELECT COUNT(*) AS n FROM session_learnings WHERE 1=1"
        params: list[Any] = []
        if status:
            sql += " AND status = ?"
            params.append(str(status))
        if peer_id:
            sql += " AND peer_id = ?"
            params.append(str(peer_id))
        if workspace_id:
            sql += " AND workspace_id = ?"
            params.append(str(workspace_id))
        scope_sql, scope_params = _scope_predicate(
            "scope_id", scope_id=scope_id, scope_ids=scope_ids, all_scopes=all_scopes
        )
        sql += scope_sql
        params.extend(scope_params)
        with self._lock:
            row = self._conn.execute(sql, tuple(params)).fetchone()
        return int(row["n"]) if row is not None else 0

    def get_session_learning(self, learning_id: int) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM session_learnings WHERE id = ?",
                (int(learning_id),),
            ).fetchone()
        if row is None:
            return None
        item = dict(row)
        try:
            item["turn_ids"] = json.loads(str(item.get("turn_ids") or "[]"))
        except (TypeError, ValueError):
            item["turn_ids"] = []
        return item

    def update_session_learning(
        self,
        learning_id: int,
        *,
        status: str | None = None,
        fact_id: int | None = None,
        resolution_reason: str = "",
        resolved_by: str = "",
    ) -> dict[str, Any]:
        now = utc_now()
        with self._lock, self._conn:
            self._conn.execute(
                """
                UPDATE session_learnings SET
                    status = COALESCE(?, status),
                    fact_id = COALESCE(?, fact_id),
                    resolution_reason = CASE WHEN ? != '' THEN ? ELSE resolution_reason END,
                    resolved_by = CASE WHEN ? != '' THEN ? ELSE resolved_by END,
                    resolved_at = CASE WHEN ? != '' THEN ? ELSE resolved_at END,
                    updated_at = ?
                WHERE id = ?
                """,
                (
                    status,
                    int(fact_id) if fact_id is not None else None,
                    str(resolution_reason or ""),
                    str(resolution_reason or ""),
                    str(resolved_by or ""),
                    str(resolved_by or ""),
                    str(resolved_by or ""),
                    now,
                    now,
                    int(learning_id),
                ),
            )
        return self.get_session_learning(learning_id) or {}

    def promote_session_learning(
        self,
        learning_id: int,
        *,
        resolved_by: str = "local-user",
        resolution_reason: str = "",
        evolution_config: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        learning = self.get_session_learning(learning_id)
        if learning is None:
            raise ValueError(f"session learning {learning_id} not found")
        status = str(learning.get("status") or "")
        if status == "rejected":
            raise ValueError("rejected session learning cannot be promoted")
        if status == "durable" and learning.get("fact_id") is not None:
            return {"status": "durable", "learning": learning}
        if status == "session_only":
            self.update_session_learning(
                int(learning_id), status="candidate", resolved_by="system"
            )
            learning = self.get_session_learning(int(learning_id)) or learning
        self.update_session_learning(
            int(learning_id),
            status="accepted",
            resolved_by=resolved_by or "local-user",
            resolution_reason=resolution_reason or "approved for promotion",
        )
        category = (
            "user_pref"
            if re.search(
                r"(?i)(prefer|always|never|favorite|preferensi|kebiasaan)",
                str(learning.get("text") or ""),
            )
            else "general"
        )
        fact = self.add_fact(
            str(learning.get("text") or ""),
            category=category,
            importance=max(0.5, min(1.0, float(learning.get("helpfulness") or 0.6))),
            confidence=max(0.5, min(1.0, float(learning.get("helpfulness") or 0.6))),
            trust=max(0.5, min(1.0, float(learning.get("helpfulness") or 0.6))),
            source="session-learning",
            source_event_id=learning.get("source_event_id"),
            source_session_id=str(learning.get("session_id") or ""),
            peer_id=str(learning.get("peer_id") or "local-user"),
            workspace_id=str(learning.get("workspace_id") or "hermes"),
            scope_id=str(learning.get("scope_id") or ""),
            trust_tier="agent_extracted",
            evolution_config=(
                evolution_config if evolution_config is not None else {}
            ),
        )
        updated = self.update_session_learning(
            int(learning_id),
            status="durable",
            fact_id=int(fact.get("id") or 0) or None,
            resolution_reason=resolution_reason or "approved",
            resolved_by=resolved_by or "local-user",
        )
        return {"status": "durable", "fact": fact, "learning": updated}

    def reject_session_learning(
        self,
        learning_id: int,
        *,
        resolved_by: str = "local-user",
        resolution_reason: str = "",
    ) -> dict[str, Any]:
        updated = self.update_session_learning(
            int(learning_id),
            status="rejected",
            resolution_reason=resolution_reason or "rejected",
            resolved_by=resolved_by or "local-user",
        )
        return {"status": "rejected", "learning": updated}

    def session_learning_stats(self) -> dict[str, int]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT status, COUNT(*) AS n FROM session_learnings GROUP BY status"
            ).fetchall()
        return {str(row["status"]): int(row["n"]) for row in rows}

    def get_session_learning_watermark(
        self,
        session_id: str,
        *,
        peer_id: str = "local-user",
        workspace_id: str = "hermes",
        scope_id: str = "",
    ) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM session_learning_watermarks WHERE session_id = ? "
                "AND peer_id = ? AND workspace_id = ? AND scope_id = ?",
                (str(session_id), str(peer_id), str(workspace_id), str(scope_id or "")),
            ).fetchone()
        return dict(row) if row is not None else None

    def set_session_learning_watermark(
        self,
        session_id: str,
        watermark: str,
        *,
        last_event_id: int | None = None,
        peer_id: str = "local-user",
        workspace_id: str = "hermes",
        scope_id: str = "",
    ) -> None:
        now = utc_now()
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT INTO session_learning_watermarks (
                    session_id, peer_id, workspace_id, scope_id, watermark,
                    last_event_id, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(session_id, peer_id, workspace_id, scope_id)
                DO UPDATE SET watermark = excluded.watermark,
                    last_event_id = excluded.last_event_id,
                    updated_at = excluded.updated_at
                """,
                (
                    str(session_id),
                    str(peer_id or "local-user"),
                    str(workspace_id or "hermes"),
                    str(scope_id or ""),
                    str(watermark),
                    int(last_event_id) if last_event_id is not None else None,
                    now,
                ),
            )

    def record_conflict_resolution(
        self,
        *,
        fact_id: int | None,
        conflicting_fact_id: int | None = None,
        resolution: str = "resolved",
        reason: str = "",
        resolved_by: str = "local-user",
    ) -> int:
        now = utc_now()
        with self._lock, self._conn:
            cursor = self._conn.execute(
                """
                INSERT INTO conflict_resolutions (
                    fact_id, conflicting_fact_id, resolution, reason,
                    resolved_by, resolved_at, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    int(fact_id) if fact_id is not None else None,
                    int(conflicting_fact_id) if conflicting_fact_id is not None else None,
                    str(resolution or "resolved"),
                    str(reason or "")[:1000],
                    str(resolved_by or "local-user"),
                    now,
                    now,
                ),
            )
        return int(cursor.lastrowid)

    def conflict_resolutions_for_fact(self, fact_id: int) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM conflict_resolutions WHERE fact_id = ? "
                "OR conflicting_fact_id = ? ORDER BY id DESC",
                (int(fact_id), int(fact_id)),
            ).fetchall()
        result = []
        for row in rows:
            item = dict(row)
            item["resolution_reason"] = str(item.get("reason") or "")
            result.append(item)
        return result

    def get_meta(self, key: str, default: str = "") -> str:
        with self._lock:
            row = self._conn.execute(
                "SELECT value FROM meta WHERE key = ?", (str(key),)
            ).fetchone()
        return str(row["value"]) if row is not None else default

    def dream_cursor(self) -> int:
        try:
            return int(self.get_meta("dream_cursor_fact_id", "0") or 0)
        except (TypeError, ValueError):
            return 0

    def record_dream_run(
        self,
        *,
        mode: str,
        scope_id: str = "",
        facts_scanned: int = 0,
        links_created: int = 0,
        links_reinforced: int = 0,
        links_pruned: int = 0,
        conflicts_queued: int = 0,
        stale_candidates: int = 0,
        cursor_before: int = 0,
        cursor_after: int = 0,
        status: str = "ok",
        error: str = "",
        advance_cursor: bool = False,
    ) -> int:
        now = utc_now()
        with self._lock, self._conn:
            if advance_cursor and status == "ok":
                self._conn.execute(
                    "INSERT OR REPLACE INTO meta (key, value) VALUES (?, ?)",
                    ("dream_cursor_fact_id", str(max(0, int(cursor_after)))),
                )
                self._conn.execute(
                    "INSERT OR REPLACE INTO meta (key, value) VALUES (?, ?)",
                    ("dream_last_run_at", now),
                )
            cursor = self._conn.execute(
                """
                INSERT INTO dream_runs (
                    mode, scope_id, facts_scanned, links_created,
                    links_reinforced, links_pruned, conflicts_queued,
                    stale_candidates, cursor_before, cursor_after, status,
                    error, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    str(mode),
                    str(scope_id),
                    int(facts_scanned),
                    int(links_created),
                    int(links_reinforced),
                    int(links_pruned),
                    int(conflicts_queued),
                    int(stale_candidates),
                    int(cursor_before),
                    int(cursor_after),
                    str(status),
                    redact_secrets(str(error or ""))[:500] or None,
                    now,
                ),
            )
        return int(cursor.lastrowid)

    def record_consolidation_start(
        self, *, peer_id: str = "local-user", workspace_id: str = "hermes"
    ) -> int:
        now = utc_now()
        with self._lock, self._conn:
            cursor = self._conn.execute(
                "INSERT INTO consolidation_runs "
                "(started_at, status, peer_id, workspace_id) VALUES (?, 'running', ?, ?)",
                (now, str(peer_id or "local-user"), str(workspace_id or "hermes")),
            )
        return int(cursor.lastrowid)

    def finish_consolidation_run(
        self,
        run_id: int,
        *,
        status: str = "ok",
        facts_scanned: int = 0,
        clusters: int = 0,
        merged: int = 0,
        superseded: int = 0,
        decayed: int = 0,
        representations: int = 0,
        details: dict[str, Any] | None = None,
        error: str = "",
    ) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                """
                UPDATE consolidation_runs SET
                    finished_at = ?, status = ?, facts_scanned = ?, clusters = ?,
                    merged = ?, superseded = ?, decayed = ?, representations = ?,
                    details = ?, error = ?
                WHERE id = ?
                """,
                (
                    utc_now(),
                    str(status),
                    int(facts_scanned),
                    int(clusters),
                    int(merged),
                    int(superseded),
                    int(decayed),
                    int(representations),
                    json.dumps(
                        _redact_json_value(details or {}),
                        ensure_ascii=False,
                    ),
                    redact_secrets(str(error or ""))[:2000],
                    int(run_id),
                ),
            )

    def latest_consolidation_run(
        self, *, peer_id: str = "", workspace_id: str = ""
    ) -> dict[str, Any] | None:
        sql = "SELECT * FROM consolidation_runs WHERE 1=1"
        params: list[Any] = []
        if peer_id:
            sql += " AND peer_id = ?"
            params.append(str(peer_id))
        if workspace_id:
            sql += " AND workspace_id = ?"
            params.append(str(workspace_id))
        sql += " ORDER BY id DESC LIMIT 1"
        with self._lock:
            row = self._conn.execute(sql, tuple(params)).fetchone()
        return dict(row) if row is not None else None

    def save_representation(
        self,
        peer_id: str,
        text: str,
        *,
        model: str = "deterministic",
        source_run_id: int | None = None,
        workspace_id: str = "hermes",
        scope_id: str = "",
        keep: int = 10,
    ) -> dict[str, Any]:
        clean = redact_for_storage(text, field="representation text")
        if not clean:
            raise ValueError("representation text is empty")
        peer = str(peer_id or "local-user")
        workspace = str(workspace_id or "hermes")
        scope = str(scope_id or "")
        now = utc_now()
        with self._lock, self._conn:
            latest = self._conn.execute(
                "SELECT id, version, text, model FROM representations "
                "WHERE peer_id = ? AND workspace_id = ? AND scope_id = ? "
                "ORDER BY version DESC LIMIT 1",
                (peer, workspace, scope),
            ).fetchone()
            if latest is not None and str(latest["text"] or "") == clean:
                return {
                    "status": "unchanged",
                    "id": int(latest["id"]),
                    "peer_id": peer,
                    "workspace_id": workspace,
                    "scope_id": scope,
                    "version": int(latest["version"]),
                    "model": str(latest["model"] or "deterministic"),
                    "text": clean,
                }
            row = self._conn.execute(
                "SELECT COALESCE(MAX(version), 0) AS v FROM representations "
                "WHERE peer_id = ?",
                (peer,),
            ).fetchone()
            version = int(row["v"]) + 1
            cursor = self._conn.execute(
                "INSERT INTO representations "
                "(peer_id, workspace_id, scope_id, version, text, model, "
                "source_run_id, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    peer,
                    workspace,
                    scope,
                    version,
                    clean,
                    str(model or "deterministic"),
                    int(source_run_id) if source_run_id is not None else None,
                    now,
                ),
            )
            self._conn.execute(
                "DELETE FROM representations "
                "WHERE peer_id = ? AND workspace_id = ? AND scope_id = ? AND id NOT IN ("
                "  SELECT id FROM representations "
                "  WHERE peer_id = ? AND workspace_id = ? AND scope_id = ? "
                "  ORDER BY version DESC LIMIT ?"
                ")",
                (peer, workspace, scope, peer, workspace, scope, max(1, int(keep))),
            )
        return {
            "id": int(cursor.lastrowid),
            "peer_id": peer,
            "workspace_id": workspace,
            "scope_id": scope,
            "version": version,
            "text": clean,
        }

    def latest_representation(
        self,
        *,
        peer_id: str = "local-user",
        workspace_id: str = "hermes",
        scope_id: str = "",
        scope_ids: Sequence[str] | None = None,
        all_scopes: bool = False,
    ) -> dict[str, Any] | None:
        sql = (
            "SELECT * FROM representations WHERE peer_id = ? AND workspace_id = ?"
        )
        params: list[Any] = [
            str(peer_id or "local-user"),
            str(workspace_id or "hermes"),
        ]
        if scope_ids is None and not all_scopes:
            scope_ids = [str(scope_id or "")]
        scope_sql, scope_params = _scope_predicate(
            "scope_id",
            scope_id=scope_id,
            scope_ids=scope_ids,
            all_scopes=all_scopes,
        )
        sql += scope_sql
        params.extend(scope_params)
        sql += " ORDER BY version DESC LIMIT 1"
        with self._lock:
            row = self._conn.execute(sql, tuple(params)).fetchone()
        return dict(row) if row is not None else None

    def has_pending_job(self, kind: str) -> bool:
        with self._lock:
            row = self._conn.execute(
                "SELECT 1 FROM jobs WHERE kind = ? AND status IN ('queued','running') LIMIT 1",
                (str(kind),),
            ).fetchone()
        return row is not None

    def has_queued_job(self, kind: str) -> bool:
        with self._lock:
            row = self._conn.execute(
                "SELECT 1 FROM jobs WHERE kind = ? AND status = 'queued' LIMIT 1",
                (str(kind),),
            ).fetchone()
        return row is not None

    def has_pending_job_payload(
        self, kind: str, key: str, value: Any
    ) -> bool:
        """Whether a queued/running job of *kind* carries ``key == value``."""

        clean_key = str(key or "")
        if not clean_key.replace("_", "").isalnum():
            return False
        path = f'$."{clean_key}"'
        with self._lock:
            row = self._conn.execute(
                "SELECT 1 FROM jobs WHERE kind = ? "
                "AND status IN ('queued', 'running') "
                "AND json_extract(payload, ?) = ? LIMIT 1",
                (str(kind), path, value),
            ).fetchone()
        return row is not None

    # -- raw turn log ------------------------------------------------------

    def archive_turn(
        self,
        session_id: str,
        user_content: str,
        assistant_content: str,
        *,
        turn_id: str | None = None,
        peer_id: str = "local-user",
        workspace_id: str = "hermes",
        scope_id: str = "",
    ) -> int:
        turn = turn_id or uuid.uuid4().hex
        rows: list[tuple[str, str, str, str, str, str, str, str, str, str]] = []
        now = utc_now()
        for role, content in (
            ("user", user_content),
            ("assistant", assistant_content),
        ):
            text = redact_secrets(normalize_text(content))
            if not text:
                continue
            rows.append(
                (
                    session_id,
                    turn,
                    role,
                    text,
                    content_hash(text),
                    str(peer_id or "local-user"),
                    str(workspace_id or "hermes"),
                    str(scope_id or ""),
                    "turn",
                    now,
                )
            )
        return self._insert_events(rows)

    def archive_events(
        self,
        session_id: str,
        messages: Iterable[dict[str, Any]],
        *,
        turn_id: str | None = None,
        peer_id: str = "local-user",
        workspace_id: str = "hermes",
        scope_id: str = "",
        source: str = "turn",
    ) -> int:
        turn = turn_id or uuid.uuid4().hex
        now = utc_now()
        rows: list[tuple[str, str, str, str, str, str, str, str, str, str]] = []
        for index, message in enumerate(messages or []):
            if not isinstance(message, dict):
                continue
            role = str(message.get("role") or "unknown")[:32]
            if role not in {"user", "assistant"}:
                continue
            text = redact_secrets(normalize_text(_message_text(message.get("content"))))
            if not text:
                continue
            rows.append(
                (
                    session_id,
                    f"{turn}:{index}",
                    role,
                    text,
                    content_hash(text),
                    str(peer_id or "local-user"),
                    str(workspace_id or "hermes"),
                    str(scope_id or ""),
                    str(source or "turn"),
                    now,
                )
            )
        return self._insert_events(rows)

    def _recent_duplicate(
        self,
        session_id: str,
        role: str,
        digest: str,
        peer_id: str,
        workspace_id: str = "hermes",
        scope_id: str = "",
        *,
        window_seconds: int = 60,
    ) -> bool:
        cutoff = (
            datetime.now(timezone.utc) - timedelta(seconds=max(0, window_seconds))
        ).isoformat(timespec="seconds")
        row = self._conn.execute(
            "SELECT id FROM events WHERE session_id = ? AND role = ? "
            "AND content_hash = ? AND peer_id = ? AND workspace_id = ? "
            "AND scope_id = ? AND created_at >= ? ORDER BY id DESC LIMIT 1",
            (session_id, role, digest, peer_id, workspace_id, scope_id, cutoff),
        ).fetchone()
        return row is not None

    def _insert_events(
        self, rows: Iterable[tuple[str, str, str, str, str, str, str, str, str, str]]
    ) -> int:
        inserted = 0
        with self._lock, self._conn:
            for row in rows:
                (
                    session_id,
                    turn_id,
                    role,
                    text,
                    digest,
                    peer_id,
                    workspace_id,
                    scope_id,
                    source,
                    created,
                ) = row
                text = redact_secrets(normalize_text(text))
                if not text:
                    continue
                digest = content_hash(text)
                is_checkpoint = source == "checkpoint" or str(turn_id).startswith(
                    ("state:", "pre-compress")
                )
                # Gateway restarts replay a turn with a fresh turn_id.  Do not
                # archive the same content twice within a short window.
                if not is_checkpoint and self._recent_duplicate(
                    session_id, role, digest, peer_id, workspace_id, scope_id
                ):
                    continue
                if is_checkpoint:
                    # A compression snapshot is a copy of an earlier transcript,
                    # not a new turn.  Skip it if the same content already exists
                    # in this session, even when the snapshot has a new turn_id.
                    cursor = self._conn.execute(
                        """
                        INSERT INTO events (
                            session_id, turn_id, role, content, content_hash, peer_id,
                            workspace_id, scope_id, source, created_at
                        )
                        SELECT ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
                        WHERE NOT EXISTS (
                            SELECT 1 FROM events
                            WHERE session_id = ? AND role = ? AND content_hash = ?
                        )
                        """,
                        (
                            session_id,
                            turn_id,
                            role,
                            text,
                            digest,
                            peer_id,
                            workspace_id,
                            scope_id,
                            source,
                            created,
                            session_id,
                            role,
                            digest,
                        ),
                    )
                else:
                    cursor = self._conn.execute(
                        """
                        INSERT OR IGNORE INTO events (
                            session_id, turn_id, role, content, content_hash, peer_id,
                            workspace_id, scope_id, source, created_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        row,
                    )
                if cursor.rowcount > 0:
                    inserted += 1
                    event_id = int(cursor.lastrowid)
                    self._conn.execute(
                        "UPDATE events SET "
                        "occurred_at = COALESCE(occurred_at, ?), "
                        "learned_at = COALESCE(learned_at, ?) "
                        "WHERE id = ?",
                        (created, utc_now(), event_id),
                    )
                    if source == "turn" and not is_checkpoint:
                        self._index_event_chunks(
                            event_id,
                            session_id,
                            role,
                            text,
                            created,
                        )
        return inserted

    def _index_event_chunks(
        self,
        event_id: int,
        session_id: str,
        role: str,
        content: str,
        created_at: str,
    ) -> int:
        chunks = build_event_chunks(
            {
                "id": event_id,
                "session_id": session_id,
                "role": role,
                "content": content,
                "created_at": created_at,
                "source": "turn",
            }
        )
        if not chunks:
            return 0
        inserted = 0
        for chunk in chunks:
            cursor = self._conn.execute(
                """
                INSERT OR IGNORE INTO event_chunks (
                    event_id, session_id, chunk_index, role, content,
                    created_at, content_hash, occurred_at, learned_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    chunk["event_id"],
                    chunk["session_id"],
                    chunk["chunk_index"],
                    chunk["role"],
                    chunk["content"],
                    chunk["created_at"],
                    chunk["content_hash"],
                    chunk["created_at"],
                    utc_now(),
                ),
            )
            if cursor.rowcount > 0:
                inserted += 1
        return inserted

    def index_session_turns(
        self,
        session_id: str,
        *,
        embedder: Any = None,
        embedding_model: str | None = None,
        limit: int | None = None,
        timeout: float | None = None,
        should_pause: Any = None,
    ) -> dict[str, Any]:
        """Index substantive turns for one session and optionally embed them."""
        sid = str(session_id or "").strip()
        if not sid:
            return {"status": "error", "error": "session_id is required"}
        sql = (
            "SELECT id, session_id, role, content, created_at, source "
            "FROM events WHERE session_id = ? AND source = 'turn' ORDER BY id"
        )
        params: list[Any] = [sid]
        if limit is not None:
            sql += " LIMIT ?"
            params.append(max(1, int(limit)))
        with self._lock:
            rows = self._conn.execute(sql, tuple(params)).fetchall()
        chunks_indexed = 0
        with self._lock, self._conn:
            for row in rows:
                chunks_indexed += self._index_event_chunks(
                    int(row["id"]),
                    str(row["session_id"]),
                    str(row["role"]),
                    str(row["content"]),
                    str(row["created_at"]),
                )
        result = {
            "status": "ok",
            "session_id": sid,
            "events": len(rows),
            "chunks_indexed": chunks_indexed,
            "embedded": 0,
        }
        if embedder is not None:
            embedded = self.backfill_turn_embeddings(
                embedder,
                session_id=sid,
                embedding_model=embedding_model,
                timeout=timeout,
                should_pause=should_pause,
            )
            result["embedded"] = int(embedded.get("embedded", 0))
            result["embedding_status"] = embedded.get("status", "ok")
        return result

    def backfill_turn_embeddings(
        self,
        embedder: Any,
        *,
        session_id: str | None = None,
        embedding_model: str | None = None,
        batch_size: int = 16,
        limit: int = 200,
        timeout: float | None = None,
        should_pause: Any = None,
        vector_format: str = VECTOR_FORMAT_FLOAT32,
    ) -> dict[str, Any]:
        """Embed pending turn chunks without blocking interactive recall."""
        batch_size = max(1, min(128, int(batch_size)))
        limit = max(1, int(limit))
        format_name = normalize_vector_format(vector_format)
        model_name = str(embedding_model or getattr(embedder, "model", "") or "")
        # Model-aware backfill: re-embed rows owned by a previous model instead
        # of only filling NULLs, so a model switch refreshes stale inline chunk
        # vectors rather than silently orphaning them.
        where = "(embedding IS NULL"
        params: list[Any] = []
        if model_name:
            where += " OR COALESCE(embedding_model, '') <> ?"
            params.append(model_name)
        where += ")"
        sql = f"SELECT id, content FROM event_chunks WHERE {where}"
        if session_id:
            sql += " AND session_id = ?"
            params.append(str(session_id))
        sql += " ORDER BY id LIMIT ?"
        params.append(limit)
        with self._lock:
            rows = self._conn.execute(sql, tuple(params)).fetchall()
            stale = 0
            if model_name:
                stale_row = self._conn.execute(
                    "SELECT COUNT(*) AS n FROM event_chunks "
                    "WHERE embedding IS NOT NULL "
                    "AND COALESCE(embedding_model, '') <> ?",
                    (model_name,),
                ).fetchone()
                stale = int(stale_row["n"] or 0) if stale_row is not None else 0
        if not rows:
            return {
                "status": "ok",
                "embedded": 0,
                "pending": 0,
                "stale_vectors": stale,
            }
        embedded = 0
        status = "ok"
        for start in range(0, len(rows), batch_size):
            if callable(should_pause) and should_pause():
                status = "paused"
                break
            batch = rows[start:start + batch_size]
            texts = [str(row["content"]) for row in batch]
            try:
                if timeout is not None:
                    vectors = embedder.embed(texts, timeout=timeout)
                else:
                    vectors = embedder.embed(texts)
            except Exception as exc:
                return {
                    "status": "error",
                    "embedded": embedded,
                    "error": f"{type(exc).__name__}: {exc}",
                }
            with self._lock:
                with self._conn:
                    for row, vector in zip(batch, vectors, strict=False):
                        if not vector:
                            continue
                        self._conn.execute(
                            "UPDATE event_chunks SET embedding = ?, "
                            "embedding_model = ?, embedding_dim = ? WHERE id = ?",
                            (
                                encode_vector(vector, format_name),
                                model_name,
                                len(vector),
                                int(row["id"]),
                            ),
                        )
                        embedded += 1
                self._turn_vector_cache.invalidate()
                self._turn_metadata_cache.invalidate()
        return {
            "status": status,
            "embedded": embedded,
            "pending": len(rows),
            "stale_vectors": stale,
        }

    def search_turn_chunks(
        self,
        query: str,
        *,
        query_vector: Sequence[float] | None = None,
        limit: int = 10,
        session_id: str = "",
        role: str = "",
        peer_id: str = "",
        workspace_id: str = "",
        scope_id: str = "",
        scope_ids: Sequence[str] | None = None,
        all_scopes: bool = False,
        embedding_model: str | None = None,
        min_match_score: float = 0.0,
        min_vector: float = 0.0,
        stats_out: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """Search selective turn chunks with BM25, vectors, and anchor boosts."""
        terms = query_terms(query)
        limit = max(1, min(int(limit), 100))
        candidates: dict[int, dict[str, Any]] = {}
        if terms:
            sql = """
                SELECT c.*, bm25(event_chunks_fts) AS bm25_rank
                FROM event_chunks_fts
                JOIN event_chunks c ON c.id = event_chunks_fts.rowid
                JOIN events e ON e.id = c.event_id
                WHERE event_chunks_fts MATCH ?
              AND NOT EXISTS (
                  SELECT 1 FROM deleted_sessions d
                  WHERE d.session_id = c.session_id
              )
            """
            params: list[Any] = [_fts_query(terms)]
            if session_id:
                sql += " AND c.session_id = ?"
                params.append(str(session_id))
            if role in {"user", "assistant"}:
                sql += " AND c.role = ?"
                params.append(role)
            if peer_id:
                sql += " AND e.peer_id = ?"
                params.append(str(peer_id))
            if workspace_id:
                sql += " AND e.workspace_id = ?"
                params.append(str(workspace_id))
            scope_sql, scope_params = _scope_predicate(
                "e.scope_id",
                scope_id=scope_id,
                scope_ids=scope_ids,
                all_scopes=all_scopes,
            )
            sql += scope_sql
            params.extend(scope_params)
            sql += " ORDER BY bm25_rank ASC LIMIT 100"
            with self._lock:
                rows = self._conn.execute(sql, tuple(params)).fetchall()
            for row in rows:
                candidates[int(row["id"])] = dict(row)
        if query_vector:
            filters = (
                " AND NOT EXISTS ("
                "SELECT 1 FROM deleted_sessions d "
                "WHERE d.session_id = c.session_id)"
            )
            params = []
            if embedding_model:
                filters += " AND c.embedding_model = ?"
                params.append(str(embedding_model))
            if session_id:
                filters += " AND c.session_id = ?"
                params.append(str(session_id))
            if role in {"user", "assistant"}:
                filters += " AND c.role = ?"
                params.append(role)
            if peer_id:
                filters += " AND e.peer_id = ?"
                params.append(str(peer_id))
            if workspace_id:
                filters += " AND e.workspace_id = ?"
                params.append(str(workspace_id))
            scope_sql, scope_params = _scope_predicate(
                "e.scope_id",
                scope_id=scope_id,
                scope_ids=scope_ids,
                all_scopes=all_scopes,
            )
            filters += scope_sql
            params.extend(scope_params)
            query_values = [float(value) for value in query_vector]
            vector_pool = max(40, int(limit) * 4)
            numpy = _optional_numpy()
            accelerated = False
            candidate_ids: list[int] = []
            if numpy is not None:

                def metadata_loader() -> list[Any] | None:
                    limit = self._turn_metadata_cache.max_rows + 1
                    with self._lock:
                        return self._conn.execute(
                            "SELECT c.id, c.session_id, c.role, c.embedding_model, "
                            "e.peer_id, e.workspace_id, e.scope_id "
                            "FROM event_chunks c "
                            "JOIN events e ON e.id = c.event_id "
                            "WHERE c.embedding IS NOT NULL "
                            "ORDER BY c.id LIMIT ?",
                            (limit,),
                        ).fetchall()

                metadata_snapshot = self._turn_metadata_cache.get_or_build(
                    metadata_loader
                )
                if metadata_snapshot is not None:
                    try:
                        with self._lock:
                            deleted_rows = self._conn.execute(
                                "SELECT session_id FROM deleted_sessions"
                            ).fetchall()
                        deleted_sessions = [
                            str(row["session_id"]) for row in deleted_rows
                        ]
                    except sqlite3.Error:
                        metadata_snapshot = None
                        deleted_sessions = []
                    if metadata_snapshot is not None:
                        candidate_ids = metadata_snapshot.candidate_ids(
                            session_id=session_id,
                            role=role,
                            embedding_model=str(embedding_model or ""),
                            peer_id=peer_id,
                            workspace_id=workspace_id,
                            scope_id=scope_id,
                            scope_ids=scope_ids,
                            all_scopes=all_scopes,
                            deleted_session_ids=deleted_sessions,
                        ).tolist()
                if metadata_snapshot is None:
                    id_sql = (
                        "SELECT c.id FROM event_chunks c "
                        "JOIN events e ON e.id = c.event_id "
                        "WHERE c.embedding IS NOT NULL"
                    ) + filters
                    with self._lock:
                        id_rows = self._conn.execute(
                            id_sql, tuple(params)
                        ).fetchall()
                    candidate_ids = [int(row["id"]) for row in id_rows]
                if not candidate_ids:
                    accelerated = True
                else:
                    vector_key = ("event_chunks", len(query_values))
                    cache_warm = self._turn_vector_cache.has(vector_key)
                    metadata_total = (
                        metadata_snapshot.rows
                        if metadata_snapshot is not None
                        else 0
                    )
                    narrow_cold = bool(
                        metadata_snapshot is not None
                        and not cache_warm
                        and len(candidate_ids) * 4 < max(1, metadata_total)
                    )

                    def chunk_loader() -> tuple[list[str], Any] | None:
                        max_rows = (
                            self._turn_vector_cache.max_rows
                            or EVENT_CHUNK_VECTOR_MAX_ROWS
                        )
                        max_bytes = (
                            self._turn_vector_cache.max_bytes
                            or EVENT_CHUNK_VECTOR_MAX_BYTES
                        )
                        row_budget = min(
                            max_rows,
                            max(
                                1,
                                max_bytes // max(1, len(query_values) * 4),
                            ),
                        )
                        with self._lock:
                            count_row = self._conn.execute(
                                "SELECT COUNT(*) AS n FROM event_chunks "
                                "WHERE embedding IS NOT NULL"
                            ).fetchone()
                            count = (
                                int(count_row["n"] or 0)
                                if count_row is not None
                                else 0
                            )
                            if count > row_budget:
                                raise VectorCacheBudgetExceeded(
                                    "event chunk vector cache needs "
                                    f"{count} rows, budget is {row_budget}"
                                )
                            vector_rows = self._conn.execute(
                                "SELECT id, embedding, embedding_dim "
                                "FROM event_chunks WHERE embedding IS NOT NULL "
                                "LIMIT ?",
                                (row_budget,),
                            ).fetchall()
                        return build_vector_matrix(
                            vector_rows,
                            id_key="id",
                            blob_key="embedding",
                            dim_key="embedding_dim",
                            expected_dim=len(query_values),
                            strict=False,
                        )

                    cached_scores = None
                    existing_ids = {
                        int(fact_id) for fact_id in candidates
                    }
                    existing_candidate_ids: list[int] = []
                    if existing_ids:
                        existing_candidate_ids = [
                            int(owner_id)
                            for owner_id in candidate_ids
                            if int(owner_id) in existing_ids
                        ]
                    if not narrow_cold:
                        cached_scores = self._turn_vector_cache.search(
                            vector_key,
                            chunk_loader,
                            query_values,
                            candidate_ids=candidate_ids,
                            limit=vector_pool,
                        )
                    if cached_scores is not None:
                        accelerated = True
                        if existing_candidate_ids:
                            existing_scores = self._turn_vector_cache.search(
                                vector_key,
                                chunk_loader,
                                query_values,
                                candidate_ids=existing_candidate_ids,
                                limit=len(existing_candidate_ids),
                            )
                            if existing_scores:
                                for owner_id, score in existing_scores.items():
                                    existing = candidates.get(int(owner_id))
                                    if existing is not None and score > 0.0:
                                        existing["_vector_score"] = float(score)
                        if cached_scores:
                            top_ids = [int(owner_id) for owner_id in cached_scores]
                            placeholders = ",".join("?" for _ in top_ids)
                            meta_sql = (
                                "SELECT id, event_id, session_id, chunk_index, role, "
                                "content, created_at, occurred_at, learned_at, "
                                "embedding_model, embedding_dim, content_hash "
                                "FROM event_chunks WHERE id IN ("
                                + placeholders
                                + ")"
                            )
                            with self._lock:
                                meta_rows = self._conn.execute(
                                    meta_sql, tuple(top_ids)
                                ).fetchall()
                            rows_by_id = {
                                int(row["id"]): row for row in meta_rows
                            }
                            for row_id in top_ids:
                                score = cached_scores.get(str(row_id), 0.0)
                                row = rows_by_id.get(row_id)
                                if row is None or score <= 0.0:
                                    continue
                                item = dict(row)
                                existing = candidates.get(row_id)
                                if existing is not None:
                                    existing["_vector_score"] = score
                                else:
                                    item["_vector_score"] = score
                                    candidates[row_id] = item
            if not accelerated:
                if not candidate_ids:
                    id_sql = (
                        "SELECT c.id FROM event_chunks c "
                        "JOIN events e ON e.id = c.event_id "
                        "WHERE c.embedding IS NOT NULL"
                    ) + filters
                    with self._lock:
                        id_rows = self._conn.execute(
                            id_sql, tuple(params)
                        ).fetchall()
                    candidate_ids = [int(row["id"]) for row in id_rows]
                if candidate_ids:
                    batch_size = 512
                    best_rows: list[tuple[float, dict[str, Any]]] = []
                    query_array = (
                        numpy.asarray(query_values, dtype=numpy.float32)
                        if numpy is not None
                        else None
                    )
                    query_norm = (
                        float(numpy.linalg.norm(query_array))
                        if numpy is not None and query_array is not None
                        else 0.0
                    )
                    for start in range(0, len(candidate_ids), batch_size):
                        batch_ids = candidate_ids[start:start + batch_size]
                        placeholders = ",".join("?" for _ in batch_ids)
                        batch_sql = (
                            "SELECT id, event_id, session_id, chunk_index, role, "
                            "content, created_at, occurred_at, learned_at, "
                            "embedding_model, embedding_dim, content_hash, embedding "
                            "FROM event_chunks WHERE id IN ("
                            + placeholders
                            + ")"
                        )
                        with self._lock:
                            rows = self._conn.execute(
                                batch_sql, tuple(batch_ids)
                            ).fetchall()
                        if numpy is not None and query_array is not None:
                            valid_rows: list[Any] = []
                            vectors: list[Any] = []
                            for row in rows:
                                dim = int(row["embedding_dim"] or 0)
                                if dim and dim != len(query_values):
                                    continue
                                try:
                                    if is_container_vector_blob(row["embedding"]):
                                        vector = decode_vector_array(
                                            row["embedding"], len(query_values)
                                        )
                                        if vector is None:
                                            continue
                                    else:
                                        vector = numpy.frombuffer(
                                            row["embedding"], dtype=numpy.float32
                                        )
                                except Exception:
                                    continue
                                if int(vector.size) != len(query_values):
                                    continue
                                valid_rows.append(row)
                                vectors.append(vector)
                            if vectors:
                                matrix = numpy.vstack(vectors)
                                norms = (
                                    numpy.linalg.norm(matrix, axis=1) * query_norm
                                )
                                scores = numpy.zeros(
                                    len(valid_rows), dtype=numpy.float32
                                )
                                nonzero = norms > 0.0
                                if query_norm > 0.0:
                                    scores[nonzero] = (
                                        matrix[nonzero].dot(query_array)
                                        / norms[nonzero]
                                    )
                                for index, row in enumerate(valid_rows):
                                    score = max(0.0, float(scores[index]))
                                    if score <= 0.0:
                                        continue
                                    row_id = int(row["id"])
                                    existing = candidates.get(row_id)
                                    if existing is not None:
                                        existing["_vector_score"] = score
                                    else:
                                        best_rows.append((score, dict(row)))
                        else:
                            for row in rows:
                                item = dict(row)
                                try:
                                    vector = unpack_vector(
                                        item["embedding"],
                                        int(item.get("embedding_dim") or 0)
                                        or None,
                                    )
                                except Exception:
                                    continue
                                score = max(0.0, cosine(query_vector, vector))
                                if score <= 0.0:
                                    continue
                                row_id = int(item["id"])
                                existing = candidates.get(row_id)
                                if existing is not None:
                                    existing["_vector_score"] = score
                                else:
                                    best_rows.append((score, item))
                        if len(best_rows) > vector_pool:
                            best_rows.sort(
                                key=lambda pair: pair[0], reverse=True
                            )
                            best_rows = best_rows[:vector_pool]
                    best_rows.sort(key=lambda pair: pair[0], reverse=True)
                    for score, item in best_rows[:vector_pool]:
                        row_id = int(item["id"])
                        existing = candidates.get(row_id)
                        if existing is not None:
                            existing["_vector_score"] = score
                        else:
                            item["_vector_score"] = score
                            candidates[row_id] = item
        if not candidates:
            if stats_out is not None:
                stats_out.update(
                    {"candidates": 0, "passed": 0, "gate_dropped": 0, "top_score": 0.0}
                )
            return []
        candidate_count = len(candidates)
        max_bm25 = max(
            (
                abs(float(item["bm25_rank"]))
                for item in candidates.values()
                if item.get("bm25_rank") is not None
            ),
            default=0.0,
        )
        anchors = extract_query_anchors(
            query,
            [str(item.get("content") or "") for item in candidates.values()],
        )
        scored: list[dict[str, Any]] = []
        for item in candidates.values():
            bm25_score = 0.0
            if item.get("bm25_rank") is not None and max_bm25 > 0.0:
                bm25_score = min(1.0, abs(float(item["bm25_rank"])) / max_bm25)
            vector_score = float(item.get("_vector_score", 0.0))
            if query_vector and vector_score < float(min_vector):
                continue
            anchor_score = anchor_match_score(str(item.get("content") or ""), anchors)
            if query_vector:
                match_score = (
                    0.55 * vector_score + 0.30 * bm25_score + 0.15 * anchor_score
                )
            else:
                match_score = 0.70 * bm25_score + 0.30 * anchor_score
            if match_score < float(min_match_score):
                continue
            scored.append(
                {
                    "id": int(item["id"]),
                    "event_id": int(item["event_id"]),
                    "session_id": str(item["session_id"]),
                    "chunk_index": int(item["chunk_index"]),
                    "role": str(item["role"]),
                    "content": str(item["content"]),
                    "created_at": str(item["created_at"]),
                    "content_hash": str(item["content_hash"]),
                    "embedding_model": str(item.get("embedding_model") or ""),
                    "embedding_dim": int(item.get("embedding_dim") or 0),
                    "vector_score": round(vector_score, 6),
                    "bm25_score": round(bm25_score, 6),
                    "lexical_anchor_score": round(anchor_score, 6),
                    "match_score": round(match_score, 6),
                }
            )
        scored.sort(key=lambda row: row["match_score"], reverse=True)
        selected = scored[:limit]
        if stats_out is not None:
            stats_out.update(
                {
                    "candidates": candidate_count,
                    "passed": len(scored),
                    "gate_dropped": max(0, candidate_count - len(scored)),
                    "top_score": float(selected[0]["match_score"]) if selected else 0.0,
                }
            )
        return selected


    # -- portable export / import -----------------------------------------

    def _export_queries(
        self,
        *,
        scope_ids: Sequence[str] | None = None,
        all_scopes: bool = True,
        include_deleted: bool = False,
        include_learnings: bool = True,
        peer_id: str = "",
        workspace_id: str = "",
    ) -> list[tuple[str, str, list[Any]]]:
        """Return ordered export queries without materializing any rows."""

        now = utc_now()
        fact_scope_sql, fact_scope_params = _scope_predicate(
            "f.scope_id", scope_ids=scope_ids, all_scopes=all_scopes
        )
        fact_sql = (
            "SELECT f.id, f.category, f.peer_id, f.workspace_id, f.scope_id, "
            "f.text, f.keywords, f.importance, f.confidence, f.trust, "
            "f.valid_from, f.valid_to, f.superseded_by, f.supersede_reason, "
            "f.source, f.created_at, f.updated_at, f.occurred_at, f.learned_at, "
            "f.trust_tier, f.pinned, f.quarantine_reason, f.source_session_id, "
            "f.recorded_at, f.superseded_at, f.last_recalled_at, f.recall_count "
            "FROM facts f WHERE 1=1"
        )
        fact_params: list[Any] = []
        if not include_deleted:
            fact_sql += f" AND {_active_fact_sql('f')}"
            fact_params.append(now)
        if peer_id:
            fact_sql += " AND f.peer_id = ?"
            fact_params.append(str(peer_id))
        if workspace_id:
            fact_sql += " AND f.workspace_id = ?"
            fact_params.append(str(workspace_id))
        fact_sql += fact_scope_sql
        fact_params.extend(fact_scope_params)
        fact_sql += " ORDER BY f.id"

        link_scope_sql, link_scope_params = _scope_predicate(
            "scope_id", scope_ids=scope_ids, all_scopes=all_scopes
        )
        link_sql = "SELECT * FROM fact_links WHERE 1=1"
        link_params: list[Any] = []
        if not include_deleted:
            link_sql += " AND (valid_to IS NULL OR valid_to > ?)"
            link_params.append(now)
        if peer_id:
            link_sql += " AND peer_id = ?"
            link_params.append(str(peer_id))
        if workspace_id:
            link_sql += " AND workspace_id = ?"
            link_params.append(str(workspace_id))
        link_sql += link_scope_sql
        link_params.extend(link_scope_params)
        link_sql += " ORDER BY id"

        outcome_sql = (
            "SELECT o.* FROM fact_outcomes o JOIN facts f ON f.id = o.fact_id "
            "WHERE 1=1"
        )
        outcome_params: list[Any] = []
        if not include_deleted:
            outcome_sql += f" AND {_active_fact_sql('f')}"
            outcome_params.append(now)
        if peer_id:
            outcome_sql += " AND f.peer_id = ?"
            outcome_params.append(str(peer_id))
        if workspace_id:
            outcome_sql += " AND f.workspace_id = ?"
            outcome_params.append(str(workspace_id))
        outcome_sql += fact_scope_sql
        outcome_params.extend(fact_scope_params)
        outcome_sql += " ORDER BY o.fact_id"

        queries: list[tuple[str, str, list[Any]]] = [
            ("facts", fact_sql, fact_params),
            ("links", link_sql, link_params),
            ("outcomes", outcome_sql, outcome_params),
        ]
        if include_learnings:
            learning_scope_sql, learning_scope_params = _scope_predicate(
                "scope_id", scope_ids=scope_ids, all_scopes=all_scopes
            )
            learning_sql = "SELECT * FROM session_learnings WHERE 1=1"
            learning_params: list[Any] = []
            if peer_id:
                learning_sql += " AND peer_id = ?"
                learning_params.append(str(peer_id))
            if workspace_id:
                learning_sql += " AND workspace_id = ?"
                learning_params.append(str(workspace_id))
            learning_sql += learning_scope_sql
            learning_params.extend(learning_scope_params)
            learning_sql += " ORDER BY id"
            queries.append(("session_learnings", learning_sql, learning_params))
        return queries

    def iter_export_bundle(
        self,
        *,
        scope_ids: Sequence[str] | None = None,
        all_scopes: bool = True,
        include_deleted: bool = False,
        include_learnings: bool = True,
        peer_id: str = "",
        workspace_id: str = "",
    ) -> Iterator[tuple[str, dict[str, Any]]]:
        """Yield ``(kind, row)`` in deterministic export order."""

        queries = self._export_queries(
            scope_ids=scope_ids,
            all_scopes=all_scopes,
            include_deleted=include_deleted,
            include_learnings=include_learnings,
            peer_id=peer_id,
            workspace_id=workspace_id,
        )
        with self._lock:
            for kind, sql, params in queries:
                for row in self._conn.execute(sql, tuple(params)):
                    yield kind, dict(row)

    def export_counts(
        self,
        *,
        scope_ids: Sequence[str] | None = None,
        all_scopes: bool = True,
        include_deleted: bool = False,
        include_learnings: bool = True,
        peer_id: str = "",
        workspace_id: str = "",
    ) -> dict[str, int]:
        """Return exact record counts for the export header."""

        counts = {
            "facts": 0,
            "links": 0,
            "outcomes": 0,
            "session_learnings": 0,
        }
        with self._lock:
            for kind, sql, params in self._export_queries(
                scope_ids=scope_ids,
                all_scopes=all_scopes,
                include_deleted=include_deleted,
                include_learnings=include_learnings,
                peer_id=peer_id,
                workspace_id=workspace_id,
            ):
                counts[kind] = int(
                    self._conn.execute(
                        f"SELECT COUNT(*) FROM ({sql})", tuple(params)
                    ).fetchone()[0]
                )
        return counts

    def export_bundle(
        self,
        *,
        scope_ids: Sequence[str] | None = None,
        all_scopes: bool = True,
        include_deleted: bool = False,
        include_learnings: bool = True,
        peer_id: str = "",
        workspace_id: str = "",
    ) -> dict[str, list[dict[str, Any]]]:
        """Return portable fact/link/outcome/learning rows for export.

        Vectors are intentionally not exported: they are model- and
        machine-specific and can be rebuilt deterministically with reindex.
        """

        bundles: dict[str, list[dict[str, Any]]] = {
            "facts": [],
            "links": [],
            "outcomes": [],
            "session_learnings": [],
        }
        for kind, row in self.iter_export_bundle(
            scope_ids=scope_ids,
            all_scopes=all_scopes,
            include_deleted=include_deleted,
            include_learnings=include_learnings,
            peer_id=peer_id,
            workspace_id=workspace_id,
        ):
            bundles[kind].append(row)
        return bundles

    @staticmethod
    def _import_terms(text: Any) -> set[str]:
        terms = set(query_terms(text, 30))
        terms.discard("user")
        for raw in re.findall(r"[a-z0-9_]+", str(text or "").lower()):
            if raw in _NEGATIONS:
                terms.add(f"neg:{raw}")
        return terms

    def _import_similar_fact_locked(
        self,
        text: Any,
        category: str,
        scope_id: str,
        peer_id: str,
        workspace_id: str,
        *,
        threshold: float = 0.8,
    ) -> sqlite3.Row | None:
        """Deterministic lexical conflict probe used by portable import.

        Caller must hold ``self._lock``.  Only same-scope active facts are
        compared, so importing a cron/subagent scope never touches primary
        memory.
        """

        terms = self._import_terms(text)
        if not terms:
            return None
        rows = self._conn.execute(
            "SELECT id, text, category FROM facts WHERE valid_to IS NULL "
            "AND peer_id = ? AND workspace_id = ? AND scope_id = ? "
            "ORDER BY id DESC LIMIT 500",
            (str(peer_id), str(workspace_id), str(scope_id)),
        ).fetchall()
        for row in rows:
            other_text = str(row["text"] or "")
            if normalize_text(other_text) == normalize_text(text):
                continue
            other = self._import_terms(other_text)
            if not other:
                continue
            union = terms | other
            score = len(terms & other) / len(union) if union else 0.0
            if score >= float(threshold):
                return row
        return None

    def import_bundle(
        self,
        bundle: Mapping[str, Sequence[Mapping[str, Any]]],
        *,
        conflict_policy: str = "stage",
        scope_override: str = "",
        dry_run: bool = False,
        source: str = "portable-import",
        peer_id: str = "",
        workspace_id: str = "",
        evolution_config: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Import an exported bundle transactionally with explicit policies.

        Duplicate content is always skipped idempotently.  Conflicting imports
        default to ``stage`` (pending review) and never silently clobber an
        existing active fact.  ``dry_run`` rolls the transaction back after the
        full validation/conflict pass.
        """

        policy = str(conflict_policy or "stage").strip().lower()
        if policy not in {"skip", "stage", "overwrite"}:
            raise ValueError(
                f"unknown conflict policy {conflict_policy!r}; expected "
                "skip, stage, or overwrite"
            )
        override = str(scope_override or "").strip()
        now = utc_now()
        summary: dict[str, Any] = {
            "imported": 0,
            "skipped_duplicate": 0,
            "skipped_conflict": 0,
            "staged_conflict": 0,
            "links_restored": 0,
            "outcomes_restored": 0,
            "learnings_imported": 0,
            "learnings_skipped": 0,
            "errors": [],
        }
        id_map: dict[int, int] = {}
        pending_supersede: list[tuple[int, int]] = []
        stage_plan: list[dict[str, Any]] = []
        new_facts: list[tuple[int, str, str]] = []
        config_for_evolution = (
            evolution_config if evolution_config is not None else {}
        )
        facts = list(bundle.get("facts") or [])
        links = list(bundle.get("links") or [])
        outcomes = list(bundle.get("outcomes") or [])
        learnings = list(bundle.get("session_learnings") or [])

        def record_error(kind: str, export_id: Any, exc: Exception) -> None:
            summary["errors"].append(
                {
                    "record": kind,
                    "export_id": export_id,
                    "error": str(exc)[:300],
                }
            )

        self._lock.acquire()
        try:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                for index, record in enumerate(facts):
                    raw_id = record.get("export_id", record.get("id", index + 1))
                    try:
                        source_id = int(raw_id)
                    except (TypeError, ValueError):
                        source_id = index + 1
                    try:
                        text = redact_for_storage(
                            record.get("text"), field="imported fact"
                        )[:MAX_FACT_CHARS]
                        if not text:
                            raise ValueError("imported fact text is empty")
                        category = str(record.get("category") or "general").lower()
                        if category not in CATEGORIES:
                            category = "general"
                        rec_peer = (
                            str(peer_id or record.get("peer_id") or "local-user")
                            .strip()
                            or "local-user"
                        )
                        rec_ws = (
                            str(
                                workspace_id
                                or record.get("workspace_id")
                                or "hermes"
                            ).strip()
                            or "hermes"
                        )
                        rec_scope = (
                            override
                            if override
                            else str(record.get("scope_id") or "").strip()
                        )
                        valid_to = normalize_temporal_time(
                            record.get("valid_to"), date_end=True
                        ) if str(record.get("valid_to") or "").strip() else ""
                        duplicate_sql = (
                            "SELECT id FROM facts WHERE text = ? "
                            "AND peer_id = ? AND workspace_id = ? AND scope_id = ?"
                        )
                        if not valid_to:
                            # Active imports are idempotent against active
                            # rows; retired rows never block re-adding a fact.
                            duplicate_sql += " AND valid_to IS NULL"
                        duplicate_sql += " ORDER BY id DESC LIMIT 1"
                        duplicate = self._conn.execute(
                            duplicate_sql,
                            (text, rec_peer, rec_ws, rec_scope),
                        ).fetchone()
                        if duplicate is not None:
                            summary["skipped_duplicate"] += 1
                            id_map[source_id] = int(duplicate["id"])
                            continue
                        existing = None
                        if not valid_to:
                            existing = self._import_similar_fact_locked(
                                text, category, rec_scope, rec_peer, rec_ws
                            )
                        if existing is not None:
                            existing_id = int(existing["id"])
                            if policy == "skip":
                                summary["skipped_conflict"] += 1
                                continue
                            if policy == "stage":
                                stage_plan.append(
                                    {
                                        "text": text,
                                        "category": category,
                                        "peer_id": rec_peer,
                                        "workspace_id": rec_ws,
                                        "scope_id": rec_scope,
                                        "existing_id": existing_id,
                                        "source_id": source_id,
                                        "confidence": _clamp(
                                            record.get("confidence"), 0.0, 1.0, 0.7
                                        ),
                                        "trust": _clamp(
                                            record.get("trust"), 0.0, 1.0, 0.7
                                        ),
                                    }
                                )
                                continue
                            # overwrite: retire the conflicting active fact first.
                            self._conn.execute(
                                "UPDATE facts SET valid_to = ?, superseded_at = ?, "
                                "updated_at = ? WHERE id = ?",
                                (now, now, now, existing_id),
                            )
                        keywords = str(record.get("keywords") or "").strip()
                        if not keywords:
                            keywords = " ".join(
                                derive_keywords(text, category)
                            )
                        source_id_value = (
                            str(record.get("source") or "portable-import")[:80]
                        )
                        cursor = self._conn.execute(
                            "INSERT INTO facts ("
                            "category, peer_id, workspace_id, scope_id, text, "
                            "keywords, importance, confidence, trust, valid_from, "
                            "valid_to, superseded_by, supersede_reason, source, "
                            "created_at, updated_at, occurred_at, learned_at, "
                            "trust_tier, pinned, quarantine_reason, "
                            "source_session_id, recorded_at, superseded_at"
                            ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, ?, "
                            "?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                            (
                                category,
                                rec_peer,
                                rec_ws,
                                rec_scope,
                                text,
                                keywords,
                                _clamp(
                                    record.get("importance"), 0.0, 1.0, 0.6
                                ),
                                _clamp(record.get("confidence"), 0.0, 1.0, 0.7),
                                _clamp(record.get("trust"), 0.0, 1.0, 0.7),
                                normalize_temporal_time(record.get("valid_from"))
                                or now,
                                valid_to or None,
                                redact_secrets(
                                    str(record.get("supersede_reason") or "")
                                )[:500],
                                source_id_value,
                                str(record.get("created_at") or now),
                                str(record.get("updated_at") or now),
                                normalize_temporal_time(record.get("occurred_at"))
                                or "",
                                str(record.get("learned_at") or ""),
                                normalize_trust_tier(record.get("trust_tier")),
                                1
                                if str(record.get("pinned") or "").lower()
                                in {"1", "true"}
                                else 0,
                                redact_secrets(
                                    str(record.get("quarantine_reason") or "")
                                )[:500],
                                str(record.get("source_session_id") or ""),
                                str(record.get("recorded_at") or now),
                                str(record.get("superseded_at") or ""),
                            ),
                        )
                        new_id = int(cursor.lastrowid)
                        id_map[source_id] = new_id
                        summary["imported"] += 1
                        new_facts.append(
                            (
                                new_id,
                                str(record.get("source_session_id") or ""),
                                rec_scope,
                            )
                        )
                        old_superseded = record.get("superseded_by")
                        if old_superseded not in (None, ""):
                            try:
                                pending_supersede.append(
                                    (new_id, int(old_superseded))
                                )
                            except (TypeError, ValueError):
                                pass
                        if existing is not None and policy == "overwrite":
                            self._conn.execute(
                                "UPDATE facts SET superseded_by = ? WHERE id = ?",
                                (new_id, int(existing["id"])),
                            )
                    except Exception as exc:  # health: one bad row never kills the import
                        record_error("fact", raw_id, exc)

                for new_id, old_superseded in pending_supersede:
                    mapped = id_map.get(old_superseded)
                    if mapped:
                        self._conn.execute(
                            "UPDATE facts SET superseded_by = ? WHERE id = ? "
                            "AND superseded_by IS NULL",
                            (mapped, new_id),
                        )

                for record in links:
                    try:
                        source_id = int(record.get("source_fact_id") or 0)
                        target_id = int(record.get("target_fact_id") or 0)
                        new_source = id_map.get(source_id)
                        new_target = id_map.get(target_id)
                        if not new_source or not new_target:
                            continue
                        relation = normalize_link_relation(
                            record.get("relation")
                        )
                        link_scope = (
                            override
                            if override
                            else str(record.get("scope_id") or "")
                        )
                        existing_link = self._conn.execute(
                            "SELECT id FROM fact_links WHERE source_fact_id = ? "
                            "AND target_fact_id = ? AND relation = ? "
                            "AND valid_to IS NULL LIMIT 1",
                            (new_source, new_target, relation),
                        ).fetchone()
                        if existing_link is not None:
                            continue
                        valid_to = (
                            normalize_temporal_time(
                                record.get("valid_to"), date_end=True
                            )
                            if str(record.get("valid_to") or "").strip()
                            else None
                        )
                        self._conn.execute(
                            "INSERT INTO fact_links ("
                            "source_fact_id, target_fact_id, relation, weight, "
                            "confidence, origin, peer_id, workspace_id, scope_id, "
                            "valid_from, valid_to, recorded_at, superseded_at, "
                            "created_at, updated_at, last_reinforced_at, "
                            "reinforcement_count, reason"
                            ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, "
                            "?, ?, ?, ?)",
                            (
                                new_source,
                                new_target,
                                relation,
                                _clamp(record.get("weight"), 0.0, 1.0, 0.5),
                                _clamp(record.get("confidence"), 0.0, 1.0, 0.5),
                                normalize_link_origin(record.get("origin")),
                                str(
                                    peer_id
                                    or record.get("peer_id")
                                    or "local-user"
                                ),
                                str(
                                    workspace_id
                                    or record.get("workspace_id")
                                    or "hermes"
                                ),
                                link_scope,
                                normalize_temporal_time(record.get("valid_from"))
                                or str(record.get("created_at") or now),
                                valid_to,
                                str(record.get("recorded_at") or now),
                                record.get("superseded_at"),
                                str(record.get("created_at") or now),
                                str(record.get("updated_at") or now),
                                record.get("last_reinforced_at"),
                                int(record.get("reinforcement_count") or 0),
                                redact_secrets(str(record.get("reason") or ""))[
                                    :500
                                ],
                            ),
                        )
                        summary["links_restored"] += 1
                    except Exception as exc:
                        record_error("link", record.get("id"), exc)

                for record in outcomes:
                    try:
                        mapped = id_map.get(int(record.get("fact_id") or 0))
                        if not mapped:
                            continue
                        outcome_status = normalize_outcome_status(
                            record.get("outcome_status")
                        )
                        self._conn.execute(
                            "INSERT INTO fact_outcomes ("
                            "fact_id, outcome_status, evidence_exit_code, "
                            "evidence_summary, verified_by, created_at, updated_at"
                            ") VALUES (?, ?, ?, ?, ?, ?, ?) "
                            "ON CONFLICT(fact_id) DO UPDATE SET "
                            "outcome_status = excluded.outcome_status, "
                            "evidence_exit_code = excluded.evidence_exit_code, "
                            "evidence_summary = excluded.evidence_summary, "
                            "verified_by = excluded.verified_by, "
                            "updated_at = excluded.updated_at",
                            (
                                mapped,
                                outcome_status,
                                self._coerce_exit_code(
                                    record.get("evidence_exit_code")
                                ),
                                redact_secrets(
                                    str(record.get("evidence_summary") or "")
                                )[:1000],
                                redact_secrets(
                                    str(record.get("verified_by") or "")
                                )[:120],
                                str(record.get("created_at") or now),
                                str(record.get("updated_at") or now),
                            ),
                        )
                        summary["outcomes_restored"] += 1
                    except Exception as exc:
                        record_error("outcome", record.get("fact_id"), exc)

                for record in learnings:
                    try:
                        text = redact_for_storage(
                            record.get("text"), field="imported learning"
                        )[:MAX_FACT_CHARS]
                        if not text:
                            continue
                        content_hash = str(record.get("content_hash") or "")
                        if not content_hash:
                            content_hash = hashlib.sha256(
                                normalize_text(text).encode("utf-8")
                            ).hexdigest()
                        watermark = (
                            str(record.get("watermark") or "")[:200]
                            or content_hash[:16]
                        )
                        status = str(record.get("status") or "candidate").lower()
                        if status not in {
                            "session_only",
                            "candidate",
                            "accepted",
                            "durable",
                            "rejected",
                        }:
                            status = "candidate"
                        raw_fact = record.get("fact_id")
                        mapped_fact = None
                        if raw_fact not in (None, ""):
                            try:
                                mapped_fact = id_map.get(int(raw_fact))
                            except (TypeError, ValueError):
                                mapped_fact = None
                        turn_ids = record.get("turn_ids") or []
                        if not isinstance(turn_ids, str):
                            try:
                                turn_ids = json.dumps(
                                    [int(item) for item in turn_ids]
                                )
                            except (TypeError, ValueError):
                                turn_ids = "[]"
                        learning_scope = (
                            override
                            if override
                            else str(record.get("scope_id") or "")
                        )
                        cursor = self._conn.execute(
                            "INSERT OR IGNORE INTO session_learnings ("
                            "session_id, peer_id, workspace_id, scope_id, text, "
                            "content_hash, turn_ids, source_event_id, "
                            "evidence_summary, helpfulness, watermark, status, "
                            "fact_id, resolved_at, resolved_by, "
                            "resolution_reason, created_at, updated_at"
                            ") VALUES (?, ?, ?, ?, ?, ?, ?, NULL, ?, ?, ?, ?, ?, "
                            "?, ?, ?, ?, ?)",
                            (
                                str(
                                    record.get("session_id")
                                    or "portable-import"
                                ),
                                str(
                                    peer_id
                                    or record.get("peer_id")
                                    or "local-user"
                                ),
                                str(
                                    workspace_id
                                    or record.get("workspace_id")
                                    or "hermes"
                                ),
                                learning_scope,
                                text,
                                content_hash,
                                turn_ids,
                                redact_secrets(
                                    str(record.get("evidence_summary") or "")
                                )[:1000],
                                _clamp(
                                    record.get("helpfulness"), 0.0, 1.0, 0.5
                                ),
                                watermark,
                                status,
                                mapped_fact,
                                record.get("resolved_at"),
                                record.get("resolved_by"),
                                redact_secrets(
                                    str(record.get("resolution_reason") or "")
                                )[:500],
                                str(record.get("created_at") or now),
                                str(record.get("updated_at") or now),
                            ),
                        )
                        if cursor.rowcount:
                            summary["learnings_imported"] += 1
                        else:
                            summary["learnings_skipped"] += 1
                    except Exception as exc:
                        record_error("session_learning", record.get("id"), exc)

                if dry_run:
                    self._conn.rollback()
                else:
                    self._conn.commit()
            except Exception:
                self._conn.rollback()
                raise
        finally:
            self._lock.release()

        evolution_queued = 0
        if not dry_run and new_facts:
            for new_id, source_session_id, fact_scope in new_facts:
                if enqueue_fact_evolution(
                    self,
                    new_id,
                    config=config_for_evolution,
                    session_id=source_session_id,
                    scope_id=fact_scope,
                ):
                    evolution_queued += 1
        summary["evolution_queued"] = evolution_queued

        if dry_run:
            summary["staged_conflict"] = len(stage_plan)
        elif stage_plan:
            staged = 0
            for item in stage_plan:
                try:
                    self.add_observation(
                        str(item.get("source_id") or "portable-import"),
                        item["text"],
                        peer_id=str(item["peer_id"]),
                        type=str(item["category"]),
                        confidence=float(item["confidence"]),
                        trust=float(item["trust"]),
                        evidence="portable import conflict",
                        workspace_id=str(item["workspace_id"]),
                        scope_id=str(item["scope_id"]),
                        conflicts_with=int(item["existing_id"]),
                        conflict_reason=(
                            "imported fact conflicts with an existing active "
                            "fact in the same scope"
                        ),
                    )
                    staged += 1
                except Exception as exc:
                    record_error(
                        "staged_conflict", item.get("source_id"), exc
                    )
            summary["staged_conflict"] = staged
        summary["source"] = str(source or "portable-import")
        summary["conflict_policy"] = policy
        summary["scope_override"] = override
        summary["dry_run"] = bool(dry_run)
        return summary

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
