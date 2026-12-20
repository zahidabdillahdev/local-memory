"""Session event index and summaries for local-memory.

Stage 1: FTS5 over the existing append-only ``events`` table, plus a one-time
backfill from Hermes's ``state.db``. Stage 2: per-session summaries with their
own FTS5 index. This module keeps the new tables out of ``store.py`` so the
fact store stays small and focused.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence

try:  # package import from the provider
    from .embeddings import EMBEDDING_TABLE_SQL, bump_embedding_cache_epoch
    from .graph import SessionGraph
    from .hardening import harden_database
    from .retrieval import (
        CANDIDATE_POOL,
        anchor_match_score,
        answer_type_satisfied,
        apply_relative_margin,
        evidence_coverage,
        extract_query_anchors,
        fused_rrf,
        is_advice_query,
        is_indonesian_query,
        passes_signal_gate,
        semantic_fallback_admits,
    )
    from .store import (
        DELETED_SESSIONS_SQL,
        SCHEMA_VERSION,
        SchemaVersionError,
        _coerce_schema_version,
        _execute_script,
        _message_text,
        _recency_score,
        _safe_sql_identifier,
        _scope_predicate,
        configure_connection,
        content_hash,
        normalize_text,
        redact_secrets,
        utc_now,
    )
    from .summarization import build_session_card, build_session_index_text
    from .summary import build_summary, title_from_messages
    from .temporal import parse_temporal_window, select_with_temporal_coverage
except ImportError:  # direct import from the plugin directory
    from core.embeddings import EMBEDDING_TABLE_SQL, bump_embedding_cache_epoch
    from core.graph import SessionGraph
    from core.hardening import harden_database
    from core.retrieval import (
        CANDIDATE_POOL,
        anchor_match_score,
        answer_type_satisfied,
        apply_relative_margin,
        evidence_coverage,
        extract_query_anchors,
        fused_rrf,
        is_advice_query,
        is_indonesian_query,
        passes_signal_gate,
        semantic_fallback_admits,
    )
    from core.store import (
        DELETED_SESSIONS_SQL,
        SCHEMA_VERSION,
        SchemaVersionError,
        _coerce_schema_version,
        _execute_script,
        _message_text,
        _recency_score,
        _safe_sql_identifier,
        _scope_predicate,
        configure_connection,
        content_hash,
        normalize_text,
        redact_secrets,
        utc_now,
    )
    from core.summarization import build_session_card, build_session_index_text
    from core.summary import build_summary, title_from_messages
    from core.temporal import parse_temporal_window, select_with_temporal_coverage

BACKFILL_MARKER = "state_backfill_v1"
MAX_EVENT_CHARS = 500
MIN_EVENT_CHARS = 100
MAX_EVENT_CHARS_LIMIT = 2000
MAX_SUMMARY_CHARS = 1000

_SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE VIRTUAL TABLE IF NOT EXISTS events_fts USING fts5(
    content,
    role,
    session_id,
    content='events',
    content_rowid='id',
    tokenize='unicode61 remove_diacritics 2'
);

CREATE TRIGGER IF NOT EXISTS events_fts_ai AFTER INSERT ON events BEGIN
    INSERT INTO events_fts (rowid, content, role, session_id)
    VALUES (new.id, new.content, new.role, new.session_id);
END;

CREATE TRIGGER IF NOT EXISTS events_fts_ad AFTER DELETE ON events BEGIN
    INSERT INTO events_fts (events_fts, rowid, content, role, session_id)
    VALUES ('delete', old.id, old.content, old.role, old.session_id);
END;

CREATE TABLE IF NOT EXISTS session_summaries (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id    TEXT NOT NULL UNIQUE,
    title         TEXT NOT NULL DEFAULT '',
    summary       TEXT NOT NULL,
    card          TEXT NOT NULL DEFAULT '',
    topics        TEXT NOT NULL DEFAULT '',
    message_count INTEGER NOT NULL DEFAULT 0,
    started_at    TEXT,
    ended_at      TEXT,
    updated_at    TEXT NOT NULL,
    source        TEXT NOT NULL DEFAULT 'auto',
    occurred_at   TEXT,
    learned_at    TEXT,
    deleted_at    TEXT
);

CREATE INDEX IF NOT EXISTS idx_session_summaries_updated
    ON session_summaries (updated_at DESC);
"""

_SUMMARY_FTS_SCHEMA = """
CREATE VIRTUAL TABLE IF NOT EXISTS session_summaries_fts USING fts5(
    title,
    summary,
    card,
    topics,
    content='session_summaries',
    content_rowid='id',
    tokenize='unicode61 remove_diacritics 2'
);

CREATE TRIGGER IF NOT EXISTS session_summaries_fts_ai
AFTER INSERT ON session_summaries BEGIN
    INSERT INTO session_summaries_fts (rowid, title, summary, card, topics)
    VALUES (new.id, new.title, new.summary, new.card, new.topics);
END;

CREATE TRIGGER IF NOT EXISTS session_summaries_fts_ad
AFTER DELETE ON session_summaries BEGIN
    INSERT INTO session_summaries_fts (session_summaries_fts, rowid, title, summary, card, topics)
    VALUES ('delete', old.id, old.title, old.summary, old.card, old.topics);
END;

CREATE TRIGGER IF NOT EXISTS session_summaries_fts_au
AFTER UPDATE ON session_summaries BEGIN
    INSERT INTO session_summaries_fts (session_summaries_fts, rowid, title, summary, card, topics)
    VALUES ('delete', old.id, old.title, old.summary, old.card, old.topics);
    INSERT INTO session_summaries_fts (rowid, title, summary, card, topics)
    VALUES (new.id, new.title, new.summary, new.card, new.topics);
END;
"""

_SCHEMA = _SCHEMA + _SUMMARY_FTS_SCHEMA + DELETED_SESSIONS_SQL


def _iso_from_timestamp(value: Any, fallback: str = "") -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return fallback
    try:
        return datetime.fromtimestamp(number, tz=timezone.utc).isoformat(
            timespec="seconds"
        )
    except (OverflowError, OSError, ValueError):
        return fallback


def _match_query(terms: Sequence[str]) -> str:
    return " OR ".join(f'"{term}"*' for term in terms)


def _active_summary_sql(alias: str) -> str:
    alias_name = _safe_sql_identifier(alias, kind="table alias")
    return (
        f"{alias_name}.deleted_at IS NULL AND NOT EXISTS ("
        f"SELECT 1 FROM deleted_sessions d "
        f"WHERE d.session_id = {alias_name}.session_id)"
    )


def _snippet(text: Any, limit: int = MAX_EVENT_CHARS) -> str:
    value = " ".join(str(text or "").replace("\n", " ").split())
    if len(value) <= limit:
        return value
    return value[: max(0, limit - 3)].rstrip() + "..."


def clamp_event_chars(value: Any) -> int:
    """Clamp a caller-requested event snippet length to the safe range."""

    try:
        limit = int(value)
    except (TypeError, ValueError):
        limit = MAX_EVENT_CHARS
    return max(MIN_EVENT_CHARS, min(limit, MAX_EVENT_CHARS_LIMIT))


def _normalize_session_id(session_id: Any) -> str:
    sid = str(session_id or "").strip()
    if not sid:
        raise ValueError("session_id is required")
    return sid


def _open_readonly_connection(db_path: str | Path) -> sqlite3.Connection:
    """Open ``db_path`` strictly read-only for previews and inspection.

    The CLI's dry-run paths must never migrate, harden, or create a database.
    ``mode=ro`` plus ``query_only`` keeps that guarantee even when a caller
    accidentally reuses a write helper.
    """

    path = Path(db_path).expanduser()
    if not path.is_absolute():
        path = path.resolve()
    uri = path.resolve().as_uri()
    separator = "&" if "?" in uri else "?"
    conn = sqlite3.connect(
        f"{uri}{separator}mode=ro", uri=True, timeout=2.0
    )
    try:
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA query_only=ON")
        conn.execute("PRAGMA busy_timeout=2000")
    except BaseException:
        conn.close()
        raise
    return conn


def _table_exists(conn: sqlite3.Connection, table: str) -> bool:
    row = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?",
        (str(table),),
    ).fetchone()
    return row is not None


def _table_columns(conn: sqlite3.Connection, table: str) -> set[str]:
    name = _safe_sql_identifier(table, kind="table")
    if not _table_exists(conn, name):
        return set()
    return {
        str(row[1]) for row in conn.execute(f"PRAGMA table_info({name})").fetchall()
    }


def _count_rows(
    conn: sqlite3.Connection,
    table: str,
    where: str,
    params: Sequence[Any] = (),
) -> int:
    name = _safe_sql_identifier(table, kind="table")
    if not _table_exists(conn, name):
        return 0
    row = conn.execute(
        f"SELECT COUNT(*) AS n FROM {name} WHERE {where}", tuple(params)
    ).fetchone()
    return int(row[0] if row is not None else 0)


def _delete_rows(
    conn: sqlite3.Connection,
    table: str,
    where: str,
    params: Sequence[Any] = (),
) -> int:
    name = _safe_sql_identifier(table, kind="table")
    if not _table_exists(conn, name):
        return 0
    cursor = conn.execute(f"DELETE FROM {name} WHERE {where}", tuple(params))
    return max(0, int(cursor.rowcount or 0))


def _learning_session_clause(
    conn: sqlite3.Connection, session_id: str
) -> tuple[str, tuple[Any, ...]]:
    """Rows in ``session_learnings`` owned by one session."""

    if not _table_exists(conn, "session_learnings"):
        return "0", ()
    columns = _table_columns(conn, "session_learnings")
    clauses = ["session_id = ?"]
    params: list[Any] = [str(session_id)]
    if "source_event_id" in columns and _table_exists(conn, "events"):
        clauses.append(
            "source_event_id IN (SELECT id FROM events WHERE session_id = ?)"
        )
        params.append(str(session_id))
    return "(" + " OR ".join(clauses) + ")", tuple(params)


def _fact_scope_clause(
    conn: sqlite3.Connection, session_id: str
) -> tuple[str, tuple[Any, ...]]:
    """Return the WHERE clause selecting facts owned by one session.

    A fact can point at the session through its source event, through the newer
    ``source_session_id`` column, or through a session learning that references
    ``session_learnings.fact_id``.  All paths are bounded subqueries, never a
    materialized ``IN (?, ?, ...)`` list.
    """

    columns = _table_columns(conn, "facts")
    clauses: list[str] = []
    params: list[Any] = []
    if "source_event_id" in columns and _table_exists(conn, "events"):
        clauses.append(
            "source_event_id IN (SELECT id FROM events WHERE session_id = ?)"
        )
        params.append(str(session_id))
    if "source_session_id" in columns:
        clauses.append("source_session_id = ?")
        params.append(str(session_id))
    if "fact_id" in _table_columns(conn, "session_learnings"):
        learning_where, learning_params = _learning_session_clause(
            conn, session_id
        )
        if learning_where != "0":
            clauses.append(
                "id IN (SELECT fact_id FROM session_learnings "
                f"WHERE fact_id IS NOT NULL AND {learning_where})"
            )
            params.extend(learning_params)
    if not clauses:
        return "0", ()
    return "(" + " OR ".join(clauses) + ")", tuple(params)


def _job_session_clause(
    conn: sqlite3.Connection, session_id: str
) -> tuple[str, tuple[Any, ...]]:
    """Jobs whose JSON payload names this session or one of its events.

    ``json_valid`` guards malformed legacy payloads.  Both the snake_case and
    camelCase session keys are checked, and event references are bounded
    subqueries.
    """

    sid = str(session_id)
    clauses = [
        "CASE WHEN json_valid(payload) THEN "
        "CAST(json_extract(payload, '$.session_id') AS TEXT) END = ?",
        "CASE WHEN json_valid(payload) THEN "
        "CAST(json_extract(payload, '$.sessionId') AS TEXT) END = ?",
    ]
    params: list[Any] = [sid, sid]
    if _table_exists(conn, "events"):
        clauses.extend(
            [
                "CASE WHEN json_valid(payload) THEN "
                "CAST(json_extract(payload, '$.event_id') AS INTEGER) END "
                "IN (SELECT id FROM events WHERE session_id = ?)",
                "CASE WHEN json_valid(payload) THEN "
                "CAST(json_extract(payload, '$.eventId') AS INTEGER) END "
                "IN (SELECT id FROM events WHERE session_id = ?)",
            ]
        )
        params.extend([sid, sid])
    return "(" + " OR ".join(clauses) + ")", tuple(params)


def _foreign_key_orphans(conn: sqlite3.Connection) -> int:
    """Count foreign-key violations after a maintenance transaction."""

    return len(conn.execute("PRAGMA foreign_key_check").fetchall())


def _session_purge_counts(
    conn: sqlite3.Connection,
    session_id: str,
    *,
    include_facts: bool = False,
    fact_clause: str = "",
    fact_params: tuple[Any, ...] = (),
) -> dict[str, Any]:
    """Count exactly what :meth:`SessionRecall.purge_session` would remove.

    Shared by the write path and the CLI dry-run so previews cannot drift from
    the real deletion criteria.  Every query is bounded and uses subqueries
    instead of building parameter lists from row ids.
    """

    sid = _normalize_session_id(session_id)
    events_exists = _table_exists(conn, "events")
    events = _count_rows(conn, "events", "session_id = ?", (sid,))
    summaries = _count_rows(
        conn, "session_summaries", "session_id = ?", (sid,)
    )

    chunk_where = "session_id = ?"
    chunk_params: list[Any] = [sid]
    if events_exists:
        chunk_where += (
            " OR event_id IN (SELECT id FROM events WHERE session_id = ?)"
        )
        chunk_params.append(sid)
    chunks = _count_rows(
        conn, "event_chunks", chunk_where, tuple(chunk_params)
    )

    observation_where = "session_id = ?"
    observation_params: list[Any] = [sid]
    if events_exists:
        observation_where += (
            " OR event_id IN (SELECT id FROM events WHERE session_id = ?)"
        )
        observation_params.append(sid)
    observations = _count_rows(
        conn, "observations", observation_where, tuple(observation_params)
    )

    learning_where, learning_params = _learning_session_clause(conn, sid)
    learnings = _count_rows(
        conn, "session_learnings", learning_where, learning_params
    )
    learning_watermarks = _count_rows(
        conn, "session_learning_watermarks", "session_id = ?", (sid,)
    )
    session_scopes = _count_rows(
        conn, "session_scopes", "session_id = ?", (sid,)
    )

    job_where, job_params = _job_session_clause(conn, sid)
    jobs = _count_rows(conn, "jobs", job_where, job_params)

    trash_entries = _count_rows(
        conn, "deleted_sessions", "session_id = ?", (sid,)
    )
    graph_entities = _count_rows(
        conn, "session_entities", "session_id = ?", (sid,)
    )
    summary_embeddings = _count_rows(
        conn,
        "embeddings",
        "owner_type = 'summary' AND owner_id = ?",
        (sid,),
    )

    if fact_clause:
        linked_facts = _count_rows(conn, "facts", fact_clause, fact_params)
    else:
        fact_clause, fact_params = _fact_scope_clause(conn, sid)
        linked_facts = _count_rows(conn, "facts", fact_clause, fact_params)
    facts = linked_facts if include_facts else 0
    fact_embeddings = 0
    fact_history = 0
    fact_links = 0
    fact_outcomes = 0
    retrieval_feedback = 0
    facts_fts = 0
    if include_facts and linked_facts:
        fact_embeddings = _count_rows(
            conn,
            "embeddings",
            "owner_type = 'fact' AND owner_id IN "
            f"(SELECT CAST(id AS TEXT) FROM facts WHERE {fact_clause})",
            fact_params,
        )
        fact_history = _count_rows(
            conn,
            "fact_history",
            f"fact_id IN (SELECT id FROM facts WHERE {fact_clause})",
            fact_params,
        )
        fact_links = _count_rows(
            conn,
            "fact_links",
            "source_fact_id IN "
            f"(SELECT id FROM facts WHERE {fact_clause}) "
            "OR target_fact_id IN "
            f"(SELECT id FROM facts WHERE {fact_clause})",
            fact_params + fact_params,
        )
        fact_outcomes = _count_rows(
            conn,
            "fact_outcomes",
            f"fact_id IN (SELECT id FROM facts WHERE {fact_clause})",
            fact_params,
        )
        retrieval_feedback = _count_rows(
            conn,
            "retrieval_feedback",
            f"fact_id IN (SELECT id FROM facts WHERE {fact_clause})",
            fact_params,
        )
        facts_fts = _count_rows(
            conn,
            "facts_fts",
            f"rowid IN (SELECT id FROM facts WHERE {fact_clause})",
            fact_params,
        )

    events_fts = _count_rows(
        conn, "events_fts", "session_id = ?", (sid,)
    )
    event_chunks_fts_where = "session_id = ?"
    event_chunks_fts_params: list[Any] = [sid]
    if events_exists:
        event_chunks_fts_where += (
            " OR rowid IN (SELECT id FROM event_chunks WHERE event_id IN "
            "(SELECT id FROM events WHERE session_id = ?))"
        )
        event_chunks_fts_params.append(sid)
    event_chunks_fts = _count_rows(
        conn,
        "event_chunks_fts",
        event_chunks_fts_where,
        tuple(event_chunks_fts_params),
    )
    session_summaries_fts = _count_rows(
        conn,
        "session_summaries_fts",
        "rowid IN (SELECT id FROM session_summaries WHERE session_id = ?)",
        (sid,),
    )

    session_found = bool(
        events
        or summaries
        or chunks
        or observations
        or learnings
        or learning_watermarks
        or session_scopes
        or jobs
        or trash_entries
        or graph_entities
        or summary_embeddings
        or linked_facts
    )
    return {
        "session_id": sid,
        "session_found": session_found,
        "events_deleted": events,
        "summaries_deleted": summaries,
        "turn_chunks_deleted": chunks,
        "observations_deleted": observations,
        "embeddings_deleted": summary_embeddings + fact_embeddings,
        "facts_deleted": facts,
        "learnings_deleted": learnings,
        "learning_watermarks_deleted": learning_watermarks,
        "session_scopes_deleted": session_scopes,
        "jobs_deleted": jobs,
        "trash_entries_deleted": trash_entries,
        "graph_entities_deleted": graph_entities,
        "events_fts_deleted": events_fts,
        "event_chunks_fts_deleted": event_chunks_fts,
        "session_summaries_fts_deleted": session_summaries_fts,
        "facts_fts_deleted": facts_fts,
        "fact_history_deleted": fact_history,
        "fact_links_deleted": fact_links,
        "fact_outcomes_deleted": fact_outcomes,
        "retrieval_feedback_deleted": retrieval_feedback,
        "linked_facts": linked_facts,
    }


def display_session_counts(counts: dict[str, Any]) -> dict[str, int]:
    """Map internal deletion counters to the stable CLI count names."""

    display = {
        "events": int(counts.get("events_deleted") or 0),
        "summaries": int(counts.get("summaries_deleted") or 0),
        "chunks": int(counts.get("turn_chunks_deleted") or 0),
        "observations": int(counts.get("observations_deleted") or 0),
        "session_scopes": int(counts.get("session_scopes_deleted") or 0),
        "learnings": int(counts.get("learnings_deleted") or 0),
        "learning_watermarks": int(
            counts.get("learning_watermarks_deleted") or 0
        ),
        "jobs": int(counts.get("jobs_deleted") or 0),
        "embeddings": int(counts.get("embeddings_deleted") or 0),
        "facts": int(counts.get("facts_deleted") or 0),
        "fact_history": int(counts.get("fact_history_deleted") or 0),
        "fact_links": int(counts.get("fact_links_deleted") or 0),
        "fact_outcomes": int(counts.get("fact_outcomes_deleted") or 0),
        "retrieval_feedback": int(
            counts.get("retrieval_feedback_deleted") or 0
        ),
        "events_fts": int(counts.get("events_fts_deleted") or 0),
        "event_chunks_fts": int(
            counts.get("event_chunks_fts_deleted") or 0
        ),
        "session_summaries_fts": int(
            counts.get("session_summaries_fts_deleted") or 0
        ),
        "facts_fts": int(counts.get("facts_fts_deleted") or 0),
        "trash_entries": int(counts.get("trash_entries_deleted") or 0),
        "graph_entities": int(counts.get("graph_entities_deleted") or 0),
    }
    # Also expose table-shaped aliases for JSON consumers that enumerate the
    # actual schema names rather than the human-friendly short labels.
    display.update(
        {
            "event_chunks": display["chunks"],
            "session_summaries": display["summaries"],
            "session_learning_watermarks": display["learning_watermarks"],
            "session_learnings": display["learnings"],
            "deleted_sessions": display["trash_entries"],
            "session_entities": display["graph_entities"],
        }
    )
    return display


def preview_session_purge(
    db_path: str | Path,
    session_id: str,
    *,
    include_facts: bool = False,
) -> dict[str, Any]:
    """Read-only dry-run for ``session purge``.

    Opens the database with ``mode=ro`` so a preview can never create the file,
    run a migration, or write a row.
    """

    sid = _normalize_session_id(session_id)
    conn = _open_readonly_connection(db_path)
    try:
        counts = _session_purge_counts(
            conn, sid, include_facts=include_facts
        )
        return {
            "session_id": sid,
            "session_found": counts["session_found"],
            "counts": display_session_counts(counts),
            "linked_facts": int(counts["linked_facts"]),
            "learning_watermarks": int(
                counts["learning_watermarks_deleted"]
            ),
            "orphans": _foreign_key_orphans(conn),
        }
    finally:
        conn.close()


def _event_prune_plan(
    conn: sqlite3.Connection,
    *,
    older_than_days: int,
    max_events: int,
    alias: str = "",
) -> tuple[str, list[Any], str, int | None]:
    """Return a safe SQL predicate for age and/or global event-cap pruning."""

    days = max(0, int(older_than_days or 0))
    cap = max(0, int(max_events or 0))
    prefix = f"{alias}." if alias else ""
    clauses: list[str] = []
    params: list[Any] = []
    cutoff = ""
    cap_event_id: int | None = None
    if days > 0:
        cutoff = (
            datetime.now(timezone.utc) - timedelta(days=days)
        ).isoformat(timespec="seconds")
        clauses.append(f"{prefix}created_at < ?")
        params.append(cutoff)
    if cap > 0:
        alias_sql = f"events {alias}" if alias else "events"
        cap_where = f"{prefix}created_at >= ?" if days > 0 else "1=1"
        cap_params: list[Any] = [cutoff] if days > 0 else []
        cap_params.append(cap)
        row = conn.execute(
            f"SELECT {prefix}id FROM {alias_sql} WHERE {cap_where} "
            f"ORDER BY {prefix}id DESC LIMIT 1 OFFSET ?",
            cap_params,
        ).fetchone()
        if row is not None:
            cap_event_id = int(row[0])
            clauses.append(f"{prefix}id <= ?")
            params.append(cap_event_id)
    if not clauses:
        return "", [], cutoff, cap_event_id
    return "(" + " OR ".join(clauses) + ")", params, cutoff, cap_event_id


def preview_event_prune(
    db_path: str | Path,
    *,
    older_than_days: int = 0,
    max_events: int = 0,
) -> dict[str, Any]:
    """Read-only preview of ``session prune`` with no writes or migrations."""

    path = Path(db_path).expanduser()
    empty = {
        "read_only": True,
        "dry_run": True,
        "older_than_days": max(0, int(older_than_days or 0)),
        "max_events": max(0, int(max_events or 0)),
        "events": 0,
        "sessions": 0,
        "sessions_without_summary": 0,
        "sessions_with_summary": 0,
        "events_total": 0,
        "sessions_total": 0,
        "archive_bytes": 0,
        "candidate_bytes": 0,
        "database_bytes": path.stat().st_size if path.is_file() else 0,
        "cutoff": "",
        "cap_event_id": None,
        "oldest_event_at": "",
        "newest_event_at": "",
    }
    if not path.is_file():
        return empty
    conn = _open_readonly_connection(path)
    try:
        if not _table_exists(conn, "events"):
            return empty
        where, params, cutoff, cap_event_id = _event_prune_plan(
            conn,
            older_than_days=older_than_days,
            max_events=max_events,
        )
        total = conn.execute(
            "SELECT COUNT(*), COUNT(DISTINCT session_id), "
            "COALESCE(SUM(LENGTH(CAST(content AS BLOB))), 0) FROM events"
        ).fetchone()
        result = dict(empty)
        result.update(
            {
                "events_total": int(total[0] or 0) if total else 0,
                "sessions_total": int(total[1] or 0) if total else 0,
                "archive_bytes": int(total[2] or 0) if total else 0,
                "cutoff": cutoff,
                "cap_event_id": cap_event_id,
            }
        )
        if not where:
            return result
        candidate = conn.execute(
            "SELECT COUNT(*), COUNT(DISTINCT session_id), "
            "COALESCE(SUM(LENGTH(CAST(content AS BLOB))), 0), "
            "MIN(created_at), MAX(created_at) FROM events "
            f"WHERE {where}",
            params,
        ).fetchone()
        if candidate is None:
            return result
        events = int(candidate[0] or 0)
        sessions = int(candidate[1] or 0)
        missing = 0
        if sessions:
            if _table_exists(conn, "session_summaries"):
                alias_where, alias_params, _, _ = _event_prune_plan(
                    conn,
                    older_than_days=older_than_days,
                    max_events=max_events,
                    alias="e",
                )
                row = conn.execute(
                    "SELECT COUNT(DISTINCT e.session_id) FROM events e "
                    "LEFT JOIN session_summaries s "
                    "ON s.session_id = e.session_id AND s.deleted_at IS NULL "
                    f"WHERE {alias_where} AND s.session_id IS NULL",
                    alias_params,
                ).fetchone()
                missing = int(row[0] or 0) if row else 0
            else:
                missing = sessions
        result.update(
            {
                "events": events,
                "sessions": sessions,
                "sessions_without_summary": missing,
                "sessions_with_summary": max(0, sessions - missing),
                "candidate_bytes": int(candidate[2] or 0),
                "oldest_event_at": str(candidate[3] or ""),
                "newest_event_at": str(candidate[4] or ""),
            }
        )
        return result
    finally:
        conn.close()


def _blank_session_row(session_id: str) -> dict[str, Any]:
    return {
        "session_id": session_id,
        "title": "",
        "summary": "",
        "message_count": 0,
        "started_at": "",
        "ended_at": "",
        "updated_at": "",
        "deleted_at": None,
        "deleted": False,
        "source": "",
        "events": 0,
        "chunks": 0,
        "observations": 0,
        "learnings": 0,
        "last_event_at": "",
    }


def read_sessions(
    db_path: str | Path, *, limit: int = 50
) -> list[dict[str, Any]]:
    """Return archived sessions from a read-only connection.

    Sessions with events/observations but no summary are included so the CLI
    can surface partial archives instead of hiding them.
    """

    limit = max(1, min(int(limit), 1000))
    conn = _open_readonly_connection(db_path)
    try:
        sessions: dict[str, dict[str, Any]] = {}
        if _table_exists(conn, "session_summaries"):
            for row in conn.execute(
                "SELECT * FROM session_summaries ORDER BY updated_at DESC"
            ).fetchall():
                item = dict(row)
                sid = str(item.get("session_id") or "").strip()
                if not sid:
                    continue
                summary_row = _blank_session_row(sid)
                summary_row.update(
                    {
                        "title": str(item.get("title") or ""),
                        "summary": _snippet(item.get("summary"), 300),
                        "message_count": int(item.get("message_count") or 0),
                        "started_at": str(item.get("started_at") or ""),
                        "ended_at": str(item.get("ended_at") or ""),
                        "updated_at": str(item.get("updated_at") or ""),
                        "deleted_at": item.get("deleted_at"),
                        "deleted": bool(item.get("deleted_at")),
                        "source": str(item.get("source") or ""),
                    }
                )
                sessions[sid] = summary_row

        for table, key in (
            ("events", "events"),
            ("event_chunks", "chunks"),
            ("observations", "observations"),
            ("session_learnings", "learnings"),
        ):
            if not _table_exists(conn, table):
                continue
            name = _safe_sql_identifier(table, kind="table")
            for row in conn.execute(
                f"SELECT session_id, COUNT(*) AS n FROM {name} "
                "GROUP BY session_id"
            ).fetchall():
                sid = str(row[0] or "").strip()
                if not sid:
                    continue
                item = sessions.setdefault(sid, _blank_session_row(sid))
                item[key] = int(row[1] or 0)

        if _table_exists(conn, "events"):
            for row in conn.execute(
                "SELECT session_id, MAX(created_at) AS last_event_at "
                "FROM events GROUP BY session_id"
            ).fetchall():
                sid = str(row[0] or "").strip()
                if not sid:
                    continue
                item = sessions.setdefault(sid, _blank_session_row(sid))
                item["last_event_at"] = str(row[1] or "")

        ordered = sorted(
            sessions.values(),
            key=lambda item: (
                str(item.get("updated_at") or ""),
                str(item.get("last_event_at") or ""),
                str(item.get("session_id") or ""),
            ),
            reverse=True,
        )
        return ordered[:limit]
    finally:
        conn.close()


def read_session(
    db_path: str | Path, session_id: str
) -> dict[str, Any]:
    """Return one session's summary, purge counts, and recent events."""

    sid = _normalize_session_id(session_id)
    conn = _open_readonly_connection(db_path)
    try:
        summary = None
        if _table_exists(conn, "session_summaries"):
            row = conn.execute(
                "SELECT * FROM session_summaries WHERE session_id = ?", (sid,)
            ).fetchone()
            if row is not None:
                summary = dict(row)
        tombstone = None
        if _table_exists(conn, "deleted_sessions"):
            row = conn.execute(
                "SELECT * FROM deleted_sessions WHERE session_id = ?", (sid,)
            ).fetchone()
            if row is not None:
                tombstone = dict(row)

        counts = _session_purge_counts(conn, sid)
        recent_events: list[dict[str, Any]] = []
        if _table_exists(conn, "events"):
            for row in conn.execute(
                "SELECT id, turn_id, role, content, created_at FROM events "
                "WHERE session_id = ? ORDER BY id DESC LIMIT 10",
                (sid,),
            ).fetchall():
                recent_events.append(
                    {
                        "id": int(row["id"]),
                        "turn_id": str(row["turn_id"] or ""),
                        "role": str(row["role"] or ""),
                        "created_at": str(row["created_at"] or ""),
                        "snippet": _snippet(row["content"]),
                    }
                )
        return {
            "session_id": sid,
            "found": bool(summary or tombstone or counts["session_found"]),
            "summary": summary,
            "deleted_session": tombstone,
            "linked_facts": int(counts["linked_facts"]),
            "counts": display_session_counts(counts),
            "recent_events": recent_events,
        }
    finally:
        conn.close()


class SessionRecall:
    """SQLite-backed event search and session summary index."""

    def __init__(self, db_path: str | Path, *, store: Any = None) -> None:
        self.db_path = Path(db_path).expanduser()
        if not self.db_path.is_absolute():
            self.db_path = self.db_path.resolve()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._turn_store_obj = store
        self._owns_turn_store = False
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(
            str(self.db_path), check_same_thread=False, timeout=5.0
        )
        try:
            self._conn.row_factory = sqlite3.Row
            configure_connection(self._conn, foreign_keys=True)
            with self._lock:
                self._ensure_schema()
            harden_database(self.db_path)
            self._graph: SessionGraph | None = None
        except BaseException:
            try:
                self._conn.close()
            except Exception:
                pass
            raise

    def _ensure_schema(self) -> None:
        """Apply the session schema under an immediate transaction.

        The store normally migrates first, but an older profile or a direct
        SessionRecall open can still need columns.  The same forward-version
        guard and fast path keep concurrent processes from racing ALTER TABLE.
        """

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
        if max(user_version, meta_version) > SCHEMA_VERSION:
            self._conn.close()
            raise SchemaVersionError(
                f"database schema v{max(user_version, meta_version)} at "
                f"{self.db_path} is newer than supported v{SCHEMA_VERSION}; "
                "upgrade local-memory before opening this database"
            )
        if self._schema_is_current(user_version, meta_version):
            return
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            _execute_script(self._conn, _SCHEMA)
            _execute_script(self._conn, EMBEDDING_TABLE_SQL)
            self._ensure_columns()
            self._ensure_summary_fts()
            self._ensure_fts("events_fts", "fts_events_v1")
            self._ensure_fts("session_summaries_fts", "fts_summaries_v2")
            self._backfill_cards()
            self._conn.commit()
        except Exception:
            self._conn.rollback()
            raise

    def _table_exists(self, table: str) -> bool:
        row = self._conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table' AND name = ?",
            (table,),
        ).fetchone()
        return row is not None

    def _schema_is_current(self, user_version: int, meta_version: int) -> bool:
        if user_version != SCHEMA_VERSION or meta_version != SCHEMA_VERSION:
            return False
        required = (
            "session_summaries",
            "events_fts",
            "session_summaries_fts",
            "deleted_sessions",
            "embeddings",
        )
        if not all(self._table_exists(table) for table in required):
            return False
        columns = {
            str(row["name"])
            for row in self._conn.execute(
                "PRAGMA table_info(session_summaries_fts)"
            ).fetchall()
        }
        if "card" not in columns:
            return False
        markers = self._conn.execute(
            "SELECT COUNT(*) FROM meta WHERE key IN "
            "('fts_events_v1', 'fts_summaries_v2', 'cards_backfill_v1')"
        ).fetchone()[0]
        return int(markers) == 3

    def _session_graph(self) -> SessionGraph:
        """Create the optional graph index on first use.

        Keeping this lazy means the default v1.10 retrieval path does not
        create graph tables or write graph metadata.
        """
        if self._graph is None:
            self._graph = SessionGraph(self._conn, self._lock)
        return self._graph

    def _ensure_columns(self) -> None:
        for table, column, definition in (
            ("events", "peer_id", "TEXT NOT NULL DEFAULT 'local-user'"),
            ("events", "workspace_id", "TEXT NOT NULL DEFAULT 'hermes'"),
            ("events", "scope_id", "TEXT NOT NULL DEFAULT ''"),
            ("session_summaries", "peer_id", "TEXT NOT NULL DEFAULT 'local-user'"),
            ("session_summaries", "workspace_id", "TEXT NOT NULL DEFAULT 'hermes'"),
            ("session_summaries", "scope_id", "TEXT NOT NULL DEFAULT ''"),
            ("session_summaries", "card", "TEXT NOT NULL DEFAULT ''"),
            ("session_summaries", "occurred_at", "TEXT"),
            ("session_summaries", "learned_at", "TEXT"),
            ("session_summaries", "deleted_at", "TEXT"),
        ):
            columns = {
                str(row["name"])
                for row in self._conn.execute(f"PRAGMA table_info({table})").fetchall()
            }
            if column not in columns:
                self._conn.execute(
                    f"ALTER TABLE {table} ADD COLUMN {column} {definition}"
                )

    def _ensure_summary_fts(self) -> None:
        """Rebuild the summary FTS index once when card is added (schema 11)."""
        columns = {
            str(row["name"])
            for row in self._conn.execute(
                "PRAGMA table_info(session_summaries_fts)"
            ).fetchall()
        }
        if "card" in columns:
            return
        self._conn.execute("DROP TRIGGER IF EXISTS session_summaries_fts_ai")
        self._conn.execute("DROP TRIGGER IF EXISTS session_summaries_fts_ad")
        self._conn.execute("DROP TRIGGER IF EXISTS session_summaries_fts_au")
        self._conn.execute("DROP TABLE IF EXISTS session_summaries_fts")
        _execute_script(self._conn, _SUMMARY_FTS_SCHEMA)
        self._conn.execute(
            "INSERT INTO session_summaries_fts(session_summaries_fts) VALUES ('rebuild')"
        )
        self._conn.execute(
            "INSERT OR REPLACE INTO meta (key, value) VALUES (?, ?)",
            ("fts_summaries_v2", utc_now()),
        )

    def _backfill_cards(self) -> None:
        marker = self._conn.execute(
            "SELECT value FROM meta WHERE key = 'cards_backfill_v1'"
        ).fetchone()
        if marker is not None:
            return
        rows = self._conn.execute(
            "SELECT session_id, title, summary, topics FROM session_summaries "
            "WHERE card IS NULL OR card = ''"
        ).fetchall()
        for row in rows:
            card = build_session_card(
                title=str(row["title"] or ""),
                summary=str(row["summary"] or ""),
                topics=str(row["topics"] or ""),
                events=self._events_for_session(str(row["session_id"])),
            )
            self._conn.execute(
                "UPDATE session_summaries SET card = ? WHERE session_id = ?",
                (card, str(row["session_id"])),
            )
        self._conn.execute(
            "INSERT OR REPLACE INTO meta (key, value) VALUES (?, ?)",
            ("cards_backfill_v1", utc_now()),
        )

    def close(self) -> None:
        with self._lock:
            self._conn.close()
        if self._owns_turn_store and self._turn_store_obj is not None:
            try:
                self._turn_store_obj.close()
            except Exception:
                pass
            self._turn_store_obj = None

    def attach_store(self, store: Any) -> None:
        """Attach the MemoryStore used for turn-chunk search."""
        self._turn_store_obj = store

    def _turn_store(self) -> Any:
        if self._turn_store_obj is not None:
            return self._turn_store_obj
        try:
            try:  # package import from the provider
                from .store import MemoryStore
            except ImportError:  # direct import from the plugin directory
                from core.store import MemoryStore
            self._turn_store_obj = MemoryStore(self.db_path)
            self._owns_turn_store = True
        except Exception:
            self._turn_store_obj = None
        return self._turn_store_obj

    _FTS_TABLES = frozenset({"events_fts", "session_summaries_fts"})

    def _ensure_fts(self, fts: str, marker: str) -> None:
        if fts not in self._FTS_TABLES:
            raise ValueError(f"unsupported FTS table: {fts!r}")
        row = self._conn.execute(
            "SELECT value FROM meta WHERE key = ?", (marker,)
        ).fetchone()
        if row is not None:
            return
        self._conn.execute(f"INSERT INTO {fts}({fts}) VALUES ('rebuild')")
        self._conn.execute(
            "INSERT OR REPLACE INTO meta (key, value) VALUES (?, ?)",
            (marker, utc_now()),
        )

    # -- raw event recall -------------------------------------------------

    def search_events(
        self,
        query: str,
        *,
        limit: int = 8,
        max_chars: int = MAX_EVENT_CHARS,
        session_id: str = "",
        role: str = "",
        peer_id: str = "",
        workspace_id: str = "",
        scope_id: str = "",
        scope_ids: Sequence[str] | None = None,
        all_scopes: bool = False,
    ) -> list[dict[str, Any]]:
        terms = _query_terms(query)
        if not terms:
            return []
        limit = max(1, min(int(limit), 50))
        sql = """
            SELECT e.id, e.session_id, e.role,
                   substr(e.content, 1, 220) AS preview,
                   e.content, e.created_at, bm25(events_fts) AS rank
            FROM events_fts
            JOIN events e ON e.id = events_fts.rowid
            WHERE events_fts MATCH ?
          AND NOT EXISTS (
              SELECT 1 FROM deleted_sessions d
              WHERE d.session_id = e.session_id
          )
        """
        params: list[Any] = [_match_query(terms)]
        if session_id:
            sql += " AND e.session_id = ?"
            params.append(session_id)
        if role in {"user", "assistant"}:
            sql += " AND e.role = ?"
            params.append(role)
        if peer_id:
            sql += " AND e.peer_id = ?"
            params.append(peer_id)
        if workspace_id:
            sql += " AND e.workspace_id = ?"
            params.append(workspace_id)
        scope_sql, scope_params = _scope_predicate(
            "e.scope_id", scope_id=scope_id, scope_ids=scope_ids, all_scopes=all_scopes
        )
        sql += scope_sql
        params.extend(scope_params)
        sql += " ORDER BY rank ASC, e.created_at DESC LIMIT ?"
        params.append(limit)
        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()
        snippet_chars = clamp_event_chars(max_chars)
        results: list[dict[str, Any]] = []
        for row in rows:
            content = str(row["content"] or "")
            normalized_length = len(" ".join(content.split()))
            results.append(
                {
                    "id": int(row["id"]),
                    "session_id": row["session_id"],
                    "role": row["role"],
                    "created_at": row["created_at"],
                    "snippet": _snippet(content, limit=snippet_chars),
                    "truncated": normalized_length > snippet_chars,
                    "rank": float(row["rank"]),
                }
            )
        return results

    # -- session summaries -------------------------------------------------

    def upsert_summary(
        self,
        session_id: str,
        summary: str,
        *,
        title: str = "",
        topics: str = "",
        message_count: int = 0,
        started_at: str = "",
        ended_at: str = "",
        source: str = "auto",
        peer_id: str = "local-user",
        workspace_id: str = "hermes",
        scope_id: str = "",
        card: str | None = None,
        occurred_at: str = "",
        learned_at: str = "",
    ) -> dict[str, Any]:
        session_id = str(session_id or "").strip()
        clean_summary = redact_secrets(normalize_text(summary))
        if not session_id or not clean_summary:
            raise ValueError("session_id and summary are required")
        existing = self.get_summary(session_id, include_deleted=True)
        if self.is_session_deleted(session_id) or (
            existing and existing.get("deleted_at")
        ):
            return {
                "status": "deleted",
                "session_id": session_id,
                "title": str(existing.get("title") or "") if existing else "",
            }
        clean_title = redact_secrets(normalize_text(title))[:200]
        clean_topics = redact_secrets(normalize_text(topics))[:400]
        if card is None:
            events = self._events_for_session(session_id)
            card = build_session_card(
                title=clean_title,
                summary=clean_summary,
                topics=clean_topics,
                events=events,
            )
        clean_card = redact_secrets(normalize_text(card))[:450]
        now = utc_now()
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT INTO session_summaries (
                    session_id, peer_id, workspace_id, scope_id, title, summary,
                    card, topics, message_count, started_at, ended_at, updated_at,
                    source, occurred_at, learned_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(session_id) DO UPDATE SET
                    peer_id = excluded.peer_id,
                    workspace_id = excluded.workspace_id,
                    scope_id = excluded.scope_id,
                    title = excluded.title,
                    summary = excluded.summary,
                    card = excluded.card,
                    topics = excluded.topics,
                    message_count = excluded.message_count,
                    started_at = COALESCE(NULLIF(excluded.started_at, ''), session_summaries.started_at),
                    ended_at = COALESCE(NULLIF(excluded.ended_at, ''), session_summaries.ended_at),
                    updated_at = excluded.updated_at,
                    source = excluded.source,
                    occurred_at = COALESCE(
                        NULLIF(excluded.occurred_at, ''),
                        session_summaries.occurred_at
                    ),
                    learned_at = COALESCE(
                        session_summaries.learned_at,
                        excluded.learned_at
                    )
                """,
                (
                    session_id,
                    str(peer_id or "local-user"),
                    str(workspace_id or "hermes"),
                    str(scope_id or ""),
                    clean_title,
                    clean_summary[:MAX_SUMMARY_CHARS],
                    clean_card,
                    clean_topics,
                    max(0, int(message_count)),
                    str(started_at or ""),
                    str(ended_at or ""),
                    now,
                    str(source or "auto")[:32],
                    str(occurred_at or started_at or now),
                    str(learned_at or now),
                ),
            )
        return self.get_summary(session_id) or {}

    def _events_for_session(self, session_id: str) -> list[dict[str, Any]]:
        exists = self._conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='events'"
        ).fetchone()
        if exists is None:
            return []
        rows = self._conn.execute(
            "SELECT role, content, created_at, peer_id, workspace_id, scope_id "
            "FROM events WHERE session_id = ? ORDER BY created_at, id",
            (str(session_id or ""),),
        ).fetchall()
        return [dict(row) for row in rows]

    def session_turns(
        self,
        session_id: str,
        *,
        after_id: int = 0,
        limit: int = 200,
        peer_id: str = "",
        workspace_id: str = "",
        scope_id: str = "",
        scope_ids: Sequence[str] | None = None,
        all_scopes: bool = False,
    ) -> list[dict[str, Any]]:
        """Return ordered turns with IDs for distillation provenance."""

        exists = self._conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table' AND name='events'"
        ).fetchone()
        if exists is None:
            return []
        limit = max(1, min(int(limit), 500))
        sql = (
            "SELECT id, role, content, created_at FROM events "
            "WHERE session_id = ? AND id > ?"
        )
        params: list[Any] = [
            str(session_id or ""),
            max(0, int(after_id)),
        ]
        if peer_id:
            sql += " AND peer_id = ?"
            params.append(str(peer_id))
        if workspace_id:
            sql += " AND workspace_id = ?"
            params.append(str(workspace_id))
        scope_sql, scope_params = _scope_predicate(
            "scope_id",
            scope_id=scope_id,
            scope_ids=scope_ids,
            all_scopes=all_scopes,
        )
        sql += scope_sql + " ORDER BY id LIMIT ?"
        params.extend(scope_params)
        params.append(limit)
        with self._lock:
            rows = self._conn.execute(sql, tuple(params)).fetchall()
        return [dict(row) for row in rows]

    def session_watermark(
        self,
        session_id: str,
        *,
        peer_id: str = "",
        workspace_id: str = "",
        scope_id: str = "",
        scope_ids: Sequence[str] | None = None,
        all_scopes: bool = False,
    ) -> dict[str, Any]:
        """Return a stable content/event watermark for one session."""

        turns = self.session_turns(
            session_id,
            limit=500,
            peer_id=peer_id,
            workspace_id=workspace_id,
            scope_id=scope_id,
            scope_ids=scope_ids,
            all_scopes=all_scopes,
        )
        summary = (
            self.get_summary(
                session_id,
                peer_id=peer_id,
                workspace_id=workspace_id,
                scope_id=scope_id,
                scope_ids=scope_ids,
                all_scopes=all_scopes,
            )
            or {}
        )
        payload = "\n".join(
            f"{item.get('id')}|{item.get('role')}|{item.get('content')}"
            for item in turns
        )
        if not payload:
            payload = (
                f"{summary.get('updated_at')}|{summary.get('summary')}|"
                f"{summary.get('card')}"
            )
        digest = hashlib.sha256(payload.encode("utf-8", "replace")).hexdigest()[:16]
        last_id = int(turns[-1]["id"]) if turns else 0
        return {
            "session_id": str(session_id or ""),
            "watermark": f"{last_id}:{digest}",
            "last_event_id": last_id,
            "turn_ids": [int(item["id"]) for item in turns],
            "turns": turns,
            "summary": summary,
        }

    def embedding_text(self, session_id: str) -> str:
        """Return the production title + card + summary embedding text."""
        row = self.get_summary(session_id)
        if row is None:
            return ""
        return build_session_index_text(
            str(row.get("title") or ""),
            str(row.get("card") or ""),
            str(row.get("summary") or ""),
        )

    def get_summary(
        self,
        session_id: str,
        *,
        include_deleted: bool = False,
        peer_id: str = "",
        workspace_id: str = "",
        scope_id: str = "",
        scope_ids: Sequence[str] | None = None,
        all_scopes: bool = False,
    ) -> dict[str, Any] | None:
        sql = "SELECT * FROM session_summaries WHERE session_id = ?"
        params: list[Any] = [str(session_id or "")]
        if peer_id:
            sql += " AND peer_id = ?"
            params.append(str(peer_id))
        if workspace_id:
            sql += " AND workspace_id = ?"
            params.append(str(workspace_id))
        scope_sql, scope_params = _scope_predicate(
            "scope_id",
            scope_id=scope_id,
            scope_ids=scope_ids,
            all_scopes=all_scopes,
        )
        sql += scope_sql
        params.extend(scope_params)
        if not include_deleted:
            sql += f" AND {_active_summary_sql('session_summaries')}"
        with self._lock:
            row = self._conn.execute(
                sql,
                tuple(params),
            ).fetchone()
        return dict(row) if row is not None else None

    def recent_summaries(
        self,
        *,
        limit: int = 5,
        peer_id: str = "",
        workspace_id: str = "",
        scope_id: str = "",
        scope_ids: Sequence[str] | None = None,
        all_scopes: bool = False,
    ) -> list[dict[str, Any]]:
        limit = max(1, min(int(limit), 20))
        sql = (
            "SELECT * FROM session_summaries WHERE "
            f"{_active_summary_sql('session_summaries')}"
        )
        params: list[Any] = []
        if peer_id:
            sql += " AND peer_id = ?"
            params.append(peer_id)
        if workspace_id:
            sql += " AND workspace_id = ?"
            params.append(workspace_id)
        scope_sql, scope_params = _scope_predicate(
            "scope_id", scope_id=scope_id, scope_ids=scope_ids, all_scopes=all_scopes
        )
        sql += scope_sql
        params.extend(scope_params)
        sql += " ORDER BY updated_at DESC LIMIT ?"
        params.append(limit)
        with self._lock:
            rows = self._conn.execute(sql, tuple(params)).fetchall()
        return [dict(row) for row in rows]

    def search_summaries(
        self,
        query: str,
        *,
        limit: int = 5,
        peer_id: str = "",
        workspace_id: str = "",
        scope_id: str = "",
        scope_ids: Sequence[str] | None = None,
        all_scopes: bool = False,
    ) -> list[dict[str, Any]]:
        terms = _query_terms(query)
        if not terms:
            return self.recent_summaries(
                limit=limit,
                peer_id=peer_id,
                workspace_id=workspace_id,
                scope_id=scope_id,
                scope_ids=scope_ids,
                all_scopes=all_scopes,
            )
        limit = max(1, min(int(limit), 100))
        sql = """
            SELECT s.*, bm25(session_summaries_fts) AS rank
            FROM session_summaries_fts
            JOIN session_summaries s ON s.id = session_summaries_fts.rowid
            WHERE session_summaries_fts MATCH ?
          AND s.deleted_at IS NULL
          AND NOT EXISTS (
              SELECT 1 FROM deleted_sessions d
              WHERE d.session_id = s.session_id
          )
        """
        params: list[Any] = [_match_query(terms)]
        if peer_id:
            sql += " AND s.peer_id = ?"
            params.append(peer_id)
        if workspace_id:
            sql += " AND s.workspace_id = ?"
            params.append(workspace_id)
        scope_sql, scope_params = _scope_predicate(
            "s.scope_id", scope_id=scope_id, scope_ids=scope_ids, all_scopes=all_scopes
        )
        sql += scope_sql
        params.extend(scope_params)
        sql += " ORDER BY rank ASC, s.updated_at DESC LIMIT ?"
        params.append(limit)
        with self._lock:
            rows = self._conn.execute(sql, tuple(params)).fetchall()
        return [dict(row) for row in rows]

    @staticmethod
    def _parse_iso_datetime(value: Any) -> datetime | None:
        text = str(value or "").strip()
        if not text:
            return None
        try:
            parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
        except ValueError:
            return None
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return parsed.astimezone(timezone.utc)

    def _latest_session_datetime(
        self,
        *,
        peer_id: str = "",
        workspace_id: str = "",
        scope_id: str = "",
        scope_ids: Sequence[str] | None = None,
        all_scopes: bool = False,
    ) -> datetime | None:
        sql = (
            "SELECT occurred_at, started_at, updated_at FROM session_summaries "
            f"WHERE {_active_summary_sql('session_summaries')}"
        )
        params: list[Any] = []
        if peer_id:
            sql += " AND peer_id = ?"
            params.append(peer_id)
        if workspace_id:
            sql += " AND workspace_id = ?"
            params.append(workspace_id)
        scope_sql, scope_params = _scope_predicate(
            "scope_id", scope_id=scope_id, scope_ids=scope_ids, all_scopes=all_scopes
        )
        sql += scope_sql
        params.extend(scope_params)
        with self._lock:
            rows = self._conn.execute(sql, tuple(params)).fetchall()
        latest: datetime | None = None
        for row in rows:
            moment = self._parse_iso_datetime(
                row["occurred_at"] or row["started_at"] or row["updated_at"]
            )
            if moment is not None and (latest is None or moment > latest):
                latest = moment
        return latest

    def summary_ids_for_scope(
        self,
        *,
        peer_id: str = "",
        workspace_id: str = "",
        scope_id: str = "",
        scope_ids: Sequence[str] | None = None,
        all_scopes: bool = False,
        limit: int = 100000,
    ) -> list[str]:
        """Return active, non-deleted summary ids for vector pre-filtering."""

        sql = (
            "SELECT session_id FROM session_summaries WHERE "
            f"{_active_summary_sql('session_summaries')}"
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
        sql += " ORDER BY updated_at DESC LIMIT ?"
        params.append(max(1, int(limit)))
        with self._lock:
            rows = self._conn.execute(sql, tuple(params)).fetchall()
        return [str(row["session_id"]) for row in rows]

    def _temporal_candidates(
        self,
        window: Any,
        *,
        vector_scores: dict[str, float] | None,
        peer_id: str = "",
        workspace_id: str = "",
        scope_id: str = "",
        scope_ids: Sequence[str] | None = None,
        all_scopes: bool = False,
    ) -> list[dict[str, Any]]:
        start = window.start.isoformat()
        end = window.end.isoformat()
        sql = (
            "SELECT * FROM session_summaries WHERE "
            f"{_active_summary_sql('session_summaries')} AND "
            "julianday(COALESCE(NULLIF(occurred_at, ''), NULLIF(started_at, ''), updated_at)) "
            "BETWEEN julianday(?) AND julianday(?)"
        )
        params: list[Any] = [start, end]
        if peer_id:
            sql += " AND peer_id = ?"
            params.append(peer_id)
        if workspace_id:
            sql += " AND workspace_id = ?"
            params.append(workspace_id)
        scope_sql, scope_params = _scope_predicate(
            "scope_id", scope_id=scope_id, scope_ids=scope_ids, all_scopes=all_scopes
        )
        sql += scope_sql
        params.extend(scope_params)
        with self._lock:
            rows = [dict(row) for row in self._conn.execute(sql, tuple(params)).fetchall()]
        for row in rows:
            session_id = str(row.get("session_id") or "")
            if vector_scores:
                relevance = max(0.0, float(vector_scores.get(session_id, 0.0)))
            else:
                relevance = 0.5
            row["_temporal_relevance"] = relevance
        return rows

    def search_summaries_hybrid(
        self,
        query: str,
        *,
        vector_scores: dict[str, float] | None = None,
        limit: int = 3,
        peer_id: str = "",
        workspace_id: str = "",
        scope_id: str = "",
        scope_ids: Sequence[str] | None = None,
        all_scopes: bool = False,
        weights: dict[str, float] | None = None,
        min_match_score: float = 0.0,
        min_vector: float = 0.0,
        stats_out: dict[str, Any] | None = None,
        query_vector: Sequence[float] | None = None,
        turn_retrieval_enabled: bool = False,
        turn_limit: int = 40,
        turn_embedding_model: str | None = None,
        turn_fusion_mode: str = "adaptive_blend",
        turn_fusion_alpha_strong: float = 0.25,
        turn_fusion_alpha_weak: float = 0.75,
        turn_strong_summary_threshold: float = 0.60,
        advice_fusion_alpha: float = 0.0,
        global_coverage_gate: float = 0.72,
        global_coverage_drop: bool = True,
        global_answer_type_gate: bool = True,
        global_answer_type_max_coverage: float = 1.0,
        global_answer_type_drop: bool = False,
        global_gate_skip_advice: bool = True,
        global_coverage_drop_top_score: float = 0.70,
        global_coverage_borderline_floor: float = 0.65,
        global_coverage_borderline_top_score: float = 0.75,
        temporal_arm_weight: float = 0.0,
        temporal_arm_limit: int = 10,
        temporal_bucket_count: int = 8,
        temporal_reference: str = "",
        temporal_min_score: float = 0.25,
        entity_graph_weight: float = 0.0,
        entity_graph_hops: int = 2,
        entity_graph_seed_limit: int = 5,
        entity_graph_limit: int = 10,
        multilingual_fallback: bool = False,
        multilingual_min_vector: float = 0.36,
        multilingual_min_match: float = 0.37,
        multilingual_high_vector: float = 0.40,
        multilingual_high_vector_match: float = 0.30,
        multilingual_lexical_floor: float = 0.40,
        multilingual_lexical_min_vector: float = 0.30,
        multilingual_candidate_match: float = 0.20,
        multilingual_candidate_vector: float = 0.05,
        trace_out: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """Two-stage FTS5 + vector search over session summaries.

        Stage 1 takes separate top-K FTS and vector pools. Stage 2 fuses their
        ranks with RRF, adds calibrated semantic/lexical features, and applies
        the signal-aware relevance gate.
        """
        terms = _query_terms(query)
        multilingual = bool(
            multilingual_fallback
            and vector_scores
            and is_indonesian_query(query)
        )
        max_vector = 0.0
        max_match = 0.0
        if not terms and not vector_scores and float(temporal_arm_weight) <= 0.0:
            if stats_out is not None:
                stats_out.update(
                    {
                        "candidates": 0,
                        "passed": 0,
                        "gate_dropped": 0,
                        "top_score": 0.0,
                        "multilingual_fallback": multilingual,
                    }
                )
            return self.recent_summaries(
                limit=limit,
                peer_id=peer_id,
                workspace_id=workspace_id,
                scope_id=scope_id,
                scope_ids=scope_ids,
                all_scopes=all_scopes,
            )
        limit = max(1, min(int(limit), 50))
        weights = {
            "vector": 0.55,
            "bm25": 0.30,
            "recency": 0.15,
            **(weights or {}),
        }
        trace_channels: dict[str, list[dict[str, Any]]] = {}
        trace_candidates = [] if trace_out is not None else None
        if trace_out is not None:
            trace_channels = {
                "fts5": [],
                "vector": [],
                "temporal": [],
                "graph_links": [],
            }
            trace_out.update(
                {
                    "query": query,
                    "weights": dict(weights),
                    "channels": trace_channels,
                    "candidates": trace_candidates,
                }
            )
        if temporal_arm_weight > 0.0:
            trace_channels["temporal"] = []
        if entity_graph_weight > 0.0:
            trace_channels["graph_links"] = []

        # Stage 1: independent candidate pools.
        fts_rows: list[dict[str, Any]] = []
        if terms:
            fts_rows = self.search_summaries(
                query,
                limit=CANDIDATE_POOL,
                peer_id=peer_id,
                workspace_id=workspace_id,
                scope_id=scope_id,
                scope_ids=scope_ids,
                all_scopes=all_scopes,
            )
        vector_rank: dict[str, int] = {}
        if vector_scores:
            ranked_vectors = sorted(
                (
                    (str(session_id), max(0.0, float(score)))
                    for session_id, score in vector_scores.items()
                    if float(score) > 0.0
                ),
                key=lambda pair: pair[1],
                reverse=True,
            )[:CANDIDATE_POOL]
            vector_rank = {
                session_id: rank
                for rank, (session_id, _score) in enumerate(ranked_vectors, start=1)
            }
        candidates: dict[str, dict[str, Any]] = {
            str(row["session_id"]): dict(row) for row in fts_rows
        }
        if vector_rank:
            ids = list(vector_rank)
            placeholders = ",".join("?" for _ in ids)
            sql = (
                f"SELECT * FROM session_summaries WHERE session_id IN ({placeholders}) "
                f"AND {_active_summary_sql('session_summaries')}"
            )
            params: list[Any] = list(ids)
            if peer_id:
                sql += " AND peer_id = ?"
                params.append(peer_id)
            if workspace_id:
                sql += " AND workspace_id = ?"
                params.append(workspace_id)
            scope_sql, scope_params = _scope_predicate(
                "scope_id",
                scope_id=scope_id,
                scope_ids=scope_ids,
                all_scopes=all_scopes,
            )
            sql += scope_sql
            params.extend(scope_params)
            with self._lock:
                rows = self._conn.execute(sql, tuple(params)).fetchall()
            for row in rows:
                candidates.setdefault(str(row["session_id"]), dict(row))

        if trace_out is not None:
            trace_channels["fts5"] = [
                {
                    "session_id": str(row.get("session_id") or ""),
                    "rank": rank,
                }
                for rank, row in enumerate(fts_rows, start=1)
            ]
            trace_channels["vector"] = [
                {
                    "session_id": session_id,
                    "rank": rank,
                    "score": round(float(vector_scores.get(session_id) or 0.0), 6),
                }
                for rank, session_id in enumerate(vector_rank, start=1)
            ]

        # Stage 1b: turn-level candidate generation. A strong turn can rescue
        # a session whose summary/card missed the summary pool.
        summary_candidate_ids = set(candidates)
        turn_info: dict[str, dict[str, Any]] = {}
        turn_rescued: set[str] = set()
        turn_hits: list[dict[str, Any]] = []
        if turn_retrieval_enabled:
            store = self._turn_store()
            if store is not None:
                try:
                    turn_hits = store.search_turn_chunks(
                        query,
                        query_vector=query_vector,
                        limit=max(1, int(turn_limit)),
                        peer_id=peer_id,
                        workspace_id=workspace_id,
                        scope_id=scope_id,
                        scope_ids=scope_ids,
                        all_scopes=all_scopes,
                        embedding_model=turn_embedding_model,
                    )
                except Exception:
                    turn_hits = []
        if turn_hits:
            for hit in turn_hits:
                session_id = str(hit.get("session_id") or "")
                if not session_id or session_id in candidates:
                    continue
                row = self.get_summary(session_id)
                if row is not None:
                    candidates[session_id] = row
                    if session_id not in summary_candidate_ids:
                        turn_rescued.add(session_id)
            vector_order = sorted(
                range(len(turn_hits)),
                key=lambda index: float(turn_hits[index].get("vector_score", 0.0)),
                reverse=True,
            )
            bm25_order = sorted(
                range(len(turn_hits)),
                key=lambda index: float(turn_hits[index].get("bm25_score", 0.0)),
                reverse=True,
            )
            vector_rank = {
                index: rank for rank, index in enumerate(vector_order, start=1)
            }
            bm25_rank = {
                index: rank for rank, index in enumerate(bm25_order, start=1)
            }
            now_for_turns = datetime.now(timezone.utc)
            grouped: dict[str, list[tuple[float, dict[str, Any]]]] = {}
            for index, hit in enumerate(turn_hits):
                session_id = str(hit.get("session_id") or "")
                if not session_id:
                    continue
                turn_vector = max(0.0, float(hit.get("vector_score", 0.0)))
                turn_bm25 = max(0.0, float(hit.get("bm25_score", 0.0)))
                turn_anchor = max(
                    0.0, float(hit.get("lexical_anchor_score", 0.0))
                )
                turn_recency = _recency_score(hit.get("created_at"), now_for_turns)
                turn_base = (
                    weights["vector"] * turn_vector
                    + weights["bm25"] * turn_bm25
                    + weights["recency"] * turn_recency
                )
                turn_rrf = fused_rrf(
                    vector_rank.get(index),
                    bm25_rank.get(index),
                    vector_weight=weights["vector"],
                    bm25_weight=weights["bm25"],
                )
                calibrated = max(
                    0.0,
                    min(
                        1.0,
                        0.65 * turn_base + 0.25 * turn_rrf + 0.10 * turn_anchor,
                    ),
                )
                grouped.setdefault(session_id, []).append((calibrated, hit))
            for session_id, hits in grouped.items():
                hits.sort(key=lambda pair: pair[0], reverse=True)
                best_score, best_hit = hits[0]
                base_score = best_score
                clean_events = {
                    int(hit.get("event_id") or 0)
                    for score, hit in hits
                    if score >= 0.35
                }
                clean_events.discard(0)
                bonus = min(0.05, 0.02 * max(0, len(clean_events) - 1))
                turn_info[session_id] = {
                    "score": min(1.0, base_score + bonus),
                    "count": len(clean_events),
                    "best_vector": max(
                        0.0, float(best_hit.get("vector_score", 0.0))
                    ),
                    "best_anchor": max(
                        0.0, float(best_hit.get("lexical_anchor_score", 0.0))
                    ),
                    "chunk": {
                        "event_id": int(best_hit.get("event_id") or 0),
                        "chunk_index": int(best_hit.get("chunk_index") or 0),
                        "role": str(best_hit.get("role") or ""),
                        "content": str(best_hit.get("content") or ""),
                        "created_at": str(best_hit.get("created_at") or ""),
                        "turn_score": round(best_score, 6),
                        "turn_vector": round(
                            max(0.0, float(best_hit.get("vector_score", 0.0))), 6
                        ),
                        "turn_bm25": round(
                            max(0.0, float(best_hit.get("bm25_score", 0.0))), 6
                        ),
                        "turn_anchor_hits": round(
                            max(
                                0.0,
                                float(best_hit.get("lexical_anchor_score", 0.0)),
                            ),
                            6,
                        ),
                    },
                }
        # Stage 1c: temporal and entity-graph candidate arms. Both are
        # local SQLite operations and are disabled unless their weight is > 0.
        temporal_scores: dict[str, float] = {}
        temporal_label = ""
        if temporal_arm_weight > 0.0:
            reference = self._parse_iso_datetime(temporal_reference)
            if reference is None:
                reference = self._latest_session_datetime(
                    peer_id=peer_id,
                    workspace_id=workspace_id,
                    scope_id=scope_id,
                    scope_ids=scope_ids,
                    all_scopes=all_scopes,
                )
            window = parse_temporal_window(query, reference)
            if window is not None:
                temporal_label = window.label
                temporal_rows = self._temporal_candidates(
                    window,
                    vector_scores=vector_scores,
                    peer_id=peer_id,
                    workspace_id=workspace_id,
                    scope_id=scope_id,
                    scope_ids=scope_ids,
                    all_scopes=all_scopes,
                )
                selected_temporal = select_with_temporal_coverage(
                    temporal_rows,
                    window.start,
                    window.end,
                    max(1, int(temporal_arm_limit)),
                    buckets=max(1, int(temporal_bucket_count)),
                    date_getter=lambda row: self._parse_iso_datetime(
                        str(
                            row.get("occurred_at")
                            or row.get("started_at")
                            or row.get("updated_at")
                            or ""
                        )
                    ),
                    relevance_getter=lambda row: float(
                        row.get("_temporal_relevance", 0.0)
                    ),
                )
                for row in selected_temporal:
                    session_id = str(row.get("session_id") or "")
                    if not session_id:
                        continue
                    moment = self._parse_iso_datetime(
                        str(
                            row.get("occurred_at")
                            or row.get("started_at")
                            or row.get("updated_at")
                            or ""
                        )
                    )
                    proximity = window.proximity(moment) if moment else 0.0
                    relevance = float(row.get("_temporal_relevance", 0.0))
                    temporal_scores[session_id] = max(
                        temporal_scores.get(session_id, 0.0),
                        max(0.0, min(1.0, 0.5 * relevance + 0.5 * proximity)),
                    )
                    candidates.setdefault(session_id, row)

        graph_scores: dict[str, float] = {}
        if entity_graph_weight > 0.0:
            graph = self._session_graph()
            count_row = self._conn.execute(
                "SELECT COUNT(*) AS n, COALESCE(MAX(updated_at), '') AS max_updated "
                "FROM session_summaries"
            ).fetchone()
            count = int(count_row["n"] or 0) if count_row is not None else 0
            max_updated = str(count_row["max_updated"] or "") if count_row is not None else ""
            if graph.is_stale(count, max_updated):
                summary_rows = [
                    dict(row)
                    for row in self._conn.execute(
                        "SELECT * FROM session_summaries"
                    ).fetchall()
                ]
                graph.ensure_index(summary_rows)
            fts_rank = {
                str(row["session_id"]): rank
                for rank, row in enumerate(fts_rows, start=1)
            }
            seed_ids = sorted(
                candidates,
                key=lambda sid: min(
                    vector_rank.get(sid, 999), fts_rank.get(sid, 999)
                ),
            )[: max(1, int(entity_graph_seed_limit))]
            graph_scores = graph.search(
                query,
                seed_ids,
                limit=max(1, int(entity_graph_limit)),
                hops=max(1, int(entity_graph_hops)),
                peer_id=peer_id,
                workspace_id=workspace_id,
                scope_ids=scope_ids,
                all_scopes=all_scopes,
            )
            for session_id in graph_scores:
                if session_id in candidates:
                    continue
                row = self.get_summary(session_id)
                if row is not None:
                    candidates[session_id] = row
        if trace_out is not None:
            trace_channels["temporal"] = [
                {"session_id": key, "score": round(float(value), 6), "label": temporal_label}
                for key, value in sorted(
                    temporal_scores.items(), key=lambda item: item[1], reverse=True
                )
            ]
            trace_channels["graph_links"] = [
                {"session_id": key, "score": round(float(value), 6)}
                for key, value in sorted(
                    graph_scores.items(), key=lambda item: item[1], reverse=True
                )
            ]
            trace_out["turn_candidates"] = [
                {
                    "session_id": key,
                    "score": round(float(value.get("score") or 0.0), 6),
                    "count": int(value.get("count") or 0),
                }
                for key, value in turn_info.items()
            ]
            trace_out["temporal_label"] = temporal_label

        if not candidates:
            if stats_out is not None:
                stats_out.update(
                    {
                        "candidates": 0,
                        "passed": 0,
                        "gate_dropped": 0,
                        "top_score": 0.0,
                        "multilingual_fallback": multilingual,
                    }
                )
            return []

        # Stage 2: RRF + calibrated features + exact lexical anchors.
        candidate_count = len(candidates)
        gate_dropped = 0
        now = datetime.now(timezone.utc)
        bm25_rank = {
            str(row["session_id"]): rank
            for rank, row in enumerate(fts_rows, start=1)
        }
        fts_magnitudes = [
            abs(float(row["rank"]))
            for row in fts_rows
            if row.get("rank") is not None
        ]
        max_bm25 = max(fts_magnitudes) if fts_magnitudes else 0.0
        candidate_texts = [
            " ".join(
                str(row.get(field) or "")
                for field in ("title", "card", "summary", "topics")
            )
            for row in candidates.values()
        ]
        anchors = extract_query_anchors(query, candidate_texts)
        scored: list[dict[str, Any]] = []
        for session_id, row in candidates.items():
            rank = row.get("rank")
            bm25_score = 0.0
            if rank is not None and max_bm25 > 0.0:
                try:
                    bm25_score = min(1.0, abs(float(rank)) / max_bm25)
                except (TypeError, ValueError):
                    bm25_score = 0.0
            vector_score = (
                max(0.0, float(vector_scores.get(session_id, 0.0)))
                if vector_scores
                else 0.0
            )
            recency = _recency_score(row.get("updated_at"), now)
            rrf_score = fused_rrf(
                vector_rank.get(session_id),
                bm25_rank.get(session_id),
                vector_weight=weights["vector"],
                bm25_weight=weights["bm25"],
            )
            anchor_score = anchor_match_score(
                " ".join(
                    str(row.get(field) or "")
                    for field in ("title", "card", "summary", "topics")
                ),
                anchors,
            )
            base = (
                weights["vector"] * vector_score
                + weights["bm25"] * bm25_score
                + weights["recency"] * recency
            )
            match_score = max(
                0.0,
                min(1.0, 0.65 * base + 0.25 * rrf_score + 0.10 * anchor_score),
            )
            row["bm25_score"] = round(bm25_score, 6)
            row["vector_score"] = round(vector_score, 6)
            row["rrf_score"] = round(rrf_score, 6)
            row["anchor_score"] = round(anchor_score, 6)
            row["summary_card_score"] = round(match_score, 6)
            info = turn_info.get(session_id)
            gate_match = match_score
            if info is not None:
                turn_score = float(info["score"])
                if turn_fusion_mode == "summary_only":
                    fused_score = match_score
                elif turn_fusion_mode == "adaptive_blend":
                    if turn_score > match_score:
                        alpha = (
                            float(turn_fusion_alpha_strong)
                            if match_score >= float(turn_strong_summary_threshold)
                            else float(turn_fusion_alpha_weak)
                        )
                        if (
                            float(advice_fusion_alpha) >= 0.0
                            and is_advice_query(query)
                        ):
                            alpha = float(advice_fusion_alpha)
                        fused_score = match_score + alpha * (
                            turn_score - match_score
                        )
                    else:
                        fused_score = match_score
                else:
                    fused_score = max(match_score, turn_score)
                row["match_score"] = round(fused_score, 6)
                row["turn_maxp_score"] = round(turn_score, 6)
                row["turn_hits"] = int(info["count"])
                row["best_turn_chunk"] = info["chunk"]
                row["rescued_by_turn"] = session_id in turn_rescued
                gate_match = fused_score
                gate_vector = max(vector_score, float(info["best_vector"]))
                gate_anchor = max(anchor_score, float(info["best_anchor"]))
                if turn_fusion_mode == "summary_only":
                    gate_match = match_score
                    gate_vector = vector_score
                    gate_anchor = anchor_score
            else:
                # No-penalty fallback: sessions without indexed turn chunks
                # keep the base summary/card score without a turn penalty.
                row["match_score"] = round(match_score, 6)
                row["turn_maxp_score"] = 0.0
                row["turn_hits"] = 0
                row["best_turn_chunk"] = None
                row["rescued_by_turn"] = False
                gate_vector = vector_score
                gate_anchor = anchor_score
            graph_score = float(graph_scores.get(session_id, 0.0))
            temporal_score = float(temporal_scores.get(session_id, 0.0))
            boost = (
                max(0.0, float(entity_graph_weight)) * graph_score
                + max(0.0, float(temporal_arm_weight)) * temporal_score
            )
            if boost > 0.0:
                boosted = float(row.get("match_score", 0.0)) + boost * (
                    1.0 - float(row.get("match_score", 0.0))
                )
                row["match_score"] = round(min(1.0, boosted), 6)
                gate_match = max(gate_match, float(row["match_score"]))
            row["graph_score"] = round(graph_score, 6)
            row["temporal_score"] = round(temporal_score, 6)
            if multilingual:
                candidate_ok = (
                    gate_match >= float(multilingual_candidate_match)
                    and gate_vector >= float(multilingual_candidate_vector)
                )
            else:
                candidate_ok = passes_signal_gate(
                    match_score=gate_match,
                    vector_score=gate_vector,
                    anchor_score=gate_anchor,
                    anchors=anchors,
                    min_match_score=min_match_score,
                    min_vector=min_vector,
                )
            row["temporal_admitted"] = False
            if (
                not candidate_ok
                and temporal_score >= max(0.0, float(temporal_min_score))
            ):
                # Temporal SQL matches are admitted on their own calibrated
                # arm; they may have no vector hit at all.  This remains
                # bounded by window proximity and the temporal coverage cap.
                candidate_ok = True
                row["temporal_admitted"] = True
            if trace_out is not None:
                trace_candidates.append(
                    {
                        "session_id": session_id,
                        "status": "passed" if candidate_ok else "dropped",
                        "reason": "" if candidate_ok else "below_score_floor",
                        "channels": {
                            "fts5_rank": bm25_rank.get(session_id),
                            "vector_rank": vector_rank.get(session_id),
                            "vector_score": round(vector_score, 6),
                            "bm25_score": round(bm25_score, 6),
                        },
                        "rrf_score": round(rrf_score, 6),
                        "modifiers": {
                            "recency": round(recency, 6),
                            "graph": round(graph_score, 6),
                            "temporal": round(temporal_score, 6),
                        },
                        "match_score": round(
                            float(row.get("match_score") or 0.0), 6
                        ),
                        "turn_maxp_score": round(
                            float(row.get("turn_maxp_score") or 0.0), 6
                        ),
                        "title": str(row.get("title") or "")[:160],
                    }
                )
            if not candidate_ok:
                gate_dropped += 1
                continue
            scored.append(row)
        if not multilingual and (
            float(min_match_score) > 0.0 or float(min_vector) > 0.0
        ):
            scored = apply_relative_margin(scored)
        scored.sort(key=lambda row: row["match_score"], reverse=True)
        global_gate_active = (
            global_coverage_gate > 0.0 or global_answer_type_gate
        ) and not (global_gate_skip_advice and is_advice_query(query))
        if global_gate_active and scored:
            evidence_text = " ".join(
                " ".join(
                    str(row.get(field) or "")
                    for field in ("title", "card", "summary")
                )
                + " "
                + str((row.get("best_turn_chunk") or {}).get("content") or "")
                for row in scored[: max(1, int(limit))]
            )
            if multilingual:
                top_rows = scored[: max(1, int(limit))]
                max_vector = max(
                    (float(row.get("vector_score", 0.0)) for row in top_rows),
                    default=0.0,
                )
                max_match = max(
                    (float(row.get("match_score", 0.0)) for row in top_rows),
                    default=0.0,
                )
                semantic_ok = semantic_fallback_admits(
                    max_vector,
                    max_match,
                    min_vector=float(multilingual_min_vector),
                    min_match=float(multilingual_min_match),
                    high_vector=float(multilingual_high_vector),
                    high_vector_match=float(multilingual_high_vector_match),
                )
                lexical_coverage = evidence_coverage(query, evidence_text)
                lexical_ok = (
                    lexical_coverage >= float(multilingual_lexical_floor)
                    and max_vector >= float(multilingual_lexical_min_vector)
                )
                if not (semantic_ok or lexical_ok):
                    temporal_kept = [
                        row for row in scored if row.get("temporal_admitted")
                    ]
                    scored = temporal_kept[:limit]
            else:
                combined_coverage = evidence_coverage(query, evidence_text)
                coverage_ok = (
                    global_coverage_gate <= 0.0
                    or combined_coverage >= float(global_coverage_gate)
                )
                if (
                    not coverage_ok
                    and global_coverage_drop_top_score > 0.0
                    and scored
                ):
                    top_row = scored[0]
                    top_score = max(
                        float(top_row.get("summary_card_score", 0.0)),
                        float(top_row.get("turn_maxp_score", 0.0)),
                    )
                    if combined_coverage < float(global_coverage_borderline_floor):
                        if top_score >= float(global_coverage_drop_top_score):
                            coverage_ok = True
                    elif global_coverage_borderline_top_score > 0.0:
                        if top_score >= float(
                            global_coverage_borderline_top_score
                        ):
                            coverage_ok = True
                answer_ok = (
                    not global_answer_type_gate
                    or combined_coverage > float(global_answer_type_max_coverage)
                    or answer_type_satisfied(query, evidence_text)
                )
                if not coverage_ok or not answer_ok:
                    drop = (not coverage_ok and global_coverage_drop) or (
                        not answer_ok and global_answer_type_drop
                    )
                    if drop:
                        temporal_kept = [
                            row for row in scored if row.get("temporal_admitted")
                        ]
                        scored = temporal_kept[:limit]
                    else:
                        filtered: list[dict[str, Any]] = []
                        for row in scored:
                            if (
                                float(row.get("turn_maxp_score", 0.0))
                                > float(row.get("summary_card_score", 0.0))
                                or row.get("rescued_by_turn")
                            ):
                                summary_score = float(
                                    row.get("summary_card_score", 0.0)
                                )
                                if not passes_signal_gate(
                                    match_score=summary_score,
                                    vector_score=float(row.get("vector_score", 0.0)),
                                    anchor_score=float(row.get("anchor_score", 0.0)),
                                    anchors=anchors,
                                    min_match_score=min_match_score,
                                    min_vector=min_vector,
                                ):
                                    continue
                                row["match_score"] = round(summary_score, 6)
                                row["turn_maxp_score"] = 0.0
                                row["best_turn_chunk"] = None
                                row["turn_hits"] = 0
                                row["rescued_by_turn"] = False
                            filtered.append(row)
                        scored = filtered
        selected = scored[:limit]
        if stats_out is not None:
            stats_out.update(
                {
                    "candidates": candidate_count,
                    "passed": len(scored),
                    "gate_dropped": max(0, candidate_count - len(scored)),
                    "top_score": float(selected[0]["match_score"]) if selected else 0.0,
                    "turn_candidates": len(turn_info),
                    "turn_rescued": sum(
                        1 for row in scored if row.get("rescued_by_turn")
                    ),
                    "turn_fused": sum(
                        1
                        for row in scored
                        if float(row.get("turn_maxp_score", 0.0))
                        > float(row.get("summary_card_score", 0.0))
                    ),
                    "temporal_candidates": len(temporal_scores),
                    "temporal_window": temporal_label,
                    "graph_candidates": len(graph_scores),
                    "multilingual_fallback": multilingual,
                    "multilingual_max_vector": (
                        round(max_vector, 6) if multilingual else 0.0
                    ),
                    "multilingual_max_match": (
                        round(max_match, 6) if multilingual else 0.0
                    ),
                }
            )
        if trace_out is not None:
            trace_out.update(
                {
                    "candidate_count": candidate_count,
                    "passed": len(scored),
                    "gate_dropped": max(0, candidate_count - len(scored)),
                    "selected_ids": [
                        str(row.get("session_id") or "") for row in selected
                    ],
                }
            )
        return selected

    # -- deletion and retention -------------------------------------------

    def is_session_deleted(self, session_id: str) -> bool:
        with self._lock:
            row = self._conn.execute(
                "SELECT 1 FROM deleted_sessions WHERE session_id = ?",
                (str(session_id or ""),),
            ).fetchone()
        return row is not None

    def list_deleted_sessions(
        self,
        *,
        limit: int = 100,
        peer_id: str = "",
        workspace_id: str = "",
        scope_id: str = "",
        scope_ids: Sequence[str] | None = None,
        all_scopes: bool = False,
    ) -> list[dict[str, Any]]:
        limit = max(1, min(int(limit), 10000))
        sql = "SELECT * FROM deleted_sessions WHERE 1=1"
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
        sql += " ORDER BY deleted_at DESC, session_id DESC LIMIT ?"
        params.append(limit)
        with self._lock:
            rows = self._conn.execute(sql, tuple(params)).fetchall()
        return [dict(row) for row in rows]

    def deleted_session_count(
        self,
        *,
        peer_id: str = "",
        workspace_id: str = "",
        scope_id: str = "",
        scope_ids: Sequence[str] | None = None,
        all_scopes: bool = False,
    ) -> int:
        sql = "SELECT COUNT(*) AS n FROM deleted_sessions WHERE 1=1"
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

    def soft_delete_session(
        self,
        session_id: str,
        *,
        peer_id: str = "",
        workspace_id: str = "",
        scope_id: str = "",
    ) -> dict[str, Any]:
        """Move a session to Trash without touching its events or facts."""

        sid = str(session_id or "").strip()
        if not sid:
            raise ValueError("session_id is required")
        existing = self.get_summary(sid, include_deleted=True)
        with self._lock:
            event_count = int(
                self._conn.execute(
                    "SELECT COUNT(*) AS n FROM events WHERE session_id = ?",
                    (sid,),
                ).fetchone()["n"]
            )
        if existing is None and event_count == 0:
            return {"status": "not_found", "session_id": sid}
        now = utc_now()
        title = str(
            (existing or {}).get("title")
            or (existing or {}).get("summary")
            or f"Session {sid}"
        )
        summary = str((existing or {}).get("summary") or "")
        peer = str((existing or {}).get("peer_id") or peer_id or "local-user")
        workspace = str(
            (existing or {}).get("workspace_id") or workspace_id or "hermes"
        )
        scope = str((existing or {}).get("scope_id") or scope_id or "")
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT INTO deleted_sessions (
                    session_id, peer_id, workspace_id, scope_id,
                    title, summary, deleted_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(session_id) DO UPDATE SET
                    peer_id = excluded.peer_id,
                    workspace_id = excluded.workspace_id,
                    scope_id = excluded.scope_id,
                    title = excluded.title,
                    summary = excluded.summary,
                    deleted_at = excluded.deleted_at
                """,
                (sid, peer, workspace, scope, title[:200], summary, now),
            )
            self._conn.execute(
                "UPDATE session_summaries SET deleted_at = ? "
                "WHERE session_id = ? AND deleted_at IS NULL",
                (now, sid),
            )
        return {
            "status": "trashed",
            "session_id": sid,
            "title": title,
            "deleted_at": now,
        }

    def restore_session(self, session_id: str) -> dict[str, Any]:
        sid = str(session_id or "").strip()
        if not sid:
            raise ValueError("session_id is required")
        with self._lock:
            tombstone = self._conn.execute(
                "SELECT * FROM deleted_sessions WHERE session_id = ?", (sid,)
            ).fetchone()
        summary = self.get_summary(sid, include_deleted=True)
        if tombstone is None and not (summary and summary.get("deleted_at")):
            return {"status": "not_found", "session_id": sid}
        now = utc_now()
        with self._lock, self._conn:
            self._conn.execute(
                "DELETE FROM deleted_sessions WHERE session_id = ?", (sid,)
            )
            self._conn.execute(
                "UPDATE session_summaries SET deleted_at = NULL, updated_at = ? "
                "WHERE session_id = ?",
                (now, sid),
            )
        title = str(
            (tombstone["title"] if tombstone is not None else "")
            or (summary or {}).get("title")
            or f"Session {sid}"
        )
        return {"status": "restored", "session_id": sid, "title": title}

    def purge_session(
        self,
        session_id: str,
        *,
        include_facts: bool = False,
        dry_run: bool = False,
        peer_id: str = "",
        workspace_id: str = "",
        scope_id: str = "",
        scope_ids: Sequence[str] | None = None,
        all_scopes: bool = False,
    ) -> dict[str, Any]:
        """Remove every row owned by one archived session.

        Facts are durable and stay by default. With ``include_facts=True``,
        hard-delete facts whose source event belongs to this session, facts
        promoted from it (``source_session_id``), and facts referenced by a
        session learning (``session_learnings.fact_id``).

        Chunks are removed by ``session_id`` *and* by the events they point at
        before the events themselves disappear, so a chunk with a mismatched
        ``session_id`` cannot survive its event.  Jobs are matched through
        ``json_extract`` for both snake_case and camelCase session/event keys.
        All lookups are subqueries; no row ids are materialized into an
        ``IN (?, ?, ...)`` list.
        """

        sid = _normalize_session_id(session_id)
        scoped = bool(
            peer_id or workspace_id or scope_id or scope_ids is not None
        )
        if scoped:
            with self._lock:
                owner_rows: list[tuple[str, str, str]] = []
                for table in (
                    "events",
                    "observations",
                    "session_summaries",
                    "session_learnings",
                    "session_learning_watermarks",
                    "deleted_sessions",
                ):
                    if _table_exists(self._conn, table):
                        owner_rows.extend(
                            (
                                str(row["peer_id"] or ""),
                                str(row["workspace_id"] or ""),
                                str(row["scope_id"] or ""),
                            )
                            for row in self._conn.execute(
                                f"SELECT DISTINCT peer_id, workspace_id, scope_id "
                                f"FROM {table} WHERE session_id = ?",
                                (sid,),
                            ).fetchall()
                        )
                if _table_exists(self._conn, "session_scopes"):
                    owner_rows.extend(
                        (
                            "",
                            str(row["workspace_id"] or ""),
                            str(row["scope_id"] or ""),
                        )
                        for row in self._conn.execute(
                            "SELECT DISTINCT workspace_id, scope_id "
                            "FROM session_scopes WHERE session_id = ?",
                            (sid,),
                        ).fetchall()
                    )
                for row_peer, row_workspace, row_scope in owner_rows:
                    if peer_id and row_peer and row_peer != peer_id:
                        raise ValueError(
                            "session is outside the current peer scope"
                        )
                    if (
                        workspace_id
                        and row_workspace
                        and row_workspace != workspace_id
                    ):
                        raise ValueError(
                            "session is outside the current workspace scope"
                        )
                    if all_scopes:
                        continue
                    if scope_ids is not None:
                        allowed_scopes = {
                            str(value or "") for value in scope_ids
                        }
                        if row_scope not in allowed_scopes:
                            raise ValueError(
                                "session is outside the current read scope"
                            )
                    elif scope_id and row_scope != str(scope_id or ""):
                        raise ValueError(
                            "session is outside the current read scope"
                        )
                if not owner_rows:
                    orphan_owner = False
                    for table in ("session_entities", "jobs"):
                        if not _table_exists(self._conn, table):
                            continue
                        if table == "jobs":
                            job_where, job_params = _job_session_clause(
                                self._conn, sid
                            )
                            count = int(
                                self._conn.execute(
                                    f"SELECT COUNT(*) FROM jobs WHERE {job_where}",
                                    job_params,
                                ).fetchone()[0]
                            )
                            if count:
                                orphan_owner = True
                        else:
                            count = int(
                                self._conn.execute(
                                    "SELECT COUNT(*) FROM session_entities "
                                    "WHERE session_id = ?",
                                    (sid,),
                                ).fetchone()[0]
                            )
                            if count:
                                orphan_owner = True
                    if orphan_owner:
                        raise ValueError(
                            "session ownership cannot be established; "
                            "refusing scoped purge"
                        )
        with self._lock:
            fact_clause, fact_params = _fact_scope_clause(self._conn, sid)
            if fact_clause != "0" and scoped:
                extra_clauses = [f"({fact_clause})"]
                extra_params = list(fact_params)
                if peer_id:
                    extra_clauses.append("peer_id = ?")
                    extra_params.append(str(peer_id))
                if workspace_id:
                    extra_clauses.append("workspace_id = ?")
                    extra_params.append(str(workspace_id))
                scope_sql, scope_params = _scope_predicate(
                    "scope_id",
                    scope_id=scope_id,
                    scope_ids=scope_ids,
                    all_scopes=all_scopes,
                )
                if scope_sql:
                    extra_clauses.append(scope_sql.strip()[4:].strip())
                    extra_params.extend(scope_params)
                fact_clause = " AND ".join(extra_clauses)
                fact_params = tuple(extra_params)
            preview = _session_purge_counts(
                self._conn,
                sid,
                include_facts=include_facts,
                fact_clause=fact_clause,
                fact_params=fact_params,
            )
        if dry_run:
            with self._lock:
                orphans = _foreign_key_orphans(self._conn)
            return {
                **preview,
                "dry_run": True,
                "orphans": orphans,
            }
        with self._lock, self._conn:
            chunks_deleted = _delete_rows(
                self._conn, "event_chunks", "session_id = ?", (sid,)
            )
            if _table_exists(self._conn, "events"):
                chunks_deleted += _delete_rows(
                    self._conn,
                    "event_chunks",
                    "event_id IN (SELECT id FROM events WHERE session_id = ?)",
                    (sid,),
                )

            observation_where = "session_id = ?"
            observation_params: list[Any] = [sid]
            if _table_exists(self._conn, "events"):
                observation_where += (
                    " OR event_id IN "
                    "(SELECT id FROM events WHERE session_id = ?)"
                )
                observation_params.append(sid)
            observations_deleted = _delete_rows(
                self._conn,
                "observations",
                observation_where,
                tuple(observation_params),
            )

            session_scopes_deleted = _delete_rows(
                self._conn, "session_scopes", "session_id = ?", (sid,)
            )

            # Jobs can still recreate facts or reprocess events, so remove them
            # while the events they reference are still queryable.
            job_where, job_params = _job_session_clause(self._conn, sid)
            jobs_deleted = _delete_rows(
                self._conn, "jobs", job_where, job_params
            )

            embeddings_deleted = _delete_rows(
                self._conn,
                "embeddings",
                "owner_type = 'summary' AND owner_id = ?",
                (sid,),
            )

            # Facts must be resolved before session_learnings is deleted,
            # because a learning's fact_id is part of the ownership path.
            facts_deleted = 0
            fact_history_deleted = 0
            fact_links_deleted = 0
            fact_outcomes_deleted = 0
            retrieval_feedback_deleted = 0
            if include_facts:
                if fact_clause != "0":
                    embeddings_deleted += _delete_rows(
                        self._conn,
                        "embeddings",
                        "owner_type = 'fact' AND owner_id IN "
                        "(SELECT CAST(id AS TEXT) FROM facts "
                        f"WHERE {fact_clause})",
                        fact_params,
                    )
                    fact_history_deleted = _delete_rows(
                        self._conn,
                        "fact_history",
                        f"fact_id IN (SELECT id FROM facts WHERE {fact_clause})",
                        fact_params,
                    )
                    fact_links_deleted = _delete_rows(
                        self._conn,
                        "fact_links",
                        "source_fact_id IN "
                        f"(SELECT id FROM facts WHERE {fact_clause}) "
                        "OR target_fact_id IN "
                        f"(SELECT id FROM facts WHERE {fact_clause})",
                        fact_params + fact_params,
                    )
                    fact_outcomes_deleted = _delete_rows(
                        self._conn,
                        "fact_outcomes",
                        f"fact_id IN (SELECT id FROM facts WHERE {fact_clause})",
                        fact_params,
                    )
                    retrieval_feedback_deleted = _delete_rows(
                        self._conn,
                        "retrieval_feedback",
                        f"fact_id IN (SELECT id FROM facts WHERE {fact_clause})",
                        fact_params,
                    )
                    facts_deleted = _delete_rows(
                        self._conn, "facts", fact_clause, fact_params
                    )

            if embeddings_deleted:
                bump_embedding_cache_epoch(self._conn)
            learning_where, learning_params = _learning_session_clause(
                self._conn, sid
            )
            learnings_deleted = _delete_rows(
                self._conn,
                "session_learnings",
                learning_where,
                learning_params,
            )
            learning_watermarks_deleted = _delete_rows(
                self._conn,
                "session_learning_watermarks",
                "session_id = ?",
                (sid,),
            )

            summaries_deleted = _delete_rows(
                self._conn, "session_summaries", "session_id = ?", (sid,)
            )
            trash_entries_deleted = _delete_rows(
                self._conn, "deleted_sessions", "session_id = ?", (sid,)
            )
            graph_entities_deleted = _delete_rows(
                self._conn, "session_entities", "session_id = ?", (sid,)
            )
            # Deleting the base rows fires the FTS5 delete triggers for
            # events, chunks, summaries, and facts.
            events_deleted = _delete_rows(
                self._conn, "events", "session_id = ?", (sid,)
            )
            # Purged events/facts leave provenance references behind on rows
            # that intentionally survive the purge (facts keep durable text;
            # observations keep their audit trail).  Detach only the dangling
            # pointers so lineage/reporting stays coherent.
            facts_unlinked = max(
                0,
                int(
                    self._conn.execute(
                        "UPDATE facts SET source_event_id = NULL, updated_at = ? "
                        "WHERE source_event_id IS NOT NULL AND NOT EXISTS ("
                        "SELECT 1 FROM events e "
                        "WHERE e.id = facts.source_event_id)",
                        (utc_now(),),
                    ).rowcount
                    or 0
                ),
            )
            observations_unlinked = max(
                0,
                int(
                    self._conn.execute(
                        "UPDATE observations SET event_id = NULL, updated_at = ? "
                        "WHERE event_id IS NOT NULL AND NOT EXISTS ("
                        "SELECT 1 FROM events e "
                        "WHERE e.id = observations.event_id)",
                        (utc_now(),),
                    ).rowcount
                    or 0
                ),
            )
            resolved_unlinked = max(
                0,
                int(
                    self._conn.execute(
                        "UPDATE observations SET resolved_fact_id = NULL, "
                        "updated_at = ? WHERE resolved_fact_id IS NOT NULL "
                        "AND NOT EXISTS (SELECT 1 FROM facts f "
                        "WHERE f.id = observations.resolved_fact_id)",
                        (utc_now(),),
                    ).rowcount
                    or 0
                ),
            )
            facts_unlinked += resolved_unlinked

        # Outside the transaction: report database-wide FK violations (the
        # only declared FK is event_chunks.event_id -> events.id).
        with self._lock:
            orphans = _foreign_key_orphans(self._conn)

        return {
            "session_id": sid,
            "session_found": bool(preview["session_found"]),
            "dry_run": False,
            "events_deleted": events_deleted,
            "summaries_deleted": summaries_deleted,
            "facts_deleted": facts_deleted,
            "turn_chunks_deleted": chunks_deleted,
            "observations_deleted": observations_deleted,
            "embeddings_deleted": embeddings_deleted,
            "learnings_deleted": learnings_deleted,
            "learning_watermarks_deleted": learning_watermarks_deleted,
            "session_scopes_deleted": session_scopes_deleted,
            "jobs_deleted": jobs_deleted,
            "trash_entries_deleted": trash_entries_deleted,
            "graph_entities_deleted": graph_entities_deleted,
            "events_fts_deleted": int(preview["events_fts_deleted"]),
            "event_chunks_fts_deleted": int(
                preview["event_chunks_fts_deleted"]
            ),
            "session_summaries_fts_deleted": int(
                preview["session_summaries_fts_deleted"]
            ),
            "facts_fts_deleted": int(preview["facts_fts_deleted"]),
            "fact_history_deleted": fact_history_deleted,
            "fact_links_deleted": fact_links_deleted,
            "fact_outcomes_deleted": fact_outcomes_deleted,
            "retrieval_feedback_deleted": retrieval_feedback_deleted,
            "linked_facts": int(preview.get("linked_facts") or 0),
            "facts_unlinked": facts_unlinked,
            "observations_unlinked": observations_unlinked,
            "orphans": orphans,
        }

    def purge_sessions(
        self, session_ids: Iterable[str], *, include_facts: bool = False
    ) -> dict[str, Any]:
        counter_keys = (
            "events_deleted",
            "summaries_deleted",
            "facts_deleted",
            "turn_chunks_deleted",
            "observations_deleted",
            "embeddings_deleted",
            "learnings_deleted",
            "learning_watermarks_deleted",
            "session_scopes_deleted",
            "jobs_deleted",
            "trash_entries_deleted",
            "graph_entities_deleted",
            "events_fts_deleted",
            "event_chunks_fts_deleted",
            "session_summaries_fts_deleted",
            "facts_fts_deleted",
            "fact_history_deleted",
            "fact_links_deleted",
            "fact_outcomes_deleted",
            "retrieval_feedback_deleted",
        )
        result: dict[str, Any] = {
            "sessions": 0,
            "sessions_found": 0,
            **{key: 0 for key in counter_keys},
            "linked_facts": 0,
            "orphans": 0,
        }
        for session_id in sorted(
            {str(item).strip() for item in session_ids if str(item).strip()}
        ):
            row = self.purge_session(session_id, include_facts=include_facts)
            if row.get("session_found"):
                result["sessions_found"] += 1
            # A session can own only chunks, observations, learnings, or a
            # queued job; count it whenever *any* deletion counter moved.
            if any(int(row.get(key) or 0) > 0 for key in counter_keys):
                result["sessions"] += 1
            for key in counter_keys:
                result[key] += int(row.get(key, 0))
            result["linked_facts"] += int(row.get("linked_facts") or 0)
            result["orphans"] = int(row.get("orphans") or 0)
        return result

    def cleanup_orphan_chunks(self) -> dict[str, Any]:
        """Explicit maintenance: drop chunks whose event no longer exists.

        This is deliberately never called from reads, searches, or schema
        opening; an operator (or a test) must ask for it.
        """

        with self._lock, self._conn:
            deleted = _delete_rows(
                self._conn,
                "event_chunks",
                "event_id NOT IN (SELECT id FROM events)",
            )
        with self._lock:
            orphans = _foreign_key_orphans(self._conn)
        return {"orphan_chunks_deleted": deleted, "orphans": orphans}

    def purge_orphan_chunks(self) -> dict[str, Any]:
        """Backward-friendly alias for :meth:`cleanup_orphan_chunks`."""

        return self.cleanup_orphan_chunks()

    def summarize_session_deterministic(
        self, session_id: str, *, source: str = "heuristic-prune"
    ) -> dict[str, Any]:
        """Create an offline extractive summary if the session lacks one.

        This is intentionally deterministic and never calls an LLM. It is used
        before destructive event pruning so a session that never reached
        ``on_session_end`` still keeps a searchable summary.
        """

        sid = _normalize_session_id(session_id)
        existing = self.get_summary(sid)
        if existing is not None:
            return {
                "status": "exists",
                "session_id": sid,
                "title": str(existing.get("title") or ""),
                "summary": str(existing.get("summary") or ""),
            }
        events = self._events_for_session(sid)
        if not events:
            return {"status": "empty", "session_id": sid}
        title = title_from_messages(events)
        summary, topics = build_summary(events, title=title)
        if not summary.strip():
            return {"status": "empty", "session_id": sid}
        first = events[0]
        last = events[-1]
        try:
            row = self.upsert_summary(
                sid,
                summary,
                title=title,
                topics=topics,
                message_count=len(events),
                started_at=str(first.get("created_at") or ""),
                ended_at=str(last.get("created_at") or ""),
                source=source,
                peer_id=str(first.get("peer_id") or "local-user"),
                workspace_id=str(first.get("workspace_id") or "hermes"),
                scope_id=str(first.get("scope_id") or ""),
            )
        except (sqlite3.Error, ValueError) as exc:
            return {"status": "failed", "session_id": sid, "error": str(exc)}
        if not row or row.get("deleted_at"):
            return {"status": "deleted", "session_id": sid}
        return {
            "status": "created",
            "session_id": sid,
            "title": str(row.get("title") or ""),
            "summary": str(row.get("summary") or ""),
            "topics": str(row.get("topics") or ""),
        }

    def refresh_summary_deterministic(
        self,
        session_id: str,
        *,
        source: str = "heuristic-evolution",
        max_events: int = 400,
    ) -> dict[str, Any]:
        """Rebuild one session summary deterministically (no LLM/network).

        Used by the proactive-evolution job when an older cross-session fact
        gains a new typed link; bounded to a single session's recent events.
        """

        sid = _normalize_session_id(session_id)
        if not sid:
            return {"status": "empty", "session_id": ""}
        events = self._events_for_session(sid)
        if not events:
            return {"status": "empty", "session_id": sid}
        if int(max_events) > 0:
            events = events[-int(max_events):]
        title = title_from_messages(events)
        summary, topics = build_summary(events, title=title)
        if not summary.strip():
            return {"status": "empty", "session_id": sid}
        first, last = events[0], events[-1]
        try:
            row = self.upsert_summary(
                sid,
                summary,
                title=title,
                topics=topics,
                message_count=len(events),
                started_at=str(first.get("created_at") or ""),
                ended_at=str(last.get("created_at") or ""),
                source=str(source or "heuristic-evolution"),
                peer_id=str(first.get("peer_id") or "local-user"),
                workspace_id=str(first.get("workspace_id") or "hermes"),
                scope_id=str(first.get("scope_id") or ""),
            )
        except (sqlite3.Error, ValueError) as exc:
            return {"status": "failed", "session_id": sid, "error": str(exc)}
        if not row or row.get("deleted_at"):
            return {"status": "deleted", "session_id": sid}
        return {
            "status": "refreshed",
            "session_id": sid,
            "title": str(row.get("title") or ""),
            "summary": str(row.get("summary") or ""),
            "topics": str(row.get("topics") or ""),
        }

    def prune_events(
        self,
        *,
        older_than_days: int = 0,
        max_events: int = 0,
        summarize_missing: bool = False,
        dry_run: bool = False,
    ) -> dict[str, Any]:
        """Delete old events while preserving a summary for affected sessions.

        A global ``max_events`` cap can remove a whole session, so cap pruning
        always attempts the deterministic summary path first. Sessions whose
        summary cannot be written are skipped instead of silently losing their
        only transcript.
        """

        older_than_days = max(0, int(older_than_days))
        max_events = max(0, int(max_events))
        safe_summaries = bool(summarize_missing or max_events > 0)
        with self._lock:
            where, params, cutoff, cap_event_id = _event_prune_plan(
                self._conn,
                older_than_days=older_than_days,
                max_events=max_events,
            )
            if not where:
                # Nothing matched the plan: report the same keys as the other
                # return paths so callers can read them without branch checks.
                return {
                    "dry_run": bool(dry_run),
                    "events_eligible": 0,
                    "events_deleted": 0,
                    "age_deleted": 0,
                    "cap_deleted": 0,
                    "sessions_affected": 0,
                    "summaries_created": 0,
                    "summaries_skipped": 0,
                    "skipped_sessions": [],
                    "skipped_events": 0,
                    "facts_unlinked": 0,
                    "observations_unlinked": 0,
                    "older_than_days": older_than_days,
                    "max_events": max_events,
                    "cutoff": cutoff,
                    "cap_event_id": cap_event_id,
                }
            rows = self._conn.execute(
                "SELECT session_id, COUNT(*) AS n FROM events "
                f"WHERE {where} GROUP BY session_id",
                params,
            ).fetchall()
        candidates = {
            str(row["session_id"]): int(row["n"]) for row in rows
        }
        if dry_run:
            required = 0
            if safe_summaries:
                required = sum(
                    1
                    for sid in candidates
                    if self.get_summary(sid) is None
                )
            return {
                "dry_run": True,
                "events_eligible": sum(candidates.values()),
                "events_deleted": 0,
                "age_deleted": 0,
                "cap_deleted": 0,
                "sessions_affected": len(candidates),
                "summaries_created": 0,
                "summaries_skipped": 0,
                "summaries_required": required,
                "skipped_sessions": [],
                "skipped_events": 0,
                "facts_unlinked": 0,
                "observations_unlinked": 0,
                "older_than_days": older_than_days,
                "max_events": max_events,
                "cutoff": cutoff,
                "cap_event_id": cap_event_id,
            }
        summaries_created = 0
        summaries_skipped = 0
        skipped_sessions: list[str] = []
        if safe_summaries:
            for sid in sorted(candidates):
                if self.get_summary(sid) is not None:
                    continue
                outcome = self.summarize_session_deterministic(sid)
                status = outcome.get("status")
                if status == "created":
                    summaries_created += 1
                elif status == "exists":
                    continue
                else:
                    summaries_skipped += 1
                    skipped_sessions.append(sid)
        skipped = set(skipped_sessions)
        skipped_events = sum(candidates[sid] for sid in skipped)

        with self._lock, self._conn:
            if older_than_days > 0:
                age_sql = "SELECT COUNT(*) FROM events WHERE created_at < ?"
                age_params: list[Any] = [cutoff]
                if skipped:
                    placeholders = ",".join("?" for _ in skipped)
                    age_sql += f" AND session_id NOT IN ({placeholders})"
                    age_params.extend(sorted(skipped))
                age_row = self._conn.execute(age_sql, age_params).fetchone()
                age_candidate = int(age_row[0] or 0) if age_row else 0
            else:
                age_candidate = 0
            delete_sql = f"DELETE FROM events WHERE {where}"
            delete_params: list[Any] = list(params)
            if skipped:
                placeholders = ",".join("?" for _ in skipped)
                delete_sql += f" AND session_id NOT IN ({placeholders})"
                delete_params.extend(sorted(skipped))
            cursor = self._conn.execute(delete_sql, delete_params)
            events_deleted = max(0, int(cursor.rowcount))
            facts_unlinked = max(
                0,
                int(
                    self._conn.execute(
                        "UPDATE facts SET source_event_id = NULL, updated_at = ? "
                        "WHERE source_event_id IS NOT NULL AND NOT EXISTS ("
                        "SELECT 1 FROM events e "
                        "WHERE e.id = facts.source_event_id)",
                        (utc_now(),),
                    ).rowcount
                    or 0
                ),
            )
            observations_unlinked = max(
                0,
                int(
                    self._conn.execute(
                        "UPDATE observations SET event_id = NULL, updated_at = ? "
                        "WHERE event_id IS NOT NULL AND NOT EXISTS ("
                        "SELECT 1 FROM events e "
                        "WHERE e.id = observations.event_id)",
                        (utc_now(),),
                    ).rowcount
                    or 0
                ),
            )
        age_deleted = min(events_deleted, age_candidate) if older_than_days > 0 else 0
        cap_deleted = (
            max(0, events_deleted - age_deleted) if max_events > 0 else 0
        )
        return {
            "dry_run": False,
            "events_eligible": sum(candidates.values()),
            "events_deleted": events_deleted,
            "age_deleted": age_deleted,
            "cap_deleted": cap_deleted,
            "sessions_affected": max(0, len(candidates) - len(skipped)),
            "summaries_created": summaries_created,
            "summaries_skipped": summaries_skipped,
            "skipped_sessions": sorted(skipped),
            "skipped_events": skipped_events,
            "older_than_days": older_than_days,
            "max_events": max_events,
            "cutoff": cutoff,
            "cap_event_id": cap_event_id,
            "facts_unlinked": facts_unlinked,
            "observations_unlinked": observations_unlinked,
        }

    # -- backfill ----------------------------------------------------------

    def backfill_state_db(
        self, state_db_path: str | Path, *, force: bool = False
    ) -> dict[str, Any]:
        state_path = Path(state_db_path).expanduser()
        if not state_path.exists():
            return {"status": "missing_state_db", "events_inserted": 0, "summaries": 0}
        with self._lock:
            marker = self._conn.execute(
                "SELECT value FROM meta WHERE key = ?", (BACKFILL_MARKER,)
            ).fetchone()
        if marker is not None and not force:
            return {"status": "already_backfilled", "events_inserted": 0, "summaries": 0}

        state = sqlite3.connect(f"file:{state_path}?mode=ro", uri=True)
        state.row_factory = sqlite3.Row
        events_inserted = 0
        summaries = 0
        try:
            sessions = state.execute(
                "SELECT id, title, started_at, ended_at, last_activity_at "
                "FROM sessions ORDER BY started_at"
            ).fetchall()
            for session in sessions:
                session_id = str(session["id"] or "")
                if not session_id:
                    continue
                message_rows = state.execute(
                    """
                    SELECT id, role, content, timestamp
                    FROM messages
                    WHERE session_id = ?
                      AND role IN ('user', 'assistant')
                      AND active = 1
                      AND content IS NOT NULL
                      AND length(trim(content)) > 0
                    ORDER BY timestamp, id
                    """,
                    (session_id,),
                ).fetchall()
                clean = _clean_state_messages(message_rows)
                existing = self._conn.execute(
                    "SELECT COUNT(*) AS n FROM events WHERE session_id = ?",
                    (session_id,),
                ).fetchone()["n"]
                if int(existing) == 0:
                    events_inserted += self._insert_state_events(session_id, message_rows)

                event_rows = self._conn.execute(
                    """
                    SELECT role, content, created_at
                    FROM events
                    WHERE session_id = ? AND role IN ('user', 'assistant')
                    ORDER BY created_at, id
                    """,
                    (session_id,),
                ).fetchall()
                local_clean = _clean_event_messages(event_rows)
                if not clean and not local_clean:
                    continue
                use_local = len(local_clean) >= len(clean)
                selected = local_clean if use_local else clean
                if not selected:
                    continue

                title = redact_secrets(normalize_text(session["title"]))[:160]
                if not title:
                    title = title_from_messages(selected)
                summary, topics = build_summary(selected, title=title)
                if not summary:
                    continue
                if use_local:
                    started = str(selected[0].get("timestamp") or utc_now())
                    ended = str(selected[-1].get("timestamp") or started)
                else:
                    started = _iso_from_timestamp(session["started_at"], utc_now())
                    last_message = selected[-1].get("timestamp", "")
                    ended = _iso_from_timestamp(
                        session["ended_at"],
                        _iso_from_timestamp(
                            session["last_activity_at"], last_message or started
                        ),
                    )
                self.upsert_summary(
                    session_id,
                    summary,
                    title=title,
                    topics=topics,
                    message_count=len(selected),
                    started_at=started,
                    ended_at=ended,
                    source="backfill",
                )
                summaries += 1

            with self._lock, self._conn:
                self._conn.execute(
                    "INSERT OR REPLACE INTO meta (key, value) VALUES (?, ?)",
                    (
                        BACKFILL_MARKER,
                        json.dumps(
                            {
                                "at": utc_now(),
                                "events_inserted": events_inserted,
                                "summaries": summaries,
                            },
                            ensure_ascii=False,
                        ),
                    ),
                )
        finally:
            state.close()
        return {
            "status": "ok",
            "events_inserted": events_inserted,
            "summaries": summaries,
        }

    def _insert_state_events(
        self, session_id: str, message_rows: Sequence[sqlite3.Row]
    ) -> int:
        rows: list[tuple[str, str, str, str, str, str]] = []
        for message in message_rows:
            text = redact_secrets(
                normalize_text(_message_text(message["content"]))
            )
            if not text:
                continue
            created = _iso_from_timestamp(message["timestamp"], utc_now())
            rows.append(
                (
                    session_id,
                    f"state:{int(message['id'])}",
                    str(message["role"]),
                    text,
                    content_hash(text),
                    created,
                )
            )
        inserted = 0
        with self._lock, self._conn:
            for row in rows:
                cursor = self._conn.execute(
                    """
                    INSERT OR IGNORE INTO events (
                        session_id, turn_id, role, content, content_hash, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    row,
                )
                if cursor.rowcount > 0:
                    inserted += 1
        return inserted

    def stats(self) -> dict[str, Any]:
        active_event = (
            "NOT EXISTS (SELECT 1 FROM deleted_sessions d "
            "WHERE d.session_id = events.session_id)"
        )
        with self._lock:
            events = self._conn.execute(
                f"SELECT COUNT(*) AS n FROM events WHERE {active_event}"
            ).fetchone()["n"]
            summaries = self._conn.execute(
                "SELECT COUNT(*) AS n FROM session_summaries "
                f"WHERE {_active_summary_sql('session_summaries')}"
            ).fetchone()["n"]
            sessions = self._conn.execute(
                "SELECT COUNT(DISTINCT session_id) AS n FROM events "
                f"WHERE {active_event}"
            ).fetchone()["n"]
            oldest_event = self._conn.execute(
                f"SELECT MIN(created_at) AS value FROM events WHERE {active_event}"
            ).fetchone()["value"]
            newest_event = self._conn.execute(
                f"SELECT MAX(created_at) AS value FROM events WHERE {active_event}"
            ).fetchone()["value"]
            summaries_without_events = self._conn.execute(
                "SELECT COUNT(*) AS n FROM session_summaries s "
                "WHERE NOT EXISTS (SELECT 1 FROM events e WHERE e.session_id = s.session_id) "
                f"AND {_active_summary_sql('s')}"
            ).fetchone()["n"]
            deleted_sessions = self._conn.execute(
                "SELECT COUNT(*) AS n FROM deleted_sessions"
            ).fetchone()["n"]
        return {
            "events": int(events),
            "session_summaries": int(summaries),
            "sessions_with_events": int(sessions),
            "summaries_without_events": int(summaries_without_events),
            "sessions_deleted": int(deleted_sessions),
            "deleted_sessions": int(deleted_sessions),
            "oldest_event": oldest_event,
            "newest_event": newest_event,
        }


def _query_terms(query: str) -> list[str]:
    try:
        from .store import query_terms
    except ImportError:
        from core.store import query_terms

    return query_terms(query, limit=10)


def _clean_state_messages(
    message_rows: Sequence[sqlite3.Row],
) -> list[dict[str, str]]:
    clean: list[dict[str, str]] = []
    for message in message_rows:
        role = str(message["role"] or "").strip().lower()
        if role not in {"user", "assistant"}:
            continue
        text = redact_secrets(normalize_text(_message_text(message["content"])))
        if not text:
            continue
        clean.append(
            {
                "role": role,
                "content": text,
                "timestamp": _iso_from_timestamp(message["timestamp"], utc_now()),
            }
        )
    return clean


def _clean_event_messages(
    event_rows: Sequence[sqlite3.Row],
) -> list[dict[str, str]]:
    clean: list[dict[str, str]] = []
    for event in event_rows:
        role = str(event["role"] or "").strip().lower()
        if role not in {"user", "assistant"}:
            continue
        text = redact_secrets(normalize_text(_message_text(event["content"])))
        if not text:
            continue
        clean.append(
            {
                "role": role,
                "content": text,
                "timestamp": str(event["created_at"] or utc_now()),
            }
        )
    return clean
