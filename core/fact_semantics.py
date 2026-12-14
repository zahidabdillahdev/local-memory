"""Single source of truth for active-fact semantics.

A ``NULL`` ``valid_to`` is durable. A future ``valid_to`` is a time-bound fact
that remains active until its expiry instant. Past ``valid_to`` values are
retired, superseded history, or expired time-bound facts.

``store`` and ``embeddings`` both import these helpers so status, stats,
review, embedding coverage, and evolution agree on what is active. This module
only depends on the standard library to keep that import graph acyclic.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Mapping


def utc_now() -> str:
    """UTC timestamp with second precision, ISO-8601."""

    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def active_fact_sql(alias: str) -> str:
    """SQL predicate for facts that are currently active.

    A NULL ``valid_to`` is durable. A future ``valid_to`` is a time-bound fact
    that remains active until its expiry instant. Past values are Trash,
    superseded history, or expired time-bound facts.
    """

    return f"({alias}.valid_to IS NULL OR {alias}.valid_to > ?)"


def fact_is_active(row: Mapping[str, Any], *, now: str = "") -> bool:
    """Python-side counterpart of :func:`active_fact_sql`."""

    if row.get("superseded_by") not in (None, "", 0, "0"):
        return False
    raw = str(row.get("valid_to") or "").strip()
    if not raw:
        return True
    current = str(now or utc_now())
    return raw > current
