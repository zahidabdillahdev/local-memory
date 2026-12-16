"""Shared background-evolution enqueue path.

Evolution is post-write work: callers queue one ``evolve_fact`` job for a newly
created active fact, and the provider's job worker builds links later.  All
production write paths share :func:`enqueue_fact_evolution` so config checks,
fact eligibility guards, payload shape, and failure handling stay consistent.
"""

from __future__ import annotations

import logging
from typing import Any, Mapping

try:
    from .fact_semantics import fact_is_active
except ImportError:  # direct import from the plugin directory
    from core.fact_semantics import fact_is_active

logger = logging.getLogger(__name__)

# Relations produced by ``core.dream.evolve_fact_links`` (kept here too for
# read-only observability so every relation appears even before first use).
EVOLUTION_LINK_RELATIONS = ("related", "refines", "supports", "mitigates")


def evolution_enabled(config: Mapping[str, Any] | None) -> bool:
    """Return whether proactive evolution is enabled for ``config``.

    ``None`` means the default config (enabled).  A mapping may explicitly set
    ``proactive_evolution_enabled`` to false.
    """

    if config is None:
        return True
    if isinstance(config, bool):
        return config
    try:
        return bool(config.get("proactive_evolution_enabled", True))
    except Exception:
        return True


def enqueue_fact_evolution(
    store: Any,
    fact_id: int,
    *,
    config: Mapping[str, Any] | None = None,
    session_id: str = "",
    scope_id: str = "",
) -> bool:
    """Queue one post-write evolution job for a new active fact.

    Returns ``True`` when a job was enqueued.  Ineligible targets (disabled
    config, missing/inactive fact, pinned fact, or quarantined fact) are
    skipped without a job.  Enqueue failures are logged and swallowed: the
    fact write has already committed and must not be reported as failed.
    """

    try:
        if store is None:
            return False
        numeric_fact_id = int(fact_id)
        if numeric_fact_id <= 0 or not evolution_enabled(config):
            return False
        # ``get_fact`` filters to currently active facts (valid_to null/future).
        # Pinned and quarantined facts must never be modified by evolution, so
        # they are filtered before enqueue as well as inside the job handler.
        fact = store.get_fact(numeric_fact_id)
        if fact is None or not fact_is_active(fact):
            return False
        if bool(fact.get("pinned")) or fact.get("quarantine_reason"):
            return False
        store.enqueue_job(
            "evolve_fact",
            {
                "fact_id": numeric_fact_id,
                "source_session_id": str(session_id or ""),
                "scope": str(scope_id or ""),
            },
        )
        return True
    except Exception as exc:
        logger.warning(
            "local-memory: could not enqueue fact evolution: %s", exc
        )
        return False
