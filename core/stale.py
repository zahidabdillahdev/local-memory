"""Shared deterministic stale-fact predicate and explicit lifecycle.

Dream, Review, and ``maintain --stale`` must agree on what "stale" means.
This module is the single source of truth:

* category is not one of ``user_pref``, ``decision``, or ``outcome``
* ``recall_count == 0``
* age since ``created_at`` is at least ``STALE_AGE_DAYS`` (180)
* importance is below ``STALE_MIN_IMPORTANCE`` (0.35)

Pinned facts can match the stale predicate for display, but they are never
archived; callers that archive must use ``stale_archive_eligible`` or
``stale_skip_reason`` and report the ``pinned`` skip reason.

The module only depends on the standard library so store, dream, review, and
CLI imports stay acyclic and lightweight.  Lifecycle functions accept any store
object exposing ``list_active_facts``/``count_active_facts`` (read-only scan)
and ``forget_fact`` (opt-in apply).
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Mapping

STALE_AGE_DAYS = 180
STALE_MIN_IMPORTANCE = 0.35
STALE_PROTECTED_CATEGORIES = frozenset({"user_pref", "decision", "outcome"})
STALE_SKIP_REASON_ORDER = (
    "pinned",
    "protected_category",
    "too_young",
    "recalled",
    "importance_too_high",
)
STALE_SKIP_REASON_LABELS = {
    "pinned": "pinned",
    "protected_category": "protected category",
    "too_young": "too young",
    "recalled": "recalled",
    "importance_too_high": "importance too high",
}
STALE_SCAN_LIMIT = 5000
STALE_DEFAULT_ACTOR = "cli-maintain"
STALE_DEFAULT_REASON = "stale archive"


def _fact_get(fact: Mapping[str, Any] | Any, key: str, default: Any = None) -> Any:
    """Read a fact field from a dict-like mapping or sqlite3.Row."""

    getter = getattr(fact, "get", None)
    if callable(getter):
        return getter(key, default)
    try:
        return fact[key]
    except (KeyError, IndexError, TypeError):
        return default


def _as_int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError, OverflowError):
        return default


def _as_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError, OverflowError):
        return default


def _now_datetime(now: datetime | str | None = None) -> datetime:
    if isinstance(now, datetime):
        return now if now.tzinfo is not None else now.replace(tzinfo=timezone.utc)
    if now:
        try:
            stamp = datetime.fromisoformat(str(now).replace("Z", "+00:00"))
            return (
                stamp
                if stamp.tzinfo is not None
                else stamp.replace(tzinfo=timezone.utc)
            )
        except (TypeError, ValueError, OverflowError):
            pass
    return datetime.now(timezone.utc)


def age_days(value: Any, *, now: datetime | str | None = None) -> float:
    """Return non-negative age in days for an ISO timestamp (0 when unparseable)."""

    current = _now_datetime(now)
    try:
        stamp = datetime.fromisoformat(str(value or "").replace("Z", "+00:00"))
        if stamp.tzinfo is None:
            stamp = stamp.replace(tzinfo=timezone.utc)
        return max(0.0, (current - stamp).total_seconds() / 86400.0)
    except (TypeError, ValueError, OverflowError):
        return 0.0


def _stale_failures(
    fact: Mapping[str, Any] | Any, *, now: datetime | str | None = None
) -> tuple[str, ...]:
    """Return failed stale conditions in deterministic reason order."""

    failures: list[str] = []
    category = str(_fact_get(fact, "category") or "general")
    if category in STALE_PROTECTED_CATEGORIES:
        failures.append("protected_category")
    age = age_days(_fact_get(fact, "created_at"), now=now)
    if age < STALE_AGE_DAYS:
        failures.append("too_young")
    if _as_int(_fact_get(fact, "recall_count")) != 0:
        failures.append("recalled")
    importance = _as_float(_fact_get(fact, "importance"))
    if importance >= STALE_MIN_IMPORTANCE:
        failures.append("importance_too_high")
    return tuple(failures)


def stale_predicate(
    fact: Mapping[str, Any] | Any, *, now: datetime | str | None = None
) -> bool:
    """True when a fact satisfies the shared stale conditions.

    Pinned state is intentionally not part of this display predicate; use
    :func:`stale_archive_eligible` before archiving.
    """

    return not _stale_failures(fact, now=now)


def stale_skip_reason(
    fact: Mapping[str, Any] | Any, *, now: datetime | str | None = None
) -> str:
    """Return ``""`` when stale-archivable, else the deterministic skip reason.

    Precedence: ``pinned``, ``protected_category``, ``too_young``,
    ``recalled``, ``importance_too_high``.
    """

    if bool(_fact_get(fact, "pinned")):
        return "pinned"
    failures = _stale_failures(fact, now=now)
    return failures[0] if failures else ""


def stale_archive_eligible(
    fact: Mapping[str, Any] | Any, *, now: datetime | str | None = None
) -> bool:
    """True only for non-pinned facts matching every shared stale condition."""

    return stale_skip_reason(fact, now=now) == ""


def stale_reason_text(
    fact: Mapping[str, Any] | Any, *, now: datetime | str | None = None
) -> str:
    """Short human-readable reason for an eligible stale fact."""

    age = age_days(_fact_get(fact, "created_at"), now=now)
    importance = _as_float(_fact_get(fact, "importance"))
    return (
        f"never recalled, {age:.0f}d old, importance {importance:.2f}"
    )


def classify_stale_fact(
    fact: Mapping[str, Any] | Any, *, now: datetime | str | None = None
) -> dict[str, Any]:
    """Return the deterministic stale classification for one fact row."""

    fact_id = _as_int(_fact_get(fact, "id"))
    age = age_days(_fact_get(fact, "created_at"), now=now)
    importance = _as_float(_fact_get(fact, "importance"))
    reason = stale_skip_reason(fact, now=now)
    eligibility_reason = stale_reason_text(fact, now=now)
    return {
        "fact_id": fact_id,
        "id": fact_id,
        "eligible": reason == "",
        "skip_reason": reason,
        "reason": eligibility_reason if reason == "" else reason,
        "age_days": round(age, 1),
        "importance": round(importance, 3),
        "category": str(_fact_get(fact, "category") or "general"),
        "pinned": bool(_fact_get(fact, "pinned")),
    }


def _scan_limit(limit: int | None) -> int:
    return STALE_SCAN_LIMIT if limit is None else max(1, int(limit))


def _short_text(value: Any, limit: int = 160) -> str:
    text = " ".join(str(value or "").split())
    if len(text) <= limit:
        return text
    return text[: max(0, limit - 3)].rstrip() + "..."


def scan_stale_facts(
    store: Any,
    *,
    limit: int | None = None,
    now: datetime | str | None = None,
) -> dict[str, Any]:
    """Read-only scan of active facts against the shared stale predicate."""

    cap = _scan_limit(limit)
    rows = list(store.list_active_facts(limit=cap))
    count_active = getattr(store, "count_active_facts", None)
    total_known = False
    facts_total = 0
    if callable(count_active):
        try:
            facts_total = int(count_active())
            total_known = True
        except Exception:
            facts_total = 0
    if not total_known:
        facts_total = len(rows)
        partial = len(rows) >= cap
    else:
        if facts_total < len(rows):
            facts_total = len(rows)
        partial = len(rows) < facts_total
    eligible: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    skipped_counts = {reason: 0 for reason in STALE_SKIP_REASON_ORDER}
    skipped_ids_by_reason: dict[str, list[int]] = {
        reason: [] for reason in STALE_SKIP_REASON_ORDER
    }
    for fact in rows:
        classified = classify_stale_fact(fact, now=now)
        fact_id = int(classified["fact_id"])
        if classified["eligible"]:
            eligible.append(
                {
                    "fact_id": fact_id,
                    "id": fact_id,
                    "reason": classified["reason"],
                    "age_days": classified["age_days"],
                    "importance": classified["importance"],
                    "category": classified["category"],
                    "pinned": False,
                    "text": _short_text(_fact_get(fact, "text")),
                }
            )
            continue
        reason = str(classified["skip_reason"] or "skipped")
        skipped_counts[reason] = skipped_counts.get(reason, 0) + 1
        skipped_ids_by_reason.setdefault(reason, []).append(fact_id)
        skipped.append(
            {
                "fact_id": fact_id,
                "reason": reason,
                "age_days": classified["age_days"],
                "importance": classified["importance"],
            }
        )
    eligible.sort(key=lambda item: item["fact_id"])
    skipped.sort(key=lambda item: item["fact_id"])
    eligible_ids = [int(item["fact_id"]) for item in eligible]
    return {
        "ok": True,
        "read_only": True,
        "dry_run": True,
        "thresholds": {
            "age_days": STALE_AGE_DAYS,
            "min_importance": STALE_MIN_IMPORTANCE,
        },
        "facts_scanned": len(rows),
        "facts_total": facts_total,
        "partial": bool(partial),
        "scan_limit": cap,
        "eligible": eligible,
        "eligible_ids": eligible_ids,
        "eligible_count": len(eligible),
        "skipped": skipped,
        "skipped_counts": skipped_counts,
        "skipped_total": len(skipped),
        "skipped_ids_by_reason": skipped_ids_by_reason,
    }


def _sanitize_audit(value: Any, default: str, limit: int) -> str:
    try:
        from .store import redact_secrets
    except ImportError:  # direct import from the plugin directory
        from core.store import redact_secrets
    cleaned = " ".join(redact_secrets(str(value or "")).split())[:limit]
    return cleaned or default


def archive_stale_facts(
    store: Any,
    *,
    apply: bool = False,
    actor: str = STALE_DEFAULT_ACTOR,
    reason: str = "",
    limit: int | None = None,
    now: datetime | str | None = None,
) -> dict[str, Any]:
    """Dry-run or apply the explicit stale soft-archive lifecycle.

    Dry-run is the default and never writes.  Apply re-verifies each fact's
    stale eligibility inside ``forget_fact`` under the store lock/transaction
    before soft-archiving it through the existing forget path (``hard=False``,
    ``allow_pinned_override=False``).  Never hard-deletes facts.
    """

    report = scan_stale_facts(store, limit=limit, now=now)
    actor_name = _sanitize_audit(actor, STALE_DEFAULT_ACTOR, 120)
    audit_reason = _sanitize_audit(reason, STALE_DEFAULT_REASON, 500)
    report.update(
        {
            "read_only": not apply,
            "dry_run": not apply,
            "apply": bool(apply),
            "applied": bool(apply),
            "actor": actor_name,
            "reason": audit_reason,
            "archived": [],
            "archived_ids": [],
            "archived_count": 0,
            "skipped_at_apply": [],
            "errors": [],
            "would_archive": list(report.get("eligible_ids") or []),
        }
    )
    if not apply:
        return report
    forget = getattr(store, "forget_fact", None)
    if not callable(forget):
        raise ValueError(
            "apply=True requires a writable store with forget_fact"
        )
    archived: list[dict[str, Any]] = []
    skipped_at_apply: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    for item in report.get("eligible") or []:
        fact_id = int(item["fact_id"])
        try:
            result = forget(
                fact_id,
                hard=False,
                allow_pinned_override=False,
                actor=actor_name,
                reason=audit_reason,
                stale_only=True,
            )
        except ValueError as exc:
            message = str(exc)
            skipped_at_apply.append(
                {
                    "fact_id": fact_id,
                    "reason": (
                        "pinned"
                        if "pinned" in message.lower()
                        else message or "rejected"
                    ),
                }
            )
            continue
        except Exception as exc:  # pragma: no cover - defensive DB guard
            errors.append({"fact_id": fact_id, "error": str(exc)})
            continue
        status = str((result or {}).get("status") or "")
        if status == "forgotten":
            archived.append(
                {
                    "fact_id": fact_id,
                    "id": fact_id,
                    "age_days": item.get("age_days", 0.0),
                    "importance": item.get("importance", 0.0),
                    "category": item.get("category", ""),
                    "actor": actor_name,
                    "reason": audit_reason,
                }
            )
        elif status == "skipped":
            skipped_at_apply.append(
                {
                    "fact_id": fact_id,
                    "reason": str((result or {}).get("reason") or "skipped"),
                }
            )
        elif status == "not_found":
            skipped_at_apply.append(
                {"fact_id": fact_id, "reason": "not_found"}
            )
        else:
            skipped_at_apply.append(
                {"fact_id": fact_id, "reason": status or "skipped"}
            )
    report.update(
        {
            "ok": not errors,
            "archived": archived,
            "archived_ids": [int(item["fact_id"]) for item in archived],
            "archived_count": len(archived),
            "skipped_at_apply": skipped_at_apply,
            "errors": errors,
            "would_archive": [],
        }
    )
    return report
