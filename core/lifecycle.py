"""Deterministic memory lifecycle: context expiry and importance decay.

Every write here is explicit. The functions default to a dry run and only
mutate when the caller passes ``apply=True``. Expiry soft-retires a fact
(``valid_to`` is set, the embedding is removed, and ``fact_history`` keeps the
trail); decay only lowers ``importance`` and never deletes or retires a fact.
"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from typing import Any, Mapping

try:
    from .choices import normalize_memory_kind
    from .store_common import EXPIRY_REASON, utc_now
except ImportError:  # direct import from the plugin directory
    from core.choices import normalize_memory_kind
    from core.store_common import EXPIRY_REASON, utc_now

logger = logging.getLogger(__name__)

CONTEXT_TTL_DAYS = 7
DECAY_FLOOR = 0.01
DECAY_SKIP_RECALLED_DAYS = 30
MAX_EXPIRE_PER_RUN = 500
DECAY_KINDS = ("context", "knowledge", "identity")
DEFAULT_DECAY_RATES = {
    "context": 0.95,
    "knowledge": 0.995,
    "identity": 1.0,
}
DEFAULT_INITIAL_IMPORTANCE = {
    "identity": 1.0,
    "knowledge": 0.8,
    "context": 0.5,
}
CONTEXT_TTL_REASON = "context ttl"
CONTEXT_TTL_ACTOR = "lifecycle"
CONTEXT_TTL_ACTION = "context_ttl"


def _set_meta(store: Any, key: str, value: Any) -> None:
    with store._lock, store._conn:
        store._conn.execute(
            "INSERT OR REPLACE INTO meta (key, value) VALUES (?, ?)",
            (str(key), str(value)),
        )


def _parse_timestamp(value: Any) -> datetime | None:
    text = str(value or "").strip()
    if not text:
        return None
    try:
        moment = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return None
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    return moment


def _config_float(
    config: Mapping[str, Any],
    key: str,
    default: float,
    low: float,
    high: float,
) -> float:
    try:
        value = float(config.get(key, default))
    except (TypeError, ValueError):
        return default
    return max(low, min(high, value))


def _config_int(
    config: Mapping[str, Any],
    key: str,
    default: int,
    low: int,
    high: int,
) -> int:
    try:
        value = int(float(config.get(key, default)))
    except (TypeError, ValueError, OverflowError):
        return default
    return max(low, min(high, value))


def decay_rate_for_kind(
    config: Mapping[str, Any] | None, kind: str
) -> float:
    """Return the daily decay multiplier for one memory kind."""

    config = config or {}
    normalized = str(kind or "").strip().lower()
    default = DEFAULT_DECAY_RATES.get(normalized, 1.0)
    return _config_float(
        config, f"lifecycle_decay_{normalized}", default, 0.0, 1.0
    )


def initial_importance_for_kind(
    config: Mapping[str, Any] | None, kind: Any
) -> float | None:
    """Return the initial importance for a memory kind, or ``None``."""

    normalized = normalize_memory_kind(kind, default="")
    if not normalized:
        return None
    default = DEFAULT_INITIAL_IMPORTANCE.get(normalized)
    if default is None:
        return None
    return _config_float(
        config or {},
        f"lifecycle_importance_{normalized}",
        default,
        0.0,
        1.0,
    )


def expire_context_facts(
    store: Any,
    *,
    config: Mapping[str, Any] | None = None,
    now: str = "",
    apply: bool = False,
    limit: int = MAX_EXPIRE_PER_RUN,
    actor: str = CONTEXT_TTL_ACTOR,
) -> dict[str, Any]:
    """Soft-expire active ``context`` facts older than ``context_ttl_days``."""

    config = config or {}
    now_text = str(now or utc_now())
    moment = _parse_timestamp(now_text) or datetime.now(timezone.utc)
    ttl_days = _config_int(
        config, "context_ttl_days", CONTEXT_TTL_DAYS, 0, 3650
    )
    result: dict[str, Any] = {
        "ok": True,
        "dry_run": not apply,
        "ttl_days": ttl_days,
        "cutoff": "",
        "candidates": 0,
        "expired": 0,
        "ids": [],
        "errors": [],
    }
    if ttl_days <= 0:
        result["skipped"] = "context_ttl_days is 0"
        return result
    cutoff = (moment - timedelta(days=ttl_days)).isoformat(timespec="seconds")
    result["cutoff"] = cutoff
    with store._lock:
        rows = store._conn.execute(
            "SELECT id FROM facts WHERE memory_kind = 'context' "
            "AND pinned = 0 AND (valid_to IS NULL OR valid_to > ?) "
            "AND created_at <= ? ORDER BY id LIMIT ?",
            (now_text, cutoff, max(1, int(limit))),
        ).fetchall()
    ids = [int(row["id"]) for row in rows]
    result["candidates"] = len(ids)
    result["ids"] = ids
    if not apply:
        return result

    expired = 0
    for fact_id in ids:
        try:
            outcome = store.forget_fact(
                fact_id,
                hard=False,
                reason=CONTEXT_TTL_REASON,
                actor=actor,
                history_action=CONTEXT_TTL_ACTION,
                supersede_reason=EXPIRY_REASON,
            )
        except Exception as exc:
            result["errors"].append({"id": fact_id, "error": str(exc)})
            continue
        if str(outcome.get("status") or "") == "forgotten":
            expired += 1
    result["expired"] = expired
    try:
        store.record_pipeline_run(
            kind="lifecycle",
            stage="expire",
            status="ok" if not result["errors"] else "partial",
            reason="context ttl",
            items_in=len(ids),
            items_out=expired,
            details={
                "ttl_days": ttl_days,
                "cutoff": cutoff,
                "ids": ids[:50],
            },
        )
    except Exception:
        logger.warning("local-memory: lifecycle expire audit failed", exc_info=True)
    try:
        _set_meta(store, "lifecycle_last_expire_at", now_text)
    except Exception:
        logger.warning("local-memory: lifecycle meta write failed", exc_info=True)
    return result


def decay_importance(
    store: Any,
    *,
    config: Mapping[str, Any] | None = None,
    now: str = "",
    apply: bool = False,
) -> dict[str, Any]:
    """Multiply active fact importance by the per-kind daily rate."""

    config = config or {}
    now_text = str(now or utc_now())
    moment = _parse_timestamp(now_text) or datetime.now(timezone.utc)
    floor = _config_float(
        config, "lifecycle_decay_floor", DECAY_FLOOR, 0.0, 1.0
    )
    skip_days = _config_int(
        config,
        "lifecycle_decay_skip_recalled_days",
        DECAY_SKIP_RECALLED_DAYS,
        0,
        3650,
    )
    recall_cutoff = (
        (moment - timedelta(days=skip_days)).isoformat(timespec="seconds")
        if skip_days > 0
        else ""
    )
    result: dict[str, Any] = {
        "ok": True,
        "dry_run": not apply,
        "floor": floor,
        "skip_recalled_days": skip_days,
        "rates": {},
        "candidates": {},
        "updated": {},
    }
    for kind in DECAY_KINDS:
        rate = decay_rate_for_kind(config, kind)
        result["rates"][kind] = rate
        if rate >= 1.0:
            result["candidates"][kind] = 0
            result["updated"][kind] = 0
            continue
        where = (
            "(valid_to IS NULL OR valid_to > ?) AND pinned = 0 "
            "AND memory_kind = ? AND importance > ?"
        )
        params: list[Any] = [now_text, kind, floor]
        if recall_cutoff:
            where += " AND (last_recalled_at IS NULL OR last_recalled_at < ?)"
            params.append(recall_cutoff)
        with store._lock:
            row = store._conn.execute(
                f"SELECT COUNT(*) AS n FROM facts WHERE {where}",
                tuple(params),
            ).fetchone()
        candidates = int(row["n"]) if row is not None else 0
        result["candidates"][kind] = candidates
        if not apply or candidates == 0:
            result["updated"][kind] = 0
            continue
        with store._lock, store._conn:
            cursor = store._conn.execute(
                "UPDATE facts SET importance = MAX(?, importance * ?), "
                f"updated_at = ? WHERE {where}",
                (floor, rate, now_text, *params),
            )
        result["updated"][kind] = int(cursor.rowcount or 0)
    total_in = sum(result["candidates"].values())
    total_out = sum(result["updated"].values())
    if apply:
        try:
            store.record_pipeline_run(
                kind="lifecycle",
                stage="decay",
                status="ok",
                reason="importance decay",
                items_in=total_in,
                items_out=total_out,
                details={
                    "rates": result["rates"],
                    "floor": floor,
                    "skip_recalled_days": skip_days,
                },
            )
            _set_meta(store, "lifecycle_last_decay_at", now_text)
        except Exception:
            logger.warning("local-memory: lifecycle decay audit failed", exc_info=True)
    return result


def lifecycle_status(
    store: Any,
    *,
    config: Mapping[str, Any] | None = None,
    now: str = "",
) -> dict[str, Any]:
    """Read-only snapshot of active kinds, TTL candidates, and last runs."""

    config = config or {}
    now_text = str(now or utc_now())
    with store._lock:
        rows = store._conn.execute(
            "SELECT memory_kind, COUNT(*) AS n FROM facts "
            "WHERE (valid_to IS NULL OR valid_to > ?) GROUP BY memory_kind",
            (now_text,),
        ).fetchall()
    counts = {str(row["memory_kind"] or ""): int(row["n"]) for row in rows}
    expire_preview = expire_context_facts(
        store, config=config, now=now_text, apply=False
    )
    return {
        "ok": True,
        "at": now_text,
        "active_by_kind": counts,
        "context_ttl_days": _config_int(
            config, "context_ttl_days", CONTEXT_TTL_DAYS, 0, 3650
        ),
        "expire_candidates": int(expire_preview.get("candidates") or 0),
        "expire_cutoff": str(expire_preview.get("cutoff") or ""),
        "decay_enabled": bool(config.get("lifecycle_decay_enabled", False)),
        "decay_rates": {
            kind: decay_rate_for_kind(config, kind) for kind in DECAY_KINDS
        },
        "last_expire_at": store.get_meta("lifecycle_last_expire_at", ""),
        "last_decay_at": store.get_meta("lifecycle_last_decay_at", ""),
    }


def run_lifecycle(
    store: Any,
    *,
    config: Mapping[str, Any] | None = None,
    now: str = "",
    apply: bool = False,
    expire: bool | None = None,
    decay: bool | None = None,
) -> dict[str, Any]:
    """Run the enabled lifecycle passes in order: expire, then decay.

    ``expire`` and ``decay`` override the config toggles when provided, so a
    scheduled job can run only the pass that is actually due.
    """

    config = config or {}
    now_text = str(now or utc_now())
    do_expire = (
        bool(config.get("lifecycle_expire_enabled", True))
        if expire is None
        else bool(expire)
    )
    do_decay = (
        bool(config.get("lifecycle_decay_enabled", False))
        if decay is None
        else bool(decay)
    )
    if do_expire:
        expire_result: dict[str, Any] = expire_context_facts(
            store, config=config, now=now_text, apply=apply
        )
    else:
        expire_result = {
            "ok": True,
            "skipped": "lifecycle_expire_enabled is false",
        }
    if do_decay:
        decay_result: dict[str, Any] = decay_importance(
            store, config=config, now=now_text, apply=apply
        )
    else:
        decay_result = {
            "ok": True,
            "skipped": "lifecycle_decay_enabled is false",
        }
    return {
        "ok": True,
        "dry_run": not apply,
        "at": now_text,
        "expire": expire_result,
        "decay": decay_result,
    }


__all__ = [
    "CONTEXT_TTL_ACTION",
    "CONTEXT_TTL_ACTOR",
    "CONTEXT_TTL_DAYS",
    "CONTEXT_TTL_REASON",
    "DECAY_FLOOR",
    "DECAY_KINDS",
    "DECAY_SKIP_RECALLED_DAYS",
    "DEFAULT_DECAY_RATES",
    "DEFAULT_INITIAL_IMPORTANCE",
    "MAX_EXPIRE_PER_RUN",
    "decay_importance",
    "decay_rate_for_kind",
    "expire_context_facts",
    "initial_importance_for_kind",
    "lifecycle_status",
    "run_lifecycle",
]
