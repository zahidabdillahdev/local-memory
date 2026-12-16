"""Deterministic review queue for the TUI and read-only CLI.

The review queue is a sorting desk, not a second memory store.  It gathers
signals that already exist in SQLite (pending observations, conflict audit
pairs, stale candidates, and harmful feedback) and presents them in one place.
Building the queue never calls an LLM, never loads embeddings, never writes, and
never expands the schema.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

try:
    from .conflict import audit_fact_conflicts
    from .extraction import (
        approve_observation,
        revalidate_observation_conflicts,
    )
    from .stale import (
        STALE_AGE_DAYS,  # noqa: F401 - re-exported for compatibility
        STALE_MIN_IMPORTANCE,  # noqa: F401 - re-exported for compatibility
        STALE_PROTECTED_CATEGORIES,
        stale_predicate,
    )
    from .stale import age_days as _age_days
except ImportError:  # direct import from the plugin directory
    from core.conflict import audit_fact_conflicts
    from core.extraction import (
        approve_observation,
        revalidate_observation_conflicts,
    )
    from core.stale import (
        STALE_AGE_DAYS,  # noqa: F401 - re-exported for compatibility
        STALE_MIN_IMPORTANCE,  # noqa: F401 - re-exported for compatibility
        STALE_PROTECTED_CATEGORIES,
        stale_predicate,
    )
    from core.stale import age_days as _age_days

_KIND_ORDER = {"conflict": 0, "pending": 1, "feedback": 2, "stale": 3}
_SUBKIND_ORDER = {"duplicate": 0, "conflict": 1, "review": 2}
_PROTECTED_CATEGORIES = STALE_PROTECTED_CATEGORIES
_APPROVED_OBSERVATION_STATUSES = {"created", "superseded", "duplicate"}
_MAX_TEXT = 160
MAX_REVIEW_ITEM_LIMIT = 5000
MAX_REVIEW_FACTS_LIMIT = 2000


def _short(text: Any, limit: int = _MAX_TEXT) -> str:
    value = " ".join(str(text or "").split())
    if len(value) <= limit:
        return value
    return value[: max(0, limit - 3)].rstrip() + "..."


def _float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def format_review_coverage(coverage: dict[str, Any] | None) -> str:
    """Render the additive coverage block as one compact, ASCII line."""

    data = coverage or {}

    def counter(key: str, counted_key: str) -> str:
        block = data.get(key) or {}
        return f"{key} {_int(block.get(counted_key))}/{_int(block.get('total'))}"

    parts = [
        counter("facts", "shown"),
        counter("pending", "shown"),
        counter("lessons", "shown"),
        counter("pairs", "scanned"),
    ]
    if data.get("partial"):
        parts.append("partial")
    return " | ".join(parts)


def _fact_ref(fact: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": _int(fact.get("id")),
        "text": str(fact.get("text") or ""),
        "category": str(fact.get("category") or "general"),
        "scope_id": str(fact.get("scope_id") or ""),
        "workspace_id": str(fact.get("workspace_id") or ""),
        "peer_id": str(fact.get("peer_id") or ""),
        "pinned": bool(fact.get("pinned")),
        "importance": _float(fact.get("importance")),
        "confidence": _float(fact.get("confidence")),
        "recall_count": _int(fact.get("recall_count")),
        "created_at": str(fact.get("created_at") or ""),
    }


def _pending_item(
    row: dict[str, Any], triage: dict[str, Any] | None = None
) -> dict[str, Any]:
    subkind = str(row.get("_kind") or "observation")
    text = _short(row.get("text") or row.get("summary") or "")
    if subkind == "lesson":
        reason = "session lesson needs a decision"
    else:
        group = str((triage or {}).get("triage_group") or "")
        duplicate_fact_id = (triage or {}).get("duplicate_fact_id")
        if group == "stale_annotation":
            reason = "stale conflict annotation; target is no longer active"
        elif group == "exact_duplicate":
            reason = (
                f"exact duplicate of active fact #{_int(duplicate_fact_id)}"
                if duplicate_fact_id
                else "exact duplicate of an active fact"
            )
        elif group == "annotated_conflict_candidate":
            reason = "possible conflict with an existing fact"
        else:
            reason = "observation needs a decision"
    item: dict[str, Any] = {
        "key": f"pending:{subkind}:{_int(row.get('id'))}",
        "kind": "pending",
        "subkind": subkind,
        "title": text,
        "reason": reason,
        "fact_id": None,
        "pending": row,
        "actions": ["approve", "reject"],
        "text": str(row.get("text") or row.get("summary") or ""),
    }
    if subkind == "observation":
        item["triage_group"] = (
            str(triage.get("triage_group")) if triage else None
        )
        item["classification"] = (
            str(triage.get("classification")) if triage else None
        )
        item["cleanup_eligible"] = (
            bool(triage.get("exact_duplicate")) if triage else False
        )
        item["duplicate_fact_id"] = (
            _int(triage.get("duplicate_fact_id"))
            if triage and triage.get("duplicate_fact_id")
            else None
        )
        item["conflict_target_status"] = (
            str(triage.get("target_status")) if triage else None
        )
    return item


def _observation_action_status(result: dict[str, Any]) -> str:
    """Map a resolver result onto the review action status vocabulary."""

    status = str(result.get("status") or "")
    if status in _APPROVED_OBSERVATION_STATUSES:
        return "approved"
    if status == "rejected":
        return "rejected"
    return status or "failed"


def merge_pending_observation(
    store: Any,
    observation_id: int,
    merged_text: str,
    actor: str = "cli-review",
    *,
    dry_run: bool = False,
    evolution_config: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Merge a pending observation into one new fact, superseding its target.

    ``merged_text`` is caller-supplied and never generated by a model. The
    store performs the fact insert, target retirement, observation resolution,
    and one ``conflict_resolutions`` row atomically; dry-run returns the
    proposal without writing.
    """

    merger = getattr(store, "merge_pending_observation", None)
    if not callable(merger):
        raise TypeError("store does not support merge_pending_observation")
    return merger(
        observation_id,
        merged_text,
        actor,
        dry_run=dry_run,
        evolution_config=evolution_config,
    )


def _conflict_item(pair: dict[str, Any], group: dict[str, Any]) -> dict[str, Any]:
    left = pair.get("left") or {}
    right = pair.get("right") or {}
    left_id = _int(left.get("id"))
    right_id = _int(right.get("id"))
    subkind = str(group.get("kind") or "conflict")
    scope_relation = str(pair.get("scope_relation") or "")
    category_relation = str(pair.get("category_relation") or "")
    protected = bool(left.get("pinned")) or bool(right.get("pinned"))
    actions = ["coexist"]
    if scope_relation == "same_scope" and not protected:
        actions = ["keep_left", "keep_right", "coexist"]
    reason = str(pair.get("reason") or "facts need review")
    if protected:
        reason += " (pinned fact protected)"
    if scope_relation != "same_scope":
        reason += f" ({scope_relation.replace('_', '-')})"
    if category_relation != "same_category":
        reason += f" ({category_relation.replace('_', '-')})"
    return {
        "key": f"conflict:{left_id}:{right_id}",
        "kind": "conflict",
        "subkind": subkind,
        "title": f"#{left_id} vs #{right_id}",
        "reason": reason,
        "fact_id": left_id,
        "left": left,
        "right": right,
        "scope_relation": scope_relation,
        "category_relation": category_relation,
        "evidence": pair.get("evidence") or {},
        "actions": actions,
        "text": str(left.get("text") or ""),
        "conflicting_text": str(right.get("text") or ""),
    }


def _stale_item(fact: dict[str, Any]) -> dict[str, Any]:
    age = _age_days(fact.get("created_at"))
    importance = _float(fact.get("importance"))
    reason = (
        f"{age:.0f} days old, never recalled, importance {importance:.2f}"
    )
    return {
        "key": f"stale:{_int(fact.get('id'))}",
        "kind": "stale",
        "subkind": "stale",
        "title": _short(fact.get("text")),
        "reason": reason,
        "fact_id": _int(fact.get("id")),
        "fact": _fact_ref(fact),
        "age_days": round(age, 1),
        "actions": ["inspect"] if fact.get("pinned") else ["archive", "inspect"],
        "text": str(fact.get("text") or ""),
    }


def _feedback_item(fact: dict[str, Any], summary: dict[str, int]) -> dict[str, Any]:
    harmful = _int(summary.get("harmful"))
    unhelpful = _int(summary.get("unhelpful"))
    stale = _int(summary.get("stale"))
    if harmful:
        reason = f"marked harmful {harmful} time(s)"
    elif unhelpful:
        reason = f"marked unhelpful {unhelpful} time(s)"
    else:
        reason = f"marked stale {stale} time(s)"
    return {
        "key": f"feedback:{_int(fact.get('id'))}",
        "kind": "feedback",
        "subkind": "feedback",
        "title": _short(fact.get("text")),
        "reason": reason,
        "fact_id": _int(fact.get("id")),
        "fact": _fact_ref(fact),
        "feedback": dict(summary),
        "actions": ["inspect"] if fact.get("pinned") else ["archive", "inspect"],
        "text": str(fact.get("text") or ""),
    }


def build_review_queue(
    store: Any,
    *,
    peer_id: str = "local-user",
    workspace_id: str = "",
    scope_id: str = "",
    scope_ids: Sequence[str] | None = None,
    all_scopes: bool = False,
    item_limit: int = 60,
    facts_limit: int = 500,
    max_pairs: int | None = None,
) -> dict[str, Any]:
    """Build one deterministic review queue from existing SQLite signals."""

    requested_item_limit = _int(item_limit, 60)
    item_limit = max(1, min(requested_item_limit, MAX_REVIEW_ITEM_LIMIT))
    requested_facts_limit = _int(facts_limit, 500)
    facts_limit = max(2, min(requested_facts_limit, MAX_REVIEW_FACTS_LIMIT))
    limits = {
        "item_limit": item_limit,
        "requested_item_limit": requested_item_limit,
        "item_limit_capped": item_limit != requested_item_limit,
        "max_item_limit": MAX_REVIEW_ITEM_LIMIT,
        "facts_limit": facts_limit,
        "requested_facts_limit": requested_facts_limit,
        "facts_limit_capped": facts_limit != requested_facts_limit,
        "max_facts_limit": MAX_REVIEW_FACTS_LIMIT,
        "max_pairs": max_pairs,
    }
    scope_kwargs: dict[str, Any] = {}
    if all_scopes:
        scope_kwargs["all_scopes"] = True
    elif scope_ids is not None:
        scope_kwargs["scope_ids"] = list(scope_ids)
    elif scope_id:
        scope_kwargs["scope_ids"] = [str(scope_id)]
    else:
        scope_kwargs["scope_ids"] = [""]

    triage_report = revalidate_observation_conflicts(
        store,
        include_unannotated=True,
        peer_id=peer_id,
        workspace_id=workspace_id,
        **scope_kwargs,
    )
    triage = dict(triage_report.get("triage") or {})
    triage_by_id = {
        _int(record.get("observation_id")): record
        for record in triage_report.get("observations") or []
        if record.get("observation_id")
    }
    observations = store.list_observations(
        status="candidate",
        limit=item_limit,
        peer_id=peer_id,
        workspace_id=workspace_id,
        **scope_kwargs,
    )
    lessons = store.list_session_learnings(
        status="candidate",
        limit=item_limit,
        peer_id=peer_id,
        workspace_id=workspace_id,
        **scope_kwargs,
    )
    pending_items = [
        _pending_item(
            {**row, "_kind": "observation"},
            triage_by_id.get(_int(row.get("id"))),
        )
        for row in observations
    ] + [_pending_item({**row, "_kind": "lesson"}) for row in lessons]

    facts = store.list_active_facts(
        peer_id=peer_id,
        workspace_id=workspace_id,
        limit=facts_limit,
        **scope_kwargs,
    )
    facts_total = store.count_active_facts(
        peer_id=peer_id,
        workspace_id=workspace_id,
        **scope_kwargs,
    )
    pending_total = store.count_observations(
        status="candidate",
        peer_id=peer_id,
        workspace_id=workspace_id,
        **scope_kwargs,
    )
    lessons_total = store.count_session_learnings(
        status="candidate",
        peer_id=peer_id,
        workspace_id=workspace_id,
        **scope_kwargs,
    )
    resolved_pairs: set[frozenset[int]] = set()
    for fact in facts:
        fact_id = _int(fact.get("id"))
        for resolution in store.conflict_resolutions_for_fact(fact_id):
            if str(resolution.get("resolution") or "") == "coexist":
                other = _int(resolution.get("conflicting_fact_id"))
                if other:
                    resolved_pairs.add(frozenset((fact_id, other)))
    feedback_map = store.feedback_summary(
        _int(row.get("id")) for row in facts
    )

    conflict_items: list[dict[str, Any]] = []
    audit = audit_fact_conflicts(facts, max_pairs=max_pairs)
    for group in audit.get("groups") or []:
        for pair in group.get("pairs") or []:
            left_id = _int((pair.get("left") or {}).get("id"))
            right_id = _int((pair.get("right") or {}).get("id"))
            if frozenset((left_id, right_id)) in resolved_pairs:
                continue
            conflict_items.append(_conflict_item(pair, group))

    stale_items: list[dict[str, Any]] = []
    feedback_items: list[dict[str, Any]] = []
    stale_ids: set[int] = set()
    for fact in facts:
        fact_id = _int(fact.get("id"))
        if stale_predicate(fact):
            stale_items.append(_stale_item(fact))
            stale_ids.add(fact_id)
        summary = feedback_map.get(fact_id) or {}
        harmful = _int(summary.get("harmful"))
        unhelpful = _int(summary.get("unhelpful"))
        stale = _int(summary.get("stale"))
        if fact_id in stale_ids:
            continue
        if harmful or unhelpful or stale >= 2:
            feedback_items.append(_feedback_item(fact, summary))

    items = conflict_items + pending_items + feedback_items + stale_items

    def sort_key(item: dict[str, Any]) -> tuple[int, int, int]:
        return (
            _KIND_ORDER.get(str(item.get("kind")), 9),
            _SUBKIND_ORDER.get(str(item.get("subkind")), 9),
            -_int(item.get("fact_id")),
        )

    items.sort(key=sort_key)
    total_items = len(items)
    # The queue is a UI surface: render at most ``item_limit`` rows even when
    # conflict/stale/feedback scans produce many more. Counts stay totals and
    # coverage records the cap so the UI can show a truthful "partial" badge.
    shown_items = items[:item_limit]
    counts = {
        "conflict": len(conflict_items),
        "pending": len(pending_items),
        "feedback": len(feedback_items),
        "stale": len(stale_items),
        "total": total_items,
    }
    facts_shown = len(facts)
    pending_shown = len(observations)
    lessons_shown = len(lessons)
    pairs_scanned = _int(audit.get("pairs_scanned"))
    pairs_total = _int(audit.get("pairs_total"))
    triage_obs = triage.get("observations") or {}
    triage_scanned = _int(triage_obs.get("scanned"))
    triage_total = _int(triage_obs.get("total"))
    triage_partial = bool(
        triage.get("partial") or triage_obs.get("partial")
    )
    coverage = {
        "facts": {"shown": facts_shown, "total": facts_total},
        "pending": {"shown": pending_shown, "total": pending_total},
        "lessons": {"shown": lessons_shown, "total": lessons_total},
        "pairs": {"scanned": pairs_scanned, "total": pairs_total},
        "items": {"shown": len(shown_items), "total": total_items},
        "triage": {
            "scanned": triage_scanned,
            "total": triage_total,
            "partial": triage_partial,
        },
        "partial": bool(
            bool(audit.get("truncated"))
            or facts_shown < facts_total
            or pending_shown < pending_total
            or lessons_shown < lessons_total
            or len(shown_items) < total_items
            or triage_partial
        ),
    }
    return {
        "read_only": True,
        "items": shown_items,
        "counts": counts,
        "coverage": coverage,
        "limits": limits,
        "triage": triage,
        "audit": {
            "facts_scanned": _int(audit.get("facts_scanned")),
            "pairs_scanned": pairs_scanned,
            "pairs_total": pairs_total,
            "truncated": bool(audit.get("truncated")),
            "totals": audit.get("totals") or {},
        },
        "filters": {
            "peer_id": peer_id,
            "workspace_id": workspace_id,
            "scope_id": scope_id,
            "all_scopes": bool(all_scopes),
        },
    }


def apply_review_action(
    store: Any,
    item: dict[str, Any],
    action: str,
    *,
    peer_id: str = "local-user",
    workspace_id: str = "",
    actor: str = "local-ui",
    evolution_config: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Apply one explicit review decision.  Never called automatically."""

    action = str(action or "").strip().lower()
    kind = str(item.get("kind") or "")
    allowed = set(item.get("actions") or [])
    if action not in allowed:
        return {
            "status": "invalid_action",
            "action": action,
            "item": item.get("key"),
            "allowed": sorted(allowed),
        }

    if kind == "pending":
        pending = item.get("pending") or {}
        if action == "approve":
            if str(pending.get("_kind")) == "lesson":
                result = store.promote_session_learning(
                    _int(pending.get("id")),
                    resolved_by=actor,
                    resolution_reason="approved in Review",
                    evolution_config=evolution_config,
                )
                status = (
                    "approved"
                    if str(result.get("status") or "") == "durable"
                    else str(result.get("status") or "failed")
                )
                return {
                    "status": status,
                    "action": action,
                    "item": item.get("key"),
                    "result": result,
                }
            result = approve_observation(
                store,
                pending,
                actor=actor,
                reason="approved in Review",
                source_event_id=pending.get("event_id"),
                evolution_config=evolution_config,
            )
            return {
                "status": _observation_action_status(result),
                "action": action,
                "item": item.get("key"),
                "result": result,
            }
        if str(pending.get("_kind")) == "lesson":
            result = store.reject_session_learning(
                _int(pending.get("id")),
                resolved_by=actor,
                resolution_reason="rejected in Review",
            )
            status = (
                "rejected"
                if str(result.get("status") or "") == "rejected"
                else str(result.get("status") or "failed")
            )
        else:
            result = store.resolve_observation(
                _int(pending.get("id")),
                "rejected",
                resolved_by=actor,
                resolution_reason="rejected in Review",
            )
            status = _observation_action_status(result)
        return {
            "status": status,
            "action": action,
            "item": item.get("key"),
            "result": result,
        }

    if kind == "conflict":
        left = item.get("left") or {}
        right = item.get("right") or {}
        left_id = _int(left.get("id"))
        right_id = _int(right.get("id"))
        if action == "coexist":
            resolution_id = store.record_conflict_resolution(
                fact_id=left_id,
                conflicting_fact_id=right_id,
                resolution="coexist",
                reason="kept both facts after Review",
                resolved_by=actor,
            )
            return {
                "status": "coexist",
                "action": action,
                "item": item.get("key"),
                "resolution_id": resolution_id,
            }
        if action in {"keep_left", "keep_right"}:
            if action == "keep_left":
                winner_id, loser_id = left_id, right_id
            else:
                winner_id, loser_id = right_id, left_id
            retired = store.supersede_fact(
                loser_id,
                winner_id,
                reason=f"review {action}",
                allow_pinned_override=False,
            )
            if retired.get("status") == "superseded":
                store.record_conflict_resolution(
                    fact_id=winner_id,
                    conflicting_fact_id=loser_id,
                    resolution=action,
                    reason=f"retired fact {loser_id} after Review",
                    resolved_by=actor,
                )
                return {
                    "status": "kept",
                    "action": action,
                    "item": item.get("key"),
                    "winner_id": winner_id,
                    "loser_id": loser_id,
                    "result": retired,
                }
            reason = (
                str(retired.get("reason") or "").strip()
                or f"could not retire fact {loser_id} "
                f"({retired.get('status') or 'unknown'})"
            )
            return {
                "status": "failed",
                "action": action,
                "item": item.get("key"),
                "reason": reason,
                "winner_id": winner_id,
                "loser_id": loser_id,
                "result": retired,
            }

    if kind in {"stale", "feedback"} and action == "archive":
        fact_id = _int(item.get("fact_id"))
        fact = item.get("fact") or {}
        scope = str(fact.get("scope_id") or "")
        try:
            result = store.forget_fact(
                fact_id,
                reason=f"review {kind}",
                peer_id=str(fact.get("peer_id") or peer_id),
                workspace_id=str(fact.get("workspace_id") or workspace_id),
                scope_ids=[scope],
                allow_pinned_override=False,
            )
        except ValueError as exc:
            return {
                "status": "failed",
                "action": action,
                "item": item.get("key"),
                "reason": str(exc),
            }
        if result.get("status") == "forgotten":
            return {
                "status": "archived",
                "action": action,
                "item": item.get("key"),
                "result": result,
            }
        reason = (
            str(result.get("reason") or "").strip()
            or f"could not archive fact {fact_id} "
            f"({result.get('status') or 'unknown'})"
        )
        return {
            "status": "failed",
            "action": action,
            "item": item.get("key"),
            "reason": reason,
            "result": result,
        }

    return {
        "status": "unsupported",
        "action": action,
        "item": item.get("key"),
    }
