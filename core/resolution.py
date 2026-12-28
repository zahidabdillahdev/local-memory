"""Mem0-style retrieve-before-write decision helpers.

The LLM only proposes decisions.  Validation is deterministic: target ids must
come from the candidate list shown to the model, and invalid proposals fall back
to the legacy duplicate resolver instead of deleting or updating anything.
"""

from __future__ import annotations

import json
import logging
from typing import Any, Iterable, Mapping

try:
    from .store import redact_for_storage
except ImportError:  # direct import from the plugin directory
    from core.store import redact_for_storage

logger = logging.getLogger(__name__)

MEM0_EVENTS = {"ADD", "UPDATE", "DELETE", "NOOP"}

MEM0_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "decisions": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "observation_index": {"type": "integer", "minimum": 0},
                    "event": {
                        "type": "string",
                        "enum": ["ADD", "UPDATE", "DELETE", "NOOP"],
                    },
                    "target_fact_id": {"type": ["integer", "null"]},
                    "text": {"type": "string"},
                    "reason": {"type": "string"},
                },
                "required": ["observation_index", "event", "reason"],
            },
        }
    },
    "required": ["decisions"],
}

MEM0_INSTRUCTIONS = """\
You reconcile new personal-memory observations against existing candidate facts.

For each NEW observation choose exactly one event:
- ADD: the observation is durable and not covered by any candidate.
- UPDATE: the observation corrects or replaces one candidate. Return that
  candidate's id as target_fact_id and put the corrected, self-contained text in
  "text".
- DELETE: the user says they stopped, removed, or no longer use something
  represented by one candidate. Return that candidate's id as target_fact_id.
- NOOP: the observation is already covered, too transient, or not worth storing.

Rules:
- Never invent a target_fact_id. UPDATE and DELETE targets must be ids shown in
  the candidate list for that observation.
- Prefer NOOP over UPDATE when the new text adds no durable correction.
- Keep UPDATE text short, self-contained, and in the user's language.
- Do not store secrets, credentials, greetings, questions, or one-off requests.
- Return one decision per observation, using its observation_index.
- Return only the JSON object requested by the schema.
"""


def build_mem0_input(
    observations: Iterable[dict[str, Any]],
    candidates_by_index: dict[int, list[dict[str, Any]]],
) -> str:
    lines = ["NEW OBSERVATIONS:"]
    observations = list(observations)
    for index, observation in enumerate(observations):
        lines.append(
            f"[{index}] text={observation.get('text')!r} "
            f"type={observation.get('type') or 'general'} "
            f"confidence={float(observation.get('confidence') or 0.0):.2f}"
        )
    lines.append("")
    lines.append("CANDIDATE EXISTING FACTS:")
    for index, _observation in enumerate(observations):
        lines.append(f"For observation [{index}]:")
        candidates = candidates_by_index.get(index) or []
        if not candidates:
            lines.append("  (none)")
            continue
        for fact in candidates:
            lines.append(
                f"  [{int(fact.get('id'))}] ({fact.get('category') or 'general'}) "
                f"{fact.get('text') or ''}"
            )
    return "\n".join(lines)


def _json_candidate(value: Any) -> Any:
    if not isinstance(value, str):
        return value
    text = value.strip()
    if text.startswith("```"):
        text = text.strip("`")
        if text.lower().startswith("json"):
            text = text[4:]
    start = min(
        (index for index in (text.find("{"), text.find("[")) if index >= 0),
        default=-1,
    )
    if start > 0:
        text = text[start:]
    end = max(text.rfind("}"), text.rfind("]"))
    if end >= 0:
        text = text[: end + 1]
    return json.loads(text)


def parse_mem0_decisions(
    value: Any,
    observations: Iterable[dict[str, Any]],
    candidates_by_index: dict[int, list[dict[str, Any]]],
) -> dict[int, dict[str, Any]]:
    """Return validated decisions keyed by observation index.

    Invalid target ids are marked with ``invalid_target=True`` so the caller can
    fall back to the legacy resolver for that observation.
    """

    observations = list(observations)
    try:
        payload = _json_candidate(value)
    except (TypeError, ValueError, json.JSONDecodeError):
        return {}
    if isinstance(payload, dict):
        items = payload.get("decisions")
    elif isinstance(payload, list):
        items = payload
    else:
        return {}
    if not isinstance(items, list):
        return {}

    candidate_ids = {
        index: {int(fact.get("id")) for fact in candidates if fact.get("id") is not None}
        for index, candidates in candidates_by_index.items()
    }
    result: dict[int, dict[str, Any]] = {}
    for item in items:
        if not isinstance(item, dict):
            continue
        try:
            index = int(item.get("observation_index"))
        except (TypeError, ValueError):
            continue
        if index < 0 or index >= len(observations):
            continue
        event = str(item.get("event") or "NOOP").upper()
        if event not in MEM0_EVENTS:
            event = "NOOP"
        target = item.get("target_fact_id")
        try:
            target_id = int(target) if target not in (None, "") else None
        except (TypeError, ValueError):
            target_id = None
        invalid_target = False
        if event in {"UPDATE", "DELETE"}:
            if target_id is None or target_id not in candidate_ids.get(index, set()):
                invalid_target = True
        text = str(item.get("text") or "").strip()
        if event == "UPDATE" and not text:
            text = str(observations[index].get("text") or "").strip()
        result[index] = {
            "event": event,
            "target_fact_id": target_id,
            "text": text,
            "reason": str(item.get("reason") or "")[:500],
            "invalid_target": invalid_target,
        }
    return result


_CATEGORY_BY_TYPE = {
    "preference": "user_pref",
    "decision": "decision",
    "project": "project",
    "tool": "tool",
    "event": "event",
}
_IMPORTANCE_BY_TYPE = {
    "preference": 0.8,
    "decision": 0.8,
    "project": 0.7,
    "tool": 0.65,
    "event": 0.55,
}


def apply_mem0_decisions(
    store: Any,
    pairs: list[tuple[dict[str, Any], dict[str, Any]]],
    decisions: dict[int, dict[str, Any]],
    *,
    peer_id: str,
    workspace_id: str,
    scope_id: str,
    source_event_id: int | None = None,
    candidate_ids_by_index: dict[int, set[int]] | None = None,
    embed_fact: Any = None,
    fallback: Any = None,
    refresh: Any = None,
    evolution_config: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Apply validated decisions to the store.

    Any missing, invalid, or failed decision is handed to ``fallback`` so the
    observation is never silently lost.  Returns counts and whether a fact was
    actually updated or deleted.
    """

    applied = 0
    fallbacks = 0
    changes = False
    config_for_evolution = (
        evolution_config if evolution_config is not None else {}
    )
    for index, (row, observation) in enumerate(pairs):
        decision = decisions.get(index)
        if not decision or decision.get("invalid_target"):
            fallbacks += 1
            if fallback is not None:
                fallback(row, observation)
            continue
        event = str(decision.get("event") or "NOOP").upper()
        target_id = decision.get("target_fact_id")
        try:
            target_id = int(target_id) if target_id is not None else None
        except (TypeError, ValueError):
            target_id = None
        valid_ids = (
            candidate_ids_by_index.get(index, set())
            if candidate_ids_by_index is not None
            else None
        )
        row_scope = str(observation.get("scope_id") or scope_id or "")
        try:
            if event in {"UPDATE", "DELETE"}:
                if target_id is None:
                    raise ValueError("target_fact_id is required")
                if valid_ids is not None and target_id not in valid_ids:
                    raise ValueError("target_fact_id was not in the candidate list")
                target = store.get_fact(
                    target_id,
                    workspace_id=workspace_id,
                    scope_ids=["", row_scope],
                )
                if target is None:
                    raise ValueError(f"active fact {target_id} was not found")
                if str(target.get("peer_id") or "") != str(peer_id):
                    raise ValueError("target_fact_id belongs to another peer")

            if event == "ADD":
                clean_text = redact_for_storage(
                    observation.get("text") or "", field="fact text"
                )
                result = store.add_fact(
                    clean_text,
                    category=_CATEGORY_BY_TYPE.get(
                        str(observation.get("type") or "general"), "general"
                    ),
                    importance=_IMPORTANCE_BY_TYPE.get(
                        str(observation.get("type") or "general"), 0.6
                    ),
                    confidence=observation.get("confidence", 0.7),
                    trust=0.85,
                    source="llm-extraction",
                    source_event_id=source_event_id,
                    reason=f"mem0-add: {decision.get('reason') or ''}",
                    peer_id=peer_id,
                    workspace_id=workspace_id,
                    scope_id=row_scope,
                    source_session_id=str(row.get("session_id") or ""),
                    memory_kind=str(observation.get("memory_kind") or ""),
                    provenance_kind="turn",
                    source_span_start=row.get("source_span_start"),
                    source_span_end=row.get("source_span_end"),
                    evolution_config=config_for_evolution,
                )
                fact_id = int(result.get("id") or 0)
                store.resolve_observation(
                    int(row["id"]), "accepted", resolved_fact_id=fact_id
                )
                if fact_id and embed_fact is not None:
                    embed_fact(fact_id, result.get("text") or clean_text)
            elif event == "UPDATE":
                new_text = redact_for_storage(
                    decision.get("text") or observation.get("text") or "",
                    field="fact text",
                )
                update_scope = str(target.get("scope_id") or row_scope)
                result = store.add_fact(
                    new_text,
                    category=str(target.get("category") or "general"),
                    importance=target.get("importance", 0.6),
                    confidence=observation.get("confidence", 0.7),
                    trust=target.get("trust", 0.85),
                    source="llm-extraction",
                    source_event_id=source_event_id,
                    supersedes_id=target_id,
                    reason=f"mem0-update: {decision.get('reason') or ''}",
                    peer_id=peer_id,
                    workspace_id=workspace_id,
                    scope_id=update_scope,
                    source_session_id=str(row.get("session_id") or ""),
                    memory_kind=str(
                        observation.get("memory_kind")
                        or target.get("memory_kind")
                        or ""
                    ),
                    provenance_kind="turn",
                    source_span_start=row.get("source_span_start"),
                    source_span_end=row.get("source_span_end"),
                    evolution_config=config_for_evolution,
                )
                fact_id = int(result.get("id") or 0)
                store.resolve_observation(
                    int(row["id"]), "accepted", resolved_fact_id=fact_id
                )
                if fact_id and embed_fact is not None:
                    embed_fact(fact_id, result.get("text") or new_text)
                changes = True
            elif event == "DELETE":
                result = store.forget_fact(
                    target_id,
                    reason=f"mem0-delete: {decision.get('reason') or ''}",
                )
                if str(result.get("status") or "") not in {"forgotten", "hard_deleted"}:
                    raise ValueError("target could not be retired")
                store.resolve_observation(
                    int(row["id"]), "resolved", resolved_fact_id=target_id
                )
                changes = True
            else:
                store.resolve_observation(int(row["id"]), "resolved")
            applied += 1
        except Exception as exc:
            logger.debug("local-memory: mem0 decision fallback: %s", exc)
            fallbacks += 1
            if fallback is not None:
                fallback(row, observation)
    if changes and refresh is not None:
        refresh()
    return {"applied": applied, "fallbacks": fallbacks, "changed": changes}
