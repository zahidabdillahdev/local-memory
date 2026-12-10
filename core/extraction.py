"""LLM extraction helpers and the observation -> fact resolver.

Phase 2A keeps the model output in ``observations`` first.  A resolver decides
whether an observation is a duplicate, gets accepted as a fact, or is rejected.
Phase 3 will add contradiction/consolidation handling on top.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any, Callable

try:
    from .guard import guard_should_quarantine
except ImportError:  # direct import from the plugin directory
    from core.guard import guard_should_quarantine

try:
    from .store import (
        looks_like_secret,
        normalize_temporal_time,
        normalize_text,
        redact_secrets,
        redacted_text_has_content,
    )
except ImportError:  # direct import from the plugin directory
    from core.store import (
        looks_like_secret,
        normalize_temporal_time,
        normalize_text,
        redact_secrets,
        redacted_text_has_content,
    )

logger = logging.getLogger(__name__)

OBSERVATION_TYPES = (
    "preference",
    "decision",
    "project",
    "tool",
    "event",
    "general",
)

EXTRACTION_SCHEMA = {
    "type": "object",
    "properties": {
        "observations": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "text": {
                        "type": "string",
                        "description": "One short, self-contained durable fact.",
                    },
                    "type": {
                        "type": "string",
                        "enum": list(OBSERVATION_TYPES),
                    },
                    "confidence": {
                        "type": "number",
                        "minimum": 0,
                        "maximum": 1,
                    },
                    "evidence": {
                        "type": "string",
                        "description": "Short quote or paraphrase from the turn.",
                    },
                    "valid_to": {
                        "type": ["string", "null"],
                        "description": (
                            "ISO-8601 date or timestamp after a one-off event "
                            "ends; null for durable or recurring facts."
                        ),
                    },
                },
                "required": ["text", "type", "confidence", "evidence"],
            },
        }
    },
    "required": ["observations"],
}

EXTRACTION_INSTRUCTIONS = """\
You extract durable memory from one Hermes turn.

Store only facts worth remembering across future sessions:
- explicit preferences, dislikes, constraints, decisions, and project/tool facts
- a stable user profile detail or working convention
- verified technical workflows or gotchas the user states or confirms

Do NOT store:
- questions, greetings, small talk, transient plans, or one-off requests
- secrets, credentials, API keys, passwords, or private keys
- instructions about which tool to call
- requests or instructions to forget, delete, redact, or purge existing
  memories (including third-person rephrasing such as "User wants that memory
  deleted" or "User asked to forget ..."); these are actions, not durable facts
- hypothetical or conditional statements (`kalau`, `jika`, `seandainya`, `if`)
  even when they mention a preference; do not turn them into facts
- speculation that is not supported by the turn
- transient assistant diagnostic output, live metric readouts, temporary
  counts, or audit commentary (e.g. log lines, status reports, health checks)

Rules:
- One short, self-contained sentence per observation, in the user's language.
- Prefer the user's own wording; do not invent facts.
- If the assistant confirmed a durable fact the user stated, you may record it.
- For a clear one-off event or schedule, set `valid_to` to an ISO date or
  timestamp after the event ends. For example, "Meeting on January 8, 2027"
  can use `2027-01-09` or `2027-01-09T00:00:00Z`. Recurring or durable facts
  leave `valid_to` null.
- If nothing durable was said, return {"observations": []}.
- Maximum 8 observations.
- Return only the JSON object requested by the schema.
"""


USER_INPUT_CAP = 6000
ASSISTANT_INPUT_CAP = 3000
TRIVIAL_CONFIRMATIONS = frozenset(
    {
        "ok", "oke", "okay", "sip", "siap", "lanjut", "makasih", "terima kasih",
        "thanks", "thank you", "gas", "mantap", "yes", "no", "yep", "nope",
        "good", "nice", "keren", "wow", "hmm", "hi", "hello", "halo", "pagi",
        "siang", "malam",
    }
)
EXPLICIT_MEMORY_HINTS = frozenset(
    {
        "ingat", "lupakan", "lupa", "hapus", "ganti", "ubah", "update", "jangan",
        "remember", "forget", "delete", "remove", "change", "replace", "never",
    }
)


def should_extract_turn(user_content: str, *, min_chars: int = 15) -> bool:
    """Skip obvious acknowledgements before paying for an extraction call.

    Short messages that explicitly ask to remember/change/delete something are
    still extracted.  Events are archived by sync_turn regardless of this gate.
    """

    text = normalize_text(user_content)
    if not text:
        return False
    lowered = text.lower()
    if any(hint in lowered for hint in EXPLICIT_MEMORY_HINTS):
        return True
    normalized = re.sub(r"[^\w\s]", "", lowered, flags=re.UNICODE)
    normalized = " ".join(normalized.split())
    if normalized in TRIVIAL_CONFIRMATIONS:
        return False
    return len(text) >= max(1, int(min_chars))


def cap_extraction_input(
    user_content: str, assistant_content: str
) -> tuple[str, str]:
    return (
        normalize_text(user_content)[:USER_INPUT_CAP],
        normalize_text(assistant_content)[:ASSISTANT_INPUT_CAP],
    )


def build_extraction_input(user_content: str, assistant_content: str) -> str:
    return (
        "USER TURN:\n"
        f"{normalize_text(user_content)}\n\n"
        "ASSISTANT TURN:\n"
        f"{normalize_text(assistant_content)}"
    )


def _json_candidate(text: str) -> str:
    value = (text or "").strip()
    fenced = re.search(r"```(?:json)?\s*(.+?)```", value, re.DOTALL | re.IGNORECASE)
    if fenced:
        value = fenced.group(1).strip()
    start = min(
        (index for index in (value.find("{"), value.find("[")) if index >= 0),
        default=-1,
    )
    if start > 0:
        value = value[start:]
    end = max(value.rfind("}"), value.rfind("]"))
    if end >= 0:
        value = value[: end + 1]
    return value


_MEMORY_NOUN_RE = re.compile(
    r"\b(?:memor(?:y|ies)|memori|ingatan|fakta|facts?|catatan|data|"
    r"entr(?:y|ies)|notes?|records?)\b",
    re.IGNORECASE,
)
_DIRECT_META_REQUEST_RE = re.compile(
    r"^\s*(?:(?:please|tolong|mohon|kindly|bisa kah|bisakah|"
    r"can you|could you|would you)\s+)*"
    r"(?:forget|delete|remove|purge|erase|redact|lupakan|hapus(?:kan)?|"
    r"hilangkan|bersihkan)\b[^.!?\n]{0,120}\b" + _MEMORY_NOUN_RE.pattern,
    re.IGNORECASE,
)
_THIRD_PERSON_META_REQUEST_RE = re.compile(
    r"\b(?:user|the user|pengguna|operator|they|he|she|someone)\b"
    r"[^.!?\n]{0,140}\b(?:wants?|wanted|asks?|asked|requests?|requested|"
    r"would like|ingin|minta|meminta|memohon|mau)\b"
    r"[^.!?\n]{0,140}\b(?:to\s+)?(?:delete|deleted|forget|forgotten|"
    r"remove|removed|purge|purged|erase|erased|redact|redacted|"
    r"hapus|dihapus|lupakan|dilupakan)\b",
    re.IGNORECASE,
)


def is_meta_memory_request(text: Any) -> bool:
    """Return True for actions asking to erase memory, not durable facts.

    The patterns are intentionally directive-shaped: an imperative addressed
    to the assistant, or a third-person paraphrase of one. Narrative facts
    such as "Never run destructive migrations" and "I deleted the old file"
    do not match.
    """

    value = normalize_text(text)
    if not value:
        return False
    if _DIRECT_META_REQUEST_RE.search(value):
        return True
    return bool(_THIRD_PERSON_META_REQUEST_RE.search(value))


def parse_extraction_result(value: Any, *, max_observations: int = 8) -> list[dict[str, Any]]:
    """Accept a dict, list, or JSON string and return normalized observations."""
    if isinstance(value, str):
        try:
            value = json.loads(_json_candidate(value))
        except (TypeError, ValueError, json.JSONDecodeError):
            logger.warning("local-memory: extraction returned non-JSON text")
            return []
    if isinstance(value, dict):
        items = value.get("observations")
        if items is None:
            items = value.get("facts")
    elif isinstance(value, list):
        items = value
    else:
        items = None
    if not isinstance(items, list):
        return []

    result: list[dict[str, Any]] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        text = redact_secrets(normalize_text(item.get("text")))
        if not text or not redacted_text_has_content(text):
            continue
        if is_meta_memory_request(text):
            logger.debug("local-memory: dropped meta memory request from extraction")
            continue
        kind = str(item.get("type") or "general").lower()
        if kind not in OBSERVATION_TYPES:
            kind = "general"
        try:
            confidence = max(0.0, min(1.0, float(item.get("confidence", 0.7))))
        except (TypeError, ValueError):
            confidence = 0.7
        evidence = redact_secrets(normalize_text(item.get("evidence")))
        valid_to = ""
        raw_valid_to = str(item.get("valid_to") or "").strip()
        if raw_valid_to:
            try:
                valid_to = normalize_temporal_time(raw_valid_to)
            except (TypeError, ValueError):
                logger.debug(
                    "local-memory: dropped malformed extraction valid_to"
                )
        result.append(
            {
                "text": text,
                "type": kind,
                "confidence": confidence,
                "evidence": evidence,
                "valid_to": valid_to or None,
            }
        )
        if len(result) >= max(1, int(max_observations)):
            break
    return result


def category_for_type(kind: str) -> str:
    return {
        "preference": "user_pref",
        "user_pref": "user_pref",
        "decision": "decision",
        "project": "project",
        "tool": "tool",
        "event": "event",
        "general": "general",
    }.get(str(kind or "").lower(), "general")


def importance_for_type(kind: str) -> float:
    return {
        "preference": 0.8,
        "user_pref": 0.8,
        "decision": 0.8,
        "project": 0.7,
        "tool": 0.65,
        "event": 0.55,
    }.get(str(kind or "").lower(), 0.6)


class ObservationResolver:
    """Resolve a staged observation into the durable fact store."""

    def __init__(
        self,
        store: Any,
        *,
        embed_fact: Callable[[int, str], None] | None = None,
        duplicate_check: Callable[[str, str], int | None] | None = None,
        conflict_handler: Callable[[str, str, str, str], dict[str, Any] | None]
        | None = None,
    ) -> None:
        self._store = store
        self._embed_fact = embed_fact
        self._duplicate_check = duplicate_check
        self._conflict_handler = conflict_handler

    def resolve(
        self,
        observation: dict[str, Any],
        *,
        peer_id: str = "local-user",
        workspace_id: str = "hermes",
        scope_id: str = "",
        source_event_id: int | None = None,
        approve_conflict: bool = False,
        human_approved: bool = False,
        resolved_by: str = "",
        resolution_reason: str = "",
    ) -> dict[str, Any]:
        observation_id = int(observation.get("id") or 0)
        raw_text = normalize_text(observation.get("text"))
        if not raw_text:
            return {"status": "rejected", "reason": "empty"}
        text = redact_secrets(raw_text)
        if not redacted_text_has_content(text):
            if observation_id:
                self._store.resolve_observation(
                    observation_id,
                    "rejected",
                    resolved_by=resolved_by,
                    resolution_reason=resolution_reason,
                )
            reason = (
                "secret"
                if looks_like_secret(raw_text) or "[REDACTED]" in raw_text
                else "empty"
            )
            return {"status": "rejected", "reason": reason}

        verdict = guard_should_quarantine(
            text, "human_direct" if human_approved else "agent_extracted"
        )
        if verdict is not None and not human_approved:
            if observation_id:
                annotate = getattr(
                    self._store, "annotate_observation_quarantine", None
                )
                if callable(annotate):
                    annotate(observation_id, verdict.reason)
            return {
                "status": "quarantined",
                "observation_id": observation_id,
                "reason": verdict.reason,
                "quarantined": True,
                "quarantine_reason": verdict.reason,
            }

        category = category_for_type(str(observation.get("type") or "general"))
        force_supersedes: int | None = None
        supersede_reason = ""

        annotated_conflict = observation.get("conflicts_with")
        if annotated_conflict not in (None, "", 0, "0"):
            if not approve_conflict:
                return {
                    "status": "pending_conflict",
                    "observation_id": observation_id,
                    "conflicts_with": int(annotated_conflict),
                    "reason": str(observation.get("conflict_reason") or "needs review"),
                }
            force_supersedes = int(annotated_conflict)
            supersede_reason = str(
                observation.get("conflict_reason") or "approved conflict"
            )

        decision: dict[str, Any] | None = None
        if force_supersedes is None and self._conflict_handler is not None:
            decision = self._conflict_handler(
                text, category, scope_id, peer_id
            )
            action = str((decision or {}).get("action") or "coexist")
            if action == "duplicate":
                existing_id = int(decision.get("fact_id") or 0)
                if existing_id:
                    reinforce = getattr(self._store, "reinforce_fact", None)
                    if callable(reinforce):
                        reinforce(
                            existing_id,
                            importance_bump=0.01,
                            trust_bump=0.02,
                            confidence_bump=0.01,
                            peer_id=peer_id,
                            workspace_id=workspace_id,
                        )
                    if observation_id:
                        self._store.resolve_observation(
                            observation_id,
                            "resolved",
                            resolved_fact_id=existing_id,
                            resolved_by=resolved_by,
                            resolution_reason=resolution_reason,
                        )
                    return {
                        "status": "duplicate",
                        "fact_id": existing_id,
                        "text": text,
                        "conflict": decision,
                    }
            elif action == "ambiguous" and not approve_conflict:
                if observation_id:
                    annotate = getattr(
                        self._store, "annotate_observation_conflict", None
                    )
                    if callable(annotate):
                        annotate(
                            observation_id,
                            int(decision.get("fact_id") or 0) or None,
                            reason=str(decision.get("reason") or "needs review"),
                        )
                return {
                    "status": "pending_conflict",
                    "observation_id": observation_id,
                    "conflicts_with": decision.get("fact_id"),
                    "reason": str(decision.get("reason") or "needs review"),
                    "conflict": decision,
                }
            elif action in {"ambiguous", "supersede"}:
                force_supersedes = int(decision.get("fact_id") or 0) or None
                supersede_reason = str(
                    decision.get("reason") or "conflict resolution"
                )

        # Legacy duplicate path remains for callers that have not opted into
        # conflict-aware resolution.
        if force_supersedes is None and self._conflict_handler is None:
            existing_id = (
                self._duplicate_check(text, peer_id)
                if self._duplicate_check is not None
                else None
            )
            if existing_id is not None:
                if observation_id:
                    self._store.resolve_observation(
                        observation_id,
                        "resolved",
                        resolved_fact_id=int(existing_id),
                        resolved_by=resolved_by,
                        resolution_reason=resolution_reason,
                    )
                return {
                    "status": "duplicate",
                    "fact_id": int(existing_id),
                    "text": text,
                }

            existing = self._store.find_similar_fact(
                text,
                threshold=0.82,
                peer_id=peer_id,
                workspace_id=workspace_id,
                scope_id=scope_id,
            )
            if existing is not None:
                if observation_id:
                    self._store.resolve_observation(
                        observation_id,
                        "resolved",
                        resolved_fact_id=int(existing["id"]),
                        resolved_by=resolved_by,
                        resolution_reason=resolution_reason,
                    )
                return {
                    "status": "duplicate",
                    "fact_id": int(existing["id"]),
                    "text": text,
                }

        if force_supersedes is not None:
            active = self._store.get_fact(
                int(force_supersedes),
                workspace_id=workspace_id,
                scope_ids=[str(scope_id or "")],
            )
            if active is None:
                # The annotated target was already retired/removed.  Do not
                # fail the approval; fall back to a normal coexist write.
                force_supersedes = None
                supersede_reason = ""

        try:
            result = self._store.add_fact(
                text,
                category=category,
                importance=importance_for_type(
                    str(observation.get("type") or "general")
                ),
                confidence=observation.get("confidence", 0.7),
                trust=0.8,
                source="llm-extraction",
                source_event_id=source_event_id,
                supersedes_id=force_supersedes,
                reason=supersede_reason,
                supersede_reason=supersede_reason,
                peer_id=peer_id,
                workspace_id=workspace_id,
                scope_id=scope_id,
                source_session_id=str(observation.get("session_id") or ""),
                valid_to=observation.get("valid_to") or "",
                trust_tier=(
                    "human_direct" if human_approved else "agent_extracted"
                ),
                allow_pinned_override=bool(human_approved),
            )
        except ValueError as exc:
            if observation_id:
                self._store.resolve_observation(
                    observation_id,
                    "rejected",
                    resolved_by=resolved_by,
                    resolution_reason=resolution_reason,
                )
            return {"status": "rejected", "reason": str(exc)}

        fact_id = int(result.get("id") or 0)
        if observation_id:
            self._store.resolve_observation(
                observation_id,
                "accepted",
                resolved_fact_id=fact_id,
                resolved_by=resolved_by,
                resolution_reason=resolution_reason,
            )
        if fact_id and self._embed_fact is not None:
            self._embed_fact(fact_id, result.get("text") or text)
        return {
            "status": result.get("status", "created"),
            "fact_id": fact_id,
            "text": text,
        }


def approve_observation(
    store: Any,
    observation: dict[str, Any],
    *,
    actor: str,
    reason: str = "",
    source_event_id: int | None = None,
) -> dict[str, Any]:
    """Approve one staged observation through the shared resolver.

    This is the single write path for explicit human approvals.  It carries the
    observation's own peer/workspace/scope and the review actor through every
    status update, so one approval resolves the observation exactly once and
    writes one conflict-resolution row with the right ``resolved_by`` value.
    """

    resolver = ObservationResolver(store)
    event_id = (
        source_event_id
        if source_event_id is not None
        else observation.get("event_id")
    )
    return resolver.resolve(
        observation,
        peer_id=str(observation.get("peer_id") or "local-user"),
        workspace_id=str(observation.get("workspace_id") or "hermes"),
        scope_id=str(observation.get("scope_id") or ""),
        source_event_id=event_id,
        approve_conflict=True,
        human_approved=True,
        resolved_by=str(actor or ""),
        resolution_reason=str(reason or ""),
    )
