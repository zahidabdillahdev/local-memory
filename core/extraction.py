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
    from .fact_semantics import fact_is_active, utc_now
    from .store import (
        EXPIRY_REASON,
        looks_like_secret,
        normalize_temporal_time,
        normalize_text,
        redact_secrets,
        redacted_text_has_content,
    )
except ImportError:  # direct import from the plugin directory
    from core.fact_semantics import fact_is_active, utc_now
    from core.store import (
        EXPIRY_REASON,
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
        now = utc_now()
        force_supersedes: int | None = None
        supersede_reason = ""
        stale_conflict_target: int | None = None

        def reinforce_existing(fact_id: int) -> Any:
            reinforce = getattr(self._store, "reinforce_fact", None)
            if callable(reinforce):
                return reinforce(
                    fact_id,
                    importance_bump=0.01,
                    trust_bump=0.02,
                    confidence_bump=0.01,
                    peer_id=peer_id,
                    workspace_id=workspace_id,
                )
            return None

        def clear_annotation(reason: str) -> None:
            if not observation_id:
                return
            annotate = getattr(
                self._store, "annotate_observation_conflict", None
            )
            if callable(annotate):
                annotate(observation_id, None, reason=reason)

        def resolve_once(status: str, resolved_fact_id: int | None) -> None:
            if not observation_id:
                return
            self._store.resolve_observation(
                observation_id,
                status,
                resolved_fact_id=resolved_fact_id,
                resolved_by=resolved_by,
                resolution_reason=resolution_reason,
            )
            if stale_conflict_target is not None:
                clear_annotation("stale conflict target")

        annotated_conflict = observation.get("conflicts_with")
        if annotated_conflict not in (None, "", 0, "0"):
            if not approve_conflict:
                return {
                    "status": "pending_conflict",
                    "observation_id": observation_id,
                    "conflicts_with": int(annotated_conflict),
                    "reason": str(observation.get("conflict_reason") or "needs review"),
                }
            target_state, _target_fact = _conflict_target_state(
                self._store, observation, now
            )
            if target_state == "active":
                force_supersedes = int(annotated_conflict)
                supersede_reason = str(
                    observation.get("conflict_reason") or "approved conflict"
                )
            else:
                # A stale conflict annotation must not turn approval into an
                # unchecked insert: drop the retired target and run the normal
                # duplicate and conflict resolution below.
                stale_conflict_target = int(annotated_conflict)

        duplicate_ids = (
            _exact_duplicate_ids(self._store, text, observation, now)
            if approve_conflict
            else []
        )
        if duplicate_ids:
            existing_id = int(duplicate_ids[0])
            reinforce_existing(existing_id)
            if force_supersedes is not None and existing_id == force_supersedes:
                # The approved "update" merely repeats the active target. Keep
                # it active and avoid writing a misleading self-pair row.
                clear_annotation("duplicate approved target")
            resolve_once("resolved", existing_id)
            result_duplicate = {
                "status": "duplicate",
                "fact_id": existing_id,
                "text": text,
                "duplicate": True,
            }
            if stale_conflict_target is not None:
                result_duplicate["stale_annotation_cleared"] = (
                    stale_conflict_target
                )
            return result_duplicate

        decision: dict[str, Any] | None = None
        if force_supersedes is None and self._conflict_handler is not None:
            decision = self._conflict_handler(
                text, category, scope_id, peer_id
            )
            action = str((decision or {}).get("action") or "coexist")
            if action == "duplicate":
                existing_id = int(decision.get("fact_id") or 0)
                if existing_id:
                    reinforce_existing(existing_id)
                    resolve_once("resolved", existing_id)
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
                if stale_conflict_target is not None and force_supersedes is not None:
                    annotate = getattr(
                        self._store, "annotate_observation_conflict", None
                    )
                    if callable(annotate) and observation_id:
                        annotate(
                            observation_id,
                            int(force_supersedes),
                            reason=supersede_reason,
                        )
                    stale_conflict_target = None

        # Legacy duplicate path remains for callers that have not opted into
        # conflict-aware resolution.
        if force_supersedes is None and self._conflict_handler is None:
            existing_id = (
                self._duplicate_check(text, peer_id)
                if self._duplicate_check is not None
                else None
            )
            if existing_id is not None:
                reinforce_existing(int(existing_id))
                resolve_once("resolved", int(existing_id))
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
                reinforce_existing(int(existing["id"]))
                resolve_once("resolved", int(existing["id"]))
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
                if stale_conflict_target is None:
                    stale_conflict_target = int(force_supersedes)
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
            resolve_once("rejected", None)
            return {"status": "rejected", "reason": str(exc)}

        fact_id = int(result.get("id") or 0)
        resolve_once("accepted", fact_id)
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

    annotated = observation.get("conflicts_with") not in (None, "", 0, "0")
    resolver = ObservationResolver(
        store,
        conflict_handler=(
            _default_conflict_handler(
                store,
                str(observation.get("workspace_id") or "hermes"),
            )
            if annotated
            else None
        ),
    )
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


def _conflict_target_state(
    store: Any, observation: dict[str, Any], now: str
) -> tuple[str, dict[str, Any] | None]:
    """Return ``(state, fact_row)`` for an observation's conflict target.

    ``state`` is ``active``, ``retired``, ``missing``, or
    ``active_out_of_scope`` (the row is active but not resolvable from the
    observation's peer/workspace/scope boundary).
    """

    raw_target = observation.get("conflicts_with")
    if raw_target in (None, "", 0, "0"):
        return "missing", None
    target_id = int(raw_target)
    fact: dict[str, Any] | None = None
    getter = getattr(store, "get_fact_any_state", None)
    if callable(getter):
        try:
            fact = getter(target_id)
        except Exception:
            fact = None
    if fact is None:
        fallback = getattr(store, "get_fact", None)
        if callable(fallback):
            try:
                fact = fallback(target_id)
            except Exception:
                fact = None
    if fact is None:
        return "missing", None
    if not fact_is_active(fact, now=now):
        return "retired", fact
    active_getter = getattr(store, "get_fact", None)
    if callable(active_getter):
        workspace_id = str(observation.get("workspace_id") or "hermes")
        scope_id = str(observation.get("scope_id") or "")
        try:
            active = active_getter(
                target_id,
                workspace_id=workspace_id,
                scope_ids=[scope_id],
            )
        except TypeError:
            try:
                active = active_getter(target_id)
            except Exception:
                active = fact
        except Exception:
            active = fact
        peer_id = str(observation.get("peer_id") or "local-user")
        if active is None or str(active.get("peer_id") or "local-user") != peer_id:
            return "active_out_of_scope", fact
    return "active", fact


def _retired_reason(fact: dict[str, Any] | None) -> str:
    if fact is None:
        return "missing"
    if fact.get("superseded_by") not in (None, "", 0, "0"):
        return "superseded"
    if str(fact.get("supersede_reason") or "") == EXPIRY_REASON:
        return "expired"
    return "retired"


def _exact_duplicate_ids(
    store: Any,
    text: str,
    observation: dict[str, Any],
    now: str,
) -> list[int]:
    """Return active fact ids whose normalized text equals *text* in boundary."""

    finder = getattr(store, "find_exact_active_facts", None)
    if callable(finder):
        try:
            found = finder(
                text,
                peer_id=str(observation.get("peer_id") or "local-user"),
                workspace_id=str(observation.get("workspace_id") or "hermes"),
                scope_id=str(observation.get("scope_id") or ""),
                now=now,
            )
        except TypeError:
            found = finder(
                text,
                peer_id=str(observation.get("peer_id") or "local-user"),
                workspace_id=str(observation.get("workspace_id") or "hermes"),
                scope_id=str(observation.get("scope_id") or ""),
            )
        return [int(item) for item in found or []]
    return []


def _default_conflict_handler(
    store: Any, workspace_id: str
) -> Callable[[str, str, str, str], dict[str, Any] | None] | None:
    """Return the normal-write conflict handler for approval paths."""

    try:
        from .conflict import ConflictDetector
    except ImportError:  # direct import from the plugin directory
        from core.conflict import ConflictDetector

    try:
        detector = ConflictDetector(store)
    except Exception:
        return None

    def handler(
        text: str, category: str, scope_id: str, peer_id: str
    ) -> dict[str, Any] | None:
        try:
            decision = detector.detect(
                text,
                category=category,
                peer_id=peer_id,
                workspace_id=workspace_id,
                scope_id=scope_id,
            )
        except Exception:
            return None
        return decision.as_dict() if decision is not None else None

    return handler


def revalidate_observation_conflicts(
    store: Any,
    *,
    apply: bool = False,
) -> dict[str, Any]:
    """Classify pending observation conflict annotations; optionally clear stale ones.

    Dry-run (``apply=False``) is read-only. ``apply=True`` clears only stale
    annotations through ``annotate_observation_conflict(id, None,
    reason="stale conflict target")`` and never approves, rejects, or edits
    facts. Counts are intentionally independent: an observation whose target is
    retired can also be an exact duplicate of another active fact.
    """

    now = utc_now()
    lister = getattr(store, "list_conflicting_observations", None)
    if callable(lister):
        annotated = [dict(row) for row in lister(status="candidate")]
    else:
        annotated = [
            dict(row)
            for row in store.list_observations(status="candidate", limit=200)
            if row.get("conflicts_with") not in (None, "", 0, "0")
        ]
    counter = getattr(store, "count_observations", None)
    if callable(counter):
        try:
            candidate_count = int(counter(status="candidate"))
        except Exception:
            candidate_count = len(annotated)
    else:
        candidate_count = len(annotated)
    records: list[dict[str, Any]] = []
    stale_ids: list[int] = []
    duplicate_ids: list[int] = []
    valid_ids: list[int] = []
    primary_exact = 0
    overlap = 0
    missing_targets = 0
    retired_targets = 0
    for observation in sorted(
        annotated, key=lambda row: int(row.get("id") or 0)
    ):
        observation_id = int(observation.get("id") or 0)
        target_id = int(observation.get("conflicts_with") or 0)
        target_state, target_fact = _conflict_target_state(store, observation, now)
        if target_state == "missing":
            missing_targets += 1
        elif target_state in {"retired", "active_out_of_scope"}:
            retired_targets += 1
        text = normalize_text(observation.get("text") or "")
        duplicate_fact_ids = _exact_duplicate_ids(store, text, observation, now)
        exact_duplicate = bool(duplicate_fact_ids)
        stale_annotation = target_state != "active"
        valid = (not stale_annotation) and (not exact_duplicate)
        if stale_annotation:
            classification = "stale_annotation"
            stale_ids.append(observation_id)
            if exact_duplicate:
                overlap += 1
        elif exact_duplicate:
            classification = "exact_duplicate"
            primary_exact += 1
        else:
            classification = "valid"
            valid_ids.append(observation_id)
        if exact_duplicate:
            duplicate_ids.append(observation_id)
        records.append(
            {
                "id": observation_id,
                "observation_id": observation_id,
                "status": str(observation.get("status") or ""),
                "text": str(observation.get("text") or ""),
                "type": str(observation.get("type") or ""),
                "peer_id": str(observation.get("peer_id") or ""),
                "workspace_id": str(observation.get("workspace_id") or ""),
                "scope_id": str(observation.get("scope_id") or ""),
                "conflicts_with": target_id,
                "conflict_reason": str(observation.get("conflict_reason") or ""),
                "target_status": target_state,
                "target_retired_reason": (
                    _retired_reason(target_fact)
                    if target_state != "active"
                    else ""
                ),
                "target_text": str((target_fact or {}).get("text") or "")[:200],
                "classification": classification,
                "stale_annotation": stale_annotation,
                "exact_duplicate": exact_duplicate,
                "valid": valid,
                "duplicate_fact_id": (
                    int(duplicate_fact_ids[0]) if duplicate_fact_ids else None
                ),
            }
        )
    cleared_ids: list[int] = []
    errors: list[dict[str, Any]] = []
    if apply:
        annotate = getattr(store, "annotate_observation_conflict", None)
        if not callable(annotate):
            raise ValueError(
                "apply=True requires a writable store with "
                "annotate_observation_conflict"
            )
        for record in records:
            if not record["stale_annotation"]:
                continue
            try:
                annotate(
                    int(record["id"]),
                    None,
                    reason="stale conflict target",
                )
                record["cleared"] = True
                cleared_ids.append(int(record["id"]))
            except Exception as exc:  # pragma: no cover - defensive DB guard
                record["cleared"] = False
                errors.append(
                    {"id": int(record["id"]), "error": str(exc)}
                )
    counts = {
        "candidates_scanned": candidate_count,
        "conflict_annotations": len(records),
        "stale_annotation": len(stale_ids),
        "exact_duplicate": len(duplicate_ids),
        "valid": len(valid_ids),
        "stale_also_exact_duplicate": overlap,
        "exclusive": {
            "stale_annotation": len(stale_ids),
            "exact_duplicate": primary_exact,
            "valid": len(valid_ids),
        },
        "stale_targets_missing": missing_targets,
        "stale_targets_retired": retired_targets,
        "cleared": len(cleared_ids),
    }
    return {
        "ok": not errors,
        "read_only": not apply,
        "dry_run": not apply,
        "apply": bool(apply),
        "applied": bool(apply),
        "candidate_observations": candidate_count,
        "candidates_scanned": candidate_count,
        "annotated_observations": len(records),
        "conflict_annotations": len(records),
        "stale_annotations": len(stale_ids),
        "exact_duplicates": len(duplicate_ids),
        "valid": len(valid_ids),
        "stale_annotation": len(stale_ids),
        "exact_duplicate": len(duplicate_ids),
        "counts": counts,
        "stale_annotation_ids": stale_ids,
        "exact_duplicate_ids": duplicate_ids,
        "valid_ids": valid_ids,
        "stale_targets_missing": missing_targets,
        "stale_targets_retired": retired_targets,
        "stale_annotation_items": [
            record for record in records if record["stale_annotation"]
        ],
        "exact_duplicate_items": [
            record for record in records if record["exact_duplicate"]
        ],
        "observations": records,
        "cleared": len(cleared_ids),
        "cleared_ids": cleared_ids,
        "errors": errors,
    }
