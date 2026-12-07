"""Deterministic, 0-LLM offline dreaming for local-memory.

The dream pass never rewrites fact text.  It proposes or applies bounded
same-scope Zettelkasten links, queues conservative contradiction and
near-duplicate audits into the existing Pending observations inbox, and
reports stale archival candidates without deleting them.
"""

from __future__ import annotations

import logging
from typing import Any

try:
    from .consolidation import _age_days, _has_negation, _token_similarity
    from .embeddings import cosine
    from .scoping import normalize_scope_id
    from .store import MemoryStore
except ImportError:  # direct import from the plugin directory
    from core.consolidation import _age_days, _has_negation, _token_similarity
    from core.embeddings import cosine
    from core.scoping import normalize_scope_id
    from core.store import MemoryStore

logger = logging.getLogger(__name__)

LINK_CANDIDATES = 6
LINK_SIMILARITY = 0.72
LINK_LEXICAL = 0.55
LINK_PRUNE_WEIGHT = 0.35
CONTRADICTION_SIMILARITY = 0.72
CONTRADICTION_OVERLAP = 0.50
DUPLICATE_SIMILARITY = 0.74
STALE_AGE_DAYS = 180
STALE_MIN_IMPORTANCE = 0.35


def _as_int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError, OverflowError):
        return default


def _clamp(value: Any, default: float = 0.0) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    return max(0.0, min(1.0, number))


class Dreamer:
    """Run one deterministic offline dreaming pass over a single scope."""

    def __init__(
        self,
        store: MemoryStore,
        *,
        embeddings: Any = None,
        config: dict[str, Any] | None = None,
    ) -> None:
        self._store = store
        self._embeddings = embeddings
        self._config = dict(config or {})

    def _number(self, key: str, default: float) -> float:
        try:
            return float(self._config.get(key, default))
        except (TypeError, ValueError):
            return default

    def _vectors(self) -> dict[int, list[float]]:
        if self._embeddings is None:
            return {}
        try:
            raw = self._embeddings.vectors("fact")
        except Exception as exc:
            logger.debug("local-memory: dream vector export failed: %s", exc)
            return {}
        result: dict[int, list[float]] = {}
        for key, vector in raw.items():
            try:
                result[int(key)] = vector
            except (TypeError, ValueError):
                continue
        return result

    def _similarity(
        self, left: dict[str, Any], right: dict[str, Any], vectors: dict[int, list[float]]
    ) -> float:
        left_vector = vectors.get(_as_int(left.get("id")))
        right_vector = vectors.get(_as_int(right.get("id")))
        if left_vector and right_vector:
            return float(cosine(left_vector, right_vector))
        return _token_similarity(
            str(left.get("text") or ""), str(right.get("text") or "")
        )

    def _relation(self, fact: dict[str, Any], peer: dict[str, Any]) -> tuple[int, int, str]:
        """Return ``(source_id, target_id, relation)`` for the new edge."""
        fact_id = _as_int(fact.get("id"))
        peer_id = _as_int(peer.get("id"))
        if str(fact.get("category") or "") == "outcome":
            status = str(fact.get("outcome_status") or "success")
            return (
                fact_id,
                peer_id,
                "mitigates" if status == "workaround" else "outcome_of",
            )
        if str(peer.get("category") or "") == "outcome":
            status = str(peer.get("outcome_status") or "success")
            return (
                peer_id,
                fact_id,
                "mitigates" if status == "workaround" else "outcome_of",
            )
        return fact_id, peer_id, "related"

    def _pending_exists(
        self,
        text: str,
        *,
        conflict_id: int,
        workspace_id: str,
        scope_id: str,
    ) -> bool:
        finder = getattr(self._store, "candidate_observation_exists", None)
        if callable(finder):
            return bool(
                finder(
                    text,
                    conflicts_with=conflict_id,
                    workspace_id=workspace_id,
                    scope_id=scope_id,
                )
            )
        return False

    def _queue_observation(
        self,
        *,
        fact: dict[str, Any],
        conflict_id: int,
        reason: str,
        evidence: str,
        peer_id: str,
        workspace_id: str,
        scope_id: str,
        apply: bool,
    ) -> bool:
        if self._pending_exists(
            str(fact.get("text") or ""),
            conflict_id=conflict_id,
            workspace_id=workspace_id,
            scope_id=scope_id,
        ):
            return False
        if apply:
            self._store.add_observation(
                "dream",
                str(fact.get("text") or ""),
                peer_id=peer_id,
                type=str(fact.get("category") or "general"),
                confidence=_clamp(fact.get("confidence"), 0.7),
                trust=_clamp(fact.get("trust"), 0.7),
                evidence=evidence,
                workspace_id=workspace_id,
                scope_id=scope_id,
                conflicts_with=int(conflict_id),
                conflict_reason=reason,
            )
        return True

    def run(
        self,
        *,
        peer_id: str = "local-user",
        workspace_id: str = "hermes",
        scope_id: str = "",
        mode: str = "dry_run",
        full: bool = False,
    ) -> dict[str, Any]:
        if mode not in {"dry_run", "apply"}:
            raise ValueError("dream mode must be dry_run or apply")
        apply = mode == "apply"
        scope = normalize_scope_id(scope_id)
        cursor_before = self._store.dream_cursor()
        max_facts = max(10, _as_int(self._config.get("dream_max_facts_per_run", 200), 200))
        max_degree = max(1, _as_int(self._config.get("zettelkasten_max_degree", 8), 8))
        min_weight = self._number("zettelkasten_min_weight", 0.55)
        vectors = self._vectors()
        active = self._store.list_active_facts(
            peer_id=peer_id,
            workspace_id=workspace_id,
            scope_ids=[scope],
            limit=5000,
        )
        if full:
            candidates = active[:max_facts]
        else:
            candidates = [
                fact
                for fact in active
                if _as_int(fact.get("id")) > cursor_before
            ][:max_facts]

        plan: dict[str, Any] = {
            "mode": mode,
            "scope_id": scope,
            "workspace_id": workspace_id,
            "peer_id": peer_id,
            "cursor_before": cursor_before,
            "cursor_after": cursor_before,
            "facts_scanned": len(candidates),
            "links_created": 0,
            "links_reinforced": 0,
            "links_pruned": 0,
            "conflicts_queued": 0,
            "stale_candidates": 0,
            "links": [],
            "conflicts": [],
            "duplicates": [],
            "stale": [],
        }
        if not candidates:
            plan["cursor_after"] = cursor_before
            if apply:
                plan["run_id"] = self._store.record_dream_run(
                    mode=mode,
                    scope_id=scope,
                    cursor_before=cursor_before,
                    cursor_after=cursor_before,
                    status="ok",
                    advance_cursor=True,
                )
            return plan

        seen_links: set[tuple[int, int, str]] = set()
        queued_pairs: set[tuple[int, int]] = set()
        try:
            for fact in candidates:
                fact_id = _as_int(fact.get("id"))
                if not fact_id:
                    continue
                if bool(fact.get("pinned")):
                    continue
                peers = [
                    peer
                    for peer in active
                    if _as_int(peer.get("id")) != fact_id
                    and not bool(peer.get("pinned"))
                ]
                scored: list[tuple[float, dict[str, Any]]] = []
                for peer in peers:
                    if _has_negation(str(fact.get("text") or "")) != _has_negation(
                        str(peer.get("text") or "")
                    ):
                        continue
                    score = self._similarity(fact, peer, vectors)
                    both_vectors = bool(
                        vectors.get(fact_id)
                        and vectors.get(_as_int(peer.get("id")))
                    )
                    threshold = LINK_SIMILARITY if both_vectors else LINK_LEXICAL
                    if score >= threshold:
                        scored.append((score, peer))
                scored.sort(key=lambda item: item[0], reverse=True)
                touched: set[int] = {fact_id}
                for score, peer in scored[:LINK_CANDIDATES]:
                    source, target, relation = self._relation(fact, peer)
                    if source == target:
                        continue
                    key = (
                        (min(source, target), max(source, target), relation)
                        if relation == "related"
                        else (source, target, relation)
                    )
                    if key in seen_links:
                        continue
                    seen_links.add(key)
                    existing = self._store.find_link(source, target, relation=relation)
                    action = "reinforce" if existing is not None else "create"
                    entry = {
                        "source": source,
                        "target": target,
                        "relation": relation,
                        "score": round(score, 4),
                        "action": action,
                        "weight": round(max(0.5, min(1.0, score)), 4),
                    }
                    plan["links"].append(entry)
                    if not apply:
                        if action == "reinforce":
                            plan["links_reinforced"] += 1
                        else:
                            plan["links_created"] += 1
                        continue
                    touched.update({source, target})
                    if existing is not None:
                        if float(existing.get("weight") or 0.0) >= min_weight:
                            result = self._store.reinforce_link(
                                int(existing["id"]), weight_bump=0.04
                            )
                            if result.get("status") == "reinforced":
                                plan["links_reinforced"] += 1
                        else:
                            result = self._store.add_link(
                                source,
                                target,
                                relation=relation,
                                weight=max(float(existing.get("weight") or 0.0), score),
                                confidence=score,
                                origin="dream",
                                reason="dream: reinforced candidate",
                            )
                            if result.get("status") in {"reinforced", "reactivated"}:
                                plan["links_reinforced"] += 1
                            else:
                                plan["links_created"] += 1
                    else:
                        result = self._store.add_link(
                            source,
                            target,
                            relation=relation,
                            weight=max(0.5, min(1.0, score)),
                            confidence=score,
                            origin="dream",
                            reason="dream: deterministic similarity",
                        )
                        if result.get("status") == "created":
                            plan["links_created"] += 1
                        elif result.get("status") in {"reinforced", "reactivated"}:
                            plan["links_reinforced"] += 1
                if apply:
                    for endpoint in touched:
                        degree = self._store.enforce_link_degree(
                            endpoint,
                            max_degree=max_degree,
                            min_weight=LINK_PRUNE_WEIGHT,
                        )
                        plan["links_pruned"] += len(degree.get("retired") or [])

                # Pass B: conservative contradiction audit.
                for older in active:
                    older_id = _as_int(older.get("id"))
                    if older_id >= fact_id or older_id == fact_id:
                        continue
                    if bool(older.get("pinned")):
                        continue
                    if _has_negation(str(fact.get("text") or "")) == _has_negation(
                        str(older.get("text") or "")
                    ):
                        continue
                    score = self._similarity(fact, older, vectors)
                    overlap = _token_similarity(
                        str(fact.get("text") or ""), str(older.get("text") or "")
                    )
                    if score < CONTRADICTION_SIMILARITY or overlap < CONTRADICTION_OVERLAP:
                        continue
                    if _clamp(fact.get("confidence")) + 0.15 < _clamp(
                        older.get("confidence")
                    ):
                        continue
                    pair = (fact_id, older_id)
                    if pair in queued_pairs:
                        continue
                    queued_pairs.add(pair)
                    reason = f"dream_conflict: conflicts with #{older_id}"
                    entry = {
                        "kind": "conflict",
                        "fact_id": fact_id,
                        "conflicts_with": older_id,
                        "score": round(score, 4),
                        "reason": reason,
                    }
                    plan["conflicts"].append(entry)
                    if self._queue_observation(
                        fact=fact,
                        conflict_id=older_id,
                        reason=reason,
                        evidence="dream contradiction audit",
                        peer_id=peer_id,
                        workspace_id=workspace_id,
                        scope_id=scope,
                        apply=apply,
                    ):
                        plan["conflicts_queued"] += 1

                # Pass C: near-duplicate reporting and conservative queuing.
                for older in active:
                    older_id = _as_int(older.get("id"))
                    if older_id >= fact_id or older_id == fact_id:
                        continue
                    if bool(older.get("pinned")):
                        continue
                    if _has_negation(str(fact.get("text") or "")) != _has_negation(
                        str(older.get("text") or "")
                    ):
                        continue
                    score = self._similarity(fact, older, vectors)
                    if score < DUPLICATE_SIMILARITY:
                        continue
                    pair = (fact_id, older_id)
                    if pair in queued_pairs:
                        continue
                    if str(fact.get("text") or "").strip() == str(
                        older.get("text") or ""
                    ).strip():
                        plan["duplicates"].append(
                            {
                                "fact_id": fact_id,
                                "duplicate_of": older_id,
                                "score": round(score, 4),
                                "action": "exact-duplicate",
                            }
                        )
                        continue
                    queued_pairs.add(pair)
                    reason = f"dream_duplicate: near-duplicate of #{older_id}"
                    plan["duplicates"].append(
                        {
                            "fact_id": fact_id,
                            "duplicate_of": older_id,
                            "score": round(score, 4),
                            "action": "pending",
                        }
                    )
                    if self._queue_observation(
                        fact=fact,
                        conflict_id=older_id,
                        reason=reason,
                        evidence="dream duplicate audit",
                        peer_id=peer_id,
                        workspace_id=workspace_id,
                        scope_id=scope,
                        apply=apply,
                    ):
                        plan["conflicts_queued"] += 1

                # Pass D: report-only stale archival candidates.
                if (
                    _age_days(str(fact.get("created_at") or "")) >= STALE_AGE_DAYS
                    and _as_int(fact.get("recall_count")) == 0
                    and str(fact.get("category") or "") not in
                    {"user_pref", "decision", "outcome"}
                    and _clamp(fact.get("importance")) < STALE_MIN_IMPORTANCE
                ):
                    plan["stale"].append(
                        {
                            "fact_id": fact_id,
                            "age_days": round(
                                _age_days(str(fact.get("created_at") or "")), 1
                            ),
                            "text": str(fact.get("text") or "")[:240],
                        }
                    )
                    plan["stale_candidates"] += 1

            plan["cursor_after"] = max(
                [cursor_before] + [_as_int(fact.get("id")) for fact in candidates]
            )
            if apply:
                run_id = self._store.record_dream_run(
                    mode=mode,
                    advance_cursor=True,
                    scope_id=scope,
                    facts_scanned=plan["facts_scanned"],
                    links_created=plan["links_created"],
                    links_reinforced=plan["links_reinforced"],
                    links_pruned=plan["links_pruned"],
                    conflicts_queued=plan["conflicts_queued"],
                    stale_candidates=plan["stale_candidates"],
                    cursor_before=cursor_before,
                    cursor_after=plan["cursor_after"],
                    status="ok",
                )
                plan["run_id"] = run_id
            return plan
        except Exception as exc:
            if apply:
                try:
                    self._store.record_dream_run(
                        mode=mode,
                        scope_id=scope,
                        facts_scanned=plan["facts_scanned"],
                        links_created=plan["links_created"],
                        links_reinforced=plan["links_reinforced"],
                        links_pruned=plan["links_pruned"],
                        conflicts_queued=plan["conflicts_queued"],
                        stale_candidates=plan["stale_candidates"],
                        cursor_before=cursor_before,
                        cursor_after=cursor_before,
                        status="failed",
                        error=str(exc),
                    )
                except Exception:
                    logger.warning("local-memory: dream audit write failed", exc_info=True)
            raise
