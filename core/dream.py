"""Deterministic, 0-LLM offline dreaming for local-memory.

The dream pass never rewrites fact text.  It proposes or applies bounded
same-scope Zettelkasten links, queues conservative contradiction and
near-duplicate audits into the existing Pending observations inbox, and
reports stale archival candidates without deleting them.
"""

from __future__ import annotations

import logging
import sqlite3
from typing import Any

try:
    from .consolidation import _has_negation, _token_similarity
    from .embeddings import cosine
    from .scoping import normalize_scope_id
    from .stale import (
        STALE_AGE_DAYS,  # noqa: F401 - re-exported for compatibility
        STALE_MIN_IMPORTANCE,  # noqa: F401 - re-exported for compatibility
        stale_predicate,
    )
    from .stale import age_days as _stale_age_days
    from .store import MemoryStore, fact_is_active, query_terms, utc_now
except ImportError:  # direct import from the plugin directory
    from core.consolidation import _has_negation, _token_similarity
    from core.embeddings import cosine
    from core.scoping import normalize_scope_id
    from core.stale import (
        STALE_AGE_DAYS,  # noqa: F401 - re-exported for compatibility
        STALE_MIN_IMPORTANCE,  # noqa: F401 - re-exported for compatibility
        stale_predicate,
    )
    from core.stale import age_days as _stale_age_days
    from core.store import MemoryStore, fact_is_active, query_terms, utc_now

logger = logging.getLogger(__name__)

LINK_CANDIDATES = 6
LINK_SIMILARITY = 0.72
LINK_LEXICAL = 0.55
LINK_PRUNE_WEIGHT = 0.35
CONTRADICTION_SIMILARITY = 0.72
CONTRADICTION_OVERLAP = 0.50
DUPLICATE_SIMILARITY = 0.74
DREAM_CANDIDATE_LIMIT_DEFAULT = 200
DREAM_CANDIDATE_LIMIT_MAX = 5000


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

    def _candidate_limit(self) -> int:
        raw = self._config.get(
            "dream_candidate_limit", DREAM_CANDIDATE_LIMIT_DEFAULT
        )
        try:
            value = int(float(raw))
        except (TypeError, ValueError, OverflowError):
            value = DREAM_CANDIDATE_LIMIT_DEFAULT
        return max(0, min(DREAM_CANDIDATE_LIMIT_MAX, value))

    def _candidate_peers(
        self,
        fact: dict[str, Any],
        active: list[dict[str, Any]],
        active_by_id: dict[int, dict[str, Any]],
        *,
        candidate_limit: int,
    ) -> tuple[list[dict[str, Any]], bool]:
        """Return the peer pool for one fact and whether it came from a full scan.

        ``dream_candidate_limit`` bounds FTS5 lexical recall.  ``0``, a fact
        with no searchable terms, or an unavailable FTS index falls back to the
        historical all-active peer scan so guards and audit coverage stay
        deterministic.
        """

        fact_id = _as_int(fact.get("id"))

        def full_pool() -> list[dict[str, Any]]:
            return [
                peer
                for peer in active
                if _as_int(peer.get("id")) != fact_id
                and not bool(peer.get("pinned"))
            ]

        if candidate_limit <= 0:
            return full_pool(), True
        terms = query_terms(str(fact.get("text") or ""), 16)
        if not terms:
            terms = query_terms(str(fact.get("keywords") or ""), 16)
        if not terms:
            return full_pool(), True
        rows, fts_available = _evolution_fts_rows(
            self._store, fact, limit=max(1, candidate_limit + 1)
        )
        if not fts_available:
            return full_pool(), True
        peers: list[dict[str, Any]] = []
        seen: set[int] = set()
        for row in rows:
            peer_id = _as_int(row.get("id"))
            if not peer_id or peer_id == fact_id or peer_id in seen:
                continue
            peer = active_by_id.get(peer_id)
            if peer is None or bool(peer.get("pinned")):
                continue
            seen.add(peer_id)
            peers.append(peer)
            if len(peers) >= candidate_limit:
                break
        return peers, False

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
        candidate_limit = self._candidate_limit()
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
            "candidates_scanned": 0,
            "full_scan": candidate_limit <= 0,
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
        active_by_id = {
            _as_int(fact.get("id")): fact
            for fact in active
            if _as_int(fact.get("id"))
        }
        try:
            for fact in candidates:
                fact_id = _as_int(fact.get("id"))
                if not fact_id:
                    continue
                if bool(fact.get("pinned")):
                    continue
                peers, full_scan = self._candidate_peers(
                    fact,
                    active,
                    active_by_id,
                    candidate_limit=candidate_limit,
                )
                if full_scan:
                    plan["full_scan"] = True
                plan["candidates_scanned"] += len(peers)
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
                for older in peers:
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
                for older in peers:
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
                if stale_predicate(fact):
                    plan["stale"].append(
                        {
                            "fact_id": fact_id,
                            "age_days": round(
                                _stale_age_days(fact.get("created_at")), 1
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


# -- proactive evolution --------------------------------------------------
#
# Called by the provider's ``evolve_fact`` background job right after a
# successful write.  This stays deterministic and bounded: no LLM, no network,
# at most one embedding call when the semantic index is already warm, and a
# single fact-history audit row per run.

_EVOLUTION_CANDIDATE_CAP = 48
_EVOLUTION_FTS_OVERFETCH = 200
_EVOLUTION_RELATIONS = ("related", "refines", "supports", "mitigates")


def _evolution_int(config: dict[str, Any], key: str, default: int, low: int, high: int) -> int:
    try:
        value = int(float(config.get(key, default)))
    except (TypeError, ValueError):
        value = default
    return max(low, min(high, value))


def _evolution_float(
    config: dict[str, Any], key: str, default: float, low: float, high: float
) -> float:
    try:
        value = float(config.get(key, default))
    except (TypeError, ValueError):
        value = default
    return max(low, min(high, value))


def _evolution_relation(fact: dict[str, Any], candidate: dict[str, Any]) -> str:
    """Infer one of ``related``, ``refines``, ``supports``, ``mitigates``."""

    fact_category = str(fact.get("category") or "")
    candidate_category = str(candidate.get("category") or "")
    fact_status = str(fact.get("outcome_status") or "").strip().lower()
    candidate_status = str(candidate.get("outcome_status") or "").strip().lower()
    if fact_category == "outcome":
        return "mitigates" if fact_status == "workaround" else "supports"
    if candidate_category == "outcome":
        return "mitigates" if candidate_status == "workaround" else "supports"
    if _has_negation(str(fact.get("text") or "")) != _has_negation(
        str(candidate.get("text") or "")
    ):
        # Polarity changes stay generic; only human review may retire facts.
        return "related"
    fact_created = str(fact.get("created_at") or "")
    candidate_created = str(candidate.get("created_at") or "")
    if candidate_created and fact_created and candidate_created < fact_created:
        return "refines"
    if candidate_category in {"decision", "project", "tool"} and float(
        candidate.get("importance") or 0.0
    ) >= float(fact.get("importance") or 0.0):
        return "supports"
    return "related"


def _evolution_relation_direction(
    fact: dict[str, Any],
    candidate: dict[str, Any],
    relation: str,
) -> tuple[int, int]:
    """Return ``(source_id, target_id)`` for one evolution relation."""

    fact_id = int(fact.get("id") or 0)
    candidate_id = int(candidate.get("id") or 0)
    if (
        relation == "mitigates"
        and str(candidate.get("category") or "") == "outcome"
    ):
        return candidate_id, fact_id
    return fact_id, candidate_id


def _evolution_fts_rows(
    store: MemoryStore,
    fact: dict[str, Any],
    *,
    limit: int,
) -> tuple[list[dict[str, Any]], bool]:
    """Return FTS5-ranked candidate rows and whether FTS was available."""

    terms = query_terms(str(fact.get("text") or ""), 16)
    if not terms:
        terms = query_terms(str(fact.get("keywords") or ""), 16)
    peer_id = str(fact.get("peer_id") or "local-user")
    workspace_id = str(fact.get("workspace_id") or "hermes")
    scope_id = str(fact.get("scope_id") or "")
    search = getattr(store, "_fts_search", None)
    if callable(search):
        if not terms:
            return [], True
        lock = getattr(store, "_lock", None)
        try:
            if lock is not None:
                with lock:
                    rows = search(
                        terms,
                        limit=max(1, int(limit)),
                        category=None,
                        peer_id=peer_id,
                        workspace_id=workspace_id,
                        scope_ids=[scope_id],
                    )
            else:
                rows = search(
                    terms,
                    limit=max(1, int(limit)),
                    category=None,
                    peer_id=peer_id,
                    workspace_id=workspace_id,
                    scope_ids=[scope_id],
                )
            return [dict(row) for row in rows], True
        except (sqlite3.Error, TypeError, ValueError, AttributeError):
            pass
        except Exception:
            pass
    # FTS unavailable: bounded fallback over active facts (max 5000).
    try:
        rows = store.list_active_facts(
            peer_id=peer_id,
            workspace_id=workspace_id,
            scope_ids=[scope_id],
            limit=5000,
        )
        return [dict(row) for row in rows], False
    except Exception:
        return [], False


def _evolution_candidates(
    store: MemoryStore,
    fact: dict[str, Any],
    *,
    min_similarity: float,
    lexical_min_similarity: float = 0.40,
    candidate_cap: int,
    embeddings: Any,
    embedder: Any,
    now: str = "",
) -> tuple[list[tuple[float, dict[str, Any]]], bool]:
    """Return ``(candidates, semantic_used)`` above the active threshold.

    Semantic vectors use ``min_similarity``; when they are unavailable, FTS5
    top candidates built from the source fact tokens are compared with the
    lexical threshold instead of scanning only the oldest 200 active ids.
    """

    fact_id = int(fact.get("id") or 0)
    peer_id = str(fact.get("peer_id") or "local-user")
    workspace_id = str(fact.get("workspace_id") or "hermes")
    scope_id = str(fact.get("scope_id") or "")
    scores: dict[int, float] = {}
    semantic_used = False
    if embeddings is not None and embedder is not None:
        try:
            vector = embedder.embed_one(str(fact.get("text") or ""))
        except Exception:
            vector = None
        if vector:
            try:
                raw = embeddings.scores(
                    vector, "fact", limit=max(candidate_cap, 16)
                )
            except Exception:
                raw = {}
            for key, score in raw.items():
                try:
                    scores[int(key)] = float(score)
                except (TypeError, ValueError):
                    continue
            semantic_used = bool(scores)
    if not scores:
        fts_limit = min(
            500, max(_EVOLUTION_FTS_OVERFETCH, int(candidate_cap) * 4)
        )
        rows, _fts_available = _evolution_fts_rows(
            store, fact, limit=fts_limit
        )
        fact_text = str(fact.get("text") or "")
        for row in rows:
            row_id = int(row.get("id") or 0)
            if not row_id or row_id == fact_id:
                continue
            scores[row_id] = _token_similarity(
                fact_text, str(row.get("text") or "")
            )
        semantic_used = False
    threshold = min_similarity if semantic_used else lexical_min_similarity

    candidates: list[tuple[float, dict[str, Any]]] = []
    for candidate_id, score in scores.items():
        if candidate_id == fact_id or score < threshold:
            continue
        try:
            candidate = store.get_fact(
                candidate_id,
                workspace_id=workspace_id,
                scope_ids=[scope_id],
                now=now,
            )
        except (TypeError, ValueError):
            continue
        if candidate is None:
            continue
        if not fact_is_active(candidate, now=now):
            continue
        if bool(candidate.get("pinned")) or candidate.get("quarantine_reason"):
            continue
        if str(candidate.get("peer_id") or "") != peer_id:
            continue
        if str(candidate.get("workspace_id") or "hermes") != workspace_id:
            continue
        candidates.append((min(1.0, max(0.0, float(score))), candidate))
    candidates.sort(key=lambda item: item[0], reverse=True)
    return candidates[: max(1, int(candidate_cap))], semantic_used


def evolve_fact_links(
    store: MemoryStore,
    *,
    fact_id: int,
    config: dict[str, Any] | None = None,
    embeddings: Any = None,
    embedder: Any = None,
) -> dict[str, Any]:
    """Add/reinforce a small set of typed links for one freshly written fact.

    Runs inside the provider's ``evolve_fact`` job, never on the synchronous
    write path. Pinned or retired facts are never modified; typed relations are
    conservative, degree-capped, and recorded in ``fact_history``.
    """

    cfg = dict(config or {})
    numeric_fact_id = int(fact_id)
    if not bool(cfg.get("proactive_evolution_enabled", True)):
        return {"status": "disabled", "fact_id": numeric_fact_id, "links": []}
    max_links = _evolution_int(cfg, "proactive_evolution_max_links", 3, 0, 10)
    semantic_min_similarity = _evolution_float(
        cfg, "proactive_evolution_min_similarity", 0.68, 0.0, 1.0
    )
    lexical_min_similarity = _evolution_float(
        cfg, "proactive_evolution_lexical_min_similarity", 0.40, 0.0, 1.0
    )
    if max_links <= 0:
        return {"status": "disabled", "fact_id": numeric_fact_id, "links": []}
    now = utc_now()
    fact = store.get_fact(numeric_fact_id, now=now)
    if fact is None:
        return {"status": "not_found", "fact_id": numeric_fact_id, "links": []}
    if (
        not fact_is_active(fact, now=now)
        or bool(fact.get("pinned"))
        or fact.get("quarantine_reason")
    ):
        return {"status": "skipped", "fact_id": numeric_fact_id, "links": []}

    candidates, semantic_used = _evolution_candidates(
        store,
        fact,
        min_similarity=semantic_min_similarity,
        lexical_min_similarity=lexical_min_similarity,
        candidate_cap=_EVOLUTION_CANDIDATE_CAP,
        embeddings=embeddings,
        embedder=embedder,
        now=now,
    )
    selected = candidates[:max_links]
    links: list[dict[str, Any]] = []
    summary_sessions: set[str] = set()
    touched: set[int] = set()
    for score, candidate in selected:
        relation = _evolution_relation(fact, candidate)
        if relation not in _EVOLUTION_RELATIONS:  # defensive
            relation = "related"
        candidate_id = int(candidate.get("id") or 0)
        if candidate_id == numeric_fact_id:
            continue
        source, target = _evolution_relation_direction(
            fact, candidate, relation
        )
        confidence = round(max(0.0, min(1.0, score)), 4)
        weight = confidence
        if _has_negation(str(fact.get("text") or "")) != _has_negation(
            str(candidate.get("text") or "")
        ):
            weight = round(weight * 0.9, 4)
        existing = store.find_link(source, target, relation=relation)
        try:
            if existing is not None:
                result = store.reinforce_link(
                    int(existing["id"]),
                    weight_bump=0.02,
                    confidence_bump=0.02,
                )
                action = "reinforced"
            else:
                result = store.add_link(
                    source,
                    target,
                    relation=relation,
                    weight=weight,
                    confidence=confidence,
                    origin="evolution",
                    reason=(
                        f"evolution: similarity {confidence:.3f} "
                        f"({'semantic' if semantic_used else 'lexical'})"
                    ),
                    peer_id=str(fact.get("peer_id") or "local-user"),
                    workspace_id=str(fact.get("workspace_id") or "hermes"),
                    scope_id=str(fact.get("scope_id") or ""),
                )
                action = "created"
        except ValueError:
            continue
        touched.update({source, target})
        links.append(
            {
                "source": source,
                "target": target,
                "relation": relation,
                "action": action,
                "score": confidence,
                "link_id": int(result.get("id") or 0),
            }
        )
        if (
            relation in {"refines", "mitigates"}
            and bool(cfg.get("proactive_evolution_refresh_summary", True))
        ):
            candidate_session = str(candidate.get("source_session_id") or "")
            fact_session = str(fact.get("source_session_id") or "")
            if candidate_session and candidate_session != fact_session:
                summary_sessions.add(candidate_session)
    if touched:
        max_degree = _evolution_int(cfg, "zettelkasten_max_degree", 8, 1, 64)
        for node_id in touched:
            try:
                store.enforce_link_degree(
                    node_id, max_degree=max_degree, min_weight=0.0
                )
            except Exception:
                logger.debug("local-memory: evolution degree cap failed", exc_info=True)
    if links:
        try:
            store.record_fact_history(
                numeric_fact_id,
                "evolve",
                metadata={
                    "semantic": semantic_used,
                    "candidates_scanned": len(candidates),
                    "summary_refresh_sessions": sorted(summary_sessions),
                    "links": links,
                },
            )
        except Exception:
            logger.debug("local-memory: evolution audit write failed", exc_info=True)
    return {
        "status": "ok",
        "fact_id": numeric_fact_id,
        "semantic": semantic_used,
        "candidates_scanned": len(candidates),
        "links": links,
        "links_created": sum(1 for item in links if item["action"] == "created"),
        "links_reinforced": sum(
            1 for item in links if item["action"] == "reinforced"
        ),
        "summary_refresh_sessions": sorted(summary_sessions)[:2],
    }


def backfill_fact_links(
    store: MemoryStore,
    *,
    config: dict[str, Any] | None = None,
    limit: int = 1000,
    dry_run: bool = True,
) -> dict[str, Any]:
    """Deterministically backfill FTS-only evolution links for active facts.

    The lexical path is used without loading embeddings. ``dry_run`` only
    reads; applying skips any pair that already has an active link (in either
    direction) so repeating the backfill never duplicates links and produces
    no writes on the second run.
    """

    cfg = dict(config or {})
    numeric_limit = max(1, min(int(limit), 5000))
    report: dict[str, Any] = {
        "ok": True,
        "status": "ok",
        "dry_run": bool(dry_run),
        "limit": numeric_limit,
        "facts_scanned": 0,
        "facts_skipped": 0,
        "facts_with_candidates": 0,
        "facts_with_links": 0,
        "candidates_scanned": 0,
        "candidate_links": 0,
        "links_eligible": 0,
        "links_existing": 0,
        "links_created": 0,
        "links_would_create": 0,
        "links": [],
        "errors": [],
    }
    if not bool(cfg.get("proactive_evolution_enabled", True)):
        report["status"] = "disabled"
        return report
    max_links = _evolution_int(cfg, "proactive_evolution_max_links", 3, 0, 10)
    if max_links <= 0:
        report["status"] = "disabled"
        return report
    semantic_min = _evolution_float(
        cfg, "proactive_evolution_min_similarity", 0.68, 0.0, 1.0
    )
    lexical_min = _evolution_float(
        cfg,
        "proactive_evolution_lexical_min_similarity",
        0.40,
        0.0,
        1.0,
    )
    report["lexical_min_similarity"] = lexical_min
    report["semantic_min_similarity"] = semantic_min
    report["max_links"] = max_links
    now = utc_now()
    try:
        facts = store.list_active_facts(limit=numeric_limit, now=now)
    except Exception as exc:
        report["ok"] = False
        report["status"] = "error"
        report["errors"].append(str(exc))
        return report
    report["facts_scanned"] = len(facts)
    seen_pairs: set[frozenset[int]] = set()
    touched: set[int] = set()
    for fact in facts:
        if bool(fact.get("pinned")) or fact.get("quarantine_reason"):
            report["facts_skipped"] += 1
            continue
        fact_id = int(fact.get("id") or 0)
        try:
            candidates, _semantic_used = _evolution_candidates(
                store,
                fact,
                min_similarity=semantic_min,
                lexical_min_similarity=lexical_min,
                candidate_cap=_EVOLUTION_CANDIDATE_CAP,
                embeddings=None,
                embedder=None,
                now=now,
            )
        except Exception as exc:
            report["errors"].append({"fact_id": fact_id, "error": str(exc)})
            continue
        report["candidates_scanned"] += len(candidates)
        if candidates:
            report["facts_with_candidates"] += 1
        fact_links: list[dict[str, Any]] = []
        new_for_fact = 0
        for score, candidate in candidates:
            if new_for_fact >= max_links:
                break
            candidate_id = int(candidate.get("id") or 0)
            if not candidate_id or candidate_id == fact_id:
                continue
            report["candidate_links"] += 1
            pair = frozenset((fact_id, candidate_id))
            if pair in seen_pairs:
                report["links_existing"] += 1
                continue
            existing = None
            finder = getattr(store, "find_link_between", None)
            if callable(finder):
                try:
                    existing = finder(fact_id, candidate_id)
                except Exception:
                    existing = None
            if existing is not None:
                report["links_existing"] += 1
                seen_pairs.add(pair)
                continue
            relation = _evolution_relation(fact, candidate)
            if relation not in _EVOLUTION_RELATIONS:
                relation = "related"
            source, target = _evolution_relation_direction(
                fact, candidate, relation
            )
            confidence = round(max(0.0, min(1.0, float(score))), 4)
            weight = confidence
            if _has_negation(str(fact.get("text") or "")) != _has_negation(
                str(candidate.get("text") or "")
            ):
                weight = round(weight * 0.9, 4)
            link_info: dict[str, Any] = {
                "fact_id": fact_id,
                "candidate_id": candidate_id,
                "source": source,
                "target": target,
                "relation": relation,
                "score": confidence,
                "action": "would_create" if dry_run else "created",
            }
            if dry_run:
                seen_pairs.add(pair)
                report["links_would_create"] += 1
                report["links_eligible"] += 1
                fact_links.append(link_info)
                new_for_fact += 1
                continue
            try:
                result = store.add_link(
                    source,
                    target,
                    relation=relation,
                    weight=weight,
                    confidence=confidence,
                    origin="evolution",
                    reason=(
                        f"evolution backfill: similarity {confidence:.3f} "
                        "(lexical)"
                    ),
                    peer_id=str(fact.get("peer_id") or "local-user"),
                    workspace_id=str(fact.get("workspace_id") or "hermes"),
                    scope_id=str(fact.get("scope_id") or ""),
                )
            except Exception as exc:
                report["errors"].append(
                    {
                        "fact_id": fact_id,
                        "candidate_id": candidate_id,
                        "error": str(exc),
                    }
                )
                continue
            seen_pairs.add(pair)
            link_info["link_id"] = int(result.get("id") or 0)
            source_id = int(result.get("source_fact_id") or source)
            target_id = int(result.get("target_fact_id") or target)
            link_info["source"] = source_id
            link_info["target"] = target_id
            report["links_created"] += 1
            report["links_would_create"] += 1
            report["links_eligible"] += 1
            fact_links.append(link_info)
            new_for_fact += 1
            touched.update((source_id, target_id))
        if fact_links:
            report["links"].extend(fact_links)
            report["facts_with_links"] += 1
            if not dry_run:
                try:
                    store.record_fact_history(
                        fact_id,
                        "evolve",
                        metadata={
                            "semantic": False,
                            "backfill": True,
                            "candidates_scanned": len(candidates),
                            "links": fact_links,
                        },
                    )
                except Exception as exc:
                    report["errors"].append(
                        {"fact_id": fact_id, "error": f"history: {exc}"}
                    )
    if touched and not dry_run:
        max_degree = _evolution_int(cfg, "zettelkasten_max_degree", 8, 1, 64)
        for node_id in sorted(touched):
            try:
                store.enforce_link_degree(
                    node_id, max_degree=max_degree, min_weight=0.0
                )
            except Exception:
                logger.debug(
                    "local-memory: evolution backfill degree cap failed",
                    exc_info=True,
                )
    if report["errors"]:
        report["ok"] = False
        report["status"] = "partial"
    return report
