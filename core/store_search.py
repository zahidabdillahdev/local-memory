"""MemoryStore mixin: Lexical, hybrid, associative, and turn-chunk search."""

from __future__ import annotations

try:
    from .store_common import (
        ASSOCIATIVE_RELATION_WEIGHTS,
        CANDIDATE_POOL,
        CATEGORIES,
        EVENT_CHUNK_VECTOR_MAX_BYTES,
        EVENT_CHUNK_VECTOR_MAX_ROWS,
        VECTOR_FORMAT_FLOAT32,
        Any,
        Iterable,
        Sequence,
        VectorCacheBudgetExceeded,
        _fact_visibility_predicate,
        _feedback_modifier,
        _fts_query,
        _message_text,
        _recency_score,
        _scope_predicate,
        anchor_match_score,
        apply_relative_margin,
        build_event_chunks,
        build_vector_matrix,
        classify_temporal_intent,
        content_hash,
        cosine,
        datetime,
        decode_vector_array,
        derive_evidence_metadata,
        encode_vector,
        evidence_coverage,
        extract_query_anchors,
        fact_evidence_metadata,
        fact_signal_metadata,
        fact_temporal_score,
        fused_rrf,
        is_container_vector_blob,
        is_historical_query,
        is_indonesian_query,
        normalize_memory_kind,
        normalize_temporal_time,
        normalize_text,
        normalize_trust_tier,
        normalize_vector_format,
        passes_signal_gate,
        query_terms,
        redact_secrets,
        select_evidence_rows,
        semantic_fallback_admits,
        sqlite3,
        suggest_rrf_weights,
        timedelta,
        timezone,
        unpack_vector,
        utc_now,
        uuid,
    )
except ImportError:  # direct import from the plugin directory
    from core.store_common import (
        ASSOCIATIVE_RELATION_WEIGHTS,
        CANDIDATE_POOL,
        CATEGORIES,
        EVENT_CHUNK_VECTOR_MAX_BYTES,
        EVENT_CHUNK_VECTOR_MAX_ROWS,
        VECTOR_FORMAT_FLOAT32,
        Any,
        Iterable,
        Sequence,
        VectorCacheBudgetExceeded,
        _fact_visibility_predicate,
        _feedback_modifier,
        _fts_query,
        _message_text,
        _recency_score,
        _scope_predicate,
        anchor_match_score,
        apply_relative_margin,
        build_event_chunks,
        build_vector_matrix,
        classify_temporal_intent,
        content_hash,
        cosine,
        datetime,
        decode_vector_array,
        derive_evidence_metadata,
        encode_vector,
        evidence_coverage,
        extract_query_anchors,
        fact_evidence_metadata,
        fact_signal_metadata,
        fact_temporal_score,
        fused_rrf,
        is_container_vector_blob,
        is_historical_query,
        is_indonesian_query,
        normalize_memory_kind,
        normalize_temporal_time,
        normalize_text,
        normalize_trust_tier,
        normalize_vector_format,
        passes_signal_gate,
        query_terms,
        redact_secrets,
        select_evidence_rows,
        semantic_fallback_admits,
        sqlite3,
        suggest_rrf_weights,
        timedelta,
        timezone,
        unpack_vector,
        utc_now,
        uuid,
    )


def _resolve_optional_numpy():
    """Resolve optional_numpy from core.store so test patches stay effective."""

    try:
        from .store import _optional_numpy as optional_numpy
    except ImportError:  # direct import from the plugin directory
        from core.store import _optional_numpy as optional_numpy
    return optional_numpy()


class StoreSearchMixin:
    """Lexical, hybrid, associative, and turn-chunk search."""


    def search(
        self,
        query: str,
        *,
        limit: int = 5,
        category: str | None = None,
        memory_kind: str = "",
        peer_id: str = "",
        workspace_id: str = "",
        scope_id: str = "",
        scope_ids: Sequence[str] | None = None,
        all_scopes: bool = False,
        include_superseded: bool = False,
        record_recall: bool = True,
        as_of: str = "",
        belief_as_of: str = "",
        recorded_as_of: str = "",
        diagnostics: bool = False,
        token_budget: int | None = None,
    ) -> list[dict[str, Any]]:
        terms = query_terms(query)
        if not terms:
            return []
        limit = max(1, min(int(limit), 50))
        category = category if category in CATEGORIES else None
        memory_kind = (
            normalize_memory_kind(memory_kind, default="")
            if str(memory_kind or "").strip()
            else ""
        )
        as_of = normalize_temporal_time(as_of, date_end=True) if as_of else ""
        belief_as_of = (
            normalize_temporal_time(
                belief_as_of or recorded_as_of, date_end=True
            )
            if (belief_as_of or recorded_as_of)
            else ""
        )

        with self._lock:
            try:
                candidate_limit = min(50, max(limit * 3, limit + 10))
                rows = self._fts_search(
                    terms,
                    limit=candidate_limit,
                    category=category,
                    peer_id=peer_id,
                    workspace_id=workspace_id,
                    scope_id=scope_id,
                    scope_ids=scope_ids,
                    all_scopes=all_scopes,
                    include_superseded=include_superseded,
                    as_of=as_of,
                    belief_as_of=belief_as_of,
                    memory_kind=memory_kind,
                )
            except sqlite3.OperationalError:
                rows = self._like_search(
                    terms,
                    limit=candidate_limit,
                    category=category,
                    peer_id=peer_id,
                    workspace_id=workspace_id,
                    scope_id=scope_id,
                    scope_ids=scope_ids,
                    all_scopes=all_scopes,
                    include_superseded=include_superseded,
                    as_of=as_of,
                    belief_as_of=belief_as_of,
                    memory_kind=memory_kind,
                )

            raw_rows = [dict(row) for row in rows]
            if raw_rows:
                feedback_by_id = self.feedback_summary(
                    [
                        int(row["id"])
                        for row in raw_rows
                        if row.get("id") is not None
                    ]
                )
                for row in raw_rows:
                    feedback = feedback_by_id.get(int(row.get("id") or 0)) or {}
                    row["flagged_stale"] = bool(feedback.get("stale"))
            selected, _selection_stats = select_evidence_rows(
                raw_rows, limit=limit, token_budget=token_budget
            )
            if selected and record_recall:
                ids = [int(row["id"]) for row in selected]
                placeholders = ",".join("?" for _ in ids)
                now = utc_now()
                with self._conn:
                    self._conn.execute(
                        f"UPDATE facts SET last_recalled_at = ?, "
                        f"recall_count = recall_count + 1 WHERE id IN ({placeholders})",
                        (now, *ids),
                    )

        historical_query = is_historical_query(query)
        if diagnostics:
            bm25_ranks = {
                int(row["id"]): index
                for index, row in enumerate(raw_rows, start=1)
                if row.get("id") is not None
            }
            for row in selected:
                fact_id = int(row.get("id") or 0)
                evidence = fact_evidence_metadata(row)
                row["signals"] = fact_signal_metadata(
                    row,
                    keyword_rank=bm25_ranks.get(fact_id),
                    temporal_match=(
                        bool(evidence.get("superseded"))
                        if historical_query
                        else None
                    ),
                )
                row["evidence"] = evidence
        return self._decorate_outcomes(selected)

    def search_hybrid(
        self,
        query: str,
        *,
        vector_scores: dict[str, float] | None = None,
        limit: int = 5,
        category: str | None = None,
        memory_kind: str = "",
        peer_id: str = "",
        workspace_id: str = "",
        scope_id: str = "",
        scope_ids: Sequence[str] | None = None,
        all_scopes: bool = False,
        include_superseded: bool = False,
        record_recall: bool = True,
        weights: dict[str, float] | None = None,
        min_trust: float = 0.0,
        profile_intent: bool = False,
        user_pref_min_vector: float = 0.45,
        min_match_score: float = 0.0,
        min_vector: float = 0.0,
        profile_min_match_score: float = 0.20,
        associative_enabled: bool = False,
        associative_hops: int = 2,
        associative_weight: float = 0.12,
        associative_hop_decay: float = 0.5,
        associative_cross_session_bonus: float = 0.15,
        associative_max_seeds: int = 5,
        associative_max_edges: int = 200,
        multilingual_fallback: bool = False,
        multilingual_min_vector: float = 0.36,
        multilingual_min_match: float = 0.37,
        multilingual_high_vector: float = 0.40,
        multilingual_high_vector_match: float = 0.30,
        multilingual_lexical_floor: float = 0.40,
        multilingual_lexical_min_vector: float = 0.30,
        multilingual_candidate_match: float = 0.20,
        multilingual_candidate_vector: float = 0.05,
        as_of: str = "",
        belief_as_of: str = "",
        recorded_as_of: str = "",
        stats_out: dict[str, Any] | None = None,
        trace_out: dict[str, Any] | None = None,
        diagnostics: bool = False,
        token_budget: int | None = None,
        temporal_weight: float = 0.0,
        adaptive_weights: bool = False,
    ) -> list[dict[str, Any]]:
        """Two-stage hybrid FTS5 + vector search.

        Stage 1 takes separate top-K BM25 and vector candidate pools. Stage 2
        fuses them with RRF, calibrated importance/recency/trust features, and
        a bounded exact lexical anchor boost. The signal-aware gate then keeps
        specific, well-supported facts instead of applying a brittle linear
        cutoff.
        """
        terms = query_terms(query)
        if not terms and not vector_scores:
            if stats_out is not None:
                stats_out.update(
                    {
                        "candidates": 0,
                        "passed": 0,
                        "gate_dropped": 0,
                        "top_score": 0.0,
                        **derive_evidence_metadata(
                            query_has_terms=bool(terms),
                            vector_scores_present=bool(vector_scores),
                            candidate_count=0,
                            gate_dropped=0,
                            passed=0,
                            rows=[],
                        ),
                    }
                )
            return []
        limit = max(1, min(int(limit), 50))
        category = category if category in CATEGORIES else None
        memory_kind = (
            normalize_memory_kind(memory_kind, default="")
            if str(memory_kind or "").strip()
            else ""
        )
        peer_id = str(peer_id or "")
        as_of = normalize_temporal_time(as_of, date_end=True) if as_of else ""
        belief_as_of = (
            normalize_temporal_time(
                belief_as_of or recorded_as_of, date_end=True
            )
            if (belief_as_of or recorded_as_of)
            else ""
        )
        weights = {
            "vector": 0.45,
            "bm25": 0.30,
            "importance": 0.10,
            "recency": 0.10,
            "trust": 0.05,
            **(weights or {}),
        }
        if adaptive_weights:
            weights = suggest_rrf_weights(query, weights)
        temporal_intent = classify_temporal_intent(query)
        temporal_weight = max(0.0, min(1.0, float(temporal_weight or 0.0)))
        trace_candidates = [] if trace_out is not None else None
        trace_channels: dict[str, list[dict[str, Any]]] = {}
        if trace_out is not None:
            trace_channels = {"fts5": [], "vector": []}
            trace_out.update(
                {
                    "weights": dict(weights),
                    "query": query,
                    "channels": trace_channels,
                    "candidates": trace_candidates,
                }
            )
        multilingual = bool(
            multilingual_fallback
            and vector_scores
            and is_indonesian_query(query)
        )

        # Stage 1: independent lexical and semantic candidate pools.
        fts_rows: list[dict[str, Any]] = []
        if terms:
            try:
                rows = self._fts_search(
                    terms,
                    limit=CANDIDATE_POOL,
                    category=category,
                    peer_id=peer_id,
                    workspace_id=workspace_id,
                    scope_id=scope_id,
                    scope_ids=scope_ids,
                    all_scopes=all_scopes,
                    include_superseded=include_superseded,
                    as_of=as_of,
                    belief_as_of=belief_as_of,
                    memory_kind=memory_kind,
                )
            except sqlite3.OperationalError:
                rows = self._like_search(
                    terms,
                    limit=CANDIDATE_POOL,
                    category=category,
                    peer_id=peer_id,
                    workspace_id=workspace_id,
                    scope_id=scope_id,
                    scope_ids=scope_ids,
                    all_scopes=all_scopes,
                    include_superseded=include_superseded,
                    as_of=as_of,
                    belief_as_of=belief_as_of,
                    memory_kind=memory_kind,
                )
            for row in rows:
                item = dict(row)
                if peer_id and str(item.get("peer_id") or "") != peer_id:
                    continue
                if workspace_id and str(item.get("workspace_id") or "") != workspace_id:
                    continue
                if scope_id and str(item.get("scope_id") or "") != scope_id:
                    continue
                fts_rows.append(item)
        if trace_out is not None:
            trace_channels["fts5"] = [
                {
                    "fact_id": int(item.get("id") or 0),
                    "rank": rank,
                    "bm25_rank_magnitude": (
                        round(abs(float(item.get("rank") or 0)), 6)
                        if item.get("rank") is not None
                        else 0.0
                    ),
                }
                for rank, item in enumerate(fts_rows, start=1)
            ]
        vector_rank: dict[int, int] = {}
        if vector_scores:
            ranked_vectors: list[tuple[int, float]] = []
            for key, score in vector_scores.items():
                try:
                    fact_id = int(key)
                except (TypeError, ValueError):
                    continue
                value = max(0.0, float(score))
                if value > 0.0:
                    ranked_vectors.append((fact_id, value))
            ranked_vectors.sort(key=lambda pair: pair[1], reverse=True)
            vector_rank = {
                fact_id: rank
                for rank, (fact_id, _score) in enumerate(
                    ranked_vectors[:CANDIDATE_POOL], start=1
                )
            }
            if trace_out is not None:
                trace_channels["vector"] = [
                    {
                        "fact_id": fact_id,
                        "rank": rank,
                        "score": round(score, 6),
                    }
                    for rank, (fact_id, score) in enumerate(
                        ranked_vectors[:CANDIDATE_POOL], start=1
                    )
                ]
        candidates: dict[int, dict[str, Any]] = {
            int(item["id"]): item for item in fts_rows
        }
        if vector_rank:
            ids = list(vector_rank)
            placeholders = ",".join("?" for _ in ids)
            sql = (
                "SELECT f.id, f.category, f.peer_id, f.workspace_id, f.scope_id, "
                "f.text, f.keywords, f.importance, f.confidence, f.trust, f.source, "
                "f.trust_tier, f.pinned, f.valid_from, f.valid_to, f.superseded_by, "
                "f.supersede_reason, f.recorded_at, f.superseded_at, "
                "f.source_event_id, f.source_session_id, f.created_at, "
                "f.last_recalled_at, f.recall_count, f.quarantine_reason, "
                "f.memory_kind, f.provenance_kind, f.source_span_start, "
                "f.source_span_end, f.derived_from, "
                "f.occurred_at, f.learned_at, NULL AS rank FROM facts f "
                f"WHERE f.id IN ({placeholders})"
            )
            params: list[Any] = list(ids)
            visibility_sql, visibility_params = _fact_visibility_predicate(
                "f",
                include_superseded=include_superseded,
                as_of=as_of,
                belief_as_of=belief_as_of,
            )
            sql += visibility_sql
            params.extend(visibility_params)
            if category:
                sql += " AND f.category = ?"
                params.append(category)
            if peer_id:
                sql += " AND f.peer_id = ?"
                params.append(peer_id)
            if workspace_id:
                sql += " AND f.workspace_id = ?"
                params.append(workspace_id)
            if memory_kind:
                sql += " AND f.memory_kind = ?"
                params.append(memory_kind)
            scope_sql, scope_params = _scope_predicate(
                "f.scope_id",
                scope_id=scope_id,
                scope_ids=scope_ids,
                all_scopes=all_scopes,
            )
            sql += scope_sql
            params.extend(scope_params)
            with self._lock:
                rows = self._conn.execute(sql, tuple(params)).fetchall()
            for row in rows:
                candidates.setdefault(int(row["id"]), dict(row))
        if not candidates:
            if stats_out is not None:
                stats_out.update(
                    {
                        "candidates": 0,
                        "passed": 0,
                        "gate_dropped": 0,
                        "top_score": 0.0,
                        **derive_evidence_metadata(
                            query_has_terms=bool(terms),
                            vector_scores_present=bool(vector_scores),
                            candidate_count=0,
                            gate_dropped=0,
                            passed=0,
                            rows=[],
                        ),
                    }
                )
            return []

        # Stage 2: RRF + calibrated features + exact lexical anchors.
        # One indexed aggregate query keeps the hot recall path O(candidates)
        # with no per-fact queries and no LLM involvement.
        feedback_by_id = self.feedback_summary(candidates.keys())
        candidate_count = len(candidates)
        gate_dropped = 0
        now = datetime.now(timezone.utc)
        bm25_rank = {
            int(item["id"]): rank for rank, item in enumerate(fts_rows, start=1)
        }
        fts_magnitudes = [
            abs(float(item["rank"]))
            for item in fts_rows
            if item.get("rank") is not None
        ]
        max_bm25 = max(fts_magnitudes) if fts_magnitudes else 0.0
        anchors = extract_query_anchors(
            query,
            [
                f"{item.get('text') or ''} {item.get('keywords') or ''}"
                for item in candidates.values()
            ],
        )
        scored: list[dict[str, Any]] = []
        for fact_id, item in candidates.items():
            trust = float(item.get("trust") or 0.0)
            if trust < float(min_trust):
                gate_dropped += 1
                if trace_out is not None:
                    trace_candidates.append(
                        {
                            "fact_id": int(fact_id),
                            "status": "dropped",
                            "reason": "below_trust_floor",
                            "trust": round(trust, 6),
                            "min_trust": float(min_trust),
                        }
                    )
                continue
            rank = item.get("rank")
            bm25_score = 0.0
            if rank is not None and max_bm25 > 0.0:
                try:
                    bm25_score = min(1.0, abs(float(rank)) / max_bm25)
                except (TypeError, ValueError):
                    bm25_score = 0.0
            vector_score = (
                max(0.0, float(vector_scores.get(str(fact_id), 0.0)))
                if vector_scores
                else 0.0
            )
            if (
                vector_scores
                and not multilingual
                and not profile_intent
                and str(item.get("category") or "") == "user_pref"
                and vector_score < float(user_pref_min_vector)
                and anchor_match_score(
                    f"{item.get('text') or ''} {item.get('keywords') or ''}",
                    anchors,
                )
                < 0.75
            ):
                gate_dropped += 1
                if trace_out is not None:
                    trace_candidates.append(
                        {
                            "fact_id": int(fact_id),
                            "status": "dropped",
                            "reason": "below_user_pref_vector",
                            "vector_score": round(vector_score, 6),
                            "user_pref_min_vector": float(user_pref_min_vector),
                        }
                    )
                continue
            importance = max(0.0, min(1.0, float(item.get("importance") or 0.0)))
            recency = _recency_score(item.get("created_at"), now)
            rrf_score = fused_rrf(
                vector_rank.get(fact_id),
                bm25_rank.get(fact_id),
                vector_weight=weights["vector"],
                bm25_weight=weights["bm25"],
            )
            anchor_score = anchor_match_score(
                f"{item.get('text') or ''} {item.get('keywords') or ''}",
                anchors,
            )
            base = (
                weights["vector"] * vector_score
                + weights["bm25"] * bm25_score
                + weights["importance"] * importance
                + weights["recency"] * recency
                + weights["trust"] * trust
            )
            match_score = max(
                0.0,
                min(1.0, 0.65 * base + 0.25 * rrf_score + 0.10 * anchor_score),
            )
            feedback = feedback_by_id.get(int(fact_id)) or {}
            if int(feedback.get("harmful", 0) or 0) > 0:
                # Harmful feedback is a hard suppression gate: the fact is
                # deterministic and operator-confirmed as misleading.
                gate_dropped += 1
                if trace_out is not None:
                    trace_candidates.append(
                        {
                            "fact_id": int(fact_id),
                            "status": "dropped",
                            "reason": "harmful_feedback",
                            "feedback": dict(feedback),
                            "match_score": round(match_score, 6),
                            "text": str(item.get("text") or "")[:240],
                        }
                    )
                continue
            feedback_modifier = _feedback_modifier(feedback)
            match_score = max(0.0, min(1.0, match_score + feedback_modifier))
            item["feedback"] = dict(feedback)
            item["feedback_modifier"] = round(feedback_modifier, 6)
            item["flagged_stale"] = bool(feedback.get("stale"))
            item["bm25_score"] = round(bm25_score, 6)
            item["vector_score"] = round(vector_score, 6)
            item["rrf_score"] = round(rrf_score, 6)
            item["anchor_score"] = round(anchor_score, 6)
            item["match_score"] = round(match_score, 6)
            if multilingual:
                candidate_ok = (
                    match_score >= float(multilingual_candidate_match)
                    and vector_score >= float(multilingual_candidate_vector)
                )
            else:
                candidate_ok = passes_signal_gate(
                    match_score=match_score,
                    vector_score=vector_score,
                    anchor_score=anchor_score,
                    anchors=anchors,
                    min_match_score=min_match_score,
                    min_vector=min_vector,
                    profile_intent=profile_intent,
                    profile_min_match_score=profile_min_match_score,
                )
            if trace_out is not None:
                trace_candidates.append(
                    {
                        "fact_id": int(fact_id),
                        "status": "passed" if candidate_ok else "dropped",
                        "reason": (
                            ""
                            if candidate_ok
                            else "below_vector_floor"
                            if vector_score < float(min_vector)
                            else "below_score_floor"
                        ),
                        "channels": {
                            "fts5_rank": bm25_rank.get(fact_id),
                            "vector_rank": vector_rank.get(fact_id),
                            "vector_score": round(vector_score, 6),
                            "bm25_score": round(bm25_score, 6),
                        },
                        "rrf_score": round(rrf_score, 6),
                        "anchor_score": round(anchor_score, 6),
                        "modifiers": {
                            "trust": round(trust, 6),
                            "importance": round(importance, 6),
                            "recency": round(recency, 6),
                            "pin_boost": 0.0,
                            "feedback": round(feedback_modifier, 6),
                        },
                        "feedback_modifier": round(feedback_modifier, 6),
                        "feedback": dict(feedback),
                        "flagged_stale": bool(feedback.get("stale")),
                        "match_score": round(match_score, 6),
                        "pinned": bool(item.get("pinned")),
                        "text": str(item.get("text") or "")[:240],
                        "valid_to": item.get("valid_to"),
                    }
                )
            if not candidate_ok:
                gate_dropped += 1
                continue
            scored.append(item)

        associative_trace: list[dict[str, Any]] = []
        if associative_enabled and scored:
            assoc_weight = max(0.0, min(1.0, float(associative_weight)))
            assoc_hops = max(1, min(2, int(associative_hops)))
            assoc_seeds = max(1, min(10, int(associative_max_seeds)))
            assoc_max_edges = max(0, min(1000, int(associative_max_edges)))
            assoc_decay = max(0.0, min(1.0, float(associative_hop_decay)))
            assoc_cross_bonus = max(
                0.0, min(1.0, float(associative_cross_session_bonus))
            )
            seed_rows = sorted(
                scored,
                key=lambda row: float(row.get("match_score") or 0.0),
                reverse=True,
            )[:assoc_seeds]
            graph_scores = self.associative_scores(
                [int(row["id"]) for row in seed_rows if row.get("id") is not None],
                hops=assoc_hops,
                max_edges=assoc_max_edges,
                hop_decay=assoc_decay,
                cross_session_bonus=assoc_cross_bonus,
                max_seeds=assoc_seeds,
                min_trust=float(min_trust),
                as_of=as_of,
                belief_as_of=belief_as_of,
            )
            if graph_scores:
                by_id = {
                    int(row["id"]): row
                    for row in scored
                    if row.get("id") is not None
                }
                for row in scored:
                    fact_id = int(row.get("id") or 0)
                    info = graph_scores.get(fact_id)
                    if info is None:
                        continue
                    current = float(row.get("match_score") or 0.0)
                    boosted = current + assoc_weight * float(
                        info["graph_score"]
                    ) * (1.0 - current)
                    row["match_score"] = round(
                        min(1.0, max(0.0, boosted)), 6
                    )
                    row["graph_score"] = round(
                        float(info["graph_score"]), 6
                    )
                    row["associative_hop"] = int(info["hop"])
                    row["associative_relation"] = str(info["relation"])
                    associative_trace.append(
                        {
                            "fact_id": fact_id,
                            "graph_score": row["graph_score"],
                            "hop": row["associative_hop"],
                            "relation": row["associative_relation"],
                            "added": False,
                            "match_score": row["match_score"],
                        }
                    )
                missing = [
                    fact_id
                    for fact_id in graph_scores
                    if fact_id not in by_id
                ]
                missing.sort(
                    key=lambda fact_id: float(
                        graph_scores[fact_id]["graph_score"]
                    ),
                    reverse=True,
                )
                missing = missing[: max(1, assoc_seeds) * 2]
                if missing:
                    placeholders = ",".join("?" for _ in missing)
                    graph_sql = (
                        "SELECT f.id, f.category, f.peer_id, "
                        "f.workspace_id, f.scope_id, f.text, f.keywords, "
                        "f.importance, f.confidence, f.trust, f.source, "
                        "f.trust_tier, f.pinned, f.valid_from, f.valid_to, "
                        "f.superseded_by, f.supersede_reason, f.recorded_at, "
                        "f.superseded_at, f.source_event_id, "
                        "f.source_session_id, f.created_at, "
                        "f.last_recalled_at, f.recall_count, "
                        "f.memory_kind, f.provenance_kind, f.source_span_start, "
                        "f.source_span_end, f.derived_from, "
                        "f.quarantine_reason, f.occurred_at, f.learned_at, "
                        "NULL AS rank FROM facts f "
                        f"WHERE f.id IN ({placeholders})"
                    )
                    graph_params: list[Any] = list(missing)
                    visibility_sql, visibility_params = (
                        _fact_visibility_predicate(
                            "f",
                            include_superseded=include_superseded,
                            as_of=as_of,
                            belief_as_of=belief_as_of,
                        )
                    )
                    graph_sql += visibility_sql
                    graph_params.extend(visibility_params)
                    if category:
                        graph_sql += " AND f.category = ?"
                        graph_params.append(category)
                    if peer_id:
                        graph_sql += " AND f.peer_id = ?"
                        graph_params.append(peer_id)
                    if workspace_id:
                        graph_sql += " AND f.workspace_id = ?"
                        graph_params.append(workspace_id)
                    if memory_kind:
                        graph_sql += " AND f.memory_kind = ?"
                        graph_params.append(memory_kind)
                    scope_sql, scope_params = _scope_predicate(
                        "f.scope_id",
                        scope_id=scope_id,
                        scope_ids=scope_ids,
                        all_scopes=all_scopes,
                    )
                    graph_sql += scope_sql
                    graph_params.extend(scope_params)
                    with self._lock:
                        graph_rows = self._conn.execute(
                            graph_sql, tuple(graph_params)
                        ).fetchall()
                    graph_feedback = self.feedback_summary(missing)
                    for graph_row in graph_rows:
                        row = dict(graph_row)
                        fact_id = int(row.get("id") or 0)
                        info = graph_scores.get(fact_id)
                        if info is None or row.get("quarantine_reason"):
                            continue
                        if float(row.get("trust") or 0.0) < float(min_trust):
                            continue
                        feedback = graph_feedback.get(fact_id) or {}
                        if int(feedback.get("harmful", 0) or 0) > 0:
                            continue
                        row["match_score"] = round(
                            min(
                                1.0,
                                assoc_weight
                                * float(info["graph_score"]),
                            ),
                            6,
                        )
                        row["graph_score"] = round(
                            float(info["graph_score"]), 6
                        )
                        row["associative_hop"] = int(info["hop"])
                        row["associative_relation"] = str(info["relation"])
                        row["associative_added"] = True
                        row["vector_score"] = 0.0
                        row["bm25_score"] = 0.0
                        row["rrf_score"] = 0.0
                        row["anchor_score"] = 0.0
                        row["feedback"] = dict(feedback)
                        row["feedback_modifier"] = 0.0
                        scored.append(row)
                        by_id[fact_id] = row
                        associative_trace.append(
                            {
                                "fact_id": fact_id,
                                "graph_score": row["graph_score"],
                                "hop": row["associative_hop"],
                                "relation": row["associative_relation"],
                                "added": True,
                                "match_score": row["match_score"],
                            }
                        )
                if trace_out is not None:
                    associative_trace.sort(
                        key=lambda item: float(
                            item.get("graph_score") or 0.0
                        ),
                        reverse=True,
                    )
                    trace_out["associative"] = associative_trace
                    channels = trace_out.get("channels")
                    if isinstance(channels, dict):
                        channels["associative"] = list(associative_trace)
                    trace_out["associative_enabled"] = True
                    trace_out["associative_seeds"] = [
                        int(row["id"]) for row in seed_rows
                    ]
                    trace_out["associative_hops"] = assoc_hops
                    trace_out["associative_edges_budget"] = assoc_max_edges
        supersession_added = 0
        if (
            temporal_intent.kind == "change"
            and include_superseded
            and scored
        ):
            successor_scores = {
                int(row["id"]): float(row.get("match_score") or 0.0)
                for row in scored
                if row.get("id") is not None
            }
            if successor_scores:
                successor_ids = list(successor_scores)
                placeholders = ",".join("?" for _ in successor_ids)
                predecessor_sql = (
                    "SELECT f.id, f.category, f.peer_id, f.workspace_id, "
                    "f.scope_id, f.text, f.keywords, f.importance, f.confidence, "
                    "f.trust, f.source, f.trust_tier, f.pinned, f.valid_from, "
                    "f.valid_to, f.superseded_by, f.supersede_reason, f.recorded_at, "
                    "f.superseded_at, f.source_event_id, f.source_session_id, "
                    "f.created_at, f.last_recalled_at, f.recall_count, "
                    "f.memory_kind, f.provenance_kind, f.source_span_start, "
                    "f.source_span_end, f.derived_from, "
                    "f.quarantine_reason, f.occurred_at, f.learned_at, NULL AS rank "
                    f"FROM facts f WHERE f.superseded_by IN ({placeholders})"
                )
                params: list[Any] = list(successor_ids)
                visibility_sql, visibility_params = _fact_visibility_predicate(
                    "f",
                    include_superseded=True,
                    as_of=as_of,
                    belief_as_of=belief_as_of,
                )
                predecessor_sql += visibility_sql
                params.extend(visibility_params)
                if category:
                    predecessor_sql += " AND f.category = ?"
                    params.append(category)
                if peer_id:
                    predecessor_sql += " AND f.peer_id = ?"
                    params.append(peer_id)
                if workspace_id:
                    predecessor_sql += " AND f.workspace_id = ?"
                    params.append(workspace_id)
                if memory_kind:
                    predecessor_sql += " AND f.memory_kind = ?"
                    params.append(memory_kind)
                scope_sql, scope_params = _scope_predicate(
                    "f.scope_id",
                    scope_id=scope_id,
                    scope_ids=scope_ids,
                    all_scopes=all_scopes,
                )
                predecessor_sql += scope_sql
                params.extend(scope_params)
                with self._lock:
                    predecessors = self._conn.execute(
                        predecessor_sql, tuple(params)
                    ).fetchall()
                predecessor_rows = [dict(row) for row in predecessors]
                predecessor_ids = [
                    int(row["id"])
                    for row in predecessor_rows
                    if row.get("id") is not None
                ]
                predecessor_feedback = (
                    self.feedback_summary(predecessor_ids)
                    if predecessor_ids
                    else {}
                )
                existing_ids = {
                    int(row["id"])
                    for row in scored
                    if row.get("id") is not None
                }
                for row in predecessor_rows:
                    predecessor_id = int(row.get("id") or 0)
                    if not predecessor_id or predecessor_id in existing_ids:
                        continue
                    if row.get("quarantine_reason"):
                        continue
                    if float(row.get("trust") or 0.0) < float(min_trust):
                        continue
                    feedback = predecessor_feedback.get(predecessor_id) or {}
                    if int(feedback.get("harmful", 0) or 0) > 0:
                        continue
                    successor_id = int(row.get("superseded_by") or 0)
                    base_score = float(successor_scores.get(successor_id, 0.0))
                    row["match_score"] = round(
                        min(1.0, max(0.0, base_score * 0.9)), 6
                    )
                    row["bm25_score"] = 0.0
                    row["vector_score"] = 0.0
                    row["rrf_score"] = 0.0
                    row["anchor_score"] = 0.0
                    row["feedback"] = dict(feedback)
                    row["feedback_modifier"] = 0.0
                    row["supersession_of"] = successor_id
                    row["temporal_score"] = 1.0
                    scored.append(row)
                    existing_ids.add(predecessor_id)
                    supersession_added += 1
        if temporal_weight > 0.0 or diagnostics:
            for row in scored:
                t_score = fact_temporal_score(row, temporal_intent)
                if diagnostics or temporal_weight > 0.0:
                    row["temporal_score"] = round(t_score, 6)
                if temporal_weight > 0.0 and t_score > 0.0:
                    current = float(row.get("match_score") or 0.0)
                    row["match_score"] = round(
                        min(
                            1.0,
                            current
                            + temporal_weight * t_score * (1.0 - current),
                        ),
                        6,
                    )
        scored.sort(key=lambda row: row["match_score"], reverse=True)
        max_multilingual_vector = 0.0
        if multilingual and scored:
            top_rows = scored[: max(1, int(limit))]
            max_multilingual_vector = max(
                (float(row.get("vector_score", 0.0)) for row in top_rows),
                default=0.0,
            )
            max_match = max(
                (float(row.get("match_score", 0.0)) for row in top_rows),
                default=0.0,
            )
            semantic_ok = semantic_fallback_admits(
                max_multilingual_vector,
                max_match,
                min_vector=float(multilingual_min_vector),
                min_match=float(multilingual_min_match),
                high_vector=float(multilingual_high_vector),
                high_vector_match=float(multilingual_high_vector_match),
            )
            evidence_text = " ".join(
                f"{row.get('text') or ''} {row.get('keywords') or ''}"
                for row in scored[: max(1, int(limit))]
            )
            lexical_coverage = evidence_coverage(query, evidence_text)
            lexical_ok = (
                lexical_coverage >= float(multilingual_lexical_floor)
                and max_multilingual_vector >= float(multilingual_lexical_min_vector)
            )
            match_ok = max_match >= max(0.0, float(min_match_score))
            if not (semantic_ok or lexical_ok or match_ok):
                scored = []
        elif float(min_match_score) > 0.0 or float(min_vector) > 0.0:
            scored = apply_relative_margin(scored)
        scored.sort(key=lambda row: row["match_score"], reverse=True)
        selected, selection_stats = select_evidence_rows(
            scored, limit=limit, token_budget=token_budget
        )
        historical_query = temporal_intent.historical
        if trace_out is not None:
            if not scored:
                for candidate in trace_candidates:
                    if candidate.get("status") == "passed":
                        candidate["status"] = "dropped"
                        candidate["reason"] = "below_relative_margin"
            trace_out.update(
                {
                    "candidate_count": candidate_count,
                    "passed": len(scored),
                    "gate_dropped": max(0, candidate_count - len(scored)),
                    "duplicates_dropped": selection_stats["duplicates_dropped"],
                    "budget_dropped": selection_stats["budget_dropped"],
                    "tokens": selection_stats["tokens"],
                    "historical_query": historical_query,
                    "temporal_intent": temporal_intent.as_dict(),
                    "supersession_added": supersession_added,
                    "selected_ids": [int(row["id"]) for row in selected],
                    "selected_scores": [
                        {
                            "fact_id": int(row["id"]),
                            "match_score": float(row.get("match_score") or 0.0),
                        }
                        for row in selected
                    ],
                }
            )
        if stats_out is not None:
            metadata = derive_evidence_metadata(
                query_has_terms=bool(terms),
                vector_scores_present=bool(vector_scores),
                candidate_count=candidate_count,
                gate_dropped=max(0, candidate_count - len(scored)),
                passed=len(scored),
                rows=selected,
            )
            stats_out.update(
                {
                    "candidates": candidate_count,
                    "passed": len(scored),
                    "gate_dropped": max(0, candidate_count - len(scored)),
                    "top_score": float(selected[0]["match_score"]) if selected else 0.0,
                    "multilingual_fallback": multilingual,
                    "multilingual_max_vector": (
                        round(max_multilingual_vector, 6)
                        if multilingual
                        else 0.0
                    ),
                    "duplicates_dropped": selection_stats["duplicates_dropped"],
                    "budget_dropped": selection_stats["budget_dropped"],
                    "tokens": selection_stats["tokens"],
                    "historical_query": historical_query,
                    "temporal_intent": temporal_intent.as_dict(),
                    "supersession_added": supersession_added,
                    **metadata,
                }
            )
        if diagnostics:
            graph_ranks: dict[int, int] = {}
            if associative_trace:
                ordered_graph = sorted(
                    associative_trace,
                    key=lambda item: float(item.get("graph_score") or 0.0),
                    reverse=True,
                )
                graph_ranks = {
                    int(item["fact_id"]): index
                    for index, item in enumerate(ordered_graph, start=1)
                }
            for row in selected:
                fact_id = int(row.get("id") or 0)
                evidence = fact_evidence_metadata(row)
                temporal_score = row.get("temporal_score")
                if temporal_score is None:
                    temporal_score = fact_temporal_score(row, temporal_intent)
                    if temporal_weight > 0.0:
                        row["temporal_score"] = round(temporal_score, 6)
                temporal_match = None
                if (
                    historical_query
                    or temporal_intent.kind != "general"
                    or temporal_weight > 0.0
                ):
                    temporal_match = bool(float(temporal_score or 0.0) > 0.0)
                row["signals"] = fact_signal_metadata(
                    row,
                    keyword_rank=bm25_rank.get(fact_id),
                    semantic_rank=vector_rank.get(fact_id),
                    graph_rank=graph_ranks.get(fact_id),
                    temporal_match=temporal_match,
                )
                row["evidence"] = evidence
        if selected and record_recall:
            ids = [int(row["id"]) for row in selected]
            placeholders = ",".join("?" for _ in ids)
            now_text = utc_now()
            with self._lock, self._conn:
                self._conn.execute(
                    f"UPDATE facts SET last_recalled_at = ?, "
                    f"recall_count = recall_count + 1 WHERE id IN ({placeholders})",
                    (now_text, *ids),
                )
        return self._decorate_outcomes(selected)

    def associative_scores(
        self,
        seed_fact_ids: Sequence[int],
        *,
        hops: int = 2,
        max_edges: int = 200,
        hop_decay: float = 0.5,
        cross_session_bonus: float = 0.15,
        max_seeds: int = 5,
        min_trust: float = 0.0,
        as_of: str = "",
        belief_as_of: str = "",
    ) -> dict[int, dict[str, Any]]:
        """Bounded 1–2 hop traversal over active ``fact_links``.

        Returns ``{neighbor_fact_id: {graph_score, hop, relation, path,
        cross_session}}`` for neighbors reachable from *seed_fact_ids*.  The
        traversal only follows active, temporally valid links whose owner and
        scope match the seed fact, respects ``max_edges`` and ``max_seeds``,
        and never mutates anything.
        """

        hops = max(1, min(2, int(hops)))
        max_edges = max(0, min(1000, int(max_edges)))
        max_seeds = max(1, min(10, int(max_seeds)))
        hop_decay = max(0.0, min(1.0, float(hop_decay)))
        cross_session_bonus = max(0.0, min(1.0, float(cross_session_bonus)))
        as_of = normalize_temporal_time(as_of, date_end=True) if as_of else ""
        belief_as_of = (
            normalize_temporal_time(belief_as_of, date_end=True)
            if belief_as_of
            else ""
        )
        seed_ids: list[int] = []
        seen_seeds: set[int] = set()
        for value in seed_fact_ids:
            try:
                fact_id = int(value)
            except (TypeError, ValueError):
                continue
            if fact_id <= 0 or fact_id in seen_seeds:
                continue
            seen_seeds.add(fact_id)
            seed_ids.append(fact_id)
            if len(seed_ids) >= max_seeds:
                break
        if not seed_ids:
            return {}
        placeholders = ",".join("?" for _ in seed_ids)
        visibility_sql, visibility_params = _fact_visibility_predicate(
            "facts", as_of=as_of, belief_as_of=belief_as_of
        )
        with self._lock:
            rows = self._conn.execute(
                f"SELECT * FROM facts WHERE id IN ({placeholders})"
                + visibility_sql,
                tuple(seed_ids) + tuple(visibility_params),
            ).fetchall()
        seeds = {int(row["id"]): dict(row) for row in rows}
        frontier: list[tuple[int, dict[str, Any]]] = [
            (fact_id, seeds[fact_id]) for fact_id in seed_ids if fact_id in seeds
        ]
        if not frontier:
            return {}
        visited: set[int] = set(seeds)
        results: dict[int, dict[str, Any]] = {}
        edges_scanned = 0
        for depth in range(1, hops + 1):
            if not frontier or edges_scanned >= max_edges:
                break
            next_frontier: dict[int, dict[str, Any]] = {}
            for node_id, node in frontier:
                remaining = max_edges - edges_scanned
                if remaining <= 0:
                    break
                try:
                    links = self.get_fact_links(
                        node_id,
                        peer_id=str(node.get("peer_id") or ""),
                        workspace_id=str(node.get("workspace_id") or ""),
                        scope_id=str(node.get("scope_id") or ""),
                        as_of=as_of,
                        belief_as_of=belief_as_of,
                        limit=min(50, remaining),
                    )
                except Exception:
                    continue
                edges_scanned += len(links)
                node_session = str(node.get("source_session_id") or "")
                for link in links:
                    neighbor = dict(link.get("neighbor") or {})
                    neighbor_id = int(neighbor.get("id") or 0)
                    if not neighbor_id or neighbor_id in seeds:
                        continue
                    if neighbor.get("quarantine_reason"):
                        continue
                    try:
                        trust = float(neighbor.get("trust") or 0.0)
                    except (TypeError, ValueError):
                        trust = 0.0
                    if trust < float(min_trust):
                        continue
                    relation = str(link.get("relation") or "related")
                    relation_weight = float(
                        ASSOCIATIVE_RELATION_WEIGHTS.get(relation, 0.5)
                    )
                    try:
                        weight = max(0.0, min(1.0, float(link.get("weight") or 0.0)))
                        confidence = max(
                            0.0, min(1.0, float(link.get("confidence") or 0.0))
                        )
                    except (TypeError, ValueError):
                        weight = confidence = 0.0
                    score = (
                        weight
                        * confidence
                        * relation_weight
                        * (hop_decay ** depth)
                    )
                    neighbor_session = str(
                        neighbor.get("source_session_id") or ""
                    )
                    cross_session = bool(
                        node_session
                        and neighbor_session
                        and node_session != neighbor_session
                    )
                    if cross_session:
                        score += cross_session_bonus
                    score = max(0.0, min(1.0, score))
                    previous = results.get(neighbor_id)
                    if previous is None or score > float(
                        previous.get("graph_score") or 0.0
                    ):
                        results[neighbor_id] = {
                            "graph_score": score,
                            "hop": depth,
                            "relation": relation,
                            "path": [node_id, neighbor_id],
                            "cross_session": cross_session,
                        }
                    if neighbor_id not in visited:
                        next_frontier[neighbor_id] = neighbor
            if not next_frontier:
                break
            visited.update(next_frontier)
            ordered = sorted(
                next_frontier.items(),
                key=lambda item: float(
                    results.get(item[0], {}).get("graph_score") or 0.0
                ),
                reverse=True,
            )[:max_seeds]
            frontier = [(neighbor_id, row) for neighbor_id, row in ordered]
        return results

    def _fts_search(
        self,
        terms: Sequence[str],
        *,
        limit: int,
        category: str | None,
        peer_id: str = "",
        workspace_id: str = "",
        scope_id: str = "",
        scope_ids: Sequence[str] | None = None,
        all_scopes: bool = False,
        include_superseded: bool = False,
        as_of: str = "",
        belief_as_of: str = "",
        memory_kind: str = "",
    ) -> list[sqlite3.Row]:
        sql = """
            SELECT f.id, f.category, f.peer_id, f.workspace_id, f.scope_id,
                   f.text, f.keywords, f.importance,
                   f.confidence, f.trust, f.source, f.trust_tier, f.pinned,
                   f.valid_from, f.valid_to, f.superseded_by,
                   f.supersede_reason, f.recorded_at, f.superseded_at,
                   f.source_event_id, f.source_session_id, f.created_at,
                   f.last_recalled_at, f.recall_count, f.occurred_at,
                   f.learned_at, f.quarantine_reason,
                   f.memory_kind, f.provenance_kind, f.source_span_start,
                   f.source_span_end, f.derived_from,
                   bm25(facts_fts) AS rank
            FROM facts_fts
            JOIN facts f ON f.id = facts_fts.rowid
            WHERE facts_fts MATCH ?
        """
        params: list[Any] = [_fts_query(terms)]
        visibility_sql, visibility_params = _fact_visibility_predicate(
            "f",
            include_superseded=include_superseded,
            as_of=as_of,
            belief_as_of=belief_as_of,
        )
        sql += visibility_sql
        params.extend(visibility_params)
        if category:
            sql += " AND f.category = ?"
            params.append(category)
        if peer_id:
            sql += " AND f.peer_id = ?"
            params.append(peer_id)
        if workspace_id:
            sql += " AND f.workspace_id = ?"
            params.append(workspace_id)
        if memory_kind:
            sql += " AND f.memory_kind = ?"
            params.append(memory_kind)
        scope_sql, scope_params = _scope_predicate(
            "f.scope_id",
            scope_id=scope_id,
            scope_ids=scope_ids,
            all_scopes=all_scopes,
        )
        sql += scope_sql
        params.extend(scope_params)
        sql += " ORDER BY rank ASC, f.importance DESC, f.created_at DESC LIMIT ?"
        params.append(limit)
        return self._conn.execute(sql, params).fetchall()

    def _like_search(
        self,
        terms: Sequence[str],
        *,
        limit: int,
        category: str | None,
        peer_id: str = "",
        workspace_id: str = "",
        scope_id: str = "",
        scope_ids: Sequence[str] | None = None,
        all_scopes: bool = False,
        include_superseded: bool = False,
        as_of: str = "",
        belief_as_of: str = "",
        memory_kind: str = "",
    ) -> list[sqlite3.Row]:
        clauses = []
        params: list[Any] = []
        for term in terms:
            clauses.append("(f.text LIKE ? OR f.keywords LIKE ?)")
            params.extend([f"%{term}%", f"%{term}%"])
        sql = (
            "SELECT f.id, f.category, f.peer_id, f.workspace_id, f.scope_id, "
            "f.text, f.keywords, f.importance, f.confidence, f.trust, f.source, "
            "f.trust_tier, f.pinned, f.valid_from, f.valid_to, f.superseded_by, "
            "f.supersede_reason, f.recorded_at, f.superseded_at, "
            "f.source_event_id, f.source_session_id, f.created_at, "
            "f.last_recalled_at, f.recall_count, f.occurred_at, "
            "f.learned_at, f.quarantine_reason, "
            "f.memory_kind, f.provenance_kind, f.source_span_start, "
            "f.source_span_end, f.derived_from, 0.0 AS rank "
            "FROM facts f WHERE ("
            + " OR ".join(clauses)
            + ")"
        )
        visibility_sql, visibility_params = _fact_visibility_predicate(
            "f",
            include_superseded=include_superseded,
            as_of=as_of,
            belief_as_of=belief_as_of,
        )
        sql += visibility_sql
        params.extend(visibility_params)
        if category:
            sql += " AND f.category = ?"
            params.append(category)
        if peer_id:
            sql += " AND f.peer_id = ?"
            params.append(peer_id)
        if workspace_id:
            sql += " AND f.workspace_id = ?"
            params.append(workspace_id)
        if memory_kind:
            sql += " AND f.memory_kind = ?"
            params.append(memory_kind)
        scope_sql, scope_params = _scope_predicate(
            "f.scope_id",
            scope_id=scope_id,
            scope_ids=scope_ids,
            all_scopes=all_scopes,
        )
        sql += scope_sql
        params.extend(scope_params)
        sql += " ORDER BY f.importance DESC, f.created_at DESC LIMIT ?"
        params.append(limit)
        return self._conn.execute(sql, params).fetchall()

    def list_facts(
        self,
        *,
        category: str | None = None,
        limit: int = 20,
        peer_id: str = "",
        workspace_id: str = "",
        scope_id: str = "",
        scope_ids: Sequence[str] | None = None,
        all_scopes: bool = False,
        trust_tier: str = "",
        pinned_only: bool = False,
        memory_kind: str = "",
        order_by: str = "",
        as_of: str = "",
        belief_as_of: str = "",
        recorded_as_of: str = "",
    ) -> list[dict[str, Any]]:
        limit = max(1, min(int(limit), 100))
        category = category if category in CATEGORIES else None
        memory_kind = (
            normalize_memory_kind(memory_kind, default="")
            if str(memory_kind or "").strip()
            else ""
        )
        as_of = normalize_temporal_time(as_of, date_end=True) if as_of else ""
        belief_as_of = (
            normalize_temporal_time(
                belief_as_of or recorded_as_of, date_end=True
            )
            if (belief_as_of or recorded_as_of)
            else ""
        )
        sql = (
            "SELECT f.id, f.category, f.peer_id, f.workspace_id, f.scope_id, "
            "f.text, f.importance, f.trust, f.trust_tier, f.pinned, "
            "f.quarantine_reason, f.source, f.valid_from, f.valid_to, "
            "f.superseded_by, f.supersede_reason, f.recorded_at, f.superseded_at, "
            "f.source_event_id, f.source_session_id, f.created_at, f.updated_at, "
            "f.last_recalled_at, f.recall_count, f.memory_kind, f.provenance_kind, "
            "f.source_span_start, f.source_span_end, f.derived_from "
            "FROM facts f WHERE 1=1"
        )
        params: list[Any] = []
        visibility_sql, visibility_params = _fact_visibility_predicate(
            "f",
            as_of=as_of,
            belief_as_of=belief_as_of,
        )
        sql += visibility_sql
        params.extend(visibility_params)
        if category:
            sql += " AND f.category = ?"
            params.append(category)
        if peer_id:
            sql += " AND f.peer_id = ?"
            params.append(peer_id)
        if workspace_id:
            sql += " AND f.workspace_id = ?"
            params.append(workspace_id)
        if trust_tier:
            sql += " AND f.trust_tier = ?"
            params.append(normalize_trust_tier(trust_tier))
        if pinned_only:
            sql += " AND f.pinned = 1"
        if memory_kind:
            sql += " AND f.memory_kind = ?"
            params.append(memory_kind)
        scope_sql, scope_params = _scope_predicate(
            "f.scope_id", scope_id=scope_id, scope_ids=scope_ids, all_scopes=all_scopes
        )
        sql += scope_sql
        params.extend(scope_params)
        if str(order_by or "").strip().lower() == "importance":
            sql += " ORDER BY f.importance DESC, f.created_at DESC, f.id DESC LIMIT ?"
        else:
            sql += " ORDER BY f.created_at DESC, f.id DESC LIMIT ?"
        params.append(limit)
        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()
        return self._decorate_outcomes([dict(row) for row in rows])

    def archive_turn(
        self,
        session_id: str,
        user_content: str,
        assistant_content: str,
        *,
        turn_id: str | None = None,
        peer_id: str = "local-user",
        workspace_id: str = "hermes",
        scope_id: str = "",
    ) -> int:
        turn = turn_id or uuid.uuid4().hex
        rows: list[tuple[str, str, str, str, str, str, str, str, str, str]] = []
        now = utc_now()
        for role, content in (
            ("user", user_content),
            ("assistant", assistant_content),
        ):
            text = redact_secrets(normalize_text(content))
            if not text:
                continue
            rows.append(
                (
                    session_id,
                    turn,
                    role,
                    text,
                    content_hash(text),
                    str(peer_id or "local-user"),
                    str(workspace_id or "hermes"),
                    str(scope_id or ""),
                    "turn",
                    now,
                )
            )
        return self._insert_events(rows)

    def archive_events(
        self,
        session_id: str,
        messages: Iterable[dict[str, Any]],
        *,
        turn_id: str | None = None,
        peer_id: str = "local-user",
        workspace_id: str = "hermes",
        scope_id: str = "",
        source: str = "turn",
    ) -> int:
        turn = turn_id or uuid.uuid4().hex
        now = utc_now()
        rows: list[tuple[str, str, str, str, str, str, str, str, str, str]] = []
        for index, message in enumerate(messages or []):
            if not isinstance(message, dict):
                continue
            role = str(message.get("role") or "unknown")[:32]
            if role not in {"user", "assistant"}:
                continue
            text = redact_secrets(normalize_text(_message_text(message.get("content"))))
            if not text:
                continue
            rows.append(
                (
                    session_id,
                    f"{turn}:{index}",
                    role,
                    text,
                    content_hash(text),
                    str(peer_id or "local-user"),
                    str(workspace_id or "hermes"),
                    str(scope_id or ""),
                    str(source or "turn"),
                    now,
                )
            )
        return self._insert_events(rows)

    def _recent_duplicate(
        self,
        session_id: str,
        role: str,
        digest: str,
        peer_id: str,
        workspace_id: str = "hermes",
        scope_id: str = "",
        *,
        window_seconds: int = 60,
    ) -> bool:
        cutoff = (
            datetime.now(timezone.utc) - timedelta(seconds=max(0, window_seconds))
        ).isoformat(timespec="seconds")
        row = self._conn.execute(
            "SELECT id FROM events WHERE session_id = ? AND role = ? "
            "AND content_hash = ? AND peer_id = ? AND workspace_id = ? "
            "AND scope_id = ? AND created_at >= ? ORDER BY id DESC LIMIT 1",
            (session_id, role, digest, peer_id, workspace_id, scope_id, cutoff),
        ).fetchone()
        return row is not None

    def _insert_events(
        self, rows: Iterable[tuple[str, str, str, str, str, str, str, str, str, str]]
    ) -> int:
        inserted = 0
        with self._lock, self._conn:
            for row in rows:
                (
                    session_id,
                    turn_id,
                    role,
                    text,
                    digest,
                    peer_id,
                    workspace_id,
                    scope_id,
                    source,
                    created,
                ) = row
                text = redact_secrets(normalize_text(text))
                if not text:
                    continue
                digest = content_hash(text)
                is_checkpoint = source == "checkpoint" or str(turn_id).startswith(
                    ("state:", "pre-compress")
                )
                # Gateway restarts replay a turn with a fresh turn_id.  Do not
                # archive the same content twice within a short window.
                if not is_checkpoint and self._recent_duplicate(
                    session_id, role, digest, peer_id, workspace_id, scope_id
                ):
                    continue
                if is_checkpoint:
                    # A compression snapshot is a copy of an earlier transcript,
                    # not a new turn.  Skip it if the same content already exists
                    # in this session, even when the snapshot has a new turn_id.
                    cursor = self._conn.execute(
                        """
                        INSERT INTO events (
                            session_id, turn_id, role, content, content_hash, peer_id,
                            workspace_id, scope_id, source, created_at
                        )
                        SELECT ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
                        WHERE NOT EXISTS (
                            SELECT 1 FROM events
                            WHERE session_id = ? AND role = ? AND content_hash = ?
                        )
                        """,
                        (
                            session_id,
                            turn_id,
                            role,
                            text,
                            digest,
                            peer_id,
                            workspace_id,
                            scope_id,
                            source,
                            created,
                            session_id,
                            role,
                            digest,
                        ),
                    )
                else:
                    cursor = self._conn.execute(
                        """
                        INSERT OR IGNORE INTO events (
                            session_id, turn_id, role, content, content_hash, peer_id,
                            workspace_id, scope_id, source, created_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        row,
                    )
                if cursor.rowcount > 0:
                    inserted += 1
                    event_id = int(cursor.lastrowid)
                    self._conn.execute(
                        "UPDATE events SET "
                        "occurred_at = COALESCE(occurred_at, ?), "
                        "learned_at = COALESCE(learned_at, ?) "
                        "WHERE id = ?",
                        (created, utc_now(), event_id),
                    )
                    if source == "turn" and not is_checkpoint:
                        self._index_event_chunks(
                            event_id,
                            session_id,
                            role,
                            text,
                            created,
                        )
        return inserted

    def _index_event_chunks(
        self,
        event_id: int,
        session_id: str,
        role: str,
        content: str,
        created_at: str,
    ) -> int:
        chunks = build_event_chunks(
            {
                "id": event_id,
                "session_id": session_id,
                "role": role,
                "content": content,
                "created_at": created_at,
                "source": "turn",
            }
        )
        if not chunks:
            return 0
        inserted = 0
        for chunk in chunks:
            cursor = self._conn.execute(
                """
                INSERT OR IGNORE INTO event_chunks (
                    event_id, session_id, chunk_index, role, content,
                    created_at, content_hash, occurred_at, learned_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    chunk["event_id"],
                    chunk["session_id"],
                    chunk["chunk_index"],
                    chunk["role"],
                    chunk["content"],
                    chunk["created_at"],
                    chunk["content_hash"],
                    chunk["created_at"],
                    utc_now(),
                ),
            )
            if cursor.rowcount > 0:
                inserted += 1
        return inserted

    def index_session_turns(
        self,
        session_id: str,
        *,
        embedder: Any = None,
        embedding_model: str | None = None,
        limit: int | None = None,
        timeout: float | None = None,
        should_pause: Any = None,
    ) -> dict[str, Any]:
        """Index substantive turns for one session and optionally embed them."""
        sid = str(session_id or "").strip()
        if not sid:
            return {"status": "error", "error": "session_id is required"}
        sql = (
            "SELECT id, session_id, role, content, created_at, source "
            "FROM events WHERE session_id = ? AND source = 'turn' ORDER BY id"
        )
        params: list[Any] = [sid]
        if limit is not None:
            sql += " LIMIT ?"
            params.append(max(1, int(limit)))
        with self._lock:
            rows = self._conn.execute(sql, tuple(params)).fetchall()
        chunks_indexed = 0
        with self._lock, self._conn:
            for row in rows:
                chunks_indexed += self._index_event_chunks(
                    int(row["id"]),
                    str(row["session_id"]),
                    str(row["role"]),
                    str(row["content"]),
                    str(row["created_at"]),
                )
        result = {
            "status": "ok",
            "session_id": sid,
            "events": len(rows),
            "chunks_indexed": chunks_indexed,
            "embedded": 0,
        }
        if embedder is not None:
            embedded = self.backfill_turn_embeddings(
                embedder,
                session_id=sid,
                embedding_model=embedding_model,
                timeout=timeout,
                should_pause=should_pause,
            )
            result["embedded"] = int(embedded.get("embedded", 0))
            result["embedding_status"] = embedded.get("status", "ok")
        return result

    def backfill_turn_embeddings(
        self,
        embedder: Any,
        *,
        session_id: str | None = None,
        embedding_model: str | None = None,
        batch_size: int = 16,
        limit: int = 200,
        timeout: float | None = None,
        should_pause: Any = None,
        vector_format: str = VECTOR_FORMAT_FLOAT32,
    ) -> dict[str, Any]:
        """Embed pending turn chunks without blocking interactive recall."""
        batch_size = max(1, min(128, int(batch_size)))
        limit = max(1, int(limit))
        format_name = normalize_vector_format(vector_format)
        model_name = str(embedding_model or getattr(embedder, "model", "") or "")
        # Model-aware backfill: re-embed rows owned by a previous model instead
        # of only filling NULLs, so a model switch refreshes stale inline chunk
        # vectors rather than silently orphaning them.
        where = "(embedding IS NULL"
        params: list[Any] = []
        if model_name:
            where += " OR COALESCE(embedding_model, '') <> ?"
            params.append(model_name)
        where += ")"
        sql = f"SELECT id, content FROM event_chunks WHERE {where}"
        if session_id:
            sql += " AND session_id = ?"
            params.append(str(session_id))
        sql += " ORDER BY id LIMIT ?"
        params.append(limit)
        with self._lock:
            rows = self._conn.execute(sql, tuple(params)).fetchall()
            stale = 0
            if model_name:
                stale_row = self._conn.execute(
                    "SELECT COUNT(*) AS n FROM event_chunks "
                    "WHERE embedding IS NOT NULL "
                    "AND COALESCE(embedding_model, '') <> ?",
                    (model_name,),
                ).fetchone()
                stale = int(stale_row["n"] or 0) if stale_row is not None else 0
        if not rows:
            return {
                "status": "ok",
                "embedded": 0,
                "pending": 0,
                "stale_vectors": stale,
            }
        embedded = 0
        status = "ok"
        for start in range(0, len(rows), batch_size):
            if callable(should_pause) and should_pause():
                status = "paused"
                break
            batch = rows[start:start + batch_size]
            texts = [str(row["content"]) for row in batch]
            try:
                if timeout is not None:
                    vectors = embedder.embed(texts, timeout=timeout)
                else:
                    vectors = embedder.embed(texts)
            except Exception as exc:
                return {
                    "status": "error",
                    "embedded": embedded,
                    "error": f"{type(exc).__name__}: {exc}",
                }
            with self._lock:
                with self._conn:
                    for row, vector in zip(batch, vectors, strict=False):
                        if not vector:
                            continue
                        self._conn.execute(
                            "UPDATE event_chunks SET embedding = ?, "
                            "embedding_model = ?, embedding_dim = ? WHERE id = ?",
                            (
                                encode_vector(vector, format_name),
                                model_name,
                                len(vector),
                                int(row["id"]),
                            ),
                        )
                        embedded += 1
                self._turn_vector_cache.invalidate()
                self._turn_metadata_cache.invalidate()
        return {
            "status": status,
            "embedded": embedded,
            "pending": len(rows),
            "stale_vectors": stale,
        }

    def search_turn_chunks(
        self,
        query: str,
        *,
        query_vector: Sequence[float] | None = None,
        limit: int = 10,
        session_id: str = "",
        role: str = "",
        peer_id: str = "",
        workspace_id: str = "",
        scope_id: str = "",
        scope_ids: Sequence[str] | None = None,
        all_scopes: bool = False,
        embedding_model: str | None = None,
        min_match_score: float = 0.0,
        min_vector: float = 0.0,
        stats_out: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """Search selective turn chunks with BM25, vectors, and anchor boosts."""
        terms = query_terms(query)
        limit = max(1, min(int(limit), 100))
        candidates: dict[int, dict[str, Any]] = {}
        if terms:
            sql = """
                SELECT c.*, bm25(event_chunks_fts) AS bm25_rank
                FROM event_chunks_fts
                JOIN event_chunks c ON c.id = event_chunks_fts.rowid
                JOIN events e ON e.id = c.event_id
                WHERE event_chunks_fts MATCH ?
              AND NOT EXISTS (
                  SELECT 1 FROM deleted_sessions d
                  WHERE d.session_id = c.session_id
              )
            """
            params: list[Any] = [_fts_query(terms)]
            if session_id:
                sql += " AND c.session_id = ?"
                params.append(str(session_id))
            if role in {"user", "assistant"}:
                sql += " AND c.role = ?"
                params.append(role)
            if peer_id:
                sql += " AND e.peer_id = ?"
                params.append(str(peer_id))
            if workspace_id:
                sql += " AND e.workspace_id = ?"
                params.append(str(workspace_id))
            scope_sql, scope_params = _scope_predicate(
                "e.scope_id",
                scope_id=scope_id,
                scope_ids=scope_ids,
                all_scopes=all_scopes,
            )
            sql += scope_sql
            params.extend(scope_params)
            sql += " ORDER BY bm25_rank ASC LIMIT 100"
            with self._lock:
                rows = self._conn.execute(sql, tuple(params)).fetchall()
            for row in rows:
                candidates[int(row["id"])] = dict(row)
        if query_vector:
            filters = (
                " AND NOT EXISTS ("
                "SELECT 1 FROM deleted_sessions d "
                "WHERE d.session_id = c.session_id)"
            )
            params = []
            if embedding_model:
                filters += " AND c.embedding_model = ?"
                params.append(str(embedding_model))
            if session_id:
                filters += " AND c.session_id = ?"
                params.append(str(session_id))
            if role in {"user", "assistant"}:
                filters += " AND c.role = ?"
                params.append(role)
            if peer_id:
                filters += " AND e.peer_id = ?"
                params.append(str(peer_id))
            if workspace_id:
                filters += " AND e.workspace_id = ?"
                params.append(str(workspace_id))
            scope_sql, scope_params = _scope_predicate(
                "e.scope_id",
                scope_id=scope_id,
                scope_ids=scope_ids,
                all_scopes=all_scopes,
            )
            filters += scope_sql
            params.extend(scope_params)
            query_values = [float(value) for value in query_vector]
            vector_pool = max(40, int(limit) * 4)
            numpy = _resolve_optional_numpy()
            accelerated = False
            candidate_ids: list[int] = []
            if numpy is not None:

                def metadata_loader() -> list[Any] | None:
                    limit = self._turn_metadata_cache.max_rows + 1
                    with self._lock:
                        return self._conn.execute(
                            "SELECT c.id, c.session_id, c.role, c.embedding_model, "
                            "e.peer_id, e.workspace_id, e.scope_id "
                            "FROM event_chunks c "
                            "JOIN events e ON e.id = c.event_id "
                            "WHERE c.embedding IS NOT NULL "
                            "ORDER BY c.id LIMIT ?",
                            (limit,),
                        ).fetchall()

                metadata_snapshot = self._turn_metadata_cache.get_or_build(
                    metadata_loader
                )
                if metadata_snapshot is not None:
                    try:
                        with self._lock:
                            deleted_rows = self._conn.execute(
                                "SELECT session_id FROM deleted_sessions"
                            ).fetchall()
                        deleted_sessions = [
                            str(row["session_id"]) for row in deleted_rows
                        ]
                    except sqlite3.Error:
                        metadata_snapshot = None
                        deleted_sessions = []
                    if metadata_snapshot is not None:
                        candidate_ids = metadata_snapshot.candidate_ids(
                            session_id=session_id,
                            role=role,
                            embedding_model=str(embedding_model or ""),
                            peer_id=peer_id,
                            workspace_id=workspace_id,
                            scope_id=scope_id,
                            scope_ids=scope_ids,
                            all_scopes=all_scopes,
                            deleted_session_ids=deleted_sessions,
                        ).tolist()
                if metadata_snapshot is None:
                    id_sql = (
                        "SELECT c.id FROM event_chunks c "
                        "JOIN events e ON e.id = c.event_id "
                        "WHERE c.embedding IS NOT NULL"
                    ) + filters
                    with self._lock:
                        id_rows = self._conn.execute(
                            id_sql, tuple(params)
                        ).fetchall()
                    candidate_ids = [int(row["id"]) for row in id_rows]
                if not candidate_ids:
                    accelerated = True
                else:
                    vector_key = ("event_chunks", len(query_values))
                    cache_warm = self._turn_vector_cache.has(vector_key)
                    metadata_total = (
                        metadata_snapshot.rows
                        if metadata_snapshot is not None
                        else 0
                    )
                    narrow_cold = bool(
                        metadata_snapshot is not None
                        and not cache_warm
                        and len(candidate_ids) * 4 < max(1, metadata_total)
                    )

                    def chunk_loader() -> tuple[list[str], Any] | None:
                        max_rows = (
                            self._turn_vector_cache.max_rows
                            or EVENT_CHUNK_VECTOR_MAX_ROWS
                        )
                        max_bytes = (
                            self._turn_vector_cache.max_bytes
                            or EVENT_CHUNK_VECTOR_MAX_BYTES
                        )
                        row_budget = min(
                            max_rows,
                            max(
                                1,
                                max_bytes // max(1, len(query_values) * 4),
                            ),
                        )
                        with self._lock:
                            count_row = self._conn.execute(
                                "SELECT COUNT(*) AS n FROM event_chunks "
                                "WHERE embedding IS NOT NULL"
                            ).fetchone()
                            count = (
                                int(count_row["n"] or 0)
                                if count_row is not None
                                else 0
                            )
                            if count > row_budget:
                                raise VectorCacheBudgetExceeded(
                                    "event chunk vector cache needs "
                                    f"{count} rows, budget is {row_budget}"
                                )
                            vector_rows = self._conn.execute(
                                "SELECT id, embedding, embedding_dim "
                                "FROM event_chunks WHERE embedding IS NOT NULL "
                                "LIMIT ?",
                                (row_budget,),
                            ).fetchall()
                        return build_vector_matrix(
                            vector_rows,
                            id_key="id",
                            blob_key="embedding",
                            dim_key="embedding_dim",
                            expected_dim=len(query_values),
                            strict=False,
                        )

                    cached_scores = None
                    existing_ids = {
                        int(fact_id) for fact_id in candidates
                    }
                    existing_candidate_ids: list[int] = []
                    if existing_ids:
                        existing_candidate_ids = [
                            int(owner_id)
                            for owner_id in candidate_ids
                            if int(owner_id) in existing_ids
                        ]
                    if not narrow_cold:
                        cached_scores = self._turn_vector_cache.search(
                            vector_key,
                            chunk_loader,
                            query_values,
                            candidate_ids=candidate_ids,
                            limit=vector_pool,
                        )
                    if cached_scores is not None:
                        accelerated = True
                        if existing_candidate_ids:
                            existing_scores = self._turn_vector_cache.search(
                                vector_key,
                                chunk_loader,
                                query_values,
                                candidate_ids=existing_candidate_ids,
                                limit=len(existing_candidate_ids),
                            )
                            if existing_scores:
                                for owner_id, score in existing_scores.items():
                                    existing = candidates.get(int(owner_id))
                                    if existing is not None and score > 0.0:
                                        existing["_vector_score"] = float(score)
                        if cached_scores:
                            top_ids = [int(owner_id) for owner_id in cached_scores]
                            placeholders = ",".join("?" for _ in top_ids)
                            meta_sql = (
                                "SELECT id, event_id, session_id, chunk_index, role, "
                                "content, created_at, occurred_at, learned_at, "
                                "embedding_model, embedding_dim, content_hash "
                                "FROM event_chunks WHERE id IN ("
                                + placeholders
                                + ")"
                            )
                            with self._lock:
                                meta_rows = self._conn.execute(
                                    meta_sql, tuple(top_ids)
                                ).fetchall()
                            rows_by_id = {
                                int(row["id"]): row for row in meta_rows
                            }
                            for row_id in top_ids:
                                score = cached_scores.get(str(row_id), 0.0)
                                row = rows_by_id.get(row_id)
                                if row is None or score <= 0.0:
                                    continue
                                item = dict(row)
                                existing = candidates.get(row_id)
                                if existing is not None:
                                    existing["_vector_score"] = score
                                else:
                                    item["_vector_score"] = score
                                    candidates[row_id] = item
            if not accelerated:
                if not candidate_ids:
                    id_sql = (
                        "SELECT c.id FROM event_chunks c "
                        "JOIN events e ON e.id = c.event_id "
                        "WHERE c.embedding IS NOT NULL"
                    ) + filters
                    with self._lock:
                        id_rows = self._conn.execute(
                            id_sql, tuple(params)
                        ).fetchall()
                    candidate_ids = [int(row["id"]) for row in id_rows]
                if candidate_ids:
                    batch_size = 512
                    best_rows: list[tuple[float, dict[str, Any]]] = []
                    query_array = (
                        numpy.asarray(query_values, dtype=numpy.float32)
                        if numpy is not None
                        else None
                    )
                    query_norm = (
                        float(numpy.linalg.norm(query_array))
                        if numpy is not None and query_array is not None
                        else 0.0
                    )
                    for start in range(0, len(candidate_ids), batch_size):
                        batch_ids = candidate_ids[start:start + batch_size]
                        placeholders = ",".join("?" for _ in batch_ids)
                        batch_sql = (
                            "SELECT id, event_id, session_id, chunk_index, role, "
                            "content, created_at, occurred_at, learned_at, "
                            "embedding_model, embedding_dim, content_hash, embedding "
                            "FROM event_chunks WHERE id IN ("
                            + placeholders
                            + ")"
                        )
                        with self._lock:
                            rows = self._conn.execute(
                                batch_sql, tuple(batch_ids)
                            ).fetchall()
                        if numpy is not None and query_array is not None:
                            valid_rows: list[Any] = []
                            vectors: list[Any] = []
                            for row in rows:
                                dim = int(row["embedding_dim"] or 0)
                                if dim and dim != len(query_values):
                                    continue
                                try:
                                    if is_container_vector_blob(row["embedding"]):
                                        vector = decode_vector_array(
                                            row["embedding"], len(query_values)
                                        )
                                        if vector is None:
                                            continue
                                    else:
                                        vector = numpy.frombuffer(
                                            row["embedding"], dtype=numpy.float32
                                        )
                                except Exception:
                                    continue
                                if int(vector.size) != len(query_values):
                                    continue
                                valid_rows.append(row)
                                vectors.append(vector)
                            if vectors:
                                matrix = numpy.vstack(vectors)
                                norms = (
                                    numpy.linalg.norm(matrix, axis=1) * query_norm
                                )
                                scores = numpy.zeros(
                                    len(valid_rows), dtype=numpy.float32
                                )
                                nonzero = norms > 0.0
                                if query_norm > 0.0:
                                    scores[nonzero] = (
                                        matrix[nonzero].dot(query_array)
                                        / norms[nonzero]
                                    )
                                for index, row in enumerate(valid_rows):
                                    score = max(0.0, float(scores[index]))
                                    if score <= 0.0:
                                        continue
                                    row_id = int(row["id"])
                                    existing = candidates.get(row_id)
                                    if existing is not None:
                                        existing["_vector_score"] = score
                                    else:
                                        best_rows.append((score, dict(row)))
                        else:
                            for row in rows:
                                item = dict(row)
                                try:
                                    vector = unpack_vector(
                                        item["embedding"],
                                        int(item.get("embedding_dim") or 0)
                                        or None,
                                    )
                                except Exception:
                                    continue
                                score = max(0.0, cosine(query_vector, vector))
                                if score <= 0.0:
                                    continue
                                row_id = int(item["id"])
                                existing = candidates.get(row_id)
                                if existing is not None:
                                    existing["_vector_score"] = score
                                else:
                                    best_rows.append((score, item))
                        if len(best_rows) > vector_pool:
                            best_rows.sort(
                                key=lambda pair: pair[0], reverse=True
                            )
                            best_rows = best_rows[:vector_pool]
                    best_rows.sort(key=lambda pair: pair[0], reverse=True)
                    for score, item in best_rows[:vector_pool]:
                        row_id = int(item["id"])
                        existing = candidates.get(row_id)
                        if existing is not None:
                            existing["_vector_score"] = score
                        else:
                            item["_vector_score"] = score
                            candidates[row_id] = item
        if not candidates:
            if stats_out is not None:
                stats_out.update(
                    {"candidates": 0, "passed": 0, "gate_dropped": 0, "top_score": 0.0}
                )
            return []
        candidate_count = len(candidates)
        max_bm25 = max(
            (
                abs(float(item["bm25_rank"]))
                for item in candidates.values()
                if item.get("bm25_rank") is not None
            ),
            default=0.0,
        )
        anchors = extract_query_anchors(
            query,
            [str(item.get("content") or "") for item in candidates.values()],
        )
        scored: list[dict[str, Any]] = []
        for item in candidates.values():
            bm25_score = 0.0
            if item.get("bm25_rank") is not None and max_bm25 > 0.0:
                bm25_score = min(1.0, abs(float(item["bm25_rank"])) / max_bm25)
            vector_score = float(item.get("_vector_score", 0.0))
            if query_vector and vector_score < float(min_vector):
                continue
            anchor_score = anchor_match_score(str(item.get("content") or ""), anchors)
            if query_vector:
                match_score = (
                    0.55 * vector_score + 0.30 * bm25_score + 0.15 * anchor_score
                )
            else:
                match_score = 0.70 * bm25_score + 0.30 * anchor_score
            if match_score < float(min_match_score):
                continue
            scored.append(
                {
                    "id": int(item["id"]),
                    "event_id": int(item["event_id"]),
                    "session_id": str(item["session_id"]),
                    "chunk_index": int(item["chunk_index"]),
                    "role": str(item["role"]),
                    "content": str(item["content"]),
                    "created_at": str(item["created_at"]),
                    "content_hash": str(item["content_hash"]),
                    "embedding_model": str(item.get("embedding_model") or ""),
                    "embedding_dim": int(item.get("embedding_dim") or 0),
                    "vector_score": round(vector_score, 6),
                    "bm25_score": round(bm25_score, 6),
                    "lexical_anchor_score": round(anchor_score, 6),
                    "match_score": round(match_score, 6),
                }
            )
        scored.sort(key=lambda row: row["match_score"], reverse=True)
        selected = scored[:limit]
        if stats_out is not None:
            stats_out.update(
                {
                    "candidates": candidate_count,
                    "passed": len(scored),
                    "gate_dropped": max(0, candidate_count - len(scored)),
                    "top_score": float(selected[0]["match_score"]) if selected else 0.0,
                }
            )
        return selected
