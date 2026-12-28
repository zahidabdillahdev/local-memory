"""MemoryStore mixin: Jobs, health, metrics, stats, sessions, and admin helpers."""

from __future__ import annotations

try:
    from .store_common import (
        _NEGATIONS,
        CATEGORIES,
        EVOLUTION_LINK_RELATIONS,
        FEEDBACK_SIGNALS,
        FEEDBACK_SOURCES,
        MAX_FACT_CHARS,
        MAX_LIST_LIMIT,
        SCHEMA_VERSION,
        Any,
        Iterable,
        Iterator,
        Mapping,
        Path,
        Sequence,
        _active_fact_sql,
        _clamp,
        _coerce_span_int,
        _embedding_prune_summary,
        _extract_drift_tokens,
        _normalize_derived_from,
        _redact_json_value,
        _scope_predicate,
        bump_embedding_cache_epoch,
        chunk_embedding_coverage,
        datetime,
        derive_keywords,
        embedding_index_coverage,
        enqueue_fact_evolution,
        hashlib,
        json,
        memory_kind_for_category,
        normalize_link_origin,
        normalize_link_relation,
        normalize_memory_kind,
        normalize_outcome_status,
        normalize_provenance_kind,
        normalize_temporal_time,
        normalize_text,
        normalize_trust_tier,
        provenance_kind_for_source,
        query_terms,
        re,
        redact_for_storage,
        redact_secrets,
        sqlite3,
        stat,
        timedelta,
        timezone,
        utc_now,
        uuid,
    )
except ImportError:  # direct import from the plugin directory
    from core.store_common import (
        _NEGATIONS,
        CATEGORIES,
        EVOLUTION_LINK_RELATIONS,
        FEEDBACK_SIGNALS,
        FEEDBACK_SOURCES,
        MAX_FACT_CHARS,
        MAX_LIST_LIMIT,
        SCHEMA_VERSION,
        Any,
        Iterable,
        Iterator,
        Mapping,
        Path,
        Sequence,
        _active_fact_sql,
        _clamp,
        _coerce_span_int,
        _embedding_prune_summary,
        _extract_drift_tokens,
        _normalize_derived_from,
        _redact_json_value,
        _scope_predicate,
        bump_embedding_cache_epoch,
        chunk_embedding_coverage,
        datetime,
        derive_keywords,
        embedding_index_coverage,
        enqueue_fact_evolution,
        hashlib,
        json,
        memory_kind_for_category,
        normalize_link_origin,
        normalize_link_relation,
        normalize_memory_kind,
        normalize_outcome_status,
        normalize_provenance_kind,
        normalize_temporal_time,
        normalize_text,
        normalize_trust_tier,
        provenance_kind_for_source,
        query_terms,
        re,
        redact_for_storage,
        redact_secrets,
        sqlite3,
        stat,
        timedelta,
        timezone,
        utc_now,
        uuid,
    )


class StoreAdminMixin:
    """Jobs, health, metrics, stats, sessions, and admin helpers."""


    def vector_cache_stats(self) -> dict[str, Any]:
        """Return in-memory turn-vector cache counters (diagnostics/tests)."""

        return self._turn_vector_cache.stats()

    def vector_metadata_cache_stats(self) -> dict[str, Any]:
        """Return event-chunk metadata cache counters (diagnostics/tests)."""

        return self._turn_metadata_cache.stats()

    def record_recall_metric(
        self,
        kind: str,
        query: str,
        *,
        latency_ms: float = 0.0,
        embed_ms: float = 0.0,
        facts_ms: float = 0.0,
        sessions_ms: float = 0.0,
        profile_ms: float = 0.0,
        candidates: int = 0,
        passed: int = 0,
        gate_dropped: int = 0,
        top_score: float = 0.0,
        injected: int = 0,
        facts: int = 0,
        sessions: int = 0,
        profile: bool = False,
        mode: str = "",
        cold: bool = False,
        max_rows: int = 500,
    ) -> None:
        """Append one lightweight recall observation and enforce a ring buffer."""

        query_text = str(query or "")
        query_hash = hashlib.sha256(query_text.encode("utf-8")).hexdigest()[:16]
        max_rows = max(1, int(max_rows))
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT INTO recall_metrics
                    (created_at, kind, query_hash, query_chars, latency_ms,
                     embed_ms, facts_ms, sessions_ms, profile_ms,
                     candidates, passed, gate_dropped, top_score, injected,
                     facts, sessions, profile, mode, cold)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    utc_now(),
                    str(kind or "prefetch"),
                    query_hash,
                    len(query_text),
                    float(latency_ms),
                    float(embed_ms),
                    float(facts_ms),
                    float(sessions_ms),
                    float(profile_ms),
                    int(candidates),
                    int(passed),
                    int(gate_dropped),
                    float(top_score),
                    int(injected),
                    int(facts),
                    int(sessions),
                    1 if profile else 0,
                    str(mode or ""),
                    1 if cold else 0,
                ),
            )
            self._conn.execute(
                "DELETE FROM recall_metrics WHERE id <= "
                "(SELECT COALESCE(MAX(id), 0) - ? FROM recall_metrics)",
                (max_rows,),
            )

    def recall_metrics_stats(self, max_rows: int = 500) -> dict[str, Any]:
        max_rows = max(1, int(max_rows))
        with self._lock:
            rows = [
                dict(row)
                for row in self._conn.execute(
                    "SELECT * FROM recall_metrics ORDER BY id DESC LIMIT ?",
                    (max_rows,),
                ).fetchall()
            ]
        if not rows:
            return {
                "count": 0,
                "latency_ms_p50": 0.0,
                "latency_ms_p95": 0.0,
                "avg_candidates": 0.0,
                "avg_passed": 0.0,
                "avg_gate_dropped": 0.0,
                "avg_top_score": 0.0,
                "avg_embed_ms": 0.0,
                "avg_facts_ms": 0.0,
                "avg_sessions_ms": 0.0,
                "avg_profile_ms": 0.0,
                "cold_runs": 0,
                "warm_latency_ms_p50": 0.0,
                "last_at": "",
            }

        def percentile(values: list[float], p: float) -> float:
            if not values:
                return 0.0
            values = sorted(values)
            index = (len(values) - 1) * p / 100.0
            low = int(index)
            high = min(low + 1, len(values) - 1)
            return values[low] + (values[high] - values[low]) * (index - low)

        latencies = [float(row["latency_ms"] or 0.0) for row in rows]
        return {
            "count": len(rows),
            "latency_ms_p50": round(percentile(latencies, 50), 1),
            "latency_ms_p95": round(percentile(latencies, 95), 1),
            "avg_candidates": round(
                sum(float(row["candidates"] or 0) for row in rows) / len(rows), 1
            ),
            "avg_passed": round(
                sum(float(row["passed"] or 0) for row in rows) / len(rows), 1
            ),
            "avg_gate_dropped": round(
                sum(float(row["gate_dropped"] or 0) for row in rows) / len(rows), 1
            ),
            "avg_top_score": round(
                sum(float(row["top_score"] or 0) for row in rows) / len(rows), 3
            ),
            "avg_embed_ms": round(
                sum(float(row["embed_ms"] or 0) for row in rows) / len(rows), 1
            ),
            "avg_facts_ms": round(
                sum(float(row["facts_ms"] or 0) for row in rows) / len(rows), 1
            ),
            "avg_sessions_ms": round(
                sum(float(row["sessions_ms"] or 0) for row in rows) / len(rows), 1
            ),
            "avg_profile_ms": round(
                sum(float(row["profile_ms"] or 0) for row in rows) / len(rows), 1
            ),
            "cold_runs": sum(1 for row in rows if int(row.get("cold") or 0)),
            "warm_latency_ms_p50": round(
                percentile(
                    [
                        float(row["latency_ms"] or 0.0)
                        for row in rows
                        if not int(row.get("cold") or 0)
                    ],
                    50,
                ),
                1,
            ),
            "last_at": str(rows[0].get("created_at") or ""),
        }

    def quality_report(
        self,
        *,
        since: str = "",
        max_rows: int = 500,
        scope_ids: Sequence[str] | None = None,
        all_scopes: bool = True,
        embedding_status: str = "",
    ) -> dict[str, Any]:
        now = utc_now()
        quality_scope_sql, quality_scope_params = _scope_predicate(
            "scope_id", scope_ids=scope_ids, all_scopes=all_scopes
        )
        fact_scope_sql, fact_scope_params = _scope_predicate(
            "f.scope_id", scope_ids=scope_ids, all_scopes=all_scopes
        )
        rows = self.recent_recall_metrics(since=since, limit=max_rows)
        total = len(rows)

        def pct_of(values: list[float], p: float) -> float:
            if not values:
                return 0.0
            ordered = sorted(values)
            index = (len(ordered) - 1) * p / 100.0
            low = int(index)
            high = min(low + 1, len(ordered) - 1)
            return ordered[low] + (ordered[high] - ordered[low]) * (
                index - low
            )

        if total:
            latencies = [float(row.get("latency_ms") or 0.0) for row in rows]
            empty = sum(1 for row in rows if int(row.get("injected") or 0) == 0)
            lexical = sum(1 for row in rows if str(row.get("mode") or "") == "lexical")
            candidates = sum(int(row.get("candidates") or 0) for row in rows)
            dropped = sum(int(row.get("gate_dropped") or 0) for row in rows)
            result = {
                "total_recalls": total,
                "empty_recalls": empty,
                "empty_rate": round(empty / total, 4),
                "gate_drop_rate": round(dropped / max(1, candidates), 4),
                "embedding_fallback_rate": round(lexical / total, 4),
                "latency_ms_p50": round(pct_of(latencies, 50), 1),
                "latency_ms_p95": round(pct_of(latencies, 95), 1),
            }
        else:
            result = {
                "total_recalls": 0,
                "empty_recalls": 0,
                "empty_rate": 0.0,
                "gate_drop_rate": 0.0,
                "embedding_fallback_rate": 0.0,
                "latency_ms_p50": 0.0,
                "latency_ms_p95": 0.0,
            }
        cutoff = str(since or "")
        with self._lock:
            stale_sql = (
                "SELECT COUNT(*) AS n FROM facts f WHERE "
                f"{_active_fact_sql('f')} AND f.superseded_by IS NULL "
                "AND f.recall_count = 0 AND f.importance < 0.35"
            )
            stale_params: list[Any] = [now]
            if cutoff:
                stale_sql += " AND f.created_at < ?"
                stale_params.append(cutoff)
            stale_sql += fact_scope_sql
            stale_params.extend(fact_scope_params)
            stale = int(self._conn.execute(stale_sql, tuple(stale_params)).fetchone()["n"])
            pending_obs_conflicts = int(
                self._conn.execute(
                    "SELECT COUNT(*) AS n FROM observations WHERE status = 'candidate' "
                    "AND conflicts_with IS NOT NULL"
                    + quality_scope_sql,
                    tuple(quality_scope_params),
                ).fetchone()["n"]
            )
            active_fact_rows = self._conn.execute(
                "SELECT f.id, f.text, f.category, f.scope_id FROM facts f WHERE "
                f"{_active_fact_sql('f')} AND f.superseded_by IS NULL"
                + fact_scope_sql,
                (now, *fact_scope_params),
            ).fetchall()
            coexist_rows = self._conn.execute(
                "SELECT fact_id, conflicting_fact_id FROM conflict_resolutions "
                "WHERE resolution = 'coexist' AND fact_id IS NOT NULL "
                "AND conflicting_fact_id IS NOT NULL"
            ).fetchall()
            pending_lessons = int(
                self._conn.execute(
                    "SELECT COUNT(*) AS n FROM session_learnings "
                    "WHERE status = 'candidate'"
                    + quality_scope_sql,
                    tuple(quality_scope_params),
                ).fetchone()["n"]
            )
            signal_rows = self._conn.execute(
                "SELECT feedback.signal AS signal, "
                "COUNT(DISTINCT feedback.fact_id) AS facts "
                "FROM retrieval_feedback feedback JOIN facts f "
                "ON f.id = feedback.fact_id WHERE 1=1"
                + quality_scope_sql.replace("scope_id", "f.scope_id")
                + " GROUP BY feedback.signal",
                tuple(quality_scope_params),
            ).fetchall()
            stale_feedback = int(
                self._conn.execute(
                    "SELECT COUNT(DISTINCT feedback.fact_id) AS n "
                    "FROM retrieval_feedback feedback JOIN facts f "
                    "ON f.id = feedback.fact_id "
                    "WHERE feedback.signal = 'stale' AND "
                    f"{_active_fact_sql('f')} AND f.superseded_by IS NULL"
                    + quality_scope_sql.replace("scope_id", "f.scope_id"),
                    (now, *quality_scope_params),
                ).fetchone()["n"]
            )
        feedback_counts = {
            str(row["signal"] or "").lower(): int(row["facts"])
            for row in signal_rows
        }
        open_fact_conflicts = 0
        open_conflicts_truncated = False
        if len(active_fact_rows) >= 2:
            try:
                from .conflict import audit_fact_conflicts
            except ImportError:  # direct import from the plugin directory
                from core.conflict import audit_fact_conflicts
            facts_for_audit = [dict(row) for row in active_fact_rows]
            total_pairs = len(facts_for_audit) * (len(facts_for_audit) - 1) // 2
            audit = audit_fact_conflicts(
                facts_for_audit,
                max_pairs=max(1, min(total_pairs, 500_000)),
            )
            open_conflicts_truncated = bool(audit.get("truncated"))
            resolved_pairs = {
                frozenset((int(row["fact_id"]), int(row["conflicting_fact_id"])))
                for row in coexist_rows
            }
            for group in audit.get("groups") or []:
                if str(group.get("kind") or "") not in {"conflict", "duplicate"}:
                    continue
                for pair in group.get("pairs") or []:
                    left = int((pair.get("left") or {}).get("id") or 0)
                    right = int((pair.get("right") or {}).get("id") or 0)
                    if (
                        left
                        and right
                        and frozenset((left, right)) in resolved_pairs
                    ):
                        continue
                    open_fact_conflicts += 1
        raw_status = str(embedding_status or "").strip().lower()
        if raw_status == "fts_only":
            current_mode_name, sample_mode = "fts_only", "lexical"
        elif raw_status == "ready":
            current_mode_name, sample_mode = "hybrid", "hybrid"
        elif raw_status in {
            "missing_api_key",
            "missing_dependencies",
            "incomplete_model_cache",
            "dimension_mismatch",
            "endpoint_error",
        }:
            current_mode_name, sample_mode = "lexical_fallback", "lexical"
        else:
            current_mode_name, sample_mode = "unknown", ""
        current_rows = [
            row
            for row in rows
            if sample_mode and str(row.get("mode") or "") == sample_mode
        ]
        current_latencies = [
            float(row.get("latency_ms") or 0.0) for row in current_rows
        ]
        observed_modes: dict[str, int] = {}
        for row in rows:
            mode_name = str(row.get("mode") or "")
            observed_modes[mode_name] = observed_modes.get(mode_name, 0) + 1
        current_mode = {
            "embedding_status": raw_status,
            "mode": current_mode_name,
            "sample_mode": sample_mode,
            "sample_count": len(current_rows),
            "latency_ms_p50": round(pct_of(current_latencies, 50), 1),
            "latency_ms_p95": round(pct_of(current_latencies, 95), 1),
            "cold_samples": sum(
                1 for row in current_rows if int(row.get("cold") or 0) != 0
            ),
            "warm_samples": sum(
                1 for row in current_rows if int(row.get("cold") or 0) == 0
            ),
            "observed_mode_counts": observed_modes,
            "historical_fallback_rate": result["embedding_fallback_rate"],
            "historical_fallback_rate_label": "historical",
            "historical_fallback_rate_note": (
                "historical lexical share across retained recall_metrics "
                "rows in this window; includes earlier modes and is not a "
                "current-mode fallback rate"
            ),
        }
        return {
            **result,
            "current_mode": current_mode,
            "stale_active_facts": stale,
            "open_conflicts": open_fact_conflicts,
            "open_conflicts_truncated": open_conflicts_truncated,
            "pending_observation_conflicts": pending_obs_conflicts,
            "pending_session_learnings": pending_lessons,
            "helpful_count": feedback_counts.get("helpful", 0),
            "harmful_count": feedback_counts.get("harmful", 0),
            "unhelpful_count": feedback_counts.get("unhelpful", 0),
            "flagged_stale_count": stale_feedback,
            "since": cutoff,
            "scope_filter": (
                None if all_scopes and scope_ids is None else list(scope_ids or [])
            ),
        }

    def drift_audit(
        self,
        *,
        plugin_version: str = "",
        schema_version: int | None = None,
    ) -> dict[str, Any]:
        """Read-only scan for version/schema claims in active facts and pending observations."""

        now = utc_now()
        schema_ref = int(
            SCHEMA_VERSION if schema_version is None else schema_version
        )
        with self._lock:
            fact_rows = [
                dict(row)
                for row in self._conn.execute(
                    "SELECT f.id, f.category, f.scope_id, f.source, "
                    "f.created_at, f.text, f.keywords FROM facts f WHERE "
                    f"{_active_fact_sql('f')} AND f.superseded_by IS NULL "
                    "ORDER BY f.id",
                    (now,),
                ).fetchall()
            ]
            observation_rows = [
                dict(row)
                for row in self._conn.execute(
                    "SELECT id, status, type, scope_id, created_at, text "
                    "FROM observations WHERE status IN ('candidate', 'pending') "
                    "ORDER BY id"
                ).fetchall()
            ]

        def build_section(rows: list[dict[str, Any]]) -> dict[str, Any]:
            claims: list[dict[str, Any]] = []
            group_map: dict[str, dict[str, Any]] = {}
            for row in rows:
                text = str(row.get("text") or "")
                keywords = str(row.get("keywords") or "")
                token_source = f"{text}\n{keywords}" if keywords else text
                tokens = _extract_drift_tokens(token_source)
                if not tokens:
                    continue
                row_id = int(row.get("id") or 0)
                category = str(
                    row.get("category") or row.get("type") or ""
                )
                claim = {
                    "id": row_id,
                    "observation_id": row_id if "status" in row else None,
                    "category": category,
                    "type": str(row.get("type") or ""),
                    "status": str(row.get("status") or ""),
                    "scope_id": str(row.get("scope_id") or ""),
                    "source": str(row.get("source") or ""),
                    "created_at": str(row.get("created_at") or ""),
                    "tokens": [token for token, _ in tokens],
                    "claim": text,
                }
                claims.append(claim)
                for token, kind in tokens:
                    item = group_map.setdefault(
                        token,
                        {
                            "token": token,
                            "kind": kind,
                            "count": 0,
                            "ids": [],
                            "categories": set(),
                            "category_counts": {},
                            "claims": [],
                        },
                    )
                    item["count"] += 1
                    item["ids"].append(row_id)
                    item["categories"].add(category)
                    item["category_counts"][category] = (
                        int(item["category_counts"].get(category, 0)) + 1
                    )
                    item["claims"].append(
                        {
                            "id": row_id,
                            "category": category,
                            "type": str(row.get("type") or ""),
                            "status": str(row.get("status") or ""),
                            "claim": text,
                        }
                    )
            groups: list[dict[str, Any]] = []
            for item in group_map.values():
                item["ids"] = sorted(set(item["ids"]))
                item["categories"] = sorted(item["categories"])
                item["claims"].sort(key=lambda entry: entry["id"])
                groups.append(item)
            groups.sort(
                key=lambda entry: (
                    0 if entry["kind"] == "version" else 1,
                    entry["token"],
                )
            )
            claims.sort(key=lambda entry: entry["id"])
            return {
                "scanned": len(rows),
                "matched": len(claims),
                "ids": sorted({entry["id"] for entry in claims}),
                "claims": claims,
                "groups": groups,
                "token_count": len(groups),
            }

        active_section = build_section(fact_rows)
        pending_section = build_section(observation_rows)
        return {
            "read_only": True,
            "applied": False,
            "writes": 0,
            "reference": {
                "plugin_version": str(plugin_version or ""),
                "schema_version": schema_ref,
            },
            "active_facts": active_section,
            "pending_observations": {
                "statuses": ["candidate", "pending"],
                **pending_section,
            },
            "scanned": active_section["scanned"],
            "matched": active_section["matched"],
            "ids": active_section["ids"],
            "claims": active_section["claims"],
            "groups": active_section["groups"],
            "pending_ids": pending_section["ids"],
            "pending_claims": pending_section["claims"],
            "pending_groups": pending_section["groups"],
        }

    def recent_recall_metrics(
        self, *, since: str = "", limit: int = 500
    ) -> list[dict[str, Any]]:
        limit = max(1, int(limit))
        sql = "SELECT * FROM recall_metrics"
        params: list[Any] = []
        if since:
            sql += " WHERE created_at >= ?"
            params.append(str(since))
        sql += " ORDER BY id DESC LIMIT ?"
        params.append(limit)
        with self._lock:
            rows = self._conn.execute(sql, tuple(params)).fetchall()
        return [dict(row) for row in rows]

    def record_feedback(
        self,
        fact_id: int,
        signal: str,
        *,
        query: str = "",
        reason: str = "",
        source: str = "cli",
        peer_id: str = "",
        workspace_id: str = "",
        scope_id: str = "",
        scope_ids: Sequence[str] | None = None,
        all_scopes: bool = False,
    ) -> dict[str, Any]:
        """Persist one operator/agent feedback signal for a fact."""

        signal_text = str(signal or "").strip().lower()
        if signal_text not in FEEDBACK_SIGNALS:
            raise ValueError(
                f"unknown feedback signal {signal!r}; expected one of "
                f"{', '.join(FEEDBACK_SIGNALS)}"
            )
        source_text = str(source or "cli").strip().lower()
        if source_text not in FEEDBACK_SOURCES:
            source_text = "cli"
        now = utc_now()
        clean_query = redact_secrets(str(query or "").strip())[:500]
        clean_reason = redact_secrets(str(reason or "").strip())[:500]
        with self._lock:
            lookup = "SELECT id FROM facts WHERE id = ?"
            lookup_params: list[Any] = [int(fact_id)]
            if peer_id:
                lookup += " AND peer_id = ?"
                lookup_params.append(str(peer_id))
            if workspace_id:
                lookup += " AND workspace_id = ?"
                lookup_params.append(str(workspace_id))
            scope_sql, scope_params = _scope_predicate(
                "scope_id",
                scope_id=scope_id,
                scope_ids=scope_ids,
                all_scopes=all_scopes,
            )
            lookup += scope_sql
            lookup_params.extend(scope_params)
            row = self._conn.execute(lookup, tuple(lookup_params)).fetchone()
            if row is None:
                raise ValueError(f"fact {fact_id} does not exist")
            with self._conn:
                cursor = self._conn.execute(
                    "INSERT INTO retrieval_feedback "
                    "(fact_id, query, signal, reason, source, created_at) "
                    "VALUES (?, ?, ?, ?, ?, ?)",
                    (
                        int(fact_id),
                        clean_query,
                        signal_text,
                        clean_reason,
                        source_text,
                        now,
                    ),
                )
        return {
            "id": int(cursor.lastrowid),
            "fact_id": int(fact_id),
            "query": clean_query,
            "signal": signal_text,
            "reason": clean_reason,
            "source": source_text,
            "created_at": now,
        }

    def feedback_summary(
        self, fact_ids: Iterable[int] | None = None
    ) -> dict[int, dict[str, int]]:
        """Aggregate feedback counts per fact id in one indexed query."""

        ids = sorted({int(value) for value in (fact_ids or []) if int(value) > 0})
        empty = {signal: 0 for signal in FEEDBACK_SIGNALS}
        if not ids:
            return {}
        placeholders = ",".join("?" for _ in ids)
        with self._lock:
            rows = self._conn.execute(
                f"SELECT fact_id, signal, COUNT(*) AS n FROM retrieval_feedback "
                f"WHERE fact_id IN ({placeholders}) GROUP BY fact_id, signal",
                tuple(ids),
            ).fetchall()
        summary: dict[int, dict[str, int]] = {}
        for row in rows:
            fact_id = int(row["fact_id"])
            bucket = summary.setdefault(fact_id, dict(empty))
            signal = str(row["signal"] or "").lower()
            if signal in bucket:
                bucket[signal] = int(row["n"])
        for bucket in summary.values():
            bucket["total"] = sum(bucket[signal] for signal in FEEDBACK_SIGNALS)
            bucket["net"] = (
                bucket["helpful"]
                - bucket["unhelpful"]
                - 2 * bucket["harmful"]
                - bucket["stale"]
            )
        return summary

    def feedback_for_fact(
        self, fact_id: int, *, limit: int = 50
    ) -> list[dict[str, Any]]:
        """Return the newest feedback rows for one fact."""

        limit = max(1, min(int(limit), 200))
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM retrieval_feedback WHERE fact_id = ? "
                "ORDER BY id DESC LIMIT ?",
                (int(fact_id), limit),
            ).fetchall()
        return [dict(row) for row in rows]

    def feedback_stats(self) -> dict[str, Any]:
        """Return quality-facing aggregate feedback counts.

        ``helpful_count``/``harmful_count``/``flagged_stale_count`` count
        distinct facts carrying that signal; ``total_signals`` counts rows.
        """

        with self._lock:
            signal_rows = self._conn.execute(
                "SELECT signal, COUNT(*) AS n, COUNT(DISTINCT fact_id) AS facts "
                "FROM retrieval_feedback GROUP BY signal"
            ).fetchall()
            source_rows = self._conn.execute(
                "SELECT source, COUNT(*) AS n FROM retrieval_feedback "
                "GROUP BY source"
            ).fetchall()
            stale_active = int(
                self._conn.execute(
                    "SELECT COUNT(DISTINCT feedback.fact_id) AS n "
                    "FROM retrieval_feedback feedback JOIN facts f "
                    "ON f.id = feedback.fact_id "
                    "WHERE feedback.signal = 'stale' AND f.valid_to IS NULL"
                ).fetchone()["n"]
            )
        signals = {signal: 0 for signal in FEEDBACK_SIGNALS}
        fact_counts = {signal: 0 for signal in FEEDBACK_SIGNALS}
        total = 0
        for row in signal_rows:
            signal = str(row["signal"] or "").lower()
            if signal in signals:
                signals[signal] = int(row["n"])
                fact_counts[signal] = int(row["facts"])
                total += int(row["n"])
        return {
            "total_signals": total,
            "helpful_count": fact_counts["helpful"],
            "unhelpful_count": fact_counts["unhelpful"],
            "harmful_count": fact_counts["harmful"],
            "flagged_stale_count": stale_active,
            "signal_counts": signals,
            "sources": {
                str(row["source"] or "cli"): int(row["n"]) for row in source_rows
            },
        }

    def stats(self) -> dict[str, Any]:
        with self._lock:
            total = self._conn.execute("SELECT COUNT(*) AS n FROM facts").fetchone()["n"]
            stat_now = utc_now()
            active = self._conn.execute(
                "SELECT COUNT(*) AS n FROM facts f WHERE "
                f"{_active_fact_sql('f')}",
                (stat_now,),
            ).fetchone()["n"]
            retired = int(total) - int(active)
            builtin_mirrors = self._conn.execute(
                "SELECT COUNT(*) AS n FROM facts f WHERE "
                f"{_active_fact_sql('f')} "
                "AND f.source = 'builtin-import'",
                (stat_now,),
            ).fetchone()["n"]
            dynamic = int(active) - int(builtin_mirrors)
            events = self._conn.execute(
                "SELECT COUNT(*) AS n FROM events "
                "WHERE NOT EXISTS ("
                "SELECT 1 FROM deleted_sessions d "
                "WHERE d.session_id = events.session_id)"
            ).fetchone()["n"]
            embeddings = self._conn.execute(
                "SELECT COUNT(*) AS n FROM embeddings"
            ).fetchone()["n"]
            jobs_queued = self._conn.execute(
                "SELECT COUNT(*) AS n FROM jobs WHERE status = 'queued'"
            ).fetchone()["n"]
            observations_candidate = self._conn.execute(
                "SELECT COUNT(*) AS n FROM observations WHERE status = 'candidate'"
            ).fetchone()["n"]
            observations_conflicts = self._conn.execute(
                "SELECT COUNT(*) AS n FROM observations "
                "WHERE status = 'candidate' AND conflicts_with IS NOT NULL"
            ).fetchone()["n"]
            superseded_facts = self._conn.execute(
                "SELECT COUNT(*) AS n FROM facts "
                "WHERE valid_to IS NOT NULL AND superseded_by IS NOT NULL"
            ).fetchone()["n"]
            consolidation_runs = self._conn.execute(
                "SELECT COUNT(*) AS n FROM consolidation_runs"
            ).fetchone()["n"]
            representations = self._conn.execute(
                "SELECT COUNT(*) AS n FROM representations"
            ).fetchone()["n"]
            recall_metrics = self._conn.execute(
                "SELECT COUNT(*) AS n FROM recall_metrics"
            ).fetchone()["n"]
            fact_links = self._conn.execute(
                "SELECT COUNT(*) AS n FROM fact_links WHERE valid_to IS NULL"
            ).fetchone()["n"]
            fact_outcomes = self._conn.execute(
                "SELECT COUNT(*) AS n FROM fact_outcomes"
            ).fetchone()["n"]
            dream_runs = self._conn.execute(
                "SELECT COUNT(*) AS n FROM dream_runs"
            ).fetchone()["n"]
            categories = [
                dict(row)
                for row in self._conn.execute(
                    "SELECT f.category AS category, COUNT(*) AS count "
                    "FROM facts f WHERE "
                    f"{_active_fact_sql('f')} "
                    "GROUP BY f.category ORDER BY count DESC",
                    (stat_now,),
                ).fetchall()
            ]
            oldest = self._conn.execute(
                "SELECT MIN(f.created_at) AS value FROM facts f WHERE "
                f"{_active_fact_sql('f')}",
                (stat_now,),
            ).fetchone()["value"]
            newest = self._conn.execute(
                "SELECT MAX(f.created_at) AS value FROM facts f WHERE "
                f"{_active_fact_sql('f')}",
                (stat_now,),
            ).fetchone()["value"]

        size_bytes = 0
        for suffix in ("", "-wal", "-shm"):
            candidate = Path(str(self.db_path) + suffix)
            if candidate.exists():
                size_bytes += candidate.stat().st_size

        return {
            "db_path": str(self.db_path),
            "db_bytes": size_bytes,
            "facts_total": int(total),
            "facts_active": int(active),
            "facts_retired": retired,
            "facts_trashed": retired,
            "facts_builtin_mirrors": int(builtin_mirrors),
            "facts_dynamic": dynamic,
            "events": int(events),
            "embeddings": int(embeddings),
            "jobs_queued": int(jobs_queued),
            "observations_candidate": int(observations_candidate),
            "observations_conflicts": int(observations_conflicts),
            "facts_superseded": int(superseded_facts),
            "consolidation_runs": int(consolidation_runs),
            "fact_links": int(fact_links),
            "fact_outcomes": int(fact_outcomes),
            "dream_runs": int(dream_runs),
            "dream_cursor_fact_id": self.dream_cursor(),
            "representations": int(representations),
            "recall_metrics": int(recall_metrics),
            "categories": categories,
            "oldest_active": oldest,
            "newest_active": newest,
            "evolution": self.evolution_health(),
        }

    def _fts_identity_counts(self) -> tuple[int, int]:
        """Return (missing facts in FTS, orphan FTS rows).

        Uses the FTS5 docsize shadow table so a count-preserving index swap is
        still detected. Caller may hold ``self._lock``; the RLock makes nested
        use safe.
        """

        if not self._table_exists("facts_fts_docsize"):
            return (0, 0)
        with self._lock:
            missing = int(
                self._conn.execute(
                    "SELECT COUNT(*) AS n FROM facts f "
                    "LEFT JOIN facts_fts_docsize d ON d.id = f.id "
                    "WHERE d.id IS NULL"
                ).fetchone()["n"]
            )
            orphan = int(
                self._conn.execute(
                    "SELECT COUNT(*) AS n FROM facts_fts_docsize d "
                    "LEFT JOIN facts f ON f.id = d.id "
                    "WHERE f.id IS NULL"
                ).fetchone()["n"]
            )
        return (missing, orphan)

    def database_overview(
        self,
        *,
        embedding_model: str = "",
        embedding_provider: str = "",
    ) -> dict[str, Any]:
        """Read-only storage, memory, and retrieval overview for operators."""

        db_path = self.db_path
        file_paths = {
            "db": Path(str(db_path)),
            "wal": Path(str(db_path) + "-wal"),
            "shm": Path(str(db_path) + "-shm"),
        }

        def file_size(path: Path) -> int:
            try:
                return int(path.stat().st_size)
            except OSError:
                return 0

        def file_mode(path: Path) -> str:
            try:
                return f"{stat.S_IMODE(path.stat().st_mode):04o}"
            except OSError:
                return ""

        sizes = {name: file_size(path) for name, path in file_paths.items()}
        modes = {name: file_mode(path) for name, path in file_paths.items()}
        existing_modes = [mode for name, mode in modes.items() if name == "db" or sizes[name]]
        permissions_secure = bool(
            sizes["db"] and all(mode == "0600" for mode in existing_modes)
        )
        with self._lock:
            now = utc_now()
            journal_row = self._conn.execute("PRAGMA journal_mode").fetchone()
            journal_mode = str(journal_row[0] if journal_row else "").lower()
            schema_version = int(
                self._conn.execute("PRAGMA user_version").fetchone()[0] or 0
            )
            facts_total = int(
                self._conn.execute("SELECT COUNT(*) AS n FROM facts").fetchone()["n"]
            )
            facts_active = int(
                self._conn.execute(
                    "SELECT COUNT(*) AS n FROM facts f WHERE "
                    f"{_active_fact_sql('f')}",
                    (now,),
                ).fetchone()["n"]
            )
            facts_deprecated = max(0, facts_total - facts_active)
            entities = 0
            if self._table_exists("session_entities"):
                entities = int(
                    self._conn.execute(
                        "SELECT COUNT(DISTINCT entity) AS n FROM session_entities"
                    ).fetchone()["n"]
                )
            graph_edges = 0
            if self._table_exists("fact_links"):
                graph_edges = int(
                    self._conn.execute(
                        "SELECT COUNT(*) AS n FROM fact_links "
                        "WHERE valid_to IS NULL"
                    ).fetchone()["n"]
                )
            events = int(
                self._conn.execute("SELECT COUNT(*) AS n FROM events").fetchone()["n"]
            )
            summaries = 0
            if self._table_exists("session_summaries"):
                summaries = int(
                    self._conn.execute(
                        "SELECT COUNT(*) AS n FROM session_summaries"
                    ).fetchone()["n"]
                )
            embeddings = int(
                self._conn.execute("SELECT COUNT(*) AS n FROM embeddings").fetchone()["n"]
            )
            feedback_rows = self._conn.execute(
                "SELECT signal, COUNT(*) AS n FROM retrieval_feedback GROUP BY signal"
            ).fetchall()
            feedback = {"helpful": 0, "harmful": 0, "stale": 0}
            for row in feedback_rows:
                signal = str(row["signal"] or "").lower()
                if signal in feedback:
                    feedback[signal] = int(row["n"])
            recalled_rows = self._conn.execute(
                "SELECT f.id, f.text, f.category, f.scope_id, f.recall_count "
                "FROM facts f WHERE "
                f"{_active_fact_sql('f')} AND f.recall_count > 0 "
                "ORDER BY f.recall_count DESC, f.id DESC LIMIT 5",
                (now,),
            ).fetchall()
            orphaned_embeddings = int(
                self._conn.execute(
                    "SELECT COUNT(*) AS n FROM embeddings "
                    "WHERE owner_type = 'fact' AND CAST(owner_id AS INTEGER) "
                    "NOT IN (SELECT id FROM facts)"
                ).fetchone()["n"]
            )
            dangling_links = int(
                self._conn.execute(
                    "SELECT COUNT(*) AS n FROM fact_links l "
                    "WHERE l.valid_to IS NULL AND ("
                    "NOT EXISTS (SELECT 1 FROM facts f WHERE f.id = "
                    "l.source_fact_id AND "
                    f"{_active_fact_sql('f')}) OR "
                    "NOT EXISTS (SELECT 1 FROM facts f WHERE f.id = "
                    "l.target_fact_id AND "
                    f"{_active_fact_sql('f')}))",
                    (now, now),
                ).fetchone()["n"]
            )
            duplicate_active_facts = int(
                self._conn.execute(
                    "SELECT COALESCE(SUM(cnt - 1), 0) AS n FROM ("
                    "SELECT COUNT(*) AS cnt FROM facts f WHERE "
                    f"{_active_fact_sql('f')} "
                    "GROUP BY f.workspace_id, f.peer_id, f.scope_id, "
                    "lower(trim(f.text)) HAVING COUNT(*) > 1)",
                    (now,),
                ).fetchone()["n"]
            )
            facts_rows = int(
                self._conn.execute("SELECT COUNT(*) AS n FROM facts").fetchone()["n"]
            )
            provenance = self.dangling_provenance_preview()
            fts_missing_rows, fts_orphan_rows = self._fts_identity_counts()
            # External-content FTS5 tables derive COUNT(*) from the source
            # table, so compare the actual indexed-document shadow table when
            # present; fall back to the virtual table for older SQLite builds.
            if self._table_exists("facts_fts_docsize"):
                fts_rows = int(
                    self._conn.execute(
                        "SELECT COUNT(*) AS n FROM facts_fts_docsize"
                    ).fetchone()["n"]
                )
                fts_row_mismatch = fts_missing_rows + fts_orphan_rows
            else:
                fts_rows = int(
                    self._conn.execute(
                        "SELECT COUNT(*) AS n FROM facts_fts"
                    ).fetchone()["n"]
                )
                fts_row_mismatch = abs(facts_rows - fts_rows)
        recalled = [
            {
                "id": int(row["id"]),
                "text": redact_secrets(str(row["text"] or ""))[:160],
                "category": str(row["category"] or ""),
                "scope_id": str(row["scope_id"] or ""),
                "recall_count": int(row["recall_count"] or 0),
            }
            for row in recalled_rows
        ]
        coverage_detail = embedding_index_coverage(
            self._conn,
            embedding_model,
            provider=embedding_provider,
            now=now,
        )
        coverage = float(coverage_detail["coverage"])
        evolution = self.evolution_health()
        return {
            "db": {
                "path": str(db_path),
                "size_bytes": sizes["db"],
                "wal_bytes": sizes["wal"],
                "shm_bytes": sizes["shm"],
                "total_bytes": sum(sizes.values()),
                "journal_mode": journal_mode,
                "modes": modes,
                "permissions_secure": permissions_secure,
                "schema_version": schema_version,
            },
            "memory": {
                "facts_total": facts_total,
                "facts_active": facts_active,
                "facts_deprecated": facts_deprecated,
                "entities": entities,
                "graph_edges": graph_edges,
                "events": events,
                "session_summaries": summaries,
            },
            "retrieval": {
                "embeddings": embeddings,
                "embedding_coverage": round(coverage, 4),
                "coverage_status": coverage_detail.get("coverage_status", ""),
                "embedding_coverage_detail": coverage_detail,
                "chunk_embedding_coverage": chunk_embedding_coverage(
                    self._conn, embedding_model
                ),
                "embeddings_by_model": coverage_detail.get("models", []),
                "inactive_vectors": coverage_detail.get("inactive_vectors", 0),
                "stale_embedding_vectors": coverage_detail.get("stale_vectors", 0),
                "active_embedding_model": embedding_model,
                "feedback": {**feedback, "total": sum(feedback.values())},
                "top_recalled": recalled,
            },
            "health": {
                "orphaned_embeddings": orphaned_embeddings,
                "dangling_links": dangling_links,
                "duplicate_active_facts": duplicate_active_facts,
                "fts_row_mismatch": fts_row_mismatch,
                "fts_missing_rows": fts_missing_rows,
                "fts_orphan_rows": fts_orphan_rows,
                "dangling_source_events": provenance["facts_source_events"],
                "dangling_observation_facts": provenance[
                    "observations_resolved_facts"
                ],
                "dangling_observation_events": provenance["observations_events"],
                "facts_rows": facts_rows,
                "fts_rows": fts_rows,
                "healthy": all(
                    count == 0
                    for count in (
                        orphaned_embeddings,
                        dangling_links,
                        duplicate_active_facts,
                        fts_row_mismatch,
                        provenance["facts_source_events"],
                        provenance["observations_resolved_facts"],
                        provenance["observations_events"],
                    )
                ),
            },
            "evolution": evolution,
        }

    def wal_checkpoint(self, mode: str = "PASSIVE") -> dict[str, Any]:
        """Best-effort WAL checkpoint for maintenance jobs and diagnostics."""

        normalized = str(mode or "PASSIVE").strip().upper()
        if normalized not in {"PASSIVE", "FULL", "RESTART", "TRUNCATE"}:
            normalized = "PASSIVE"
        with self._lock:
            row = self._conn.execute(
                f"PRAGMA wal_checkpoint({normalized})"
            ).fetchone()
        if row is None:
            return {"mode": normalized, "busy": 0, "log": 0, "checkpointed": 0}
        return {
            "mode": normalized,
            "busy": int(row[0] or 0),
            "log": int(row[1] or 0),
            "checkpointed": int(row[2] or 0),
        }

    def compact_database(
        self,
        *,
        dry_run: bool = False,
        vacuum: bool = False,
        embedding_model: str = "",
        prune_stale_embeddings: bool = False,
    ) -> dict[str, Any]:
        """Safely remove orphaned embeddings and compact SQLite storage."""

        db_path = self.db_path

        def total_bytes() -> int:
            size = 0
            for suffix in ("", "-wal", "-shm"):
                try:
                    size += int(Path(str(db_path) + suffix).stat().st_size)
                except OSError:
                    pass
            return size

        def wal_bytes() -> int:
            try:
                return int(Path(str(db_path) + "-wal").stat().st_size)
            except OSError:
                return 0

        before = total_bytes()
        wal_before = wal_bytes()
        errors: list[str] = []
        warnings: list[str] = []
        orphan_sql = (
            "SELECT COUNT(*) AS n FROM embeddings "
            "WHERE owner_type = 'fact' AND CAST(owner_id AS INTEGER) NOT IN "
            "(SELECT id FROM facts)"
        )
        report: dict[str, Any] = {
            "ok": True,
            "dry_run": bool(dry_run),
            "before_bytes": before,
            "after_bytes": before,
            "saved_bytes": 0,
            "wal_bytes_before": wal_before,
            "wal_bytes_after": wal_before,
            "wal_bytes": wal_before,
            "wal_truncated": False,
            "wal_checkpoint": {},
            "orphaned_embeddings_removed": 0,
            "stale_embedding_vectors": 0,
            "stale_embedding_vectors_removed": 0,
            "stale_embedding_vectors_would_remove": 0,
            "stale_embedding_prune_requested": bool(prune_stale_embeddings),
            "stale_embedding_prune_eligible": False,
            "stale_embedding_prune_reason": "",
            "active_embedding_model": str(embedding_model or ""),
            "coverage_status": "",
            "embedding_coverage": 0.0,
            "embedding_coverage_complete": False,
            "embedding_models": [],
            "inactive_embedding_vectors": 0,
            "fts_optimized": 0,
            "fts_rebuild_recommended": False,
            "vacuumed": False,
            "errors": errors,
            "warnings": warnings,
        }
        orphan_count = 0
        try:
            with self._lock:
                orphan_count = int(self._conn.execute(orphan_sql).fetchone()["n"])
                report["orphaned_embeddings"] = orphan_count
                missing, orphan = self._fts_identity_counts()
                report["fts_rebuild_recommended"] = bool(missing or orphan)
                coverage = embedding_index_coverage(
                    self._conn,
                    embedding_model,
                    now=utc_now(),
                )
                prune = _embedding_prune_summary(coverage, embedding_model)
                report.update(prune)
                report["stale_embedding_vectors_would_remove"] = (
                    int(prune["stale_embedding_vectors"])
                    if prune_stale_embeddings
                    and prune["stale_embedding_prune_eligible"]
                    else 0
                )
                if dry_run:
                    return report
                try:
                    with self._conn:
                        cursor = self._conn.execute(
                            "DELETE FROM embeddings WHERE owner_type = 'fact' "
                            "AND CAST(owner_id AS INTEGER) NOT IN "
                            "(SELECT id FROM facts)"
                        )
                        if cursor.rowcount:
                            bump_embedding_cache_epoch(self._conn)
                    report["orphaned_embeddings_removed"] = max(
                        0, int(cursor.rowcount or 0)
                    )
                except sqlite3.Error as exc:
                    errors.append(f"orphan cleanup failed: {exc}")
                if prune_stale_embeddings:
                    if prune["stale_embedding_prune_eligible"]:
                        try:
                            with self._conn:
                                cursor = self._conn.execute(
                                    "DELETE FROM embeddings "
                                    "WHERE COALESCE(model, '') <> ?",
                                    (str(embedding_model),),
                                )
                                if cursor.rowcount:
                                    bump_embedding_cache_epoch(self._conn)
                            report["stale_embedding_vectors_removed"] = max(
                                0, int(cursor.rowcount or 0)
                            )
                        except sqlite3.Error as exc:
                            errors.append(f"stale embedding prune failed: {exc}")
                    else:
                        warnings.append(
                            "stale embedding prune skipped: "
                            + str(prune["stale_embedding_prune_reason"])
                        )
                for fts in (
                    "facts_fts",
                    "events_fts",
                    "session_summaries_fts",
                    "event_chunks_fts",
                ):
                    if not self._table_exists(fts):
                        continue
                    try:
                        self._conn.execute(
                            f"INSERT INTO {fts}({fts}) VALUES ('optimize')"
                        )
                        report["fts_optimized"] = int(report["fts_optimized"]) + 1
                    except sqlite3.Error as exc:
                        errors.append(f"{fts} optimize failed: {exc}")
                self._conn.commit()

                def checkpoint(mode: str) -> dict[str, Any]:
                    row = self._conn.execute(
                        f"PRAGMA wal_checkpoint({mode})"
                    ).fetchone()
                    if row is None:
                        return {"mode": mode, "busy": 0, "log": 0, "checkpointed": 0}
                    return {
                        "mode": mode,
                        "busy": int(row[0] or 0),
                        "log": int(row[1] or 0),
                        "checkpointed": int(row[2] or 0),
                    }

                wal_blocked = False
                try:
                    report["wal_checkpoint"] = checkpoint("PASSIVE")
                except sqlite3.Error as exc:
                    errors.append(f"wal checkpoint failed: {exc}")
                try:
                    self._conn.execute("PRAGMA optimize").fetchall()
                except sqlite3.Error as exc:
                    errors.append(f"pragma optimize failed: {exc}")
                if vacuum:
                    # A truncating checkpoint is best-effort: readers can make
                    # it busy. Fall back to PASSIVE and never fail the command.
                    try:
                        truncate_result = checkpoint("TRUNCATE")
                        report["wal_checkpoint"] = truncate_result
                        wal_blocked = bool(truncate_result.get("busy"))
                        if wal_blocked:
                            warnings.append(
                                "wal truncate checkpoint was blocked by a reader; "
                                "fell back to PASSIVE"
                            )
                            report["wal_checkpoint"] = checkpoint("PASSIVE")
                    except sqlite3.Error as exc:
                        wal_blocked = True
                        warnings.append(
                            f"wal truncate checkpoint failed ({exc}); "
                            "fell back to PASSIVE"
                        )
                        try:
                            report["wal_checkpoint"] = checkpoint("PASSIVE")
                        except sqlite3.Error as fallback_exc:
                            errors.append(
                                f"wal checkpoint fallback failed: {fallback_exc}"
                            )
                    try:
                        self._conn.execute("VACUUM")
                        report["vacuumed"] = True
                    except sqlite3.Error as exc:
                        errors.append(f"vacuum failed: {exc}")
                    # VACUUM can write new WAL pages; truncate again so the
                    # final reported size reflects the post-vacuum state.
                    try:
                        final_result = checkpoint("TRUNCATE")
                        report["wal_checkpoint"] = final_result
                        if bool(final_result.get("busy")):
                            wal_blocked = True
                            warnings.append(
                                "post-vacuum wal truncate was blocked by a reader; "
                                "fell back to PASSIVE"
                            )
                            report["wal_checkpoint"] = checkpoint("PASSIVE")
                        else:
                            wal_blocked = False
                    except sqlite3.Error as exc:
                        wal_blocked = True
                        warnings.append(
                            f"post-vacuum wal truncate failed ({exc}); "
                            "fell back to PASSIVE"
                        )
                        try:
                            report["wal_checkpoint"] = checkpoint("PASSIVE")
                        except sqlite3.Error as fallback_exc:
                            errors.append(
                                f"post-vacuum wal checkpoint fallback failed: "
                                f"{fallback_exc}"
                            )
                report["wal_blocked"] = wal_blocked
        except sqlite3.Error as exc:
            errors.append(f"database unavailable: {exc}")
        after = total_bytes()
        wal_after = wal_bytes()
        report["after_bytes"] = after
        report["saved_bytes"] = max(0, before - after)
        report["wal_bytes_before"] = wal_before
        report["wal_bytes_after"] = wal_after
        report["wal_bytes"] = wal_after
        report["wal_truncated"] = bool(vacuum and wal_after == 0 and not report.get("wal_blocked"))
        report["ok"] = not errors and not report.get("wal_blocked", False)
        return report

    def scope_stats(
        self, *, peer_id: str = "", workspace_id: str = ""
    ) -> list[dict[str, Any]]:
        """Aggregate per-scope fact, session, and pending counts.

        Read-only and deterministic: the operator/TUI use this to see which
        ``agent:``/``task:``/project scopes exist without inspecting rows.
        """

        totals: dict[str, dict[str, Any]] = {}

        def bucket(scope: str) -> dict[str, Any]:
            scope = str(scope or "")
            return totals.setdefault(
                scope,
                {
                    "scope_id": scope,
                    "facts_total": 0,
                    "facts_active": 0,
                    "events": 0,
                    "sessions": 0,
                    "pending_observations": 0,
                    "pending_learnings": 0,
                    "last_activity": "",
                },
            )

        def count_rows(sql: str, key: str, *, include_last: bool = False,
                       params: tuple[Any, ...] = ()) -> None:
            try:
                rows = self._conn.execute(sql, params).fetchall()
            except sqlite3.OperationalError:
                return
            for row in rows:
                item = bucket(str(row["scope_id"] or ""))
                item[key] = int(row["n"])
                if include_last:
                    stamp = str(row["last"] or "")
                    if stamp > str(item["last_activity"] or ""):
                        item["last_activity"] = stamp

        with self._lock:
            now = utc_now()
            where: list[str] = []
            params: list[Any] = []
            owner_clauses: list[str] = []
            owner_params: list[Any] = []
            if peer_id:
                where.append("f.peer_id = ?")
                params.append(str(peer_id))
                owner_clauses.append("peer_id = ?")
                owner_params.append(str(peer_id))
            if workspace_id:
                where.append("f.workspace_id = ?")
                params.append(str(workspace_id))
                owner_clauses.append("workspace_id = ?")
                owner_params.append(str(workspace_id))

            def owner_sql(*extra: str) -> str:
                clauses = [*owner_clauses, *extra]
                return " WHERE " + " AND ".join(clauses) if clauses else ""

            facts_sql = (
                "SELECT f.scope_id AS scope_id, COUNT(*) AS total, "
                "SUM(CASE WHEN "
                f"{_active_fact_sql('f')} THEN 1 ELSE 0 END) AS active, "
                "MAX(f.created_at) AS last FROM facts f"
            )
            if where:
                facts_sql += " WHERE " + " AND ".join(where)
            facts_sql += " GROUP BY f.scope_id"
            self._fill_scope_facts(
                facts_sql, (now, *params), bucket
            )
            for sql, key, include_last in (
                (
                    "SELECT scope_id, COUNT(*) AS n, MAX(created_at) AS last "
                    f"FROM events{owner_sql()} GROUP BY scope_id",
                    "events",
                    True,
                ),
                (
                    "SELECT scope_id, COUNT(*) AS n "
                    "FROM observations"
                    f"{owner_sql('status = ?')} GROUP BY scope_id",
                    "pending_observations",
                    False,
                ),
                (
                    "SELECT scope_id, COUNT(*) AS n "
                    "FROM session_learnings"
                    f"{owner_sql('status = ?')} GROUP BY scope_id",
                    "pending_learnings",
                    False,
                ),
                (
                    "SELECT scope_id, COUNT(*) AS n "
                    f"FROM session_summaries{owner_sql()} GROUP BY scope_id",
                    "sessions",
                    False,
                ),
            ):
                count_params = tuple(
                    owner_params
                    + (["candidate"] if key in {"pending_observations", "pending_learnings"} else [])
                )
                count_rows(
                    sql,
                    key,
                    include_last=include_last,
                    params=count_params,
                )
        bucket("")
        ordered = sorted(
            totals.values(),
            key=lambda item: (item["scope_id"] != "", str(item["scope_id"]).lower()),
        )
        return ordered

    def _fill_scope_facts(
        self,
        sql: str,
        params: tuple[Any, ...],
        bucket: Any,
    ) -> None:
        try:
            rows = self._conn.execute(sql, params).fetchall()
        except sqlite3.OperationalError:
            return
        for row in rows:
            item = bucket(str(row["scope_id"] or ""))
            item["facts_total"] = int(row["total"] or 0)
            item["facts_active"] = int(row["active"] or 0)
            stamp = str(row["last"] or "")
            if stamp > str(item["last_activity"] or ""):
                item["last_activity"] = stamp

    def promote_fact_scope(
        self,
        fact_id: int,
        target_scope: str,
        *,
        source: str = "operator",
        reason: str = "",
    ) -> dict[str, Any]:
        """Move one fact to another scope while preserving audit provenance."""

        now = utc_now()
        target = str(target_scope or "").strip()
        actor = redact_secrets(str(source or "operator"))[:120]
        note = redact_secrets(str(reason or ""))[:500]
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                row = self._conn.execute(
                    "SELECT id, text, peer_id, workspace_id, scope_id "
                    "FROM facts WHERE id = ?",
                    (int(fact_id),),
                ).fetchone()
                if row is None:
                    raise ValueError(f"fact {fact_id} does not exist")
                old_scope = str(row["scope_id"] or "")
                if old_scope == target:
                    self._conn.rollback()
                    return {
                        "status": "unchanged",
                        "fact_id": int(fact_id),
                        "scope_id": old_scope,
                    }
                duplicate = self._conn.execute(
                    "SELECT id FROM facts WHERE text = ? AND valid_to IS NULL "
                    "AND peer_id = ? AND workspace_id = ? AND scope_id = ? "
                    "ORDER BY id DESC LIMIT 1",
                    (
                        str(row["text"] or ""),
                        str(row["peer_id"] or "local-user"),
                        str(row["workspace_id"] or "hermes"),
                        target,
                    ),
                ).fetchone()
                if duplicate is not None:
                    existing_id = int(duplicate["id"])
                    self._conn.rollback()
                    return {
                        "status": "duplicate",
                        "fact_id": int(fact_id),
                        "existing_fact_id": existing_id,
                        "scope_id": old_scope,
                        "target_scope": target,
                    }
                self._conn.execute(
                    "UPDATE facts SET scope_id = ?, updated_at = ? WHERE id = ?",
                    (target, now, int(fact_id)),
                )
                self._conn.execute(
                    """
                    INSERT INTO fact_history (
                        fact_id, action, old_text, new_text, created_at, metadata
                    ) VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        int(fact_id),
                        "promote_scope",
                        None,
                        None,
                        now,
                        json.dumps(
                            {
                                "from_scope": old_scope,
                                "to_scope": target,
                                "source": actor,
                                "reason": note,
                            },
                            ensure_ascii=False,
                        ),
                    ),
                )
                self._conn.commit()
            except Exception:
                self._conn.rollback()
                raise
        return {
            "status": "promoted",
            "fact_id": int(fact_id),
            "from_scope": old_scope,
            "to_scope": target,
        }

    def enqueue_job(
        self,
        kind: str,
        payload: dict[str, Any] | None = None,
        *,
        run_after: str | None = None,
        max_attempts: int = 3,
    ) -> int:
        now = utc_now()
        with self._lock, self._conn:
            try:
                cursor = self._conn.execute(
                    """
                    INSERT INTO jobs (kind, payload, status, attempts, max_attempts,
                                      run_after, created_at)
                    VALUES (?, ?, 'queued', 0, ?, ?, ?)
                    """,
                    (
                        str(kind),
                        json.dumps(
                            _redact_json_value(payload or {}),
                            ensure_ascii=False,
                        ),
                        max(1, int(max_attempts)),
                        str(run_after or now),
                        now,
                    ),
                )
            except sqlite3.IntegrityError:
                row = self._conn.execute(
                    "SELECT id FROM jobs WHERE kind = ? "
                    "AND status IN ('queued', 'running') ORDER BY id LIMIT 1",
                    (str(kind),),
                ).fetchone()
                if row is not None:
                    return int(row["id"])
                raise
        return int(cursor.lastrowid)

    def reclaim_stale_jobs(self, *, stale_after_seconds: float = 900.0) -> int:
        """Return expired ``running`` jobs to the queue.

        A worker that dies mid-job leaves ``status='running'`` forever.  The
        lease makes that state recoverable: either the lease expired, or the
        job predates leases (``lease_until IS NULL``) and is older than the
        grace period.
        """

        now_dt = datetime.now(timezone.utc)
        now = now_dt.isoformat(timespec="seconds")
        cutoff = (
            now_dt - timedelta(seconds=max(1.0, float(stale_after_seconds)))
        ).isoformat(timespec="seconds")
        with self._lock, self._conn:
            # Exhausted jobs become terminal failures.  Retrying them forever
            # makes a poison job permanently "running" and hides it from
            # operators; a dead-letter row is visible in job_health().
            dead = self._conn.execute(
                """
                UPDATE jobs
                   SET status = 'failed',
                       finished_at = ?,
                       lease_token = NULL,
                       lease_until = NULL,
                       error = 'dead-letter: stale lease expired after '
                               || attempts || ' attempt(s)'
                 WHERE status = 'running'
                   AND attempts >= max_attempts
                   AND (
                        (lease_until IS NOT NULL AND lease_until < ?)
                        OR (lease_until IS NULL AND started_at IS NOT NULL AND started_at < ?)
                   )
                """,
                (now, now, cutoff),
            )
            requeued = self._conn.execute(
                """
                UPDATE jobs
                   SET status = 'queued',
                       run_after = ?,
                       lease_token = NULL,
                       lease_until = NULL,
                       error = COALESCE(error, '')
                 WHERE status = 'running'
                   AND attempts < max_attempts
                   AND (
                        (lease_until IS NOT NULL AND lease_until < ?)
                        OR (lease_until IS NULL AND started_at IS NOT NULL AND started_at < ?)
                   )
                """,
                (now, now, cutoff),
            )
            return int((dead.rowcount or 0) + (requeued.rowcount or 0))

    def claim_job(
        self,
        kinds: Sequence[str] | None = None,
        *,
        lease_seconds: float = 300.0,
    ) -> dict[str, Any] | None:
        now_dt = datetime.now(timezone.utc)
        now = now_dt.isoformat(timespec="seconds")
        lease_until = (
            now_dt + timedelta(seconds=max(5.0, float(lease_seconds)))
        ).isoformat(timespec="seconds")
        token = uuid.uuid4().hex
        sql = "SELECT * FROM jobs WHERE status = 'queued' AND run_after <= ?"
        params: list[Any] = [now]
        if kinds:
            placeholders = ",".join("?" for _ in kinds)
            sql += f" AND kind IN ({placeholders})"
            params.extend(str(kind) for kind in kinds)
        sql += " ORDER BY id LIMIT 1"
        with self._lock, self._conn:
            row = self._conn.execute(sql, tuple(params)).fetchone()
            if row is None:
                return None
            cursor = self._conn.execute(
                "UPDATE jobs SET status = 'running', attempts = attempts + 1, "
                "started_at = ?, error = NULL, lease_token = ?, lease_until = ? "
                "WHERE id = ? AND status = 'queued'",
                (now, token, lease_until, int(row["id"])),
            )
            if cursor.rowcount == 0:
                return None
            claimed = self._conn.execute(
                "SELECT * FROM jobs WHERE id = ?", (int(row["id"]),)
            ).fetchone()
        item = dict(claimed)
        try:
            item["payload"] = json.loads(item.get("payload") or "{}")
        except json.JSONDecodeError:
            item["payload"] = {}
        return item

    def renew_job_lease(
        self, job_id: int, lease_token: str, *, lease_seconds: float = 300.0
    ) -> bool:
        lease_until = (
            datetime.now(timezone.utc)
            + timedelta(seconds=max(5.0, float(lease_seconds)))
        ).isoformat(timespec="seconds")
        with self._lock, self._conn:
            cursor = self._conn.execute(
                "UPDATE jobs SET lease_until = ? "
                "WHERE id = ? AND status = 'running' AND lease_token = ?",
                (lease_until, int(job_id), str(lease_token)),
            )
            return bool(cursor.rowcount)

    def complete_job(self, job_id: int, lease_token: str | None = None) -> bool:
        # Trim the payload as soon as a job is done: it is only needed while
        # the job is claimable/running, and extract_turn payloads can carry
        # turn-sized text.  Failed jobs keep their payload for retry/debugging.
        sql = (
            "UPDATE jobs SET status = 'done', finished_at = ?, error = NULL, "
            "payload = '{}', lease_token = NULL, lease_until = NULL WHERE id = ?"
        )
        params: list[Any] = [utc_now(), int(job_id)]
        if lease_token is not None:
            sql += " AND status = 'running' AND lease_token = ?"
            params.append(str(lease_token))
        with self._lock, self._conn:
            cursor = self._conn.execute(sql, tuple(params))
            return bool(cursor.rowcount)

    def fail_job(
        self,
        job_id: int,
        error: str,
        lease_token: str | None = None,
    ) -> bool:
        now = utc_now()
        with self._lock, self._conn:
            sql = "SELECT attempts, max_attempts FROM jobs WHERE id = ?"
            params: list[Any] = [int(job_id)]
            if lease_token is not None:
                sql += " AND status = 'running' AND lease_token = ?"
                params.append(str(lease_token))
            row = self._conn.execute(sql, tuple(params)).fetchone()
            if row is None:
                return False
            attempts = int(row["attempts"])
            max_attempts = int(row["max_attempts"])
            if attempts < max_attempts:
                retry_at = (
                    datetime.now(timezone.utc)
                    + timedelta(seconds=min(3600, 30 * attempts))
                ).isoformat(timespec="seconds")
                self._conn.execute(
                    "UPDATE jobs SET status = 'queued', run_after = ?, error = ?, "
                    "lease_token = NULL, lease_until = NULL WHERE id = ?",
                    (retry_at, str(error)[:2000], int(job_id)),
                )
            else:
                self._conn.execute(
                    "UPDATE jobs SET status = 'failed', finished_at = ?, error = ?, "
                    "lease_token = NULL, lease_until = NULL WHERE id = ?",
                    (now, str(error)[:2000], int(job_id)),
                )
            return True

    def job_health(self) -> dict[str, Any]:
        now_dt = datetime.now(timezone.utc)
        with self._lock:
            counts = {
                str(row["status"]): int(row["n"])
                for row in self._conn.execute(
                    "SELECT status, COUNT(*) AS n FROM jobs GROUP BY status"
                ).fetchall()
            }
            for status in ("queued", "running", "done", "failed"):
                counts.setdefault(status, 0)
            stale = self._conn.execute(
                "SELECT COUNT(*) FROM jobs WHERE status = 'running' AND "
                "(lease_until IS NOT NULL AND lease_until < ?)",
                (now_dt.isoformat(timespec="seconds"),),
            ).fetchone()[0]
            oldest = self._conn.execute(
                "SELECT MIN(run_after) FROM jobs WHERE status = 'queued'"
            ).fetchone()[0]
            evolve_rows = self._conn.execute(
                "SELECT status, COUNT(*) AS n FROM jobs "
                "WHERE kind = 'evolve_fact' GROUP BY status"
            ).fetchall()
        evolve_fact = {
            "queued": 0,
            "running": 0,
            "done": 0,
            "failed": 0,
        }
        for row in evolve_rows:
            evolve_fact[str(row["status"])] = int(row["n"] or 0)
        oldest_age = 0
        if oldest:
            try:
                oldest_dt = datetime.fromisoformat(str(oldest))
                oldest_age = max(0, int((now_dt - oldest_dt).total_seconds()))
            except ValueError:
                oldest_age = 0
        return {
            **counts,
            "stale_running": int(stale or 0),
            "oldest_queued_age_seconds": oldest_age,
            "evolve_fact": evolve_fact,
        }

    def evolution_health(self) -> dict[str, Any]:
        """Read-only counter snapshot for the background evolution pipeline.

        Exposes ``evolve_fact`` jobs by status, active evolution links grouped by
        relation, the number of distinct facts with evolution history, and the
        latest evolution activity timestamp.  No schema or data is modified.
        """

        jobs = {"queued": 0, "running": 0, "done": 0, "failed": 0}
        links_by_relation = {
            str(relation): 0 for relation in EVOLUTION_LINK_RELATIONS
        }
        facts_with_history = 0
        latest_history_at: str | None = None
        latest_job_finished_at: str | None = None
        with self._lock:
            if self._table_exists("jobs"):
                for row in self._conn.execute(
                    "SELECT status, COUNT(*) AS n FROM jobs "
                    "WHERE kind = 'evolve_fact' GROUP BY status"
                ).fetchall():
                    status = str(row["status"] or "")
                    if status:
                        jobs[status] = int(row["n"] or 0)
                finished = self._conn.execute(
                    "SELECT MAX(finished_at) AS latest FROM jobs "
                    "WHERE kind = 'evolve_fact' AND status = 'done'"
                ).fetchone()
                if finished is not None and finished["latest"]:
                    latest_job_finished_at = str(finished["latest"])
            if self._table_exists("fact_links"):
                for row in self._conn.execute(
                    "SELECT relation, COUNT(*) AS n FROM fact_links "
                    "WHERE origin = 'evolution' AND valid_to IS NULL "
                    "GROUP BY relation"
                ).fetchall():
                    relation = str(row["relation"] or "")
                    if relation:
                        links_by_relation[relation] = int(row["n"] or 0)
            if self._table_exists("fact_history"):
                row = self._conn.execute(
                    "SELECT COUNT(DISTINCT fact_id) AS facts, "
                    "MAX(created_at) AS latest FROM fact_history "
                    "WHERE action = 'evolve'"
                ).fetchone()
                if row is not None:
                    facts_with_history = int(row["facts"] or 0)
                    if row["latest"]:
                        latest_history_at = str(row["latest"])
        latest_candidates = [
            value
            for value in (latest_history_at, latest_job_finished_at)
            if value
        ]
        return {
            "jobs": jobs,
            "links_by_relation": links_by_relation,
            "facts_with_history": facts_with_history,
            "latest_at": max(latest_candidates) if latest_candidates else None,
            "latest_history_at": latest_history_at,
            "latest_job_finished_at": latest_job_finished_at,
        }

    @staticmethod
    def _job_prune_cutoff(older_than_days: int) -> str:
        days = max(0, int(older_than_days))
        if days <= 0:
            return ""
        return (
            datetime.now(timezone.utc) - timedelta(days=days)
        ).isoformat(timespec="seconds")

    def _job_prune_predicate(
        self, *, older_than_days: int, keep: int
    ) -> tuple[str, list[Any], str]:
        keep = max(0, int(keep))
        cutoff = self._job_prune_cutoff(older_than_days)
        protected = (
            "SELECT id FROM jobs WHERE status IN ('done', 'failed') "
            "ORDER BY COALESCE(finished_at, created_at) DESC, id DESC LIMIT ?"
        )
        where = (
            "status IN ('done', 'failed') "
            f"AND id NOT IN ({protected})"
        )
        params: list[Any] = [keep]
        if cutoff:
            where += " AND COALESCE(finished_at, created_at) < ?"
            params.append(cutoff)
        return where, params, cutoff

    def job_retention_preview(
        self, *, older_than_days: int = 30, keep: int = 1000
    ) -> dict[str, Any]:
        """Read-only preview of finished job rows eligible for pruning."""

        where, params, cutoff = self._job_prune_predicate(
            older_than_days=older_than_days, keep=keep
        )
        with self._lock:
            row = self._conn.execute(
                "SELECT COUNT(*) AS n, COALESCE(SUM(LENGTH(payload)), 0) AS bytes "
                f"FROM jobs WHERE {where}",
                tuple(params),
            ).fetchone()
            terminal = int(
                self._conn.execute(
                    "SELECT COUNT(*) AS n FROM jobs "
                    "WHERE status IN ('done', 'failed')"
                ).fetchone()["n"]
            )
        return {
            "eligible": int(row["n"] or 0) if row is not None else 0,
            "eligible_bytes": int(row["bytes"] or 0) if row is not None else 0,
            "terminal_rows": terminal,
            "keep": max(0, int(keep)),
            "older_than_days": max(0, int(older_than_days)),
            "cutoff": cutoff,
        }

    def prune_jobs(
        self,
        *,
        older_than_days: int = 30,
        keep: int = 1000,
        dry_run: bool = True,
    ) -> dict[str, Any]:
        """Delete old terminal job rows, preserving the newest ``keep``.

        Destructive; callers must opt in explicitly (CLI ``maintain --yes``).
        """

        preview = self.job_retention_preview(
            older_than_days=older_than_days, keep=keep
        )
        preview["dry_run"] = bool(dry_run)
        preview["deleted"] = 0
        if dry_run or not preview["eligible"]:
            return preview
        where, params, _cutoff = self._job_prune_predicate(
            older_than_days=older_than_days, keep=keep
        )
        with self._lock, self._conn:
            cursor = self._conn.execute(
                f"DELETE FROM jobs WHERE {where}", tuple(params)
            )
        preview["deleted"] = max(0, int(cursor.rowcount or 0))
        return preview

    def dangling_provenance_preview(self) -> dict[str, int]:
        """Count provenance references pointing at rows that no longer exist."""

        with self._lock:
            facts = int(
                self._conn.execute(
                    "SELECT COUNT(*) AS n FROM facts f "
                    "WHERE f.source_event_id IS NOT NULL AND NOT EXISTS ("
                    "SELECT 1 FROM events e WHERE e.id = f.source_event_id)"
                ).fetchone()["n"]
            )
            observations = int(
                self._conn.execute(
                    "SELECT COUNT(*) AS n FROM observations o "
                    "WHERE o.resolved_fact_id IS NOT NULL AND NOT EXISTS ("
                    "SELECT 1 FROM facts f WHERE f.id = o.resolved_fact_id)"
                ).fetchone()["n"]
            )
            observation_events = int(
                self._conn.execute(
                    "SELECT COUNT(*) AS n FROM observations o "
                    "WHERE o.event_id IS NOT NULL AND NOT EXISTS ("
                    "SELECT 1 FROM events e WHERE e.id = o.event_id)"
                ).fetchone()["n"]
            )
        return {
            "facts_source_events": facts,
            "observations_resolved_facts": observations,
            "observations_events": observation_events,
        }

    def cleanup_dangling_provenance(
        self, *, dry_run: bool = True
    ) -> dict[str, Any]:
        """Null provenance references whose target row was purged.

        Keeps ``inspect``/lineage/history coherent without deleting facts or
        observations.  Destructive; callers must opt in explicitly.
        """

        preview = self.dangling_provenance_preview()
        report: dict[str, Any] = {
            "dry_run": bool(dry_run),
            **preview,
            "facts_cleared": 0,
            "observations_cleared": 0,
            "observations_events_cleared": 0,
        }
        if dry_run:
            return report
        with self._lock, self._conn:
            cursor = self._conn.execute(
                "UPDATE facts SET source_event_id = NULL, updated_at = ? "
                "WHERE source_event_id IS NOT NULL AND NOT EXISTS ("
                "SELECT 1 FROM events e WHERE e.id = facts.source_event_id)",
                (utc_now(),),
            )
            report["facts_cleared"] = max(0, int(cursor.rowcount or 0))
            cursor = self._conn.execute(
                "UPDATE observations SET resolved_fact_id = NULL, updated_at = ? "
                "WHERE resolved_fact_id IS NOT NULL AND NOT EXISTS ("
                "SELECT 1 FROM facts f WHERE f.id = observations.resolved_fact_id)",
                (utc_now(),),
            )
            report["observations_cleared"] = max(0, int(cursor.rowcount or 0))
            cursor = self._conn.execute(
                "UPDATE observations SET event_id = NULL, updated_at = ? "
                "WHERE event_id IS NOT NULL AND NOT EXISTS ("
                "SELECT 1 FROM events e WHERE e.id = observations.event_id)",
                (utc_now(),),
            )
            report["observations_events_cleared"] = max(
                0, int(cursor.rowcount or 0)
            )
        return report

    def get_job(self, job_id: int) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM jobs WHERE id = ?", (int(job_id),)
            ).fetchone()
        return dict(row) if row is not None else None

    def count_pending_observations_since(
        self,
        since: str = "",
        *,
        peer_id: str = "",
        workspace_id: str = "",
    ) -> int:
        """Count candidate observations newer than ``since`` (indexed range).

        ``since`` is the start of the last successful consolidation run; an
        empty or unparseable value counts every pending observation. The
        ``(status, created_at)`` index keeps this a range scan.
        """

        sql = "SELECT COUNT(*) AS n FROM observations WHERE status = 'candidate'"
        params: list[Any] = []
        if since:
            try:
                cutoff = normalize_temporal_time(since)
            except ValueError:
                cutoff = ""
            if cutoff:
                sql += " AND created_at > ?"
                params.append(cutoff)
        if peer_id:
            sql += " AND peer_id = ?"
            params.append(str(peer_id))
        if workspace_id:
            sql += " AND workspace_id = ?"
            params.append(str(workspace_id))
        with self._lock:
            row = self._conn.execute(sql, tuple(params)).fetchone()
        return int(row["n"]) if row is not None else 0

    def _redact_job_payloads_for_event(
        self, event_id: int
    ) -> int:
        """Redact queued/finished extraction payloads referencing one event."""

        redacted = 0
        rows = self._conn.execute("SELECT id, payload FROM jobs").fetchall()
        for row in rows:
            try:
                payload = json.loads(str(row["payload"] or "{}"))
            except (TypeError, ValueError, json.JSONDecodeError):
                continue
            if not isinstance(payload, dict):
                continue
            try:
                payload_event_id = int(payload.get("event_id") or 0)
            except (TypeError, ValueError):
                continue
            if payload_event_id != int(event_id):
                continue
            changed = False
            for key in (
                "user",
                "assistant",
                "user_content",
                "assistant_content",
                "content",
                "text",
            ):
                if key in payload and payload.get(key) not in (None, ""):
                    payload[key] = "[REDACTED]"
                    changed = True
            if changed:
                self._conn.execute(
                    "UPDATE jobs SET payload = ? WHERE id = ?",
                    (json.dumps(payload, ensure_ascii=False), int(row["id"])),
                )
                redacted += 1
        return redacted

    def record_pipeline_run(
        self,
        *,
        kind: str,
        stage: str,
        status: str,
        reason: str = "",
        items_in: int = 0,
        items_out: int = 0,
        llm_calls: int = 0,
        duration_ms: float = 0.0,
        watermark: str = "",
        run_id: int | None = None,
        session_id: str = "",
        scope_id: str = "",
        workspace_id: str = "hermes",
        peer_id: str = "local-user",
        details: dict[str, Any] | None = None,
    ) -> int:
        now = utc_now()
        with self._lock, self._conn:
            cursor = self._conn.execute(
                """
                INSERT INTO pipeline_runs (
                    kind, stage, status, reason, items_in, items_out, llm_calls,
                    duration_ms, watermark, run_id, session_id, scope_id,
                    workspace_id, peer_id, details, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    str(kind),
                    str(stage),
                    str(status),
                    str(reason or "")[:1000],
                    max(0, int(items_in)),
                    max(0, int(items_out)),
                    max(0, int(llm_calls)),
                    max(0.0, float(duration_ms)),
                    str(watermark or ""),
                    int(run_id) if run_id is not None else None,
                    str(session_id or ""),
                    str(scope_id or ""),
                    str(workspace_id or "hermes"),
                    str(peer_id or "local-user"),
                    json.dumps(details or {}, ensure_ascii=False, sort_keys=True),
                    now,
                ),
            )
        return int(cursor.lastrowid)

    def recent_pipeline_runs(
        self, *, limit: int = 20, kind: str = ""
    ) -> list[dict[str, Any]]:
        limit = max(1, min(int(limit), 200))
        sql = "SELECT * FROM pipeline_runs"
        params: list[Any] = []
        if kind:
            sql += " WHERE kind = ?"
            params.append(str(kind))
        sql += " ORDER BY id DESC LIMIT ?"
        params.append(limit)
        with self._lock:
            rows = self._conn.execute(sql, tuple(params)).fetchall()
        result: list[dict[str, Any]] = []
        for row in rows:
            item = dict(row)
            try:
                item["details"] = json.loads(str(item.get("details") or "{}"))
            except (TypeError, ValueError):
                item["details"] = {}
            result.append(item)
        return result

    def pipeline_summary(self, *, limit: int = 50) -> dict[str, Any]:
        runs = self.recent_pipeline_runs(limit=limit)
        by_kind: dict[str, dict[str, Any]] = {}
        for run in runs:
            kind = str(run.get("kind") or "unknown")
            item = by_kind.setdefault(
                kind,
                {
                    "last_status": "",
                    "last_reason": "",
                    "last_trigger_reason": "",
                    "last_at": "",
                    "completed": 0,
                    "skipped": 0,
                    "already_completed": 0,
                    "errored": 0,
                },
            )
            if not item["last_at"]:
                item["last_status"] = str(run.get("status") or "")
                item["last_reason"] = str(run.get("reason") or "")
                item["last_at"] = str(run.get("created_at") or "")
                details = run.get("details")
                if isinstance(details, dict):
                    item["last_trigger_reason"] = str(
                        details.get("trigger_reason") or ""
                    )
            status = str(run.get("status") or "")
            if status in item:
                item[status] += 1
        return {"runs": runs, "by_kind": by_kind}

    def add_session_learning(
        self,
        *,
        session_id: str,
        text: str,
        content_hash: str,
        watermark: str,
        turn_ids: Sequence[int] | None = None,
        source_event_id: int | None = None,
        evidence_summary: str = "",
        helpfulness: float = 0.5,
        status: str = "candidate",
        peer_id: str = "local-user",
        workspace_id: str = "hermes",
        scope_id: str = "",
        fact_id: int | None = None,
        resolution_reason: str = "",
    ) -> dict[str, Any]:
        status = status if status in {
            "session_only", "candidate", "accepted", "durable", "rejected"
        } else "candidate"
        now = utc_now()
        with self._lock, self._conn:
            existing = self._conn.execute(
                "SELECT * FROM session_learnings WHERE session_id = ? "
                "AND watermark = ? AND content_hash = ?",
                (str(session_id), str(watermark), str(content_hash)),
            ).fetchone()
            if existing is not None:
                return {**dict(existing), "status": str(existing["status"]), "duplicate": True}
            cursor = self._conn.execute(
                """
                INSERT INTO session_learnings (
                    session_id, peer_id, workspace_id, scope_id, text,
                    content_hash, turn_ids, source_event_id, evidence_summary,
                    helpfulness, watermark, status, fact_id, resolution_reason,
                    created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    str(session_id),
                    str(peer_id or "local-user"),
                    str(workspace_id or "hermes"),
                    str(scope_id or ""),
                    str(text).strip(),
                    str(content_hash),
                    json.dumps([int(item) for item in (turn_ids or [])]),
                    int(source_event_id) if source_event_id is not None else None,
                    str(evidence_summary or "")[:1000],
                    max(0.0, min(1.0, float(helpfulness))),
                    str(watermark),
                    status,
                    int(fact_id) if fact_id is not None else None,
                    str(resolution_reason or "")[:500],
                    now,
                    now,
                ),
            )
        return {
            "id": int(cursor.lastrowid),
            "session_id": str(session_id),
            "text": str(text).strip(),
            "status": status,
            "watermark": str(watermark),
            "duplicate": False,
        }

    def list_session_learnings(
        self,
        *,
        status: str = "",
        session_id: str = "",
        limit: int = 50,
        peer_id: str = "",
        workspace_id: str = "",
        scope_id: str = "",
        scope_ids: Sequence[str] | None = None,
        all_scopes: bool = False,
    ) -> list[dict[str, Any]]:
        limit = max(1, min(int(limit), MAX_LIST_LIMIT))
        sql = "SELECT * FROM session_learnings WHERE 1=1"
        params: list[Any] = []
        if status:
            sql += " AND status = ?"
            params.append(str(status))
        if session_id:
            sql += " AND session_id = ?"
            params.append(str(session_id))
        if peer_id:
            sql += " AND peer_id = ?"
            params.append(str(peer_id))
        if workspace_id:
            sql += " AND workspace_id = ?"
            params.append(str(workspace_id))
        scope_sql, scope_params = _scope_predicate(
            "scope_id", scope_id=scope_id, scope_ids=scope_ids, all_scopes=all_scopes
        )
        sql += scope_sql
        params.extend(scope_params)
        sql += " ORDER BY id DESC LIMIT ?"
        params.append(limit)
        with self._lock:
            rows = self._conn.execute(sql, tuple(params)).fetchall()
        result: list[dict[str, Any]] = []
        for row in rows:
            item = dict(row)
            try:
                item["turn_ids"] = json.loads(str(item.get("turn_ids") or "[]"))
            except (TypeError, ValueError):
                item["turn_ids"] = []
            result.append(item)
        return result

    def count_session_learnings(
        self,
        *,
        status: str = "",
        peer_id: str = "",
        workspace_id: str = "",
        scope_id: str = "",
        scope_ids: Sequence[str] | None = None,
        all_scopes: bool = False,
    ) -> int:
        """Count session learnings with ``list_session_learnings`` filters."""

        sql = "SELECT COUNT(*) AS n FROM session_learnings WHERE 1=1"
        params: list[Any] = []
        if status:
            sql += " AND status = ?"
            params.append(str(status))
        if peer_id:
            sql += " AND peer_id = ?"
            params.append(str(peer_id))
        if workspace_id:
            sql += " AND workspace_id = ?"
            params.append(str(workspace_id))
        scope_sql, scope_params = _scope_predicate(
            "scope_id", scope_id=scope_id, scope_ids=scope_ids, all_scopes=all_scopes
        )
        sql += scope_sql
        params.extend(scope_params)
        with self._lock:
            row = self._conn.execute(sql, tuple(params)).fetchone()
        return int(row["n"]) if row is not None else 0

    def get_session_learning(self, learning_id: int) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM session_learnings WHERE id = ?",
                (int(learning_id),),
            ).fetchone()
        if row is None:
            return None
        item = dict(row)
        try:
            item["turn_ids"] = json.loads(str(item.get("turn_ids") or "[]"))
        except (TypeError, ValueError):
            item["turn_ids"] = []
        return item

    def update_session_learning(
        self,
        learning_id: int,
        *,
        status: str | None = None,
        fact_id: int | None = None,
        resolution_reason: str = "",
        resolved_by: str = "",
    ) -> dict[str, Any]:
        now = utc_now()
        with self._lock, self._conn:
            self._conn.execute(
                """
                UPDATE session_learnings SET
                    status = COALESCE(?, status),
                    fact_id = COALESCE(?, fact_id),
                    resolution_reason = CASE WHEN ? != '' THEN ? ELSE resolution_reason END,
                    resolved_by = CASE WHEN ? != '' THEN ? ELSE resolved_by END,
                    resolved_at = CASE WHEN ? != '' THEN ? ELSE resolved_at END,
                    updated_at = ?
                WHERE id = ?
                """,
                (
                    status,
                    int(fact_id) if fact_id is not None else None,
                    str(resolution_reason or ""),
                    str(resolution_reason or ""),
                    str(resolved_by or ""),
                    str(resolved_by or ""),
                    str(resolved_by or ""),
                    now,
                    now,
                    int(learning_id),
                ),
            )
        return self.get_session_learning(learning_id) or {}

    def promote_session_learning(
        self,
        learning_id: int,
        *,
        resolved_by: str = "local-user",
        resolution_reason: str = "",
        evolution_config: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        learning = self.get_session_learning(learning_id)
        if learning is None:
            raise ValueError(f"session learning {learning_id} not found")
        status = str(learning.get("status") or "")
        if status == "rejected":
            raise ValueError("rejected session learning cannot be promoted")
        if status == "durable" and learning.get("fact_id") is not None:
            return {"status": "durable", "learning": learning}
        if status == "session_only":
            self.update_session_learning(
                int(learning_id), status="candidate", resolved_by="system"
            )
            learning = self.get_session_learning(int(learning_id)) or learning
        self.update_session_learning(
            int(learning_id),
            status="accepted",
            resolved_by=resolved_by or "local-user",
            resolution_reason=resolution_reason or "approved for promotion",
        )
        category = (
            "user_pref"
            if re.search(
                r"(?i)(prefer|always|never|favorite|preferensi|kebiasaan)",
                str(learning.get("text") or ""),
            )
            else "general"
        )
        fact = self.add_fact(
            str(learning.get("text") or ""),
            category=category,
            importance=max(0.5, min(1.0, float(learning.get("helpfulness") or 0.6))),
            confidence=max(0.5, min(1.0, float(learning.get("helpfulness") or 0.6))),
            trust=max(0.5, min(1.0, float(learning.get("helpfulness") or 0.6))),
            source="session-learning",
            source_event_id=learning.get("source_event_id"),
            source_session_id=str(learning.get("session_id") or ""),
            peer_id=str(learning.get("peer_id") or "local-user"),
            workspace_id=str(learning.get("workspace_id") or "hermes"),
            scope_id=str(learning.get("scope_id") or ""),
            trust_tier="agent_extracted",
            evolution_config=(
                evolution_config if evolution_config is not None else {}
            ),
        )
        updated = self.update_session_learning(
            int(learning_id),
            status="durable",
            fact_id=int(fact.get("id") or 0) or None,
            resolution_reason=resolution_reason or "approved",
            resolved_by=resolved_by or "local-user",
        )
        return {"status": "durable", "fact": fact, "learning": updated}

    def reject_session_learning(
        self,
        learning_id: int,
        *,
        resolved_by: str = "local-user",
        resolution_reason: str = "",
    ) -> dict[str, Any]:
        updated = self.update_session_learning(
            int(learning_id),
            status="rejected",
            resolution_reason=resolution_reason or "rejected",
            resolved_by=resolved_by or "local-user",
        )
        return {"status": "rejected", "learning": updated}

    def session_learning_stats(self) -> dict[str, int]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT status, COUNT(*) AS n FROM session_learnings GROUP BY status"
            ).fetchall()
        return {str(row["status"]): int(row["n"]) for row in rows}

    def get_session_learning_watermark(
        self,
        session_id: str,
        *,
        peer_id: str = "local-user",
        workspace_id: str = "hermes",
        scope_id: str = "",
    ) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM session_learning_watermarks WHERE session_id = ? "
                "AND peer_id = ? AND workspace_id = ? AND scope_id = ?",
                (str(session_id), str(peer_id), str(workspace_id), str(scope_id or "")),
            ).fetchone()
        return dict(row) if row is not None else None

    def set_session_learning_watermark(
        self,
        session_id: str,
        watermark: str,
        *,
        last_event_id: int | None = None,
        peer_id: str = "local-user",
        workspace_id: str = "hermes",
        scope_id: str = "",
    ) -> None:
        now = utc_now()
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT INTO session_learning_watermarks (
                    session_id, peer_id, workspace_id, scope_id, watermark,
                    last_event_id, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(session_id, peer_id, workspace_id, scope_id)
                DO UPDATE SET watermark = excluded.watermark,
                    last_event_id = excluded.last_event_id,
                    updated_at = excluded.updated_at
                """,
                (
                    str(session_id),
                    str(peer_id or "local-user"),
                    str(workspace_id or "hermes"),
                    str(scope_id or ""),
                    str(watermark),
                    int(last_event_id) if last_event_id is not None else None,
                    now,
                ),
            )

    def record_conflict_resolution(
        self,
        *,
        fact_id: int | None,
        conflicting_fact_id: int | None = None,
        resolution: str = "resolved",
        reason: str = "",
        resolved_by: str = "local-user",
    ) -> int:
        now = utc_now()
        with self._lock, self._conn:
            cursor = self._conn.execute(
                """
                INSERT INTO conflict_resolutions (
                    fact_id, conflicting_fact_id, resolution, reason,
                    resolved_by, resolved_at, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    int(fact_id) if fact_id is not None else None,
                    int(conflicting_fact_id) if conflicting_fact_id is not None else None,
                    str(resolution or "resolved"),
                    str(reason or "")[:1000],
                    str(resolved_by or "local-user"),
                    now,
                    now,
                ),
            )
        return int(cursor.lastrowid)

    def conflict_resolutions_for_fact(self, fact_id: int) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM conflict_resolutions WHERE fact_id = ? "
                "OR conflicting_fact_id = ? ORDER BY id DESC",
                (int(fact_id), int(fact_id)),
            ).fetchall()
        result = []
        for row in rows:
            item = dict(row)
            item["resolution_reason"] = str(item.get("reason") or "")
            result.append(item)
        return result

    def get_meta(self, key: str, default: str = "") -> str:
        with self._lock:
            row = self._conn.execute(
                "SELECT value FROM meta WHERE key = ?", (str(key),)
            ).fetchone()
        return str(row["value"]) if row is not None else default

    def dream_cursor(self) -> int:
        try:
            return int(self.get_meta("dream_cursor_fact_id", "0") or 0)
        except (TypeError, ValueError):
            return 0

    def record_dream_run(
        self,
        *,
        mode: str,
        scope_id: str = "",
        facts_scanned: int = 0,
        links_created: int = 0,
        links_reinforced: int = 0,
        links_pruned: int = 0,
        conflicts_queued: int = 0,
        stale_candidates: int = 0,
        cursor_before: int = 0,
        cursor_after: int = 0,
        status: str = "ok",
        error: str = "",
        advance_cursor: bool = False,
    ) -> int:
        now = utc_now()
        with self._lock, self._conn:
            if advance_cursor and status == "ok":
                self._conn.execute(
                    "INSERT OR REPLACE INTO meta (key, value) VALUES (?, ?)",
                    ("dream_cursor_fact_id", str(max(0, int(cursor_after)))),
                )
                self._conn.execute(
                    "INSERT OR REPLACE INTO meta (key, value) VALUES (?, ?)",
                    ("dream_last_run_at", now),
                )
            cursor = self._conn.execute(
                """
                INSERT INTO dream_runs (
                    mode, scope_id, facts_scanned, links_created,
                    links_reinforced, links_pruned, conflicts_queued,
                    stale_candidates, cursor_before, cursor_after, status,
                    error, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    str(mode),
                    str(scope_id),
                    int(facts_scanned),
                    int(links_created),
                    int(links_reinforced),
                    int(links_pruned),
                    int(conflicts_queued),
                    int(stale_candidates),
                    int(cursor_before),
                    int(cursor_after),
                    str(status),
                    redact_secrets(str(error or ""))[:500] or None,
                    now,
                ),
            )
        return int(cursor.lastrowid)

    def record_consolidation_start(
        self, *, peer_id: str = "local-user", workspace_id: str = "hermes"
    ) -> int:
        now = utc_now()
        with self._lock, self._conn:
            cursor = self._conn.execute(
                "INSERT INTO consolidation_runs "
                "(started_at, status, peer_id, workspace_id) VALUES (?, 'running', ?, ?)",
                (now, str(peer_id or "local-user"), str(workspace_id or "hermes")),
            )
        return int(cursor.lastrowid)

    def finish_consolidation_run(
        self,
        run_id: int,
        *,
        status: str = "ok",
        facts_scanned: int = 0,
        clusters: int = 0,
        merged: int = 0,
        superseded: int = 0,
        decayed: int = 0,
        representations: int = 0,
        details: dict[str, Any] | None = None,
        error: str = "",
    ) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                """
                UPDATE consolidation_runs SET
                    finished_at = ?, status = ?, facts_scanned = ?, clusters = ?,
                    merged = ?, superseded = ?, decayed = ?, representations = ?,
                    details = ?, error = ?
                WHERE id = ?
                """,
                (
                    utc_now(),
                    str(status),
                    int(facts_scanned),
                    int(clusters),
                    int(merged),
                    int(superseded),
                    int(decayed),
                    int(representations),
                    json.dumps(
                        _redact_json_value(details or {}),
                        ensure_ascii=False,
                    ),
                    redact_secrets(str(error or ""))[:2000],
                    int(run_id),
                ),
            )

    def latest_consolidation_run(
        self, *, peer_id: str = "", workspace_id: str = ""
    ) -> dict[str, Any] | None:
        sql = "SELECT * FROM consolidation_runs WHERE 1=1"
        params: list[Any] = []
        if peer_id:
            sql += " AND peer_id = ?"
            params.append(str(peer_id))
        if workspace_id:
            sql += " AND workspace_id = ?"
            params.append(str(workspace_id))
        sql += " ORDER BY id DESC LIMIT 1"
        with self._lock:
            row = self._conn.execute(sql, tuple(params)).fetchone()
        return dict(row) if row is not None else None

    def save_representation(
        self,
        peer_id: str,
        text: str,
        *,
        model: str = "deterministic",
        source_run_id: int | None = None,
        workspace_id: str = "hermes",
        scope_id: str = "",
        keep: int = 10,
    ) -> dict[str, Any]:
        clean = redact_for_storage(text, field="representation text")
        if not clean:
            raise ValueError("representation text is empty")
        peer = str(peer_id or "local-user")
        workspace = str(workspace_id or "hermes")
        scope = str(scope_id or "")
        now = utc_now()
        with self._lock, self._conn:
            latest = self._conn.execute(
                "SELECT id, version, text, model FROM representations "
                "WHERE peer_id = ? AND workspace_id = ? AND scope_id = ? "
                "ORDER BY version DESC LIMIT 1",
                (peer, workspace, scope),
            ).fetchone()
            if latest is not None and str(latest["text"] or "") == clean:
                return {
                    "status": "unchanged",
                    "id": int(latest["id"]),
                    "peer_id": peer,
                    "workspace_id": workspace,
                    "scope_id": scope,
                    "version": int(latest["version"]),
                    "model": str(latest["model"] or "deterministic"),
                    "text": clean,
                }
            row = self._conn.execute(
                "SELECT COALESCE(MAX(version), 0) AS v FROM representations "
                "WHERE peer_id = ?",
                (peer,),
            ).fetchone()
            version = int(row["v"]) + 1
            cursor = self._conn.execute(
                "INSERT INTO representations "
                "(peer_id, workspace_id, scope_id, version, text, model, "
                "source_run_id, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    peer,
                    workspace,
                    scope,
                    version,
                    clean,
                    str(model or "deterministic"),
                    int(source_run_id) if source_run_id is not None else None,
                    now,
                ),
            )
            self._conn.execute(
                "DELETE FROM representations "
                "WHERE peer_id = ? AND workspace_id = ? AND scope_id = ? AND id NOT IN ("
                "  SELECT id FROM representations "
                "  WHERE peer_id = ? AND workspace_id = ? AND scope_id = ? "
                "  ORDER BY version DESC LIMIT ?"
                ")",
                (peer, workspace, scope, peer, workspace, scope, max(1, int(keep))),
            )
        return {
            "id": int(cursor.lastrowid),
            "peer_id": peer,
            "workspace_id": workspace,
            "scope_id": scope,
            "version": version,
            "text": clean,
        }

    def latest_representation(
        self,
        *,
        peer_id: str = "local-user",
        workspace_id: str = "hermes",
        scope_id: str = "",
        scope_ids: Sequence[str] | None = None,
        all_scopes: bool = False,
    ) -> dict[str, Any] | None:
        sql = (
            "SELECT * FROM representations WHERE peer_id = ? AND workspace_id = ?"
        )
        params: list[Any] = [
            str(peer_id or "local-user"),
            str(workspace_id or "hermes"),
        ]
        if scope_ids is None and not all_scopes:
            scope_ids = [str(scope_id or "")]
        scope_sql, scope_params = _scope_predicate(
            "scope_id",
            scope_id=scope_id,
            scope_ids=scope_ids,
            all_scopes=all_scopes,
        )
        sql += scope_sql
        params.extend(scope_params)
        sql += " ORDER BY version DESC LIMIT 1"
        with self._lock:
            row = self._conn.execute(sql, tuple(params)).fetchone()
        return dict(row) if row is not None else None

    def has_pending_job(self, kind: str) -> bool:
        with self._lock:
            row = self._conn.execute(
                "SELECT 1 FROM jobs WHERE kind = ? AND status IN ('queued','running') LIMIT 1",
                (str(kind),),
            ).fetchone()
        return row is not None

    def has_queued_job(self, kind: str) -> bool:
        with self._lock:
            row = self._conn.execute(
                "SELECT 1 FROM jobs WHERE kind = ? AND status = 'queued' LIMIT 1",
                (str(kind),),
            ).fetchone()
        return row is not None

    def has_pending_job_payload(
        self, kind: str, key: str, value: Any
    ) -> bool:
        """Whether a queued/running job of *kind* carries ``key == value``."""

        clean_key = str(key or "")
        if not clean_key.replace("_", "").isalnum():
            return False
        path = f'$."{clean_key}"'
        with self._lock:
            row = self._conn.execute(
                "SELECT 1 FROM jobs WHERE kind = ? "
                "AND status IN ('queued', 'running') "
                "AND json_extract(payload, ?) = ? LIMIT 1",
                (str(kind), path, value),
            ).fetchone()
        return row is not None

    def _export_queries(
        self,
        *,
        scope_ids: Sequence[str] | None = None,
        all_scopes: bool = True,
        include_deleted: bool = False,
        include_learnings: bool = True,
        peer_id: str = "",
        workspace_id: str = "",
    ) -> list[tuple[str, str, list[Any]]]:
        """Return ordered export queries without materializing any rows."""

        now = utc_now()
        fact_scope_sql, fact_scope_params = _scope_predicate(
            "f.scope_id", scope_ids=scope_ids, all_scopes=all_scopes
        )
        fact_sql = (
            "SELECT f.id, f.category, f.peer_id, f.workspace_id, f.scope_id, "
            "f.text, f.keywords, f.importance, f.confidence, f.trust, "
            "f.valid_from, f.valid_to, f.superseded_by, f.supersede_reason, "
            "f.source, f.created_at, f.updated_at, f.occurred_at, f.learned_at, "
            "f.trust_tier, f.pinned, f.quarantine_reason, f.source_session_id, "
            "f.recorded_at, f.superseded_at, f.last_recalled_at, f.recall_count, "
            "f.memory_kind, f.provenance_kind, f.source_span_start, "
            "f.source_span_end, f.derived_from "
            "FROM facts f WHERE 1=1"
        )
        fact_params: list[Any] = []
        if not include_deleted:
            fact_sql += f" AND {_active_fact_sql('f')}"
            fact_params.append(now)
        if peer_id:
            fact_sql += " AND f.peer_id = ?"
            fact_params.append(str(peer_id))
        if workspace_id:
            fact_sql += " AND f.workspace_id = ?"
            fact_params.append(str(workspace_id))
        fact_sql += fact_scope_sql
        fact_params.extend(fact_scope_params)
        fact_sql += " ORDER BY f.id"

        link_scope_sql, link_scope_params = _scope_predicate(
            "scope_id", scope_ids=scope_ids, all_scopes=all_scopes
        )
        link_sql = "SELECT * FROM fact_links WHERE 1=1"
        link_params: list[Any] = []
        if not include_deleted:
            link_sql += " AND (valid_to IS NULL OR valid_to > ?)"
            link_params.append(now)
        if peer_id:
            link_sql += " AND peer_id = ?"
            link_params.append(str(peer_id))
        if workspace_id:
            link_sql += " AND workspace_id = ?"
            link_params.append(str(workspace_id))
        link_sql += link_scope_sql
        link_params.extend(link_scope_params)
        link_sql += " ORDER BY id"

        outcome_sql = (
            "SELECT o.* FROM fact_outcomes o JOIN facts f ON f.id = o.fact_id "
            "WHERE 1=1"
        )
        outcome_params: list[Any] = []
        if not include_deleted:
            outcome_sql += f" AND {_active_fact_sql('f')}"
            outcome_params.append(now)
        if peer_id:
            outcome_sql += " AND f.peer_id = ?"
            outcome_params.append(str(peer_id))
        if workspace_id:
            outcome_sql += " AND f.workspace_id = ?"
            outcome_params.append(str(workspace_id))
        outcome_sql += fact_scope_sql
        outcome_params.extend(fact_scope_params)
        outcome_sql += " ORDER BY o.fact_id"

        queries: list[tuple[str, str, list[Any]]] = [
            ("facts", fact_sql, fact_params),
            ("links", link_sql, link_params),
            ("outcomes", outcome_sql, outcome_params),
        ]
        if include_learnings:
            learning_scope_sql, learning_scope_params = _scope_predicate(
                "scope_id", scope_ids=scope_ids, all_scopes=all_scopes
            )
            learning_sql = "SELECT * FROM session_learnings WHERE 1=1"
            learning_params: list[Any] = []
            if peer_id:
                learning_sql += " AND peer_id = ?"
                learning_params.append(str(peer_id))
            if workspace_id:
                learning_sql += " AND workspace_id = ?"
                learning_params.append(str(workspace_id))
            learning_sql += learning_scope_sql
            learning_params.extend(learning_scope_params)
            learning_sql += " ORDER BY id"
            queries.append(("session_learnings", learning_sql, learning_params))
        return queries

    def iter_export_bundle(
        self,
        *,
        scope_ids: Sequence[str] | None = None,
        all_scopes: bool = True,
        include_deleted: bool = False,
        include_learnings: bool = True,
        peer_id: str = "",
        workspace_id: str = "",
    ) -> Iterator[tuple[str, dict[str, Any]]]:
        """Yield ``(kind, row)`` in deterministic export order."""

        queries = self._export_queries(
            scope_ids=scope_ids,
            all_scopes=all_scopes,
            include_deleted=include_deleted,
            include_learnings=include_learnings,
            peer_id=peer_id,
            workspace_id=workspace_id,
        )
        with self._lock:
            for kind, sql, params in queries:
                for row in self._conn.execute(sql, tuple(params)):
                    yield kind, dict(row)

    def export_counts(
        self,
        *,
        scope_ids: Sequence[str] | None = None,
        all_scopes: bool = True,
        include_deleted: bool = False,
        include_learnings: bool = True,
        peer_id: str = "",
        workspace_id: str = "",
    ) -> dict[str, int]:
        """Return exact record counts for the export header."""

        counts = {
            "facts": 0,
            "links": 0,
            "outcomes": 0,
            "session_learnings": 0,
        }
        with self._lock:
            for kind, sql, params in self._export_queries(
                scope_ids=scope_ids,
                all_scopes=all_scopes,
                include_deleted=include_deleted,
                include_learnings=include_learnings,
                peer_id=peer_id,
                workspace_id=workspace_id,
            ):
                counts[kind] = int(
                    self._conn.execute(
                        f"SELECT COUNT(*) FROM ({sql})", tuple(params)
                    ).fetchone()[0]
                )
        return counts

    def export_bundle(
        self,
        *,
        scope_ids: Sequence[str] | None = None,
        all_scopes: bool = True,
        include_deleted: bool = False,
        include_learnings: bool = True,
        peer_id: str = "",
        workspace_id: str = "",
    ) -> dict[str, list[dict[str, Any]]]:
        """Return portable fact/link/outcome/learning rows for export.

        Vectors are intentionally not exported: they are model- and
        machine-specific and can be rebuilt deterministically with reindex.
        """

        bundles: dict[str, list[dict[str, Any]]] = {
            "facts": [],
            "links": [],
            "outcomes": [],
            "session_learnings": [],
        }
        for kind, row in self.iter_export_bundle(
            scope_ids=scope_ids,
            all_scopes=all_scopes,
            include_deleted=include_deleted,
            include_learnings=include_learnings,
            peer_id=peer_id,
            workspace_id=workspace_id,
        ):
            bundles[kind].append(row)
        return bundles

    @staticmethod
    def _import_terms(text: Any) -> set[str]:
        terms = set(query_terms(text, 30))
        terms.discard("user")
        for raw in re.findall(r"[a-z0-9_]+", str(text or "").lower()):
            if raw in _NEGATIONS:
                terms.add(f"neg:{raw}")
        return terms

    def _import_similar_fact_locked(
        self,
        text: Any,
        scope_id: str,
        peer_id: str,
        workspace_id: str,
        *,
        threshold: float = 0.8,
    ) -> sqlite3.Row | None:
        """Deterministic lexical conflict probe used by portable import.

        Caller must hold ``self._lock``.  Only same-scope active facts are
        compared, so importing a cron/subagent scope never touches primary
        memory.
        """

        terms = self._import_terms(text)
        if not terms:
            return None
        rows = self._conn.execute(
            "SELECT id, text, category FROM facts WHERE valid_to IS NULL "
            "AND peer_id = ? AND workspace_id = ? AND scope_id = ? "
            "ORDER BY id DESC LIMIT 500",
            (str(peer_id), str(workspace_id), str(scope_id)),
        ).fetchall()
        for row in rows:
            other_text = str(row["text"] or "")
            if normalize_text(other_text) == normalize_text(text):
                continue
            other = self._import_terms(other_text)
            if not other:
                continue
            union = terms | other
            score = len(terms & other) / len(union) if union else 0.0
            if score >= float(threshold):
                return row
        return None

    def import_bundle(
        self,
        bundle: Mapping[str, Sequence[Mapping[str, Any]]],
        *,
        conflict_policy: str = "stage",
        scope_override: str = "",
        dry_run: bool = False,
        source: str = "portable-import",
        peer_id: str = "",
        workspace_id: str = "",
        evolution_config: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Import an exported bundle transactionally with explicit policies.

        Duplicate content is always skipped idempotently.  Conflicting imports
        default to ``stage`` (pending review) and never silently clobber an
        existing active fact.  ``dry_run`` rolls the transaction back after the
        full validation/conflict pass.
        """

        policy = str(conflict_policy or "stage").strip().lower()
        if policy not in {"skip", "stage", "overwrite"}:
            raise ValueError(
                f"unknown conflict policy {conflict_policy!r}; expected "
                "skip, stage, or overwrite"
            )
        override = str(scope_override or "").strip()
        now = utc_now()
        summary: dict[str, Any] = {
            "imported": 0,
            "skipped_duplicate": 0,
            "skipped_conflict": 0,
            "staged_conflict": 0,
            "links_restored": 0,
            "outcomes_restored": 0,
            "learnings_imported": 0,
            "learnings_skipped": 0,
            "errors": [],
        }
        id_map: dict[int, int] = {}
        pending_supersede: list[tuple[int, int]] = []
        stage_plan: list[dict[str, Any]] = []
        new_facts: list[tuple[int, str, str]] = []
        config_for_evolution = (
            evolution_config if evolution_config is not None else {}
        )
        facts = list(bundle.get("facts") or [])
        links = list(bundle.get("links") or [])
        outcomes = list(bundle.get("outcomes") or [])
        learnings = list(bundle.get("session_learnings") or [])

        def record_error(kind: str, export_id: Any, exc: Exception) -> None:
            summary["errors"].append(
                {
                    "record": kind,
                    "export_id": export_id,
                    "error": str(exc)[:300],
                }
            )

        self._lock.acquire()
        try:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                for index, record in enumerate(facts):
                    raw_id = record.get("export_id", record.get("id", index + 1))
                    try:
                        source_id = int(raw_id)
                    except (TypeError, ValueError):
                        source_id = index + 1
                    try:
                        text = redact_for_storage(
                            record.get("text"), field="imported fact"
                        )[:MAX_FACT_CHARS]
                        if not text:
                            raise ValueError("imported fact text is empty")
                        category = str(record.get("category") or "general").lower()
                        if category not in CATEGORIES:
                            category = "general"
                        rec_peer = (
                            str(peer_id or record.get("peer_id") or "local-user")
                            .strip()
                            or "local-user"
                        )
                        rec_ws = (
                            str(
                                workspace_id
                                or record.get("workspace_id")
                                or "hermes"
                            ).strip()
                            or "hermes"
                        )
                        rec_scope = (
                            override
                            if override
                            else str(record.get("scope_id") or "").strip()
                        )
                        valid_to = normalize_temporal_time(
                            record.get("valid_to"), date_end=True
                        ) if str(record.get("valid_to") or "").strip() else ""
                        duplicate_sql = (
                            "SELECT id FROM facts WHERE text = ? "
                            "AND peer_id = ? AND workspace_id = ? AND scope_id = ?"
                        )
                        if not valid_to:
                            # Active imports are idempotent against active
                            # rows; retired rows never block re-adding a fact.
                            duplicate_sql += " AND valid_to IS NULL"
                        duplicate_sql += " ORDER BY id DESC LIMIT 1"
                        duplicate = self._conn.execute(
                            duplicate_sql,
                            (text, rec_peer, rec_ws, rec_scope),
                        ).fetchone()
                        if duplicate is not None:
                            summary["skipped_duplicate"] += 1
                            id_map[source_id] = int(duplicate["id"])
                            continue
                        existing = None
                        if not valid_to:
                            existing = self._import_similar_fact_locked(
                                text, rec_scope, rec_peer, rec_ws
                            )
                        if existing is not None:
                            existing_id = int(existing["id"])
                            if policy == "skip":
                                summary["skipped_conflict"] += 1
                                continue
                            if policy == "stage":
                                stage_plan.append(
                                    {
                                        "text": text,
                                        "category": category,
                                        "peer_id": rec_peer,
                                        "workspace_id": rec_ws,
                                        "scope_id": rec_scope,
                                        "existing_id": existing_id,
                                        "source_id": source_id,
                                        "confidence": _clamp(
                                            record.get("confidence"), 0.0, 1.0, 0.7
                                        ),
                                        "trust": _clamp(
                                            record.get("trust"), 0.0, 1.0, 0.7
                                        ),
                                    }
                                )
                                continue
                            # overwrite: retire the conflicting active fact first.
                            self._conn.execute(
                                "UPDATE facts SET valid_to = ?, superseded_at = ?, "
                                "updated_at = ? WHERE id = ?",
                                (now, now, now, existing_id),
                            )
                        keywords = str(record.get("keywords") or "").strip()
                        if not keywords:
                            keywords = " ".join(
                                derive_keywords(text, category)
                            )
                        source_id_value = (
                            str(record.get("source") or "portable-import")[:80]
                        )
                        cursor = self._conn.execute(
                            "INSERT INTO facts ("
                            "category, peer_id, workspace_id, scope_id, text, "
                            "keywords, importance, confidence, trust, valid_from, "
                            "valid_to, superseded_by, supersede_reason, source, "
                            "created_at, updated_at, occurred_at, learned_at, "
                            "trust_tier, pinned, quarantine_reason, "
                            "source_session_id, recorded_at, superseded_at, "
                            "memory_kind, provenance_kind, source_span_start, "
                            "source_span_end, derived_from"
                            ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, ?, "
                            "?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                            (
                                category,
                                rec_peer,
                                rec_ws,
                                rec_scope,
                                text,
                                keywords,
                                _clamp(
                                    record.get("importance"), 0.0, 1.0, 0.6
                                ),
                                _clamp(record.get("confidence"), 0.0, 1.0, 0.7),
                                _clamp(record.get("trust"), 0.0, 1.0, 0.7),
                                normalize_temporal_time(record.get("valid_from"))
                                or now,
                                valid_to or None,
                                redact_secrets(
                                    str(record.get("supersede_reason") or "")
                                )[:500],
                                source_id_value,
                                str(record.get("created_at") or now),
                                str(record.get("updated_at") or now),
                                normalize_temporal_time(record.get("occurred_at"))
                                or "",
                                str(record.get("learned_at") or ""),
                                normalize_trust_tier(record.get("trust_tier")),
                                1
                                if str(record.get("pinned") or "").lower()
                                in {"1", "true"}
                                else 0,
                                redact_secrets(
                                    str(record.get("quarantine_reason") or "")
                                )[:500],
                                str(record.get("source_session_id") or ""),
                                str(record.get("recorded_at") or now),
                                str(record.get("superseded_at") or ""),
                                (
                                    normalize_memory_kind(record.get("memory_kind"))
                                    if str(record.get("memory_kind") or "").strip()
                                    else memory_kind_for_category(category)
                                ),
                                (
                                    normalize_provenance_kind(
                                        record.get("provenance_kind")
                                    )
                                    if str(record.get("provenance_kind") or "").strip()
                                    else provenance_kind_for_source(source_id_value)
                                )
                                or "turn",
                                _coerce_span_int(record.get("source_span_start")),
                                _coerce_span_int(record.get("source_span_end")),
                                _normalize_derived_from(record.get("derived_from")),
                            ),
                        )
                        new_id = int(cursor.lastrowid)
                        id_map[source_id] = new_id
                        summary["imported"] += 1
                        new_facts.append(
                            (
                                new_id,
                                str(record.get("source_session_id") or ""),
                                rec_scope,
                            )
                        )
                        old_superseded = record.get("superseded_by")
                        if old_superseded not in (None, ""):
                            try:
                                pending_supersede.append(
                                    (new_id, int(old_superseded))
                                )
                            except (TypeError, ValueError):
                                pass
                        if existing is not None and policy == "overwrite":
                            self._conn.execute(
                                "UPDATE facts SET superseded_by = ? WHERE id = ?",
                                (new_id, int(existing["id"])),
                            )
                    except Exception as exc:  # health: one bad row never kills the import
                        record_error("fact", raw_id, exc)

                for new_id, old_superseded in pending_supersede:
                    mapped = id_map.get(old_superseded)
                    if mapped:
                        self._conn.execute(
                            "UPDATE facts SET superseded_by = ? WHERE id = ? "
                            "AND superseded_by IS NULL",
                            (mapped, new_id),
                        )

                for record in links:
                    try:
                        source_id = int(record.get("source_fact_id") or 0)
                        target_id = int(record.get("target_fact_id") or 0)
                        new_source = id_map.get(source_id)
                        new_target = id_map.get(target_id)
                        if not new_source or not new_target:
                            continue
                        relation = normalize_link_relation(
                            record.get("relation")
                        )
                        link_scope = (
                            override
                            if override
                            else str(record.get("scope_id") or "")
                        )
                        existing_link = self._conn.execute(
                            "SELECT id FROM fact_links WHERE source_fact_id = ? "
                            "AND target_fact_id = ? AND relation = ? "
                            "AND valid_to IS NULL LIMIT 1",
                            (new_source, new_target, relation),
                        ).fetchone()
                        if existing_link is not None:
                            continue
                        valid_to = (
                            normalize_temporal_time(
                                record.get("valid_to"), date_end=True
                            )
                            if str(record.get("valid_to") or "").strip()
                            else None
                        )
                        self._conn.execute(
                            "INSERT INTO fact_links ("
                            "source_fact_id, target_fact_id, relation, weight, "
                            "confidence, origin, peer_id, workspace_id, scope_id, "
                            "valid_from, valid_to, recorded_at, superseded_at, "
                            "created_at, updated_at, last_reinforced_at, "
                            "reinforcement_count, reason"
                            ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, "
                            "?, ?, ?, ?)",
                            (
                                new_source,
                                new_target,
                                relation,
                                _clamp(record.get("weight"), 0.0, 1.0, 0.5),
                                _clamp(record.get("confidence"), 0.0, 1.0, 0.5),
                                normalize_link_origin(record.get("origin")),
                                str(
                                    peer_id
                                    or record.get("peer_id")
                                    or "local-user"
                                ),
                                str(
                                    workspace_id
                                    or record.get("workspace_id")
                                    or "hermes"
                                ),
                                link_scope,
                                normalize_temporal_time(record.get("valid_from"))
                                or str(record.get("created_at") or now),
                                valid_to,
                                str(record.get("recorded_at") or now),
                                record.get("superseded_at"),
                                str(record.get("created_at") or now),
                                str(record.get("updated_at") or now),
                                record.get("last_reinforced_at"),
                                int(record.get("reinforcement_count") or 0),
                                redact_secrets(str(record.get("reason") or ""))[
                                    :500
                                ],
                            ),
                        )
                        summary["links_restored"] += 1
                    except Exception as exc:
                        record_error("link", record.get("id"), exc)

                for record in outcomes:
                    try:
                        mapped = id_map.get(int(record.get("fact_id") or 0))
                        if not mapped:
                            continue
                        outcome_status = normalize_outcome_status(
                            record.get("outcome_status")
                        )
                        self._conn.execute(
                            "INSERT INTO fact_outcomes ("
                            "fact_id, outcome_status, evidence_exit_code, "
                            "evidence_summary, verified_by, created_at, updated_at"
                            ") VALUES (?, ?, ?, ?, ?, ?, ?) "
                            "ON CONFLICT(fact_id) DO UPDATE SET "
                            "outcome_status = excluded.outcome_status, "
                            "evidence_exit_code = excluded.evidence_exit_code, "
                            "evidence_summary = excluded.evidence_summary, "
                            "verified_by = excluded.verified_by, "
                            "updated_at = excluded.updated_at",
                            (
                                mapped,
                                outcome_status,
                                self._coerce_exit_code(
                                    record.get("evidence_exit_code")
                                ),
                                redact_secrets(
                                    str(record.get("evidence_summary") or "")
                                )[:1000],
                                redact_secrets(
                                    str(record.get("verified_by") or "")
                                )[:120],
                                str(record.get("created_at") or now),
                                str(record.get("updated_at") or now),
                            ),
                        )
                        summary["outcomes_restored"] += 1
                    except Exception as exc:
                        record_error("outcome", record.get("fact_id"), exc)

                for record in learnings:
                    try:
                        text = redact_for_storage(
                            record.get("text"), field="imported learning"
                        )[:MAX_FACT_CHARS]
                        if not text:
                            continue
                        content_hash = str(record.get("content_hash") or "")
                        if not content_hash:
                            content_hash = hashlib.sha256(
                                normalize_text(text).encode("utf-8")
                            ).hexdigest()
                        watermark = (
                            str(record.get("watermark") or "")[:200]
                            or content_hash[:16]
                        )
                        status = str(record.get("status") or "candidate").lower()
                        if status not in {
                            "session_only",
                            "candidate",
                            "accepted",
                            "durable",
                            "rejected",
                        }:
                            status = "candidate"
                        raw_fact = record.get("fact_id")
                        mapped_fact = None
                        if raw_fact not in (None, ""):
                            try:
                                mapped_fact = id_map.get(int(raw_fact))
                            except (TypeError, ValueError):
                                mapped_fact = None
                        turn_ids = record.get("turn_ids") or []
                        if not isinstance(turn_ids, str):
                            try:
                                turn_ids = json.dumps(
                                    [int(item) for item in turn_ids]
                                )
                            except (TypeError, ValueError):
                                turn_ids = "[]"
                        learning_scope = (
                            override
                            if override
                            else str(record.get("scope_id") or "")
                        )
                        cursor = self._conn.execute(
                            "INSERT OR IGNORE INTO session_learnings ("
                            "session_id, peer_id, workspace_id, scope_id, text, "
                            "content_hash, turn_ids, source_event_id, "
                            "evidence_summary, helpfulness, watermark, status, "
                            "fact_id, resolved_at, resolved_by, "
                            "resolution_reason, created_at, updated_at"
                            ") VALUES (?, ?, ?, ?, ?, ?, ?, NULL, ?, ?, ?, ?, ?, "
                            "?, ?, ?, ?, ?)",
                            (
                                str(
                                    record.get("session_id")
                                    or "portable-import"
                                ),
                                str(
                                    peer_id
                                    or record.get("peer_id")
                                    or "local-user"
                                ),
                                str(
                                    workspace_id
                                    or record.get("workspace_id")
                                    or "hermes"
                                ),
                                learning_scope,
                                text,
                                content_hash,
                                turn_ids,
                                redact_secrets(
                                    str(record.get("evidence_summary") or "")
                                )[:1000],
                                _clamp(
                                    record.get("helpfulness"), 0.0, 1.0, 0.5
                                ),
                                watermark,
                                status,
                                mapped_fact,
                                record.get("resolved_at"),
                                record.get("resolved_by"),
                                redact_secrets(
                                    str(record.get("resolution_reason") or "")
                                )[:500],
                                str(record.get("created_at") or now),
                                str(record.get("updated_at") or now),
                            ),
                        )
                        if cursor.rowcount:
                            summary["learnings_imported"] += 1
                        else:
                            summary["learnings_skipped"] += 1
                    except Exception as exc:
                        record_error("session_learning", record.get("id"), exc)

                if dry_run:
                    self._conn.rollback()
                else:
                    self._conn.commit()
            except Exception:
                self._conn.rollback()
                raise
        finally:
            self._lock.release()

        evolution_queued = 0
        if not dry_run and new_facts:
            for new_id, source_session_id, fact_scope in new_facts:
                if enqueue_fact_evolution(
                    self,
                    new_id,
                    config=config_for_evolution,
                    session_id=source_session_id,
                    scope_id=fact_scope,
                ):
                    evolution_queued += 1
        summary["evolution_queued"] = evolution_queued

        if dry_run:
            summary["staged_conflict"] = len(stage_plan)
        elif stage_plan:
            staged = 0
            for item in stage_plan:
                try:
                    self.add_observation(
                        str(item.get("source_id") or "portable-import"),
                        item["text"],
                        peer_id=str(item["peer_id"]),
                        type=str(item["category"]),
                        confidence=float(item["confidence"]),
                        trust=float(item["trust"]),
                        evidence="portable import conflict",
                        workspace_id=str(item["workspace_id"]),
                        scope_id=str(item["scope_id"]),
                        conflicts_with=int(item["existing_id"]),
                        conflict_reason=(
                            "imported fact conflicts with an existing active "
                            "fact in the same scope"
                        ),
                    )
                    staged += 1
                except Exception as exc:
                    record_error(
                        "staged_conflict", item.get("source_id"), exc
                    )
            summary["staged_conflict"] = staged
        summary["source"] = str(source or "portable-import")
        summary["conflict_policy"] = policy
        summary["scope_override"] = override
        summary["dry_run"] = bool(dry_run)
        return summary
