"""MemoryStore mixin: Fact writes, reads, lifecycle, and observation staging."""

from __future__ import annotations

try:
    from .store_common import (
        _NEGATIONS,
        CATEGORIES,
        DEFAULT_TRUST_TIER,
        EXPIRY_REASON,
        MAX_FACT_CHARS,
        MAX_LIST_LIMIT,
        Any,
        Callable,
        Iterable,
        Mapping,
        PinnedFactError,
        Sequence,
        _active_fact_sql,
        _clamp,
        _coerce_span_int,
        _fact_visibility_predicate,
        _guard_verdict,
        _normalize_derived_from,
        _redact_json_value,
        _scope_predicate,
        bump_embedding_cache_epoch,
        content_hash,
        derive_keywords,
        enqueue_fact_evolution,
        fact_is_active,
        json,
        logger,
        memory_kind_for_category,
        normalize_memory_kind,
        normalize_outcome_status,
        normalize_provenance_kind,
        normalize_temporal_time,
        normalize_text,
        normalize_trust_tier,
        normalize_unicode_text,
        provenance_kind_for_source,
        query_terms,
        re,
        redact_for_storage,
        redact_secrets,
        redacted_text_has_content,
        sqlite3,
        stale_skip_reason,
        utc_now,
    )
except ImportError:  # direct import from the plugin directory
    from core.store_common import (
        _NEGATIONS,
        CATEGORIES,
        DEFAULT_TRUST_TIER,
        EXPIRY_REASON,
        MAX_FACT_CHARS,
        MAX_LIST_LIMIT,
        Any,
        Callable,
        Iterable,
        Mapping,
        PinnedFactError,
        Sequence,
        _active_fact_sql,
        _clamp,
        _coerce_span_int,
        _fact_visibility_predicate,
        _guard_verdict,
        _normalize_derived_from,
        _redact_json_value,
        _scope_predicate,
        bump_embedding_cache_epoch,
        content_hash,
        derive_keywords,
        enqueue_fact_evolution,
        fact_is_active,
        json,
        logger,
        memory_kind_for_category,
        normalize_memory_kind,
        normalize_outcome_status,
        normalize_provenance_kind,
        normalize_temporal_time,
        normalize_text,
        normalize_trust_tier,
        normalize_unicode_text,
        provenance_kind_for_source,
        query_terms,
        re,
        redact_for_storage,
        redact_secrets,
        redacted_text_has_content,
        sqlite3,
        stale_skip_reason,
        utc_now,
    )


class StoreFactsMixin:
    """Fact writes, reads, lifecycle, and observation staging."""


    def update_keywords(
        self,
        fact_id: int,
        keywords: Iterable[str] | str | None,
        *,
        workspace_id: str = "",
        scope_id: str = "",
    ) -> dict[str, Any]:
        """Replace one fact's keywords; the FTS trigger refreshes the index."""

        if isinstance(keywords, str):
            keyword_list = query_terms(redact_secrets(keywords), 20)
        else:
            keyword_list = []
            for item in keywords or []:
                keyword = redact_secrets(normalize_text(item)).lower()
                if redacted_text_has_content(keyword):
                    keyword_list.append(keyword)
        keywords_text = " ".join(dict.fromkeys(keyword_list))
        with self._lock, self._conn:
            sql = (
                "SELECT id FROM facts "
                "WHERE id = ? AND (valid_to IS NULL OR valid_to > ?)"
            )
            params: list[Any] = [int(fact_id), utc_now()]
            if workspace_id:
                sql += " AND workspace_id = ?"
                params.append(str(workspace_id))
            if scope_id:
                sql += " AND scope_id = ?"
                params.append(str(scope_id))
            row = self._conn.execute(sql, tuple(params)).fetchone()
            if row is None:
                return {"status": "not_found", "id": int(fact_id)}
            self._conn.execute(
                "UPDATE facts SET keywords = ?, updated_at = ? WHERE id = ?",
                (keywords_text, utc_now(), int(fact_id)),
            )
        return {
            "status": "updated",
            "id": int(fact_id),
            "keywords": keywords_text,
        }

    def add_fact(
        self,
        text: Any,
        *,
        category: str = "general",
        keywords: Iterable[str] | str | None = None,
        importance: Any = 0.6,
        confidence: Any = 0.7,
        trust: Any = 0.7,
        source: str = "agent",
        source_event_id: int | None = None,
        supersedes_id: int | None = None,
        reason: str = "",
        supersede_reason: str = "",
        peer_id: str = "local-user",
        workspace_id: str = "hermes",
        scope_id: str = "",
        occurred_at: Any = "",
        learned_at: Any = "",
        valid_to: Any = "",
        allow_scope_move: bool = False,
        trust_tier: str = DEFAULT_TRUST_TIER,
        pinned: bool = False,
        memory_kind: str = "",
        provenance_kind: str = "",
        source_span_start: int | None = None,
        source_span_end: int | None = None,
        derived_from: Sequence[int] | str | None = None,
        quarantine_reason: str = "",
        source_session_id: str = "",
        reference_time: Any = "",
        allow_pinned_override: bool = False,
        outcome_status: str = "",
        evidence_exit_code: Any = None,
        evidence_summary: Any = "",
        verified_by: Any = "",
        evolution_config: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        clean = redact_for_storage(text, field="fact text")
        if not clean:
            raise ValueError("fact text is empty")

        tier = normalize_trust_tier(trust_tier)
        if pinned:
            tier = "human_direct"
        outcome_status_norm = (
            normalize_outcome_status(outcome_status) if outcome_status else ""
        )
        if outcome_status_norm:
            category = "outcome"
        category = category if category in CATEGORIES else "general"
        memory_kind_norm = (
            normalize_memory_kind(memory_kind)
            if str(memory_kind or "").strip()
            else memory_kind_for_category(category)
        )
        provenance_norm = (
            normalize_provenance_kind(provenance_kind)
            if str(provenance_kind or "").strip()
            else provenance_kind_for_source(source)
        )
        if not provenance_norm:
            provenance_norm = "turn"
        span_start = _coerce_span_int(source_span_start)
        span_end = _coerce_span_int(source_span_end)
        if span_start is not None and span_end is not None and span_end < span_start:
            span_start, span_end = None, None
        derived_from_text = _normalize_derived_from(derived_from)
        exit_code = self._coerce_exit_code(evidence_exit_code)
        outcome_summary = (
            redact_for_storage(evidence_summary, field="outcome evidence")
            if str(evidence_summary or "").strip()
            else ""
        )
        verifier = redact_secrets(str(verified_by or "").strip())[:120]
        if isinstance(keywords, str):
            keyword_list = query_terms(redact_secrets(keywords), 20)
        else:
            keyword_list = []
            for item in keywords or []:
                keyword = redact_secrets(normalize_text(item)).lower()
                if redacted_text_has_content(keyword):
                    keyword_list.append(keyword)
        if not keyword_list:
            keyword_list = derive_keywords(clean, category)
        keywords_text = " ".join(dict.fromkeys(keyword_list))
        importance_f = _clamp(importance, 0.0, 1.0, 0.6)
        confidence_f = _clamp(confidence, 0.0, 1.0, 0.7)
        trust_f = _clamp(trust, 0.0, 1.0, 0.7)
        now = utc_now()
        effective_reason = redact_secrets(
            str(supersede_reason or reason or "")
        )[:500]
        valid_from = normalize_temporal_time(reference_time) or now
        valid_to_time = ""
        if str(valid_to or "").strip():
            valid_to_time = normalize_temporal_time(valid_to)
        if valid_to_time and not effective_reason:
            effective_reason = EXPIRY_REASON
        recorded_at = now
        verdict = _guard_verdict(clean, tier)
        if verdict is not None and not quarantine_reason:
            observation = self.add_observation(
                str(source_session_id or "quarantine"),
                clean,
                event_id=source_event_id,
                peer_id=peer_id,
                type=category,
                confidence=confidence_f,
                trust=trust_f,
                evidence=f"write-gate: {verdict.reason}",
                workspace_id=workspace_id,
                scope_id=scope_id,
                quarantine_reason=verdict.reason,
            )
            return {
                "status": "quarantined",
                "observation_id": int(observation.get("id") or 0),
                "quarantine_reason": verdict.reason,
                "text": clean,
                "trust_tier": tier,
            }

        with self._lock:
            # BEGIN IMMEDIATE takes the write lock before the duplicate and
            # predecessor checks.  Concurrent processes therefore serialize:
            # one inserts, the rest observe the committed row.
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                old_id: int | None = None
                old = None
                if supersedes_id is not None:
                    old = self._conn.execute(
                        "SELECT id, peer_id, workspace_id, scope_id, valid_from, "
                        "pinned, trust_tier FROM facts "
                        "WHERE id = ? AND (valid_to IS NULL OR valid_to > ?)",
                        (int(supersedes_id), now),
                    ).fetchone()
                    if old is None:
                        raise ValueError(
                            f"fact {supersedes_id} does not exist or is already retired"
                        )
                    same_owner = (
                        str(old["peer_id"] or "") == str(peer_id or "local-user")
                        and str(old["workspace_id"] or "")
                        == str(workspace_id or "hermes")
                    )
                    same_scope = str(old["scope_id"] or "") == str(scope_id or "")
                    if not same_owner or (not same_scope and not allow_scope_move):
                        raise ValueError(
                            f"fact {supersedes_id} belongs to another "
                            "peer/workspace/scope; refusing cross-scope supersede"
                        )
                    if bool(old["pinned"]) and not allow_pinned_override:
                        raise PinnedFactError(
                            f"fact {supersedes_id} is a pinned human rule; "
                            "explicit human authorization is required"
                        )
                    old_id = int(old["id"])

                existing_rows = self._conn.execute(
                    "SELECT f.id, f.pinned, f.trust_tier, f.category, "
                    "o.outcome_status AS existing_outcome_status "
                    "FROM facts f LEFT JOIN fact_outcomes o ON o.fact_id = f.id "
                    "WHERE f.text = ? "
                    "AND (f.valid_to IS NULL OR f.valid_to > ?) "
                    "AND f.peer_id = ? AND f.workspace_id = ? AND f.scope_id = ? "
                    "ORDER BY f.pinned DESC, f.id DESC",
                    (
                        clean,
                        now,
                        str(peer_id or "local-user"),
                        str(workspace_id or "hermes"),
                        str(scope_id or ""),
                    ),
                ).fetchall()
                existing = existing_rows[0] if existing_rows else None
                if existing is not None and old_id is None:
                    existing_id = int(existing["id"])
                    existing_category = str(existing["category"] or "general")
                    existing_outcome_status = str(
                        existing["existing_outcome_status"] or ""
                    )
                    distinct_outcome = bool(
                        outcome_status_norm and existing_category != "outcome"
                    )
                    status_conflict = bool(
                        outcome_status_norm
                        and existing_category == "outcome"
                        and existing_outcome_status != outcome_status_norm
                    )
                    if status_conflict and (
                        bool(existing["pinned"]) and not allow_pinned_override
                        or tier != "human_direct"
                    ):
                        self._conn.rollback()
                        observation = self.add_observation(
                            str(source_session_id or "outcome-review"),
                            clean,
                            event_id=source_event_id,
                            peer_id=peer_id,
                            type="outcome",
                            confidence=confidence_f,
                            trust=trust_f,
                            evidence="outcome status conflict",
                            workspace_id=workspace_id,
                            scope_id=scope_id,
                            conflicts_with=existing_id,
                            conflict_reason=(
                                "outcome status change requires human review: "
                                f"{existing_outcome_status or 'unknown'} -> "
                                f"{outcome_status_norm}"
                            ),
                        )
                        return {
                            "id": existing_id,
                            "status": "pending_conflict",
                            "text": clean,
                            "category": "outcome",
                            "conflicts_with": existing_id,
                            "observation_id": int(observation.get("id") or 0),
                            "outcome_status": outcome_status_norm,
                            "reason": "outcome status change requires human review",
                        }
                    if status_conflict:
                        old = self._conn.execute(
                            "SELECT id, peer_id, workspace_id, scope_id, valid_from, "
                            "pinned, trust_tier FROM facts "
                            "WHERE id = ? AND (valid_to IS NULL OR valid_to > ?)",
                            (existing_id, utc_now()),
                        ).fetchone()
                        if old is not None:
                            old_id = existing_id
                    if not distinct_outcome and not status_conflict:
                        duplicate_cleanup = self._retire_duplicate_facts_locked(
                            [int(row["id"]) for row in existing_rows[1:]],
                            existing_id,
                            reason="exact duplicate consolidation",
                            now=now,
                        )
                        if not bool(existing["pinned"]) or allow_pinned_override:
                            self._conn.execute(
                                "UPDATE facts SET trust = MIN(1.0, trust + 0.02), "
                                "importance = MIN(1.0, importance + 0.01), "
                                "recall_count = recall_count + 1, updated_at = ? "
                                "WHERE id = ?",
                                (now, existing_id),
                            )
                            if outcome_status_norm:
                                self._upsert_fact_outcome_locked(
                                    existing_id,
                                    outcome_status=outcome_status_norm,
                                    evidence_exit_code=exit_code,
                                    evidence_summary=outcome_summary,
                                    verified_by=verifier,
                                    now=now,
                                )
                        self._conn.commit()
                        return {
                            "id": existing_id,
                            "status": "duplicate",
                            "text": clean,
                            "category": existing_category,
                            "pinned": bool(existing["pinned"]),
                            "trust_tier": str(existing["trust_tier"] or tier),
                            "outcome_status": outcome_status_norm or None,
                            "duplicates_retired": duplicate_cleanup["retired"],
                            "duplicates_kept": duplicate_cleanup["skipped"],
                        }

                if old_id is not None and not outcome_status_norm:
                    old_outcome = self._conn.execute(
                        "SELECT outcome_status, evidence_exit_code, "
                        "evidence_summary, verified_by FROM fact_outcomes "
                        "WHERE fact_id = ?",
                        (int(old_id),),
                    ).fetchone()
                    if old_outcome is not None:
                        outcome_status_norm = str(old_outcome["outcome_status"])
                        exit_code = old_outcome["evidence_exit_code"]
                        outcome_summary = str(old_outcome["evidence_summary"] or "")
                        verifier = str(old_outcome["verified_by"] or "")
                        category = "outcome"

                cursor = self._conn.execute(
                    """
                    INSERT INTO facts (
                        category, peer_id, workspace_id, scope_id, text, keywords,
                        importance, confidence, trust, valid_from, valid_to,
                        source_event_id, source, created_at, updated_at,
                        occurred_at, learned_at,
                        trust_tier, pinned, quarantine_reason, source_session_id,
                        recorded_at, superseded_at, supersede_reason,
                        memory_kind, provenance_kind, source_span_start,
                        source_span_end, derived_from
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        category,
                        str(peer_id or "local-user"),
                        str(workspace_id or "hermes"),
                        str(scope_id or ""),
                        clean,
                        keywords_text,
                        importance_f,
                        confidence_f,
                        trust_f,
                        valid_from,
                        valid_to_time or None,
                        source_event_id,
                        source,
                        now,
                        now,
                        str(occurred_at or valid_from),
                        str(learned_at or valid_from),
                        tier,
                        int(bool(pinned)),
                        redact_secrets(str(quarantine_reason or ""))[:500] or None,
                        str(source_session_id or ""),
                        recorded_at,
                        None,
                        effective_reason or None,
                        memory_kind_norm,
                        provenance_norm,
                        span_start,
                        span_end,
                        derived_from_text,
                    ),
                )
                new_id = int(cursor.lastrowid)
                if outcome_status_norm:
                    self._upsert_fact_outcome_locked(
                        new_id,
                        outcome_status=outcome_status_norm,
                        evidence_exit_code=exit_code,
                        evidence_summary=outcome_summary,
                        verified_by=verifier,
                        now=now,
                    )

                if old_id is not None:
                    old_valid_from = str(old["valid_from"] or "")
                    retire_at = (
                        valid_from
                        if valid_from and valid_from >= old_valid_from
                        else now
                    )
                    retired = self._conn.execute(
                        "UPDATE facts SET valid_to = ?, superseded_by = ?, "
                        "supersede_reason = ?, superseded_at = ?, updated_at = ? "
                        "WHERE id = ? AND (valid_to IS NULL OR valid_to > ?)",
                        (
                            retire_at,
                            new_id,
                            effective_reason,
                            recorded_at,
                            now,
                            old_id,
                            now,
                        ),
                    )
                    if retired.rowcount != 1:
                        # A concurrent writer retired the predecessor between
                        # our check and update.  Roll back the successor so
                        # lineage cannot fork.
                        raise ValueError(
                            f"fact {old_id} was superseded concurrently"
                        )
                    # Keep the retired vector: normal recall filters it out via
                    # valid_to, while historical recall can still find it.
                    self._repoint_links_locked(
                        old_id,
                        new_id,
                        retire_at=retire_at,
                        now=now,
                    )

                self._conn.execute(
                    """
                    INSERT INTO fact_history (
                        fact_id, action, old_text, new_text, created_at, metadata
                    ) VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        new_id,
                        "supersede" if old_id is not None else "add",
                        None,
                        clean,
                        now,
                        json.dumps(
                            {
                                "source": redact_secrets(str(source or "")),
                                "supersedes_id": old_id,
                                "reason": effective_reason,
                                "trust_tier": tier,
                                "pinned": bool(pinned),
                                "source_session_id": str(source_session_id or ""),
                            },
                            ensure_ascii=False,
                        ),
                    ),
                )
                self._conn.commit()
            except Exception:
                self._conn.rollback()
                raise

        # Queue background evolution only after the fact write has committed.
        # ``None`` keeps the low-level primitive opt-in for callers without a
        # runtime config (including direct test/TUI calls); production paths
        # pass their config mapping (which may disable evolution).
        if evolution_config is not None:
            enqueue_fact_evolution(
                self,
                new_id,
                config=evolution_config,
                session_id=str(source_session_id or ""),
                scope_id=str(scope_id or ""),
            )

        return {
            "id": new_id,
            "status": "superseded" if old_id is not None else "created",
            "text": clean,
            "category": category,
            "trust_tier": tier,
            "pinned": bool(pinned),
            "memory_kind": memory_kind_norm,
            "provenance_kind": provenance_norm,
            "valid_from": valid_from,
            "valid_to": valid_to_time or None,
            "recorded_at": recorded_at,
            "outcome_status": outcome_status_norm or None,
        }

    def record_fact_history(
        self,
        fact_id: int,
        action: str,
        *,
        old_text: str | None = None,
        new_text: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> int:
        """Append an auditable fact-history row (used by background evolution)."""

        payload = json.dumps(
            _redact_json_value(metadata or {}), ensure_ascii=False
        )
        with self._lock, self._conn:
            cursor = self._conn.execute(
                "INSERT INTO fact_history "
                "(fact_id, action, old_text, new_text, created_at, metadata) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (
                    int(fact_id),
                    str(action or "evolve")[:40],
                    old_text,
                    new_text,
                    utc_now(),
                    payload,
                ),
            )
        return int(cursor.lastrowid)

    def get_fact(
        self,
        fact_id: int,
        *,
        peer_id: str = "",
        workspace_id: str = "",
        scope_id: str = "",
        scope_ids: Sequence[str] | None = None,
        all_scopes: bool = False,
        now: str = "",
    ) -> dict[str, Any] | None:
        sql = f"SELECT * FROM facts WHERE id = ? AND {_active_fact_sql('facts')}"
        params: list[Any] = [int(fact_id), str(now or utc_now())]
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
        if row is None:
            return None
        return self._decorate_outcomes([dict(row)])[0]

    def get_fact_any_state(self, fact_id: int) -> dict[str, Any] | None:
        """Return one fact row regardless of active/retired state."""

        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM facts WHERE id = ?", (int(fact_id),)
            ).fetchone()
        return dict(row) if row is not None else None

    def get_event_text(self, event_id: int) -> str:
        """Return the stored content of one event, or an empty string."""

        with self._lock:
            row = self._conn.execute(
                "SELECT content FROM events WHERE id = ?", (int(event_id),)
            ).fetchone()
        return str(row["content"]) if row is not None and row["content"] else ""

    def fact_ids_for_scope(
        self,
        *,
        peer_id: str = "",
        workspace_id: str = "",
        scope_id: str = "",
        scope_ids: Sequence[str] | None = None,
        all_scopes: bool = False,
        include_superseded: bool = False,
        as_of: str = "",
        belief_as_of: str = "",
        recorded_as_of: str = "",
        limit: int = 100000,
    ) -> list[int]:
        """Return eligible fact ids for pre-truncation semantic filtering."""

        as_of = normalize_temporal_time(as_of, date_end=True) if as_of else ""
        belief_as_of = (
            normalize_temporal_time(
                belief_as_of or recorded_as_of, date_end=True
            )
            if (belief_as_of or recorded_as_of)
            else ""
        )
        sql = "SELECT id FROM facts WHERE 1=1"
        params: list[Any] = []
        visibility_sql, visibility_params = _fact_visibility_predicate(
            "facts",
            include_superseded=include_superseded,
            as_of=as_of,
            belief_as_of=belief_as_of,
        )
        sql += visibility_sql
        params.extend(visibility_params)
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
        params.append(max(1, int(limit)))
        with self._lock:
            rows = self._conn.execute(sql, tuple(params)).fetchall()
        return [int(row["id"]) for row in rows]

    def conflict_candidate_rows(
        self,
        text: Any,
        *,
        category: str = "general",
        peer_id: str = "local-user",
        workspace_id: str = "hermes",
        scope_id: str = "",
        lexical_limit: int = 200,
        recent_limit: int = 200,
    ) -> list[dict[str, Any]]:
        """Narrow conflict targets without scanning the oldest 1,000 rows.

        FTS provides lexical candidates, while a bounded newest-first window
        keeps recently created single-slot facts visible even when a database
        contains thousands of older active facts.
        """

        terms = query_terms(text)
        rows: list[dict[str, Any]] = []
        if terms:
            try:
                lexical = self._fts_search(
                    terms,
                    limit=max(1, int(lexical_limit)),
                    category=category if category in CATEGORIES else None,
                    peer_id=peer_id,
                    workspace_id=workspace_id,
                    scope_ids=[str(scope_id or "")],
                    include_superseded=False,
                )
            except sqlite3.OperationalError:
                lexical = self._like_search(
                    terms,
                    limit=max(1, int(lexical_limit)),
                    category=category if category in CATEGORIES else None,
                    peer_id=peer_id,
                    workspace_id=workspace_id,
                    scope_ids=[str(scope_id or "")],
                    include_superseded=False,
                )
            rows.extend(dict(row) for row in lexical)
        recent_sql = (
            "SELECT id, category, peer_id, workspace_id, scope_id, text, keywords, "
            "importance, confidence, trust, source, valid_to, superseded_by, "
            "supersede_reason, created_at, updated_at, last_recalled_at, "
            "recall_count, trust_tier, pinned, memory_kind, provenance_kind "
            "FROM facts WHERE (valid_to IS NULL OR valid_to > ?)"
        )
        params: list[Any] = [utc_now()]
        if category in CATEGORIES:
            recent_sql += " AND category = ?"
            params.append(category)
        if peer_id:
            recent_sql += " AND peer_id = ?"
            params.append(str(peer_id))
        if workspace_id:
            recent_sql += " AND workspace_id = ?"
            params.append(str(workspace_id))
        recent_sql += " AND scope_id = ? ORDER BY id DESC LIMIT ?"
        params.extend([str(scope_id or ""), max(1, int(recent_limit))])
        with self._lock:
            recent = self._conn.execute(recent_sql, tuple(params)).fetchall()
        rows.extend(dict(row) for row in recent)
        seen: set[int] = set()
        result: list[dict[str, Any]] = []
        for row in rows:
            fact_id = int(row.get("id") or 0)
            if not fact_id or fact_id in seen:
                continue
            seen.add(fact_id)
            result.append(row)
        return result

    def conflict_boundary_rows(
        self,
        text: Any,
        *,
        category: str = "general",
        peer_id: str = "local-user",
        workspace_id: str = "hermes",
        scope_id: str = "",
        lexical_limit: int = 200,
        recent_limit: int = 200,
    ) -> list[dict[str, Any]]:
        """Return cross-scope/category conflict candidates for review.

        The exact scope/category is deliberately not filtered here: callers
        remove same-boundary rows after inspecting each candidate.  Keeping the
        query broad lets a scoped write notice a conflicting value in another
        project without ever auto-superseding it.
        """

        del category, scope_id  # compatibility is decided by ConflictDetector
        terms = query_terms(text)
        rows: list[dict[str, Any]] = []
        if terms:
            try:
                lexical = self._fts_search(
                    terms,
                    limit=max(1, int(lexical_limit)),
                    category=None,
                    peer_id=peer_id,
                    workspace_id=workspace_id,
                    all_scopes=True,
                    include_superseded=False,
                )
            except sqlite3.OperationalError:
                lexical = self._like_search(
                    terms,
                    limit=max(1, int(lexical_limit)),
                    category=None,
                    peer_id=peer_id,
                    workspace_id=workspace_id,
                    all_scopes=True,
                    include_superseded=False,
                )
            rows.extend(dict(row) for row in lexical)
        recent_sql = (
            "SELECT id, category, peer_id, workspace_id, scope_id, text, keywords, "
            "importance, confidence, trust, source, valid_to, superseded_by, "
            "supersede_reason, created_at, updated_at, last_recalled_at, "
            "recall_count, trust_tier, pinned, memory_kind, provenance_kind "
            "FROM facts WHERE (valid_to IS NULL OR valid_to > ?)"
        )
        params: list[Any] = [utc_now()]
        if peer_id:
            recent_sql += " AND peer_id = ?"
            params.append(str(peer_id))
        if workspace_id:
            recent_sql += " AND workspace_id = ?"
            params.append(str(workspace_id))
        recent_sql += " ORDER BY id DESC LIMIT ?"
        params.append(max(1, int(recent_limit)))
        with self._lock:
            recent = self._conn.execute(recent_sql, tuple(params)).fetchall()
        rows.extend(dict(row) for row in recent)
        seen: set[int] = set()
        result: list[dict[str, Any]] = []
        for row in rows:
            fact_id = int(row.get("id") or 0)
            if not fact_id or fact_id in seen:
                continue
            seen.add(fact_id)
            result.append(row)
        return result

    def find_active_by_text(
        self,
        text: Any,
        *,
        peer_id: str = "",
        workspace_id: str = "",
        scope_id: str = "",
    ) -> int | None:
        clean = normalize_text(text)
        if not clean:
            return None
        sql = (
            "SELECT id FROM facts WHERE text = ? "
            "AND (valid_to IS NULL OR valid_to > ?)"
        )
        params: list[Any] = [clean, utc_now()]
        if peer_id:
            sql += " AND peer_id = ?"
            params.append(peer_id)
        if workspace_id:
            sql += " AND workspace_id = ?"
            params.append(workspace_id)
        if scope_id:
            sql += " AND scope_id = ?"
            params.append(scope_id)
        sql += " ORDER BY id DESC LIMIT 1"
        with self._lock:
            row = self._conn.execute(sql, tuple(params)).fetchone()
        return int(row["id"]) if row is not None else None

    def find_event_id(
        self, session_id: str, turn_id: str, role: str = "user"
    ) -> int | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT id FROM events WHERE session_id = ? AND turn_id = ? "
                "AND role = ? ORDER BY id LIMIT 1",
                (str(session_id or ""), str(turn_id or ""), str(role or "user")),
            ).fetchone()
        return int(row["id"]) if row is not None else None

    def find_exact_active_facts(
        self,
        text: Any,
        *,
        peer_id: str = "local-user",
        workspace_id: str = "hermes",
        scope_id: str = "",
        now: str = "",
    ) -> list[int]:
        """Return active fact ids whose normalized text matches exactly.

        Matching is scoped to the same peer/workspace/scope boundary as
        :meth:`add_fact` so a global observation never matches a project fact.
        """

        clean = normalize_text(text)
        if not clean:
            return []
        current = str(now or utc_now())
        sql = (
            "SELECT f.id FROM facts f WHERE f.text = ? AND "
            f"{_active_fact_sql('f')} AND f.superseded_by IS NULL "
            "AND f.peer_id = ? AND f.workspace_id = ? AND f.scope_id = ? "
            "ORDER BY f.pinned DESC, f.id DESC"
        )
        params = (
            clean,
            current,
            str(peer_id or "local-user"),
            str(workspace_id or "hermes"),
            str(scope_id or ""),
        )
        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()
        return [int(row["id"]) for row in rows]

    def find_similar_fact(
        self,
        text: Any,
        *,
        threshold: float = 0.8,
        peer_id: str = "local-user",
        workspace_id: str = "hermes",
        scope_id: str = "",
        scope_ids: Sequence[str] | None = None,
        all_scopes: bool = False,
    ) -> dict[str, Any] | None:
        def content_terms(value: Any) -> set[str]:
            terms = set(query_terms(value, 30))
            # Built-in memory often writes "User ..." while user turns say
            # "aku ..."; ignore those leading identity words when comparing.
            terms.discard("user")
            terms.discard("user")
            # query_terms drops common negation words as stopwords. Keep them
            # as markers so "suka" and "tidak suka" are not treated as equal.
            for raw in re.findall(r"[a-z0-9_]+", str(value or "").lower()):
                if raw in _NEGATIONS:
                    terms.add(f"neg:{raw}")
            return terms

        terms = content_terms(text)
        if not terms:
            return None
        threshold = max(0.5, min(1.0, float(threshold)))
        sql = (
            "SELECT id, text, category FROM facts "
            "WHERE (valid_to IS NULL OR valid_to > ?) "
            "AND peer_id = ? AND workspace_id = ?"
        )
        params: list[Any] = [
            utc_now(),
            str(peer_id or "local-user"),
            str(workspace_id or "hermes"),
        ]
        if scope_ids is None and not all_scopes:
            sql += " AND scope_id = ?"
            params.append(str(scope_id or ""))
        else:
            scope_sql, scope_params = _scope_predicate(
                "scope_id",
                scope_id=scope_id,
                scope_ids=scope_ids,
                all_scopes=all_scopes,
            )
            sql += scope_sql
            params.extend(scope_params)
        sql += " ORDER BY id DESC LIMIT 500"
        with self._lock:
            rows = self._conn.execute(sql, tuple(params)).fetchall()
        for row in rows:
            other = content_terms(row["text"])
            if not other:
                continue
            union = terms | other
            score = len(terms & other) / len(union) if union else 0.0
            if score >= threshold:
                return {
                    "id": int(row["id"]),
                    "text": row["text"],
                    "category": row["category"],
                    "similarity": round(score, 3),
                }
        return None

    def source_event_is_shared(self, fact_id: int) -> bool:
        """True when another fact still cites this fact's source event."""

        with self._lock:
            row = self._conn.execute(
                "SELECT source_event_id FROM facts WHERE id = ?",
                (int(fact_id),),
            ).fetchone()
            if row is None or row["source_event_id"] is None:
                return False
            event_id = int(row["source_event_id"])
            count = self._conn.execute(
                "SELECT COUNT(*) AS n FROM facts "
                "WHERE source_event_id = ? AND id <> ?",
                (event_id, int(fact_id)),
            ).fetchone()["n"]
        return int(count) > 0

    def forget_fact(
        self,
        fact_id: int,
        *,
        hard: bool = False,
        reason: str = "forget",
        actor: str = "",
        stale_only: bool = False,
        history_action: str = "forget",
        supersede_reason: str = "",
        peer_id: str = "",
        workspace_id: str = "",
        scope_id: str = "",
        scope_ids: Sequence[str] | None = None,
        all_scopes: bool = False,
        allow_pinned_override: bool = False,
        purge_source: bool = False,
    ) -> dict[str, Any]:
        if stale_only and hard:
            raise ValueError("stale_only archival requires hard=False")
        now = utc_now()
        sql = (
            "SELECT id, text, pinned, source_event_id, category, "
            "recall_count, importance, created_at, valid_to, superseded_by "
            "FROM facts WHERE id = ?"
        )
        params: list[Any] = [int(fact_id)]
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
        with self._lock, self._conn:
            if stale_only:
                # Serialize the stale re-check and soft archive update so a
                # concurrent writer cannot change eligibility between them.
                self._conn.execute("BEGIN IMMEDIATE")
            row = self._conn.execute(sql, tuple(params)).fetchone()
            if row is None:
                return {"status": "not_found", "id": int(fact_id)}
            if stale_only:
                row_data = dict(row)
                if bool(row["pinned"]):
                    return {
                        "status": "skipped",
                        "id": int(fact_id),
                        "reason": "pinned",
                    }
                if not fact_is_active(row_data, now=now):
                    return {
                        "status": "skipped",
                        "id": int(fact_id),
                        "reason": "not_active",
                    }
                skip_reason = stale_skip_reason(row_data, now=now)
                if skip_reason:
                    return {
                        "status": "skipped",
                        "id": int(fact_id),
                        "reason": skip_reason,
                    }
            if bool(row["pinned"]) and not allow_pinned_override:
                raise PinnedFactError(
                    f"fact {fact_id} is a pinned human rule; "
                    "explicit human authorization is required"
                )

            fact_text = str(row["text"] or "")
            if hard:
                purged = self._purge_fact_locked(
                    int(fact_id),
                    source_event_id=(
                        int(row["source_event_id"])
                        if row["source_event_id"] is not None
                        else None
                    ),
                    purge_source=bool(purge_source),
                )
                result: dict[str, Any] = {
                    "status": "hard_deleted",
                    "id": int(fact_id),
                    "text": fact_text,
                }
                if purge_source:
                    result["purged"] = purged
                result["source_event_id"] = (
                    int(row["source_event_id"])
                    if row["source_event_id"] is not None
                    else None
                )
                event_id = result["source_event_id"]
                if event_id is not None:
                    retained = self._conn.execute(
                        "SELECT 1 FROM events WHERE id = ?", (int(event_id),)
                    ).fetchone()
                    shared = self._conn.execute(
                        "SELECT COUNT(*) AS n FROM facts WHERE source_event_id = ?",
                        (int(event_id),),
                    ).fetchone()["n"]
                    result["source_event_retained"] = retained is not None
                    result["source_event_shared"] = int(shared) > 0
                    result["source_event_redacted"] = bool(
                        purged.get("events_redacted", 0)
                    )
                    result["source_event_purged"] = retained is None
                else:
                    result["source_event_retained"] = False
                    result["source_event_shared"] = False
                    result["source_event_redacted"] = False
                    result["source_event_purged"] = False
                return result

            if supersede_reason:
                self._conn.execute(
                    "UPDATE facts SET valid_to = ?, updated_at = ?, "
                    "supersede_reason = ? "
                    "WHERE id = ? AND (valid_to IS NULL OR valid_to > ?)",
                    (
                        now,
                        now,
                        redact_secrets(str(supersede_reason))[:500],
                        int(fact_id),
                        utc_now(),
                    ),
                )
            else:
                self._conn.execute(
                    "UPDATE facts SET valid_to = ?, updated_at = ?, "
                    "supersede_reason = CASE WHEN supersede_reason = ? "
                    "THEN NULL ELSE supersede_reason END "
                    "WHERE id = ? AND (valid_to IS NULL OR valid_to > ?)",
                    (now, now, EXPIRY_REASON, int(fact_id), utc_now()),
                )
            self._conn.execute(
                "DELETE FROM embeddings WHERE owner_type = 'fact' AND owner_id = ?",
                (str(int(fact_id)),),
            )
            bump_embedding_cache_epoch(self._conn)
            metadata: dict[str, Any] = {
                "reason": redact_secrets(str(reason or ""))
            }
            actor_text = redact_secrets(str(actor or "")).strip()
            if actor_text:
                metadata["actor"] = actor_text
            self._conn.execute(
                """
                INSERT INTO fact_history (
                    fact_id, action, old_text, new_text, created_at, metadata
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    int(fact_id),
                    str(history_action or "forget")[:40],
                    row["text"],
                    None,
                    now,
                    json.dumps(metadata, ensure_ascii=False),
                ),
            )
        return {
            "status": "forgotten",
            "id": int(fact_id),
            "text": fact_text,
        }

    def reinforce_fact(
        self,
        fact_id: int,
        *,
        importance_bump: float = 0.02,
        trust_bump: float = 0.0,
        confidence_bump: float = 0.0,
        peer_id: str = "",
        workspace_id: str = "",
        scope_id: str = "",
        allow_pinned_override: bool = False,
    ) -> dict[str, Any]:
        """Record another explicit user mention without creating a duplicate."""
        now = utc_now()
        sql = (
            "SELECT id, importance, trust, confidence, recall_count, pinned "
            "FROM facts WHERE id = ? AND (valid_to IS NULL OR valid_to > ?)"
        )
        params: list[Any] = [int(fact_id), utc_now()]
        if peer_id:
            sql += " AND peer_id = ?"
            params.append(str(peer_id))
        if workspace_id:
            sql += " AND workspace_id = ?"
            params.append(str(workspace_id))
        if scope_id:
            sql += " AND scope_id = ?"
            params.append(str(scope_id))
        with self._lock, self._conn:
            row = self._conn.execute(sql, tuple(params)).fetchone()
            if row is None:
                return {"status": "not_found", "id": int(fact_id)}
            if bool(row["pinned"]) and not allow_pinned_override:
                return {
                    "status": "pinned",
                    "id": int(fact_id),
                    "reason": "pinned human rule is not modified automatically",
                }
            importance = min(
                1.0,
                max(0.0, float(row["importance"] or 0.0))
                + max(0.0, float(importance_bump)),
            )
            trust = min(
                1.0,
                max(0.0, float(row["trust"] or 0.0))
                + max(0.0, float(trust_bump)),
            )
            confidence = min(
                1.0,
                max(0.0, float(row["confidence"] or 0.0))
                + max(0.0, float(confidence_bump)),
            )
            self._conn.execute(
                "UPDATE facts SET importance = ?, trust = ?, confidence = ?, "
                "recall_count = recall_count + 1, updated_at = ? WHERE id = ?",
                (importance, trust, confidence, now, int(fact_id)),
            )
            updated = self._conn.execute(
                "SELECT id, importance, trust, confidence, recall_count "
                "FROM facts WHERE id = ?",
                (int(fact_id),),
            ).fetchone()
        return {
            "status": "reinforced",
            "id": int(updated["id"]),
            "importance": float(updated["importance"] or 0.0),
            "trust": float(updated["trust"] or 0.0),
            "confidence": float(updated["confidence"] or 0.0),
            "recall_count": int(updated["recall_count"] or 0),
        }

    def list_superseded_facts(
        self,
        *,
        limit: int = 10,
        peer_id: str = "",
        workspace_id: str = "",
        scope_id: str = "",
        scope_ids: Sequence[str] | None = None,
        all_scopes: bool = False,
    ) -> list[dict[str, Any]]:
        """Return retired facts for explicit historical/temporal recall."""

        limit = max(1, min(int(limit), 100))
        sql = (
            "SELECT id, category, peer_id, workspace_id, scope_id, text, keywords, "
            "importance, confidence, trust, trust_tier, pinned, source, valid_from, "
            "valid_to, superseded_by, supersede_reason, recorded_at, superseded_at, "
            "source_event_id, source_session_id, created_at, updated_at, "
            "last_recalled_at, recall_count, memory_kind, provenance_kind, "
            "source_span_start, source_span_end, derived_from "
            "FROM facts WHERE valid_to IS NOT NULL "
            "AND superseded_by IS NOT NULL"
        )
        params: list[Any] = []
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
        sql += " ORDER BY valid_to DESC, id DESC LIMIT ?"
        params.append(limit)
        with self._lock:
            rows = self._conn.execute(sql, tuple(params)).fetchall()
        return [dict(row) for row in rows]

    def set_fact_pinned(
        self,
        fact_id: int,
        pinned: bool,
        *,
        peer_id: str = "",
        trust_tier: str | None = None,
        reason: str = "human pin toggle",
    ) -> dict[str, Any]:
        """Explicit human-only pin/unpin surface."""

        tier = normalize_trust_tier(trust_tier) if trust_tier is not None else None
        now = utc_now()
        sql = (
            "SELECT id, pinned, trust_tier FROM facts "
            "WHERE id = ? AND (valid_to IS NULL OR valid_to > ?)"
        )
        params: list[Any] = [int(fact_id), now]
        if peer_id:
            sql += " AND peer_id = ?"
            params.append(str(peer_id))
        with self._lock, self._conn:
            row = self._conn.execute(sql, tuple(params)).fetchone()
            if row is None:
                return {"status": "not_found", "id": int(fact_id)}
            new_tier = tier or str(row["trust_tier"] or "human_direct")
            if pinned:
                new_tier = tier or "human_direct"
            self._conn.execute(
                "UPDATE facts SET pinned = ?, trust_tier = ?, updated_at = ? "
                "WHERE id = ?",
                (int(bool(pinned)), new_tier, now, int(fact_id)),
            )
            self._conn.execute(
                "INSERT INTO fact_history "
                "(fact_id, action, old_text, new_text, created_at, metadata) "
                "VALUES (?, ?, NULL, NULL, ?, ?)",
                (
                    int(fact_id),
                    "pin" if pinned else "unpin",
                    now,
                    json.dumps(
                        {
                            "reason": redact_secrets(str(reason or ""))[:300],
                            "trust_tier": new_tier,
                        },
                        ensure_ascii=False,
                    ),
                ),
            )
        return {
            "status": "pinned" if pinned else "unpinned",
            "id": int(fact_id),
            "pinned": bool(pinned),
            "trust_tier": new_tier,
        }

    def restore_fact(
        self,
        fact_id: int,
        *,
        peer_id: str = "",
        workspace_id: str = "",
        scope_id: str = "",
        scope_ids: Sequence[str] | None = None,
        all_scopes: bool = False,
        embed_fact: Callable[[int, str], Any] | None = None,
    ) -> dict[str, Any]:
        """Restore a soft-deleted fact and optionally queue a fresh vector.

        Only true Trash rows (``valid_to IS NOT NULL`` and no successor) are
        eligible; superseded lineage must go through un-supersede instead.
        """
        now = utc_now()
        sql = (
            "SELECT id, text FROM facts WHERE id = ? AND valid_to IS NOT NULL "
            "AND superseded_by IS NULL "
            "AND COALESCE(supersede_reason, '') <> 'valid_to_expiry'"
        )
        params: list[Any] = [int(fact_id)]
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
        text = ""
        with self._lock, self._conn:
            row = self._conn.execute(sql, tuple(params)).fetchone()
            if row is None:
                return {"status": "not_found", "id": int(fact_id)}
            text = str(row["text"] or "")
            self._conn.execute(
                "UPDATE facts SET valid_to = NULL, superseded_by = NULL, "
                "supersede_reason = NULL, superseded_at = NULL, "
                "updated_at = ? WHERE id = ?",
                (now, int(fact_id)),
            )
            self._conn.execute(
                """INSERT INTO fact_history (
                    fact_id, action, old_text, new_text, created_at, metadata
                ) VALUES (?, ?, ?, ?, ?, ?)""",
                (
                    int(fact_id),
                    "restore",
                    None,
                    text,
                    now,
                    json.dumps({"source": "restore"}, ensure_ascii=False),
                ),
            )
        embedding_queued = False
        if embed_fact is not None and text:
            try:
                queued = embed_fact(int(fact_id), text)
                embedding_queued = queued is not False
            except Exception:
                logger.debug(
                    "local-memory: restored fact embedding failed",
                    exc_info=True,
                )
        return {
            "status": "restored",
            "id": int(fact_id),
            "text": text,
            "needs_embedding": not embedding_queued,
            "embedding_queued": embedding_queued,
        }

    def add_observation(
        self,
        session_id: str,
        text: Any,
        *,
        event_id: int | None = None,
        peer_id: str = "local-user",
        type: str = "general",
        confidence: Any = 0.7,
        trust: Any = 0.7,
        evidence: str = "",
        model: str = "",
        prompt_version: str = "",
        workspace_id: str = "hermes",
        scope_id: str = "",
        conflicts_with: int | None = None,
        conflict_reason: str = "",
        quarantine_reason: str = "",
        valid_to: Any = "",
        memory_kind: str = "",
    ) -> dict[str, Any]:
        clean = redact_for_storage(text, field="observation text")
        if not clean:
            raise ValueError("observation text is empty")
        quarantine = redact_secrets(str(quarantine_reason or ""))[:500]
        if not quarantine:
            verdict = _guard_verdict(clean, DEFAULT_TRUST_TIER)
            if verdict is not None:
                quarantine = verdict.reason
        valid_to_time = ""
        if str(valid_to or "").strip():
            valid_to_time = normalize_temporal_time(valid_to)
        memory_kind_norm = (
            normalize_memory_kind(memory_kind)
            if str(memory_kind or "").strip()
            else ""
        )
        now = utc_now()
        with self._lock, self._conn:
            cursor = self._conn.execute(
                """
                INSERT INTO observations (
                    session_id, event_id, peer_id, workspace_id, scope_id, text,
                    type, confidence, trust, evidence, status, model, prompt_version,
                    resolved_fact_id, conflicts_with, conflict_reason,
                    quarantine_reason, valid_to, created_at, updated_at, memory_kind
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'candidate', ?, ?, NULL,
                          ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    str(session_id or ""),
                    int(event_id) if event_id is not None else None,
                    str(peer_id or "local-user"),
                    str(workspace_id or "hermes"),
                    str(scope_id or ""),
                    clean,
                    str(type or "general"),
                    _clamp(confidence, 0.0, 1.0, 0.7),
                    _clamp(trust, 0.0, 1.0, 0.7),
                    redact_secrets(normalize_text(evidence)),
                    str(model or ""),
                    str(prompt_version or ""),
                    int(conflicts_with) if conflicts_with is not None else None,
                    redact_secrets(str(conflict_reason or ""))[:500],
                    quarantine or None,
                    valid_to_time or None,
                    now,
                    now,
                    memory_kind_norm,
                ),
            )
        return {
            "id": int(cursor.lastrowid),
            "status": "candidate",
            "session_id": str(session_id or ""),
            "event_id": int(event_id) if event_id is not None else None,
            "peer_id": str(peer_id or "local-user"),
            "workspace_id": str(workspace_id or "hermes"),
            "scope_id": str(scope_id or ""),
            "text": clean,
            "type": str(type or "general"),
            "confidence": _clamp(confidence, 0.0, 1.0, 0.7),
            "trust": _clamp(trust, 0.0, 1.0, 0.7),
            "evidence": normalize_text(evidence),
            "conflicts_with": int(conflicts_with) if conflicts_with is not None else None,
            "conflict_reason": redact_secrets(str(conflict_reason or ""))[:500],
            "quarantine_reason": quarantine,
            "valid_to": valid_to_time or None,
            "memory_kind": memory_kind_norm,
        }

    def get_observation(
        self,
        observation_id: int,
        *,
        peer_id: str = "",
        workspace_id: str = "",
        scope_id: str = "",
        scope_ids: Sequence[str] | None = None,
        all_scopes: bool = False,
    ) -> dict[str, Any] | None:
        sql = "SELECT * FROM observations WHERE id = ?"
        params: list[Any] = [int(observation_id)]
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
        return dict(row) if row is not None else None

    def list_observations(
        self,
        *,
        status: str = "",
        limit: int = 50,
        peer_id: str = "",
        workspace_id: str = "",
        scope_id: str = "",
        scope_ids: Sequence[str] | None = None,
        all_scopes: bool = False,
        before_id: int | None = None,
    ) -> list[dict[str, Any]]:
        limit = max(1, min(int(limit), MAX_LIST_LIMIT))
        sql = "SELECT * FROM observations WHERE 1=1"
        params: list[Any] = []
        if status:
            sql += " AND status = ?"
            params.append(str(status))
        if before_id is not None:
            sql += " AND id < ?"
            params.append(int(before_id))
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
        return [dict(row) for row in rows]

    def count_observations(
        self,
        *,
        status: str = "",
        peer_id: str = "",
        workspace_id: str = "",
        scope_id: str = "",
        scope_ids: Sequence[str] | None = None,
        all_scopes: bool = False,
    ) -> int:
        """Count observations with the same filters as ``list_observations``."""

        sql = "SELECT COUNT(*) AS n FROM observations WHERE 1=1"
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

    def list_conflicting_observations(
        self,
        *,
        status: str = "candidate",
        peer_id: str = "",
        workspace_id: str = "",
        scope_id: str = "",
        scope_ids: Sequence[str] | None = None,
        all_scopes: bool = False,
        limit: int = 0,
        order: str = "asc",
    ) -> list[dict[str, Any]]:
        """Return every observation carrying a conflict annotation."""

        sql = (
            "SELECT * FROM observations WHERE conflicts_with IS NOT NULL "
            "AND status = ?"
        )
        params: list[Any] = [str(status or "candidate")]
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
        sql += (
            " ORDER BY id DESC"
            if str(order or "").strip().lower() == "desc"
            else " ORDER BY id"
        )
        if int(limit or 0) > 0:
            sql += " LIMIT ?"
            params.append(max(1, min(int(limit), MAX_LIST_LIMIT)))
        with self._lock:
            rows = self._conn.execute(sql, tuple(params)).fetchall()
        return [dict(row) for row in rows]

    def candidate_observation_exists(
        self,
        text: str,
        *,
        conflicts_with: int,
        workspace_id: str = "",
        scope_id: str = "",
    ) -> bool:
        sql = (
            "SELECT 1 FROM observations WHERE status = 'candidate' "
            "AND conflicts_with = ? AND text = ?"
        )
        params: list[Any] = [int(conflicts_with), str(text or "")]
        if workspace_id:
            sql += " AND workspace_id = ?"
            params.append(str(workspace_id))
        sql += " AND scope_id = ?"
        params.append(str(scope_id or ""))
        with self._lock:
            row = self._conn.execute(sql + " LIMIT 1", tuple(params)).fetchone()
        return row is not None

    def annotate_observation_quarantine(
        self, observation_id: int, reason: str
    ) -> dict[str, Any]:
        with self._lock, self._conn:
            self._conn.execute(
                "UPDATE observations SET quarantine_reason = ?, updated_at = ? "
                "WHERE id = ?",
                (
                    redact_secrets(str(reason or ""))[:500] or None,
                    utc_now(),
                    int(observation_id),
                ),
            )
        return {
            "status": "quarantined",
            "id": int(observation_id),
            "quarantine_reason": redact_secrets(str(reason or ""))[:500],
        }

    def resolve_observation(
        self,
        observation_id: int,
        status: str,
        *,
        resolved_fact_id: int | None = None,
        resolved_by: str = "",
        resolution_reason: str = "",
    ) -> dict[str, Any]:
        allowed = {"candidate", "accepted", "rejected", "resolved"}
        status = status if status in allowed else "candidate"
        now = utc_now()
        with self._lock, self._conn:
            observation = self._conn.execute(
                "SELECT status, conflicts_with FROM observations WHERE id = ?",
                (int(observation_id),),
            ).fetchone()
            terminal = {"accepted", "rejected", "resolved"}
            if (
                observation is not None
                and str(observation["status"] or "") in terminal
                and status in terminal
            ):
                # One resolution row per approval: a stale UI row or repeated
                # resolve must not write a second audit row for the same
                # observation.
                return {
                    "status": str(observation["status"] or status),
                    "id": int(observation_id),
                    "resolved_at": None,
                    "resolved_by": str(resolved_by or "") or None,
                    "resolution_reason": str(resolution_reason or "") or None,
                    "idempotent": True,
                }
            self._conn.execute(
                "UPDATE observations SET status = ?, resolved_fact_id = ?, "
                "resolved_at = ?, resolved_by = ?, resolution_reason = ?, "
                "updated_at = ? WHERE id = ?",
                (
                    status,
                    int(resolved_fact_id) if resolved_fact_id is not None else None,
                    now if status in {"accepted", "rejected", "resolved"} else None,
                    str(resolved_by or "")[:120] or None,
                    str(resolution_reason or "")[:500] or None,
                    now,
                    int(observation_id),
                ),
            )
            conflict_id = (
                observation["conflicts_with"] if observation is not None else None
            )
            if conflict_id is not None and status in {"accepted", "rejected", "resolved"}:
                # A rejection has no winning fact: keep fact_id NULL and record
                # the rejected target in conflicting_fact_id.  Falling back to
                # the target for fact_id (the historical behavior) wrote a
                # self-pair that made the audit row meaningless.
                if status == "rejected":
                    resolution_fact_id: int | None = None
                else:
                    resolution_fact_id = int(
                        resolved_fact_id
                        if resolved_fact_id is not None
                        else conflict_id
                    )
                self._conn.execute(
                    """
                    INSERT INTO conflict_resolutions (
                        fact_id, conflicting_fact_id, resolution, reason,
                        resolved_by, resolved_at, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        resolution_fact_id,
                        int(conflict_id),
                        status,
                        str(resolution_reason or "")[:1000],
                        str(resolved_by or "local-user")[:120],
                        now,
                        now,
                    ),
                )
        return {
            "status": status,
            "id": int(observation_id),
            "resolved_at": now if status in {"accepted", "rejected", "resolved"} else None,
            "resolved_by": str(resolved_by or "") or None,
            "resolution_reason": str(resolution_reason or "") or None,
        }

    def merge_pending_observation(
        self,
        observation_id: int,
        merged_text: Any,
        actor: str = "cli-review",
        *,
        dry_run: bool = False,
        evolution_config: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Merge one pending observation into a new fact and retire its target.

        ``merged_text`` is supplied by the caller and is never generated or
        rewritten.  Dry-run validates and returns the proposed fact and writes
        without touching the database.  Apply performs the fact insert, target
        supersede, link repoint, observation resolution, and exactly one
        ``conflict_resolutions`` row in a single transaction; any error rolls
        the whole merge back.
        """

        numeric_observation_id = int(observation_id)
        raw_text = str(merged_text or "")
        if not raw_text.strip():
            return {
                "ok": False,
                "status": "rejected",
                "dry_run": bool(dry_run),
                "applied": False,
                "observation_id": numeric_observation_id,
                "reason": "merged text is empty",
            }
        try:
            clean = redact_for_storage(raw_text, field="fact text")
        except ValueError as exc:
            return {
                "ok": False,
                "status": "rejected",
                "dry_run": bool(dry_run),
                "applied": False,
                "observation_id": numeric_observation_id,
                "reason": str(exc),
            }
        if not clean:
            return {
                "ok": False,
                "status": "rejected",
                "dry_run": bool(dry_run),
                "applied": False,
                "observation_id": numeric_observation_id,
                "reason": "merged text is empty",
            }
        collapsed = " ".join(
            normalize_unicode_text(raw_text).replace("\x00", "").split()
        )
        if len(collapsed) > MAX_FACT_CHARS:
            return {
                "ok": False,
                "status": "rejected",
                "dry_run": bool(dry_run),
                "applied": False,
                "observation_id": numeric_observation_id,
                "reason": (
                    "merged text exceeds maximum fact length "
                    f"({MAX_FACT_CHARS} characters)"
                ),
            }

        observation = self.get_observation(numeric_observation_id)
        if observation is None:
            return {
                "ok": False,
                "status": "not_found",
                "dry_run": bool(dry_run),
                "applied": False,
                "observation_id": numeric_observation_id,
                "reason": "observation not found",
            }
        if str(observation.get("status") or "") != "candidate":
            return {
                "ok": False,
                "status": "skipped",
                "dry_run": bool(dry_run),
                "applied": False,
                "observation_id": numeric_observation_id,
                "reason": f"observation status is {observation.get('status')}",
            }
        target_raw = observation.get("conflicts_with")
        if target_raw in (None, "", 0, "0"):
            return {
                "ok": False,
                "status": "rejected",
                "dry_run": bool(dry_run),
                "applied": False,
                "observation_id": numeric_observation_id,
                "reason": "observation has no active conflict target to merge",
            }
        target_id = int(target_raw)
        obs_peer = str(observation.get("peer_id") or "local-user")
        obs_workspace = str(observation.get("workspace_id") or "hermes")
        obs_scope = str(observation.get("scope_id") or "")
        actor_name = str(actor or "cli-review")[:120] or "cli-review"
        now = utc_now()
        target = self.get_fact_any_state(target_id)
        if target is None or not fact_is_active(target, now=now):
            return {
                "ok": False,
                "status": "rejected",
                "dry_run": bool(dry_run),
                "applied": False,
                "observation_id": numeric_observation_id,
                "target_fact_id": target_id,
                "reason": "conflict target is missing or retired",
            }
        active_target = self.get_fact(
            target_id,
            workspace_id=obs_workspace,
            scope_ids=[obs_scope],
            now=now,
        )
        if (
            active_target is None
            or str(active_target.get("peer_id") or "local-user") != obs_peer
        ):
            return {
                "ok": False,
                "status": "rejected",
                "dry_run": bool(dry_run),
                "applied": False,
                "observation_id": numeric_observation_id,
                "target_fact_id": target_id,
                "reason": "conflict target is not active in the observation scope",
            }
        target = active_target
        category = str(target.get("category") or "general")
        source_event_id = (
            observation.get("event_id")
            if observation.get("event_id") is not None
            else target.get("source_event_id")
        )
        source_session_id = str(
            observation.get("session_id")
            or target.get("source_session_id")
            or ""
        )
        proposal: dict[str, Any] = {
            "text": clean,
            "category": category,
            "peer_id": obs_peer,
            "workspace_id": obs_workspace,
            "scope_id": obs_scope,
            "keywords": " ".join(
                dict.fromkeys(derive_keywords(clean, category))
            ),
            "importance": _clamp(target.get("importance"), 0.0, 1.0, 0.6),
            "confidence": _clamp(target.get("confidence"), 0.0, 1.0, 0.7),
            "trust": _clamp(target.get("trust"), 0.0, 1.0, 0.7),
            "source": "review-merge",
            "source_event_id": (
                int(source_event_id) if source_event_id is not None else None
            ),
            "source_session_id": source_session_id,
            "trust_tier": "human_direct",
            "pinned": bool(target.get("pinned")),
            "valid_to": observation.get("valid_to") or target.get("valid_to"),
            "supersedes_id": target_id,
            "memory_kind": (
                normalize_memory_kind(observation.get("memory_kind"))
                if str(observation.get("memory_kind") or "").strip()
                else normalize_memory_kind(
                    target.get("memory_kind"), default=memory_kind_for_category(category)
                )
            ),
            "provenance_kind": provenance_kind_for_source("review-merge"),
        }
        merge_reason = "merged in review"

        def build_writes(new_fact_id: int | None) -> list[dict[str, Any]]:
            return [
                {
                    "table": "facts",
                    "action": "insert",
                    "fact_id": new_fact_id,
                    "text": clean,
                    "supersedes_id": target_id,
                    "source_event_id": proposal["source_event_id"],
                },
                {
                    "table": "facts",
                    "action": "supersede",
                    "fact_id": target_id,
                    "superseded_by": new_fact_id,
                    "reason": merge_reason,
                },
                {
                    "table": "fact_links",
                    "action": "repoint",
                    "from_fact_id": target_id,
                    "to_fact_id": new_fact_id,
                },
                {
                    "table": "fact_history",
                    "action": "insert",
                    "fact_id": new_fact_id,
                    "action_name": "supersede",
                },
                {
                    "table": "observations",
                    "action": "resolve",
                    "observation_id": numeric_observation_id,
                    "status": "accepted",
                    "resolved_fact_id": new_fact_id,
                    "resolved_by": actor_name,
                },
                {
                    "table": "conflict_resolutions",
                    "action": "insert",
                    "fact_id": new_fact_id,
                    "conflicting_fact_id": target_id,
                    "resolution": "accepted",
                    "reason": merge_reason,
                    "resolved_by": actor_name,
                },
            ]

        if dry_run:
            return {
                "ok": True,
                "status": "dry_run",
                "dry_run": True,
                "applied": False,
                "actor": actor_name,
                "observation_id": numeric_observation_id,
                "target_fact_id": target_id,
                "merged_fact": proposal,
                "writes": build_writes(None),
                "resolution_row": {
                    "fact_id": None,
                    "conflicting_fact_id": target_id,
                    "resolution": "accepted",
                    "reason": merge_reason,
                    "resolved_by": actor_name,
                },
            }
        if getattr(self, "_read_only", False):
            raise ValueError("merge requires a writable store")

        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                obs_row = self._conn.execute(
                    "SELECT * FROM observations WHERE id = ?",
                    (numeric_observation_id,),
                ).fetchone()
                if obs_row is None or str(obs_row["status"] or "") != "candidate":
                    raise ValueError("observation changed before merge")
                target_row = self._conn.execute(
                    "SELECT * FROM facts WHERE id = ?", (target_id,)
                ).fetchone()
                if target_row is None or not fact_is_active(
                    dict(target_row), now=now
                ):
                    raise ValueError("conflict target changed before merge")
                if (
                    str(target_row["peer_id"] or "local-user") != obs_peer
                    or str(target_row["workspace_id"] or "hermes")
                    != obs_workspace
                    or str(target_row["scope_id"] or "") != obs_scope
                ):
                    raise ValueError(
                        "conflict target moved out of the observation scope"
                    )
                cursor = self._conn.execute(
                    """
                    INSERT INTO facts (
                        category, peer_id, workspace_id, scope_id, text, keywords,
                        importance, confidence, trust, valid_from, valid_to,
                        source_event_id, source, created_at, updated_at,
                        occurred_at, learned_at,
                        trust_tier, pinned, quarantine_reason, source_session_id,
                        recorded_at, superseded_at, supersede_reason,
                        memory_kind, provenance_kind
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        category,
                        obs_peer,
                        obs_workspace,
                        obs_scope,
                        clean,
                        proposal["keywords"],
                        proposal["importance"],
                        proposal["confidence"],
                        proposal["trust"],
                        now,
                        proposal["valid_to"] or None,
                        proposal["source_event_id"],
                        proposal["source"],
                        now,
                        now,
                        str(target_row["occurred_at"] or now),
                        str(target_row["learned_at"] or now),
                        proposal["trust_tier"],
                        int(bool(proposal["pinned"])),
                        None,
                        source_session_id,
                        now,
                        None,
                        merge_reason,
                        proposal["memory_kind"],
                        proposal["provenance_kind"],
                    ),
                )
                new_id = int(cursor.lastrowid)
                outcome_row = self._conn.execute(
                    "SELECT outcome_status, evidence_exit_code, "
                    "evidence_summary, verified_by FROM fact_outcomes "
                    "WHERE fact_id = ?",
                    (target_id,),
                ).fetchone()
                if outcome_row is not None:
                    self._upsert_fact_outcome_locked(
                        new_id,
                        outcome_status=str(outcome_row["outcome_status"] or ""),
                        evidence_exit_code=outcome_row["evidence_exit_code"],
                        evidence_summary=str(
                            outcome_row["evidence_summary"] or ""
                        ),
                        verified_by=str(outcome_row["verified_by"] or ""),
                        now=now,
                    )
                retired = self._conn.execute(
                    "UPDATE facts SET valid_to = ?, superseded_by = ?, "
                    "supersede_reason = ?, superseded_at = ?, updated_at = ? "
                    "WHERE id = ? AND (valid_to IS NULL OR valid_to > ?)",
                    (
                        now,
                        new_id,
                        merge_reason,
                        now,
                        now,
                        target_id,
                        now,
                    ),
                )
                if int(retired.rowcount or 0) != 1:
                    raise ValueError("conflict target was superseded concurrently")
                self._repoint_links_locked(
                    target_id,
                    new_id,
                    retire_at=now,
                    now=now,
                )
                self._conn.execute(
                    """
                    INSERT INTO fact_history (
                        fact_id, action, old_text, new_text, created_at, metadata
                    ) VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        new_id,
                        "supersede",
                        str(target_row["text"] or ""),
                        clean,
                        now,
                        json.dumps(
                            {
                                "source": proposal["source"],
                                "supersedes_id": target_id,
                                "reason": merge_reason,
                                "trust_tier": proposal["trust_tier"],
                                "pinned": bool(proposal["pinned"]),
                                "source_session_id": source_session_id,
                                "merge": True,
                                "observation_id": numeric_observation_id,
                            },
                            ensure_ascii=False,
                        ),
                    ),
                )
                resolved = self._conn.execute(
                    "UPDATE observations SET status = 'accepted', "
                    "resolved_fact_id = ?, resolved_at = ?, resolved_by = ?, "
                    "resolution_reason = ?, updated_at = ? "
                    "WHERE id = ? AND status = 'candidate'",
                    (
                        new_id,
                        now,
                        actor_name,
                        merge_reason,
                        now,
                        numeric_observation_id,
                    ),
                )
                if int(resolved.rowcount or 0) != 1:
                    raise ValueError("observation was resolved concurrently")
                self._conn.execute(
                    """
                    INSERT INTO conflict_resolutions (
                        fact_id, conflicting_fact_id, resolution, reason,
                        resolved_by, resolved_at, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        new_id,
                        target_id,
                        "accepted",
                        merge_reason,
                        actor_name,
                        now,
                        now,
                    ),
                )
                self._conn.commit()
            except ValueError:
                self._conn.rollback()
                raise
            except Exception:
                self._conn.rollback()
                raise
        evolution_queued = enqueue_fact_evolution(
            self,
            new_id,
            config=evolution_config if evolution_config is not None else {},
            session_id=source_session_id,
            scope_id=obs_scope,
        )
        return {
            "ok": True,
            "status": "merged",
            "dry_run": False,
            "applied": True,
            "actor": actor_name,
            "observation_id": numeric_observation_id,
            "target_fact_id": target_id,
            "fact_id": new_id,
            "evolution_queued": evolution_queued,
            "merged_fact": {**proposal, "fact_id": new_id},
            "writes": build_writes(new_id),
            "resolution_row": {
                "fact_id": new_id,
                "conflicting_fact_id": target_id,
                "resolution": "accepted",
                "reason": merge_reason,
                "resolved_by": actor_name,
            },
        }

    def annotate_observation_conflict(
        self,
        observation_id: int,
        conflicts_with: int | None,
        *,
        reason: str = "",
    ) -> dict[str, Any]:
        """Attach (or clear) a pending conflict annotation."""

        with self._lock, self._conn:
            self._conn.execute(
                "UPDATE observations SET conflicts_with = ?, conflict_reason = ?, "
                "updated_at = ? WHERE id = ?",
                (
                    int(conflicts_with) if conflicts_with is not None else None,
                    redact_secrets(str(reason or ""))[:500],
                    utc_now(),
                    int(observation_id),
                ),
            )
        return {
            "status": "annotated",
            "id": int(observation_id),
            "conflicts_with": int(conflicts_with) if conflicts_with is not None else None,
        }

    def revalidate_observation_conflicts(
        self,
        *,
        apply: bool = False,
        include_unannotated: bool = True,
        peer_id: str = "",
        workspace_id: str = "",
        scope_id: str = "",
        scope_ids: Sequence[str] | None = None,
        all_scopes: bool = False,
        max_candidates: int | None = None,
    ) -> dict[str, Any]:
        """Classify pending observations (read-only by default).

        ``apply=True`` clears stale conflict annotations only; duplicate
        observations are never approved, rejected, or resolved by this path.
        """

        try:
            from .extraction import revalidate_observation_conflicts
        except ImportError:  # direct import from the plugin directory
            from core.extraction import revalidate_observation_conflicts
        return revalidate_observation_conflicts(
            self,
            apply=apply,
            include_unannotated=include_unannotated,
            peer_id=peer_id,
            workspace_id=workspace_id,
            scope_id=scope_id,
            scope_ids=scope_ids,
            all_scopes=all_scopes,
            max_candidates=max_candidates,
        )

    def resolve_duplicate_observation(
        self,
        observation_id: int,
        duplicate_fact_id: int | None = None,
        *,
        actor: str = "cli-maintain",
        reason: str = "",
    ) -> dict[str, Any]:
        """Resolve one pending exact-duplicate observation without touching facts.

        The write is conservative: the observation must still be a candidate
        and its normalized text must still exactly match an active fact in the
        observation's own peer/workspace/scope boundary. Only the observations
        row changes: status becomes ``resolved`` and the existing active fact
        is referenced through ``resolved_fact_id`` with actor/reason audit
        fields. Facts, links, history, and conflict-resolution rows are never
        modified.
        """

        numeric_id = int(observation_id)
        actor_name = (
            " ".join(redact_secrets(str(actor or "cli-maintain")).split())[:120]
            or "cli-maintain"
        )
        now = utc_now()
        result: dict[str, Any] = {}
        with self._lock:
            # Serialize target revalidation and the observation update so a
            # concurrent writer cannot retire the matched fact in between.
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                row = self._conn.execute(
                    "SELECT * FROM observations WHERE id = ?",
                    (numeric_id,),
                ).fetchone()
                if row is None:
                    result = {
                        "status": "not_found",
                        "resolved": False,
                        "id": numeric_id,
                        "observation_id": numeric_id,
                        "reason": "observation not found",
                    }
                else:
                    observation = dict(row)
                    if str(observation.get("status") or "") != "candidate":
                        result = {
                            "status": "skipped",
                            "resolved": False,
                            "id": numeric_id,
                            "observation_id": numeric_id,
                            "reason": (
                                f"status is {observation.get('status')}"
                            ),
                        }
                    else:
                        match_ids = self.find_exact_active_facts(
                            observation.get("text") or "",
                            peer_id=str(
                                observation.get("peer_id") or "local-user"
                            ),
                            workspace_id=str(
                                observation.get("workspace_id") or "hermes"
                            ),
                            scope_id=str(observation.get("scope_id") or ""),
                            now=now,
                        )
                        if not match_ids:
                            result = {
                                "status": "skipped",
                                "resolved": False,
                                "id": numeric_id,
                                "observation_id": numeric_id,
                                "reason": (
                                    "no active fact exactly matches "
                                    "observation text"
                                ),
                            }
                        else:
                            target_id = (
                                int(duplicate_fact_id)
                                if duplicate_fact_id is not None
                                and int(duplicate_fact_id) in match_ids
                                else int(match_ids[0])
                            )
                            reason_text = " ".join(
                                redact_secrets(str(reason or "")).split()
                            )
                            target_reason = (
                                f"exact duplicate of active fact #{target_id}"
                            )
                            if not reason_text:
                                resolution_reason = target_reason
                            else:
                                replaced = re.sub(
                                    r"exact duplicate of active fact #\d+",
                                    target_reason,
                                    reason_text,
                                )
                                if replaced != reason_text:
                                    resolution_reason = replaced[:500]
                                else:
                                    resolution_reason = (
                                        f"{reason_text[:300]} ({target_reason})"
                                    )[:500]
                            raw_conflict = observation.get("conflicts_with")
                            had_conflict = raw_conflict not in (
                                None,
                                "",
                                0,
                                "0",
                            )
                            cursor = self._conn.execute(
                                "UPDATE observations SET status = 'resolved', "
                                "resolved_fact_id = ?, resolved_at = ?, "
                                "resolved_by = ?, resolution_reason = ?, "
                                "conflicts_with = NULL, conflict_reason = NULL, "
                                "updated_at = ? "
                                "WHERE id = ? AND status = 'candidate'",
                                (
                                    target_id,
                                    now,
                                    actor_name,
                                    resolution_reason,
                                    now,
                                    numeric_id,
                                ),
                            )
                            if int(cursor.rowcount or 0) != 1:
                                result = {
                                    "status": "skipped",
                                    "resolved": False,
                                    "id": numeric_id,
                                    "observation_id": numeric_id,
                                    "reason": (
                                        "observation is no longer a candidate"
                                    ),
                                }
                            else:
                                result = {
                                    "status": "resolved",
                                    "resolved": True,
                                    "id": numeric_id,
                                    "observation_id": numeric_id,
                                    "fact_id": target_id,
                                    "duplicate_fact_id": target_id,
                                    "resolved_fact_id": target_id,
                                    "resolved_at": now,
                                    "resolved_by": actor_name,
                                    "resolution_reason": resolution_reason,
                                    "conflicts_cleared": had_conflict,
                                    "previous_conflicts_with": (
                                        int(raw_conflict)
                                        if had_conflict
                                        else None
                                    ),
                                }
                self._conn.commit()
            except Exception:
                self._conn.rollback()
                raise
        return result

    def observation_stats(self) -> dict[str, int]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT status, COUNT(*) AS n FROM observations GROUP BY status"
            ).fetchall()
        return {str(row["status"]): int(row["n"]) for row in rows}

    def list_active_facts(
        self,
        *,
        peer_id: str = "",
        workspace_id: str = "",
        scope_id: str = "",
        scope_ids: Sequence[str] | None = None,
        all_scopes: bool = False,
        pinned_only: bool = False,
        limit: int = 1000,
        as_of: str = "",
        belief_as_of: str = "",
        recorded_as_of: str = "",
        now: str = "",
    ) -> list[dict[str, Any]]:
        limit = max(1, min(int(limit), 5000))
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
            "f.text, f.keywords, f.importance, f.confidence, f.trust, f.trust_tier, "
            "f.pinned, f.quarantine_reason, f.source, f.valid_from, f.valid_to, "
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
            now=now,
        )
        sql += visibility_sql
        params.extend(visibility_params)
        if peer_id:
            sql += " AND f.peer_id = ?"
            params.append(str(peer_id))
        if workspace_id:
            sql += " AND f.workspace_id = ?"
            params.append(str(workspace_id))
        if pinned_only:
            sql += " AND f.pinned = 1"
        scope_sql, scope_params = _scope_predicate(
            "f.scope_id",
            scope_id=scope_id,
            scope_ids=scope_ids,
            all_scopes=all_scopes,
        )
        sql += scope_sql
        params.extend(scope_params)
        sql += " ORDER BY f.id LIMIT ?"
        params.append(limit)
        with self._lock:
            rows = self._conn.execute(sql, tuple(params)).fetchall()
        return self._decorate_outcomes([dict(row) for row in rows])

    def count_active_facts(
        self,
        *,
        peer_id: str = "",
        workspace_id: str = "",
        scope_id: str = "",
        scope_ids: Sequence[str] | None = None,
        all_scopes: bool = False,
    ) -> int:
        """Count active facts with the same filters as ``list_active_facts``."""

        sql = "SELECT COUNT(*) AS n FROM facts f WHERE 1=1"
        params: list[Any] = []
        visibility_sql, visibility_params = _fact_visibility_predicate("f")
        sql += visibility_sql
        params.extend(visibility_params)
        if peer_id:
            sql += " AND f.peer_id = ?"
            params.append(str(peer_id))
        if workspace_id:
            sql += " AND f.workspace_id = ?"
            params.append(str(workspace_id))
        scope_sql, scope_params = _scope_predicate(
            "f.scope_id",
            scope_id=scope_id,
            scope_ids=scope_ids,
            all_scopes=all_scopes,
        )
        sql += scope_sql
        params.extend(scope_params)
        with self._lock:
            row = self._conn.execute(sql, tuple(params)).fetchone()
        return int(row["n"]) if row is not None else 0

    def count_active_facts_after(
        self,
        fact_id: int = 0,
        *,
        peer_id: str = "",
        workspace_id: str = "",
        scope_id: str = "",
        scope_ids: Sequence[str] | None = None,
        all_scopes: bool = False,
    ) -> int:
        """Count active facts above the dream watermark (indexed id range).

        ``fact_id`` is the id watermark of the last successful dream pass
        (:meth:`dream_cursor`). Fact ids are monotonic, so ``id > watermark``
        is exactly the window a new dream run could process, and the predicate
        uses the primary-key index instead of scanning ``created_at``.
        """

        sql = "SELECT COUNT(*) AS n FROM facts f WHERE f.id > ?"
        params: list[Any] = [max(0, int(fact_id))]
        visibility_sql, visibility_params = _fact_visibility_predicate("f")
        sql += visibility_sql
        params.extend(visibility_params)
        if peer_id:
            sql += " AND f.peer_id = ?"
            params.append(str(peer_id))
        if workspace_id:
            sql += " AND f.workspace_id = ?"
            params.append(str(workspace_id))
        scope_sql, scope_params = _scope_predicate(
            "f.scope_id",
            scope_id=scope_id,
            scope_ids=scope_ids,
            all_scopes=all_scopes,
        )
        sql += scope_sql
        params.extend(scope_params)
        with self._lock:
            row = self._conn.execute(sql, tuple(params)).fetchone()
        return int(row["n"]) if row is not None else 0

    def list_trashed_facts(
        self,
        *,
        peer_id: str = "",
        workspace_id: str = "",
        scope_id: str = "",
        scope_ids: Sequence[str] | None = None,
        all_scopes: bool = False,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        limit = max(1, min(int(limit), 1000))
        sql = (
            "SELECT * FROM facts WHERE valid_to IS NOT NULL "
            "AND superseded_by IS NULL "
            "AND COALESCE(supersede_reason, '') <> 'valid_to_expiry'"
        )
        params: list[Any] = []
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
        sql += " ORDER BY valid_to DESC, id DESC LIMIT ?"
        params.append(limit)
        with self._lock:
            rows = self._conn.execute(sql, tuple(params)).fetchall()
        return self._decorate_outcomes([dict(row) for row in rows])

    def trashed_fact_count(
        self,
        *,
        peer_id: str = "",
        workspace_id: str = "",
        scope_id: str = "",
        scope_ids: Sequence[str] | None = None,
        all_scopes: bool = False,
    ) -> int:
        sql = (
            "SELECT COUNT(*) AS n FROM facts WHERE valid_to IS NOT NULL "
            "AND superseded_by IS NULL "
            "AND COALESCE(supersede_reason, '') <> 'valid_to_expiry'"
        )
        params: list[Any] = []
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
        return int(row["n"] if row is not None else 0)

    def list_expired_facts(
        self,
        *,
        peer_id: str = "",
        workspace_id: str = "",
        scope_id: str = "",
        scope_ids: Sequence[str] | None = None,
        all_scopes: bool = False,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        """Return time-bound facts whose ``valid_to`` has passed.

        Expired facts stay in SQLite and are separate from Trash and from
        superseded lineage, so history and inspection views can find them.
        """

        limit = max(1, min(int(limit), 1000))
        sql = (
            "SELECT * FROM facts WHERE valid_to IS NOT NULL "
            "AND valid_to <= ? AND superseded_by IS NULL "
            "AND COALESCE(supersede_reason, '') = ?"
        )
        params: list[Any] = [utc_now(), EXPIRY_REASON]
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
        sql += " ORDER BY valid_to DESC, id DESC LIMIT ?"
        params.append(limit)
        with self._lock:
            rows = self._conn.execute(sql, tuple(params)).fetchall()
        return self._decorate_outcomes([dict(row) for row in rows])

    def _retire_duplicate_facts_locked(
        self,
        old_ids: Sequence[int],
        new_id: int,
        *,
        reason: str,
        now: str | None = None,
    ) -> dict[str, Any]:
        """Retire every exact duplicate inside the caller's transaction."""

        canonical_id = int(new_id)
        now = str(now or utc_now())
        clean_reason = redact_secrets(str(reason or "duplicate consolidation"))[:500]
        retired: list[int] = []
        skipped: list[dict[str, Any]] = []
        for old_id in [int(item) for item in old_ids if int(item) != canonical_id]:
            row = self._conn.execute(
                "SELECT text, pinned FROM facts "
                "WHERE id = ? AND (valid_to IS NULL OR valid_to > ?)",
                (old_id, now),
            ).fetchone()
            if row is None:
                skipped.append({"id": old_id, "reason": "not_active"})
                continue
            if bool(row["pinned"]):
                skipped.append({"id": old_id, "reason": "pinned"})
                continue
            changed = self._conn.execute(
                "UPDATE facts SET valid_to = ?, superseded_by = ?, "
                "supersede_reason = ?, superseded_at = ?, updated_at = ? "
                "WHERE id = ? AND (valid_to IS NULL OR valid_to > ?)",
                (now, canonical_id, clean_reason, now, now, old_id, now),
            )
            if changed.rowcount != 1:
                skipped.append({"id": old_id, "reason": "raced"})
                continue
            self._repoint_links_locked(
                old_id,
                canonical_id,
                retire_at=now,
                now=now,
            )
            self._conn.execute(
                """
                INSERT INTO fact_history
                    (fact_id, action, old_text, new_text, created_at, metadata)
                VALUES (?, 'supersede', ?, NULL, ?, ?)
                """,
                (
                    old_id,
                    row["text"],
                    now,
                    json.dumps(
                        {
                            "reason": clean_reason,
                            "superseded_by": canonical_id,
                            "duplicate_cleanup": True,
                        },
                        ensure_ascii=False,
                    ),
                ),
            )
            retired.append(old_id)
        return {"retired": retired, "skipped": skipped}

    def retire_duplicate_facts(
        self,
        old_ids: Sequence[int],
        new_id: int,
        *,
        reason: str = "duplicate consolidation",
    ) -> dict[str, Any]:
        """Retire all exact duplicates for ``new_id`` in one transaction."""

        canonical_id = int(new_id)
        now = utc_now()
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                canonical = self._conn.execute(
                    "SELECT id, pinned FROM facts "
                    "WHERE id = ? AND (valid_to IS NULL OR valid_to > ?)",
                    (canonical_id, now),
                ).fetchone()
                if canonical is None:
                    self._conn.rollback()
                    return {
                        "status": "not_found",
                        "id": canonical_id,
                        "retired": [],
                        "skipped": [],
                    }
                result = self._retire_duplicate_facts_locked(
                    old_ids,
                    canonical_id,
                    reason=reason,
                    now=now,
                )
                self._conn.commit()
            except Exception:
                self._conn.rollback()
                raise
        return {
            "status": "retired",
            "id": canonical_id,
            "superseded_by": canonical_id,
            **result,
        }

    def supersede_fact(
        self,
        old_id: int,
        new_id: int,
        *,
        reason: str = "consolidation",
        allow_pinned_override: bool = False,
    ) -> dict[str, Any]:
        old_id, new_id = int(old_id), int(new_id)
        if old_id == new_id:
            return {"status": "noop", "id": old_id}
        now = utc_now()
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                row = self._conn.execute(
                    "SELECT text, pinned FROM facts "
                    "WHERE id = ? AND (valid_to IS NULL OR valid_to > ?)",
                    (old_id, now),
                ).fetchone()
                if row is None:
                    self._conn.rollback()
                    return {"status": "not_found", "id": old_id}
                if bool(row["pinned"]) and not allow_pinned_override:
                    self._conn.rollback()
                    return {
                        "status": "pinned",
                        "id": old_id,
                        "reason": "pinned human rule requires explicit override",
                    }
                self._conn.execute(
                    "UPDATE facts SET valid_to = ?, superseded_by = ?, "
                    "supersede_reason = ?, superseded_at = ?, updated_at = ? "
                    "WHERE id = ? AND (valid_to IS NULL OR valid_to > ?)",
                    (
                        now,
                        new_id,
                        redact_secrets(str(reason or ""))[:500],
                        now,
                        now,
                        old_id,
                        now,
                    ),
                )
                # Retain the retired vector for historical/temporal recall only.
                self._repoint_links_locked(
                    old_id,
                    new_id,
                    retire_at=now,
                    now=now,
                )
                self._conn.execute(
                    """
                    INSERT INTO fact_history
                        (fact_id, action, old_text, new_text, created_at, metadata)
                    VALUES (?, ?, ?, NULL, ?, ?)
                    """,
                    (
                        old_id,
                        "supersede",
                        row["text"],
                        now,
                        json.dumps(
                            {
                                "reason": redact_secrets(str(reason or "")),
                                "superseded_by": new_id,
                            },
                            ensure_ascii=False,
                        ),
                    ),
                )
                self._conn.commit()
            except Exception:
                self._conn.rollback()
                raise
        return {"status": "superseded", "id": old_id, "superseded_by": new_id}

    def fact_lineage(
        self,
        fact_id: int,
        *,
        peer_id: str = "",
        workspace_id: str = "",
        scope_id: str = "",
        scope_ids: Sequence[str] | None = None,
        all_scopes: bool = False,
    ) -> dict[str, Any]:
        """Return predecessor/successor lineage for a fact.

        Optional owner and scope filters bind the lookup to the caller's
        tenant boundary; legacy CLI callers may still pass no filters.
        """

        def _scoped(table: str) -> tuple[str, list[Any]]:
            sql = ""
            params: list[Any] = []
            if peer_id:
                sql += " AND peer_id = ?"
                params.append(str(peer_id))
            if workspace_id:
                sql += " AND workspace_id = ?"
                params.append(str(workspace_id))
            scope_sql, scope_params = _scope_predicate(
                f"{table}.scope_id",
                scope_id=scope_id,
                scope_ids=scope_ids,
                all_scopes=all_scopes,
            )
            return sql + scope_sql, params + scope_params

        with self._lock:
            fact_filter, fact_params = _scoped("facts")
            row = self._conn.execute(
                f"SELECT * FROM facts WHERE id = ?{fact_filter}",
                (int(fact_id), *fact_params),
            ).fetchone()
            if row is None:
                return {"fact": None, "supersedes": [], "superseded_by": None}
            predecessor_filter, predecessor_params = _scoped("facts")
            predecessors = [
                dict(item)
                for item in self._conn.execute(
                    "SELECT * FROM facts WHERE superseded_by = ?"
                    f"{predecessor_filter} ORDER BY id DESC",
                    (int(fact_id), *predecessor_params),
                ).fetchall()
            ]
            successor = None
            if row["superseded_by"] is not None:
                successor_filter, successor_params = _scoped("facts")
                successor_row = self._conn.execute(
                    "SELECT * FROM facts WHERE id = ?" f"{successor_filter}",
                    (int(row["superseded_by"]), *successor_params),
                ).fetchone()
                successor = dict(successor_row) if successor_row is not None else None
            source_event = None
            if row["source_event_id"] is not None:
                event_filter, event_params = _scoped("events")
                event_row = self._conn.execute(
                    "SELECT id, session_id, role, substr(content, 1, 400) AS snippet, "
                    "created_at, occurred_at FROM events WHERE id = ?"
                    f"{event_filter}",
                    (int(row["source_event_id"]), *event_params),
                ).fetchone()
                source_event = dict(event_row) if event_row is not None else None
            source_session_id = str(
                row["source_session_id"]
                or (source_event or {}).get("session_id")
                or ""
            )
            source_session = None
            if source_session_id and self._table_exists("session_summaries"):
                session_scope_sql, session_scope_params = _scope_predicate(
                    "session_summaries.scope_id",
                    scope_id=scope_id,
                    scope_ids=scope_ids,
                    all_scopes=all_scopes,
                )
                session_row = self._conn.execute(
                    "SELECT session_id, title, summary, scope_id, updated_at "
                    "FROM session_summaries WHERE session_id = ?"
                    f"{session_scope_sql}",
                    (source_session_id, *session_scope_params),
                ).fetchone()
                source_session = (
                    dict(session_row) if session_row is not None else None
                )
        status = (
            "active"
            if row["valid_to"] is None and row["superseded_by"] is None
            else "trashed"
            if row["superseded_by"] is None
            else "superseded"
        )
        fact_row = self._decorate_outcomes([dict(row)])[0]
        conflict_rows = self.conflict_resolutions_for_fact(fact_id)
        if conflict_rows:
            fact_row["conflict_status"] = str(
                conflict_rows[0].get("resolution") or "conflicting"
            )
        return {
            "fact": fact_row,
            "status": status,
            "outcome": self.get_fact_outcome(fact_id),
            "links": self.get_fact_links(fact_id, limit=50),
            "conflicts": conflict_rows,
            "conflict_resolutions": conflict_rows,
            "supersedes": predecessors,
            "superseded_by": successor,
            "source_event": source_event,
            "source_session": source_session,
        }

    def unsupersede_fact(self, fact_id: int) -> dict[str, Any]:
        """Reactivate the stale predecessor of ``fact_id`` (or itself).

        The replacement remains intact, so the operation is non-destructive
        and the full lineage remains auditable.
        """

        now = utc_now()
        with self._lock, self._conn:
            row = self._conn.execute(
                "SELECT * FROM facts WHERE id = ?", (int(fact_id),)
            ).fetchone()
            if row is None:
                return {"status": "not_found", "id": int(fact_id)}
            old = row
            if row["valid_to"] is None:
                predecessor = self._conn.execute(
                    "SELECT * FROM facts WHERE superseded_by = ? "
                    "AND valid_to IS NOT NULL ORDER BY valid_to DESC, id DESC LIMIT 1",
                    (int(fact_id),),
                ).fetchone()
                if predecessor is None:
                    return {"status": "noop", "id": int(fact_id)}
                old = predecessor
            if old["valid_to"] is None:
                return {"status": "noop", "id": int(old["id"])}
            replacement_id = old["superseded_by"]
            self._conn.execute(
                "UPDATE facts SET valid_to = NULL, superseded_by = NULL, "
                "supersede_reason = NULL, superseded_at = NULL, "
                "updated_at = ? WHERE id = ?",
                (now, int(old["id"])),
            )
            self._conn.execute(
                """
                INSERT INTO fact_history
                    (fact_id, action, old_text, new_text, created_at, metadata)
                VALUES (?, 'unsupersede', ?, ?, ?, ?)
                """,
                (
                    int(old["id"]),
                    old["text"],
                    old["text"],
                    now,
                    json.dumps(
                        {
                            "replacement_id": int(replacement_id)
                            if replacement_id is not None
                            else None,
                            "reason": "manual un-supersede",
                        },
                        ensure_ascii=False,
                    ),
                ),
            )
        return {
            "status": "restored",
            "id": int(old["id"]),
            "replacement_id": int(replacement_id) if replacement_id is not None else None,
        }

    def _delete_count(self, sql: str, params: tuple[Any, ...]) -> int:
        cursor = self._conn.execute(sql, params)
        return max(0, int(cursor.rowcount or 0))

    def _purge_fact_locked(
        self,
        fact_id: int,
        *,
        source_event_id: int | None = None,
        purge_source: bool = False,
    ) -> dict[str, int]:
        fact_id = int(fact_id)
        purged = {
            "facts": 1,
            "fact_links": self._delete_count(
                "DELETE FROM fact_links WHERE source_fact_id = ? "
                "OR target_fact_id = ?",
                (fact_id, fact_id),
            ),
            "fact_outcomes": self._delete_count(
                "DELETE FROM fact_outcomes WHERE fact_id = ?", (fact_id,)
            ),
            "fact_history": self._delete_count(
                "DELETE FROM fact_history WHERE fact_id = ?", (fact_id,)
            ),
            "embeddings": self._delete_count(
                "DELETE FROM embeddings WHERE owner_type = 'fact' "
                "AND owner_id = ?",
                (str(fact_id),),
            ),
            "retrieval_feedback": self._delete_count(
                "DELETE FROM retrieval_feedback WHERE fact_id = ?", (fact_id,)
            ),
            "conflict_resolutions": self._delete_count(
                "DELETE FROM conflict_resolutions "
                "WHERE fact_id = ? OR conflicting_fact_id = ?",
                (fact_id, fact_id),
            ),
            "observations": self._delete_count(
                "DELETE FROM observations "
                "WHERE resolved_fact_id = ? OR conflicts_with = ?",
                (fact_id, fact_id),
            ),
        }
        if purged["embeddings"]:
            bump_embedding_cache_epoch(self._conn)
        if purge_source and source_event_id is not None:
            source_event_id = int(source_event_id)
            purged.update(
                {
                    "jobs_redacted": 0,
                    "event_chunks_deleted": 0,
                    "events_deleted": 0,
                    "events_redacted": 0,
                    "event_chunks_redacted": 0,
                }
            )
            purged["observations"] += self._delete_count(
                "DELETE FROM observations WHERE event_id = ?",
                (source_event_id,),
            )
            purged["jobs_redacted"] = self._redact_job_payloads_for_event(
                source_event_id
            )
            shared = self._conn.execute(
                "SELECT COUNT(*) AS n FROM facts "
                "WHERE source_event_id = ? AND id <> ?",
                (source_event_id, fact_id),
            ).fetchone()["n"]
            if shared:
                # Another fact still cites this event: keep the event row for
                # referential integrity, but remove its raw content from the
                # event and chunk tables (triggers update FTS).
                redacted_hash = content_hash("[REDACTED]")
                purged["events_redacted"] = self._delete_count(
                    "UPDATE events SET content = ?, content_hash = ? WHERE id = ?",
                    ("[REDACTED]", redacted_hash, source_event_id),
                )
                purged["event_chunks_redacted"] = self._delete_count(
                    "UPDATE event_chunks SET content = ?, content_hash = ? "
                    "WHERE event_id = ?",
                    ("[REDACTED]", redacted_hash, source_event_id),
                )
            else:
                purged["event_chunks_deleted"] = self._delete_count(
                    "DELETE FROM event_chunks WHERE event_id = ?",
                    (source_event_id,),
                )
                purged["events_deleted"] = self._delete_count(
                    "DELETE FROM events WHERE id = ?", (source_event_id,)
                )
        purged["facts"] = self._delete_count(
            "DELETE FROM facts WHERE id = ?", (fact_id,)
        )
        if purged.get("event_chunks_deleted") or purged.get("events_deleted"):
            self._turn_vector_cache.invalidate()
            self._turn_metadata_cache.invalidate()
        return purged
