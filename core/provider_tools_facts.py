"""LocalMemoryProvider mixin: Fact management tool handlers and shared fact write helpers."""

from __future__ import annotations

try:
    from .provider_common import (
        DUPLICATE_IMPORTANCE_BUMP,
        OUTCOME_STATUSES,
        UNTRUSTED_HEADER,
        Any,
        Consolidator,
        PinnedFactError,
        _arg_bool,
        _error,
        _error_meta,
        _json,
        logger,
        normalize_scope_id,
        normalize_text,
        provenance_kind_for_source,
        redact_for_storage,
        replace,
    )
except ImportError:  # direct import from the plugin directory
    from core.provider_common import (
        DUPLICATE_IMPORTANCE_BUMP,
        OUTCOME_STATUSES,
        UNTRUSTED_HEADER,
        Any,
        Consolidator,
        PinnedFactError,
        _arg_bool,
        _error,
        _error_meta,
        _json,
        logger,
        normalize_scope_id,
        normalize_text,
        provenance_kind_for_source,
        redact_for_storage,
        replace,
    )


class ProviderFactsToolsMixin:
    """Fact management tool handlers and shared fact write helpers."""


    def _store_fact_with_conflict(
        self,
        text: str,
        *,
        category: str = "general",
        keywords: Any = None,
        importance: float = 0.6,
        confidence: float = 0.7,
        trust: float = 0.7,
        source: str = "agent",
        source_event_id: int | None = None,
        peer_id: str = "local-user",
        scope_id: str = "",
        session_id: str = "",
        supersedes_id: int | None = None,
        conflict_enabled: bool = True,
        trust_tier: str = "agent_extracted",
        memory_kind: str = "",
        provenance_kind: str = "",
        reference_time: Any = "",
        outcome_status: str = "",
        evidence_exit_code: Any = None,
        evidence_summary: Any = "",
        verified_by: Any = "",
        related_to: int | None = None,
        relation: str = "",
    ) -> dict[str, Any]:
        """Write a fact through the conservative conflict pipeline."""

        if self._store is None:
            return {"status": "error", "error": "local memory is not initialized"}
        try:
            text = redact_for_storage(text, field="fact text")
        except ValueError as exc:
            return {"status": "rejected", "reason": str(exc)}
        detection_provenance = (
            str(provenance_kind or "").strip().lower()
            or provenance_kind_for_source(source)
        )
        decision = None
        if supersedes_id is None and conflict_enabled:
            decision = self._conflict_for_write(
                text,
                category=category,
                peer_id=peer_id,
                scope_id=scope_id,
                confidence=confidence,
                provenance_kind=detection_provenance,
            )
            if decision is not None and decision.action == "duplicate":
                existing = self._store.get_fact(
                    int(decision.fact_id or 0),
                    peer_id=peer_id,
                    workspace_id=self._workspace_id,
                    scope_ids=[str(scope_id or "")],
                )
                if existing is not None and bool(existing.get("pinned")):
                    observation = self._stage_conflict_observation(
                        text,
                        category=category,
                        peer_id=peer_id,
                        scope_id=scope_id,
                        session_id=session_id,
                        confidence=confidence,
                        evidence="matches a pinned human rule",
                        decision=replace(
                            decision,
                            action="ambiguous",
                            reason="matches a pinned human rule; human review required",
                        ),
                    )
                    return {
                        "status": "pending_conflict",
                        "observation_id": int(observation.get("id") or 0),
                        "conflicts_with": int(decision.fact_id or 0),
                        "reason": "matches a pinned human rule; human review required",
                        "conflict": decision.as_dict(),
                    }
                reinforced = self._store.reinforce_fact(
                    int(decision.fact_id or 0),
                    importance_bump=0.01,
                    trust_bump=0.02,
                    confidence_bump=0.01,
                    peer_id=peer_id,
                    workspace_id=self._workspace_id,
                    scope_id=scope_id,
                )
                return {
                    "status": "duplicate",
                    "id": int(decision.fact_id or 0),
                    "text": text,
                    "reinforced": reinforced,
                    "conflict": decision.as_dict(),
                }
            if (
                decision is not None
                and decision.action == "ambiguous"
                and self._config.get("conflict_review_mode", "pending") == "pending"
            ):
                observation = self._stage_conflict_observation(
                    text,
                    category=category,
                    peer_id=peer_id,
                    scope_id=scope_id,
                    session_id=session_id,
                    confidence=confidence,
                    evidence=source,
                    decision=decision,
                )
                return {
                    "status": "pending_conflict",
                    "observation_id": int(observation.get("id") or 0),
                    "conflicts_with": decision.fact_id,
                    "reason": decision.reason,
                    "conflict": decision.as_dict(),
                }
            if decision is not None and decision.action == "supersede":
                supersedes_id = int(decision.fact_id or 0)
        if supersedes_id is not None:
            old = self._store.get_fact(
                int(supersedes_id),
                peer_id=peer_id,
                workspace_id=self._workspace_id,
                scope_ids=[str(scope_id or "")],
            )
            if old is not None and bool(old.get("pinned")):
                observation = self._store.add_observation(
                    str(session_id or "pinned-review"),
                    text,
                    event_id=source_event_id,
                    peer_id=peer_id,
                    type=category,
                    confidence=confidence,
                    trust=trust,
                    evidence="pinned human rule change needs review",
                    workspace_id=self._workspace_id,
                    scope_id=scope_id,
                    conflicts_with=int(supersedes_id),
                    conflict_reason="pinned human rule; human review required",
                )
                return {
                    "status": "pending_conflict",
                    "observation_id": int(observation.get("id") or 0),
                    "conflicts_with": int(supersedes_id),
                    "reason": "pinned human rule; human review required",
                }
        result = self._store.add_fact(
            text,
            category=category,
            keywords=keywords,
            importance=importance,
            confidence=confidence,
            trust=trust,
            source=source,
            source_event_id=source_event_id,
            supersedes_id=supersedes_id,
            reason=decision.reason if decision is not None else "",
            supersede_reason=decision.reason if decision is not None else "",
            peer_id=peer_id,
            workspace_id=self._workspace_id,
            scope_id=scope_id,
            source_session_id=session_id,
            trust_tier=trust_tier,
            memory_kind=memory_kind,
            provenance_kind=detection_provenance,
            reference_time=reference_time,
            outcome_status=outcome_status,
            evidence_exit_code=evidence_exit_code,
            evidence_summary=evidence_summary,
            verified_by=verified_by,
            evolution_config=self._config,
        )
        if result.get("id"):
            self._embed_fact(result.get("id"), result.get("text") or text)
        if decision is not None:
            result["conflict"] = decision.as_dict()
        if (
            related_to is not None
            and result.get("id") is not None
            and result.get("status") in {"created", "duplicate", "superseded"}
        ):
            relation = relation or (
                "mitigates"
                if str(outcome_status).strip().lower() == "workaround"
                else "outcome_of"
            )
            try:
                result["link"] = self._store.add_link(
                    int(result["id"]),
                    int(related_to),
                    relation=relation,
                    weight=0.85,
                    confidence=0.85,
                    origin="outcome",
                    reason="outcome evidence",
                    peer_id=peer_id,
                    workspace_id=self._workspace_id,
                    scope_id=scope_id,
                )
            except ValueError as exc:
                result["link_error"] = str(exc)
        return result

    def _find_duplicate_fact(
        self,
        text: str,
        peer_id: str,
        *,
        threshold: float | None = None,
        store: Any = None,
        category: str | None = None,
        scope_id: str | None = None,
    ) -> int | None:
        """Semantic duplicate guard for extraction, tool writes, and mirrors."""
        if not text:
            return None
        store = store or self._store
        if store is None:
            return None
        fact_peer = str(peer_id or "local-user")
        target_scope = self._write_scope(
            str(category or "general"), explicit_scope=scope_id
        )
        isolated = bool(str(getattr(self, "_isolated_scope", "") or ""))
        if isolated:
            scope_kwargs = {"scope_id": target_scope}
        elif self._scope_is_auto():
            scope_filter = (
                [target_scope]
                if not target_scope
                else ["", target_scope]
            )
            scope_kwargs = {"scope_ids": scope_filter}
        else:
            scope_kwargs = {"scope_id": target_scope}
        if self._can_embed():
            vector = self._embed_query(text)
            if vector:
                scores = self._embedding_scores("fact", vector, limit=5)
                cutoff = float(
                    threshold
                    if threshold is not None
                    else self._config.get("llm_duplicate_similarity", 0.8)
                )
                for fact_id, score in scores.items():
                    if float(score) < cutoff:
                        continue
                    try:
                        fact = store.get_fact(
                            int(fact_id),
                            peer_id=fact_peer,
                            workspace_id=self._workspace_id,
                            **scope_kwargs,
                        )
                    except (TypeError, ValueError):
                        continue
                    if fact is None:
                        continue
                    if str(fact.get("peer_id") or "") != fact_peer:
                        continue
                    return int(fact_id)
        existing = store.find_similar_fact(
            text,
            threshold=0.82,
            peer_id=fact_peer,
            workspace_id=self._workspace_id,
            scope_id=target_scope,
            **({"scope_ids": scope_kwargs["scope_ids"]} if "scope_ids" in scope_kwargs else {}),
        )
        return int(existing["id"]) if existing is not None else None

    def _refresh_representation(self) -> None:
        if not self._store:
            return
        try:
            Consolidator(
                self._store,
                embeddings=self._embedding_index,
                config=self._config,
            ).refresh_representation(
                peer_id=self._peer_id,
                workspace_id=self._workspace_id,
                scope_id=self._event_scope(),
            )
        except Exception:
            logger.debug(
                "local-memory: immediate representation refresh failed",
                exc_info=True,
            )

    def _tool_add(self, args: dict[str, Any]) -> str:
        self._turn_memory_written = True
        text = normalize_text(args.get("text"))
        if not text:
            return _error("text is required")
        try:
            text = redact_for_storage(text, field="fact text")
        except ValueError as exc:
            return _error(str(exc))
        category = str(args.get("category") or "general")
        if args.get("outcome_status"):
            category = "outcome"
        explicit_scope = args.get("scope_id") if "scope_id" in args else None
        keywords = args.get("keywords")
        importance = args.get(
            "importance", self._config.get("default_importance", 0.6)
        )
        supersedes_id = args.get("supersedes_id")
        old_target: dict[str, Any] | None = None
        if supersedes_id in ("", None):
            supersedes_id = None
        else:
            try:
                supersedes_id = int(supersedes_id)
            except (TypeError, ValueError):
                return _error_meta(
                    "supersedes_id must be an integer",
                    code="INVALID_ARGUMENT",
                    field="supersedes_id",
                    hint=(
                        "Pass the integer id of an active fact to replace, or "
                        "omit supersedes_id."
                    ),
                )
            # Inherit the predecessor's scope only inside the same
            # peer/workspace boundary. Never let a supersede cross that
            # boundary implicitly.
            try:
                old_target = self._store.get_fact(  # type: ignore[union-attr]
                    supersedes_id,
                    workspace_id=self._workspace_id,
                )
            except Exception:
                old_target = None
            if (
                old_target is not None
                and explicit_scope is None
                and str(old_target.get("peer_id") or "") == self._peer_id
                and str(old_target.get("workspace_id") or "")
                == self._workspace_id
            ):
                explicit_scope = str(old_target.get("scope_id") or "")
        scope_id = self._write_scope(category, explicit_scope=explicit_scope)

        if supersedes_id is None and not self._config.get(
            "conflict_detection", True
        ):
            duplicate_id = self._find_duplicate_fact(
                text,
                self._peer_id,
                threshold=0.92,
                category=category,
                scope_id=scope_id,
            )
            if duplicate_id is not None:
                isolated = bool(
                    str(getattr(self, "_isolated_scope", "") or "")
                )
                lookup_scope: dict[str, Any] = (
                    {"scope_id": scope_id}
                    if isolated
                    else self._read_scope_kwargs()
                )
                existing = self._store.get_fact(  # type: ignore[union-attr]
                    duplicate_id,
                    peer_id=self._peer_id,
                    workspace_id=self._workspace_id,
                    **lookup_scope,
                )
                if existing is not None and bool(existing.get("pinned")):
                    return _error(
                        "duplicate of a pinned human rule; explicit human "
                        "authorization is required"
                    )
                reinforce_scope: dict[str, Any] = (
                    {"scope_id": scope_id} if isolated else {}
                )
                reinforced = self._store.reinforce_fact(  # type: ignore[union-attr]
                    duplicate_id,
                    importance_bump=DUPLICATE_IMPORTANCE_BUMP,
                    peer_id=self._peer_id,
                    workspace_id=self._workspace_id,
                    **reinforce_scope,
                )
                self._refresh_representation()
                return _json(
                    {
                        "ok": True,
                        "untrusted_notice": UNTRUSTED_HEADER,
                        "status": "duplicate",
                        "id": duplicate_id,
                        "text": text,
                        "reinforced": reinforced,
                    }
                )

        related_to = args.get("related_to")
        if related_to in ("", None):
            related_to = None
        else:
            try:
                related_to = int(related_to)
            except (TypeError, ValueError):
                return _error("related_to must be an integer")
        try:
            result = self._store_fact_with_conflict(
                text,
                category=category,
                keywords=keywords,
                importance=importance,
                source="agent",
                peer_id=self._peer_id,
                scope_id=scope_id,
                session_id=str(getattr(self, "_session_id", "") or ""),
                supersedes_id=supersedes_id,
                memory_kind=str(args.get("memory_kind") or ""),
                reference_time=str(args.get("reference_time") or ""),
                conflict_enabled=not str(args.get("outcome_status") or ""),
                outcome_status=str(args.get("outcome_status") or ""),
                evidence_exit_code=args.get("evidence_exit_code"),
                evidence_summary=str(args.get("evidence_summary") or ""),
                verified_by=str(args.get("verified_by") or ""),
                related_to=related_to,
                relation=str(args.get("relation") or ""),
            )
        except ValueError as exc:
            if supersedes_id is not None and old_target is not None:
                target_scope = str(old_target.get("scope_id") or "")
                return _error_meta(
                    str(exc),
                    code="CROSS_SCOPE_SUPERSEDE",
                    field="scope_id",
                    hint=(
                        "Pass scope_id="
                        f"{target_scope!r} to match the target fact, or omit "
                        "supersedes_id and add a separate fact."
                    ),
                    status="error",
                    supersedes_id=supersedes_id,
                    target_scope_id=target_scope,
                    target_peer_id=str(old_target.get("peer_id") or ""),
                    target_workspace_id=str(
                        old_target.get("workspace_id") or ""
                    ),
                )
            return _error(str(exc))
        if result.get("status") not in {"pending_conflict", "quarantined"}:
            self._refresh_representation()
        return _json(
            {"ok": True, "untrusted_notice": UNTRUSTED_HEADER, **result}
        )

    def _tool_record_outcome(self, args: dict[str, Any]) -> str:
        text = normalize_text(args.get("text"))
        if not text:
            return _error("text is required")
        status = str(args.get("outcome_status") or "").strip().lower()
        if status not in OUTCOME_STATUSES:
            return _error("outcome_status must be success, failure, or workaround")
        try:
            text = redact_for_storage(text, field="fact text")
        except ValueError as exc:
            return _error(str(exc))
        scope_id = self._write_scope(
            "outcome",
            explicit_scope=(
                args.get("scope_id") if "scope_id" in args else None
            ),
        )
        related_to = args.get("related_to")
        if related_to in ("", None):
            related_to = None
        else:
            try:
                related_to = int(related_to)
            except (TypeError, ValueError):
                return _error("related_to must be an integer")
        result = self._store_fact_with_conflict(
            text,
            category="outcome",
            importance=0.7,
            confidence=0.8,
            trust=0.8,
            source="agent-outcome",
            peer_id=self._peer_id,
            scope_id=scope_id,
            session_id=str(getattr(self, "_session_id", "") or ""),
            trust_tier="agent_extracted",
            conflict_enabled=False,
            outcome_status=status,
            evidence_exit_code=args.get("evidence_exit_code"),
            evidence_summary=str(args.get("evidence_summary") or ""),
            verified_by=str(args.get("verified_by") or "tool"),
            related_to=related_to,
            relation=str(args.get("relation") or ""),
        )
        if result.get("status") not in {"pending_conflict", "quarantined"}:
            self._refresh_representation()
        return _json(
            {"ok": True, "untrusted_notice": UNTRUSTED_HEADER, **result}
        )

    def _tool_update(self, args: dict[str, Any]) -> str:
        self._turn_memory_written = True
        try:
            fact_id = int(args.get("fact_id"))
        except (TypeError, ValueError):
            return _error_meta(
                "fact_id must be an integer",
                code="INVALID_FACT_ID",
                field="fact_id",
                hint="Pass the integer fact_id returned by local_memory_search.",
            )
        text = normalize_text(args.get("text"))
        if not text:
            return _error_meta(
                "text is required",
                code="INVALID_ARGUMENT",
                field="text",
                hint="Provide the corrected, self-contained text to store.",
            )
        try:
            text = redact_for_storage(text, field="fact text")
        except ValueError as exc:
            return _error_meta(
                str(exc),
                code="INVALID_ARGUMENT",
                field="text",
                hint="Remove secret-shaped content and retry with safe fact text.",
            )
        read_scope = self._mutation_scope_kwargs()
        old = self._store.get_fact(  # type: ignore[union-attr]
            fact_id,
            peer_id=self._peer_id,
            workspace_id=self._workspace_id,
            **read_scope,
        )
        if old is None:
            return _error_meta(
                f"active fact {fact_id} was not found",
                code="FACT_NOT_FOUND",
                field="fact_id",
                hint=(
                    "Call local_memory_search to verify the active fact_id in "
                    "the current scope before updating it."
                ),
            )
        if bool(old.get("pinned")):
            return _error_meta(
                f"fact {fact_id} is a pinned human rule; "
                "explicit human authorization is required",
                code="FACT_PINNED",
                field="fact_id",
                hint=(
                    "Ask the human to unpin it first with "
                    f"`hermes local-memory unpin {fact_id}`, then retry the update."
                ),
            )
        category = str(args.get("category") or old.get("category") or "general")
        keywords = args.get("keywords")
        importance = args.get("importance", old.get("importance", 0.6))
        old_scope = str(old.get("scope_id") or "")
        explicit_scope = args.get("scope_id") if "scope_id" in args else None
        if explicit_scope is None:
            target_scope = old_scope
            scope_move_requested = False
        else:
            target_scope = normalize_scope_id(explicit_scope)
            if not self._scope_is_writable(target_scope):
                return _error_meta(
                    "isolated session can only update facts in its own scope",
                    code="SCOPE_ISOLATED",
                    field="scope_id",
                    hint="Omit scope_id to keep the current isolated scope.",
                )
            scope_move_requested = target_scope != old_scope
            if (
                scope_move_requested
                and target_scope == ""
                and not _arg_bool(args, "allow_scope_move")
            ):
                return _error_meta(
                    "scope_id="" targets Global and would move this fact "
                    "outside its current scope",
                    code="SCOPE_MOVE_REQUIRES_CONSENT",
                    field="scope_id",
                    hint=(
                        f"Omit scope_id to keep the current scope "
                        f"({old_scope!r}), or pass allow_scope_move=true "
                        "together with scope_id="" only when a Global move "
                        "is explicitly intended."
                    ),
                )
        try:
            result = self._store.add_fact(  # type: ignore[union-attr]
                text,
                category=category,
                keywords=keywords,
                importance=importance,
                confidence=old.get("confidence", 0.7),
                trust=old.get("trust", 0.7),
                source="agent",
                supersedes_id=fact_id,
                reason="agent update",
                supersede_reason="agent update",
                peer_id=self._peer_id,
                workspace_id=self._workspace_id,
                scope_id=target_scope,
                allow_scope_move=scope_move_requested,
                trust_tier="agent_extracted",
                memory_kind=str(
                    args.get("memory_kind") or old.get("memory_kind") or ""
                ),
                source_session_id=str(getattr(self, "_session_id", "") or ""),
                reference_time=str(args.get("reference_time") or ""),
                evolution_config=self._config,
            )
        except PinnedFactError as exc:
            return _error_meta(
                str(exc),
                code="FACT_PINNED",
                field="fact_id",
                hint=(
                    "Ask the human to unpin it first with "
                    f"`hermes local-memory unpin {fact_id}`, then retry."
                ),
            )
        except ValueError as exc:
            message = str(exc)
            if "pinned human rule" in message:
                return _error_meta(
                    message,
                    code="FACT_PINNED",
                    field="fact_id",
                    hint=(
                        "Ask the human to unpin it first with "
                        f"`hermes local-memory unpin {fact_id}`, then retry."
                    ),
                )
            return _error_meta(
                message,
                code="UPDATE_FAILED",
                field="fact_id",
                hint=(
                    "Verify the fact is active in the current scope, or retry "
                    "without changing scope."
                ),
            )
        self._embed_fact(result.get("id"), text)
        self._refresh_representation()
        return _json(
            {
                "ok": True,
                "status": "updated",
                "old_fact_id": fact_id,
                "new_fact_id": result.get("id"),
                "text": text,
                "memory_kind": result.get("memory_kind"),
                "provenance_kind": result.get("provenance_kind"),
                "untrusted_notice": UNTRUSTED_HEADER,
            }
        )

    def _tool_forget(self, args: dict[str, Any]) -> str:
        try:
            fact_id = int(args.get("fact_id"))
        except (TypeError, ValueError):
            return _error_meta(
                "fact_id must be an integer",
                code="INVALID_FACT_ID",
                field="fact_id",
                hint=(
                    "Pass the integer fact_id returned by local_memory_search; "
                    "do not pass a guess or a text label."
                ),
            )
        hard = _arg_bool(args, "hard")
        purge_source = _arg_bool(args, "purge_source")
        if purge_source and not hard:
            return _error_meta(
                "purge_source requires hard=true",
                code="INVALID_ARGUMENT",
                field="purge_source",
                hint=(
                    "Set hard=true when requesting a source purge; "
                    "purge_source only applies to permanent deletes."
                ),
            )
        try:
            result = self._store.forget_fact(  # type: ignore[union-attr]
                fact_id,
                hard=hard,
                purge_source=purge_source,
                peer_id=self._peer_id,
                workspace_id=self._workspace_id,
                **self._mutation_scope_kwargs(args),
            )
        except PinnedFactError as exc:
            return _error_meta(
                str(exc),
                code="FACT_PINNED",
                field="fact_id",
                hint=(
                    "A human must run "
                    f"`hermes local-memory forget {fact_id} --allow-pinned` "
                    "to authorize deleting a pinned rule."
                ),
            )
        except ValueError as exc:
            message = str(exc)
            if "pinned human rule" in message:
                return _error_meta(
                    message,
                    code="FACT_PINNED",
                    field="fact_id",
                    hint=(
                        "A human must run "
                        f"`hermes local-memory forget {fact_id} --allow-pinned` "
                        "to authorize deleting a pinned rule."
                    ),
                )
            return _error_meta(
                message,
                code="FORGET_FAILED",
                field="fact_id",
                hint=(
                    "Call local_memory_search first and retry with the active "
                    "fact_id in the current scope."
                ),
            )
        if str(result.get("status") or "") == "not_found":
            return _error_meta(
                f"Fact {fact_id} was not found in the current scope; "
                "nothing was forgotten.",
                code="FACT_NOT_FOUND",
                field="fact_id",
                hint=(
                    "Call local_memory_search to verify the active fact_id and "
                    "scope before retrying; do not report success without it."
                ),
                status="not_found",
                id=fact_id,
            )
        if str(result.get("status") or "") in {"forgotten", "hard_deleted"}:
            self._refresh_representation()
        # Keep status/id/text as the first visible fields for tool-result cards;
        # ``ok`` stays present for backward compatibility but moves last.
        return _json(
            {
                **result,
                "ok": True,
                "untrusted_notice": UNTRUSTED_HEADER,
            }
        )

    def _tool_restore(self, args: dict[str, Any]) -> str:
        try:
            fact_id = int(args.get("fact_id"))
        except (TypeError, ValueError):
            return _error("fact_id must be an integer")
        result = self._store.restore_fact(  # type: ignore[union-attr]
            fact_id,
            peer_id=self._peer_id,
            workspace_id=self._workspace_id,
            embed_fact=self._embed_fact,
            **self._mutation_scope_kwargs(),
        )
        if str(result.get("status") or "") == "restored":
            self._refresh_representation()
        return _json(
            {
                **result,
                "ok": True,
                "untrusted_notice": UNTRUSTED_HEADER,
            }
        )

    def _tool_inspect_fact(self, args: dict[str, Any]) -> str:
        try:
            fact_id = int(args.get("fact_id"))
        except (TypeError, ValueError):
            return _error("fact_id must be an integer")
        peer_id = str(getattr(self, "_peer_id", "") or "")
        workspace_id = str(getattr(self, "_workspace_id", "") or "")
        scope_kwargs = (
            self._agent_scope_kwargs(args)
            if hasattr(self, "_scope_context") or hasattr(self, "_isolated_scope")
            else {}
        )
        lineage = self._store.fact_lineage(  # type: ignore[union-attr]
            fact_id,
            peer_id=peer_id,
            workspace_id=workspace_id,
            **scope_kwargs,
        )
        if not lineage.get("fact"):
            return _error(f"fact {fact_id} was not found")
        return _json(
            {
                "ok": True,
                "untrusted_notice": UNTRUSTED_HEADER,
                **lineage,
            }
        )

    def _tool_purge_session(self, args: dict[str, Any]) -> str:
        if self._sessions is None:
            return _error("local session index is not initialized")
        session_id = str(args.get("session_id") or "").strip()
        if not session_id:
            return _error("session_id is required")
        include_facts = _arg_bool(args, "include_facts")
        try:
            result = self._sessions.purge_session(
                session_id,
                include_facts=include_facts,
                peer_id=self._peer_id,
                workspace_id=self._workspace_id,
                **self._mutation_scope_kwargs(args),
            )
        except ValueError as exc:
            return _error(str(exc))
        return _json({"ok": True, **result})

    def _tool_list(self, args: dict[str, Any]) -> str:
        try:
            limit = int(args.get("limit", 20))
        except (TypeError, ValueError):
            limit = 20
        category = args.get("category") or None
        read_scope = self._read_scope_kwargs(
            all_scopes=_arg_bool(args, "all_scopes"),
            explicit_scope=args.get("scope_id") if "scope_id" in args else None,
        )
        rows = self._store.list_facts(  # type: ignore[union-attr]
            category=category,
            limit=limit,
            peer_id=self._peer_id,
            workspace_id=self._workspace_id,
            **read_scope,
        )
        return _json(
            {
                "ok": True,
                "untrusted_notice": UNTRUSTED_HEADER,
                "count": len(rows),
                "results": rows,
            }
        )
