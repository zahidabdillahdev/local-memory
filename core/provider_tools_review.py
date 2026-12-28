"""LocalMemoryProvider mixin: Review, approval, observation, profile, and feedback tool handlers."""

from __future__ import annotations

try:
    from .provider_common import (
        UNTRUSTED_HEADER,
        Any,
        Consolidator,
        Distiller,
        DistillOptions,
        _arg_bool,
        _error,
        _json,
        import_builtin_memories,
        promote_fact_to_builtin,
        promotion_available,
        target_for_fact,
    )
except ImportError:  # direct import from the plugin directory
    from core.provider_common import (
        UNTRUSTED_HEADER,
        Any,
        Consolidator,
        Distiller,
        DistillOptions,
        _arg_bool,
        _error,
        _json,
        import_builtin_memories,
        promote_fact_to_builtin,
        promotion_available,
        target_for_fact,
    )


class ProviderReviewToolsMixin:
    """Review, approval, observation, profile, and feedback tool handlers."""


    def _tool_review(self, args: dict[str, Any]) -> str:
        """Read-only review queue or dry-run observation revalidation."""

        if not self._store:
            return _error("local memory is not initialized")
        args = args or {}
        action = str(args.get("action") or "list").strip().lower()
        if action not in {"list", "revalidate"}:
            return _error("action must be 'list' or 'revalidate'")
        if action == "revalidate":
            # Strictly dry-run: ignore any caller-supplied apply flag.
            report = self._store.revalidate_observation_conflicts(
                apply=False,
                peer_id=str(
                    getattr(self, "_peer_id", "local-user") or "local-user"
                ),
                workspace_id=str(
                    getattr(self, "_workspace_id", "hermes") or "hermes"
                ),
                **self._agent_scope_kwargs(args),
            )
            return _json(
                {
                    "ok": bool(report.get("ok", True)),
                    "untrusted_notice": UNTRUSTED_HEADER,
                    "action": "revalidate",
                    "read_only": True,
                    "dry_run": True,
                    "applied": False,
                    **report,
                }
            )
        try:
            from .review import build_review_queue
        except ImportError:
            from core.review import build_review_queue
        try:
            raw_limit = args.get("limit", 60)
            limit = int(raw_limit if raw_limit is not None else 60)
        except (TypeError, ValueError):
            limit = 60
        try:
            raw_facts_limit = args.get("facts_limit", 500)
            facts_limit = int(
                raw_facts_limit if raw_facts_limit is not None else 500
            )
        except (TypeError, ValueError):
            facts_limit = 500
        raw_max_pairs = args.get("max_pairs")
        try:
            max_pairs = (
                max(1, min(500000, int(raw_max_pairs)))
                if raw_max_pairs not in (None, "")
                else None
            )
        except (TypeError, ValueError):
            max_pairs = None
        scope_kwargs = self._agent_scope_kwargs(args)
        queue = build_review_queue(
            self._store,
            peer_id=str(getattr(self, "_peer_id", "local-user") or "local-user"),
            workspace_id=str(
                getattr(self, "_workspace_id", "hermes") or "hermes"
            ),
            item_limit=limit,
            facts_limit=facts_limit,
            max_pairs=max_pairs,
            **scope_kwargs,
        )
        return _json(
            {
                "ok": True,
                "untrusted_notice": UNTRUSTED_HEADER,
                "action": "list",
                "read_only": True,
                **queue,
            }
        )

    def _tool_observations(self, args: dict[str, Any]) -> str:
        if not self._store:
            return _error("local memory is not initialized")
        try:
            limit = int(args.get("limit", 20))
        except (TypeError, ValueError):
            limit = 20
        rows = self._store.list_observations(
            status=str(args.get("status") or ""),
            limit=max(1, min(limit, 100)),
            peer_id=self._peer_id,
            workspace_id=self._workspace_id,
            **self._agent_scope_kwargs(args),
        )
        return _json(
            {
                "ok": True,
                "untrusted_notice": UNTRUSTED_HEADER,
                "count": len(rows),
                "results": rows,
            }
        )

    def _tool_pending(self, args: dict[str, Any]) -> str:
        if not self._store:
            return _error("local memory is not initialized")
        try:
            limit = max(1, min(100, int(args.get("limit", 20))))
        except (TypeError, ValueError):
            limit = 20
        read_scope = self._read_scope_kwargs(
            all_scopes=_arg_bool(args, "all_scopes"),
            explicit_scope=args.get("scope_id") if "scope_id" in args else None,
        )
        rows = self._store.list_observations(
            status="candidate",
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

    def _approve_one(
        self,
        observation_id: int,
        scope_kwargs: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if not self._store or self._resolver is None:
            return {"status": "error", "error": "local memory is not initialized"}
        if scope_kwargs is None:
            scope_kwargs = self._mutation_scope_kwargs()
        observation = self._store.get_observation(
            observation_id,
            peer_id=self._peer_id,
            workspace_id=self._workspace_id,
            **scope_kwargs,
        )
        if observation is None:
            return {"status": "not_found", "id": observation_id}
        if str(observation.get("status")) != "candidate":
            return {
                "status": "skipped",
                "id": observation_id,
                "reason": f"status is {observation.get('status')}",
            }
        result = self._resolver.resolve(
            observation,
            peer_id=str(observation.get("peer_id") or self._peer_id),
            workspace_id=str(observation.get("workspace_id") or self._workspace_id),
            scope_id=str(observation.get("scope_id") or ""),
            source_event_id=observation.get("event_id"),
            approve_conflict=True,
        )
        if str(result.get("status") or "") in {"created", "duplicate", "superseded"}:
            self._refresh_representation()
        return result

    def _candidate_observation_batches(
        self, scope_kwargs: dict[str, Any]
    ) -> Any:
        before_id: int | None = None
        while True:
            rows = self._store.list_observations(  # type: ignore[union-attr]
                status="candidate",
                limit=200,
                peer_id=self._peer_id,
                workspace_id=self._workspace_id,
                before_id=before_id,
                **scope_kwargs,
            )
            if not rows:
                break
            yield rows
            before_id = min(int(row["id"]) for row in rows)
            if len(rows) < 200:
                break

    def _tool_approve(self, args: dict[str, Any]) -> str:
        if not self._store or self._resolver is None:
            return _error("local memory is not initialized")
        if _arg_bool(args, "all"):
            try:
                minimum = max(0.0, min(1.0, float(args.get("min_confidence", 0.0))))
            except (TypeError, ValueError):
                minimum = 0.0
            scope_kwargs = self._mutation_scope_kwargs(args)
            results = []
            for rows in self._candidate_observation_batches(scope_kwargs):
                for row in rows:
                    if float(row.get("confidence") or 0.0) < minimum:
                        continue
                    results.append(
                        self._approve_one(int(row["id"]), scope_kwargs)
                    )
            return _json(
                {
                    "ok": True,
                    "untrusted_notice": UNTRUSTED_HEADER,
                    "approved": sum(
                        1 for item in results if item.get("status") in {"created", "duplicate", "superseded"}
                    ),
                    "results": results,
                }
            )
        try:
            observation_id = int(args.get("id"))
        except (TypeError, ValueError):
            return _error("id is required unless all=true")
        return _json(
            {
                "ok": True,
                "untrusted_notice": UNTRUSTED_HEADER,
                **self._approve_one(
                    observation_id, self._mutation_scope_kwargs(args)
                ),
            }
        )

    def _tool_reject(self, args: dict[str, Any]) -> str:
        if not self._store:
            return _error("local memory is not initialized")
        if _arg_bool(args, "all"):
            scope_kwargs = self._mutation_scope_kwargs(args)
            rejected = 0
            for rows in self._candidate_observation_batches(scope_kwargs):
                for row in rows:
                    self._store.resolve_observation(int(row["id"]), "rejected")
                    rejected += 1
            return _json({"ok": True, "rejected": rejected})
        try:
            observation_id = int(args.get("id"))
        except (TypeError, ValueError):
            return _error("id is required unless all=true")
        observation = self._store.get_observation(
            observation_id,
            peer_id=self._peer_id,
            workspace_id=self._workspace_id,
            **self._mutation_scope_kwargs(args),
        )
        if observation is None:
            return _error(f"observation {observation_id} not found")
        self._store.resolve_observation(observation_id, "rejected")
        return _json({"ok": True, "id": observation_id, "status": "rejected"})

    def _tool_promote(self, args: dict[str, Any]) -> str:
        if not promotion_available():
            return _error(
                "built-in memory tool is unavailable; promotion is disabled"
            )
        if not self._store:
            return _error("local memory is not initialized")
        try:
            fact_id = int(args.get("fact_id"))
        except (TypeError, ValueError):
            return _error("fact_id is required")
        fact = self._store.get_fact(
            fact_id,
            peer_id=self._peer_id,
            workspace_id=self._workspace_id,
            **self._read_scope_kwargs(),
        )
        if fact is None:
            return _error(f"active fact {fact_id} not found")
        target = str(args.get("target") or "auto")
        result = promote_fact_to_builtin(fact, target=target)
        return _json(
            {
                "ok": bool(result.get("success")),
                "fact_id": fact_id,
                "target": target_for_fact(fact, target),
                **result,
            }
        )

    def _tool_import_builtin(self, args: dict[str, Any]) -> str:
        if not self._store:
            return _error("local memory is not initialized")
        result = import_builtin_memories(
            self._store,
            peer_id=self._peer_id,
            workspace_id=self._workspace_id,
            scope_id=self._write_scope("general"),
            dry_run=_arg_bool(args, "dry_run"),
            embed_fact=self._embed_fact,
            duplicate_check=self._find_duplicate_fact,
            evolution_config=self._config,
        )
        return _json(
            {"ok": True, "untrusted_notice": UNTRUSTED_HEADER, **result}
        )

    def _tool_feedback(self, args: dict[str, Any]) -> str:
        """Persist operator/agent retrieval feedback for one fact."""

        if not self._store:
            return _error("local memory is not initialized")
        try:
            fact_id = int(args.get("fact_id"))
        except (TypeError, ValueError):
            return _error("fact_id must be an integer")
        signal = str(args.get("signal") or "").strip().lower()
        scope_kwargs: dict[str, Any] = {}
        if hasattr(self, "_peer_id"):
            scope_kwargs["peer_id"] = self._peer_id
        if hasattr(self, "_workspace_id"):
            scope_kwargs["workspace_id"] = self._workspace_id
        if hasattr(self, "_scope_context") or hasattr(self, "_isolated_scope"):
            scope_kwargs.update(self._mutation_scope_kwargs())
        try:
            record = self._store.record_feedback(
                fact_id,
                signal,
                query=str(args.get("query") or ""),
                reason=str(args.get("reason") or ""),
                source="agent",
                **scope_kwargs,
            )
        except Exception as exc:
            return _error(str(exc))
        return _json({"ok": True, "feedback": record})

    def _tool_improve(self, args: dict[str, Any]) -> str:
        if not self._store or self._sessions is None:
            return _error("local memory is not initialized")
        read_scope = self._read_scope_kwargs()
        options = DistillOptions(
            session_id=str(args.get("session") or ""),
            since=str(args.get("since") or ""),
            budget=int(args.get("budget", 5) or 5),
            auto_accept=_arg_bool(args, "auto_accept"),
            dry_run=_arg_bool(args, "dry_run"),
            peer_id=self._peer_id,
            workspace_id=self._workspace_id,
            scope_id=self._event_scope(),
            scope_ids=read_scope.get("scope_ids"),
            all_scopes=bool(read_scope.get("all_scopes", False)),
            isolated_scope=str(getattr(self, "_isolated_scope", "") or ""),
        )
        result = Distiller(
            self._store,
            self._sessions,
            llm=self._llm,
            config=self._config,
        ).run(options)
        return _json(
            {"untrusted_notice": UNTRUSTED_HEADER, **result}
        )

    @staticmethod
    def _profile_fact_item(row: dict[str, Any]) -> dict[str, Any]:
        return {
            "id": int(row.get("id") or 0),
            "text": str(row.get("text") or ""),
            "category": str(row.get("category") or ""),
            "memory_kind": str(row.get("memory_kind") or ""),
            "provenance_kind": str(row.get("provenance_kind") or ""),
            "importance": float(row.get("importance") or 0.0),
            "confidence": float(row.get("confidence") or 0.0),
            "pinned": bool(row.get("pinned")),
            "source_span_start": row.get("source_span_start"),
            "source_span_end": row.get("source_span_end"),
        }

    def _profile_sections(self, read_scope: dict[str, Any]) -> dict[str, Any]:
        """Structured profile: one list per memory kind plus open unknowns."""

        if self._store is None:
            return {}
        sections: dict[str, Any] = {}
        for kind in ("identity", "knowledge", "context", "instruction"):
            try:
                rows = self._store.list_facts(
                    limit=10,
                    memory_kind=kind,
                    order_by="importance",
                    peer_id=self._peer_id,
                    workspace_id=self._workspace_id,
                    **read_scope,
                )
            except Exception:
                rows = []
            sections[kind] = [self._profile_fact_item(row) for row in rows]
        try:
            pinned = self._store.list_facts(
                limit=10,
                pinned_only=True,
                peer_id=self._peer_id,
                workspace_id=self._workspace_id,
                **read_scope,
            )
        except Exception:
            pinned = []
        seen = {item["id"] for item in sections["instruction"]}
        for row in pinned:
            item = self._profile_fact_item(row)
            if item["id"] and item["id"] not in seen:
                sections["instruction"].append(item)
                seen.add(item["id"])
        try:
            unknowns = self._store.list_conflicting_observations(
                status="candidate",
                peer_id=self._peer_id,
                workspace_id=self._workspace_id,
                limit=5,
                order="desc",
                **read_scope,
            )
        except Exception:
            unknowns = []
        sections["unknowns"] = [
            {
                "id": int(row.get("id") or 0),
                "text": str(row.get("text") or ""),
                "conflicts_with": row.get("conflicts_with"),
                "reason": str(row.get("conflict_reason") or ""),
                "confidence": float(row.get("confidence") or 0.0),
            }
            for row in unknowns
        ]
        return sections

    def _tool_profile(self) -> str:
        if not self._store:
            return _error("local memory is not initialized")
        read_scope = self._read_scope_kwargs()
        representation = self._store.latest_representation(
            peer_id=self._peer_id,
            workspace_id=self._workspace_id,
            **read_scope,
        )
        if representation is None:
            result = Consolidator(
                self._store,
                embeddings=self._embedding_index,
                config=self._config,
            ).run(
                peer_id=self._peer_id,
                workspace_id=self._workspace_id,
                scope_id=self._event_scope(),
            )
            representation = self._store.latest_representation(
                peer_id=self._peer_id,
                workspace_id=self._workspace_id,
                **read_scope,
            )
            if representation is None:
                return _json(
                    {
                        "ok": True,
                        "untrusted_notice": UNTRUSTED_HEADER,
                        "representation": result.get("representation", ""),
                        "sections": self._profile_sections(read_scope),
                    }
                )
        return _json(
            {
                "ok": True,
                "untrusted_notice": UNTRUSTED_HEADER,
                "representation": representation,
                "sections": self._profile_sections(read_scope),
            }
        )
