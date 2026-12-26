"""LocalMemoryProvider mixin: Maintenance, admin, health, stats, and embedding tool handlers."""

from __future__ import annotations

try:
    from .provider_common import (
        _PLUGIN_VERSION,
        UNTRUSTED_HEADER,
        Any,
        Consolidator,
        _arg_bool,
        _error,
        _json,
        backup_status,
        importlib,
        normalize_embedding_provider,
        normalize_scope_id,
        record_stage,
        resolve_backup_dir,
        resolve_secret_value,
        stage_from_consolidation,
        time,
    )
except ImportError:  # direct import from the plugin directory
    from core.provider_common import (
        _PLUGIN_VERSION,
        UNTRUSTED_HEADER,
        Any,
        Consolidator,
        _arg_bool,
        _error,
        _json,
        backup_status,
        importlib,
        normalize_embedding_provider,
        normalize_scope_id,
        record_stage,
        resolve_backup_dir,
        resolve_secret_value,
        stage_from_consolidation,
        time,
    )


class ProviderAdminToolsMixin:
    """Maintenance, admin, health, stats, and embedding tool handlers."""


    def _embedding_status(self) -> str:
        provider = normalize_embedding_provider(
            self._config.get("embedding_provider")
        )
        if not bool(self._config.get("semantic_recall", False)) or provider == "none":
            return "fts_only"
        if self._embedding_index is not None and self._embedding_index.dimension_mismatch:
            return "dimension_mismatch"
        if provider == "huggingface":
            modules = (
                "torch",
                "transformers",
                "sentence_transformers",
                "numpy",
            )
            if any(importlib.util.find_spec(name) is None for name in modules):
                return "missing_dependencies"
        elif provider not in {"hash", "local-hash", "ollama", "lmstudio", "custom"}:
            key = resolve_secret_value(
                str(self._config.get("embedding_api_key_env") or ""),
                str(self._home or ""),
            )
            if not key:
                return "missing_api_key"
        if self._embedding_index is None:
            return "missing_dependencies"
        with self._embedding_lock:
            if self._embedding_last_error:
                return "endpoint_error"
        return "ready"

    def _embedding_health(self) -> dict[str, Any]:
        with self._embedding_lock:
            circuit_open = time.monotonic() < self._embedding_circuit_open_until
            failures = self._embedding_failures
            last_error = self._embedding_last_error
        return {
            "status": self._embedding_status(),
            "provider": normalize_embedding_provider(self._config.get("embedding_provider")),
            "preset": str(self._config.get("embedding_preset") or ""),
            "dimension_mismatch": bool(
                self._embedding_index is not None
                and self._embedding_index.dimension_mismatch
            ),
            "fingerprint": (
                self._embedding_index.fingerprint()
                if self._embedding_index is not None
                else {}
            ),
            "circuit_open": circuit_open,
            "consecutive_failures": failures,
            "last_error": last_error,
            "prefetch_timeout_seconds": float(
                self._config.get("embedding_prefetch_timeout", 5.0)
            ),
            "query_instruction": bool(
                self._config.get("embedding_query_instruction")
            ),
            "corpus_instruction": bool(
                self._config.get("embedding_corpus_instruction")
            ),
        }

    def _tool_stats(self) -> str:
        stats = self._store.stats()  # type: ignore[union-attr]
        if self._sessions is not None:
            stats.update(self._sessions.stats())
        if self._home is not None:
            stats["auto_capture"] = bool(self._config.get("auto_capture", True))
            stats["purge_on_session_delete"] = bool(
                self._config.get("purge_on_session_delete", False)
            )
            stats["backup"] = backup_status(
                self._store.db_path,  # type: ignore[union-attr]
                resolve_backup_dir(self._home, self._config.get("backup_dir")),
            )
            stats["semantic_recall"] = bool(self._can_embed())
            stats["llm_extraction"] = bool(
                self._config.get("llm_extraction", False)
            )
            stats["consolidation_enabled"] = bool(
                self._config.get("consolidation_enabled", True)
            )
            last_run = self._store.latest_consolidation_run(
                peer_id=self._peer_id, workspace_id=self._workspace_id
            )
            stats["last_consolidation"] = last_run
            stats["embedding_model"] = (
                self._embedder.model if self._embedder is not None else ""
            )
            stats["embedding_status"] = self._embedding_status()
            stats["embedding_preset"] = str(
                self._config.get("embedding_preset") or ""
            )
            stats["pipeline_runs"] = self._store.pipeline_summary(limit=20)
            stats["session_learnings"] = self._store.session_learning_stats()
            stats["llm_available"] = self._llm is not None
            stats["peer_id"] = self._peer_id
            stats["job_health"] = self._store.job_health()
            stats["embedding_health"] = self._embedding_health()
            stats["recall_metrics"] = self._store.recall_metrics_stats(
                max_rows=int(self._config.get("recall_metrics_max_rows", 500))
            )
            stats["embedding_timeout_seconds"] = float(
                self._config.get("embedding_timeout", 20.0)
            )
            stats["embedding_prefetch_timeout_seconds"] = float(
                self._config.get("embedding_prefetch_timeout", 5.0)
            )
            stats["plugin_version"] = _PLUGIN_VERSION
        return _json(
            {"ok": True, "untrusted_notice": UNTRUSTED_HEADER, **stats}
        )

    def _agent_scope_kwargs(
        self,
        args: dict[str, Any],
        *,
        default_all_scopes: bool = False,
    ) -> dict[str, Any]:
        if str(getattr(self, "_isolated_scope", "") or ""):
            explicit = args.get("scope_id") if "scope_id" in args else None
            return self._read_scope_kwargs(
                explicit_scope=str(explicit) if explicit is not None else None
            )
        if "all_scopes" in args and args.get("all_scopes") is not None:
            if _arg_bool(args, "all_scopes"):
                return {"all_scopes": True}
        if "scope_id" in args and args.get("scope_id") is not None:
            return {
                "scope_ids": [
                    normalize_scope_id(str(args.get("scope_id") or ""))
                ]
            }
        if default_all_scopes:
            return {"all_scopes": True}
        try:
            return self._read_scope_kwargs()
        except Exception:
            return {
                "scope_ids": [
                    normalize_scope_id(
                        str(getattr(self, "_scope_id", "") or "")
                    )
                ]
            }

    def _tool_health(self, args: dict[str, Any]) -> str:
        """Read-only health snapshot for the agent operator surface."""

        if not self._store:
            return _error("local memory is not initialized")
        args = args or {}
        config = getattr(self, "_config", {}) or {}
        try:
            from .review import build_review_queue
        except ImportError:
            from core.review import build_review_queue
        provider = str(config.get("embedding_provider") or "none").strip().lower()
        model = str(config.get("embedding_model") or "").strip()
        if not bool(config.get("semantic_recall", False)) or provider in {
            "",
            "none",
            "off",
            "disabled",
        }:
            provider, model = "", ""
        overview = self._store.database_overview(
            embedding_model=model,
            embedding_provider=provider,
        )
        scope_kwargs = self._agent_scope_kwargs(
            args, default_all_scopes=True
        )
        queue = build_review_queue(
            self._store,
            peer_id=str(getattr(self, "_peer_id", "local-user") or "local-user"),
            workspace_id=str(
                getattr(self, "_workspace_id", "hermes") or "hermes"
            ),
            item_limit=60,
            facts_limit=500,
            **scope_kwargs,
        )
        dangling = self._store.dangling_provenance_preview()
        dangling_total = sum(int(value or 0) for value in dangling.values())
        pending_conflicts = len(
            self._store.list_conflicting_observations(status="candidate")
        )
        try:
            embedding_status = self._embedding_status()
        except Exception:
            embedding_status = ""
        review_counts = dict(queue.get("counts") or {})
        return _json(
            {
                "ok": True,
                "untrusted_notice": UNTRUSTED_HEADER,
                "read_only": True,
                "embedding_status": embedding_status,
                "db": overview.get("db") or {},
                "health": overview.get("health") or {},
                "retrieval": overview.get("retrieval") or {},
                "evolution": overview.get("evolution") or {},
                "review": {
                    "counts": review_counts,
                    "coverage": queue.get("coverage") or {},
                    "audit": queue.get("audit") or {},
                },
                "review_counts": review_counts,
                "pending_observation_conflicts": pending_conflicts,
                "dangling_provenance": {
                    **dangling,
                    "total": dangling_total,
                },
            }
        )

    def _tool_consolidate(self, args: dict[str, Any]) -> str:
        if not self._store:
            return _error("local memory is not initialized")
        started = time.perf_counter()
        result = Consolidator(
            self._store,
            embeddings=self._embedding_index,
            config=self._config,
            llm=self._llm,
        ).run(
            peer_id=self._peer_id,
            workspace_id=self._workspace_id,
            scope_id=self._event_scope(),
            dry_run=_arg_bool(args, "dry_run"),
        )
        record_stage(
            self._store,
            stage_from_consolidation(
                result, (time.perf_counter() - started) * 1000.0
            ),
        )
        return _json(
            {"ok": True, "untrusted_notice": UNTRUSTED_HEADER, **result}
        )

    def _tool_reindex(self, args: dict[str, Any]) -> str:
        if self._embedding_index is None or self._embedder is None:
            return _error(
                "semantic recall is not configured; set semantic_recall=true and "
                "embedding_provider in local_memory.json"
            )
        target = str(args.get("target") or "all").lower()
        if target not in {"all", "facts", "summaries"}:
            return _error("target must be all, facts, or summaries")
        cleared = 0
        if _arg_bool(args, "force"):
            owner_type = {"facts": "fact", "summaries": "summary"}.get(target)
            cleared = self._embedding_index.clear(owner_type=owner_type)
        result = self._embedding_index.backfill(
            target=target,
            batch_size=int(self._config.get("embedding_batch_size", 32)),
        )
        return _json({"ok": True, "cleared": cleared, **result})
