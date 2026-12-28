"""CLI for local-memory approval, consolidation, and profile inspection.

Only the CLI is exposed here; there is intentionally no Desktop surface.
"""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import json
import os
import re
import shutil
import sqlite3
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

try:  # package import from the provider
    from .choices import (
        CATEGORIES,
        CONFLICT_POLICIES,
        EMBEDDING_PRESETS,
        LINK_RELATIONS,
        OUTCOME_STATUSES,
        OUTPUT_MODES,
    )
    from .paths import display_path as _display_path
except ImportError:  # direct import from the plugin directory
    from core.choices import (
        CATEGORIES,
        CONFLICT_POLICIES,
        EMBEDDING_PRESETS,
        LINK_RELATIONS,
        OUTCOME_STATUSES,
        OUTPUT_MODES,
    )
    from core.paths import display_path as _display_path

# Parser-time imports stay dependency-free (``choices`` and ``paths`` only).
# Each handler imports the modules it needs inside its own body, so Hermes can
# build the `hermes local-memory` argparse tree without loading SQLite, torch,
# doctors, or session machinery.  The map below is the single source of truth
# for those dependencies and also backs module-level attribute access
# (``cli.MemoryStore``) for tests and external callers.
_LAZY_IMPORTS: dict[str, str] = {
    "_config_path": "config",
    "_load_config": "config",
    "_resolve_db_path": "config",
    "_since_cutoff": "distill",
    "apply_repairs": "doctor",
    "approve_observation": "extraction",
    "audit_fact_conflicts": "conflict",
    "backup_if_due": "maintenance",
    "backup_now": "maintenance",
    "backup_status": "maintenance",
    "build_embedder": "embeddings",
    "build_prefetch_block": "recall",
    "build_repair_plan": "doctor",
    "build_review_queue": "review",
    "collect_checks": "doctor",
    "Consolidator": "consolidation",
    "DEFAULT_GLOBAL_CATEGORIES": "scoping",
    "DEFAULT_PROJECT_CATEGORIES": "scoping",
    "derive_keywords": "store",
    "display_session_counts": "sessions",
    "Distiller": "distill",
    "DistillOptions": "distill",
    "Dreamer": "dream",
    "embedding_fallback_reason": "doctor",
    "embedding_setup_values": "config",
    "EmbeddingIndex": "embeddings",
    "fix_orphan_rows": "doctor",
    "format_preview": "preview",
    "format_review_coverage": "review",
    "health_state": "render",
    "import_builtin_memories": "builtin_import",
    "import_export": "portability",
    "inspect_backup": "maintenance",
    "is_isolated_scope": "scoping",
    "is_profile_query": "recall",
    "list_backups": "maintenance",
    "load_raw_config": "config",
    "MemoryStore": "store",
    "normalize_link_relation": "store",
    "normalize_scope_id": "scoping",
    "normalize_temporal_time": "store",
    "pii_redacted_logs": "privacy",
    "preview_event_prune": "sessions",
    "preview_local_memory": "preview",
    "preview_session_purge": "sessions",
    "print_doctor": "render",
    "print_dream": "render",
    "print_facts": "render",
    "print_health": "render",
    "print_json": "render",
    "print_pending": "render",
    "print_search": "render",
    "print_status": "render",
    "promote_fact_to_builtin": "promotion",
    "query_terms": "store",
    "read_scope_ids": "scoping",
    "read_session": "sessions",
    "read_sessions": "sessions",
    "ReadOnlyStore": "store",
    "record_stage": "stages",
    "redact_pii": "privacy",
    "resolve_backup_dir": "maintenance",
    "resolve_backup_path": "maintenance",
    "resolve_hermes_home": "config",
    "resolve_scope": "scoping",
    "resolve_secret_value": "embeddings",
    "restore_backup": "maintenance",
    "route_scope": "scoping",
    "save_user_config_keys": "config",
    "SCHEMA_VERSION": "store",
    "SchemaVersionError": "store",
    "scope_kind": "scoping",
    "scope_label": "scoping",
    "SessionRecall": "sessions",
    "stage_from_consolidation": "stages",
    "stage_from_dream": "stages",
    "write_export": "portability",
}




if TYPE_CHECKING:  # pragma: no cover - annotation-only names
    from .store import MemoryStore


def _load_core_module(module_name: str) -> Any:
    """Import a sibling core module from either package layout."""

    try:
        return importlib.import_module(f".{module_name}", __package__)
    except ImportError:  # direct import from the plugin directory
        return importlib.import_module(f"core.{module_name}")


def __getattr__(name: str) -> Any:
    """Resolve a handler dependency on first use and cache it on this module."""

    module_name = _LAZY_IMPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(_load_core_module(module_name), name)
    globals()[name] = value
    return value

ACTIVE_READY_MESSAGE = (
    "Your local-memory is active and ready. Run 'hermes local-memory doctor' "
    "to check your setup or 'hermes local-memory tui' to open the TUI."
)


def _home() -> Path:
    from .config import resolve_hermes_home
    return resolve_hermes_home()


def _config(home: Path) -> dict[str, Any]:
    from .config import _load_config, load_raw_config
    config = _load_config(home)
    # Doctor understands these cache hints even though they are not part of
    # the provider's DEFAULT_CONFIG surface.
    raw = load_raw_config(home)
    for key in ("embedding_cache_dir", "huggingface_cache_dir"):
        if key in raw:
            config[key] = raw[key]
    return config


def _db_path(home: Path, config: dict[str, Any]) -> Path:
    from .config import _resolve_db_path
    return _resolve_db_path(home, config)


def _peer_id(args: argparse.Namespace, config: dict[str, Any]) -> str:
    """Resolve the CLI peer from an explicit flag or local_memory.json."""

    raw = getattr(args, "peer", None)
    explicit = bool(getattr(args, "_peer_explicit", False))
    if raw not in (None, "local-user"):
        explicit = True
    value = raw if explicit and raw is not None else config.get("peer_id")
    if value is None:
        value = raw
    return str(value or "local-user").strip() or "local-user"


def _scope_settings(
    args: argparse.Namespace,
    config: dict[str, Any],
) -> tuple[str, dict[str, Any]]:
    from .scoping import normalize_scope_id, read_scope_ids, resolve_scope
    workspace = str(
        getattr(args, "workspace", None)
        or config.get("workspace_id")
        or "hermes"
    ).strip() or "hermes"
    if bool(getattr(args, "all_scopes", False)):
        return workspace, {"all_scopes": True}
    raw_scope = getattr(args, "scope", None)
    if raw_scope is not None:
        return workspace, {"scope_ids": [normalize_scope_id(raw_scope)]}
    if config.get("auto_scope", True):
        context = resolve_scope(Path.cwd())
        return workspace, {"scope_ids": read_scope_ids(context.scope_id)}
    return workspace, {
        "scope_ids": [normalize_scope_id(config.get("scope_id") or "")]
    }


def _active_scope_from(scope: dict[str, Any]) -> str:
    if scope.get("all_scopes"):
        return ""
    if "scope_id" in scope:
        return str(scope.get("scope_id") or "")
    values = [str(item or "") for item in scope.get("scope_ids") or []]
    return next((value for value in reversed(values) if value), "")


def _write_scope_for(
    args: argparse.Namespace,
    config: dict[str, Any],
    category: str,
) -> str:
    from .scoping import (
        DEFAULT_GLOBAL_CATEGORIES,
        DEFAULT_PROJECT_CATEGORIES,
        normalize_scope_id,
        resolve_scope,
        route_scope,
    )
    raw_scope = getattr(args, "scope", None)
    if raw_scope is not None:
        return normalize_scope_id(raw_scope)
    if config.get("auto_scope", True):
        context = resolve_scope(Path.cwd())
        return route_scope(
            context,
            category,
            global_categories=config.get(
                "global_categories", list(DEFAULT_GLOBAL_CATEGORIES)
            ),
            project_categories=config.get(
                "project_categories", list(DEFAULT_PROJECT_CATEGORIES)
            ),
        )
    return normalize_scope_id(config.get("scope_id") or "")


def _embedder(config: dict[str, Any]):
    from .embeddings import build_embedder
    try:
        return build_embedder(config)
    except Exception:
        return None


def _resolve_one(
    store: MemoryStore,
    observation_id: int,
    *,
    resolved_by: str = "local-user",
    resolution_reason: str = "",
    evolution_config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    from .extraction import approve_observation
    observation = store.get_observation(observation_id)
    if observation is None:
        return {"status": "not_found", "id": observation_id}
    if str(observation.get("status")) != "candidate":
        return {
            "status": "skipped",
            "id": observation_id,
            "reason": f"status is {observation.get('status')}",
        }
    return approve_observation(
        store,
        observation,
        actor=resolved_by,
        reason=resolution_reason,
        evolution_config=evolution_config,
    )


def _pending(args: argparse.Namespace) -> int:
    from .render import print_json, print_pending
    from .store import MemoryStore
    home = _home()
    config = _config(home)
    store = MemoryStore(_db_path(home, config))
    try:
        workspace, scope = _scope_settings(args, config)
        peer_id = _peer_id(args, config)
        rows = store.list_observations(
            status="candidate",
            limit=max(1, min(200, int(args.limit))),
            peer_id=peer_id,
            workspace_id=workspace,
            **scope,
        )
        if getattr(args, "json", False):
            print_json({"count": len(rows), "observations": rows})
        else:
            print_pending(rows, verbose=bool(getattr(args, "verbose", False)))
        return 0
    finally:
        store.close()


def _candidate_batches(
    store: MemoryStore,
    *,
    workspace: str,
    scope: dict[str, Any],
    peer_id: str = "local-user",
) -> Any:
    before_id: int | None = None
    while True:
        rows = store.list_observations(
            status="candidate",
            limit=200,
            peer_id=peer_id,
            workspace_id=workspace,
            before_id=before_id,
            **scope,
        )
        if not rows:
            break
        yield rows
        before_id = min(int(row["id"]) for row in rows)
        if len(rows) < 200:
            break


def _approve(args: argparse.Namespace) -> int:
    from .store import MemoryStore
    home = _home()
    config = _config(home)
    store = MemoryStore(_db_path(home, config))
    try:
        if args.all:
            workspace, scope = _scope_settings(args, config)
            peer_id = _peer_id(args, config)
            results = []
            for rows in _candidate_batches(
                store,
                workspace=workspace,
                scope=scope,
                peer_id=peer_id,
            ):
                results.extend(
                    _resolve_one(
                        store,
                        int(row["id"]),
                        resolved_by=str(getattr(args, "by", "local-user")),
                        resolution_reason=str(getattr(args, "reason", "")),
                        evolution_config=config,
                    )
                    for row in rows
                )
            print(json.dumps(results, indent=2, ensure_ascii=False))
            return 0
        if args.id is None:
            print("local-memory approve: pass an id or --all", file=sys.stderr)
            return 2
        print(
            json.dumps(
                _resolve_one(
                    store,
                    int(args.id),
                    resolved_by=str(getattr(args, "by", "local-user")),
                    resolution_reason=str(getattr(args, "reason", "")),
                    evolution_config=config,
                ),
                indent=2,
                ensure_ascii=False,
            )
        )
        return 0
    finally:
        store.close()


def _resolve(args: argparse.Namespace) -> int:
    from .render import print_json
    from .store import MemoryStore
    home = _home()
    config = _config(home)
    store = MemoryStore(_db_path(home, config))
    try:
        kind = str(getattr(args, "kind", "lesson") or "lesson")
        decision = str(getattr(args, "decision", "approve") or "approve")
        by = str(getattr(args, "by", "local-user") or "local-user")
        reason = str(getattr(args, "reason", "") or "")
        if kind == "lesson":
            if decision == "reject":
                result = store.reject_session_learning(
                    int(args.id), resolved_by=by, resolution_reason=reason
                )
            else:
                result = store.promote_session_learning(
                    int(args.id),
                    resolved_by=by,
                    resolution_reason=reason,
                    evolution_config=config,
                )
        else:
            result = store.resolve_observation(
                int(args.id),
                "accepted" if decision != "reject" else "rejected",
                resolved_by=by,
                resolution_reason=reason,
            )
        if getattr(args, "json", False):
            print_json(result)
        else:
            print(json.dumps(result, indent=2, ensure_ascii=False))
        return 0
    finally:
        store.close()


def _reject(args: argparse.Namespace) -> int:
    from .store import MemoryStore
    home = _home()
    config = _config(home)
    store = MemoryStore(_db_path(home, config))
    try:
        if args.all:
            workspace, scope = _scope_settings(args, config)
            peer_id = _peer_id(args, config)
            rejected = 0
            for rows in _candidate_batches(
                store,
                workspace=workspace,
                scope=scope,
                peer_id=peer_id,
            ):
                for row in rows:
                    store.resolve_observation(
                        int(row["id"]),
                        "rejected",
                        resolved_by=str(getattr(args, "by", "local-user")),
                        resolution_reason=str(getattr(args, "reason", "")),
                    )
                    rejected += 1
            print(f"Rejected {rejected} pending observation(s).")
            return 0
        if args.id is None:
            print("local-memory reject: pass an id or --all", file=sys.stderr)
            return 2
        observation = store.get_observation(int(args.id))
        if observation is None:
            print(f"Observation {args.id} not found.", file=sys.stderr)
            return 2
        store.resolve_observation(
            int(args.id),
            "rejected",
            resolved_by=str(getattr(args, "by", "local-user")),
            resolution_reason=str(getattr(args, "reason", "")),
        )
        print(f"Rejected observation {args.id}.")
        return 0
    finally:
        store.close()


def _promote(args: argparse.Namespace) -> int:
    from .promotion import promote_fact_to_builtin
    from .store import MemoryStore
    home = _home()
    config = _config(home)
    store = MemoryStore(_db_path(home, config))
    try:
        workspace, scope = _scope_settings(args, config)
        fact = store.get_fact(
            int(args.fact_id),
            workspace_id=workspace,
            **scope,
        )
        if fact is None:
            print(f"Active fact {args.fact_id} not found.", file=sys.stderr)
            return 2
        result = promote_fact_to_builtin(fact, target=args.target)
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return 0 if result.get("success") else 1
    finally:
        store.close()


def _profile(args: argparse.Namespace) -> int:
    from .consolidation import Consolidator
    from .embeddings import EmbeddingIndex
    from .store import MemoryStore
    home = _home()
    config = _config(home)
    args.peer = _peer_id(args, config)
    store = MemoryStore(_db_path(home, config))
    try:
        workspace, scope = _scope_settings(args, config)
        scope_id = _active_scope_from(scope)
        representation = store.latest_representation(
            peer_id=args.peer, workspace_id=workspace, **scope
        )
        if representation is None:
            embedder = _embedder(config)
            index = EmbeddingIndex(store.db_path, embedder) if embedder else None
            try:
                Consolidator(store, embeddings=index, config=config).run(
                    peer_id=args.peer,
                    workspace_id=workspace,
                    scope_id=scope_id,
                )
            finally:
                if index is not None:
                    index.close()
            representation = store.latest_representation(
                peer_id=args.peer, workspace_id=workspace, **scope
            )
        if representation is None:
            print("No representation yet.")
            return 0
        print(representation.get("text") or "")
        return 0
    finally:
        store.close()


def _improve(args: argparse.Namespace) -> int:
    from .distill import Distiller, DistillOptions
    from .render import print_json
    from .sessions import SessionRecall
    from .store import MemoryStore
    home = _home()
    config = _config(home)
    args.peer = _peer_id(args, config)
    store = MemoryStore(_db_path(home, config))
    sessions = SessionRecall(store.db_path, store=store)
    try:
        workspace, scope = _scope_settings(args, config)
        llm = None
        try:
            from agent.plugin_llm import PluginLlm

            llm = PluginLlm(plugin_id="local-memory")
        except Exception:
            llm = None
        options = DistillOptions(
            session_id=str(getattr(args, "session", "") or ""),
            since=str(getattr(args, "since", "") or ""),
            budget=int(getattr(args, "budget", 5) or 5),
            auto_accept=bool(getattr(args, "auto_accept", False)),
            dry_run=bool(getattr(args, "dry_run", False)),
            peer_id=str(args.peer),
            workspace_id=workspace,
            scope_id=_active_scope_from(scope),
            scope_ids=scope.get("scope_ids"),
            all_scopes=bool(scope.get("all_scopes", False)),
        )
        result = Distiller(
            store, sessions, llm=llm, config=config
        ).run(options)
        if getattr(args, "json", False):
            print_json(result)
        else:
            overall = result.get("overall") or {}
            print(
                f"improve: {overall.get('status')} "
                f"items={overall.get('items_out')} "
                f"llm_calls={overall.get('llm_calls')}"
            )
            for run in result.get("runs") or []:
                print(
                    f"  {run.get('session_id') or '-'}: "
                    f"{run.get('status')} ({run.get('reason') or 'ok'})"
                )
        return 0 if result.get("ok") else 1
    finally:
        sessions.close()
        store.close()


def _quality(args: argparse.Namespace) -> int:
    from .distill import _since_cutoff
    from .doctor import embedding_fallback_reason
    from .render import print_json
    from .scoping import normalize_scope_id
    from .store import MemoryStore
    home = _home()
    config = _config(home)
    store = MemoryStore(_db_path(home, config))
    try:
        cutoff = _since_cutoff(str(getattr(args, "since", "") or "7d"))
        raw_scope = getattr(args, "scope", None)
        scope_ids = (
            [normalize_scope_id(raw_scope)] if raw_scope is not None else None
        )
        try:
            from .doctor import _embedding_status
        except ImportError:
            from core.doctor import _embedding_status
        embedding_status, embedding_details = _embedding_status(
            config, db_path=store.db_path
        )
        result = store.quality_report(
            since=cutoff,
            max_rows=int(config.get("recall_metrics_max_rows", 500)),
            scope_ids=scope_ids,
            all_scopes=scope_ids is None,
            embedding_status=embedding_status,
        )
        result["pipeline_runs"] = store.pipeline_summary(limit=20)["by_kind"]
        result["embedding_status"] = embedding_status
        result["fallback_reason"] = (
            "" if embedding_status == "ready"
            else embedding_fallback_reason(embedding_status)
        )
        result["embedding"] = {
            "status": embedding_status,
            "fallback_reason": result["fallback_reason"],
            "details": embedding_details,
        }
        if getattr(args, "json", False):
            print_json(result)
        else:
            print(
                f"recalls={result['total_recalls']} "
                f"empty={result['empty_rate']:.0%} "
                f"gate_drop={result['gate_drop_rate']:.0%} "
                f"fallback={result['embedding_fallback_rate']:.0%} "
                f"p50={result['latency_ms_p50']}ms p95={result['latency_ms_p95']}ms "
                f"stale={result['stale_active_facts']} "
                f"conflicts={result['open_conflicts']} "
                f"obs_conflicts={result.get('pending_observation_conflicts', 0)} "
                f"lesson_candidates={result['pending_session_learnings']} "
                f"feedback_helpful={result['helpful_count']} "
                f"feedback_harmful={result['harmful_count']} "
                f"feedback_stale={result['flagged_stale_count']} "
                f"embedding={result['embedding_status']} "
                f"fallback={result['fallback_reason'] or '-'}"
            )
            current = result.get("current_mode") or {}
            print(
                f"current_mode={current.get('mode', 'unknown')} "
                f"samples={current.get('sample_count', 0)} "
                f"p50={current.get('latency_ms_p50', 0)}ms "
                f"p95={current.get('latency_ms_p95', 0)}ms "
                f"cold={current.get('cold_samples', 0)} "
                f"warm={current.get('warm_samples', 0)} "
                f"historical_fallback_rate="
                f"{current.get('historical_fallback_rate', 0)}"
            )
        return 0
    finally:
        store.close()


def _trace(args: argparse.Namespace) -> int:
    from .doctor import embedding_fallback_reason
    from .embeddings import EmbeddingIndex
    from .recall import build_prefetch_block, is_profile_query
    from .render import print_json
    from .sessions import SessionRecall
    from .store import (
        MemoryStore,
        SchemaVersionError,
        normalize_temporal_time,
        query_terms,
    )
    home = _home()
    config = _config(home)
    args.peer = _peer_id(args, config)
    store = None
    sessions = None
    index = None
    try:
        store = MemoryStore(_db_path(home, config))
        sessions = SessionRecall(store.db_path, store=store)
        embedder = _embedder(config)
        try:
            index = EmbeddingIndex(store.db_path, embedder) if embedder else None
        except (sqlite3.Error, OSError) as exc:
            index = None
            print(
                f"local-memory trace: vector index unavailable, lexical only: {exc}",
                file=sys.stderr,
            )
    except (sqlite3.Error, SchemaVersionError, OSError) as exc:
        if sessions is not None:
            try:
                sessions.close()
            except Exception:
                pass
        if store is not None:
            try:
                store.close()
            except Exception:
                pass
        return _storage_error(args, "local-memory trace", exc)
    try:
        workspace, scope = _scope_settings(args, config)
        query = " ".join(str(args.query or "").split())
        as_of = normalize_temporal_time(args.as_of, date_end=True) if args.as_of else ""
        belief_as_of = (
            normalize_temporal_time(args.belief_as_of, date_end=True)
            if args.belief_as_of
            else ""
        )
        query_vector = None
        embed_error = ""
        if index is not None and embedder is not None:
            try:
                query_vector = embedder.embed_query(
                    query,
                    timeout=float(config.get("embedding_prefetch_timeout", 5.0)),
                )
            except Exception as exc:
                embed_error = str(exc)[:200]
        try:
            from .doctor import _embedding_status
        except ImportError:
            from core.doctor import _embedding_status
        embedding_status, embedding_details = _embedding_status(
            config, db_path=store.db_path
        )
        weights = {
            "vector": float(config.get("hybrid_vector_weight", 0.45)),
            "bm25": float(config.get("hybrid_bm25_weight", 0.30)),
            "importance": float(config.get("hybrid_importance_weight", 0.10)),
            "recency": float(config.get("hybrid_recency_weight", 0.10)),
            "trust": float(config.get("hybrid_trust_weight", 0.05)),
        }
        fact_trace: dict[str, Any] = {}
        vector_scores = (
            index.scores(query_vector, "fact", limit=max(50, args.top_k * 6))
            if query_vector and index is not None
            else None
        )
        # FTS-only mode has no vector channel: reflect the lexical recall path
        # that prefetch actually uses instead of dropping every fact at the
        # semantic floor (which would make ``trace`` misleading for
        # zero-download users).
        lexical_only_trace = not vector_scores
        facts = store.search_hybrid(
            query,
            vector_scores=vector_scores,
            limit=max(args.top_k * 3, 1),
            peer_id=args.peer,
            workspace_id=workspace,
            **scope,
            include_superseded=bool(as_of or belief_as_of),
            record_recall=False,
            weights=weights,
            min_trust=float(config.get("min_trust", 0.3)),
            profile_intent=is_profile_query(query),
            min_match_score=(
                0.0
                if lexical_only_trace
                else float(config.get("relevance_min_match_score", 0.45))
            ),
            min_vector=(
                0.0
                if lexical_only_trace
                else float(config.get("relevance_min_vector", 0.30))
            ),
            as_of=as_of,
            belief_as_of=belief_as_of,
            trace_out=fact_trace,
        )
        summary_trace: dict[str, Any] = {}
        summary_scores = (
            index.scores(query_vector, "summary", limit=max(30, args.top_k * 6))
            if query_vector and index is not None
            else None
        )
        summaries = sessions.search_summaries_hybrid(
            query,
            vector_scores=summary_scores,
            limit=max(1, args.top_k),
            peer_id=args.peer,
            workspace_id=workspace,
            **scope,
            trace_out=summary_trace,
        )
        packing: dict[str, Any] = {}
        budget = int(config.get("prefetch_char_limit", 6000))
        block, recalled = build_prefetch_block(
            facts,
            summaries,
            budget=budget,
            query=query,
            session_limit=int(config.get("session_prefetch_limit", 5)),
            include_ids=True,
            trace_out=packing,
        )
        fact_id_data = None
        if args.fact_id is not None:
            fact_id_data = store.fact_lineage(int(args.fact_id))
        fallback_reason = ""
        if query_vector is None:
            if embed_error:
                lowered = embed_error.lower()
                fallback_reason = (
                    "fts_fallback_timeout"
                    if "deadline" in lowered or "timed out" in lowered
                    else "fts_fallback_error"
                )
            elif embedding_status == "fts_only":
                fallback_reason = "fts_only"
            elif embedding_status == "ready":
                fallback_reason = "fts_fallback_error"
            else:
                fallback_reason = embedding_fallback_reason(embedding_status)
        feedback_selected: list[dict[str, Any]] = []
        for candidate in fact_trace.get("candidates", []):
            modifier = candidate.get("feedback_modifier")
            signals = candidate.get("feedback") or {}
            if modifier is None and not signals:
                continue
            feedback_selected.append(
                {
                    "fact_id": int(candidate.get("fact_id") or 0),
                    "status": str(candidate.get("status") or ""),
                    "feedback_modifier": round(float(modifier or 0.0), 6),
                    "helpful": int(signals.get("helpful", 0) or 0),
                    "unhelpful": int(signals.get("unhelpful", 0) or 0),
                    "harmful": int(signals.get("harmful", 0) or 0),
                    "stale": int(signals.get("stale", 0) or 0),
                }
            )
        feedback_payload = {
            "modifier_bounds": [-0.09, 0.09],
            "harmful_suppressed": True,
            "selected": feedback_selected,
            "totals": store.feedback_stats(),
        }
        result = {
            "ok": True,
            "query": {"raw": args.query, "normalized": query, "terms": query_terms(query)},
            "context": {
                "scope": scope,
                "workspace_id": workspace,
                "as_of": as_of,
                "belief_as_of": belief_as_of,
                "peer_id": args.peer,
            },
            "embedding": {
                "status": embedding_status,
                "used": bool(query_vector),
                "fallback": fallback_reason,
                "fallback_reason": fallback_reason,
                "error": embed_error,
                **embedding_details,
            },
            "channels": {
                "fts5": (fact_trace.get("channels") or {}).get("fts5", []),
                "vector": (fact_trace.get("channels") or {}).get("vector", []),
                "associative": (
                    fact_trace.get("associative") or []
                ),
                "sessions": {
                    "fts5": (summary_trace.get("channels") or {}).get("fts5", []),
                    "vector": (summary_trace.get("channels") or {}).get("vector", []),
                    "temporal": (summary_trace.get("channels") or {}).get("temporal", []),
                    "graph_links": (summary_trace.get("channels") or {}).get("graph_links", []),
                },
                "profile": bool(is_profile_query(query)),
            },
            "fusion": {
                "weights": weights,
                "facts": fact_trace.get("candidates", []),
                "sessions": summary_trace.get("candidates", []),
                "selected_fact_ids": fact_trace.get("selected_ids", []),
                "selected_session_ids": summary_trace.get("selected_ids", []),
            },
            "gates": {
                "fact_candidate_count": fact_trace.get("candidate_count", 0),
                "associative_boosted": sum(
                    1
                    for item in (fact_trace.get("associative") or [])
                    if not item.get("added")
                ),
                "associative_added": sum(
                    1
                    for item in (fact_trace.get("associative") or [])
                    if item.get("added")
                ),
                "fact_passed": fact_trace.get("passed", 0),
                "fact_gate_dropped": fact_trace.get("gate_dropped", 0),
                "session_candidate_count": summary_trace.get("candidate_count", 0),
                "session_passed": summary_trace.get("passed", 0),
            },
            "feedback": feedback_payload,
            "packing": {**packing, "recalled": recalled, "block_chars": len(block)},
            "warming": "" if recalled else "empty",
            "fact_id": args.fact_id,
            "fact_lineage": fact_id_data,
        }
        if args.json:
            print_json(result)
        else:
            print(
                f"trace: facts={result['gates']['fact_passed']}/"
                f"{result['gates']['fact_candidate_count']} "
                f"sessions={result['gates']['session_passed']}/"
                f"{result['gates']['session_candidate_count']} "
                f"packed={recalled} chars={len(block)} "
                f"embedding={embedding_status}"
            )
            for candidate in result["fusion"]["facts"]:
                if candidate.get("status") != "passed":
                    print(
                        f"  F#{candidate.get('fact_id')}: "
                        f"{candidate.get('status')} {candidate.get('reason')}"
                    )
            if feedback_payload["selected"]:
                print(
                    "  feedback: "
                    + ", ".join(
                        f"F#{item['fact_id']}{item['feedback_modifier']:+.3f}"
                        for item in feedback_payload["selected"][:8]
                    )
                )
        return 0
    except (sqlite3.Error, OSError) as exc:
        return _storage_error(args, "local-memory trace", exc)
    finally:
        if index is not None:
            index.close()
        if sessions is not None:
            sessions.close()
        if store is not None:
            store.close()


def _preview(args: argparse.Namespace) -> int:
    from .preview import format_preview, preview_local_memory
    from .render import print_json
    from .store import SchemaVersionError
    home = _home()
    config = _config(home)
    db_path = _db_path(home, config)
    budget = getattr(args, "budget", None)
    if budget is not None and int(budget) <= 0:
        print("local-memory preview: --budget must be a positive integer", file=sys.stderr)
        return 2
    try:
        payload = preview_local_memory(
            home=home,
            db_path=db_path,
            config=config,
            query=str(getattr(args, "query", "") or ""),
            session_id=str(getattr(args, "session", "") or ""),
            scope_id=getattr(args, "scope", None),
            budget=int(budget) if budget is not None else None,
            historical=bool(getattr(args, "historical", False)) or None,
        )
    except (sqlite3.Error, SchemaVersionError, OSError) as exc:
        return _storage_error(args, "local-memory preview", exc)
    if getattr(args, "json", False):
        print_json(payload)
        return 0
    if getattr(args, "raw", False):
        raw_block = str(payload.get("block") or "")
        sys.stdout.write(raw_block)
        if not raw_block.endswith("\n"):
            sys.stdout.write("\n")
        return 0

    width = shutil.get_terminal_size((100, 30)).columns
    color = bool(sys.stdout.isatty() and not os.environ.get("NO_COLOR"))
    print(format_preview(payload, width=width, color=color))
    return 0


def _consolidate(args: argparse.Namespace) -> int:
    from .consolidation import Consolidator
    from .embeddings import EmbeddingIndex
    from .stages import record_stage, stage_from_consolidation
    from .store import MemoryStore
    home = _home()
    config = _config(home)
    args.peer = _peer_id(args, config)
    store = MemoryStore(_db_path(home, config))
    embedder = _embedder(config)
    index = EmbeddingIndex(store.db_path, embedder) if embedder else None
    try:
        workspace, scope = _scope_settings(args, config)
        started = time.perf_counter()
        result = Consolidator(store, embeddings=index, config=config).run(
            peer_id=args.peer,
            workspace_id=workspace,
            scope_id=_active_scope_from(scope),
            dry_run=bool(args.dry_run),
        )
        record_stage(
            store,
            stage_from_consolidation(
                result, (time.perf_counter() - started) * 1000.0
            ),
        )
        print(
            json.dumps(
                {
                    key: value
                    for key, value in result.items()
                    if key not in {"cluster_details", "contradictions", "representation"}
                },
                indent=2,
                ensure_ascii=False,
            )
        )
        return 0
    finally:
        if index is not None:
            index.close()
        store.close()


def _dream(args: argparse.Namespace) -> int:
    from .dream import Dreamer
    from .embeddings import EmbeddingIndex
    from .render import print_dream, print_json
    from .stages import record_stage, stage_from_dream
    from .store import MemoryStore
    home = _home()
    config = _config(home)
    args.peer = _peer_id(args, config)
    store = MemoryStore(_db_path(home, config))
    embedder = _embedder(config)
    index = EmbeddingIndex(store.db_path, embedder) if embedder else None
    try:
        workspace, scope = _scope_settings(args, config)
        mode = "apply" if bool(getattr(args, "apply", False)) else "dry_run"
        started = time.perf_counter()
        result = Dreamer(
            store, embeddings=index, config=config
        ).run(
            peer_id=args.peer,
            workspace_id=workspace,
            scope_id=_active_scope_from(scope),
            mode=mode,
            full=bool(getattr(args, "full", False)),
        )
        if mode == "apply":
            record_stage(
                store,
                stage_from_dream(
                    result, (time.perf_counter() - started) * 1000.0
                ),
            )
        if getattr(args, "json", False):
            print_json(result)
        else:
            print_dream(
                result, verbose=bool(getattr(args, "verbose", False))
            )
        return 0
    finally:
        if index is not None:
            index.close()
        store.close()


def _link(args: argparse.Namespace) -> int:
    from .render import print_json
    from .store import MemoryStore
    home = _home()
    config = _config(home)
    store = MemoryStore(_db_path(home, config))
    try:
        result = store.add_link(
            int(args.source_id),
            int(args.target_id),
            relation=str(args.relation),
            weight=float(args.weight),
            confidence=float(args.confidence),
            origin="manual",
            reason="manual cli link",
        )
        print_json(result)
        return 0
    except ValueError as exc:
        print(f"local-memory link: {exc}", file=sys.stderr)
        return 2
    finally:
        store.close()


def _unlink(args: argparse.Namespace) -> int:
    from .render import print_json
    from .store import MemoryStore, normalize_link_relation
    home = _home()
    config = _config(home)
    store = MemoryStore(_db_path(home, config))
    try:
        relation = normalize_link_relation(str(args.relation))
        link = store.find_link(
            int(args.source_id), int(args.target_id), relation=relation
        )
        if link is None:
            print_json(
                {
                    "status": "not_found",
                    "source_fact_id": int(args.source_id),
                    "target_fact_id": int(args.target_id),
                    "relation": relation,
                }
            )
            return 1
        result = store.retire_link(int(link["id"]), reason="manual cli unlink")
        print_json(result)
        return 0
    except ValueError as exc:
        print(f"local-memory unlink: {exc}", file=sys.stderr)
        return 2
    finally:
        store.close()


def _links(args: argparse.Namespace) -> int:
    from .render import print_json
    from .store import MemoryStore
    home = _home()
    config = _config(home)
    store = MemoryStore(_db_path(home, config))
    try:
        rows = store.get_fact_links(
            int(args.fact_id),
            include_inactive=bool(getattr(args, "all_links", False)),
            limit=max(1, min(500, int(args.limit))),
        )
        if getattr(args, "json", False):
            print_json({"count": len(rows), "links": rows})
        else:
            print(f"Links for fact {int(args.fact_id)} ({len(rows)})")
            for row in rows:
                neighbor = row.get("neighbor") or {}
                print(
                    f"  {row.get('relation')} #{neighbor.get('id')} "
                    f"weight={float(row.get('weight') or 0):.2f} "
                    f"confidence={float(row.get('confidence') or 0):.2f} "
                    f"origin={row.get('origin')} "
                    f"{neighbor.get('text', '')}"
                )
        return 0
    finally:
        store.close()


def _record_outcome(args: argparse.Namespace) -> int:
    from .render import print_json
    from .store import MemoryStore
    home = _home()
    config = _config(home)
    args.peer = _peer_id(args, config)
    store = MemoryStore(_db_path(home, config))
    try:
        workspace = str(getattr(args, "workspace", None) or config.get("workspace_id") or "hermes")
        scope_id = _write_scope_for(args, config, "outcome")
        related_to = getattr(args, "related_to", None)
        if related_to is not None:
            related = store.get_fact(
                int(related_to),
                peer_id=args.peer,
                workspace_id=workspace,
                scope_ids=[scope_id],
            )
            if related is None:
                print(
                    f"local-memory record-outcome: related fact #{related_to} "
                    "is not active in the same scope",
                    file=sys.stderr,
                )
                return 2
        result = store.record_outcome(
            str(args.lesson),
            outcome_status=str(args.status),
            related_to=int(related_to) if related_to is not None else None,
            relation=str(getattr(args, "relation", "") or ""),
            peer_id=str(args.peer),
            workspace_id=workspace,
            scope_id=scope_id,
            trust_tier="human_direct",
            source="cli",
            evidence_exit_code=getattr(args, "exit_code", None),
            evidence_summary=str(getattr(args, "evidence", "") or ""),
            verified_by=str(getattr(args, "verified_by", "user") or "user"),
            evolution_config=config,
        )
        print_json({"ok": result.get("status") in {"created", "duplicate", "superseded"}, **result})
        return 0 if result.get("status") in {"created", "duplicate", "superseded"} else 1
    except ValueError as exc:
        print(f"local-memory record-outcome: {exc}", file=sys.stderr)
        return 2
    finally:
        store.close()


def _add(args: argparse.Namespace) -> int:
    from .render import print_json
    from .store import MemoryStore
    home = _home()
    config = _config(home)
    args.peer = _peer_id(args, config)
    store = MemoryStore(_db_path(home, config))
    try:
        category = str(args.category)
        if category == "outcome" and not getattr(args, "outcome_status", ""):
            print(
                "local-memory add: --outcome-status is required for "
                "category=outcome",
                file=sys.stderr,
            )
            return 2
        if getattr(args, "outcome_status", ""):
            category = "outcome"
        workspace = str(getattr(args, "workspace", None) or config.get("workspace_id") or "hermes")
        scope_id = _write_scope_for(args, config, category)
        related_to = getattr(args, "related_to", None)
        if related_to is not None:
            related = store.get_fact(
                int(related_to),
                peer_id=args.peer,
                workspace_id=workspace,
                scope_ids=[scope_id],
            )
            if related is None:
                print(
                    f"local-memory add: related fact #{related_to} is not "
                    "active in the same scope",
                    file=sys.stderr,
                )
                return 2
        result = store.add_fact(
            str(args.text),
            category=category,
            keywords=getattr(args, "keywords", None),
            importance=float(getattr(args, "importance", 0.6)),
            confidence=0.85,
            trust=0.85,
            source="cli",
            supersedes_id=(
                int(args.supersedes_id)
                if getattr(args, "supersedes_id", None) is not None
                else None
            ),
            peer_id=str(args.peer),
            workspace_id=workspace,
            scope_id=scope_id,
            reference_time=str(getattr(args, "reference_time", "") or ""),
            trust_tier=str(getattr(args, "trust_tier", "human_direct") or "human_direct"),
            allow_pinned_override=bool(getattr(args, "supersedes_id", None) is not None),
            outcome_status=str(getattr(args, "outcome_status", "") or ""),
            evidence_exit_code=getattr(args, "exit_code", None),
            evidence_summary=str(getattr(args, "evidence", "") or ""),
            verified_by=str(getattr(args, "verified_by", "user") or "user"),
            evolution_config=config,
        )
        if related_to is not None and result.get("id") is not None:
            relation = str(getattr(args, "relation", "") or "") or (
                "mitigates" if getattr(args, "outcome_status", "") == "workaround"
                else "outcome_of"
            )
            try:
                result["link"] = store.add_link(
                    int(result["id"]),
                    int(related_to),
                    relation=relation,
                    weight=0.85,
                    confidence=0.85,
                    origin="outcome",
                    reason="outcome evidence",
                    peer_id=str(args.peer),
                    workspace_id=workspace,
                    scope_id=scope_id,
                )
            except ValueError as exc:
                result["link_error"] = str(exc)
        print_json({"ok": result.get("status") in {"created", "duplicate", "superseded"}, **result})
        return 0 if result.get("status") in {"created", "duplicate", "superseded"} else 1
    except ValueError as exc:
        print(f"local-memory add: {exc}", file=sys.stderr)
        return 2
    finally:
        store.close()


def _import_builtin(args: argparse.Namespace) -> int:
    from .builtin_import import import_builtin_memories
    from .embeddings import EmbeddingIndex
    from .store import MemoryStore
    home = _home()
    config = _config(home)
    args.peer = _peer_id(args, config)
    store = MemoryStore(_db_path(home, config))
    embedder = _embedder(config)
    index = EmbeddingIndex(store.db_path, embedder) if embedder else None
    workspace, _scope = _scope_settings(args, config)
    write_scope = _write_scope_for(args, config, "general")

    def _duplicate_check(text: str, peer_id: str) -> int | None:
        if index is None or embedder is None:
            return None
        try:
            vector = embedder.embed_one(text)
            scores = index.scores(vector, "fact", limit=5)
        except Exception:
            return None
        for fact_id, score in scores.items():
            if float(score) < 0.8:
                continue
            fact = store.get_fact(
                int(fact_id),
                workspace_id=workspace,
                scope_ids=[write_scope],
            )
            if fact is None:
                continue
            if str(fact.get("peer_id") or "") != peer_id:
                continue
            return int(fact_id)
        return None

    def _embed_fact(fact_id: int, text: str) -> None:
        if index is None or embedder is None:
            return
        try:
            index.upsert("fact", fact_id, embedder.embed_one(text))
        except Exception:
            pass

    try:
        result = import_builtin_memories(
            store,
            peer_id=args.peer,
            workspace_id=workspace,
            scope_id=write_scope,
            dry_run=bool(args.dry_run),
            embed_fact=_embed_fact,
            duplicate_check=_duplicate_check,
            evolution_config=config,
        )
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return 0
    finally:
        if index is not None:
            index.close()
        store.close()




def _search(args: argparse.Namespace) -> int:
    from .embeddings import EmbeddingIndex
    from .recall import is_profile_query
    from .render import print_json, print_search
    from .store import MemoryStore, SchemaVersionError, normalize_temporal_time
    home = _home()
    config = _config(home)
    args.peer = _peer_id(args, config)
    store = None
    index = None
    try:
        store = MemoryStore(_db_path(home, config))
        embedder = _embedder(config)
        try:
            index = EmbeddingIndex(store.db_path, embedder) if embedder else None
        except (sqlite3.Error, OSError) as exc:
            index = None
            print(
                f"local-memory search: vector index unavailable, lexical only: {exc}",
                file=sys.stderr,
            )
    except (sqlite3.Error, SchemaVersionError, OSError) as exc:
        if store is not None:
            try:
                store.close()
            except Exception:
                pass
        return _storage_error(args, "local-memory search", exc)
    try:
        query = str(args.query or "").strip()
        if not query:
            print("local-memory search: query is required", file=sys.stderr)
            return 2
        limit = max(1, min(50, int(args.limit)))
        workspace, scope = _scope_settings(args, config)
        try:
            as_of = (
                normalize_temporal_time(args.as_of, date_end=True)
                if getattr(args, "as_of", "")
                else ""
            )
            belief_as_of = (
                normalize_temporal_time(args.belief_as_of, date_end=True)
                if getattr(args, "belief_as_of", "")
                else ""
            )
        except ValueError as exc:
            print(f"local-memory search: {exc}", file=sys.stderr)
            return 2
        historical = bool(getattr(args, "historical", False)) or bool(as_of)
        diagnostics = bool(getattr(args, "diagnostics", False))
        adaptive_weights = bool(getattr(args, "adaptive_weights", False))
        memory_kind = str(getattr(args, "memory_kind", "") or "").strip().lower()
        token_budget = getattr(args, "token_budget", None)
        if token_budget is not None:
            token_budget = max(1, int(token_budget))
        vector_scores: dict[str, float] = {}
        if index is not None and embedder is not None:
            try:
                vector = embedder.embed_query(
                    query,
                    timeout=float(config.get("embedding_prefetch_timeout", 5.0)),
                )
                if vector:
                    candidate_ids = store.fact_ids_for_scope(
                        peer_id=args.peer,
                        workspace_id=workspace,
                        include_superseded=historical,
                        as_of=as_of,
                        belief_as_of=belief_as_of,
                        **scope,
                    )
                    vector_scores = (
                        index.scores(
                            vector,
                            "fact",
                            candidate_ids=candidate_ids,
                            limit=max(50, limit * 6),
                        )
                        if candidate_ids
                        else {}
                    )
            except Exception as exc:
                print(
                    f"local-memory search: embedding unavailable, lexical only: {exc}",
                    file=sys.stderr,
                )
        if vector_scores:
            rows = store.search_hybrid(
                query,
                vector_scores=vector_scores,
                limit=limit,
                category=args.category,
                memory_kind=memory_kind,
                peer_id=args.peer,
                workspace_id=workspace,
                **scope,
                include_superseded=historical,
                as_of=as_of,
                belief_as_of=belief_as_of,
                profile_intent=is_profile_query(query),
                user_pref_min_vector=float(
                    config.get("relevance_min_vector", 0.30)
                ),
                min_match_score=float(
                    config.get("search_min_match_score", 0.20)
                ),
                min_vector=float(config.get("relevance_min_vector", 0.30)),
                diagnostics=diagnostics,
                token_budget=token_budget,
                temporal_weight=float(
                    config.get("temporal_arm_weight", 0.0) or 0.0
                ),
                adaptive_weights=adaptive_weights,
            )
        else:
            effective_min_match = float(
                config.get("search_min_match_score", 0.20)
            )
            effective_min_vector = float(
                config.get("relevance_min_vector", 0.30)
            )
            temporal_weight = float(
                config.get("temporal_arm_weight", 0.0) or 0.0
            )
            if adaptive_weights:
                rows = store.search_hybrid(
                    query,
                    vector_scores=None,
                    limit=limit,
                    category=args.category,
                    memory_kind=memory_kind,
                    peer_id=args.peer,
                    workspace_id=workspace,
                    **scope,
                    include_superseded=historical,
                    as_of=as_of,
                    belief_as_of=belief_as_of,
                    profile_intent=is_profile_query(query),
                    user_pref_min_vector=effective_min_vector,
                    min_match_score=effective_min_match,
                    min_vector=0.0,
                    diagnostics=diagnostics,
                    token_budget=token_budget,
                    temporal_weight=temporal_weight,
                    adaptive_weights=True,
                )
            else:
                rows = store.search(
                    query,
                    limit=limit,
                    category=args.category,
                    memory_kind=memory_kind,
                    peer_id=args.peer,
                    workspace_id=workspace,
                    **scope,
                    include_superseded=historical,
                    as_of=as_of,
                    belief_as_of=belief_as_of,
                    diagnostics=diagnostics,
                    token_budget=token_budget,
                )
        related_limit = 0
        try:
            related_limit = max(
                0, min(5, int(getattr(args, "related", 0) or 0))
            )
        except (TypeError, ValueError):
            related_limit = 0
        if related_limit and rows:
            try:
                related = store.related_links_for_facts(
                    [int(row.get("id") or 0) for row in rows],
                    limit_per_fact=related_limit,
                    peer_id=args.peer,
                    workspace_id=workspace,
                    **scope,
                    as_of=as_of,
                    belief_as_of=belief_as_of,
                )
            except (sqlite3.Error, ValueError) as exc:
                print(
                    f"local-memory search: related links unavailable: {exc}",
                    file=sys.stderr,
                )
                related = {}
            for row in rows:
                row["related"] = related.get(int(row.get("id") or 0), [])
        mode = "hybrid" if vector_scores else "lexical"
        if getattr(args, "json", False):
            print_json({"mode": mode, "count": len(rows), "results": rows})
        else:
            print_search(
                query,
                mode,
                rows,
                verbose=bool(getattr(args, "verbose", False)),
            )
        return 0
    except (sqlite3.Error, OSError) as exc:
        return _storage_error(args, "local-memory search", exc)
    finally:
        if index is not None:
            index.close()
        if store is not None:
            store.close()


def _setup(args: argparse.Namespace) -> int:
    from .config import (
        _config_path,
        _load_config,
        embedding_setup_values,
        save_user_config_keys,
    )
    from .embeddings import resolve_secret_value
    from .render import print_json
    from .store import MemoryStore
    home = _home()
    db_path = _db_path(home, _load_config(home))
    first_run = not db_path.exists()
    mode = str(args.embedding or "fts-only")
    preset = str(args.preset or "")
    try:
        updates = embedding_setup_values(
            mode,
            preset=preset,
            model=str(args.model or ""),
            base_url=str(args.base_url or ""),
            api_key_env=str(args.api_key_env or ""),
            dimensions=args.dimensions,
            dtype=str(getattr(args, "dtype", "") or ""),
            max_seq_length=getattr(args, "max_seq_length", None),
            trust_remote_code=bool(
                getattr(args, "trust_remote_code", False)
            ),
        )
    except ValueError as exc:
        print(f"local-memory setup: {exc}", file=sys.stderr)
        return 2

    provider = str(updates.get("embedding_provider") or "none")
    key_env = str(updates.get("embedding_api_key_env") or "")
    if provider in {"openai_compatible", "byteplus"} and key_env:
        spec = EMBEDDING_PRESETS.get(
            str(updates.get("embedding_preset") or ""), {}
        )
        keyless = bool(spec.get("keyless", False))
        has_key = bool(resolve_secret_value(key_env, str(home)))
        if not keyless and not has_key and not args.yes:
            print(
                "local-memory setup: the API-key environment variable for "
                "this provider is not set in Hermes's secret scope. Configure it "
                "through Hermes (for example the active profile's .env, which "
                "Hermes loads), or re-run with --yes to save the "
                "configuration anyway.",
                file=sys.stderr,
            )
            return 2
        if not keyless and not has_key and args.yes:
            print(
                "local-memory setup: saved; set the API-key environment "
                "variable before using semantic recall.",
                file=sys.stderr,
            )

    if provider == "huggingface":
        missing = [
            name
            for name in ("torch", "transformers", "sentence_transformers", "numpy")
            if importlib.util.find_spec(name) is None
        ]
        if missing and not args.yes:
            print(
                "local-memory setup: local Hugging Face embeddings need the "
                "optional 'local-embeddings' extra (torch, transformers, "
                "sentence-transformers) plus NumPy; missing: "
                + ", ".join(missing)
                + ". Install the extra in the Python environment running "
                "Hermes, then re-run with --yes; setup never installs "
                "packages. FTS5-only remains available without it.",
                file=sys.stderr,
            )
            return 2
        print(
            "local-memory setup: local Hugging Face embeddings use "
            f"{updates.get('embedding_model')} "
            f"({updates.get('embedding_dimensions')} dimensions), cached under "
            "the Hugging Face cache. The model is loaded only when semantic "
            "recall is used; predownload gated or offline models separately.",
            file=sys.stderr,
        )

    path = save_user_config_keys(_config_path(home), updates)
    path.chmod(0o600)
    try:
        store = MemoryStore(_db_path(home, _load_config(home)))
        store.close()
    except Exception as exc:
        print(
            f"local-memory setup: database initialization failed: {exc}",
            file=sys.stderr,
        )
        return 1
    payload = {
        "ok": True,
        "config_path": str(path),
        "embedding_mode": (
            "fts-only" if provider == "none" else provider
        ),
        **{k: v for k, v in updates.items() if k != "embedding_api_key_env"},
        # Never echo the environment-variable name (CodeQL treats config
        # credential identifiers as sensitive); boolean state is enough.
        "embedding_api_key_env": "" if not key_env else "[configured]",
        "embedding_api_key_configured": bool(key_env),
        "next": (
            "hermes local-memory doctor --json"
            if provider != "none"
            else "hermes local-memory status"
        ),
    }
    if getattr(args, "json", False):
        print_json(payload)
    else:
        if first_run:
            print(
                f"Initialized local-memory at {_display_path(db_path)}. "
                "Your local-memory is active and ready."
            )
        else:
            print(ACTIVE_READY_MESSAGE)
        print(f"Wrote {path}")
        print(
            "Embedding mode: "
            + ("FTS5 only" if provider == "none" else provider)
        )
        if key_env:
            print("API key variable: configured (value never stored)")
        print(f"Next: {payload['next']}")
    return 0


def _reindex(args: argparse.Namespace) -> int:
    from .embeddings import EmbeddingIndex
    from .store import MemoryStore
    home = _home()
    config = _config(home)
    store = MemoryStore(_db_path(home, config))
    embedder = _embedder(config)
    index = EmbeddingIndex(store.db_path, embedder) if embedder else None
    if index is None or embedder is None:
        store.close()
        print(
            "local-memory reindex: semantic recall is not configured",
            file=sys.stderr,
        )
        return 2
    try:
        cleared = 0
        if args.force:
            owner_type = {"facts": "fact", "summaries": "summary"}.get(args.target)
            if getattr(args, "all_models", False):
                cleared = index.clear_all_models(owner_type=owner_type)
            else:
                cleared = index.clear(owner_type=owner_type)
        result = index.backfill(
            target=args.target,
            batch_size=max(1, min(128, int(args.batch_size))),
        )
        print(
            json.dumps(
                {"cleared": cleared, **result},
                indent=2,
                ensure_ascii=False,
            )
        )
        return 0
    finally:
        index.close()
        store.close()


def _health(args: argparse.Namespace) -> int:
    from .maintenance import backup_status, resolve_backup_dir
    from .render import health_state, print_health, print_json
    from .sessions import SessionRecall
    from .store import MemoryStore
    home = _home()
    config = _config(home)
    store = MemoryStore(_db_path(home, config))
    sessions = SessionRecall(store.db_path)
    try:
        stats = store.stats()
        stats.update(sessions.stats())
        stats["schema_version"] = store.schema_version()
        stats["quick_check"] = store.quick_check()
        stats["job_health"] = store.job_health()
        stats["recall_metrics"] = store.recall_metrics_stats(
            max_rows=int(config.get("recall_metrics_max_rows", 500))
        )
        stats["backup"] = backup_status(
            store.db_path,
            resolve_backup_dir(home, config.get("backup_dir")),
        )
        stats["pipeline_runs"] = store.pipeline_summary(limit=50)
        stats["session_learnings"] = store.session_learning_stats()
        try:
            from .doctor import _embedding_status
        except ImportError:
            from core.doctor import _embedding_status

        embedding_status, embedding_details = _embedding_status(
            config, db_path=store.db_path
        )
        stats["embedding"] = {
            "status": embedding_status,
            "provider": config.get("embedding_provider", "none"),
            "preset": config.get("embedding_preset", ""),
            "model": config.get("embedding_model", ""),
            "dimensions": config.get("embedding_dimensions", 0),
            **embedding_details,
            "prefetch_timeout_seconds": config.get(
                "embedding_prefetch_timeout", 5.0
            ),
            "query_instruction": bool(
                str(config.get("embedding_query_instruction") or "").strip()
            ),
            "corpus_instruction": bool(
                str(config.get("embedding_corpus_instruction") or "").strip()
            ),
            "query_prefix": bool(
                str(config.get("embedding_query_prefix") or "").strip()
            ),
        }
        if getattr(args, "json", False):
            print_json(stats)
        else:
            print_health(stats, verbose=bool(getattr(args, "verbose", False)))
        return 0 if health_state(stats) == "OK" else 1
    finally:
        sessions.close()
        store.close()


def _doctor(args: argparse.Namespace) -> int:
    from .doctor import (
        EXPECTED_PLUGIN_VERSION,
        apply_repairs,
        build_repair_plan,
        collect_checks,
        fix_orphan_rows,
    )
    from .maintenance import resolve_backup_dir
    from .render import print_doctor, print_json
    home = _home()
    config = _config(home)
    db_path = _db_path(home, config)
    backup_dir = resolve_backup_dir(home, config.get("backup_dir"))
    report = collect_checks(
        home,
        config,
        db_path=db_path,
        backup_dir=backup_dir,
        verbose=bool(getattr(args, "verbose", False)),
    )
    fix = bool(getattr(args, "fix", False))
    dry_run = bool(getattr(args, "dry_run", False))
    fix_orphans = bool(getattr(args, "fix_orphans", False))
    if fix_orphans:
        repairs = fix_orphan_rows(db_path, dry_run=dry_run)
        report = collect_checks(
            home,
            config,
            db_path=db_path,
            backup_dir=backup_dir,
            verbose=bool(getattr(args, "verbose", False)),
        )
        report.repairs = repairs
    elif fix or dry_run:
        plan = build_repair_plan(report)
        if fix and not dry_run:
            repairs = apply_repairs(plan)
            report = collect_checks(
                home,
                config,
                db_path=db_path,
                backup_dir=backup_dir,
                verbose=bool(getattr(args, "verbose", False)),
            )
            report.repairs = repairs
        else:
            report.repairs = [
                {**item, "dry_run": True} for item in plan
            ]
    update = None
    if not getattr(args, "json", False) and getattr(args, "update_check", True):
        try:
            from .release_check import check_for_update

            update = check_for_update(EXPECTED_PLUGIN_VERSION)
        except Exception:
            update = None
    if getattr(args, "json", False):
        print_json(report.to_dict())
    else:
        print_doctor(
            report,
            verbose=bool(getattr(args, "verbose", False)),
            update=update,
        )
    return int(report.exit_code)


def _backup(args: argparse.Namespace) -> int:
    from .maintenance import (
        backup_if_due,
        inspect_backup,
        list_backups,
        resolve_backup_dir,
        resolve_backup_path,
        restore_backup,
    )
    from .store import SCHEMA_VERSION
    home = _home()
    config = _config(home)
    db_path = _db_path(home, config)
    backup_dir = resolve_backup_dir(home, config.get("backup_dir"))
    keep = max(1, int(config.get("backup_keep", 7)))

    if getattr(args, "list_backups", False):
        result = list_backups(backup_dir)
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return 0

    verify_value = getattr(args, "verify", None)
    if verify_value is not None:
        candidate = resolve_backup_path(verify_value, backup_dir)
        if candidate is None:
            result = {
                "status": "missing_backup",
                "dir": str(backup_dir),
            }
            print(json.dumps(result, indent=2, ensure_ascii=False))
            return 1
        result = inspect_backup(
            candidate,
            expected_schema=SCHEMA_VERSION,
            allow_unverified=bool(getattr(args, "allow_unverified", False)),
        )
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return 0 if result.get("valid") else 1

    restore_value = getattr(args, "restore", None)
    if restore_value is not None:
        candidate = resolve_backup_path(restore_value, backup_dir)
        if candidate is None:
            result = {
                "status": "missing_backup",
                "dir": str(backup_dir),
            }
            print(json.dumps(result, indent=2, ensure_ascii=False))
            return 1
        target = getattr(args, "to", None)
        replace = bool(getattr(args, "replace", False))
        if target and replace:
            result = {
                "status": "refused",
                "reason": "target_and_replace_are_mutually_exclusive",
            }
            print(json.dumps(result, indent=2, ensure_ascii=False))
            return 1
        result = restore_backup(
            candidate,
            db_path,
            target_path=target,
            replace=replace,
            dry_run=bool(getattr(args, "dry_run", False) or not getattr(args, "yes", False)),
            yes=bool(getattr(args, "yes", False)),
            expected_schema=SCHEMA_VERSION,
            allow_unverified=bool(getattr(args, "allow_unverified", False)),
            backup_dir=backup_dir,
            keep=keep,
        )
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return 0 if result.get("status") in {"dry_run", "restored"} else 1

    interval = 0 if args.force else float(config.get("backup_interval_hours", 24))
    result = backup_if_due(
        db_path,
        backup_dir,
        interval_hours=interval,
        keep=keep,
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0 if result.get("status") in {"created", "skipped"} else 1




def _keywords(args: argparse.Namespace) -> int:
    from .store import MemoryStore, derive_keywords
    home = _home()
    config = _config(home)
    peer_id = _peer_id(args, config)
    store = MemoryStore(_db_path(home, config))
    try:
        workspace, scope = _scope_settings(args, config)
        rows = store.list_active_facts(
            limit=max(1, min(1000, int(args.limit))),
            peer_id=peer_id,
            workspace_id=workspace,
            **scope,
        )
        updated = 0
        skipped = 0
        details: list[dict[str, Any]] = []
        for row in rows:
            current = str(row.get("keywords") or "").strip()
            if current and not args.force:
                skipped += 1
                continue
            keywords = derive_keywords(str(row.get("text") or ""), str(row.get("category") or ""))
            if not keywords:
                skipped += 1
                continue
            if not args.dry_run:
                store.update_keywords(
                    int(row["id"]),
                    keywords,
                    workspace_id=workspace,
                    scope_id=str(row.get("scope_id") or ""),
                )
            updated += 1
            details.append(
                {
                    "id": int(row["id"]),
                    "category": row.get("category"),
                    "keywords": " ".join(keywords),
                }
            )
        print(
            json.dumps(
                {
                    "status": "dry_run" if args.dry_run else "ok",
                    "updated": updated,
                    "skipped": skipped,
                    "details": details,
                },
                indent=2,
                ensure_ascii=False,
            )
        )
        return 0
    finally:
        store.close()




def _list_facts(args: argparse.Namespace) -> int:
    from .render import print_facts, print_json
    from .store import MemoryStore, normalize_temporal_time
    home = _home()
    config = _config(home)
    peer_id = _peer_id(args, config)
    store = MemoryStore(_db_path(home, config))
    try:
        workspace, scope = _scope_settings(args, config)
        try:
            as_of = (
                normalize_temporal_time(args.as_of, date_end=True)
                if getattr(args, "as_of", "")
                else ""
            )
            belief_as_of = (
                normalize_temporal_time(args.belief_as_of, date_end=True)
                if getattr(args, "belief_as_of", "")
                else ""
            )
        except ValueError as exc:
            print(f"local-memory list: {exc}", file=sys.stderr)
            return 2
        rows = store.list_active_facts(
            limit=max(1, min(1000, int(args.limit))),
            pinned_only=bool(getattr(args, "pinned", False)),
            peer_id=peer_id,
            workspace_id=workspace,
            as_of=as_of,
            belief_as_of=belief_as_of,
            **scope,
        )
        if getattr(args, "trust_tier", ""):
            rows = [
                row
                for row in rows
                if str(row.get("trust_tier") or "agent_extracted")
                == str(args.trust_tier)
            ]
        if bool(getattr(args, "pinned", False)):
            rows = [row for row in rows if bool(row.get("pinned"))]
        if getattr(args, "json", False):
            print_json({"count": len(rows), "facts": rows})
        else:
            print_facts(rows, verbose=bool(getattr(args, "verbose", False)))
        return 0
    finally:
        store.close()


def _pin(args: argparse.Namespace) -> int:
    from .store import MemoryStore
    home = _home()
    config = _config(home)
    peer_id = _peer_id(args, config)
    store = MemoryStore(_db_path(home, config))
    try:
        pinned = not bool(getattr(args, "unpin", False))
        result = store.set_fact_pinned(
            int(args.fact_id),
            pinned,
            peer_id=peer_id,
            trust_tier=(
                str(getattr(args, "trust_tier", "") or "")
                or ("human_direct" if pinned else None)
            ),
        )
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return 0 if result.get("status") in {"pinned", "unpinned"} else 1
    finally:
        store.close()


def _inspect(args: argparse.Namespace) -> int:
    from .render import print_json
    from .store import MemoryStore
    home = _home()
    config = _config(home)
    peer_id = _peer_id(args, config)
    store = MemoryStore(_db_path(home, config))
    try:
        lineage = store.fact_lineage(int(args.fact_id), peer_id=peer_id)
        fact = lineage.get("fact")
        if not fact:
            print(f"Fact {args.fact_id} was not found.", file=sys.stderr)
            return 2
        payload = {
            "fact": {
                key: fact.get(key)
                for key in (
                    "id",
                    "text",
                    "category",
                    "peer_id",
                    "workspace_id",
                    "scope_id",
                    "trust_tier",
                    "pinned",
                    "quarantine_reason",
                    "valid_from",
                    "valid_to",
                    "recorded_at",
                    "superseded_at",
                    "superseded_by",
                    "supersede_reason",
                    "source",
                    "source_event_id",
                    "source_session_id",
                    "created_at",
                    "updated_at",
                )
            },
            "status": lineage.get("status"),
            "supersedes": [
                {
                    "id": row.get("id"),
                    "text": row.get("text"),
                    "valid_to": row.get("valid_to"),
                }
                for row in lineage.get("supersedes") or []
            ],
            "successor": (
                {
                    "id": lineage["superseded_by"].get("id"),
                    "text": lineage["superseded_by"].get("text"),
                }
                if lineage.get("superseded_by")
                else None
            ),
            "source_event": lineage.get("source_event"),
            "source_session": lineage.get("source_session"),
            "outcome": lineage.get("outcome"),
            "links": [
                {
                    "id": link.get("id"),
                    "relation": link.get("relation"),
                    "weight": link.get("weight"),
                    "confidence": link.get("confidence"),
                    "origin": link.get("origin"),
                    "neighbor_id": (link.get("neighbor") or {}).get("id"),
                    "neighbor_text": (link.get("neighbor") or {}).get("text"),
                }
                for link in lineage.get("links") or []
            ],
        }
        if getattr(args, "json", False):
            print_json(payload)
        else:
            print(f"Fact {fact['id']}: {fact.get('text', '')}")
            print(
                f"status={payload['status']} trust={fact.get('trust_tier')} "
                f"pinned={bool(fact.get('pinned'))}"
            )
            print(
                f"valid_from={fact.get('valid_from')} "
                f"valid_to={fact.get('valid_to') or '-'} "
                f"recorded_at={fact.get('recorded_at')} "
                f"superseded_at={fact.get('superseded_at') or '-'}"
            )
            if payload["source_event"]:
                event = payload["source_event"]
                print(
                    f"source_event=#{event.get('id')} "
                    f"session={event.get('session_id')} role={event.get('role')} "
                    f"snippet={event.get('snippet') or ''}"
                )
            if payload["source_session"]:
                print(
                    "source_session="
                    f"{payload['source_session'].get('title') or payload['source_session'].get('session_id')}"
                )
            if payload.get("outcome"):
                outcome = payload["outcome"]
                print(
                    f"outcome=[outcome:{outcome.get('outcome_status')}] "
                    f"exit={outcome.get('evidence_exit_code') or '-'} "
                    f"verified_by={outcome.get('verified_by') or '-'}"
                )
                if outcome.get("evidence_summary"):
                    print(f"evidence={outcome.get('evidence_summary')}")
            for link in payload.get("links") or []:
                print(
                    f"link={link.get('relation')} "
                    f"#{link.get('neighbor_id')} "
                    f"weight={float(link.get('weight') or 0):.2f} "
                    f"origin={link.get('origin')} "
                    f"{link.get('neighbor_text') or ''}"
                )
            for row in payload["supersedes"]:
                print(f"supersedes=#{row['id']} {row.get('text') or ''}")
            if payload["successor"]:
                print(f"successor=#{payload['successor']['id']}")
        return 0
    finally:
        store.close()


def _restore(args: argparse.Namespace) -> int:
    from .consolidation import Consolidator
    from .embeddings import EmbeddingIndex
    from .store import MemoryStore
    home = _home()
    config = _config(home)
    args.peer = _peer_id(args, config)
    store = MemoryStore(_db_path(home, config))
    embedder = _embedder(config)
    index = EmbeddingIndex(store.db_path, embedder) if embedder else None
    try:
        workspace, scope = _scope_settings(args, config)
        embed_fact = None
        if index is not None and embedder is not None:

            def embed_fact(fact_id: int, text: str) -> None:
                index.upsert("fact", fact_id, embedder.embed_one(text))
        result = store.restore_fact(
            int(args.fact_id),
            peer_id=args.peer,
            workspace_id=workspace,
            embed_fact=embed_fact,
            **scope,
        )
        if str(result.get("status") or "") == "restored":
            try:
                Consolidator(store, embeddings=None, config=config).refresh_representation(
                    peer_id=args.peer,
                    workspace_id=workspace,
                )
            except Exception:
                pass
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return 0
    finally:
        if index is not None:
            index.close()
        store.close()


def _forget(args: argparse.Namespace) -> int:
    from .consolidation import Consolidator
    from .store import MemoryStore
    home = _home()
    config = _config(home)
    args.peer = _peer_id(args, config)
    store = MemoryStore(_db_path(home, config))
    try:
        workspace, scope = _scope_settings(args, config)
        hard = bool(args.hard)
        purge_source = bool(getattr(args, "purge_source", False))
        if purge_source and not hard:
            print(
                "local-memory forget: --purge-source requires --hard",
                file=sys.stderr,
            )
            return 2
        result = store.forget_fact(
            int(args.fact_id),
            hard=hard,
            purge_source=purge_source,
            peer_id=args.peer,
            workspace_id=workspace,
            allow_pinned_override=bool(getattr(args, "allow_pinned", False)),
            **scope,
        )
        if str(result.get("status") or "") in {"forgotten", "hard_deleted"}:
            try:
                Consolidator(store, embeddings=None, config=config).refresh_representation(
                    peer_id=args.peer,
                    workspace_id=workspace,
                )
            except Exception:
                pass
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return 0
    finally:
        store.close()


def _status(args: argparse.Namespace) -> int:
    from .render import print_json, print_status
    from .sessions import SessionRecall
    from .store import MemoryStore
    home = _home()
    config = _config(home)
    args.peer = _peer_id(args, config)
    store = MemoryStore(_db_path(home, config))
    sessions = SessionRecall(store.db_path)
    try:
        workspace, _scope = _scope_settings(args, config)
        stats = store.stats()
        stats.update(sessions.stats())
        stats["latest_consolidation"] = store.latest_consolidation_run(
            peer_id=args.peer, workspace_id=workspace
        )
        stats["pipeline_runs"] = store.pipeline_summary(limit=20)
        stats["session_learnings"] = store.session_learning_stats()
        try:
            from .doctor import _embedding_status
        except ImportError:
            from core.doctor import _embedding_status

        stats["embedding_status"] = _embedding_status(
            config, db_path=store.db_path
        )[0]
        if getattr(args, "json", False):
            print_json(stats)
        else:
            print_status(stats, verbose=bool(getattr(args, "verbose", False)))
        return 0
    finally:
        sessions.close()
        store.close()


def _human_bytes(size: int) -> str:
    value = float(size or 0)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if value < 1024 or unit == "TB":
            if unit == "B":
                return f"{int(value)} {unit}"
            return f"{value:.1f} {unit}"
        value /= 1024
    return f"{value:.1f} TB"


def _storage_error(args: argparse.Namespace, command: str, exc: Exception) -> int:
    from .render import print_json
    message = str(exc) or exc.__class__.__name__
    if getattr(args, "json", False):
        print_json({"ok": False, "error": message, "command": command})
    else:
        print(f"{command}: {message}", file=sys.stderr)
    return 1


def _active_embedding_identity(config: dict[str, Any]) -> tuple[str, str]:
    """Return the configured (provider, model) only when vectors are active."""

    provider = str(config.get("embedding_provider") or "none").strip().lower()
    if not bool(config.get("semantic_recall", False)) or provider in {
        "",
        "none",
        "off",
        "disabled",
    }:
        return ("", "")
    return (provider, str(config.get("embedding_model") or "").strip())


def _stats_overview(args: argparse.Namespace) -> int:
    from .render import print_json
    from .scoping import scope_kind, scope_label
    from .store import ReadOnlyStore
    home = _home()
    config = _config(home)
    db_path = Path(_db_path(home, config))
    embedding_provider, embedding_model = _active_embedding_identity(config)
    try:
        if not db_path.exists():
            raise FileNotFoundError(f"database not found: {db_path}")
        store = ReadOnlyStore(db_path)
    except (sqlite3.Error, OSError) as exc:
        return _storage_error(args, "local-memory stats", exc)
    try:
        overview = store.database_overview(
            embedding_model=embedding_model,
            embedding_provider=embedding_provider,
        )
        scope_rows = store.scope_stats()
    except (sqlite3.Error, OSError) as exc:
        return _storage_error(args, "local-memory stats", exc)
    finally:
        store.close()

    scopes = []
    for row in scope_rows:
        scope_id = str(row.get("scope_id") or "")
        if not int(row.get("facts_total") or 0) and not int(
            row.get("facts_active") or 0
        ):
            continue
        scopes.append(
            {
                "scope_id": scope_id,
                "kind": scope_kind(scope_id),
                "label": scope_label(scope_id),
                "facts_total": int(row.get("facts_total") or 0),
                "facts_active": int(row.get("facts_active") or 0),
            }
        )
    scopes.sort(key=lambda item: (item["kind"] != "global", item["scope_id"]))
    overview["memory"]["scopes"] = scopes
    db = overview["db"]
    retrieval = overview["retrieval"]
    payload = {
        "ok": True,
        **overview,
    }
    if getattr(args, "json", False):
        print_json(payload)
        return 0

    memory = overview["memory"]
    print("local-memory stats")
    print("Storage & schema")
    print(f"  database      {db['path']}")
    print(
        f"  size          {_human_bytes(db['size_bytes'])} "
        f"(wal {_human_bytes(db['wal_bytes'])}, "
        f"shm {_human_bytes(db['shm_bytes'])})"
    )
    print(f"  journal       {db['journal_mode'] or 'unknown'}")
    print(
        "  permissions   "
        + ("secure (0600)" if db["permissions_secure"] else "check required")
    )
    print(f"  schema        v{db['schema_version']}")
    print("Memory")
    print(
        f"  facts         {memory['facts_active']} active / "
        f"{memory['facts_total']} total / "
        f"{memory['facts_deprecated']} deprecated"
    )
    print(f"  entities      {memory['entities']}")
    print(f"  graph edges   {memory['graph_edges']}")
    print(f"  events        {memory['events']}")
    print(f"  summaries     {memory['session_summaries']}")
    if scopes:
        print("  scopes        " + " · ".join(
            f"{item['label']} {item['facts_active']}/{item['facts_total']}"
            for item in scopes
        ))
    print("Retrieval & embeddings")
    coverage_detail = retrieval.get("embedding_coverage_detail") or {}
    coverage_status = str(retrieval.get("coverage_status") or "")
    if coverage_status == "semantic_off":
        print(
            f"  embeddings    {retrieval['embeddings']} stored "
            "(semantic off; coverage 0.0%)"
        )
    else:
        coverage_target = (
            "active facts + summaries"
            if retrieval.get("active_embedding_model")
            else "active facts"
        )
        print(
            f"  embeddings    {retrieval['embeddings']} "
            f"({retrieval['embedding_coverage'] * 100:.1f}% of {coverage_target})"
        )
    models = retrieval.get("embeddings_by_model") or []
    if models:
        active_model = str(retrieval.get("active_embedding_model") or "")
        for item in models:
            name = str(item.get("model") or "(unknown)")
            marker = ""
            if active_model:
                marker = " active" if item.get("active") else " stale"
            print(
                f"    {name}  {int(item.get('total') or 0)} vectors "
                f"(facts {int(item.get('facts') or 0)}, "
                f"summaries {int(item.get('summaries') or 0)}{marker})"
            )
    stale_vectors = int(retrieval.get("stale_embedding_vectors") or 0)
    if stale_vectors:
        print(
            f"  stale vectors {stale_vectors}; "
            "`compact --prune-stale-embeddings` is allowed only at 100% coverage"
        )
    inactive_vectors = int(retrieval.get("inactive_vectors") or 0)
    if coverage_status == "semantic_off" and inactive_vectors:
        print(
            f"  inactive vec  {inactive_vectors} stored for inactive models "
            "(not counted as coverage)"
        )
    if coverage_detail and int(coverage_detail.get("eligible_total") or 0):
        print(
            "  coverage      "
            f"facts {float(coverage_detail.get('fact_coverage') or 0) * 100:.1f}% "
            "· summaries "
            f"{float(coverage_detail.get('summary_coverage') or 0) * 100:.1f}%"
        )
    feedback = retrieval["feedback"]
    print(
        f"  feedback      helpful {feedback['helpful']} · "
        f"harmful {feedback['harmful']} · stale {feedback['stale']}"
    )
    if retrieval["top_recalled"]:
        print("  top recalled")
        for item in retrieval["top_recalled"]:
            text = " ".join(str(item["text"]).split())[:100]
            print(f"    [{item['recall_count']}x] {text}")
    else:
        print("  top recalled  none recorded yet")
    health = overview["health"]
    print("Health")
    print(
        "  status        "
        + ("healthy" if health["healthy"] else "needs attention")
    )
    print(f"  orphaned      {health['orphaned_embeddings']} embeddings")
    print(f"  links         {health['dangling_links']} dangling active links")
    print(f"  duplicates    {health['duplicate_active_facts']} duplicate active facts")
    print(f"  fts mismatch  {health['fts_row_mismatch']} rows")
    if "dangling_source_events" in health:
        print(
            f"  provenance    {health['dangling_source_events']} facts, "
            f"{health['dangling_observation_facts']} resolved observations, "
            f"{health.get('dangling_observation_events', 0)} observation events"
        )
    return 0


def _review_merge_item_id(value: Any) -> int | None:
    """Parse a numeric observation id or a pending review item key."""

    text = str(value or "").strip()
    if text.isdigit():
        return int(text)
    for prefix in ("pending:observation:", "observation:", "pending:"):
        if text.startswith(prefix):
            tail = text[len(prefix):].strip()
            if tail.isdigit():
                return int(tail)
    return None


def _review_merge(
    args: argparse.Namespace,
    db_path: Path,
    *,
    config: dict[str, Any] | None = None,
) -> int:
    from .render import print_json
    from .review import merge_pending_observation
    from .store import MemoryStore, ReadOnlyStore, SchemaVersionError

    observation_id = _review_merge_item_id(getattr(args, "merge", None))
    if observation_id is None:
        message = (
            "review --merge requires a numeric observation id or "
            "pending:observation:<id> key"
        )
        if getattr(args, "json", False):
            print_json({"ok": False, "error": message})
        else:
            print(f"local-memory review --merge: {message}", file=sys.stderr)
        return 2
    text_file = str(getattr(args, "text_file", None) or "").strip()
    if not text_file:
        message = "review --merge requires --text-file <path>"
        if getattr(args, "json", False):
            print_json({"ok": False, "error": message})
        else:
            print(f"local-memory review --merge: {message}", file=sys.stderr)
        return 2
    try:
        merged_text = Path(text_file).expanduser().read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        message = f"cannot read merged text file: {exc}"
        if getattr(args, "json", False):
            print_json({"ok": False, "error": message})
        else:
            print(f"local-memory review --merge: {message}", file=sys.stderr)
        return 1
    apply = bool(getattr(args, "yes", False)) and not bool(
        getattr(args, "dry_run", False)
    )
    dry_run = not apply
    try:
        if not db_path.exists():
            raise FileNotFoundError(f"database not found: {db_path}")
        store = MemoryStore(db_path) if apply else ReadOnlyStore(db_path)
    except (sqlite3.Error, SchemaVersionError, OSError) as exc:
        return _storage_error(args, "local-memory review --merge", exc)
    try:
        result = merge_pending_observation(
            store,
            observation_id,
            merged_text,
            actor="cli-review",
            dry_run=dry_run,
            evolution_config=config,
        )
    except (sqlite3.Error, OSError, ValueError, TypeError) as exc:
        return _storage_error(args, "local-memory review --merge", exc)
    finally:
        store.close()
    if getattr(args, "json", False):
        print_json(result)
        return 0 if result.get("ok") else 1
    if not result.get("ok"):
        print(
            "local-memory review --merge: "
            + str(result.get("reason") or result.get("status") or "failed"),
            file=sys.stderr,
        )
        return 1
    mode = "dry-run" if result.get("dry_run") else "applied"
    print(f"local-memory review merge ({mode})")
    print(
        f"  observation   #{observation_id} -> "
        f"target #{result.get('target_fact_id')}"
    )
    merged = result.get("merged_fact") or {}
    print(f"  merged fact   {merged.get('text', '')}")
    if result.get("fact_id"):
        print(f"  fact id       #{result['fact_id']}")
    print(
        "  applied writes:"
        if not dry_run
        else "  proposed writes:"
    )
    for write in result.get("writes") or []:
        table = str(write.get("table") or "")
        action = str(write.get("action") or "")
        if table == "facts" and action == "insert":
            detail = (
                "insert new fact (supersedes "
                f"#{write.get('supersedes_id')})"
            )
        elif table == "facts" and action == "supersede":
            detail = (
                f"supersede fact #{write.get('fact_id')} -> "
                f"#{write.get('superseded_by') or 'new'}"
            )
        elif table == "observations":
            detail = (
                f"resolve observation #{write.get('observation_id')} "
                "-> new fact"
            )
        elif table == "conflict_resolutions":
            detail = (
                "insert one resolution row (new fact, conflicting "
                f"#{write.get('conflicting_fact_id')}, "
                f"{write.get('resolved_by')})"
            )
        elif table == "fact_links":
            detail = (
                f"repoint links from #{write.get('from_fact_id')} -> "
                f"#{write.get('to_fact_id') or 'new'}"
            )
        else:
            detail = f"{action} {write.get('fact_id')}"
        print(f"    {table:<22} {detail}")
    if dry_run:
        print("  no rows changed; re-run with --yes to apply")
    return 0


def _review(args: argparse.Namespace) -> int:
    from .render import print_json
    from .review import build_review_queue, format_review_coverage
    from .scoping import normalize_scope_id
    from .store import ReadOnlyStore
    home = _home()
    config = _config(home)
    db_path = Path(_db_path(home, config))
    if getattr(args, "merge", None) is not None:
        return _review_merge(args, db_path, config=config)
    workspace = str(
        getattr(args, "workspace", None)
        or config.get("workspace_id")
        or "hermes"
    ).strip() or "hermes"
    peer_id = _peer_id(args, config)
    scope_filter = getattr(args, "scope", None)
    raw_limit = getattr(args, "limit", 60)
    try:
        item_limit = int(raw_limit if raw_limit is not None else 60)
    except (TypeError, ValueError):
        item_limit = 60
    raw_facts_limit = getattr(args, "facts_limit", 500)
    try:
        facts_limit = int(
            raw_facts_limit if raw_facts_limit is not None else 500
        )
    except (TypeError, ValueError):
        facts_limit = 500
    try:
        if not db_path.exists():
            raise FileNotFoundError(f"database not found: {db_path}")
        store = ReadOnlyStore(db_path)
    except (sqlite3.Error, OSError) as exc:
        return _storage_error(args, "local-memory review", exc)
    try:
        queue = build_review_queue(
            store,
            peer_id=peer_id,
            workspace_id="" if scope_filter is None else workspace,
            scope_id=(
                normalize_scope_id(scope_filter)
                if scope_filter is not None
                else ""
            ),
            all_scopes=scope_filter is None,
            item_limit=item_limit,
            facts_limit=facts_limit,
            max_pairs=(
                None
                if getattr(args, "max_pairs", None) is None
                else max(1, min(500000, int(args.max_pairs)))
            ),
        )
    except (sqlite3.Error, OSError) as exc:
        return _storage_error(args, "local-memory review", exc)
    finally:
        store.close()
    payload = {
        "ok": True,
        "workspace_id": workspace,
        "scope_filter": scope_filter,
        **queue,
    }
    if getattr(args, "json", False):
        print_json(payload)
        return 0
    counts = queue["counts"]
    print("local-memory review (read-only)")
    print(
        f"  queue         {counts['total']} items"
        f" | {counts['conflict']} conflict"
        f" | {counts['pending']} pending"
        f" | {counts['feedback']} feedback"
        f" | {counts['stale']} stale"
    )
    audit = queue["audit"]
    print(
        f"  audit         {audit['facts_scanned']} facts"
        f" | {audit['pairs_scanned']}/{audit.get('pairs_total', audit['pairs_scanned'])} pairs"
        + (" | truncated" if audit["truncated"] else "")
    )
    print(f"  coverage      {format_review_coverage(queue.get('coverage'))}")
    limits = queue.get("limits") or {}
    capped_parts: list[str] = []
    if limits.get("item_limit_capped"):
        capped_parts.append(
            f"items requested {limits.get('requested_item_limit')} "
            f"> max {limits.get('max_item_limit')}; using "
            f"{limits.get('item_limit')}"
        )
    if limits.get("facts_limit_capped"):
        capped_parts.append(
            f"facts requested {limits.get('requested_facts_limit')} "
            f"> max {limits.get('max_facts_limit')} (min 2); using "
            f"{limits.get('facts_limit')}"
        )
    if capped_parts:
        print(
            "  limit capped  "
            + " | ".join(capped_parts)
            + " (use --json for limits metadata)"
        )
    triage = queue.get("triage") or {}
    triage_counts = triage.get("counts") or {}
    print(
        "  triage        "
        f"stale_annotation {triage_counts.get('stale_annotation', 0)} | "
        f"exact_duplicate {triage_counts.get('exact_duplicate', 0)} | "
        f"annotated_conflict_candidate "
        f"{triage_counts.get('annotated_conflict_candidate', 0)} | "
        f"unannotated_pending_observation "
        f"{triage_counts.get('unannotated_pending_observation', 0)}"
        + (" | partial" if triage.get("partial") else "")
    )
    cleanup = triage.get("exact_duplicate_cleanup") or {}
    if cleanup.get("eligible"):
        print(
            f"  cleanup       {cleanup.get('eligible')} exact duplicate "
            "observation(s): "
            + str(
                cleanup.get("command")
                or "hermes local-memory maintain --observations "
                "--resolve-exact-duplicates --dry-run"
            )
        )
    if not queue["items"]:
        print("  nothing needs a decision")
        return 0
    for item in queue["items"]:
        group = item.get("triage_group")
        suffix = f"  [{group}]" if group else ""
        print(
            f"  {item['kind']:<8} {item['title'][:64]:<64}  "
            f"{item['reason'][:80]}{suffix}"
        )
    return 0


def _conflicts(args: argparse.Namespace) -> int:
    from .conflict import audit_fact_conflicts
    from .render import print_json
    from .scoping import normalize_scope_id, scope_label
    from .store import ReadOnlyStore
    home = _home()
    config = _config(home)
    db_path = Path(_db_path(home, config))
    workspace = str(
        getattr(args, "workspace", None)
        or config.get("workspace_id")
        or "hermes"
    ).strip() or "hermes"
    peer_id = _peer_id(args, config)
    scope_filter = getattr(args, "scope", None)
    try:
        if not db_path.exists():
            raise FileNotFoundError(f"database not found: {db_path}")
        store = ReadOnlyStore(db_path)
    except (sqlite3.Error, OSError) as exc:
        return _storage_error(args, "local-memory conflicts", exc)
    try:
        facts = store.list_active_facts(
            peer_id=peer_id,
            workspace_id=workspace,
            scope_id=normalize_scope_id(scope_filter) if scope_filter is not None else "",
            all_scopes=scope_filter is None,
            limit=max(1, min(5000, int(getattr(args, "limit", 1000)))),
        )
    except (sqlite3.Error, OSError) as exc:
        return _storage_error(args, "local-memory conflicts", exc)
    finally:
        store.close()
    category = str(getattr(args, "category", "") or "")
    if category:
        facts = [row for row in facts if str(row.get("category") or "") == category]
    audit = audit_fact_conflicts(
        facts,
        max_pairs=max(1, min(500000, int(getattr(args, "max_pairs", 50000)))),
    )
    payload = {
        "ok": True,
        "peer_id": peer_id,
        "workspace_id": workspace,
        "scope_filter": scope_filter,
        "category_filter": category or None,
        **audit,
    }
    if getattr(args, "json", False):
        print_json(payload)
        return 0
    print("local-memory conflicts (read-only)")
    print(
        f"  facts         {audit['facts_scanned']} active"
        f" | pairs {audit['pairs_scanned']}"
    )
    totals = audit["totals"]
    print(
        f"  findings      {totals['duplicate']} duplicate"
        f" | {totals['conflict']} conflict"
        f" | {totals['review']} review"
    )
    if audit["truncated"]:
        print(
            f"  truncated     yes (max pairs {audit['max_pairs']}); "
            "raise --max-pairs for a deeper audit"
        )
    if not audit["groups"]:
        print("  no duplicate or conflicting pairs found")
        return 0
    for group in audit["groups"]:
        print(
            f"\n{group['kind']} | {group['scope_relation']} | "
            f"{group['category_relation']} ({group['count']} pairs)"
        )
        for pair in group["pairs"]:
            left = pair["left"]
            right = pair["right"]
            print(
                f"  #{left['id']} [{left['category']} @ "
                f"{scope_label(left['scope_id'])}] {left['text'][:100]}"
            )
            print(
                f"  #{right['id']} [{right['category']} @ "
                f"{scope_label(right['scope_id'])}] {right['text'][:100]}"
            )
            evidence = pair["evidence"]
            print(f"    reason: {pair['reason']}")
            print(
                f"    evidence: score={evidence['score']:.3f} "
                f"lexical={evidence['lexical']:.3f} "
                f"entity={evidence['entity']:.3f} "
                f"single_value_update={str(evidence['single_value_update']).lower()} "
                f"negation_flip={str(evidence['negation_flip']).lower()}"
            )
    return 0


def _compact(args: argparse.Namespace) -> int:
    from .render import print_json
    from .store import MemoryStore, ReadOnlyStore, SchemaVersionError
    home = _home()
    config = _config(home)
    db_path = Path(_db_path(home, config))
    _provider, embedding_model = _active_embedding_identity(config)
    prune_stale_embeddings = bool(
        getattr(args, "prune_stale_embeddings", False)
    )
    dry_run = bool(getattr(args, "dry_run", False))
    if dry_run:
        try:
            if not db_path.exists():
                raise FileNotFoundError(f"database not found: {db_path}")
            readonly = ReadOnlyStore(db_path)
        except (sqlite3.Error, OSError) as exc:
            return _storage_error(args, "local-memory compact", exc)
        try:
            report = readonly.compact_dry_run(
                embedding_model=embedding_model,
                prune_stale_embeddings=prune_stale_embeddings,
            )
        except (sqlite3.Error, OSError) as exc:
            return _storage_error(args, "local-memory compact", exc)
        finally:
            readonly.close()
    else:
        try:
            store = MemoryStore(db_path)
        except (sqlite3.Error, SchemaVersionError, OSError) as exc:
            return _storage_error(args, "local-memory compact", exc)
        try:
            report = store.compact_database(
                dry_run=False,
                vacuum=bool(getattr(args, "vacuum", False)),
                embedding_model=embedding_model,
                prune_stale_embeddings=prune_stale_embeddings,
            )
        except (sqlite3.Error, SchemaVersionError, OSError) as exc:
            return _storage_error(args, "local-memory compact", exc)
        finally:
            store.close()
    if getattr(args, "json", False):
        print_json(report)
    else:
        mode = "dry-run" if report.get("dry_run") else "compacted"
        print(f"local-memory compact ({mode})")
        print(f"  before        {_human_bytes(int(report.get('before_bytes', 0)))}")
        print(f"  after         {_human_bytes(int(report.get('after_bytes', 0)))}")
        print(f"  saved         {_human_bytes(int(report.get('saved_bytes', 0)))}")
        print(f"  wal           {_human_bytes(int(report.get('wal_bytes', 0)))}")
        print(
            "  wal truncated "
            + (
                "yes"
                if report.get("wal_truncated")
                else ("blocked" if report.get("wal_blocked") else "no")
            )
        )
        print(
            "  orphans       "
            f"{report.get('orphaned_embeddings_removed', 0)} removed "
            f"({report.get('orphaned_embeddings', 0)} found)"
        )
        stale_vectors = int(report.get("stale_embedding_vectors") or 0)
        if stale_vectors or report.get("stale_embedding_prune_requested"):
            print(
                "  stale models  "
                f"{stale_vectors} vectors found; "
                f"{report.get('stale_embedding_vectors_removed', 0)} removed"
            )
            if report.get("stale_embedding_vectors_would_remove"):
                print(
                    "  stale would   "
                    f"{report.get('stale_embedding_vectors_would_remove')} removable"
                )
            if not report.get("stale_embedding_prune_eligible"):
                print(
                    "  stale skipped "
                    f"{report.get('stale_embedding_prune_reason') or 'not eligible'}"
                )
        print(f"  fts tables    {report.get('fts_optimized', 0)} optimized")
        print(
            "  vacuum        "
            + ("done" if report.get("vacuumed") else "not run")
        )
        for warning in report.get("warnings") or []:
            print(f"  advisory      {warning}")
        for error in report.get("errors") or []:
            print(f"  warning       {error}")
    return 0 if report.get("ok", True) else 1


def _maintain(args: argparse.Namespace) -> int:
    """Explicit, dry-run-first retention and cleanup maintenance."""

    from .render import print_json
    from .sessions import SessionRecall
    from .stale import (
        STALE_DEFAULT_ACTOR,
        STALE_SKIP_REASON_LABELS,
        STALE_SKIP_REASON_ORDER,
        archive_stale_facts,
    )
    from .store import MemoryStore, ReadOnlyStore, SchemaVersionError
    home = _home()
    config = _config(home)
    db_path = Path(_db_path(home, config))
    do_jobs = bool(getattr(args, "jobs", False))
    do_events = bool(getattr(args, "events", False))
    do_provenance = bool(getattr(args, "provenance", False))
    do_observations = bool(getattr(args, "observations", False))
    do_stale = bool(getattr(args, "stale", False))
    do_resolve_duplicates = bool(
        getattr(args, "resolve_exact_duplicates", False)
    )
    do_links_backfill = bool(getattr(args, "links_backfill", False))
    do_drift_audit = bool(getattr(args, "drift_audit", False))
    by_value = str(
        getattr(args, "by", STALE_DEFAULT_ACTOR) or STALE_DEFAULT_ACTOR
    )
    reason_value = str(getattr(args, "reason", "") or "")
    if do_resolve_duplicates and not do_observations:
        print(
            "local-memory maintain: --resolve-exact-duplicates requires "
            "--observations",
            file=sys.stderr,
        )
        return 2
    audit_flags_used = (
        bool(getattr(args, "by_explicit", False))
        or bool(getattr(args, "reason_explicit", False))
        or by_value.strip() != STALE_DEFAULT_ACTOR
        or bool(reason_value.strip())
    )
    if audit_flags_used and not (
        do_stale or (do_observations and do_resolve_duplicates)
    ):
        print(
            "local-memory maintain: --by/--reason require --stale "
            "(or --observations --resolve-exact-duplicates)",
            file=sys.stderr,
        )
        return 2
    mutating = bool(
        do_jobs
        or do_events
        or do_provenance
        or do_observations
        or do_stale
        or do_resolve_duplicates
        or do_links_backfill
    )
    if not (
        mutating or do_drift_audit
    ):
        print(
            "local-memory maintain: choose --jobs, --events, --provenance, "
            "--observations, --stale, --links-backfill, and/or --drift-audit",
            file=sys.stderr,
        )
        return 2
    # ``--dry-run`` is explicit and wins over ``--yes``: a caller that asked
    # for a preview must never have rows deleted, even with contradictory flags.
    apply = (
        bool(getattr(args, "yes", False))
        and not bool(getattr(args, "dry_run", False))
        and mutating
    )
    dry_run = not apply
    older_than_days = max(0, int(getattr(args, "older_than_days", 30)))
    keep = max(0, int(getattr(args, "keep", 1000)))
    max_events = max(0, int(getattr(args, "max_events", 0)))
    link_limit = max(1, min(5000, int(getattr(args, "limit", 1000))))
    if not db_path.exists():
        return _storage_error(
            args,
            "local-memory maintain",
            FileNotFoundError(f"database not found: {db_path}"),
        )
    try:
        store = MemoryStore(db_path) if mutating else ReadOnlyStore(db_path)
    except (sqlite3.Error, SchemaVersionError, OSError) as exc:
        return _storage_error(args, "local-memory maintain", exc)
    report: dict[str, Any] = {
        "ok": True,
        "dry_run": dry_run,
        "read_only": not apply,
        "older_than_days": older_than_days,
        "actions": {},
        "errors": [],
        "failed_actions": [],
    }

    def _record_action_failures(action_name: str, result: Any) -> bool:
        if not isinstance(result, dict):
            return False
        raw_errors = result.get("errors")
        if isinstance(raw_errors, list):
            errors = list(raw_errors)
        elif raw_errors:
            errors = [raw_errors]
        else:
            errors = []
        if result.get("ok") is not False and not errors:
            return False
        report["ok"] = False
        if action_name not in report["failed_actions"]:
            report["failed_actions"].append(action_name)
        report["errors"].append({"action": action_name, "errors": errors})
        return True

    try:
        if do_drift_audit:
            try:
                from .doctor import EXPECTED_PLUGIN_VERSION
            except ImportError:
                from core.doctor import EXPECTED_PLUGIN_VERSION
            report["actions"]["drift_audit"] = store.drift_audit(
                plugin_version=EXPECTED_PLUGIN_VERSION
            )
        if do_jobs:
            report["actions"]["jobs"] = store.prune_jobs(
                older_than_days=older_than_days,
                keep=keep,
                dry_run=dry_run,
            )
        if do_events:
            sessions = SessionRecall(store.db_path, store=store)
            try:
                report["actions"]["events"] = sessions.prune_events(
                    older_than_days=older_than_days,
                    max_events=max_events,
                    summarize_missing=max_events > 0,
                    dry_run=dry_run,
                )
            finally:
                sessions.close()
        if do_provenance:
            report["actions"]["provenance"] = (
                store.cleanup_dangling_provenance(dry_run=dry_run)
            )
        if do_observations:
            from .extraction import (
                resolve_exact_duplicate_observations,
                revalidate_observation_conflicts,
            )

            observations_report = revalidate_observation_conflicts(
                store,
                apply=apply,
                include_unannotated=do_resolve_duplicates,
            )
            if do_resolve_duplicates:
                duplicate_cleanup = resolve_exact_duplicate_observations(
                    store,
                    apply=apply,
                    actor=by_value,
                    reason=reason_value,
                )
                observations_report["duplicate_cleanup"] = duplicate_cleanup
                observations_report["resolved_duplicates"] = int(
                    duplicate_cleanup.get("resolved") or 0
                )
                cleanup_errors = duplicate_cleanup.get("errors")
                if (
                    duplicate_cleanup.get("ok") is False
                    or cleanup_errors
                ):
                    observations_report["ok"] = False
                    if isinstance(cleanup_errors, list) and cleanup_errors:
                        existing_errors = observations_report.get("errors")
                        if not isinstance(existing_errors, list):
                            existing_errors = []
                        observations_report["errors"] = (
                            existing_errors + cleanup_errors
                        )
            report["actions"]["observations"] = observations_report
        if do_stale:
            report["actions"]["stale"] = archive_stale_facts(
                store,
                apply=apply,
                actor=by_value,
                reason=reason_value,
            )
        if do_links_backfill:
            from .dream import backfill_fact_links

            report["actions"]["links_backfill"] = backfill_fact_links(
                store,
                config=config,
                limit=link_limit,
                dry_run=dry_run,
            )
        for action_name, result in report["actions"].items():
            _record_action_failures(action_name, result)
            if isinstance(result, dict) and isinstance(
                result.get("duplicate_cleanup"), dict
            ):
                _record_action_failures(
                    "duplicate_cleanup", result["duplicate_cleanup"]
                )
    except (sqlite3.Error, SchemaVersionError, OSError) as exc:
        return _storage_error(args, "local-memory maintain", exc)
    finally:
        store.close()
    if getattr(args, "json", False):
        print_json(report)
        return 0 if report["ok"] else 1
    if not mutating and do_drift_audit:
        print("local-memory maintain (read-only drift audit)")
    else:
        print(f"local-memory maintain ({'dry-run' if dry_run else 'applied'})")
    drift = report["actions"].get("drift_audit")
    if drift is not None:
        active = drift.get("active_facts") or {}
        pending = drift.get("pending_observations") or {}
        print(
            "  drift audit   "
            f"{active.get('scanned', 0)} active facts scanned | "
            f"{active.get('matched', 0)} matched | "
            f"{active.get('token_count', 0)} token groups"
        )
        print(
            "  drift pending "
            f"{pending.get('scanned', 0)} observations scanned | "
            f"{pending.get('matched', 0)} matched | "
            f"{pending.get('token_count', 0)} token groups"
        )
        tokens = ", ".join(
            f"{group.get('token')}({group.get('count')})"
            for group in active.get("groups") or []
        )
        if tokens:
            print(f"  drift tokens  {tokens}")
    jobs = report["actions"].get("jobs")
    if jobs is not None:
        print(
            "  jobs          "
            f"{jobs['eligible']} eligible ({_human_bytes(jobs['eligible_bytes'])})"
            f" | {jobs['deleted']} deleted | keep newest {jobs['keep']}"
        )
    events = report["actions"].get("events")
    if events is not None:
        # ``events_eligible`` is an estimate of the rows the plan selected; it
        # is present on every prune_events return path (including the
        # no-matching-rows early return) so the fallback only guards older data.
        eligible = int(
            events.get("events_eligible", events.get("events_deleted", 0))
        )
        print(
            "  events        "
            f"{eligible} eligible | "
            f"{events['events_deleted']} deleted | "
            f"{events['summaries_created']} summaries created"
            + (
                f" | {events['summaries_skipped']} sessions skipped"
                if events.get("summaries_skipped")
                else ""
            )
        )
    provenance = report["actions"].get("provenance")
    if provenance is not None:
        print(
            "  provenance    "
            f"{provenance['facts_source_events']} facts, "
            f"{provenance['observations_resolved_facts']} observations, "
            f"{provenance['observations_events']} observation events dangling"
            f" | {provenance['facts_cleared']} facts cleared"
            f" | {provenance['observations_cleared']} observations cleared"
            f" | {provenance['observations_events_cleared']} observation events cleared"
        )
    observations = report["actions"].get("observations")
    if observations is not None:
        counts = observations.get("counts") or {}
        line = (
            "  observations  "
            f"{counts.get('conflict_annotations', 0)} annotated | "
            f"{counts.get('stale_annotation', 0)} stale | "
            f"{counts.get('exact_duplicate', 0)} exact duplicates | "
            f"{counts.get('valid', 0)} valid | "
            f"{observations.get('cleared', 0)} cleared"
        )
        if do_resolve_duplicates:
            line += f" | {counts.get('unannotated_pending', 0)} unannotated"
            if observations.get("partial"):
                line += " | partial"
        print(line)
        cleanup = observations.get("duplicate_cleanup")
        if cleanup is not None:
            if cleanup.get("dry_run"):
                cleanup_line = (
                    "  duplicates    "
                    f"{cleanup.get('eligible', 0)} eligible | "
                    "0 resolved | would resolve with --yes | "
                    f"actor {cleanup.get('actor')}"
                )
            else:
                cleanup_line = (
                    "  duplicates    "
                    f"{cleanup.get('eligible', 0)} eligible | "
                    f"{cleanup.get('resolved', 0)} resolved | "
                    f"actor {cleanup.get('actor')}"
                )
                if cleanup.get("skipped"):
                    cleanup_line += (
                        f" | {len(cleanup.get('skipped') or [])} skipped"
                    )
                if cleanup.get("errors"):
                    cleanup_line += (
                        f" | {len(cleanup.get('errors') or [])} errors"
                    )
            if cleanup.get("partial"):
                cleanup_line += " | partial"
            print(cleanup_line)
    stale = report["actions"].get("stale")
    if stale is not None:
        scanned = int(stale.get("facts_scanned", 0) or 0)
        total = int(stale.get("facts_total", scanned) or 0)
        stale_line = (
            "  stale         "
            f"{scanned}/{total} active scanned | "
            f"{stale.get('eligible_count', 0)} eligible | "
            f"{stale.get('archived_count', 0)} archived"
        )
        if stale.get("partial"):
            stale_line += " | partial"
        print(stale_line)
        skip_counts = stale.get("skipped_counts") or {}
        print(
            "  stale skips   "
            + " | ".join(
                f"{STALE_SKIP_REASON_LABELS.get(reason, reason)} "
                f"{int(skip_counts.get(reason, 0) or 0)}"
                for reason in STALE_SKIP_REASON_ORDER
            )
        )
        print(
            f"  stale audit   actor {stale.get('actor')} | "
            f"reason {stale.get('reason')}"
        )
        pinned_ids = (
            stale.get("skipped_ids_by_reason") or {}
        ).get("pinned") or []
        if pinned_ids:
            print(
                "  stale pinned  "
                + ", ".join(f"#{fact_id}" for fact_id in pinned_ids)
            )
        for item in stale.get("eligible") or []:
            print(
                f"  stale fact    #{item.get('fact_id')}  "
                f"{item.get('reason', '')}"
            )
        if stale.get("archived_ids"):
            print(
                "  stale archived "
                + ", ".join(
                    f"#{fact_id}"
                    for fact_id in stale.get("archived_ids") or []
                )
            )
        if stale.get("skipped_at_apply"):
            changed = ", ".join(
                f"#{item.get('fact_id')}:{item.get('reason')}"
                for item in stale.get("skipped_at_apply") or []
            )
            print(f"  stale changed {changed}")
        if stale.get("errors"):
            print(f"  stale errors  {len(stale['errors'])}")
    links_backfill = report["actions"].get("links_backfill")
    if links_backfill is not None:
        print(
            "  links         "
            f"{links_backfill.get('facts_scanned', 0)} facts scanned | "
            f"{links_backfill.get('candidates_scanned', 0)} candidates | "
            f"{links_backfill.get('links_eligible', 0)} eligible | "
            f"{links_backfill.get('links_created', 0)} created | "
            f"{links_backfill.get('links_existing', 0)} existing"
        )
    if dry_run and mutating:
        print("  dry run       no rows changed; re-run with --yes to apply")
    elif not mutating and do_drift_audit:
        print("  read-only     no rows changed; audit has no apply path")
    if not report["ok"]:
        print(
            "local-memory maintain: one or more actions reported errors: "
            + ", ".join(report["failed_actions"]),
            file=sys.stderr,
        )
        return 1
    return 0


def _lifecycle(args: argparse.Namespace) -> int:
    """Explicit memory lifecycle: expire context facts and decay importance."""

    from .lifecycle import (
        decay_importance,
        expire_context_facts,
        lifecycle_status,
    )
    from .render import print_json
    from .store import MemoryStore, ReadOnlyStore, SchemaVersionError

    home = _home()
    config = _config(home)
    db_path = Path(_db_path(home, config))
    do_status = bool(getattr(args, "status", False))
    do_expire = bool(getattr(args, "expire", False))
    do_decay = bool(getattr(args, "decay", False))
    if not (do_status or do_expire or do_decay):
        print(
            "local-memory lifecycle: choose --status, --expire, and/or --decay",
            file=sys.stderr,
        )
        return 2
    # ``--dry-run`` is explicit and wins over ``--yes``: a caller that asked
    # for a preview must never expire or decay rows.
    apply = (
        bool(getattr(args, "yes", False))
        and not bool(getattr(args, "dry_run", False))
        and (do_expire or do_decay)
    )
    dry_run = not apply
    if not db_path.exists():
        return _storage_error(
            args,
            "local-memory lifecycle",
            FileNotFoundError(f"database not found: {db_path}"),
        )
    try:
        store = MemoryStore(db_path) if apply else ReadOnlyStore(db_path)
    except (sqlite3.Error, SchemaVersionError, OSError) as exc:
        return _storage_error(args, "local-memory lifecycle", exc)
    report: dict[str, Any] = {
        "ok": True,
        "dry_run": dry_run,
        "read_only": not apply,
        "actions": {},
    }
    try:
        if do_status:
            report["actions"]["status"] = lifecycle_status(store, config=config)
        if do_expire:
            report["actions"]["expire"] = expire_context_facts(
                store, config=config, apply=apply
            )
        if do_decay:
            report["actions"]["decay"] = decay_importance(
                store, config=config, apply=apply
            )
    except (sqlite3.Error, SchemaVersionError, OSError) as exc:
        return _storage_error(args, "local-memory lifecycle", exc)
    finally:
        store.close()
    if getattr(args, "json", False):
        print_json(report)
        return 0
    if not (do_expire or do_decay):
        print("local-memory lifecycle (read-only)")
    else:
        print(f"local-memory lifecycle ({'dry-run' if dry_run else 'applied'})")
    status = report["actions"].get("status")
    if status is not None:
        kinds = status.get("active_by_kind") or {}
        print(
            "  active        "
            + (
                " | ".join(
                    f"{kind or 'unknown'} {count}"
                    for kind, count in sorted(kinds.items())
                )
                or "none"
            )
        )
        print(
            "  config        "
            f"context_ttl_days {status.get('context_ttl_days')} | "
            f"expire_candidates {status.get('expire_candidates')} | "
            f"decay_enabled {str(bool(status.get('decay_enabled'))).lower()}"
        )
        print(
            "  last runs     "
            f"expire {status.get('last_expire_at') or '-'} | "
            f"decay {status.get('last_decay_at') or '-'}"
        )
    expire = report["actions"].get("expire")
    if expire is not None:
        line = (
            "  expire        "
            f"{expire.get('candidates', 0)} candidates | "
            f"{expire.get('expired', 0)} expired | "
            f"ttl {expire.get('ttl_days')} days"
        )
        if expire.get("cutoff"):
            line += f" | cutoff {expire['cutoff']}"
        print(line)
        if expire.get("skipped"):
            print(f"  expire skip   {expire['skipped']}")
        if expire.get("errors"):
            print(f"  expire errors {len(expire['errors'])}")
    decay = report["actions"].get("decay")
    if decay is not None:
        updated = decay.get("updated") or {}
        candidates = decay.get("candidates") or {}
        rates = decay.get("rates") or {}
        for kind in ("context", "knowledge", "identity"):
            print(
                f"  decay {kind:<9} rate {rates.get(kind)} | "
                f"{candidates.get(kind, 0)} candidates | "
                f"{updated.get(kind, 0)} updated"
            )
        print(
            "  decay limits  "
            f"floor {decay.get('floor')} | skip recalled within "
            f"{decay.get('skip_recalled_days')} days"
        )
    if dry_run and (do_expire or do_decay):
        print("  dry run       no rows changed; re-run with --yes to apply")
    return 0


def _session_usage(_args: argparse.Namespace) -> int:
    print(
        "Usage: hermes local-memory session <list|show|prune|purge> [options]",
        file=sys.stderr,
    )
    return 2


_SESSION_COUNT_KEYS = (
    "events",
    "summaries",
    "chunks",
    "observations",
    "session_scopes",
    "learnings",
    "learning_watermarks",
    "jobs",
    "embeddings",
    "facts",
    "fact_history",
    "fact_links",
    "fact_outcomes",
    "retrieval_feedback",
    "events_fts",
    "event_chunks_fts",
    "session_summaries_fts",
    "facts_fts",
    "trash_entries",
    "graph_entities",
)


def _print_session_counts(counts: dict[str, int]) -> None:
    for key in _SESSION_COUNT_KEYS:
        print(f"  {key:<22} {int(counts.get(key) or 0):>6}")


def _empty_session_counts() -> dict[str, int]:
    counts = {key: 0 for key in _SESSION_COUNT_KEYS}
    counts.update(
        {
            "event_chunks": 0,
            "session_summaries": 0,
            "session_learning_watermarks": 0,
            "session_learnings": 0,
            "deleted_sessions": 0,
            "session_entities": 0,
        }
    )
    return counts


def _session_list(args: argparse.Namespace) -> int:
    from .render import print_json
    from .sessions import read_sessions
    home = _home()
    config = _config(home)
    db_path = _db_path(home, config)
    if not db_path.exists():
        rows = []
    else:
        try:
            rows = read_sessions(db_path, limit=int(args.limit))
        except (sqlite3.Error, OSError) as exc:
            return _storage_error(
                args, "local-memory session list", exc
            )
    payload = {"ok": True, "sessions": rows, "count": len(rows)}
    if getattr(args, "json", False):
        print_json(payload)
        return 0
    print(f"Sessions ({len(rows)})")
    print("-" * 78)
    if not rows:
        print("  No archived sessions.")
        return 0
    for row in rows:
        title = str(row.get("title") or "(untitled)")
        deleted = " [trashed]" if row.get("deleted") else ""
        print(
            f"  {row['session_id']:<24} {title[:38]:<38} "
            f"events {int(row.get('events') or 0):>4} "
            f"chunks {int(row.get('chunks') or 0):>4} "
            f"obs {int(row.get('observations') or 0):>3} "
            f"learn {int(row.get('learnings') or 0):>3}{deleted}"
        )
    print("\nInspect with: hermes local-memory session show <session_id>")
    return 0


def _session_show(args: argparse.Namespace) -> int:
    from .render import print_json
    from .sessions import read_session
    home = _home()
    config = _config(home)
    db_path = _db_path(home, config)
    try:
        detail = read_session(db_path, str(args.session_id))
    except (sqlite3.Error, OSError, ValueError) as exc:
        return _storage_error(args, "local-memory session show", exc)
    payload = {"ok": True, **detail}
    if getattr(args, "json", False):
        print_json(payload)
        return 0 if detail["found"] else 1
    if not detail["found"]:
        print(
            f"Session {detail['session_id']} was not found.",
            file=sys.stderr,
        )
        return 1
    summary = detail.get("summary") or {}
    print(f"Session {detail['session_id']}")
    print(f"  title        {summary.get('title') or '(untitled)'}")
    if summary:
        print(f"  messages     {int(summary.get('message_count') or 0)}")
        print(f"  updated      {summary.get('updated_at') or '-'}")
        print(f"  started      {summary.get('started_at') or '-'}")
        print(f"  ended        {summary.get('ended_at') or '-'}")
        print(
            "  trashed      "
            + ("yes" if summary.get("deleted_at") else "no")
        )
        if summary.get("summary"):
            print(f"  summary      {_snippet_text(summary.get('summary'), 400)}")
    elif detail.get("deleted_session"):
        print("  title        (trashed, no summary)")
    print("  purge scope (dry-run counts):")
    _print_session_counts(detail["counts"])
    linked = int(detail.get("linked_facts") or 0)
    if linked:
        print(
            f"  linked facts {linked:>6}  "
            "(not deleted unless --include-facts is passed)"
        )
    for event in detail.get("recent_events") or []:
        print(
            f"  event #{event['id']:<6} {event['role']:<9} "
            f"{event['created_at']}  {event['snippet']}"
        )
    print("\nPurge with: hermes local-memory session purge <session_id>")
    return 0


def _snippet_text(value: Any, limit: int) -> str:
    text = " ".join(str(value or "").replace("\n", " ").split())
    if len(text) <= limit:
        return text
    return text[: max(0, limit - 3)].rstrip() + "..."


def _session_purge_payload(
    *,
    session_id: str,
    dry_run: bool,
    include_facts: bool,
    counts: dict[str, int],
    session_found: bool,
    linked_facts: int,
    learning_watermarks: int,
    orphans: int,
    result: dict[str, Any] | None = None,
) -> dict[str, Any]:
    status = "dry_run" if dry_run else "purged"
    if not session_found:
        status = "not_found"
    payload: dict[str, Any] = {
        "ok": True,
        "session_id": session_id,
        "dry_run": dry_run,
        "include_facts": bool(include_facts),
        "status": status,
        "session_found": bool(session_found),
        "counts": dict(counts),
        **{key: int(value or 0) for key, value in counts.items()},
        "linked_facts": int(linked_facts),
        "learning_watermarks": int(learning_watermarks),
        "orphans": int(orphans),
    }
    if result is not None:
        payload.update(result)
    return payload


def _print_session_purge(payload: dict[str, Any]) -> None:
    dry_run = bool(payload.get("dry_run"))
    suffix = "dry-run" if dry_run else "deleted"
    print(
        f"local-memory session purge {payload['session_id']} ({suffix})"
    )
    print(
        "  session found "
        + ("yes" if payload.get("session_found") else "no")
    )
    _print_session_counts(payload["counts"])
    linked = int(payload.get("linked_facts") or 0)
    if linked and not payload.get("include_facts"):
        print(
            f"  linked facts {linked:>6}  "
            "(not deleted; pass --include-facts to remove)"
        )
    print(f"  orphans       {int(payload.get('orphans') or 0):>6}")
    if dry_run:
        print("  no rows written; re-run with --yes to delete")


def _session_purge(args: argparse.Namespace) -> int:
    from .render import print_json
    from .sessions import SessionRecall, display_session_counts, preview_session_purge
    from .store import MemoryStore, SchemaVersionError
    home = _home()
    config = _config(home)
    db_path = _db_path(home, config)
    session_id = str(args.session_id or "").strip()
    include_facts = bool(getattr(args, "include_facts", False))

    if not db_path.exists():
        payload = _session_purge_payload(
            session_id=session_id,
            dry_run=not bool(getattr(args, "yes", False)),
            include_facts=include_facts,
            counts=_empty_session_counts(),
            session_found=False,
            linked_facts=0,
            learning_watermarks=0,
            orphans=0,
        )
        if getattr(args, "json", False):
            print_json(payload)
        else:
            _print_session_purge(payload)
        return 0

    if not bool(getattr(args, "yes", False)):
        try:
            preview = preview_session_purge(
                db_path, session_id, include_facts=include_facts
            )
        except (sqlite3.Error, OSError, ValueError) as exc:
            return _storage_error(args, "local-memory session purge", exc)
        payload = _session_purge_payload(
            session_id=session_id,
            dry_run=True,
            include_facts=include_facts,
            counts=preview["counts"],
            session_found=preview["session_found"],
            linked_facts=preview["linked_facts"],
            learning_watermarks=preview["learning_watermarks"],
            orphans=preview["orphans"],
        )
        if getattr(args, "json", False):
            print_json(payload)
        else:
            _print_session_purge(payload)
        return 0

    try:
        store = MemoryStore(db_path)
    except (sqlite3.Error, SchemaVersionError, OSError) as exc:
        return _storage_error(args, "local-memory session purge", exc)
    try:
        sessions = SessionRecall(store.db_path, store=store)
        try:
            result = sessions.purge_session(
                session_id, include_facts=include_facts
            )
        finally:
            sessions.close()
    except (sqlite3.Error, SchemaVersionError, OSError, ValueError) as exc:
        return _storage_error(args, "local-memory session purge", exc)
    finally:
        store.close()

    counts = display_session_counts(result)
    payload = _session_purge_payload(
        session_id=session_id,
        dry_run=False,
        include_facts=include_facts,
        counts=counts,
        session_found=bool(result.get("session_found")),
        linked_facts=int(result.get("linked_facts") or 0),
        learning_watermarks=int(
            result.get("learning_watermarks_deleted") or 0
        ),
        orphans=int(result.get("orphans") or 0),
        result=result,
    )
    if getattr(args, "json", False):
        print_json(payload)
    else:
        _print_session_purge(payload)
    return 0


def _session_prune_payload(
    preview: dict[str, Any],
    *,
    dry_run: bool,
    summarize_first: bool,
    backup: dict[str, Any] | None = None,
    result: dict[str, Any] | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "ok": True,
        "status": "dry_run" if dry_run else "pruned",
        "dry_run": bool(dry_run),
        "read_only": bool(dry_run),
        "summarize_first": bool(summarize_first),
        **preview,
    }
    if backup is not None:
        payload["backup"] = backup
        payload["backup_path"] = str(backup.get("path") or "")
        payload["backup_checksum"] = str(backup.get("sha256") or "")
    if result is not None:
        payload.update(result)
    payload["dry_run"] = bool(dry_run)
    payload["read_only"] = bool(dry_run)
    return payload


def _print_session_prune(payload: dict[str, Any]) -> None:
    suffix = "dry-run" if payload.get("dry_run") else "pruned"
    print(f"local-memory session prune ({suffix})")
    days = int(payload.get("older_than_days") or 0)
    max_events = int(payload.get("max_events") or 0)
    if days:
        cutoff = str(payload.get("cutoff") or "")
        print(f"  older than    {days} days" + (f" (before {cutoff})" if cutoff else ""))
    if max_events:
        print(f"  max events    {max_events}")
    print(
        f"  events        {int(payload.get('events') or 0):>6} "
        f"in {int(payload.get('sessions') or 0)} sessions"
    )
    missing = int(payload.get("sessions_without_summary") or 0)
    hint = " (use --summarize-first)" if payload.get("dry_run") and missing else ""
    print(f"  no summary    {missing:>6} sessions{hint}")
    print(
        f"  archive       {_human_bytes(int(payload.get('archive_bytes') or 0))} "
        f"(database {_human_bytes(int(payload.get('database_bytes') or 0))})"
    )
    backup_path = str(payload.get("backup_path") or "")
    if backup_path:
        print(f"  backup        {_display_path(backup_path)}")
    if payload.get("dry_run"):
        print("  no rows written; re-run with --yes to apply")
        return
    print(
        f"  summaries     {int(payload.get('summaries_created') or 0)} created, "
        f"{int(payload.get('summaries_skipped') or 0)} skipped"
    )
    print(
        f"  deleted       {int(payload.get('events_deleted') or 0)} events "
        f"in {int(payload.get('sessions_affected') or 0)} sessions"
    )
    skipped_events = int(payload.get("skipped_events") or 0)
    if skipped_events:
        print(
            f"  kept          {skipped_events} events "
            "(summary unavailable; no transcript deleted)"
        )


def _session_prune(args: argparse.Namespace) -> int:
    from .maintenance import backup_now, resolve_backup_dir
    from .render import print_json
    from .sessions import SessionRecall, preview_event_prune
    from .store import MemoryStore, SchemaVersionError
    home = _home()
    config = _config(home)
    db_path = _db_path(home, config)
    older_than_days = max(0, int(getattr(args, "older_than", 0) or 0))
    max_events = max(0, int(getattr(args, "max_events", 0) or 0))
    summarize_first = bool(getattr(args, "summarize_first", False))
    dry_run = bool(getattr(args, "dry_run", False) or not getattr(args, "yes", False))
    if older_than_days <= 0 and max_events <= 0:
        print(
            "local-memory session prune: pass --older-than <days> "
            "and/or --max-events <count>",
            file=sys.stderr,
        )
        return 2
    try:
        preview = preview_event_prune(
            db_path, older_than_days=older_than_days, max_events=max_events
        )
    except (sqlite3.Error, OSError, ValueError) as exc:
        return _storage_error(args, "local-memory session prune", exc)

    if dry_run:
        payload = _session_prune_payload(
            preview,
            dry_run=True,
            summarize_first=summarize_first,
        )
        if getattr(args, "json", False):
            print_json(payload)
        else:
            _print_session_prune(payload)
        return 0

    if not db_path.exists():
        return _storage_error(
            args,
            "local-memory session prune",
            FileNotFoundError(f"database not found: {db_path}"),
        )
    backup_dir = resolve_backup_dir(home, str(config.get("backup_dir") or ""))
    try:
        backup = backup_now(
            db_path,
            backup_dir,
            keep=int(config.get("backup_keep", 7) or 7),
        )
    except (sqlite3.Error, OSError, RuntimeError, ValueError) as exc:
        return _storage_error(args, "local-memory session prune", exc)
    if backup.get("status") != "created" or not backup.get("path"):
        return _storage_error(
            args,
            "local-memory session prune",
            RuntimeError("verified backup was not created; prune aborted"),
        )

    try:
        store = MemoryStore(db_path)
    except (sqlite3.Error, SchemaVersionError, OSError) as exc:
        return _storage_error(args, "local-memory session prune", exc)
    try:
        sessions = SessionRecall(store.db_path, store=store)
        try:
            result = sessions.prune_events(
                older_than_days=older_than_days,
                max_events=max_events,
                summarize_missing=summarize_first,
            )
        finally:
            sessions.close()
    except (sqlite3.Error, SchemaVersionError, OSError, ValueError) as exc:
        return _storage_error(args, "local-memory session prune", exc)
    finally:
        store.close()

    payload = _session_prune_payload(
        preview,
        dry_run=False,
        summarize_first=summarize_first,
        backup=backup,
        result=result,
    )
    if getattr(args, "json", False):
        print_json(payload)
    else:
        _print_session_prune(payload)
    return 0


def _load_tui_main():
    """Load the plugin-root TUI package under every supported loader.

    Hermes loads this plugin dynamically as a nested package such as
    ``_hermes_user_memory.<source>.core.cli``; ``tui/`` lives at the plugin
    root. Try the parent-relative import first, then load the plugin root as a
    private package so ``tui``'s own relative imports work even when the
    plugin root is absent from ``sys.path``.
    """

    try:
        from ..tui import main as tui_main
    except ImportError:
        root = Path(__file__).resolve().parents[1]
        package_name = "_local_memory_tui_plugin"
        if package_name not in sys.modules:
            spec = importlib.util.spec_from_file_location(
                package_name,
                root / "__init__.py",
                submodule_search_locations=[str(root)],
            )
            if spec is None or spec.loader is None:
                raise ImportError("cannot load local-memory TUI package") from None
            package = importlib.util.module_from_spec(spec)
            sys.modules[package_name] = package
            spec.loader.exec_module(package)
        tui_main = importlib.import_module(f"{package_name}.tui").main
    return tui_main


def _tui(args: argparse.Namespace) -> int:
    from .maintenance import resolve_backup_dir
    tui_main = _load_tui_main()
    home = _home()
    config = _config(home)
    peer_id = _peer_id(args, config)
    db_path = str(args.db or "").strip()
    if not db_path and not args.smoke_test:
        db_path = str(_db_path(home, config))
    workspace = str(
        getattr(args, "workspace", None)
        or config.get("workspace_id")
        or "hermes"
    )
    argv = [
        "--peer",
        peer_id,
        "--workspace",
        workspace,
        "--home",
        str(home),
        "--backup-dir",
        str(resolve_backup_dir(home, config.get("backup_dir"))),
    ]
    if getattr(args, "scope", None) is not None:
        argv.extend(["--scope", str(args.scope)])
    if db_path:
        argv.extend(["--db", db_path])
    if args.smoke_test:
        argv.append("--smoke-test")
    return int(tui_main(argv) or 0)


def _scopes(args: argparse.Namespace) -> int:
    """List typed scopes with their fact/session/pending counts."""

    from .render import print_json
    from .scoping import is_isolated_scope, scope_kind, scope_label
    from .store import MemoryStore
    home = _home()
    config = _config(home)
    peer_id = _peer_id(args, config)
    store = MemoryStore(_db_path(home, config))
    try:
        workspace = str(
            getattr(args, "workspace", None)
            or config.get("workspace_id")
            or "hermes"
        ).strip() or "hermes"
        rows = store.scope_stats(peer_id=peer_id, workspace_id=workspace)
        for row in rows:
            scope_id = str(row.get("scope_id") or "")
            row["label"] = scope_label(scope_id)
            row["kind"] = scope_kind(scope_id)
            row["is_global"] = not scope_id
            row["is_isolated"] = is_isolated_scope(scope_id)
        payload = {
            "workspace_id": workspace,
            "scopes": rows,
            "total": len(rows),
        }
        if getattr(args, "json", False):
            print_json(payload)
        else:
            print(f"Scopes ({workspace})")
            print("-" * 78)
            for row in rows:
                print(
                    f"  {row['label']:<32} {row['kind']:<8} "
                    f"facts {row['facts_active']:>4}/{row['facts_total']:<4} "
                    f"events {row['events']:>4} "
                    f"sessions {row['sessions']:>3} "
                    f"pending {row['pending_observations'] + row['pending_learnings']:>3}"
                )
        return 0
    finally:
        store.close()


def _promote_scope(args: argparse.Namespace) -> int:
    """Move one fact to another scope, preserving audit provenance."""

    from .render import print_json
    from .scoping import normalize_scope_id, scope_label
    from .store import MemoryStore
    home = _home()
    config = _config(home)
    raw_target = str(args.to or "").strip()
    target = normalize_scope_id(raw_target)
    if raw_target and not target and raw_target.lower() not in {"global", "none"}:
        print(f"invalid target scope: {raw_target}")
        return 2
    store = MemoryStore(_db_path(home, config))
    try:
        result = store.promote_fact_scope(
            int(args.fact_id),
            target,
            source="cli",
            reason=str(args.reason or ""),
        )
    except ValueError as exc:
        print(f"error: {exc}")
        return 1
    finally:
        store.close()
    if getattr(args, "json", False):
        print_json(result)
    elif result.get("status") == "promoted":
        print(
            f"fact {result['fact_id']} promoted: "
            f"{scope_label(result.get('from_scope'))} -> "
            f"{scope_label(result.get('to_scope'))}"
        )
    elif result.get("status") == "duplicate":
        print(
            f"fact {result['fact_id']} not promoted: an identical active fact "
            f"({result['existing_fact_id']}) already exists in "
            f"{scope_label(result.get('target_scope'))}"
        )
    else:
        print(
            f"fact {result['fact_id']} already in "
            f"{scope_label(result.get('scope_id'))}"
        )
    return 0


def _export(args: argparse.Namespace) -> int:
    """Export a portable JSONL or Markdown archive."""

    from .portability import write_export
    from .privacy import pii_redacted_logs, redact_pii
    from .render import print_json
    from .scoping import normalize_scope_id
    from .store import MemoryStore
    home = _home()
    config = _config(home)
    store = MemoryStore(_db_path(home, config))
    raw_scope = getattr(args, "scope", None)
    scope_ids = (
        [normalize_scope_id(raw_scope)] if raw_scope is not None else None
    )
    redact_personal = bool(getattr(args, "redact_pii", False))
    try:
        with pii_redacted_logs():
            result = write_export(
                store,
                args.output,
                output_format=str(args.format or "jsonl"),
                scope_ids=scope_ids,
                include_deleted=bool(args.include_deleted),
                include_learnings=bool(args.include_learnings),
                redact=bool(args.redact_secrets),
                redact_personal=redact_personal,
            )
    except (OSError, ValueError, sqlite3.Error, MemoryError) as exc:
        detail = redact_pii(exc) if redact_personal else str(exc)
        print(f"export failed: {detail}", file=sys.stderr)
        return 1
    finally:
        store.close()
    if getattr(args, "json", False):
        print_json(result)
    else:
        counts = ", ".join(
            f"{key}={value}" for key, value in sorted(
                result["record_counts"].items()
            )
        )
        print(
            f"exported {result['format']} to {result['output']} "
            f"({counts})"
        )
    return 0


def _import_archive(args: argparse.Namespace) -> int:
    """Import a JSONL export idempotently with explicit conflict policy."""

    from .portability import import_export
    from .render import print_json
    from .scoping import normalize_scope_id
    from .store import MemoryStore
    home = _home()
    config = _config(home)
    raw_override = getattr(args, "scope_override", None)
    scope_override = (
        normalize_scope_id(raw_override) if raw_override is not None else ""
    )
    store = MemoryStore(_db_path(home, config))
    try:
        summary = import_export(
            store,
            args.path,
            conflict_policy=str(args.conflict_policy or "stage"),
            scope_override=scope_override,
            dry_run=bool(args.dry_run),
            source="cli",
            evolution_config=config,
        )
    except (OSError, ValueError) as exc:
        print(f"import failed: {exc}", file=sys.stderr)
        return 1
    finally:
        store.close()
    if getattr(args, "json", False):
        print_json(summary)
    else:
        prefix = "dry-run: " if summary.get("dry_run") else ""
        print(
            f"{prefix}imported={summary['imported']} "
            f"skipped_duplicate={summary['skipped_duplicate']} "
            f"staged_conflict={summary['staged_conflict']} "
            f"skipped_conflict={summary['skipped_conflict']} "
            f"links_restored={summary['links_restored']} "
            f"learnings={summary['learnings_imported']} "
            f"errors={len(summary.get('errors') or [])}"
        )
        for error in summary.get("errors") or []:
            print(
                f"  {error.get('record')} "
                f"{error.get('export_id')}: {error.get('error')}"
            )
    return 1 if summary.get("errors") else 0


def _feedback(args: argparse.Namespace) -> int:
    """Record deterministic retrieval feedback for one fact."""

    from .render import print_json
    from .store import MemoryStore
    home = _home()
    config = _config(home)
    store = MemoryStore(_db_path(home, config))
    try:
        record = store.record_feedback(
            int(args.fact_id),
            str(args.signal or ""),
            query=str(args.query or ""),
            reason=str(args.reason or ""),
            source="cli",
        )
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    finally:
        store.close()
    if getattr(args, "json", False):
        print_json({"ok": True, "feedback": record})
    else:
        print(
            f"recorded {record['signal']} feedback for fact {record['fact_id']}"
            + (f" ({record['reason']})" if record.get("reason") else "")
        )
    return 0


class _PeerAction(argparse.Action):
    """Mark an explicitly supplied --peer value, even when it is local-user."""

    def __call__(self, parser, namespace, values, option_string=None):
        del parser, option_string
        setattr(namespace, self.dest, values)
        namespace._peer_explicit = True


def _add_peer_arg(
    parser: argparse.ArgumentParser, help_text: str | None = None
) -> None:
    parser.add_argument(
        "--peer",
        default="local-user",
        action=_PeerAction,
        help=help_text
        or "peer id (default: local_memory.json peer_id or local-user)",
    )


def _add_workspace_arg(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--workspace",
        default=None,
        help="workspace id (default: local_memory.json or hermes)",
    )


class _UnsupportedScopeAction(argparse.Action):
    def __init__(self, option_strings, dest, **kwargs):
        nargs = 0 if option_strings and option_strings[0] == "--all-scopes" else None
        super().__init__(option_strings, dest, nargs=nargs, **kwargs)

    def __call__(self, parser, namespace, values, option_string=None):
        del namespace, values
        parser.error(
            f"{option_string} is not supported for this command; "
            "use a scope-aware command such as search, list, or pending"
        )


def _add_unsupported_scope_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--scope", action=_UnsupportedScopeAction, help=argparse.SUPPRESS)
    parser.add_argument(
        "--all-scopes", action=_UnsupportedScopeAction, help=argparse.SUPPRESS
    )


def _add_temporal_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--as-of",
        default="",
        help="valid-time reconstruction at an ISO-8601/YYYY-MM-DD instant",
    )
    parser.add_argument(
        "--belief-as-of",
        default="",
        help="system-time belief reconstruction at an ISO-8601/YYYY-MM-DD instant",
    )


def _add_scope_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--scope",
        default=None,
        help=(
            "exact scope: Global (empty), git:/dir: project, agent:<name>, "
            "or task:<id>"
        ),
    )
    parser.add_argument(
        "--all-scopes",
        action="store_true",
        help="read across every scope instead of Global + active project",
    )


def _add_output_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--json",
        action="store_true",
        help="emit the full machine-readable JSON payload",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="include paths, metadata, and diagnostics in human output",
    )


LOCAL_MEMORY_DESCRIPTION = (
    "Local-first persistent memory plugin for Hermes Agent backed by a single "
    "SQLite file with FTS5 lexical search, optional BYOK embeddings, knowledge graph, "
    "bi-temporal recall, and a zero-LLM hot path."
)

LOCAL_MEMORY_GUIDE = """Guide:
  Start with 'hermes local-memory doctor' to verify your runtime and database, or open 'hermes local-memory tui' for an interactive view.
  Session prunes and purges default to dry-run; pass --yes to apply changes.

Examples:
  hermes local-memory tui
  hermes local-memory doctor
  hermes local-memory search "release checklist"
  hermes local-memory session list
  hermes local-memory session prune --older-than 90 --dry-run
  hermes local-memory session purge <session_id> --yes
"""

_GRUVBOX_GREEN = "\033[38;2;184;187;38m"
_GRUVBOX_FG = "\033[38;2;235;219;178m"
_GRUVBOX_YELLOW = "\033[38;2;250;189;47m"
_GRUVBOX_GRAY = "\033[2m\033[38;2;146;131;116m"
_GRUVBOX_AQUA = "\033[38;2;142;192;124m"
_GRUVBOX_PURPLE = "\033[38;2;211;134;155m"
_ANSI_RESET = "\033[0m"

_SUBCOMMAND_GROUPS = (
    (
        "Memory & Facts",
        (
            "add",
            "list",
            "inspect",
            "forget",
            "restore",
            "pin",
            "unpin",
            "keywords",
            "promote-scope",
        ),
    ),
    (
        "Sessions & Scopes",
        ("session", "scopes", "profile", "import-builtin"),
    ),
    (
        "Knowledge Graph & Consolidation",
        (
            "link",
            "unlink",
            "links",
            "record-outcome",
            "pending",
            "approve",
            "reject",
            "resolve",
            "promote",
            "improve",
            "consolidate",
            "dream",
            "feedback",
            "conflicts",
        ),
    ),
    (
        "Search, Trace & Quality",
        ("search", "trace", "preview", "quality", "status"),
    ),
    (
        "Maintenance & Backup",
        ("backup", "compact", "reindex", "export", "import"),
    ),
    ("Setup, Health & UI", ("setup", "doctor", "health", "stats", "tui")),
)


def _help_color_enabled() -> bool:
    """True only for an interactive, color-enabled help stream.

    Hermes speculatively parses arguments with stdout redirected to a
    ``StringIO`` so it can replay ``--help`` after routing subcommands.  The
    real terminal is still available as ``sys.__stdout__``, so use it as the
    fallback without forcing color into actual pipes or files.
    """

    if os.environ.get("NO_COLOR"):
        return False
    if str(os.environ.get("TERM") or "").strip().lower() == "dumb":
        return False
    for stream in (sys.stdout, getattr(sys, "__stdout__", None)):
        if stream is not None and bool(
            getattr(stream, "isatty", lambda: False)()
        ):
            return True
    return False


def _paint(text: str, color: str) -> str:
    return f"{color}{text}{_ANSI_RESET}"


def _paint_command(command: str) -> str:
    parts = re.split(r"(<[^>]+>)", command)
    rendered: list[str] = []
    for part in parts:
        if not part:
            continue
        if part.startswith("<") and part.endswith(">"):
            rendered.append(_paint(part, _GRUVBOX_PURPLE))
        else:
            rendered.append(_paint(part, _GRUVBOX_AQUA))
    return "".join(rendered)


def _style_help_guide(text: str) -> str:
    lines: list[str] = []
    for line in text.splitlines():
        stripped = line.strip()
        prefix = line[: len(line) - len(line.lstrip())]
        if not stripped:
            lines.append("")
        elif stripped in {"Guide:", "Examples:"}:
            lines.append(prefix + _paint(stripped, _GRUVBOX_GRAY))
        elif stripped.startswith("hermes local-memory"):
            lines.append(prefix + _paint_command(stripped))
        else:
            lines.append(prefix + _paint(stripped, _GRUVBOX_FG))
    return "\n".join(lines)


class _CommandGroupHeading(argparse.Action):
    """A non-selectable heading row in the subcommand help list."""

    def __init__(self, title: str) -> None:
        super().__init__(
            option_strings=[],
            dest=title or "_spacer",
            metavar=title,
            help="",
        )


class _GruvboxHelpFormatter(argparse.RawDescriptionHelpFormatter):
    """Apply Gruvbox colors to the description, headings, and guide."""

    def _format_text(self, text: str) -> str:
        formatted = super()._format_text(text)
        if not _help_color_enabled():
            return formatted
        if text.strip() == LOCAL_MEMORY_DESCRIPTION:
            return _paint(formatted, _GRUVBOX_GREEN)
        if text.strip() == LOCAL_MEMORY_GUIDE.strip():
            return _style_help_guide(formatted)
        return formatted

    def _format_action(self, action: argparse.Action) -> str:
        formatted = super()._format_action(action)
        if (
            isinstance(action, _CommandGroupHeading)
            and action.metavar
            and _help_color_enabled()
        ):
            prefix = formatted[: len(formatted) - len(formatted.lstrip())]
            title = formatted.strip()
            if title:
                return f"{prefix}{_paint(title, _GRUVBOX_YELLOW)}\n"
        return formatted


class _TrackExplicitAction(argparse.Action):
    """Store an option value and record that the user supplied it explicitly."""

    def __call__(
        self,
        parser: argparse.ArgumentParser,
        namespace: argparse.Namespace,
        values: Any,
        option_string: str | None = None,
    ) -> None:
        del parser, option_string
        setattr(namespace, self.dest, values)
        setattr(namespace, f"{self.dest}_explicit", True)


def _group_subcommands(subs: Any) -> None:
    """Insert category headings into argparse's generated subcommand list."""

    actions = list(getattr(subs, "_choices_actions", []) or [])
    if not actions:
        return
    by_name = {str(getattr(action, "dest", "")): action for action in actions}
    ordered: list[Any] = []
    used: set[str] = set()
    for index, (title, names) in enumerate(_SUBCOMMAND_GROUPS):
        if index:
            ordered.append(_CommandGroupHeading(""))
        ordered.append(_CommandGroupHeading(f"{title}:"))
        for name in names:
            action = by_name.get(name)
            if action is not None:
                ordered.append(action)
                used.add(name)
    for action in actions:
        if str(getattr(action, "dest", "")) not in used:
            ordered.append(action)
    subs._choices_actions[:] = ordered



def register_cli(subparser: Any) -> None:
    subparser.description = LOCAL_MEMORY_DESCRIPTION
    subparser.epilog = LOCAL_MEMORY_GUIDE
    subparser.formatter_class = _GruvboxHelpFormatter
    subparser.set_defaults(func=local_memory_command)
    subs = subparser.add_subparsers(
        dest="local_memory_cmd", metavar="<command>"
    )
    pending = subs.add_parser("pending", help="List pending observations")
    pending.add_argument("--limit", type=int, default=50)
    _add_scope_args(pending)
    _add_workspace_arg(pending)
    _add_peer_arg(
        pending,
        help_text="peer id to review (default: local_memory.json peer_id or local-user)",
    )
    _add_output_args(pending)
    pending.set_defaults(func=_wrap_cli_handler(_pending))

    approve = subs.add_parser("approve", help="Approve pending observations")
    approve.add_argument("id", nargs="?", type=int)
    approve.add_argument("--all", action="store_true")
    approve.add_argument("--by", default="local-user")
    approve.add_argument("--reason", default="")
    _add_scope_args(approve)
    _add_workspace_arg(approve)
    _add_peer_arg(
        approve,
        help_text="peer id to review (default: local_memory.json peer_id or local-user)",
    )
    approve.set_defaults(func=_wrap_cli_handler(_approve))

    reject = subs.add_parser("reject", help="Reject pending observations")
    reject.add_argument("id", nargs="?", type=int)
    reject.add_argument("--all", action="store_true")
    reject.add_argument("--by", default="local-user")
    reject.add_argument("--reason", default="")
    _add_scope_args(reject)
    _add_workspace_arg(reject)
    _add_peer_arg(
        reject,
        help_text="peer id to review (default: local_memory.json peer_id or local-user)",
    )
    reject.set_defaults(func=_wrap_cli_handler(_reject))

    resolve = subs.add_parser(
        "resolve", help="Resolve a pending observation or session learning"
    )
    resolve.add_argument("id", type=int)
    resolve.add_argument(
        "--kind", choices=["lesson", "observation"], default="lesson"
    )
    resolve.add_argument(
        "--decision", choices=["approve", "reject"], default="approve"
    )
    resolve.add_argument("--by", default="local-user")
    resolve.add_argument("--reason", default="")
    _add_output_args(resolve)
    resolve.set_defaults(func=_wrap_cli_handler(_resolve))

    promote = subs.add_parser("promote", help="Promote a fact into built-in memory")
    promote.add_argument("fact_id", type=int)
    promote.add_argument(
        "--target", choices=["auto", "memory", "user"], default="auto"
    )
    _add_scope_args(promote)
    promote.set_defaults(func=_wrap_cli_handler(_promote))

    profile = subs.add_parser("profile", help="Show the latest representation")
    _add_peer_arg(profile)
    _add_workspace_arg(profile)
    _add_unsupported_scope_args(profile)
    profile.set_defaults(func=_wrap_cli_handler(_profile))

    import_builtin = subs.add_parser(
        "import-builtin", help="Import approved built-in memory into local-memory"
    )
    import_builtin.add_argument("--dry-run", action="store_true")
    _add_peer_arg(import_builtin)
    _add_scope_args(import_builtin)
    import_builtin.set_defaults(func=_wrap_cli_handler(_import_builtin))

    improve = subs.add_parser(
        "improve",
        help="Distill sessions into gated session_learnings",
    )
    improve.add_argument("--session", default="")
    improve.add_argument("--since", default="")
    improve.add_argument("--budget", type=int, default=5)
    improve.add_argument("--auto-accept", action="store_true")
    improve.add_argument("--dry-run", action="store_true")
    _add_peer_arg(improve)
    _add_scope_args(improve)
    _add_output_args(improve)
    improve.set_defaults(func=_wrap_cli_handler(_improve))

    consolidate = subs.add_parser("consolidate", help="Run Dream-lite")
    consolidate.add_argument("--dry-run", action="store_true")
    _add_peer_arg(consolidate)
    _add_workspace_arg(consolidate)
    _add_unsupported_scope_args(consolidate)
    consolidate.set_defaults(func=_wrap_cli_handler(_consolidate))

    dream = subs.add_parser(
        "dream", help="Run deterministic offline Zettelkasten consolidation"
    )
    dream_group = dream.add_mutually_exclusive_group()
    dream_group.add_argument(
        "--dry-run", action="store_true", help="report the plan without mutations"
    )
    dream_group.add_argument(
        "--apply", action="store_true", help="apply links, Pending audit rows, and cursor"
    )
    dream.add_argument(
        "--full", action="store_true", help="scan all active facts, not only new ones"
    )
    _add_peer_arg(dream)
    dream.add_argument(
        "--scope",
        default=None,
        help="exact scope: Global (empty), git:<repo>, or dir:<folder>",
    )
    _add_workspace_arg(dream)
    _add_output_args(dream)
    dream.set_defaults(func=_wrap_cli_handler(_dream))

    link = subs.add_parser("link", help="Create a Zettelkasten fact link")
    link.add_argument("source_id", type=int)
    link.add_argument("target_id", type=int)
    link.add_argument(
        "--relation", choices=sorted(LINK_RELATIONS), default="related"
    )
    link.add_argument("--weight", type=float, default=0.8)
    link.add_argument("--confidence", type=float, default=0.8)
    link.set_defaults(func=_wrap_cli_handler(_link))

    unlink = subs.add_parser("unlink", help="Soft-retire a Zettelkasten fact link")
    unlink.add_argument("source_id", type=int)
    unlink.add_argument("target_id", type=int)
    unlink.add_argument(
        "--relation", choices=sorted(LINK_RELATIONS), default="related"
    )
    unlink.set_defaults(func=_wrap_cli_handler(_unlink))

    links = subs.add_parser("links", help="List active links for a fact")
    links.add_argument("fact_id", type=int)
    links.add_argument(
        "--all", dest="all_links", action="store_true", help="include retired links"
    )
    links.add_argument("--limit", type=int, default=50)
    _add_output_args(links)
    links.set_defaults(func=_wrap_cli_handler(_links))

    record_outcome = subs.add_parser(
        "record-outcome", help="Store a verified success, failure, or workaround"
    )
    record_outcome.add_argument("lesson")
    record_outcome.add_argument(
        "--status", required=True, choices=sorted(OUTCOME_STATUSES)
    )
    record_outcome.add_argument("--exit-code", dest="exit_code", type=int)
    record_outcome.add_argument("--evidence", default="")
    record_outcome.add_argument("--related-to", dest="related_to", type=int)
    record_outcome.add_argument(
        "--relation", choices=sorted(LINK_RELATIONS), default=""
    )
    record_outcome.add_argument("--verified-by", default="user")
    _add_peer_arg(record_outcome)
    _add_scope_args(record_outcome)
    _add_workspace_arg(record_outcome)
    record_outcome.set_defaults(func=_wrap_cli_handler(_record_outcome))

    add = subs.add_parser("add", help="Store one explicit human fact")
    add.add_argument("text")
    add.add_argument(
        "--category", choices=sorted(CATEGORIES), default="general"
    )
    add.add_argument("--keywords", default=None)
    add.add_argument("--importance", type=float, default=0.6)
    add.add_argument("--supersedes-id", dest="supersedes_id", type=int)
    add.add_argument("--reference-time", default="")
    add.add_argument(
        "--trust-tier",
        choices=["human_direct", "agent_extracted", "external_tool"],
        default="human_direct",
    )
    add.add_argument(
        "--outcome-status", dest="outcome_status", choices=sorted(OUTCOME_STATUSES), default=""
    )
    add.add_argument("--exit-code", dest="exit_code", type=int)
    add.add_argument("--evidence", default="")
    add.add_argument("--verified-by", default="user")
    add.add_argument("--related-to", dest="related_to", type=int)
    add.add_argument(
        "--relation", choices=sorted(LINK_RELATIONS), default=""
    )
    _add_peer_arg(add)
    _add_scope_args(add)
    _add_workspace_arg(add)
    add.set_defaults(func=_wrap_cli_handler(_add))

    search = subs.add_parser("search", help="Hybrid search over durable facts")
    search.add_argument("query")
    search.add_argument("--limit", type=int, default=8)
    search.add_argument("--category", choices=sorted(CATEGORIES), default=None)
    search.add_argument(
        "--memory-kind",
        choices=["identity", "knowledge", "context", "instruction"],
        default="",
        help="optional memory kind filter",
    )
    _add_peer_arg(search)
    search.add_argument(
        "--historical",
        action="store_true",
        help="include superseded facts for past-state questions",
    )
    search.add_argument(
        "--diagnostics",
        action="store_true",
        help="include per-result ranking signals and evidence metadata",
    )
    search.add_argument(
        "--token-budget",
        type=int,
        default=None,
        metavar="TOKENS",
        help="limit total tokens returned across selected results",
    )
    search.add_argument(
        "--adaptive-weights",
        action="store_true",
        help="use query-profile RRF weights (experimental)",
    )
    search.add_argument(
        "--related",
        type=int,
        default=0,
        metavar="N",
        help="attach up to N related fact links per hit (0-5)",
    )
    _add_temporal_args(search)
    _add_scope_args(search)
    _add_output_args(search)
    search.set_defaults(func=_wrap_cli_handler(_search))

    setup = subs.add_parser(
        "setup",
        help="Choose FTS5-only, BYOK OpenAI-compatible, or local Hugging Face embeddings",
    )
    setup.add_argument(
        "--embedding",
        default="fts-only",
        choices=[
            "fts-only",
            "none",
            "openai-compatible",
            "openai_compatible",
            "remote",
            "huggingface",
            "local",
            "qwen3",
        ],
    )
    setup.add_argument("--preset", default="", choices=["", *sorted(EMBEDDING_PRESETS)])
    setup.add_argument("--model", default="")
    setup.add_argument("--base-url", default="")
    setup.add_argument("--api-key-env", default="")
    setup.add_argument("--dimensions", type=int, default=None)
    setup.add_argument(
        "--dtype",
        default="",
        choices=["", "auto", "float16", "bfloat16", "float32"],
        help="Local model dtype; auto uses float32 on CPU.",
    )
    setup.add_argument(
        "--max-seq-length",
        type=int,
        default=None,
        help="Maximum local embedding input tokens.",
    )
    setup.add_argument(
        "--trust-remote-code",
        action="store_true",
        help="Allow custom Hugging Face model code; opt-in and model-specific.",
    )
    setup.add_argument(
        "--yes",
        action="store_true",
        help="save without prompting, even if the key or packages are not detected",
    )
    _add_output_args(setup)
    setup.set_defaults(func=_wrap_cli_handler(_setup))

    reindex = subs.add_parser("reindex", help="Re-embed facts and summaries")
    reindex.add_argument(
        "--target", choices=["all", "facts", "summaries"], default="all"
    )
    reindex.add_argument("--batch-size", type=int, default=32)
    reindex.add_argument(
        "--all-models",
        action="store_true",
        help=(
            "with --force, clear vectors for every model before re-embedding "
            "the active model"
        ),
    )
    reindex.add_argument(
        "--force",
        action="store_true",
        help="Delete the active model's vectors first (after instruction changes)",
    )
    reindex.set_defaults(func=_wrap_cli_handler(_reindex))

    health = subs.add_parser("health", help="Status, jobs, backup, and DB check")
    _add_peer_arg(health)
    _add_workspace_arg(health)
    _add_unsupported_scope_args(health)
    _add_output_args(health)
    health.set_defaults(func=_wrap_cli_handler(_health))

    doctor = subs.add_parser(
        "doctor",
        help="Diagnose runtime, dependencies, database, and backup hardening",
    )
    _add_output_args(doctor)
    doctor.add_argument(
        "--fix",
        action="store_true",
        help=(
            "fix permissions, backfill legacy checksums, and remove orphaned "
            "v18/v19 side rows"
        ),
    )
    doctor.add_argument(
        "--fix-orphans",
        action="store_true",
        help=(
            "explicitly remove orphan event_chunks and side rows; never runs "
            "without this flag"
        ),
    )
    doctor.add_argument(
        "--dry-run",
        action="store_true",
        help="show the repair plan without changing anything",
    )
    doctor.add_argument(
        "--no-update-check",
        action="store_false",
        dest="update_check",
        default=True,
        help="skip the short online check for a newer local-memory release",
    )
    doctor.set_defaults(func=_wrap_cli_handler(_doctor))

    keywords = subs.add_parser(
        "keywords", help="Fill empty fact keywords with deterministic terms"
    )
    keywords.add_argument("--dry-run", action="store_true")
    keywords.add_argument("--force", action="store_true")
    keywords.add_argument("--limit", type=int, default=1000)
    _add_peer_arg(keywords)
    _add_scope_args(keywords)
    keywords.set_defaults(func=_wrap_cli_handler(_keywords))

    backup = subs.add_parser(
        "backup", help="Create, list, verify, or restore verified SQLite backups"
    )
    backup_action = backup.add_mutually_exclusive_group()
    backup_action.add_argument(
        "--force", action="store_true", help="create a backup even if one is fresh"
    )
    backup_action.add_argument(
        "--list",
        action="store_true",
        dest="list_backups",
        help="list backups without hashing them",
    )
    backup_action.add_argument(
        "--verify",
        nargs="?",
        const="latest",
        default=None,
        metavar="FILE",
        help="verify a backup by path, name, or latest (default)",
    )
    backup_action.add_argument(
        "--restore",
        default=None,
        metavar="FILE",
        help="restore a backup by path, name, or latest",
    )
    backup.add_argument(
        "--to",
        default=None,
        metavar="PATH",
        help="write the restored database to PATH instead of replacing live",
    )
    backup.add_argument(
        "--replace",
        action="store_true",
        help="replace the live database after a verified pre-restore safety backup",
    )
    backup.add_argument(
        "--dry-run",
        action="store_true",
        help="show the restore plan without writing (restore defaults to dry-run)",
    )
    backup.add_argument(
        "--yes",
        action="store_true",
        help="confirm a restore that writes a database",
    )
    backup.add_argument(
        "--allow-unverified",
        action="store_true",
        help="allow a backup with a missing or mismatched checksum sidecar",
    )
    backup.set_defaults(func=_wrap_cli_handler(_backup))

    list_facts = subs.add_parser("list", help="List active facts without loading embeddings")
    list_facts.add_argument("--limit", type=int, default=50)
    list_facts.add_argument(
        "--trust-tier",
        choices=["human_direct", "agent_extracted", "external_tool"],
        default="",
    )
    list_facts.add_argument("--pinned", action="store_true")
    _add_peer_arg(list_facts)
    _add_temporal_args(list_facts)
    _add_scope_args(list_facts)
    _add_output_args(list_facts)
    list_facts.set_defaults(func=_wrap_cli_handler(_list_facts))

    pin = subs.add_parser("pin", help="Pin/unpin a human rule")
    pin.add_argument("fact_id", type=int)
    pin_group = pin.add_mutually_exclusive_group()
    pin_group.add_argument("--pin", action="store_true", help=argparse.SUPPRESS)
    pin_group.add_argument("--unpin", action="store_true")
    pin.add_argument(
        "--trust-tier",
        choices=["human_direct", "agent_extracted", "external_tool"],
        default="",
    )
    _add_peer_arg(pin)
    pin.set_defaults(func=_wrap_cli_handler(_pin))

    unpin = subs.add_parser("unpin", help="Unpin a human rule")
    unpin.add_argument("fact_id", type=int)
    _add_peer_arg(unpin)
    unpin.set_defaults(func=_wrap_cli_handler(_pin), unpin=True, trust_tier="")

    inspect = subs.add_parser("inspect", help="Show fact provenance and lineage")
    inspect.add_argument("fact_id", type=int)
    _add_peer_arg(inspect)
    _add_output_args(inspect)
    inspect.set_defaults(func=_wrap_cli_handler(_inspect))

    stats = subs.add_parser(
        "stats",
        help="Show storage, memory, and embedding coverage without embedding load",
    )
    _add_output_args(stats)
    stats.set_defaults(func=_wrap_cli_handler(_stats_overview))

    review = subs.add_parser(
        "review",
        help="Show one read-only queue of decisions that need attention",
    )
    _add_peer_arg(
        review,
        help_text="peer id to review (default: local_memory.json peer_id or local-user)",
    )
    _add_workspace_arg(review)
    review.add_argument(
        "--scope",
        default=None,
        help="exact scope filter (default: review every scope)",
    )
    review.add_argument(
        "--limit",
        type=int,
        default=60,
        help="maximum queue items to return (default: 60; max: 5000)",
    )
    review.add_argument(
        "--facts-limit",
        type=int,
        default=500,
        help=(
            "maximum active facts to audit for conflicts "
            "(default: 500; max: 2000)"
        ),
    )
    review.add_argument(
        "--max-pairs",
        type=int,
        default=None,
        help=(
            "maximum conflict pairs to compare (default: audit all pairs up "
            "to 150000, then fall back to 30000)"
        ),
    )
    review.add_argument(
        "--merge",
        metavar="ITEM_ID",
        default=None,
        help=(
            "merge the pending observation identified by an id or "
            "pending:observation:<id> key (requires --text-file; dry-run "
            "unless --yes)"
        ),
    )
    review.add_argument(
        "--text-file",
        default=None,
        help=(
            "path to a UTF-8 file containing the caller-supplied merged fact "
            "text for --merge"
        ),
    )
    review.add_argument(
        "--dry-run",
        action="store_true",
        help="preview --merge without writing (default when --yes is absent)",
    )
    review.add_argument(
        "--yes",
        action="store_true",
        help="apply --merge (creates one fact, retires target, resolves observation)",
    )
    _add_output_args(review)
    review.set_defaults(func=_wrap_cli_handler(_review))

    conflicts = subs.add_parser(
        "conflicts",
        help="Audit duplicate and conflicting active facts without writing",
    )
    _add_peer_arg(
        conflicts,
        help_text="peer id to audit (default: local_memory.json peer_id or local-user)",
    )
    _add_workspace_arg(conflicts)
    conflicts.add_argument(
        "--scope",
        default=None,
        help="exact scope filter (default: audit every scope)",
    )
    conflicts.add_argument(
        "--category",
        choices=[
            "user_pref",
            "project",
            "tool",
            "decision",
            "general",
            "outcome",
        ],
        default="",
        help="only audit facts in this category",
    )
    conflicts.add_argument(
        "--limit",
        type=int,
        default=1000,
        help="maximum active facts to inspect (default: 1000)",
    )
    conflicts.add_argument(
        "--max-pairs",
        type=int,
        default=50000,
        help="maximum pairs to compare before truncating (default: 50000)",
    )
    _add_output_args(conflicts)
    conflicts.set_defaults(func=_wrap_cli_handler(_conflicts))

    compact = subs.add_parser(
        "compact",
        help="Remove orphan embeddings and optimize SQLite storage safely",
    )
    compact.add_argument(
        "--dry-run",
        action="store_true",
        help="report what would be cleaned without mutating the database",
    )
    compact.add_argument(
        "--vacuum",
        action="store_true",
        help="run VACUUM after maintenance (skipped gracefully if locked)",
    )
    compact.add_argument(
        "--prune-stale-embeddings",
        action="store_true",
        help=(
            "remove vectors for inactive embedding models, but only when the "
            "active model has 100%% fact and summary coverage"
        ),
    )
    _add_output_args(compact)
    compact.set_defaults(func=_wrap_cli_handler(_compact))

    maintain = subs.add_parser(
        "maintain",
        help=(
            "Preview or apply explicit retention/cleanup maintenance "
            "(dry-run by default)"
        ),
    )
    maintain.add_argument(
        "--jobs",
        action="store_true",
        help="prune finished job rows (the newest --keep are preserved)",
    )
    maintain.add_argument(
        "--events",
        action="store_true",
        help="prune old/overflow events (session summaries are preserved)",
    )
    maintain.add_argument(
        "--provenance",
        action="store_true",
        help="clear provenance refs whose target fact/event was purged",
    )
    maintain.add_argument(
        "--observations",
        action="store_true",
        help=(
            "revalidate pending observation conflict annotations "
            "(clears stale targets only; pair with --resolve-exact-duplicates "
            "for safe duplicate cleanup; never approves or rejects)"
        ),
    )
    maintain.add_argument(
        "--stale",
        action="store_true",
        help=(
            "scan active facts for stale archival candidates and optionally "
            "soft-archive them (dry-run unless --yes; pinned facts skipped)"
        ),
    )
    maintain.add_argument(
        "--resolve-exact-duplicates",
        action="store_true",
        help=(
            "with --observations, resolve candidate observations that "
            "exactly match an active fact (never changes facts; dry-run "
            "unless --yes)"
        ),
    )
    maintain.add_argument(
        "--by",
        action=_TrackExplicitAction,
        default="cli-maintain",
        help=(
            "actor recorded for --stale or --resolve-exact-duplicates "
            "(default: cli-maintain)"
        ),
    )
    maintain.add_argument(
        "--reason",
        action=_TrackExplicitAction,
        default="",
        help=(
            "optional audit reason for --stale or "
            "--resolve-exact-duplicates"
        ),
    )
    maintain.add_argument(
        "--links-backfill",
        action="store_true",
        help=(
            "backfill FTS-only lexical fact_links for active facts "
            "(idempotent; dry-run unless --yes)"
        ),
    )
    maintain.add_argument(
        "--drift-audit",
        action="store_true",
        help=(
            "read-only scan of active facts and pending observations for "
            "version/schema claims (never writes; no apply path)"
        ),
    )
    maintain.add_argument(
        "--limit",
        type=int,
        default=1000,
        help=(
            "maximum active facts to scan for --links-backfill "
            "(default: 1000)"
        ),
    )
    maintain.add_argument(
        "--older-than-days",
        type=int,
        default=30,
        help="age cutoff for --jobs/--events (0 disables the age cutoff)",
    )
    maintain.add_argument(
        "--keep",
        type=int,
        default=1000,
        help="newest finished jobs to keep (default: 1000)",
    )
    maintain.add_argument(
        "--max-events",
        type=int,
        default=0,
        help="also prune events beyond this global cap when --events is set",
    )
    maintain.add_argument(
        "--dry-run",
        action="store_true",
        help="preview without writing (default when --yes is absent)",
    )
    maintain.add_argument(
        "--yes",
        action="store_true",
        help="apply the selected cleanup (destructive; default is dry-run)",
    )
    _add_output_args(maintain)
    maintain.set_defaults(func=_wrap_cli_handler(_maintain))

    lifecycle = subs.add_parser(
        "lifecycle",
        help=(
            "Preview or apply memory lifecycle (context TTL expiry and "
            "opt-in importance decay); dry-run by default"
        ),
    )
    lifecycle.add_argument(
        "--status",
        action="store_true",
        help="show active facts per memory kind, TTL candidates, and last runs",
    )
    lifecycle.add_argument(
        "--expire",
        action="store_true",
        help="soft-expire context facts older than context_ttl_days",
    )
    lifecycle.add_argument(
        "--decay",
        action="store_true",
        help="apply importance decay when lifecycle_decay_enabled is true",
    )
    lifecycle.add_argument(
        "--dry-run",
        action="store_true",
        help="preview without writing (default when --yes is absent)",
    )
    lifecycle.add_argument(
        "--yes",
        action="store_true",
        help="apply the selected lifecycle pass (default is dry-run)",
    )
    _add_output_args(lifecycle)
    lifecycle.set_defaults(func=_wrap_cli_handler(_lifecycle))

    restore = subs.add_parser(
        "restore", help="Restore a soft-deleted fact and re-embed when configured"
    )
    restore.add_argument("fact_id", type=int)
    _add_peer_arg(restore)
    _add_scope_args(restore)
    restore.set_defaults(func=_wrap_cli_handler(_restore))

    forget = subs.add_parser("forget", help="Forget a fact by id, no embedding load")
    forget.add_argument("fact_id", type=int)
    forget.add_argument("--hard", action="store_true")
    forget.add_argument(
        "--purge-source",
        action="store_true",
        help=(
            "with --hard, purge/redact the linked source event, observations, "
            "and queued extraction payloads"
        ),
    )
    forget.add_argument(
        "--allow-pinned",
        action="store_true",
        help="authorize removing a pinned human rule (explicit human intent)",
    )
    _add_peer_arg(forget)
    _add_scope_args(forget)
    forget.set_defaults(func=_wrap_cli_handler(_forget))

    trace = subs.add_parser(
        "trace", help="Inspect deterministic recall channels and gates"
    )
    trace.add_argument("query")
    _add_peer_arg(trace)
    trace.add_argument("--top-k", type=int, default=5)
    trace.add_argument("--fact-id", type=int, default=None)
    _add_temporal_args(trace)
    _add_scope_args(trace)
    _add_output_args(trace)
    trace.set_defaults(func=_wrap_cli_handler(_trace))

    preview = subs.add_parser(
        "preview",
        help="Preview the exact next-turn prefetch block and budget diagnostics",
    )
    preview.add_argument(
        "query",
        nargs="?",
        default="",
        help="query to preview (defaults to a neutral profile query)",
    )
    preview.add_argument(
        "--scope",
        default=None,
        help="exact scope to preview (omit to use the active/default scope)",
    )
    preview.add_argument(
        "--budget",
        type=int,
        default=None,
        help="override the prefetch character budget",
    )
    preview.add_argument(
        "--session",
        default="",
        help="active session id to exclude from historical summaries",
    )
    preview.add_argument(
        "--historical",
        action="store_true",
        help="force the historical/superseded gate ON for this preview",
    )
    preview.add_argument("--json", action="store_true")
    preview.add_argument(
        "--raw",
        action="store_true",
        help="print the exact verbatim block sent to the LLM (no wrapping/colors)",
    )
    preview.set_defaults(func=_wrap_cli_handler(_preview))

    quality = subs.add_parser(
        "quality", help="Report recall quality and pending operator work"
    )
    quality.add_argument("--since", default="7d")
    _add_scope_args(quality)
    _add_output_args(quality)
    quality.set_defaults(func=_wrap_cli_handler(_quality))

    status = subs.add_parser("status", help="Show local-memory status")
    _add_peer_arg(status)
    _add_workspace_arg(status)
    _add_unsupported_scope_args(status)
    _add_output_args(status)
    status.set_defaults(func=_wrap_cli_handler(_status))

    session = subs.add_parser(
        "session", help="List, inspect, prune, or purge archived sessions"
    )
    session_subs = session.add_subparsers(dest="local_memory_session_cmd")
    session.set_defaults(func=_wrap_cli_handler(_session_usage))

    session_list = session_subs.add_parser(
        "list", help="List archived sessions with row counts"
    )
    session_list.add_argument(
        "--limit", type=int, default=50, help="maximum sessions to show"
    )
    _add_output_args(session_list)
    session_list.set_defaults(func=_wrap_cli_handler(_session_list))

    session_show = session_subs.add_parser(
        "show", help="Show one session, its summary, and purge counts"
    )
    session_show.add_argument("session_id")
    _add_output_args(session_show)
    session_show.set_defaults(func=_wrap_cli_handler(_session_show))

    session_prune = session_subs.add_parser(
        "prune",
        help="Prune old events (dry-run by default; backup before applying)",
    )
    session_prune.add_argument(
        "--older-than",
        type=int,
        default=0,
        metavar="DAYS",
        help="delete events older than DAYS (0 disables age pruning)",
    )
    session_prune.add_argument(
        "--max-events",
        type=int,
        default=0,
        metavar="COUNT",
        help="keep only the newest COUNT events (0 disables the cap)",
    )
    session_prune.add_argument(
        "--summarize-first",
        action="store_true",
        help=(
            "write deterministic offline summaries for affected sessions "
            "that have none before deleting their raw events"
        ),
    )
    prune_mode = session_prune.add_mutually_exclusive_group()
    prune_mode.add_argument(
        "--yes",
        action="store_true",
        help="apply the prune; a verified backup is created first",
    )
    prune_mode.add_argument(
        "--dry-run",
        action="store_true",
        help="explicitly request the default read-only preview",
    )
    session_prune.add_argument("--json", action="store_true")
    session_prune.set_defaults(func=_wrap_cli_handler(_session_prune))

    session_purge = session_subs.add_parser(
        "purge",
        help="Preview (default) or hard-delete one archived session",
    )
    session_purge.add_argument("session_id")
    purge_mode = session_purge.add_mutually_exclusive_group()
    purge_mode.add_argument(
        "--yes",
        action="store_true",
        help="perform the deletion; omit for a read-only dry run",
    )
    purge_mode.add_argument(
        "--dry-run",
        action="store_true",
        help="explicitly request the default read-only preview",
    )
    session_purge.add_argument(
        "--include-facts",
        action="store_true",
        help=(
            "also hard-delete facts sourced from or referenced by this "
            "session, including learning-linked facts and their metadata "
            "(durable facts are kept by default)"
        ),
    )
    session_purge.add_argument("--json", action="store_true")
    session_purge.set_defaults(func=_wrap_cli_handler(_session_purge))

    tui = subs.add_parser(
        "tui", help="Open the keyboard-driven terminal UI"
    )
    tui.add_argument("--db", default="", help="override local_memory.db path")
    _add_peer_arg(tui)
    tui.add_argument(
        "--smoke-test",
        action="store_true",
        help="exercise the TUI data path without starting Textual",
    )
    _add_scope_args(tui)
    tui.set_defaults(func=_wrap_cli_handler(_tui))

    scopes = subs.add_parser(
        "scopes", help="List active scopes with fact/session/pending counts"
    )
    scopes.add_argument("--workspace", default=None)
    _add_peer_arg(scopes)
    _add_output_args(scopes)
    scopes.set_defaults(func=_wrap_cli_handler(_scopes))

    promote_scope = subs.add_parser(
        "promote-scope",
        help="Promote a fact into global/project:/agent:/task: scope",
    )
    promote_scope.add_argument("fact_id", type=int)
    promote_scope.add_argument(
        "--to",
        required=True,
        help="target scope: global, project:<slug>, agent:<name>, task:<id>",
    )
    promote_scope.add_argument("--reason", default="")
    _add_output_args(promote_scope)
    promote_scope.set_defaults(func=_wrap_cli_handler(_promote_scope))

    export = subs.add_parser(
        "export",
        help="Export facts/links/outcomes/learnings as JSONL or Markdown",
    )
    export.add_argument("--format", choices=OUTPUT_MODES, default="jsonl")
    export.add_argument("--output", required=True, help="output path, or - for stdout")
    export.add_argument("--scope", default=None)
    export.add_argument("--all-scopes", action="store_true")
    export.add_argument("--include-deleted", action="store_true")
    export.add_argument("--include-learnings", action="store_true")
    export.add_argument("--redact-secrets", action="store_true")
    export.add_argument(
        "--redact-pii",
        action="store_true",
        help="mask emails, phones, cards, IDs, and IPs in export output and logs",
    )
    _add_output_args(export)
    export.set_defaults(func=_wrap_cli_handler(_export))

    import_cmd = subs.add_parser(
        "import", help="Import a JSONL export idempotently"
    )
    import_cmd.add_argument("path")
    import_cmd.add_argument("--scope-override", default=None)
    import_cmd.add_argument(
        "--conflict-policy",
        choices=CONFLICT_POLICIES,
        default="stage",
    )
    import_cmd.add_argument("--dry-run", action="store_true")
    _add_output_args(import_cmd)
    import_cmd.set_defaults(func=_wrap_cli_handler(_import_archive))

    feedback = subs.add_parser(
        "feedback",
        help="Record deterministic retrieval feedback for one fact",
    )
    feedback.add_argument("fact_id", type=int)
    feedback.add_argument(
        "--signal",
        required=True,
        choices=("helpful", "unhelpful", "harmful", "stale"),
    )
    feedback.add_argument("--query", default="")
    feedback.add_argument("--reason", default="")
    _add_output_args(feedback)
    feedback.set_defaults(func=_wrap_cli_handler(_feedback))


    _group_subcommands(subs)


def _command_label(args: argparse.Namespace) -> str:
    parts = ["local-memory"]
    top = str(getattr(args, "local_memory_cmd", "") or "").strip()
    if top:
        parts.append(top)
    session_command = str(
        getattr(args, "local_memory_session_cmd", "") or ""
    ).strip()
    if top == "session" and session_command:
        parts.append(session_command)
    return " ".join(parts)


def _input_error(
    args: argparse.Namespace, command: str, exc: Exception
) -> int:
    from .render import print_json
    message = str(exc) or exc.__class__.__name__
    if getattr(args, "json", False):
        print_json(
            {"ok": False, "error": message, "command": command}
        )
    else:
        print(f"{command}: {message}", file=sys.stderr)
    return 2


def _run_cli_handler(handler: Any, args: argparse.Namespace) -> int:
    from .store import SchemaVersionError

    try:
        return int(handler(args) or 0)
    except (ValueError, OverflowError) as exc:
        return _input_error(args, _command_label(args), exc)
    except (sqlite3.Error, SchemaVersionError, OSError) as exc:
        return _storage_error(args, _command_label(args), exc)


def _wrap_cli_handler(handler: Any) -> Any:
    def run(args: argparse.Namespace) -> int:
        return _run_cli_handler(handler, args)

    run._local_memory_handler = handler  # type: ignore[attr-defined]
    return run


def local_memory_command(args: argparse.Namespace) -> int:
    handler = getattr(args, "func", None)
    if handler is None or handler is local_memory_command:
        print(
            "Usage: hermes local-memory "
            "<setup|improve|trace|preview|quality|pending|approve|reject|resolve|"
            "promote|profile|import-builtin|consolidate|dream|link|unlink|links|record-outcome|add|"
            "search|reindex|keywords|list|stats|restore|"
            "pin|unpin|inspect|forget|health|doctor|backup|status|"
            "lifecycle|session|scopes|promote-scope|export|import|feedback|tui>"
        )
        return 2
    return _run_cli_handler(handler, args)
