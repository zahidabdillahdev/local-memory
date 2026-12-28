"""Shared configuration loading, coercion, and path resolution.

All entrypoints (provider, CLI, TUI, doctor) must use this module so a
``local_memory.json`` behaves identically regardless of how it is read.
"""

from __future__ import annotations

import json
import logging
import math
import os
import tempfile
from pathlib import Path
from typing import Any

try:
    from .scoping import DEFAULT_GLOBAL_CATEGORIES, DEFAULT_PROJECT_CATEGORIES
except ImportError:  # direct import from the plugin directory
    from core.scoping import DEFAULT_GLOBAL_CATEGORIES, DEFAULT_PROJECT_CATEGORIES

logger = logging.getLogger(__name__)

CONFIG_FILENAME = "local_memory.json"
QWEN3_MODEL = "Qwen/Qwen3-Embedding-0.6B"
QWEN3_DIMENSIONS = 1024

try:  # Re-export the registry for callers that discover models via config.
    from .embeddings import (
        LOCAL_EMBEDDING_PROFILES,
        LocalEmbeddingProfile,
        resolve_local_embedding_profile,
    )
except ImportError:  # direct import from the plugin directory
    from core.embeddings import (
        LOCAL_EMBEDDING_PROFILES,
        LocalEmbeddingProfile,
        resolve_local_embedding_profile,
    )


def embedding_setup_values(
    mode: str,
    *,
    preset: str = "",
    model: str = "",
    base_url: str = "",
    api_key_env: str = "",
    dimensions: int | None = None,
    dtype: str = "",
    max_seq_length: int | None = None,
    trust_remote_code: bool = False,
) -> dict[str, Any]:
    """Return config updates for one of the three supported embedding modes.

    Preset defaults are applied here, but explicit CLI values always win.
    Secrets are never written: only the environment variable name is stored.
    """

    try:
        from .embeddings import (
            EMBEDDING_PRESETS,
            normalize_embedding_preset,
            normalize_embedding_provider,
            resolve_local_embedding_profile,
        )
    except ImportError:  # direct import from the plugin directory
        from core.embeddings import (
            EMBEDDING_PRESETS,
            normalize_embedding_preset,
            normalize_embedding_provider,
            resolve_local_embedding_profile,
        )

    normalized = str(mode or "").strip().lower()
    if normalized in {"none", "fts", "fts-only", "fts_only", "off", "disabled"}:
        return {
            "semantic_recall": False,
            "embedding_provider": "none",
            "embedding_preset": "",
        }

    if normalized in {"huggingface", "local", "local_hf", "qwen", "qwen3"}:
        resolved_model = model or QWEN3_MODEL
        profile = resolve_local_embedding_profile(resolved_model)
        resolved_dimensions = (
            int(dimensions)
            if dimensions is not None
            else int(profile.dimensions or 0)
        )
        updates: dict[str, Any] = {
            "semantic_recall": True,
            "embedding_provider": "huggingface",
            "embedding_preset": "",
            "embedding_model": resolved_model,
            "embedding_dimensions": resolved_dimensions,
            "embedding_base_url": "",
            "embedding_api_key_env": "",
            "embedding_trust_remote_code": bool(trust_remote_code),
        }
        if max_seq_length is not None:
            updates["embedding_max_seq_length"] = max(
                128, min(32768, int(max_seq_length))
            )
        elif profile.max_seq_length:
            updates["embedding_max_seq_length"] = int(profile.max_seq_length)
        if dtype:
            updates["embedding_dtype"] = str(dtype).strip().lower()
        return updates

    if normalized not in {
        "openai-compatible",
        "openai_compatible",
        "remote",
        "openai",
    }:
        raise ValueError(f"unknown embedding mode: {mode}")

    preset_name = normalize_embedding_preset(preset)
    spec = EMBEDDING_PRESETS.get(preset_name, {})
    provider = normalize_embedding_provider(
        "openai_compatible" if not preset_name else preset_name
    )
    resolved_base = base_url or str(spec.get("base_url") or "")
    resolved_env = api_key_env or str(spec.get("api_key_env") or "")
    resolved_model = model or str(spec.get("model") or "")
    if not resolved_base:
        raise ValueError(
            "openai-compatible mode needs --base-url or a --preset"
        )
    return {
        "semantic_recall": True,
        "embedding_provider": provider,
        "embedding_preset": preset_name,
        "embedding_model": resolved_model or "text-embedding-3-small",
        "embedding_base_url": resolved_base,
        "embedding_api_key_env": resolved_env,
        **({"embedding_dimensions": int(dimensions)} if dimensions is not None else {}),
    }


def normalize_preset_config(config: dict[str, Any]) -> dict[str, Any]:
    """Normalize preset/provider aliases without changing explicit values."""

    try:
        from .embeddings import (
            EMBEDDING_PRESETS,
            normalize_embedding_preset,
            normalize_embedding_provider,
        )
    except ImportError:  # direct import from the plugin directory
        from core.embeddings import (
            EMBEDDING_PRESETS,
            normalize_embedding_preset,
            normalize_embedding_provider,
        )

    updates: dict[str, Any] = {}
    raw_provider = str(config.get("embedding_provider") or "").strip().lower()
    preset = normalize_embedding_preset(config.get("embedding_preset"))
    if raw_provider in EMBEDDING_PRESETS and raw_provider not in {"custom"}:
        preset = preset or normalize_embedding_preset(raw_provider)
        updates["embedding_provider"] = "openai_compatible"
        updates["embedding_preset"] = preset
    if preset and (
        raw_provider in EMBEDDING_PRESETS
        or normalize_embedding_provider(raw_provider) == "openai_compatible"
    ):
        spec = EMBEDDING_PRESETS.get(preset, {})
        current_base = str(config.get("embedding_base_url") or "").strip()
        current_env = str(config.get("embedding_api_key_env") or "").strip()
        current_model = str(config.get("embedding_model") or "").strip()
        if not current_base or current_base == DEFAULT_CONFIG["embedding_base_url"]:
            updates["embedding_base_url"] = spec.get("base_url", "")
        if not current_env or current_env == DEFAULT_CONFIG["embedding_api_key_env"]:
            updates["embedding_api_key_env"] = spec.get("api_key_env", "")
        if (
            not current_model
            or current_model == DEFAULT_CONFIG["embedding_model"]
        ) and spec.get("model"):
            updates["embedding_model"] = spec["model"]
        updates.setdefault("embedding_preset", preset)
    elif raw_provider:
        normalized_provider = normalize_embedding_provider(raw_provider)
        if normalized_provider != raw_provider:
            updates["embedding_provider"] = normalized_provider
    return updates

DEFAULT_CONFIG: dict[str, Any] = {
    "db_path": "local_memory.db",
    "prefetch_limit": 5,
    "prefetch_char_limit": 6000,
    "prefetch_relative_floor": 0.6,
    "prefetch_expand_linked": True,
    "skip_builtin_mirrors": True,
    "skip_builtin_imports": True,
    "session_prefetch_limit": 5,
    "session_summary_prefetch_days": 30,
    "default_importance": 0.6,
    "min_trust": 0.3,
    "session_summary_llm": True,
    "auto_backfill": True,
    "auto_capture": True,
    "auto_capture_min_confidence": 0.75,
    "auto_backup": True,
    "backup_dir": "backups/local-memory",
    "multi_user": False,
    "peer_id": "local-user",
    "workspace_id": "hermes",
    "scope_id": "",
    # v1.14 automatic project scoping.  Legacy Global rows remain readable.
    "auto_scope": True,
    # v1.19 subagent/cron write isolation.  Reads always inherit Global plus
    # the parent project; writes are confined to agent:<name>/task:<id>.
    "isolate_subagent_writes": True,
    "isolate_cron_writes": True,
    "global_categories": list(DEFAULT_GLOBAL_CATEGORIES),
    "project_categories": list(DEFAULT_PROJECT_CATEGORIES),
    # v1.14 conservative conflict detection / auto-supersede.
    "conflict_detection": True,
    "auto_supersede_threshold": 0.72,
    "conflict_review_threshold": 0.72,
    "conflict_duplicate_threshold": 0.94,
    "conflict_review_mode": "pending",
    "conflict_candidate_vector": 0.55,
    "conflict_candidate_lexical": 0.30,
    "conflict_candidate_entity": 0.50,
    # Cross-provenance conflicts never overwrite an authoritative fact unless
    # the operator opts back into plain supersede.
    "reconciliation_cross_source_policy": "uncertainty",
    "reconcile_confidence_floor": 0.7,
    "backup_interval_hours": 24,
    "backup_keep": 7,
    "purge_on_session_delete": False,
    "event_retention_days": 0,
    "max_events": 0,
    # Phase 1: optional semantic recall.  Off by default so an existing
    # install keeps the exact same behaviour until an embedder is configured.
    "semantic_recall": False,
    "expose_operator_tools": False,
    # v1.10 adaptive retrieval and tiered context packing.
    "turn_retrieval_enabled": True,
    "turn_fusion_mode": "adaptive_blend",
    "turn_fusion_alpha_strong": 0.25,
    "turn_fusion_alpha_weak": 0.75,
    "turn_strong_summary_threshold": 0.60,
    "advice_fusion_alpha": 0.0,
    "global_coverage_gate": 0.72,
    "global_coverage_drop": True,
    "global_answer_type_gate": True,
    "global_answer_type_max_coverage": 1.0,
    "global_answer_type_drop": False,
    "global_gate_skip_advice": True,
    "global_coverage_drop_top_score": 0.70,
    "global_coverage_borderline_floor": 0.65,
    "global_coverage_borderline_top_score": 0.75,
    "session_summary_chars": 300,
    "session_card_chars": 250,
    "evidence_reserve_chars": 900,
    "temporal_arm_weight": 0.0,
    "temporal_arm_limit": 10,
    "temporal_bucket_count": 8,
    "temporal_reference": "",
    "entity_graph_weight": 0.0,
    "entity_graph_hops": 2,
    "entity_graph_seed_limit": 5,
    "entity_graph_limit": 10,
    "multilingual_fallback": False,
    "multilingual_min_vector": 0.36,
    "multilingual_min_match": 0.37,
    "multilingual_high_vector": 0.40,
    "multilingual_high_vector_match": 0.30,
    "multilingual_lexical_floor": 0.40,
    "multilingual_lexical_min_vector": 0.30,
    "multilingual_candidate_match": 0.20,
    "multilingual_candidate_vector": 0.05,
    "embedding_provider": "none",
    "embedding_preset": "",
    "embedding_model": "text-embedding-3-small",
    "embedding_dimensions": 0,
    "embedding_base_url": "https://api.openai.com/v1",
    "embedding_api_key_env": "OPENAI_API_KEY",
    "embedding_timeout": 20,
    "embedding_prefetch_timeout": 5.0,
    "embedding_batch_size": 32,
    "embedding_concurrency": 4,
    "embedding_query_instruction": "",
    "embedding_corpus_instruction": "",
    "embedding_instruction_target_modality": "text",
    "embedding_query_prefix": "",
    "embedding_device": "mps",
    "embedding_dtype": "auto",
    "embedding_max_seq_length": 1024,
    "embedding_local_files_only": True,
    "embedding_query_prompt": "",
    "embedding_local_batch_size": 8,
    "embedding_attn_implementation": "sdpa",
    "embedding_trust_remote_code": False,
    "embedding_warmup": True,
    "embedding_failure_threshold": 3,
    "embedding_cooldown_seconds": 300,
    # Phase 2A: LLM extraction.  Off by default; enable per profile.
    "llm_extraction": False,
    "llm_extraction_min_confidence": 0.65,
    "llm_extraction_max_observations": 8,
    "extraction_min_user_chars": 15,
    "llm_auto_accept": True,
    "llm_auto_accept_min_confidence": 0.85,
    "llm_duplicate_similarity": 0.8,
    "mem0_resolution_enabled": True,
    "job_poll_interval": 1.0,
    "job_idle_max_interval": 15.0,
    "job_lease_seconds": 300,
    "job_stale_after_seconds": 900,
    "job_heartbeat_seconds": 30,
    "shutdown_wait_seconds": 30,
    # Phase 2B: deterministic Dream-lite.
    "consolidation_enabled": True,
    "consolidation_interval_hours": 24,
    "consolidation_trigger_pending_observations": 50,
    # v1.18 Zettelkasten links and offline dreaming.
    "zettelkasten_expand": True,
    "zettelkasten_max_neighbors": 2,
    "zettelkasten_min_weight": 0.55,
    "zettelkasten_max_degree": 8,
    # v1.3.0 proactive fact evolution: deterministic, background-only.
    "proactive_evolution_enabled": True,
    "proactive_evolution_max_links": 3,
    "proactive_evolution_min_similarity": 0.68,
    "proactive_evolution_lexical_min_similarity": 0.40,
    "proactive_evolution_refresh_summary": True,
    # v1.6 memory lifecycle: context TTL and opt-in importance decay.
    "context_ttl_days": 7,
    "lifecycle_expire_enabled": True,
    "lifecycle_expire_interval_hours": 1,
    "lifecycle_decay_enabled": False,
    "lifecycle_decay_interval_hours": 24,
    "lifecycle_decay_floor": 0.01,
    "lifecycle_decay_skip_recalled_days": 30,
    "lifecycle_decay_context": 0.95,
    "lifecycle_decay_knowledge": 0.995,
    "lifecycle_decay_identity": 1.0,
    "lifecycle_importance_context": 0.5,
    "lifecycle_importance_knowledge": 0.8,
    "lifecycle_importance_identity": 1.0,
    # v1.3.0 bounded associative recall over fact_links.
    "associative_recall_enabled": True,
    "associative_hops": 2,
    "associative_weight": 0.12,
    "associative_hop_decay": 0.5,
    "associative_cross_session_bonus": 0.15,
    "associative_max_seeds": 5,
    "associative_max_edges": 200,
    "dream_enabled": True,
    "dream_interval_hours": 24,
    "dream_trigger_pending_facts": 25,
    "dream_max_facts_per_run": 200,
    "dream_candidate_limit": 200,
    "consolidation_merge_similarity": 0.84,
    "consolidation_contradiction_similarity": 0.72,
    "consolidation_contradiction_min_token_overlap": 0.5,
    "consolidation_decay_enabled": False,
    "consolidation_decay_days": 120,
    "consolidation_decay_min_importance": 0.35,
    "representation_enabled": True,
    "representation_llm_enabled": False,
    "representation_llm_timeout": 240,
    "representation_keep": 10,
    "representation_max_facts": 12,
    "representation_inject": True,
    "representation_char_limit": 1400,
    "relevance_user_pref_vector": 0.45,
    "relevance_min_match_score": 0.45,
    "relevance_min_vector": 0.30,
    "search_min_match_score": 0.20,
    "profile_min_match_score": 0.20,
    "recall_metrics_max_rows": 500,
    "query_rewrite_on_empty": False,
    "hybrid_vector_weight": 0.45,
    "hybrid_bm25_weight": 0.30,
    "hybrid_importance_weight": 0.10,
    "hybrid_recency_weight": 0.10,
    "hybrid_trust_weight": 0.05,
    "tui_theme": "local-memory",
    "tui_splash": True,
}


def _config_path(hermes_home: str | Path) -> Path:
    return Path(hermes_home).expanduser() / CONFIG_FILENAME


def load_config_file(path: str | Path) -> dict[str, Any]:
    """Load one explicit config file with the shared defaults and coercion."""

    config = dict(DEFAULT_CONFIG)
    config_file = Path(path).expanduser()
    try:
        raw = json.loads(config_file.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return _coerce_config(config)
    except (OSError, ValueError) as exc:
        logger.warning("local-memory: cannot read %s: %s", config_file, exc)
        return _coerce_config(config)
    if isinstance(raw, dict):
        for key in DEFAULT_CONFIG:
            if key in raw and raw[key] is not None:
                config[key] = raw[key]
    return _coerce_config(config)


def _load_config(hermes_home: str | Path) -> dict[str, Any]:
    return load_config_file(_config_path(hermes_home))


def _coerce_bool(value: Any, default: bool) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return value != 0
    if value is None:
        return default
    text = str(value).strip().lower()
    if text in {"1", "true", "yes", "on"}:
        return True
    if text in {"0", "false", "no", "off"}:
        return False
    return default


def _coerce_string_list(value: Any, default: tuple[str, ...]) -> list[str]:
    if isinstance(value, str):
        items = [part.strip() for part in value.split(",")]
    elif isinstance(value, (list, tuple, set, frozenset)):
        items = [str(part).strip() for part in value if part is not None]
    else:
        items = []
    cleaned = [item.lower() for item in items if item]
    return list(dict.fromkeys(cleaned)) or list(default)


def _coerce_config(config: dict[str, Any]) -> dict[str, Any]:
    result = dict(DEFAULT_CONFIG)
    # JSON can represent non-finite floats (for example 1e999 -> inf).
    # Drop them before integer/float coercion so they fall back to defaults
    # instead of raising OverflowError or producing surprising bounds.
    def _numeric_default(key: str) -> bool:
        default = DEFAULT_CONFIG.get(key)
        return isinstance(default, (int, float)) and not isinstance(default, bool)

    def _nonfinite(key: str, value: Any) -> bool:
        if isinstance(value, float):
            return not math.isfinite(value)
        if _numeric_default(key) and isinstance(value, str):
            try:
                return not math.isfinite(float(value.strip()))
            except ValueError:
                return False
        return False

    config = {
        key: value
        for key, value in config.items()
        if not _nonfinite(key, value)
    }
    db_path = str(config.get("db_path") or DEFAULT_CONFIG["db_path"]).strip()
    result["db_path"] = db_path or DEFAULT_CONFIG["db_path"]
    try:
        result["prefetch_limit"] = max(
            1, min(20, int(float(config.get("prefetch_limit", 5)))))
    except (TypeError, ValueError, OverflowError):
        result["prefetch_limit"] = 5
    try:
        result["prefetch_char_limit"] = max(
            1000, min(20000, int(float(config.get("prefetch_char_limit", 6000)))))
    except (TypeError, ValueError, OverflowError):
        result["prefetch_char_limit"] = 6000
    try:
        result["prefetch_relative_floor"] = max(
            0.0, min(1.0, float(config.get("prefetch_relative_floor", 0.6)))
        )
    except (TypeError, ValueError, OverflowError):
        result["prefetch_relative_floor"] = 0.6
    result["prefetch_expand_linked"] = _coerce_bool(
        config.get("prefetch_expand_linked"), True
    )
    result["skip_builtin_mirrors"] = _coerce_bool(
        config.get("skip_builtin_mirrors"), True
    )
    result["skip_builtin_imports"] = _coerce_bool(
        config.get("skip_builtin_imports"), True
    )
    try:
        result["session_prefetch_limit"] = max(
            0, min(10, int(float(config.get("session_prefetch_limit", 5)))))
    except (TypeError, ValueError, OverflowError):
        result["session_prefetch_limit"] = 5
    try:
        result["default_importance"] = max(
            0.0, min(1.0, float(config.get("default_importance", 0.6))))
    except (TypeError, ValueError, OverflowError):
        result["default_importance"] = 0.6
    try:
        result["min_trust"] = max(
            0.0, min(1.0, float(config.get("min_trust", 0.3))))
    except (TypeError, ValueError, OverflowError):
        result["min_trust"] = 0.3
    result["session_summary_llm"] = _coerce_bool(
        config.get("session_summary_llm"), True
    )
    result["auto_backfill"] = _coerce_bool(config.get("auto_backfill"), True)
    result["auto_capture"] = _coerce_bool(config.get("auto_capture"), True)
    try:
        result["auto_capture_min_confidence"] = max(
            0.5,
            min(1.0, float(config.get("auto_capture_min_confidence", 0.75))),
        )
    except (TypeError, ValueError, OverflowError):
        result["auto_capture_min_confidence"] = 0.75
    result["auto_backup"] = _coerce_bool(config.get("auto_backup"), True)
    result["multi_user"] = _coerce_bool(config.get("multi_user"), False)
    result["peer_id"] = str(config.get("peer_id") or "local-user").strip() or "local-user"
    result["workspace_id"] = str(config.get("workspace_id") or "hermes").strip() or "hermes"
    result["scope_id"] = str(config.get("scope_id") or "").strip()
    result["auto_scope"] = _coerce_bool(config.get("auto_scope"), True)
    result["isolate_subagent_writes"] = _coerce_bool(
        config.get("isolate_subagent_writes"), True
    )
    result["isolate_cron_writes"] = _coerce_bool(
        config.get("isolate_cron_writes"), True
    )
    result["global_categories"] = _coerce_string_list(
        config.get("global_categories"), DEFAULT_GLOBAL_CATEGORIES
    )
    result["project_categories"] = _coerce_string_list(
        config.get("project_categories"), DEFAULT_PROJECT_CATEGORIES
    )
    result["conflict_detection"] = _coerce_bool(
        config.get("conflict_detection"), True
    )
    review_mode = str(
        config.get("conflict_review_mode", "pending") or "pending"
    ).strip().lower()
    result["conflict_review_mode"] = (
        review_mode if review_mode in {"pending", "coexist"} else "pending"
    )
    for key, default in (
        ("auto_supersede_threshold", 0.72),
        ("conflict_review_threshold", 0.72),
        ("conflict_duplicate_threshold", 0.94),
        ("conflict_candidate_vector", 0.55),
        ("conflict_candidate_lexical", 0.30),
        ("conflict_candidate_entity", 0.50),
        ("reconcile_confidence_floor", 0.7),
    ):
        try:
            result[key] = max(0.0, min(1.0, float(config.get(key, default))))
        except (TypeError, ValueError, OverflowError):
            result[key] = default
    cross_source_policy = str(
        config.get("reconciliation_cross_source_policy", "uncertainty")
        or "uncertainty"
    ).strip().lower()
    result["reconciliation_cross_source_policy"] = (
        cross_source_policy
        if cross_source_policy in {"uncertainty", "supersede"}
        else "uncertainty"
    )
    backup_dir = str(
        config.get("backup_dir") or DEFAULT_CONFIG["backup_dir"]
    ).strip()
    result["backup_dir"] = backup_dir or DEFAULT_CONFIG["backup_dir"]
    try:
        result["backup_interval_hours"] = max(
            0, min(168, int(float(config.get("backup_interval_hours", 24))))
        )
    except (TypeError, ValueError, OverflowError):
        result["backup_interval_hours"] = 24
    try:
        result["backup_keep"] = max(
            1, min(30, int(float(config.get("backup_keep", 7))))
        )
    except (TypeError, ValueError, OverflowError):
        result["backup_keep"] = 7
    result["purge_on_session_delete"] = _coerce_bool(
        config.get("purge_on_session_delete"), False
    )
    try:
        result["event_retention_days"] = max(
            0, min(3650, int(float(config.get("event_retention_days", 0))))
        )
    except (TypeError, ValueError, OverflowError):
        result["event_retention_days"] = 0
    try:
        result["max_events"] = max(
            0, min(1_000_000, int(float(config.get("max_events", 0))))
        )
    except (TypeError, ValueError, OverflowError):
        result["max_events"] = 0
    result["semantic_recall"] = _coerce_bool(
        config.get("semantic_recall"), False
    )
    result["expose_operator_tools"] = _coerce_bool(
        config.get("expose_operator_tools"), False
    )
    result["turn_retrieval_enabled"] = _coerce_bool(
        config.get("turn_retrieval_enabled"), True
    )
    fusion_mode = str(config.get("turn_fusion_mode", "adaptive_blend") or "adaptive_blend").strip().lower()
    result["turn_fusion_mode"] = (
        fusion_mode
        if fusion_mode in {"max", "adaptive_blend", "summary_only"}
        else "adaptive_blend"
    )
    for key, default, low, high in (
        ("turn_fusion_alpha_strong", 0.25, 0.0, 1.0),
        ("turn_fusion_alpha_weak", 0.75, 0.0, 1.0),
        ("turn_strong_summary_threshold", 0.60, 0.0, 1.0),
        ("advice_fusion_alpha", 0.0, -1.0, 1.0),
        ("global_coverage_gate", 0.72, 0.0, 1.0),
        ("global_answer_type_max_coverage", 1.0, 0.0, 1.0),
        ("global_coverage_drop_top_score", 0.70, 0.0, 1.0),
        ("global_coverage_borderline_floor", 0.65, 0.0, 1.0),
        ("global_coverage_borderline_top_score", 0.75, 0.0, 1.0),
        ("temporal_arm_weight", 0.0, 0.0, 1.0),
        ("entity_graph_weight", 0.0, 0.0, 1.0),
        ("multilingual_min_vector", 0.36, 0.0, 1.0),
        ("multilingual_min_match", 0.37, 0.0, 1.0),
        ("multilingual_high_vector", 0.40, 0.0, 1.0),
        ("multilingual_high_vector_match", 0.30, 0.0, 1.0),
        ("multilingual_lexical_floor", 0.40, 0.0, 1.0),
        ("multilingual_lexical_min_vector", 0.30, 0.0, 1.0),
        ("multilingual_candidate_match", 0.20, 0.0, 1.0),
        ("multilingual_candidate_vector", 0.05, 0.0, 1.0),
    ):
        try:
            result[key] = max(low, min(high, float(config.get(key, default))))
        except (TypeError, ValueError, OverflowError):
            result[key] = default
    result["global_coverage_drop"] = _coerce_bool(
        config.get("global_coverage_drop"), True
    )
    result["global_answer_type_gate"] = _coerce_bool(
        config.get("global_answer_type_gate"), True
    )
    result["global_answer_type_drop"] = _coerce_bool(
        config.get("global_answer_type_drop"), False
    )
    result["global_gate_skip_advice"] = _coerce_bool(
        config.get("global_gate_skip_advice"), True
    )
    result["multilingual_fallback"] = _coerce_bool(
        config.get("multilingual_fallback"), False
    )
    for key, default, low, high in (
        ("session_summary_prefetch_days", 30, 0, 3650),
        ("session_summary_chars", 300, 80, 1000),
        ("session_card_chars", 250, 80, 1000),
        ("evidence_reserve_chars", 900, 0, 2000),
        ("temporal_arm_limit", 10, 1, 50),
        ("temporal_bucket_count", 8, 1, 32),
        ("entity_graph_hops", 2, 1, 4),
        ("entity_graph_seed_limit", 5, 1, 20),
        ("entity_graph_limit", 10, 1, 50),
    ):
        try:
            result[key] = max(
                low, min(high, int(float(config.get(key, default))))
            )
        except (TypeError, ValueError, OverflowError):
            result[key] = default
    result["embedding_provider"] = str(
        config.get("embedding_provider") or "none"
    ).strip().lower()
    result["embedding_preset"] = str(
        config.get("embedding_preset") or ""
    ).strip().lower()
    result["embedding_model"] = str(
        config.get("embedding_model") or DEFAULT_CONFIG["embedding_model"]
    ).strip()
    result["embedding_base_url"] = str(
        config.get("embedding_base_url") or DEFAULT_CONFIG["embedding_base_url"]
    ).strip()
    result["embedding_api_key_env"] = str(
        config.get("embedding_api_key_env")
        or DEFAULT_CONFIG["embedding_api_key_env"]
    ).strip()
    try:
        result["embedding_dimensions"] = max(
            0, min(8192, int(float(config.get("embedding_dimensions", 0))))
        )
    except (TypeError, ValueError, OverflowError):
        result["embedding_dimensions"] = 0
    try:
        result["embedding_timeout"] = max(
            1.0, min(120.0, float(config.get("embedding_timeout", 20.0)))
        )
    except (TypeError, ValueError, OverflowError):
        result["embedding_timeout"] = 20.0
    try:
        result["embedding_batch_size"] = max(
            1, min(128, int(float(config.get("embedding_batch_size", 32))))
        )
    except (TypeError, ValueError, OverflowError):
        result["embedding_batch_size"] = 32
    try:
        result["embedding_concurrency"] = max(
            1, min(8, int(float(config.get("embedding_concurrency", 4))))
        )
    except (TypeError, ValueError, OverflowError):
        result["embedding_concurrency"] = 4
    try:
        result["embedding_prefetch_timeout"] = max(
            0.2,
            min(
                30.0,
                float(config.get("embedding_prefetch_timeout", 5.0)),
            ),
        )
    except (TypeError, ValueError, OverflowError):
        result["embedding_prefetch_timeout"] = 5.0
    result["embedding_query_instruction"] = str(
        config.get("embedding_query_instruction") or ""
    ).strip()
    result["embedding_corpus_instruction"] = str(
        config.get("embedding_corpus_instruction") or ""
    ).strip()
    result["embedding_instruction_target_modality"] = (
        str(config.get("embedding_instruction_target_modality") or "text").strip()
        or "text"
    )
    result["embedding_query_prefix"] = str(
        config.get("embedding_query_prefix") or ""
    )
    result["embedding_device"] = (
        str(config.get("embedding_device") or "mps").strip().lower() or "mps"
    )
    result["embedding_dtype"] = (
        str(config.get("embedding_dtype") or "auto").strip().lower() or "auto"
    )
    try:
        result["embedding_max_seq_length"] = max(
            128,
            min(
                32768,
                int(float(config.get("embedding_max_seq_length", 1024))),
            ),
        )
    except (TypeError, ValueError, OverflowError):
        result["embedding_max_seq_length"] = 1024
    result["embedding_local_files_only"] = _coerce_bool(
        config.get("embedding_local_files_only"), True
    )
    result["embedding_query_prompt"] = str(
        config.get("embedding_query_prompt") or ""
    ).strip()
    try:
        result["embedding_local_batch_size"] = max(
            1,
            min(64, int(float(config.get("embedding_local_batch_size", 8)))),
        )
    except (TypeError, ValueError, OverflowError):
        result["embedding_local_batch_size"] = 8
    result["embedding_attn_implementation"] = (
        str(config.get("embedding_attn_implementation") or "sdpa").strip()
        or "sdpa"
    )
    result["embedding_trust_remote_code"] = _coerce_bool(
        config.get("embedding_trust_remote_code"), False
    )
    result["embedding_warmup"] = _coerce_bool(
        config.get("embedding_warmup"), True
    )
    try:
        result["embedding_failure_threshold"] = max(
            1, min(20, int(float(config.get("embedding_failure_threshold", 3))))
        )
    except (TypeError, ValueError, OverflowError):
        result["embedding_failure_threshold"] = 3
    try:
        result["embedding_cooldown_seconds"] = max(
            5,
            min(
                3600,
                int(float(config.get("embedding_cooldown_seconds", 300))),
            ),
        )
    except (TypeError, ValueError, OverflowError):
        result["embedding_cooldown_seconds"] = 300
    result["llm_extraction"] = _coerce_bool(
        config.get("llm_extraction"), False
    )
    try:
        result["llm_extraction_min_confidence"] = max(
            0.0,
            min(1.0, float(config.get("llm_extraction_min_confidence", 0.65))),
        )
    except (TypeError, ValueError, OverflowError):
        result["llm_extraction_min_confidence"] = 0.65
    try:
        result["llm_extraction_max_observations"] = max(
            1, min(20, int(float(config.get("llm_extraction_max_observations", 8))))
        )
    except (TypeError, ValueError, OverflowError):
        result["llm_extraction_max_observations"] = 8
    try:
        result["extraction_min_user_chars"] = max(
            1, min(200, int(float(config.get("extraction_min_user_chars", 15))))
        )
    except (TypeError, ValueError, OverflowError):
        result["extraction_min_user_chars"] = 15
    result["llm_auto_accept"] = _coerce_bool(
        config.get("llm_auto_accept"), True
    )
    try:
        result["llm_auto_accept_min_confidence"] = max(
            0.0,
            min(1.0, float(config.get("llm_auto_accept_min_confidence", 0.85))),
        )
    except (TypeError, ValueError, OverflowError):
        result["llm_auto_accept_min_confidence"] = 0.85
    try:
        result["llm_duplicate_similarity"] = max(
            0.5, min(1.0, float(config.get("llm_duplicate_similarity", 0.8)))
        )
    except (TypeError, ValueError, OverflowError):
        result["llm_duplicate_similarity"] = 0.8
    result["mem0_resolution_enabled"] = _coerce_bool(
        config.get("mem0_resolution_enabled"), True
    )
    try:
        result["job_poll_interval"] = max(
            0.05, min(30.0, float(config.get("job_poll_interval", 1.0)))
        )
    except (TypeError, ValueError, OverflowError):
        result["job_poll_interval"] = 1.0
    try:
        result["job_idle_max_interval"] = max(
            result["job_poll_interval"],
            min(300.0, float(config.get("job_idle_max_interval", 15.0))),
        )
    except (TypeError, ValueError, OverflowError):
        result["job_idle_max_interval"] = max(15.0, result["job_poll_interval"])
    for key, default, low, high in (
        ("job_lease_seconds", 300, 10, 3600),
        ("job_stale_after_seconds", 900, 30, 86400),
        ("job_heartbeat_seconds", 30, 1, 600),
        ("shutdown_wait_seconds", 30, 5, 120),
    ):
        try:
            result[key] = max(
                low, min(high, int(float(config.get(key, default))))
            )
        except (TypeError, ValueError, OverflowError):
            result[key] = default
    # A heartbeat longer than the lease lets another process reclaim a
    # still-running job.  Keep at least three renewals inside every lease.
    result["job_heartbeat_seconds"] = max(
        1,
        min(
            result["job_heartbeat_seconds"],
            max(1, int(result["job_lease_seconds"]) // 3),
        ),
    )
    result["consolidation_enabled"] = _coerce_bool(
        config.get("consolidation_enabled"), True
    )
    try:
        result["consolidation_interval_hours"] = max(
            1.0, min(720.0, float(config.get("consolidation_interval_hours", 24)))
        )
    except (TypeError, ValueError, OverflowError):
        result["consolidation_interval_hours"] = 24.0
    try:
        result["consolidation_trigger_pending_observations"] = max(
            0,
            min(
                10000,
                int(
                    float(
                        config.get(
                            "consolidation_trigger_pending_observations", 50
                        )
                    )
                ),
            ),
        )
    except (TypeError, ValueError, OverflowError):
        result["consolidation_trigger_pending_observations"] = 50
    for key, default in (
        ("consolidation_merge_similarity", 0.84),
        ("consolidation_contradiction_similarity", 0.72),
        ("consolidation_contradiction_min_token_overlap", 0.5),
        ("consolidation_decay_min_importance", 0.35),
    ):
        try:
            result[key] = max(0.0, min(1.0, float(config.get(key, default))))
        except (TypeError, ValueError, OverflowError):
            result[key] = default
    result["consolidation_decay_enabled"] = _coerce_bool(
        config.get("consolidation_decay_enabled"), False
    )
    try:
        result["consolidation_decay_days"] = max(
            7, min(3650, int(float(config.get("consolidation_decay_days", 120))))
        )
    except (TypeError, ValueError, OverflowError):
        result["consolidation_decay_days"] = 120
    result["zettelkasten_expand"] = _coerce_bool(
        config.get("zettelkasten_expand"), True
    )
    try:
        result["zettelkasten_max_neighbors"] = max(
            0,
            min(6, int(float(config.get("zettelkasten_max_neighbors", 2)))),
        )
    except (TypeError, ValueError, OverflowError):
        result["zettelkasten_max_neighbors"] = 2
    try:
        result["zettelkasten_min_weight"] = max(
            0.0, min(1.0, float(config.get("zettelkasten_min_weight", 0.55)))
        )
    except (TypeError, ValueError, OverflowError):
        result["zettelkasten_min_weight"] = 0.55
    try:
        result["zettelkasten_max_degree"] = max(
            1, min(64, int(float(config.get("zettelkasten_max_degree", 8))))
        )
    except (TypeError, ValueError, OverflowError):
        result["zettelkasten_max_degree"] = 8
    result["proactive_evolution_enabled"] = _coerce_bool(
        config.get("proactive_evolution_enabled"), True
    )
    result["proactive_evolution_refresh_summary"] = _coerce_bool(
        config.get("proactive_evolution_refresh_summary"), True
    )
    for key, default, low, high in (
        ("proactive_evolution_min_similarity", 0.68, 0.0, 1.0),
        ("proactive_evolution_lexical_min_similarity", 0.40, 0.0, 1.0),
        ("associative_weight", 0.12, 0.0, 1.0),
        ("associative_hop_decay", 0.5, 0.0, 1.0),
        ("associative_cross_session_bonus", 0.15, 0.0, 1.0),
    ):
        try:
            result[key] = max(low, min(high, float(config.get(key, default))))
        except (TypeError, ValueError, OverflowError):
            result[key] = default
    for key, default, low, high in (
        ("proactive_evolution_max_links", 3, 0, 10),
        ("associative_hops", 2, 1, 2),
        ("associative_max_seeds", 5, 1, 10),
        ("associative_max_edges", 200, 10, 1000),
    ):
        try:
            result[key] = max(
                low, min(high, int(float(config.get(key, default))))
            )
        except (TypeError, ValueError, OverflowError):
            result[key] = default
    result["associative_recall_enabled"] = _coerce_bool(
        config.get("associative_recall_enabled"), True
    )
    result["lifecycle_expire_enabled"] = _coerce_bool(
        config.get("lifecycle_expire_enabled"), True
    )
    result["lifecycle_decay_enabled"] = _coerce_bool(
        config.get("lifecycle_decay_enabled"), False
    )
    for key, default, low, high in (
        ("lifecycle_decay_floor", 0.01, 0.0, 1.0),
        ("lifecycle_decay_context", 0.95, 0.0, 1.0),
        ("lifecycle_decay_knowledge", 0.995, 0.0, 1.0),
        ("lifecycle_decay_identity", 1.0, 0.0, 1.0),
        ("lifecycle_importance_context", 0.5, 0.0, 1.0),
        ("lifecycle_importance_knowledge", 0.8, 0.0, 1.0),
        ("lifecycle_importance_identity", 1.0, 0.0, 1.0),
    ):
        try:
            result[key] = max(low, min(high, float(config.get(key, default))))
        except (TypeError, ValueError, OverflowError):
            result[key] = default
    for key, default, low, high in (
        ("context_ttl_days", 7, 0, 3650),
        ("lifecycle_expire_interval_hours", 1, 1, 720),
        ("lifecycle_decay_interval_hours", 24, 1, 720),
        ("lifecycle_decay_skip_recalled_days", 30, 0, 3650),
    ):
        try:
            result[key] = max(
                low, min(high, int(float(config.get(key, default))))
            )
        except (TypeError, ValueError, OverflowError):
            result[key] = default
    result["dream_enabled"] = _coerce_bool(
        config.get("dream_enabled"), True
    )
    try:
        result["dream_interval_hours"] = max(
            1.0, min(720.0, float(config.get("dream_interval_hours", 24)))
        )
    except (TypeError, ValueError, OverflowError):
        result["dream_interval_hours"] = 24.0
    try:
        result["dream_max_facts_per_run"] = max(
            10, min(1000, int(float(config.get("dream_max_facts_per_run", 200))))
        )
    except (TypeError, ValueError, OverflowError):
        result["dream_max_facts_per_run"] = 200
    try:
        result["dream_candidate_limit"] = max(
            0, min(5000, int(float(config.get("dream_candidate_limit", 200))))
        )
    except (TypeError, ValueError, OverflowError):
        result["dream_candidate_limit"] = 200
    try:
        result["dream_trigger_pending_facts"] = max(
            0,
            min(
                10000,
                int(float(config.get("dream_trigger_pending_facts", 25))),
            ),
        )
    except (TypeError, ValueError, OverflowError):
        result["dream_trigger_pending_facts"] = 25
    result["representation_enabled"] = _coerce_bool(
        config.get("representation_enabled"), True
    )
    try:
        result["representation_max_facts"] = max(
            1, min(50, int(float(config.get("representation_max_facts", 12))))
        )
    except (TypeError, ValueError, OverflowError):
        result["representation_max_facts"] = 12
    result["representation_llm_enabled"] = _coerce_bool(
        config.get("representation_llm_enabled"), False
    )
    try:
        result["representation_llm_timeout"] = max(
            1, min(600, int(float(config.get("representation_llm_timeout", 240))))
        )
    except (TypeError, ValueError, OverflowError):
        result["representation_llm_timeout"] = 240
    try:
        result["representation_keep"] = max(
            1, min(100, int(float(config.get("representation_keep", 10))))
        )
    except (TypeError, ValueError, OverflowError):
        result["representation_keep"] = 10
    result["representation_inject"] = _coerce_bool(
        config.get("representation_inject"), True
    )
    try:
        result["representation_char_limit"] = max(
            200, min(5000, int(float(config.get("representation_char_limit", 1400))))
        )
    except (TypeError, ValueError, OverflowError):
        result["representation_char_limit"] = 1400
    try:
        result["relevance_user_pref_vector"] = max(
            0.0, min(1.0, float(config.get("relevance_user_pref_vector", 0.45)))
        )
    except (TypeError, ValueError, OverflowError):
        result["relevance_user_pref_vector"] = 0.45
    try:
        result["relevance_min_match_score"] = max(
            0.0, min(1.0, float(config.get("relevance_min_match_score", 0.45)))
        )
    except (TypeError, ValueError, OverflowError):
        result["relevance_min_match_score"] = 0.45
    try:
        result["relevance_min_vector"] = max(
            0.0, min(1.0, float(config.get("relevance_min_vector", 0.30)))
        )
    except (TypeError, ValueError, OverflowError):
        result["relevance_min_vector"] = 0.30
    try:
        result["search_min_match_score"] = max(
            0.0, min(1.0, float(config.get("search_min_match_score", 0.20)))
        )
    except (TypeError, ValueError, OverflowError):
        result["search_min_match_score"] = 0.20
    try:
        result["profile_min_match_score"] = max(
            0.0, min(1.0, float(config.get("profile_min_match_score", 0.20)))
        )
    except (TypeError, ValueError, OverflowError):
        result["profile_min_match_score"] = 0.20
    try:
        result["recall_metrics_max_rows"] = max(
            50, min(5000, int(float(config.get("recall_metrics_max_rows", 500))))
        )
    except (TypeError, ValueError, OverflowError):
        result["recall_metrics_max_rows"] = 500
    result["query_rewrite_on_empty"] = _coerce_bool(
        config.get("query_rewrite_on_empty"), False
    )
    result["temporal_reference"] = str(
        config.get("temporal_reference") or ""
    ).strip()
    for key, default in (
        ("hybrid_vector_weight", 0.45),
        ("hybrid_bm25_weight", 0.30),
        ("hybrid_importance_weight", 0.10),
        ("hybrid_recency_weight", 0.10),
        ("hybrid_trust_weight", 0.05),
    ):
        try:
            result[key] = max(
                0.0, min(1.0, float(config.get(key, default)))
            )
        except (TypeError, ValueError, OverflowError):
            result[key] = default
    result["tui_theme"] = str(config.get("tui_theme") or "local-memory").strip()
    if not result["tui_theme"]:
        result["tui_theme"] = "local-memory"
    result["tui_splash"] = _coerce_bool(config.get("tui_splash"), True)
    return result


def _resolve_db_path(hermes_home: str | Path, config: dict[str, Any]) -> Path:
    raw = str(config.get("db_path") or DEFAULT_CONFIG["db_path"])
    expanded = Path(os.path.expandvars(raw)).expanduser()
    if not expanded.is_absolute():
        expanded = Path(hermes_home).expanduser() / expanded
    return expanded



def resolve_hermes_home(explicit: str | Path | None = None) -> Path:
    """Resolve the active Hermes home consistently across entrypoints.

    An injected home always wins.  Otherwise this asks Hermes
    (``hermes_constants.get_hermes_home``), which honours the active profile and
    multiplexing overrides.  There is deliberately no bare ``HERMES_HOME`` or
    ``~/.hermes`` fallback: a standalone process must pass ``hermes_home``.
    """

    if explicit not in (None, ""):
        return Path(explicit).expanduser()
    try:
        from hermes_constants import get_hermes_home
    except ImportError as exc:
        raise RuntimeError(
            "Hermes home is unavailable in this standalone process; pass "
            "hermes_home explicitly or run through Hermes"
        ) from exc
    return Path(get_hermes_home()).expanduser()


def load_raw_config(hermes_home: str | Path | None = None) -> dict[str, Any]:
    """Return the raw JSON object for diagnostics that need unknown keys."""

    path = _config_path(resolve_hermes_home(hermes_home))
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return raw if isinstance(raw, dict) else {}


def save_user_config_keys(
    config_path: str | Path, updates: dict[str, Any]
) -> Path:
    """Merge selected keys into a user config file atomically.

    The existing JSON object is preserved.  Corrupt/non-object files raise
    ``ValueError`` rather than being overwritten, so the TUI can report a
    non-fatal save failure without destroying user settings.
    """

    path = Path(config_path).expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)
    existing: dict[str, Any] = {}
    if path.exists():
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise ValueError(f"cannot read config {path}: {exc}") from exc
        if not isinstance(raw, dict):
            raise ValueError(f"config {path} is not a JSON object")
        existing = dict(raw)
    existing.update(updates)
    fd, temporary = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent)
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(existing, handle, indent=2, ensure_ascii=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(temporary, 0o600)
        os.replace(temporary, path)
        os.chmod(path, 0o600)
    except Exception:
        try:
            os.unlink(temporary)
        except OSError:
            pass
        raise
    return path


__all__ = [
    "CONFIG_FILENAME",
    "DEFAULT_CONFIG",
    "LOCAL_EMBEDDING_PROFILES",
    "LocalEmbeddingProfile",
    "QWEN3_DIMENSIONS",
    "QWEN3_MODEL",
    "resolve_local_embedding_profile",
    "embedding_setup_values",
    "normalize_preset_config",
    "_coerce_bool",
    "_coerce_config",
    "_coerce_string_list",
    "_config_path",
    "_load_config",
    "_resolve_db_path",
    "load_config_file",
    "load_raw_config",
    "resolve_hermes_home",
    "save_user_config_keys",
]
