"""LocalMemoryProvider mixin: Config panel, setup, and backup path helpers."""

from __future__ import annotations

try:
    from .provider_common import (
        _ACTIVE_READY_MESSAGE,
        DEFAULT_CONFIG,
        DEFAULT_GLOBAL_CATEGORIES,
        DEFAULT_PROJECT_CATEGORIES,
        PROVIDER_NAME,
        Any,
        Path,
        _coerce_config,
        _config_path,
        _display_path,
        _load_config,
        _resolve_db_path,
        normalize_preset_config,
        resolve_backup_dir,
        resolve_hermes_home,
        save_user_config_keys,
    )
except ImportError:  # direct import from the plugin directory
    from core.provider_common import (
        _ACTIVE_READY_MESSAGE,
        DEFAULT_CONFIG,
        DEFAULT_GLOBAL_CATEGORIES,
        DEFAULT_PROJECT_CATEGORIES,
        PROVIDER_NAME,
        Any,
        Path,
        _coerce_config,
        _config_path,
        _display_path,
        _load_config,
        _resolve_db_path,
        normalize_preset_config,
        resolve_backup_dir,
        resolve_hermes_home,
        save_user_config_keys,
    )


class ProviderConfigMixin:
    """Config panel, setup, and backup path helpers."""


    def get_config_schema(self) -> list[dict[str, Any]]:
        schema: list[dict[str, Any]] = [
            {
                "key": "db_path",
                "description": (
                    "SQLite database path. Relative paths resolve under the active "
                    "Hermes profile home."
                ),
                "type": "text",
                "default": "local_memory.db",
            },
            {
                "key": "auto_scope",
                "description": (
                    "Resolve the active Git repository or folder into a portable "
                    "project scope. Global preferences stay available everywhere."
                ),
                "type": "boolean",
                "default": True,
            },
            {
                "key": "global_categories",
                "description": "Categories always written to the Global scope.",
                "type": "text",
                "default": ",".join(DEFAULT_GLOBAL_CATEGORIES),
            },
            {
                "key": "project_categories",
                "description": "Categories written to the active project scope.",
                "type": "text",
                "default": ",".join(DEFAULT_PROJECT_CATEGORIES),
            },
            {
                "key": "conflict_detection",
                "description": (
                    "Enable conservative duplicate/conflict detection on fact "
                    "capture and approval."
                ),
                "type": "boolean",
                "default": True,
            },
            {
                "key": "auto_supersede_threshold",
                "description": (
                    "Minimum similarity for a high-confidence automatic "
                    "supersede. Ambiguous cases go to Pending."
                ),
                "type": "number",
                "default": 0.72,
                "minimum": 0,
                "maximum": 1,
                "step": 0.01,
            },
            {
                "key": "conflict_review_threshold",
                "description": "Similarity above which conflicts need review.",
                "type": "number",
                "default": 0.72,
                "minimum": 0,
                "maximum": 1,
                "step": 0.01,
            },
            {
                "key": "conflict_review_mode",
                "description": "pending stages ambiguous conflicts; coexist stores them.",
                "type": "text",
                "default": "pending",
            },
            {
                "key": "prefetch_limit",
                "description": "Maximum facts injected per recall.",
                "type": "integer",
                "default": 5,
                "minimum": 1,
                "maximum": 20,
            },
            {
                "key": "prefetch_char_limit",
                "description": "Maximum characters injected by one recall block.",
                "type": "integer",
                "default": 6000,
                "minimum": 1000,
                "maximum": 20000,
            },
            {
                "key": "prefetch_relative_floor",
                "description": (
                    "Drop prefetched facts scoring below this fraction of the "
                    "best match; 0 disables."
                ),
                "type": "number",
                "default": 0.6,
                "minimum": 0,
                "maximum": 1,
                "step": 0.05,
            },
            {
                "key": "prefetch_expand_linked",
                "description": (
                    "Append linked neighbor facts during prefetch; disable to "
                    "skip one-hop expansion."
                ),
                "type": "boolean",
                "default": True,
            },
            {
                "key": "skip_builtin_imports",
                "description": (
                    "Skip imported MEMORY.md/USER.md facts in prefetch while "
                    "built-in memory is still injected separately. Set false "
                    "when built-in memory is disabled."
                ),
                "type": "boolean",
                "default": True,
            },
            {
                "key": "skip_builtin_mirrors",
                "description": (
                    "Skip facts mirrored from MEMORY.md/USER.md during prefetch, "
                    "because built-in memory already injects them."
                ),
                "type": "boolean",
                "default": True,
            },
            {
                "key": "session_prefetch_limit",
                "description": "Maximum past-session summaries injected per recall (0 disables).",
                "type": "integer",
                "default": 5,
                "minimum": 0,
                "maximum": 10,
            },
            {
                "key": "session_summary_prefetch_days",
                "description": (
                    "Skip session summaries older than this when prefetching "
                    "(0 disables the age cutoff)."
                ),
                "type": "integer",
                "default": 30,
                "minimum": 0,
                "maximum": 3650,
            },
            {
                "key": "default_importance",
                "description": "Default importance for new facts (0 to 1).",
                "type": "number",
                "default": 0.6,
                "minimum": 0,
                "maximum": 1,
                "step": 0.1,
            },
            {
                "key": "min_trust",
                "description": "Facts below this trust are not injected by prefetch.",
                "type": "number",
                "default": 0.3,
                "minimum": 0,
                "maximum": 1,
                "step": 0.1,
            },
            {
                "key": "session_summary_llm",
                "description": "Use Hermes's auxiliary model for end-of-session summaries.",
                "type": "boolean",
                "default": True,
            },
            {
                "key": "auto_backfill",
                "description": "Backfill old sessions from state.db once on startup.",
                "type": "boolean",
                "default": True,
            },
            {
                "key": "auto_capture",
                "description": "Capture durable preferences and decisions from user turns.",
                "type": "boolean",
                "default": True,
            },
            {
                "key": "auto_capture_min_confidence",
                "description": "Minimum confidence for auto-captured facts.",
                "type": "number",
                "default": 0.75,
                "minimum": 0.5,
                "maximum": 1,
                "step": 0.05,
            },
            {
                "key": "auto_backup",
                "description": "Create a verified SQLite backup when one is due.",
                "type": "boolean",
                "default": True,
            },
            {
                "key": "backup_dir",
                "description": "Backup directory. Relative paths resolve under the Hermes home.",
                "type": "text",
                "default": "backups/local-memory",
            },
            {
                "key": "backup_interval_hours",
                "description": "Minimum hours between automatic backups (0 means every startup).",
                "type": "integer",
                "default": 24,
                "minimum": 0,
                "maximum": 168,
            },
            {
                "key": "backup_keep",
                "description": "Number of automatic backup files to keep.",
                "type": "integer",
                "default": 7,
                "minimum": 1,
                "maximum": 30,
            },
            {
                "key": "purge_on_session_delete",
                "description": (
                    "When a session is deleted, purge its archived turns and summary. "
                    "Durable facts stay. Off by default."
                ),
                "type": "boolean",
                "default": False,
            },
            {
                "key": "event_retention_days",
                "description": "Delete archived events older than this many days (0 keeps forever).",
                "type": "integer",
                "default": 0,
                "minimum": 0,
                "maximum": 3650,
            },
            {
                "key": "max_events",
                "description": "Keep at most this many archived events (0 means unlimited).",
                "type": "integer",
                "default": 0,
                "minimum": 0,
                "maximum": 1000000,
            },
            {
                "key": "multi_user",
                "description": (
                    "Use per-user peer ids from the gateway. Off for a single-user "
                    "Desktop; turn on when several people share one Hermes gateway."
                ),
                "type": "boolean",
                "default": False,
            },
            {
                "key": "workspace_id",
                "description": "Workspace namespace for facts and sessions.",
                "type": "text",
                "default": "hermes",
            },
            {
                "key": "scope_id",
                "description": "Optional recall scope inside the workspace.",
                "type": "text",
                "default": "",
            },
            {
                "key": "peer_id",
                "description": "Stable peer id for single-user mode.",
                "type": "text",
                "default": "local-user",
            },
            {
                "key": "llm_extraction",
                "description": (
                    "Extract durable observations from each turn with the auxiliary "
                    "model. Off by default; requires a chat model."
                ),
                "type": "boolean",
                "default": False,
            },
            {
                "key": "llm_extraction_min_confidence",
                "description": "Minimum model confidence for an observation.",
                "type": "number",
                "default": 0.65,
                "minimum": 0,
                "maximum": 1,
                "step": 0.05,
            },
            {
                "key": "extraction_min_user_chars",
                "description": "Skip LLM extraction for shorter non-explicit turns.",
                "type": "integer",
                "default": 15,
                "minimum": 1,
                "maximum": 200,
            },
            {
                "key": "mem0_resolution_enabled",
                "description": "Use retrieve-before-write ADD/UPDATE/DELETE/NOOP resolution.",
                "type": "boolean",
                "default": True,
            },
            {
                "key": "llm_extraction_max_observations",
                "description": "Maximum observations per turn.",
                "type": "integer",
                "default": 8,
                "minimum": 1,
                "maximum": 20,
            },
            {
                "key": "llm_auto_accept",
                "description": (
                    "Auto-accept high-confidence extraction observations. Off means "
                    "every candidate waits in the pending queue."
                ),
                "type": "boolean",
                "default": True,
            },
            {
                "key": "llm_auto_accept_min_confidence",
                "description": "Minimum confidence for automatic acceptance.",
                "type": "number",
                "default": 0.85,
                "minimum": 0,
                "maximum": 1,
                "step": 0.05,
            },
            {
                "key": "llm_duplicate_similarity",
                "description": "Semantic cosine threshold for duplicate observations.",
                "type": "number",
                "default": 0.8,
                "minimum": 0.5,
                "maximum": 1,
                "step": 0.01,
            },
            {
                "key": "job_poll_interval",
                "description": "Seconds between extraction job polls.",
                "type": "number",
                "default": 1.0,
                "minimum": 0.05,
                "maximum": 30,
                "step": 0.05,
            },
            {
                "key": "job_lease_seconds",
                "description": "Lease duration for a claimed extraction/consolidation job.",
                "type": "integer",
                "default": 300,
                "minimum": 10,
                "maximum": 3600,
            },
            {
                "key": "job_stale_after_seconds",
                "description": (
                    "Running jobs older than this without a valid lease are "
                    "returned to the queue on startup."
                ),
                "type": "integer",
                "default": 900,
                "minimum": 30,
                "maximum": 86400,
            },
            {
                "key": "job_heartbeat_seconds",
                "description": "How often a running job renews its lease.",
                "type": "integer",
                "default": 30,
                "minimum": 5,
                "maximum": 600,
            },
            {
                "key": "shutdown_wait_seconds",
                "description": "How long shutdown waits for an in-flight extraction job.",
                "type": "integer",
                "default": 30,
                "minimum": 5,
                "maximum": 120,
            },
            {
                "key": "consolidation_enabled",
                "description": "Run Dream-lite consolidation and rebuild the peer representation.",
                "type": "boolean",
                "default": True,
            },
            {
                "key": "consolidation_interval_hours",
                "description": "Minimum hours between automatic consolidation runs.",
                "type": "number",
                "default": 24,
                "minimum": 1,
                "maximum": 720,
                "step": 1,
            },
            {
                "key": "consolidation_merge_similarity",
                "description": "Cosine threshold for merging near-duplicate facts.",
                "type": "number",
                "default": 0.84,
                "minimum": 0,
                "maximum": 1,
                "step": 0.01,
            },
            {
                "key": "consolidation_contradiction_min_token_overlap",
                "description": "Minimum token overlap before a negation pair is treated as a contradiction.",
                "type": "number",
                "default": 0.5,
                "minimum": 0,
                "maximum": 1,
                "step": 0.01,
            },
            {
                "key": "consolidation_contradiction_similarity",
                "description": "Similarity threshold for conservative negation contradictions.",
                "type": "number",
                "default": 0.72,
                "minimum": 0,
                "maximum": 1,
                "step": 0.01,
            },
            {
                "key": "consolidation_decay_enabled",
                "description": "Retire stale low-importance facts. Off by default.",
                "type": "boolean",
                "default": False,
            },
            {
                "key": "consolidation_decay_days",
                "description": "Age in days before decay can retire a fact.",
                "type": "integer",
                "default": 120,
                "minimum": 7,
                "maximum": 3650,
            },
            {
                "key": "consolidation_decay_min_importance",
                "description": "Facts below this importance are decay candidates.",
                "type": "number",
                "default": 0.35,
                "minimum": 0,
                "maximum": 1,
                "step": 0.05,
            },
            {
                "key": "representation_enabled",
                "description": "Build and store a compact peer profile during consolidation.",
                "type": "boolean",
                "default": True,
            },
            {
                "key": "representation_llm_enabled",
                "description": "Use one LLM call for the daily profile representation. Disabled by default.",
                "type": "boolean",
                "default": False,
            },
            {
                "key": "representation_llm_timeout",
                "description": "Maximum seconds before falling back to the deterministic profile.",
                "type": "integer",
                "default": 240,
                "minimum": 1,
                "maximum": 600,
            },
            {
                "key": "representation_keep",
                "description": "Maximum profile versions kept per peer.",
                "type": "integer",
                "default": 10,
                "minimum": 1,
                "maximum": 100,
            },
            {
                "key": "representation_max_facts",
                "description": "Maximum facts included in the profile.",
                "type": "integer",
                "default": 12,
                "minimum": 1,
                "maximum": 50,
            },
            {
                "key": "representation_inject",
                "description": (
                    "Inject the compact peer representation on profile-like "
                    "questions, or when no other memory matches."
                ),
                "type": "boolean",
                "default": True,
            },
            {
                "key": "representation_char_limit",
                "description": "Maximum characters of representation injected per turn.",
                "type": "integer",
                "default": 1400,
                "minimum": 200,
                "maximum": 5000,
            },
            {
                "key": "relevance_user_pref_vector",
                "description": (
                    "Minimum semantic score for user-preference facts outside a "
                    "profile-intent query."
                ),
                "type": "number",
                "default": 0.45,
                "minimum": 0,
                "maximum": 1,
                "step": 0.01,
            },
            {
                "key": "relevance_min_match_score",
                "description": (
                    "Minimum hybrid match score for facts/summaries injected or "
                    "used as answer evidence."
                ),
                "type": "number",
                "default": 0.45,
                "minimum": 0,
                "maximum": 1,
                "step": 0.01,
            },
            {
                "key": "profile_min_match_score",
                "description": (
                    "Lower hybrid floor for explicit profile-intent questions, "
                    "so personal facts are not lost to the normal precision gate."
                ),
                "type": "number",
                "default": 0.20,
                "minimum": 0,
                "maximum": 1,
                "step": 0.01,
            },
            {
                "key": "search_min_match_score",
                "description": (
                    "Minimum hybrid score for the explicit local_memory_search "
                    "tool. Lower than the prefetch gate so search still returns "
                    "semantic matches."
                ),
                "type": "number",
                "default": 0.20,
                "minimum": 0,
                "maximum": 1,
                "step": 0.01,
            },
            {
                "key": "query_rewrite_on_empty",
                "description": "Allow one LLM query rewrite for local_memory_ask when evidence is empty.",
                "type": "boolean",
                "default": False,
            },
            {
                "key": "recall_metrics_max_rows",
                "description": "Ring-buffer size for lightweight recall telemetry.",
                "type": "integer",
                "default": 500,
                "minimum": 50,
                "maximum": 5000,
            },
            {
                "key": "relevance_min_vector",
                "description": (
                    "Minimum cosine score for any embedded fact outside a "
                    "profile-intent query. Set 0 to disable the floor."
                ),
                "type": "number",
                "default": 0.30,
                "minimum": 0,
                "maximum": 1,
                "step": 0.01,
            },
            {
                "key": "temporal_arm_weight",
                "description": (
                    "Boost for sessions inside a parsed time window. "
                    "0 disables the temporal arm."
                ),
                "type": "number",
                "default": 0.0,
                "minimum": 0,
                "maximum": 1,
                "step": 0.05,
            },
            {
                "key": "entity_graph_weight",
                "description": (
                    "Boost for sessions connected through shared entities. "
                    "0 disables the graph arm."
                ),
                "type": "number",
                "default": 0.0,
                "minimum": 0,
                "maximum": 1,
                "step": 0.05,
            },
            {
                "key": "multilingual_fallback",
                "description": (
                    "Enable the Indonesian semantic gate fallback for "
                    "cross-lingual queries. Off by default."
                ),
                "type": "boolean",
                "default": False,
            },
            {
                "key": "multilingual_min_vector",
                "description": (
                    "Vector floor for balanced Indonesian semantic admission."
                ),
                "type": "number",
                "default": 0.36,
                "minimum": 0,
                "maximum": 1,
                "step": 0.01,
            },
            {
                "key": "multilingual_min_match",
                "description": (
                    "Match floor for balanced Indonesian semantic admission."
                ),
                "type": "number",
                "default": 0.37,
                "minimum": 0,
                "maximum": 1,
                "step": 0.01,
            },
            {
                "key": "hybrid_vector_weight",
                "description": "Vector weight in the hybrid fact score.",
                "type": "number",
                "default": 0.45,
                "minimum": 0,
                "maximum": 1,
                "step": 0.01,
            },
            {
                "key": "hybrid_bm25_weight",
                "description": "FTS5 BM25 weight in the hybrid fact score.",
                "type": "number",
                "default": 0.3,
                "minimum": 0,
                "maximum": 1,
                "step": 0.01,
            },
            {
                "key": "hybrid_importance_weight",
                "description": "Fact importance weight in the hybrid fact score.",
                "type": "number",
                "default": 0.1,
                "minimum": 0,
                "maximum": 1,
                "step": 0.01,
            },
            {
                "key": "hybrid_recency_weight",
                "description": "Recency weight in the hybrid fact score.",
                "type": "number",
                "default": 0.1,
                "minimum": 0,
                "maximum": 1,
                "step": 0.01,
            },
            {
                "key": "hybrid_trust_weight",
                "description": "Source trust weight in the hybrid fact score.",
                "type": "number",
                "default": 0.05,
                "minimum": 0,
                "maximum": 1,
                "step": 0.01,
            },
            {
                "key": "semantic_recall",
                "description": (
                    "Enable embedding-based hybrid recall. Requires an embedding "
                    "provider and API key (or a local OpenAI-compatible server)."
                ),
                "type": "boolean",
                "default": False,
            },
            {
                "key": "expose_operator_tools",
                "description": (
                    "Expose explain, improve, feedback, read-only health, and "
                    "read-only review state to the agent. Default false keeps "
                    "the 7-tool hot-path surface."
                ),
                "type": "boolean",
                "default": False,
            },
            {
                "key": "embedding_provider",
                "description": (
                    "none (FTS5 only), openai_compatible (BYOK HTTP), "
                    "huggingface (local model), byteplus, or hash."
                ),
                "type": "text",
                "default": "none",
                "choices": [
                    "none",
                    "openai_compatible",
                    "huggingface",
                    "byteplus",
                    "hash",
                ],
            },
            {
                "key": "embedding_preset",
                "description": (
                    "Named OpenAI-compatible defaults: openrouter, modelark, "
                    "openai, jina, voyage, gemini, ollama, lmstudio, custom."
                ),
                "type": "text",
                "default": "",
                "choices": [
                    "",
                    "openrouter",
                    "modelark",
                    "openai",
                    "jina",
                    "voyage",
                    "gemini",
                    "ollama",
                    "lmstudio",
                    "custom",
                ],
            },
            {
                "key": "embedding_model",
                "description": "Embedding model name.",
                "type": "text",
                "default": "text-embedding-3-small",
            },
            {
                "key": "embedding_dimensions",
                "description": (
                    "Optional vector width. 0 lets the endpoint decide; a "
                    "mismatch with stored vectors falls back to FTS5 until reindex."
                ),
                "type": "integer",
                "default": 0,
                "minimum": 0,
                "maximum": 8192,
            },
            {
                "key": "embedding_base_url",
                "description": "OpenAI-compatible base URL, e.g. https://api.openai.com/v1.",
                "type": "text",
                "default": "https://api.openai.com/v1",
            },
            {
                "key": "embedding_api_key_env",
                "description": "Environment variable that holds the embedding API key.",
                "type": "text",
                "default": "OPENAI_API_KEY",
            },
            {
                "key": "embedding_timeout",
                "description": "Embedding request timeout in seconds.",
                "type": "integer",
                "default": 20,
                "minimum": 1,
                "maximum": 120,
            },
            {
                "key": "embedding_prefetch_timeout",
                "description": (
                    "Embedding timeout for the interactive prefetch path. "
                    "Backfills keep using embedding_timeout."
                ),
                "type": "number",
                "default": 5.0,
                "minimum": 0.2,
                "maximum": 30,
                "step": 0.1,
            },
            {
                "key": "embedding_query_instruction",
                "description": (
                    "Query-side instruction for SKYLARK/BytePlus retrieval. "
                    "Empty keeps the provider default."
                ),
                "type": "text",
                "default": "",
            },
            {
                "key": "embedding_corpus_instruction",
                "description": (
                    "Corpus-side instruction for SKYLARK/BytePlus retrieval. "
                    "Empty keeps the provider default."
                ),
                "type": "text",
                "default": "",
            },
            {
                "key": "embedding_instruction_target_modality",
                "description": "Target modality used in the SKYLARK instruction template.",
                "type": "text",
                "default": "text",
            },
            {
                "key": "embedding_query_prefix",
                "description": (
                    "Prefix prepended to queries for OpenAI-compatible embeddings, "
                    "such as Qwen3's Instruct template."
                ),
                "type": "text",
                "default": "",
            },
            {
                "key": "embedding_failure_threshold",
                "description": (
                    "Consecutive query-embedding failures before the circuit opens."
                ),
                "type": "integer",
                "default": 3,
                "minimum": 1,
                "maximum": 20,
            },
            {
                "key": "embedding_cooldown_seconds",
                "description": "How long semantic recall stays off after the circuit opens.",
                "type": "integer",
                "default": 300,
                "minimum": 5,
                "maximum": 3600,
            },
            {
                "key": "embedding_batch_size",
                "description": "Embedding batch size for backfills.",
                "type": "integer",
                "default": 32,
                "minimum": 1,
                "maximum": 128,
            },
            {
                "key": "embedding_concurrency",
                "description": "Parallel embedding requests (1-8).",
                "type": "integer",
                "default": 4,
                "minimum": 1,
                "maximum": 8,
            },
            {
                "key": "embedding_device",
                "description": "Local Hugging Face device: mps or cpu.",
                "type": "text",
                "default": "mps",
            },
            {
                "key": "embedding_dtype",
                "description": (
                    "Local Hugging Face dtype: auto, float32, bfloat16, or "
                    "float16. Auto uses float32 on CPU."
                ),
                "type": "text",
                "default": "auto",
            },
            {
                "key": "embedding_trust_remote_code",
                "description": (
                    "Allow custom Hugging Face model code. Opt-in; review the "
                    "repository before enabling."
                ),
                "type": "boolean",
                "default": False,
            },
            {
                "key": "embedding_max_seq_length",
                "description": "Maximum local embedding sequence length. Keep 1024 for memory facts.",
                "type": "integer",
                "default": 1024,
                "minimum": 128,
                "maximum": 32768,
            },
            {
                "key": "embedding_local_files_only",
                "description": "Load the local model only from the Hugging Face cache (offline mode).",
                "type": "boolean",
                "default": True,
            },
            {
                "key": "embedding_query_prompt",
                "description": "Optional legacy query prompt override; empty uses the model profile.",
                "type": "text",
                "default": "",
            },
            {
                "key": "embedding_local_batch_size",
                "description": "Local embedding batch size.",
                "type": "integer",
                "default": 8,
                "minimum": 1,
                "maximum": 64,
            },
            {
                "key": "embedding_attn_implementation",
                "description": "Attention backend for the local model: sdpa or eager.",
                "type": "text",
                "default": "sdpa",
            },
        ]
        seen = {str(item.get("key") or "") for item in schema}
        for key, default in DEFAULT_CONFIG.items():
            if key in seen:
                continue
            if isinstance(default, bool):
                field_type = "boolean"
                rendered_default: Any = default
            elif isinstance(default, int):
                field_type = "integer"
                rendered_default = default
            elif isinstance(default, float):
                field_type = "number"
                rendered_default = default
            elif isinstance(default, (list, tuple)):
                field_type = "text"
                rendered_default = ",".join(str(part) for part in default)
            else:
                field_type = "text"
                rendered_default = default
            schema.append(
                {
                    "key": key,
                    "description": f"Default configuration value for {key}.",
                    "type": field_type,
                    "default": rendered_default,
                }
            )
        return schema

    def save_config(self, values: dict[str, Any], hermes_home: str) -> None:
        home = Path(hermes_home).expanduser()
        config = _load_config(home)
        updates: dict[str, Any] = {}
        for key in DEFAULT_CONFIG:
            if key not in values:
                continue
            value = values[key]
            if value is None:
                updates[key] = DEFAULT_CONFIG[key]
            elif str(value).strip() == "":
                updates[key] = DEFAULT_CONFIG[key]
            else:
                updates[key] = value
        merged = _coerce_config({**config, **updates})
        updates.update(normalize_preset_config(merged))
        save_user_config_keys(_config_path(home), updates)
        _config_path(home).chmod(0o600)

    def post_setup(self, hermes_home: str, config: dict[str, Any]) -> None:
        """Normalize first-run values and point the user at the next step."""

        home = Path(hermes_home).expanduser()
        db_path = _resolve_db_path(home, _load_config(home))
        first_run = not db_path.exists()
        try:
            # ``hermes memory setup`` stops after post_setup(), so this hook
            # must also activate the provider in the Hermes config it was
            # handed (fresh read, to avoid reverting another writer).
            from hermes_cli.config import load_config, save_config

            hermes_config = load_config()
            if not isinstance(hermes_config.get("memory"), dict):
                hermes_config["memory"] = {}
            hermes_config["memory"]["provider"] = PROVIDER_NAME
            save_config(hermes_config)
        except Exception:
            pass
        current = _load_config(home)
        updates = normalize_preset_config({**current, **config})
        if updates:
            save_user_config_keys(_config_path(home), updates)
        if _config_path(home).exists():
            _config_path(home).chmod(0o600)
        for suffix in ("", "-wal", "-shm", "-journal"):
            try:
                Path(f"{db_path}{suffix}").chmod(0o600)
            except FileNotFoundError:
                pass
        provider = str(
            _load_config(home).get("embedding_provider") or "none"
        ).strip().lower()
        if first_run:
            print(
                f"Initialized local-memory at {_display_path(db_path)}. "
                "Your local-memory is active and ready."
            )
        else:
            print(_ACTIVE_READY_MESSAGE)
        if provider not in {"", "none"}:
            print(
                "local-memory: run `hermes local-memory doctor` to verify "
                "embedding readiness, then `hermes local-memory reindex` if "
                "you changed the model or dimensions."
            )
        else:
            print(
                "local-memory: FTS5-only mode is ready. Enable embeddings later "
                "with `hermes local-memory setup --embedding=...`."
            )

    def read_config_fields(self, hermes_home: str) -> dict[str, Any]:
        home = Path(hermes_home).expanduser()
        config = _load_config(home)
        return {
            # Every DEFAULT_CONFIG key is readable here so CONFIG_SCHEMA and
            # the legacy get_config_schema() surface cannot drift from the
            # runtime reader.
            "values": {key: config[key] for key in DEFAULT_CONFIG},
            "placeholders": {
                "db_path": str(_resolve_db_path(home, config)),
                "backup_dir": str(
                    resolve_backup_dir(home, config.get("backup_dir"))
                ),
            },
        }

    def write_config_fields(self, values: dict[str, Any], hermes_home: str) -> None:
        self.save_config(values, hermes_home)

    def backup_paths(self) -> list[str]:
        if self._store is not None:
            return [str(self._store.db_path)]
        home = self._home or resolve_hermes_home()
        return [str(_resolve_db_path(home, _load_config(home)))]
