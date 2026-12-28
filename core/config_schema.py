"""Declarative Desktop/dashboard config panel for local-memory.

This file is loaded by Hermes's memory-provider UI by path, not imported as a
package, so it must stay pure data.  The provider implements
``read_config_fields`` / ``write_config_fields`` for ``storage=provider``.
"""

from __future__ import annotations

from dataclasses import dataclass
from dataclasses import field as dataclass_field

try:  # Hermes host
    from plugins.memory.config_schema import (  # type: ignore[import-not-found]
        KIND_BOOL,
        KIND_NUMBER,
        KIND_SELECT,
        KIND_TEXT,
        STORAGE_PROVIDER,
        ProviderConfigSchema,
        ProviderField,
        ProviderFieldOption,
    )
except ImportError:  # standalone tests / packaging smoke
    KIND_TEXT = "text"
    KIND_SELECT = "select"
    KIND_BOOL = "bool"
    KIND_NUMBER = "number"
    STORAGE_PROVIDER = "provider"

    @dataclass(frozen=True)
    class ProviderFieldOption:
        value: str
        label: str
        description: str = ""

    @dataclass(frozen=True)
    class ProviderField:
        key: str
        label: str
        kind: str = KIND_TEXT
        default: str = ""
        description: str = ""
        placeholder: str = ""
        options: tuple[ProviderFieldOption, ...] = ()
        env_key: str | None = None
        aliases: tuple[str, ...] = ()
        env_fallbacks: tuple[str, ...] = ()
        inline: bool = False
        group: str = ""
        info: str = ""
        scope: str = "host"

    @dataclass(frozen=True)
    class ProviderConfigSchema:
        name: str
        label: str
        storage: str = "flat_json"
        docs_url: str = ""
        fields: tuple[ProviderField, ...] = dataclass_field(default_factory=tuple)

_NONE = ProviderFieldOption("none", "FTS5 only", "Zero downloads, zero cloud")
_REMOTE = ProviderFieldOption(
    "openai_compatible",
    "BYOK OpenAI-compatible",
    "Any /embeddings endpoint; key stays in the environment",
)
_LOCAL = ProviderFieldOption(
    "huggingface",
    "Local Hugging Face",
    "Any sentence-transformers model; tested ungated models are documented",
)
_BYTEPLUS = ProviderFieldOption(
    "byteplus",
    "BytePlus multimodal",
    "Legacy ModelArk multimodal embeddings",
)


CONFIG_SCHEMA = ProviderConfigSchema(
    name="local-memory",
    label="Local Memory",
    storage=STORAGE_PROVIDER,
    docs_url="https://github.com/NousResearch/hermes-agent",
    fields=(
        ProviderField(
            key="semantic_recall",
            label="Semantic recall",
            kind=KIND_BOOL,
            default="false",
            description="Enable vector recall in addition to FTS5/BM25.",
            inline=True,
            group="Retrieval",
        ),
        ProviderField(
            key="expose_operator_tools",
            label="Expose operator tools to the agent",
            kind=KIND_BOOL,
            default="false",
            description=(
                "Adds local_memory_explain, local_memory_health, "
                "local_memory_review, local_memory_feedback, and "
                "local_memory_improve to the agent tool list. Default keeps "
                "the 7-tool surface."
            ),
            group="Operator",
        ),
        ProviderField(
            key="embedding_provider",
            label="Embedding mode",
            kind=KIND_SELECT,
            default="none",
            options=(_NONE, _REMOTE, _LOCAL, _BYTEPLUS),
            description="FTS5-only is the safe default; remote and local are opt-in.",
            inline=True,
            group="Retrieval",
        ),
        ProviderField(
            key="embedding_preset",
            label="BYOK preset",
            kind=KIND_SELECT,
            default="",
            options=(
                ProviderFieldOption("", "None / custom", "Set base URL manually"),
                ProviderFieldOption("openrouter", "OpenRouter", "OPENROUTER_API_KEY"),
                ProviderFieldOption("openai", "OpenAI", "OPENAI_API_KEY"),
                ProviderFieldOption("gemini", "Google Gemini", "GEMINI_API_KEY"),
                ProviderFieldOption("voyage", "Voyage AI", "VOYAGE_API_KEY"),
                ProviderFieldOption("cohere", "Cohere", "COHERE_API_KEY"),
                ProviderFieldOption("jina", "Jina AI", "JINA_API_KEY"),
                ProviderFieldOption("mistral", "Mistral AI", "MISTRAL_API_KEY"),
                ProviderFieldOption("together", "Together AI", "TOGETHER_API_KEY"),
                ProviderFieldOption("fireworks", "Fireworks AI", "FIREWORKS_API_KEY"),
                ProviderFieldOption("ollama", "Ollama (local)", "No key"),
                ProviderFieldOption("lmstudio", "LM Studio (local)", "No key"),
                ProviderFieldOption("modelark", "BytePlus ModelArk (legacy)", "ARK_API_KEY"),
                ProviderFieldOption("custom", "Custom endpoint", "Optional key"),
            ),
            description="Fills base URL and API-key variable for a known vendor.",
            group="Embeddings",
        ),
        ProviderField(
            key="embedding_model",
            label="Model",
            kind=KIND_TEXT,
            default="text-embedding-3-small",
            placeholder="text-embedding-3-small",
            description="Provider-specific embedding model id.",
            group="Embeddings",
        ),
        ProviderField(
            key="embedding_base_url",
            label="Base URL",
            kind=KIND_TEXT,
            default="",
            placeholder="https://api.openai.com/v1",
            description="OpenAI-compatible /v1 endpoint. A preset fills this.",
            group="Embeddings",
        ),
        ProviderField(
            key="embedding_api_key_env",
            label="API key environment variable",
            kind=KIND_TEXT,
            default="",
            placeholder="OPENAI_API_KEY",
            description="Name only; Hermes resolves the secret through its profile-aware secret scope.",
            group="Embeddings",
        ),
        ProviderField(
            key="embedding_dimensions",
            label="Dimensions",
            kind=KIND_NUMBER,
            default="0",
            description=(
                "0 uses the model profile/native width. MRL models truncate "
                "when this is smaller than native."
            ),
            group="Embeddings",
        ),
        ProviderField(
            key="embedding_dtype",
            label="Local dtype",
            kind=KIND_SELECT,
            default="auto",
            options=(
                ProviderFieldOption("auto", "Auto", "float32 on CPU"),
                ProviderFieldOption("float32", "float32", "Safest CPU choice"),
                ProviderFieldOption("bfloat16", "bfloat16", "Ampere+/CPU friendly"),
                ProviderFieldOption("float16", "float16", "GPU/MPS only"),
            ),
            description="Local model dtype. Auto selects float32 on CPU.",
            group="Embeddings",
        ),
        ProviderField(
            key="embedding_trust_remote_code",
            label="Trust remote code",
            kind=KIND_BOOL,
            default="false",
            description=(
                "Allow custom Hugging Face model code. Opt-in; review the "
                "model repository before enabling."
            ),
            group="Embeddings",
        ),
        ProviderField(
            key="embedding_prefetch_timeout",
            label="Interactive deadline (seconds)",
            kind=KIND_NUMBER,
            default="5.0",
            description="Recall falls back to FTS5 when this deadline expires.",
            inline=True,
            group="Retrieval",
        ),
        ProviderField(
            key="prefetch_limit",
            label="Facts per recall",
            kind=KIND_NUMBER,
            default="5",
            description="Maximum facts injected into one turn.",
            group="Retrieval",
        ),
        ProviderField(
            key="prefetch_relative_floor",
            label="Prefetch relative floor",
            kind=KIND_NUMBER,
            default="0.6",
            description=(
                "Drop prefetched facts scoring below this fraction of the "
                "best match; 0 disables."
            ),
            group="Retrieval",
        ),
        ProviderField(
            key="prefetch_expand_linked",
            label="Expand linked facts in prefetch",
            kind=KIND_BOOL,
            default="true",
            description=(
                "Append linked neighbor facts during prefetch; disable to skip "
                "that one-hop expansion (associative graph recall is "
                "controlled by associative_recall_enabled)."
            ),
            inline=True,
            group="Retrieval",
        ),
        ProviderField(
            key="isolate_subagent_writes",
            label="Isolate subagent writes",
            kind=KIND_BOOL,
            default="true",
            description=(
                "Captures from subagent sessions write only to their own "
                "agent:<name> scope and never to primary user memory."
            ),
            inline=True,
            group="Scopes",
        ),
        ProviderField(
            key="isolate_cron_writes",
            label="Isolate scheduled-run writes",
            kind=KIND_BOOL,
            default="true",
            description=(
                "Captures from cron/scheduled sessions write only to their own "
                "task:<id> scope."
            ),
            inline=True,
            group="Scopes",
        ),
        ProviderField(
            key="reconciliation_cross_source_policy",
            label="Cross-source conflicts",
            kind=KIND_SELECT,
            default="uncertainty",
            options=(
                ProviderFieldOption(
                    "uncertainty",
                    "Stage for review",
                    "Never overwrite a fact written by another source",
                ),
                ProviderFieldOption(
                    "supersede",
                    "Allow supersede",
                    "Let a stronger extraction replace the fact",
                ),
            ),
            description=(
                "What happens when a new fact conflicts with one from a "
                "different provenance (turn, document, upsert)."
            ),
            inline=True,
            group="Conflicts",
        ),
        ProviderField(
            key="reconcile_confidence_floor",
            label="Reconciliation confidence floor",
            kind=KIND_NUMBER,
            default="0.7",
            description=(
                "A same-source update must reach this confidence, and at "
                "least the target's confidence, before it can supersede."
            ),
            inline=True,
            group="Conflicts",
        ),
        ProviderField(
            key="lifecycle_expire_enabled",
            label="Expire context facts",
            kind=KIND_BOOL,
            default="true",
            description=(
                "Soft-expire working-context facts after their TTL instead "
                "of keeping them active forever."
            ),
            inline=True,
            group="Lifecycle",
        ),
        ProviderField(
            key="context_ttl_days",
            label="Context TTL (days)",
            kind=KIND_NUMBER,
            default="7",
            description=(
                "Active context facts older than this many days are soft "
                "expired by the background lifecycle job; 0 disables it."
            ),
            group="Lifecycle",
        ),
        ProviderField(
            key="lifecycle_decay_enabled",
            label="Decay importance",
            kind=KIND_BOOL,
            default="false",
            description=(
                "Opt-in daily importance decay per memory kind. Off by "
                "default so ranking stays stable until measured."
            ),
            inline=True,
            group="Lifecycle",
        ),
        ProviderField(
            key="lifecycle_decay_floor",
            label="Decay floor",
            kind=KIND_NUMBER,
            default="0.01",
            description="Lowest importance a decayed fact can reach.",
            group="Lifecycle",
        ),
        ProviderField(
            key="auto_capture",
            label="Capture turns",
            kind=KIND_BOOL,
            default="true",
            description="Store redacted conversation turns for later recall.",
            group="Capture",
        ),
        ProviderField(
            key="consolidation_enabled",
            label="Consolidation",
            kind=KIND_BOOL,
            default="true",
            description="Background fact dedupe and representation refresh.",
            group="Maintenance",
        ),
        ProviderField(
            key="consolidation_trigger_pending_observations",
            label="Consolidate after N pending observations",
            kind=KIND_NUMBER,
            default="50",
            description=(
                "Wake consolidation early once this many candidate observations "
                "are new since the last successful consolidation run; 0 keeps "
                "the interval-only schedule."
            ),
            group="Maintenance",
        ),
        ProviderField(
            key="dream_enabled",
            label="Dreaming",
            kind=KIND_BOOL,
            default="true",
            description="Offline Zettelkasten link synthesis.",
            group="Maintenance",
        ),
        ProviderField(
            key="dream_trigger_pending_facts",
            label="Dream after N new facts",
            kind=KIND_NUMBER,
            default="25",
            description=(
                "Wake the dream job early once this many active facts are new "
                "since the last successful dream run; 0 keeps the interval-only "
                "schedule."
            ),
            group="Maintenance",
        ),
        ProviderField(
            key="dream_candidate_limit",
            label="Dream candidate recall limit",
            kind=KIND_NUMBER,
            default="200",
            description=(
                "Maximum FTS5 peer candidates recalled per fact during a "
                "dream pass; 0 falls back to the full active-fact scan."
            ),
            group="Maintenance",
        ),
        ProviderField(
            key="proactive_evolution_enabled",
            label="Proactive fact evolution",
            kind=KIND_BOOL,
            default="true",
            description=(
                "Queue a deterministic background pass after writes to add "
                "typed links and refresh impacted summaries."
            ),
            inline=True,
            group="Maintenance",
        ),
        ProviderField(
            key="proactive_evolution_max_links",
            label="Evolution links per fact",
            kind=KIND_NUMBER,
            default="3",
            description="Upper bound on new/reinforced links per evolved fact.",
            group="Maintenance",
        ),
        ProviderField(
            key="proactive_evolution_min_similarity",
            label="Evolution similarity floor",
            kind=KIND_NUMBER,
            default="0.68",
            description="Minimum vector similarity for a candidate link when semantic recall is available.",
            group="Maintenance",
        ),
        ProviderField(
            key="proactive_evolution_lexical_min_similarity",
            label="Lexical evolution similarity floor",
            kind=KIND_NUMBER,
            default="0.40",
            description=(
                "Minimum lexical similarity for evolution candidates when "
                "semantic vectors are unavailable."
            ),
            group="Maintenance",
        ),
        ProviderField(
            key="proactive_evolution_refresh_summary",
            label="Refresh impacted summaries",
            kind=KIND_BOOL,
            default="true",
            description=(
                "Queue deterministic summary refreshes when an older "
                "cross-session fact is refined or mitigated."
            ),
            group="Maintenance",
        ),
        ProviderField(
            key="associative_recall_enabled",
            label="Associative recall",
            kind=KIND_BOOL,
            default="true",
            description=(
                "Bounded fact-link traversal that can boost or add linked "
                "facts during hybrid recall."
            ),
            inline=True,
            group="Retrieval",
        ),
        ProviderField(
            key="associative_hops",
            label="Associative hops",
            kind=KIND_NUMBER,
            default="2",
            description="Graph traversal depth (1 or 2).",
            group="Retrieval",
        ),
        ProviderField(
            key="associative_weight",
            label="Associative boost weight",
            kind=KIND_NUMBER,
            default="0.12",
            description="Bounded post-fusion score contribution from the graph.",
            group="Retrieval",
        ),
        ProviderField(
            key="associative_hop_decay",
            label="Associative hop decay",
            kind=KIND_NUMBER,
            default="0.5",
            description="Per-hop score decay for graph neighbors.",
            group="Retrieval",
        ),
        ProviderField(
            key="associative_cross_session_bonus",
            label="Cross-session bonus",
            kind=KIND_NUMBER,
            default="0.15",
            description="Added when an edge bridges two distinct sessions.",
            group="Retrieval",
        ),
        ProviderField(
            key="associative_max_seeds",
            label="Associative seeds",
            kind=KIND_NUMBER,
            default="5",
            description="Top recall candidates used as graph seeds.",
            group="Retrieval",
        ),
        ProviderField(
            key="associative_max_edges",
            label="Associative edge budget",
            kind=KIND_NUMBER,
            default="200",
            description="Maximum active links scanned per recall.",
            group="Retrieval",
        ),
        ProviderField(
            key="auto_backup",
            label="Automatic backups",
            kind=KIND_BOOL,
            default="true",
            description="Verified SQLite backups under the profile directory.",
            group="Maintenance",
        ),
        ProviderField(
            key="backup_keep",
            label="Backups to keep",
            kind=KIND_NUMBER,
            default="7",
            description="Retention count for automatic backups.",
            group="Maintenance",
        ),
        ProviderField(
            key="purge_on_session_delete",
            label="Purge deleted sessions",
            kind=KIND_BOOL,
            default="false",
            description="Hard-delete session rows when Hermes deletes a chat.",
            group="Privacy",
        ),
    ),
)

__all__ = ["CONFIG_SCHEMA"]
