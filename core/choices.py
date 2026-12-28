"""Small, dependency-free option vocabularies shared by core and the CLI.

The CLI parser imports this module while Hermes is still building its argparse
tree, so it must never pull in SQLite, embeddings, or portability machinery.
Core modules re-export these names from their historical locations.
"""

from __future__ import annotations

from typing import Any

LINK_RELATIONS = frozenset(
    {"related", "supports", "refines", "derived_from", "mitigates", "outcome_of"}
)
OUTCOME_STATUSES = frozenset({"success", "failure", "workaround"})
CATEGORIES = frozenset(
    {"user_pref", "project", "tool", "decision", "event", "outcome", "general"}
)
# Durable memory kinds: stable identity facts, general knowledge, short-lived
# working context, and standing behaviour instructions.  "uncertainty" is
# listed for vocabulary parity but lives in observations, not active facts.
MEMORY_KINDS = ("identity", "knowledge", "context", "instruction", "uncertainty")
FACT_MEMORY_KINDS = ("identity", "knowledge", "context", "instruction")
PROVENANCE_KINDS = (
    "turn",
    "document",
    "upsert",
    "reflect",
    "elaboration",
    "consolidation",
)
OUTPUT_MODES = ("jsonl", "markdown")
CONFLICT_POLICIES = ("skip", "stage", "overwrite")


def normalize_memory_kind(value: Any, default: str = "knowledge") -> str:
    """Return a known fact memory kind, or ``default``."""

    text = str(value or "").strip().lower()
    return text if text in FACT_MEMORY_KINDS else default


def normalize_provenance_kind(value: Any, default: str = "") -> str:
    """Return a known provenance kind, or ``default`` when unknown/empty."""

    text = str(value or "").strip().lower()
    return text if text in PROVENANCE_KINDS else default


def memory_kind_for_category(category: Any) -> str:
    """Default memory kind for a legacy category."""

    return (
        "instruction"
        if str(category or "").strip().lower() == "user_pref"
        else "knowledge"
    )


def provenance_kind_for_source(source: Any) -> str:
    """Default provenance kind for the legacy ``facts.source`` value."""

    text = str(source or "").strip().lower()
    if text in {"builtin-memory", "builtin-import"}:
        return "document"
    if text in {"cli", "review-merge", "restore", "backfill", "user"}:
        return "upsert"
    return "turn"

# BYOK OpenAI-compatible endpoints.  A preset is only a default: an explicit
# ``embedding_base_url`` / ``embedding_api_key_env`` / ``embedding_model`` in
# the provider config always wins.  Keyless presets are local servers.
EMBEDDING_PRESETS: dict[str, dict[str, Any]] = {
    "openrouter": {
        "label": "OpenRouter",
        "base_url": "https://openrouter.ai/api/v1",
        "api_key_env": "OPENROUTER_API_KEY",
        "model": "openai/text-embedding-3-small",
        "keyless": False,
    },
    "modelark": {
        "label": "BytePlus ModelArk",
        "base_url": "https://ark.ap-southeast.bytepluses.com/api/v3",
        "api_key_env": "ARK_API_KEY",
        "model": "",
        "keyless": False,
    },
    "openai": {
        "label": "OpenAI",
        "base_url": "https://api.openai.com/v1",
        "api_key_env": "OPENAI_API_KEY",
        "model": "text-embedding-3-small",
        "keyless": False,
    },
    "jina": {
        "label": "Jina AI",
        "base_url": "https://api.jina.ai/v1",
        "api_key_env": "JINA_API_KEY",
        "model": "jina-embeddings-v3",
        "keyless": False,
    },
    "voyage": {
        "label": "Voyage AI",
        "base_url": "https://api.voyageai.com/v1",
        "api_key_env": "VOYAGE_API_KEY",
        "model": "voyage-3.5",
        "keyless": False,
    },
    "gemini": {
        "label": "Google Gemini",
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai",
        "api_key_env": "GEMINI_API_KEY",
        "model": "gemini-embedding-001",
        "keyless": False,
    },
    "cohere": {
        "label": "Cohere",
        "base_url": "https://api.cohere.ai/compatibility/v1",
        "api_key_env": "COHERE_API_KEY",
        "model": "embed-v4.0",
        "keyless": False,
    },
    "mistral": {
        "label": "Mistral AI",
        "base_url": "https://api.mistral.ai/v1",
        "api_key_env": "MISTRAL_API_KEY",
        "model": "mistral-embed",
        "keyless": False,
    },
    "together": {
        "label": "Together AI",
        "base_url": "https://api.together.xyz/v1",
        "api_key_env": "TOGETHER_API_KEY",
        "model": "BAAI/bge-large-en-v1.5",
        "keyless": False,
    },
    "fireworks": {
        "label": "Fireworks AI",
        "base_url": "https://api.fireworks.ai/inference/v1",
        "api_key_env": "FIREWORKS_API_KEY",
        "model": "nomic-ai/nomic-embed-text-v1.5",
        "keyless": False,
    },
    "ollama": {
        "label": "Ollama",
        "base_url": "http://127.0.0.1:11434/v1",
        "api_key_env": "",
        "model": "nomic-embed-text",
        "keyless": True,
    },
    "lmstudio": {
        "label": "LM Studio",
        "base_url": "http://127.0.0.1:1234/v1",
        "api_key_env": "",
        "model": "text-embedding-nomic-embed-text-v1.5",
        "keyless": True,
    },
    "custom": {
        "label": "Custom OpenAI-compatible",
        "base_url": "",
        "api_key_env": "",
        "model": "",
        "keyless": True,
    },
}
