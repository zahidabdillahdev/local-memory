"""Embedding providers and a small SQLite vector index for local-memory.

The default install stays dependency-free: no numpy, no vector database.  An
OpenAI-compatible embeddings endpoint is called over :mod:`urllib`; a
deterministic hash embedder is available for tests and fully offline use.

The hash embedder is lexical, not semantic.  It exists so the hybrid plumbing
can be tested without a network, not as a replacement for a real embedding
model.
"""

from __future__ import annotations

import contextlib
import hashlib
import importlib.util
import json
import logging
import math
import os
import re
import sqlite3
import threading
import urllib.error
import urllib.parse
import urllib.request
from array import array
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeoutError
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

try:  # package import from the provider
    from .accel import optional_numpy
    from .choices import EMBEDDING_PRESETS
    from .fact_semantics import active_fact_sql, utc_now
    from .summarization import build_session_index_text
    from .vector_search import (
        VECTOR_FORMAT_FLOAT32,
        VectorCacheBudgetExceeded,
        VectorMatrixCache,
        build_vector_matrix,
        decode_vector_array,
        decode_vector_list,
        encode_vector,
        is_container_vector_blob,
        normalize_vector_format,
    )
except ImportError:  # direct import from the plugin directory
    from core.accel import optional_numpy
    from core.choices import EMBEDDING_PRESETS
    from core.fact_semantics import active_fact_sql, utc_now
    from core.summarization import build_session_index_text
    from core.vector_search import (
        VECTOR_FORMAT_FLOAT32,
        VectorCacheBudgetExceeded,
        VectorMatrixCache,
        build_vector_matrix,
        decode_vector_array,
        decode_vector_list,
        encode_vector,
        is_container_vector_blob,
        normalize_vector_format,
    )

logger = logging.getLogger(__name__)

PROVIDER_ALIASES = {
    "none": "none",
    "fts": "none",
    "fts-only": "none",
    "fts_only": "none",
    "off": "none",
    "disabled": "none",
    "local_hf": "huggingface",
    "local-hf": "huggingface",
    "qwen": "huggingface",
    "qwen3": "huggingface",
    "openai-compatible": "openai_compatible",
    "openai_compatible": "openai_compatible",
    "remote": "openai_compatible",
    "vllm": "vllm",
    "byteplus": "byteplus",
    "ark": "byteplus",
    "byteplus-multimodal": "byteplus",
}

_LEGACY_REMOTE_PROVIDERS = {"byteplus", "modelark", "ark", "byteplus-multimodal"}
_LOCAL_EMBEDDING_MODULES = ("torch", "transformers", "sentence_transformers")
_OPTIONAL_LOCAL_EMBEDDINGS_EXTRA = "local-embeddings"
_PRESET_ALIASES = {
    **{name: name for name in EMBEDDING_PRESETS},
    "ark": "modelark",
    "byteplus": "modelark",
    "google": "gemini",
    "google-gemini": "gemini",
    "local": "custom",
    "together-ai": "together",
    "fireworks-ai": "fireworks",
    "mistral-ai": "mistral",
    "cohere-ai": "cohere",
}


@dataclass(frozen=True)
class LocalEmbeddingProfile:
    """Known defaults for a local Hugging Face sentence-transformer model."""

    model_id: str
    dimensions: int
    max_seq_length: int
    label: str = ""
    query_prompt: str = ""
    document_prompt: str = ""
    query_prefix: str = ""
    document_prefix: str = ""
    supports_mrl: bool = False
    float16_safe: bool = True
    trust_remote_code_required: bool = False


_LOCAL_PROFILE_SPECS = (
    LocalEmbeddingProfile(
        model_id="Qwen/Qwen3-Embedding-0.6B",
        label="Qwen3 Embedding 0.6B",
        dimensions=1024,
        max_seq_length=1024,
        query_prompt="query",
    ),
    LocalEmbeddingProfile(
        model_id="BAAI/bge-small-en-v1.5",
        label="BGE small English v1.5",
        dimensions=384,
        max_seq_length=512,
    ),
    LocalEmbeddingProfile(
        model_id="BAAI/bge-base-en-v1.5",
        label="BGE base English v1.5",
        dimensions=768,
        max_seq_length=512,
    ),
    LocalEmbeddingProfile(
        model_id="BAAI/bge-m3",
        label="BGE-M3 multilingual",
        dimensions=1024,
        max_seq_length=1024,
    ),
    LocalEmbeddingProfile(
        model_id="google/embeddinggemma-300m",
        label="EmbeddingGemma 300M",
        dimensions=768,
        max_seq_length=2048,
        query_prompt="query",
        document_prompt="document",
        query_prefix="task: search result | query: ",
        document_prefix="title: none | text: ",
        supports_mrl=True,
        float16_safe=False,
    ),
    LocalEmbeddingProfile(
        model_id="Snowflake/snowflake-arctic-embed-l-v2.0",
        label="Snowflake Arctic Embed L v2.0",
        dimensions=1024,
        max_seq_length=1024,
        query_prompt="query",
    ),
    LocalEmbeddingProfile(
        model_id="nomic-ai/nomic-embed-text-v1.5",
        label="Nomic Embed Text v1.5",
        dimensions=768,
        max_seq_length=1024,
        query_prefix="search_query: ",
        document_prefix="search_document: ",
        supports_mrl=True,
        trust_remote_code_required=True,
    ),
    LocalEmbeddingProfile(
        model_id="nomic-ai/nomic-embed-text-v2-moe",
        label="Nomic Embed Text v2 MoE",
        dimensions=768,
        max_seq_length=512,
        query_prompt="query",
        document_prompt="passage",
        query_prefix="search_query: ",
        document_prefix="search_document: ",
        supports_mrl=True,
        trust_remote_code_required=True,
    ),
    LocalEmbeddingProfile(
        model_id="intfloat/multilingual-e5-small",
        label="Multilingual E5 small",
        dimensions=384,
        max_seq_length=512,
        query_prefix="query: ",
        document_prefix="passage: ",
    ),
)

LOCAL_EMBEDDING_PROFILES: dict[str, LocalEmbeddingProfile] = {
    profile.model_id: profile for profile in _LOCAL_PROFILE_SPECS
}
_LOCAL_EMBEDDING_PROFILE_BY_LOWER = {
    model_id.casefold(): profile
    for model_id, profile in LOCAL_EMBEDDING_PROFILES.items()
}
GENERIC_LOCAL_EMBEDDING_PROFILE = LocalEmbeddingProfile(
    model_id="",
    label="Generic Hugging Face model",
    dimensions=0,
    max_seq_length=1024,
)


def resolve_local_embedding_profile(model: Any) -> LocalEmbeddingProfile:
    """Return a tested profile or a neutral generic fallback."""

    name = str(model or "").strip()
    if not name:
        return GENERIC_LOCAL_EMBEDDING_PROFILE
    return _LOCAL_EMBEDDING_PROFILE_BY_LOWER.get(
        name.casefold(), GENERIC_LOCAL_EMBEDDING_PROFILE
    )


@dataclass(frozen=True)
class LocalEmbeddingPromptPlan:
    """How one side of a retrieval pair should be formatted."""

    prefix: str = ""
    prompt_name: str = ""
    fallback_prefix: str = ""


def local_embedding_prompt_plan(
    profile: LocalEmbeddingProfile,
    *,
    query: bool,
    query_prompt_override: str = "",
) -> LocalEmbeddingPromptPlan:
    """Resolve profile defaults plus the legacy query-prompt override."""

    prefix = profile.query_prefix if query else profile.document_prefix
    prompt_name = profile.query_prompt if query else profile.document_prompt
    fallback_prefix = prefix
    override = str(query_prompt_override or "").strip()
    if query and override:
        if override == "query":
            prefix = ""
            prompt_name = "query"
        else:
            prefix = override
            if not prefix.endswith((" ", "\n")):
                prefix = f"{prefix} "
            prompt_name = ""
    # When a named prompt exists, use it first and keep the manual prefix as a
    # fallback for model revisions without prompt metadata.
    if prompt_name:
        return LocalEmbeddingPromptPlan(
            prefix="", prompt_name=prompt_name, fallback_prefix=fallback_prefix
        )
    return LocalEmbeddingPromptPlan(prefix=prefix, prompt_name="")


def format_local_embedding_text(
    profile: LocalEmbeddingProfile,
    text: str,
    *,
    query: bool,
    query_prompt_override: str = "",
) -> str:
    """Return the exact text sent to the encoder for tests and tracing."""

    plan = local_embedding_prompt_plan(
        profile, query=query, query_prompt_override=query_prompt_override
    )
    return f"{plan.prefix}{text}" if plan.prefix else str(text)


def normalize_embedding_provider(value: Any) -> str:
    raw = str(value or "none").strip().lower()
    if raw in EMBEDDING_PRESETS and raw not in _LEGACY_REMOTE_PROVIDERS:
        return "openai_compatible"
    return PROVIDER_ALIASES.get(raw, raw)


def normalize_embedding_preset(value: Any) -> str:
    raw = str(value or "").strip().lower()
    return _PRESET_ALIASES.get(raw, raw if raw in EMBEDDING_PRESETS else "")


_KEYLESS_PROVIDERS = frozenset({"ollama", "lmstudio", "custom", "vllm"})


def embedding_requires_key(config: Mapping[str, Any]) -> bool:
    """True when the active embedding backend needs an API key.

    Keyless presets (Ollama/LM Studio/custom/vLLM) normalize to
    ``openai_compatible``; the preset must win over the generic provider name so
    a local no-key setup never reports a missing key in ``doctor``/``trace``.
    """

    raw_provider = str(config.get("embedding_provider") or "").strip().lower()
    if raw_provider in _KEYLESS_PROVIDERS:
        # Legacy configs may name ollama/lmstudio/custom/vllm directly.
        return False
    provider = normalize_embedding_provider(config.get("embedding_provider"))
    if provider in {"none", "hash", "local-hash", "huggingface"}:
        return False
    preset = normalize_embedding_preset(config.get("embedding_preset"))
    spec = EMBEDDING_PRESETS.get(preset, {})
    if spec.get("keyless"):
        return False
    return provider not in _KEYLESS_PROVIDERS


def _hermes_get_secret(name: str, default: str = "") -> str:
    """Read a secret through Hermes's profile-aware secret scope.

    Catalog rule 11 requires credentials to come through Hermes.  The plugin
    must not read ``.env`` files or bare ``os.environ`` values for API keys:
    under a multiplexed gateway those reads can expose another profile's key.
    ``agent.secret_scope.get_secret`` is the single supported route.

    Standalone test/import contexts do not ship Hermes; returning ``default``
    there is deliberate, and callers/tests can inject a secret scope instead.
    """

    try:
        from agent.secret_scope import get_secret
    except ImportError:
        return default
    try:
        value = get_secret(name)
    except Exception as exc:  # fail closed: never crash a recall turn
        logger.debug("local-memory: secret lookup failed: %s", exc)
        return default
    return default if value is None else str(value)


def resolve_secret_value(
    key: str,
    hermes_home: str | Path | None = None,
    *,
    secret_scope: Any = None,
) -> str:
    """Resolve an embedding credential through Hermes's secret scope.

    ``hermes_home`` is accepted for backward-compatible call sites but is no
    longer used to read files: profile selection belongs to
    ``agent.secret_scope``.  Tests may pass an object with ``get_secret``, a
    mapping, or a one-argument callable as ``secret_scope``.
    """

    del hermes_home
    name = str(key or "").strip()
    if not name:
        return ""
    scope = secret_scope
    if scope is None:
        return _hermes_get_secret(name).strip()
    if isinstance(scope, Mapping):
        raw = scope.get(name, "")
    else:
        lookup = getattr(scope, "get_secret", scope)
        try:
            raw = lookup(name)
        except TypeError:
            raw = lookup(name, "")
    return str(raw or "").strip()


def _safe_url(value: str) -> str:
    """Drop userinfo, query and fragment before a URL reaches a log or error."""

    try:
        parsed = urllib.parse.urlsplit(str(value or ""))
        host = parsed.hostname or ""
        port = parsed.port
    except ValueError:
        return "<invalid-url>"
    if ":" in host and not host.startswith("["):
        host = f"[{host}]"
    if port:
        host = f"{host}:{port}"
    path = parsed.path or ""
    return urllib.parse.urlunsplit((parsed.scheme, host, path, "", ""))


def _redact_error_text(
    value: str,
    limit: int = 300,
    *,
    secrets: Sequence[str] = (),
) -> str:
    text = str(value or "")
    for secret in secrets:
        if secret:
            text = text.replace(secret, "[redacted]")
    text = re.sub(r"(?i)(bearer|authorization)\s*[:=]\s*[^\s,;]+", "[redacted]", text)
    text = re.sub(r"(?i)(api[_-]?key|token|secret)\s*[:=]\s*[^\s,;]+", "[redacted]", text)
    text = re.sub(r"https?://[^\s\"']+", lambda m: _safe_url(m.group(0)), text)
    return text[:limit]


class _CrossHostRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Refuse redirects that would carry a Bearer token to another origin.

    ``urllib`` follows redirects by default, and its default handler copies the
    request headers, including ``Authorization``.  An embedding endpoint that
    returns a redirect to an attacker-controlled host would then receive the
    API key.  Authenticated requests may follow a same-origin redirect (with no
    HTTPS downgrade); anything else returns ``None`` and surfaces as an
    ``HTTPError`` instead of a leaked credential.
    """

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
        newurl: str,
    ) -> urllib.request.Request | None:
        if req.get_header("Authorization"):
            current = urllib.parse.urlsplit(req.full_url)
            target = urllib.parse.urlsplit(newurl)
            if (current.netloc or "").lower() != (target.netloc or "").lower():
                return None
            if current.scheme == "https" and target.scheme != "https":
                return None
        return super().redirect_request(req, fp, code, msg, headers, newurl)


_EMBEDDING_OPENER = urllib.request.build_opener(_CrossHostRedirectHandler())


def _open_embedding_request(
    request: urllib.request.Request,
    *,
    timeout: float,
) -> Any:
    """Open an embedding request with the redirect-safe Bearer opener."""

    return _EMBEDDING_OPENER.open(request, timeout=timeout)


_HF_MODEL_CACHE: dict[tuple[Any, ...], tuple[Any, threading.RLock]] = {}
_HF_MODEL_CACHE_LOCK = threading.RLock()
_QUERY_CACHE_ENTRIES = 128
_HF_QUERY_CACHE: OrderedDict[tuple[Any, ...], list[float]] = OrderedDict()
_HF_QUERY_CACHE_LOCK = threading.Lock()

EMBEDDING_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS embeddings (
    owner_type TEXT NOT NULL,
    owner_id   TEXT NOT NULL,
    model      TEXT NOT NULL,
    dim        INTEGER NOT NULL,
    vector     BLOB NOT NULL,
    norm       REAL NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    PRIMARY KEY (owner_type, owner_id, model)
);

CREATE INDEX IF NOT EXISTS idx_embeddings_owner
    ON embeddings (owner_type, model);
"""

EMBEDDING_CACHE_EPOCH_KEY = "embedding_cache_epoch"


def bump_embedding_cache_epoch(conn: sqlite3.Connection) -> None:
    """Advance the cross-connection embedding cache token inside a transaction.

    The vector cache still watches ``PRAGMA data_version``, but unrelated
    commits on other connections (for example recall metrics) must not discard
    a warm matrix.  Writers call this helper so the cache can tell whether the
    ``embeddings`` table actually changed.
    """

    try:
        row = conn.execute(
            "SELECT value FROM meta WHERE key = ?", (EMBEDDING_CACHE_EPOCH_KEY,)
        ).fetchone()
        current = int(row[0] or 0) if row is not None else 0
        conn.execute(
            "INSERT INTO meta (key, value) VALUES (?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            (EMBEDDING_CACHE_EPOCH_KEY, str(current + 1)),
        )
    except sqlite3.OperationalError as exc:
        if "no such table" in str(exc).lower():
            return
        logger.warning(
            "local-memory: embedding cache epoch update failed: %s", exc
        )
        raise
    except (sqlite3.Error, TypeError, ValueError) as exc:
        logger.warning(
            "local-memory: embedding cache epoch update failed: %s", exc
        )
        raise

_WORD_RE = re.compile(r"[^\W_]+", re.UNICODE)


class EmbeddingUnavailable(RuntimeError):
    """Raised when an embedding backend cannot be used."""


class EmbeddingTimeoutError(EmbeddingUnavailable):
    """Raised when an interactive query embed exceeds its wall-clock budget.

    This is a contention/deadline signal, not a provider fault: the memory
    provider treats it as a reason to fall back to lexical recall without
    opening the embedding circuit breaker.
    """


@dataclass(frozen=True)
class EmbeddingConfig:
    enabled: bool = False
    provider: str = "none"
    preset: str = ""
    model: str = "text-embedding-3-small"
    dimensions: int = 0
    base_url: str = "https://api.openai.com/v1"
    api_key_env: str = "OPENAI_API_KEY"
    timeout: float = 20.0
    require_key: bool = True
    hermes_home: str = ""
    concurrency: int = 4
    query_instruction: str = ""
    corpus_instruction: str = ""
    instruction_target_modality: str = "text"
    query_prefix: str = ""
    local_device: str = "mps"
    local_dtype: str = "auto"
    local_max_seq_length: int = 1024
    local_files_only: bool = True
    local_query_prompt: str = ""
    local_batch_size: int = 8
    local_attn_implementation: str = "sdpa"
    local_trust_remote_code: bool = False

    @classmethod
    def from_config(
        cls,
        config: dict[str, Any],
        *,
        hermes_home: str | Path | None = None,
    ) -> "EmbeddingConfig":
        try:
            from .config import _coerce_bool
        except ImportError:  # direct import from the plugin directory
            from core.config import _coerce_bool

        provider = normalize_embedding_provider(config.get("embedding_provider"))
        preset = normalize_embedding_preset(config.get("embedding_preset"))
        raw_provider = str(config.get("embedding_provider") or "").strip().lower()
        if provider == "openai_compatible" and not preset and raw_provider in EMBEDDING_PRESETS:
            preset = normalize_embedding_preset(raw_provider)
        if provider in _LEGACY_REMOTE_PROVIDERS:
            # Keep the pre-1.17.1 BytePlus multimodal path when the provider
            # name itself is legacy.  A preset must be opt-in for the generic
            # OpenAI-compatible path.
            preset = ""
        enabled = bool(config.get("semantic_recall", False)) and provider not in {
            "",
            "none",
            "off",
            "disabled",
        }
        preset_spec = EMBEDDING_PRESETS.get(preset, {})
        keyless = bool(preset_spec.get("keyless", False)) or provider in {
            "ollama",
            "lmstudio",
            "hash",
            "local-hash",
        }
        require_key = not keyless and provider not in {"huggingface", "local_hf", "none"}
        try:
            dimensions = max(0, min(8192, int(config.get("embedding_dimensions", 0))))
        except (TypeError, ValueError, OverflowError):
            dimensions = 0
        try:
            timeout = max(1.0, min(120.0, float(config.get("embedding_timeout", 20.0))))
        except (TypeError, ValueError, OverflowError):
            timeout = 20.0
        try:
            concurrency = max(1, min(8, int(config.get("embedding_concurrency", 4))))
        except (TypeError, ValueError, OverflowError):
            concurrency = 4
        try:
            local_max_seq_length = max(
                128,
                min(32768, int(float(config.get("embedding_max_seq_length", 1024)))),
            )
        except (TypeError, ValueError, OverflowError):
            local_max_seq_length = 1024
        try:
            local_batch_size = max(
                1, min(64, int(float(config.get("embedding_local_batch_size", 8))))
            )
        except (TypeError, ValueError, OverflowError):
            local_batch_size = 8
        model = str(config.get("embedding_model") or "").strip()
        if not model:
            model = str(preset_spec.get("model") or "text-embedding-3-small")
        base_url = str(config.get("embedding_base_url") or "").strip()
        if not base_url:
            base_url = str(preset_spec.get("base_url") or "https://api.openai.com/v1")
        api_key_env = str(config.get("embedding_api_key_env") or "").strip()
        if not api_key_env:
            api_key_env = str(preset_spec.get("api_key_env") or "")
        if provider == "openai_compatible" and not api_key_env:
            api_key_env = "OPENAI_API_KEY"
        return cls(
            enabled=enabled,
            provider=provider,
            preset=preset,
            model=model,
            dimensions=dimensions,
            base_url=base_url.rstrip("/"),
            api_key_env=api_key_env,
            timeout=timeout,
            require_key=require_key,
            hermes_home=str(hermes_home or config.get("hermes_home") or ""),
            concurrency=concurrency,
            query_instruction=str(
                config.get("embedding_query_instruction") or ""
            ).strip(),
            corpus_instruction=str(
                config.get("embedding_corpus_instruction") or ""
            ).strip(),
            instruction_target_modality=str(
                config.get("embedding_instruction_target_modality") or "text"
            ).strip()
            or "text",
            query_prefix=str(config.get("embedding_query_prefix") or ""),
            local_device=str(config.get("embedding_device") or "mps").strip().lower()
            or "mps",
            local_dtype=str(config.get("embedding_dtype") or "auto").strip().lower()
            or "auto",
            local_max_seq_length=local_max_seq_length,
            local_files_only=_coerce_bool(
                str(config.get("embedding_local_files_only", True)), False
            ),
            local_query_prompt=(
                ""
                if config.get("embedding_query_prompt") is None
                else str(config.get("embedding_query_prompt") or "").strip()
            ),
            local_batch_size=local_batch_size,
            local_attn_implementation=str(
                config.get("embedding_attn_implementation") or "sdpa"
            ).strip(),
            local_trust_remote_code=_coerce_bool(
                str(config.get("embedding_trust_remote_code", False)), False
            ),
        )


class EmbeddingProvider:
    """Minimal provider protocol shared by the index and the memory provider."""

    @property
    def model(self) -> str:
        raise NotImplementedError

    @property
    def provider_name(self) -> str:
        return self.__class__.__name__

    @property
    def dimensions(self) -> int:
        raise NotImplementedError

    def is_available(self) -> bool:
        raise NotImplementedError

    def embed(
        self, texts: Sequence[str], *, timeout: float | None = None
    ) -> list[list[float]]:
        raise NotImplementedError

    def embed_one(
        self, text: str, *, timeout: float | None = None
    ) -> list[float]:
        rows = self.embed([text], timeout=timeout)
        return rows[0] if rows else []

    def embed_query(
        self, text: str, *, timeout: float | None = None
    ) -> list[float]:
        """Embed a retrieval query.  Providers may add an instruction prefix."""

        return self.embed_one(text, timeout=timeout)

    def empty_cache(self) -> None:
        """Release accelerator memory after a batch, when supported."""

        return None

    def warmup(self) -> None:
        """Optionally preload local provider state for the first request.

        The default is a no-op.  Remote/HTTP providers must never make a
        network call here: warmup runs on the background embedding thread and
        is strictly best-effort.
        """

        return None


class HashEmbeddingProvider(EmbeddingProvider):
    """Deterministic lexical hashing, useful for tests and offline demos."""

    def __init__(self, dimensions: int = 256) -> None:
        self._dimensions = max(32, int(dimensions))
        self._model = f"local-hash-{self._dimensions}"

    @property
    def model(self) -> str:
        return self._model

    @property
    def provider_name(self) -> str:
        return "hash"

    @property
    def dimensions(self) -> int:
        return self._dimensions

    def is_available(self) -> bool:
        return True

    def _features(self, text: str) -> Iterable[tuple[str, float]]:
        for token in _WORD_RE.findall((text or "").lower()):
            if len(token) < 2:
                continue
            yield f"w:{token}", 1.0
            padded = f"#{token}#"
            for index in range(len(padded) - 2):
                yield f"c:{padded[index:index + 3]}", 0.35

    def embed(
        self, texts: Sequence[str], *, timeout: float | None = None
    ) -> list[list[float]]:
        del timeout
        vectors: list[list[float]] = []
        for text in texts:
            vector = [0.0] * self._dimensions
            for feature, weight in self._features(text):
                digest = hashlib.sha256(feature.encode("utf-8")).digest()
                index = int.from_bytes(digest[:8], "big") % self._dimensions
                sign = 1.0 if digest[8] & 1 else -1.0
                vector[index] += sign * weight
            vectors.append(_normalize(vector))
        return vectors


class OpenAIEmbeddingProvider(EmbeddingProvider):
    """OpenAI-compatible ``POST /embeddings`` over urllib.

    Works with OpenAI, OpenRouter-style gateways, Ollama/LM Studio, vLLM,
    LiteLLM, and similar services.  This is deliberately dependency-free:
    the only transport is :mod:`urllib.request`.
    """

    # Keep each request small enough for gateways with modest input limits.
    MAX_BATCH = 32

    def __init__(self, config: EmbeddingConfig) -> None:
        self._config = config
        base = (config.base_url or "").rstrip("/")
        parsed = urllib.parse.urlsplit(base)
        self._config_error = ""
        if parsed.username or parsed.password:
            self._config_error = (
                "embedding_base_url must not contain credentials; "
                "use embedding_api_key_env instead"
            )
        self._endpoint = base if base.endswith("/embeddings") else f"{base}/embeddings"
        self._safe_endpoint = _safe_url(self._endpoint)
        if self._safe_endpoint == "<invalid-url>" and not self._config_error:
            self._config_error = "embedding_base_url is not a valid URL"
        self._api_key = resolve_secret_value(config.api_key_env, config.hermes_home)
        self._model = config.model
        self._dimensions = config.dimensions
        self._last_error_kind = ""

    @property
    def model(self) -> str:
        return self._model

    @property
    def provider_name(self) -> str:
        return self._config.preset or self._config.provider or "openai_compatible"

    @property
    def dimensions(self) -> int:
        return self._dimensions

    @property
    def last_error_kind(self) -> str:
        return self._last_error_kind

    def is_available(self) -> bool:
        if not self._endpoint or self._endpoint in {"/embeddings", "embeddings"}:
            return False
        if self._config_error:
            return False
        if self._config.require_key and not self._api_key:
            return False
        return True

    def _request_batch(
        self,
        texts: Sequence[str],
        *,
        timeout: float | None,
    ) -> list[list[float]]:
        payload: dict[str, Any] = {"model": self._model, "input": list(texts)}
        if self._dimensions > 0:
            payload["dimensions"] = self._dimensions
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        request = urllib.request.Request(
            self._endpoint, data=body, headers=headers, method="POST"
        )
        try:
            with _open_embedding_request(
                request, timeout=float(timeout or self._config.timeout)
            ) as response:
                raw = response.read().decode("utf-8", "replace")
        except urllib.error.HTTPError as exc:
            detail = ""
            try:
                detail = exc.read().decode("utf-8", "replace")
                parsed = json.loads(detail)
                error = parsed.get("error", {}) if isinstance(parsed, dict) else {}
                if isinstance(error, dict):
                    message = str(error.get("message") or "")
                    code = str(error.get("code") or "")
                else:
                    message, code = str(error), ""
            except (OSError, ValueError, AttributeError):
                message, code = "", ""
            self._last_error_kind = "endpoint_error"
            raise EmbeddingUnavailable(
                f"embedding HTTP {exc.code}"
                + (f" ({code})" if code else "")
                + f" from {self._safe_endpoint}: "
                + _redact_error_text(
                    message or detail or "request rejected",
                    secrets=(self._api_key,),
                )
            ) from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            self._last_error_kind = "endpoint_error"
            raise EmbeddingUnavailable(
                f"embedding request to {self._safe_endpoint} failed: "
                + _redact_error_text(
                    str(getattr(exc, "reason", exc)),
                    secrets=(self._api_key,),
                )
            ) from exc
        try:
            parsed = json.loads(raw)
            rows = parsed["data"]
            rows = sorted(rows, key=lambda row: int(row.get("index", 0)))
            vectors = [[float(value) for value in row["embedding"]] for row in rows]
        except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
            self._last_error_kind = "endpoint_error"
            raise EmbeddingUnavailable(
                "embedding response was not OpenAI-shaped: "
                + _redact_error_text(raw, 200, secrets=(self._api_key,))
            ) from exc
        if len(vectors) != len(texts):
            self._last_error_kind = "endpoint_error"
            raise EmbeddingUnavailable(
                f"embedding response returned {len(vectors)} vectors for {len(texts)} inputs"
            )
        actual = len(vectors[0]) if vectors else 0
        if actual and actual != self._dimensions:
            if self._dimensions > 0:
                logger.warning(
                    "local-memory: embedding width %s differs from configured %s",
                    actual,
                    self._dimensions,
                )
            self._dimensions = actual
        self._last_error_kind = ""
        return [_normalize(vector) for vector in vectors]

    def embed(
        self, texts: Sequence[str], *, timeout: float | None = None
    ) -> list[list[float]]:
        if not texts:
            return []
        if not self.is_available():
            if self._config_error:
                self._last_error_kind = "endpoint_error"
                raise EmbeddingUnavailable(self._config_error)
            self._last_error_kind = "missing_api_key"
            raise EmbeddingUnavailable(
                f"embedding provider {self._config.provider!r} is missing "
                "an API key"
            )
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self.MAX_BATCH):
            vectors.extend(
                self._request_batch(
                    list(texts[start : start + self.MAX_BATCH]),
                    timeout=timeout,
                )
            )
        return vectors

    def embed_query(
        self, text: str, *, timeout: float | None = None
    ) -> list[float]:
        value = f"{self._config.query_prefix}{text}" if self._config.query_prefix else text
        rows = self.embed([value], timeout=timeout)
        return rows[0] if rows else []


class LocalHFEmbeddingProvider(EmbeddingProvider):
    """In-process Hugging Face sentence-transformers embedder.

    The model is loaded lazily on the first encode so importing the provider
    (CLI, gateway startup, config validation) does not load torch or allocate
    model memory.  Qwen3-Embedding uses last-token pooling and a query prompt;
    sentence-transformers' model config already encodes both, so this class
    mainly adds device/dtype handling, locking, batching, and offline mode.
    """

    def __init__(self, config: EmbeddingConfig) -> None:
        self._config = config
        self._model_name = config.model
        self._profile = resolve_local_embedding_profile(self._model_name)
        self._configured_dimensions = int(config.dimensions or 0)
        self._native_dimensions = int(self._profile.dimensions or 0)
        target = self._configured_dimensions or self._native_dimensions
        self._dimensions = max(0, target)
        self._device = str(config.local_device or "mps").lower()
        self._dtype = str(config.local_dtype or "auto").lower()
        profile_seq = int(self._profile.max_seq_length or 0)
        configured_seq = max(128, int(config.local_max_seq_length or 1024))
        self._max_seq_length = (
            min(configured_seq, profile_seq) if profile_seq > 0 else configured_seq
        )
        self._local_files_only = bool(config.local_files_only)
        self._trust_remote_code = bool(config.local_trust_remote_code)
        self._query_plan = local_embedding_prompt_plan(
            self._profile,
            query=True,
            query_prompt_override=config.local_query_prompt,
        )
        self._document_plan = local_embedding_prompt_plan(
            self._profile, query=False
        )
        self._batch_size = max(1, int(config.local_batch_size or 8))
        self._attn_implementation = str(
            config.local_attn_implementation or "sdpa"
        ).strip()
        self._model: Any = None
        self._load_error = ""
        self._lock = threading.RLock()
        self._cache_key = (
            self._model_name,
            self._device,
            self._dtype,
            self._max_seq_length,
            self._attn_implementation,
            self._local_files_only,
            self._trust_remote_code,
        )
        # Bounded interactive lane: one daemon worker thread with at most
        # one submitted task.  MPS encode calls cannot be cancelled
        # mid-kernel, so the lane is never blocked by a caller; a busy lane
        # fails the next query fast instead of queueing behind a stuck
        # encode.  The executor is per provider instance so close() can
        # shut it down without touching the shared model cache.
        self._interactive_event = threading.Event()
        self._executor: ThreadPoolExecutor | None = None
        self._executor_lock = threading.Lock()
        self._query_lock = threading.Lock()

    def _get_executor(self) -> ThreadPoolExecutor:
        with self._executor_lock:
            if self._executor is None:
                self._executor = ThreadPoolExecutor(
                    max_workers=1,
                    thread_name_prefix="local-memory-embed-query",
                )
            return self._executor

    def interactive_active(self) -> threading.Event:
        """Event set while an interactive query is in flight or queued.

        Background backfill checks this between batches and pauses early so
        interactive turns are not starved; remaining vectors resume on the
        next backfill pass.
        """

        return self._interactive_event

    def close(self) -> None:
        # Idempotent: only the executor is shut down.  The shared HF model
        # cache (_HF_MODEL_CACHE) intentionally keeps its model and lock so
        # other provider instances and later sessions do not reload torch.
        with self._executor_lock:
            executor = self._executor
            self._executor = None
        if executor is not None:
            executor.shutdown(wait=False, cancel_futures=True)

    @property
    def model(self) -> str:
        return self._model_name

    @property
    def provider_name(self) -> str:
        return "huggingface"

    @property
    def dimensions(self) -> int:
        return self._dimensions

    @property
    def loaded(self) -> bool:
        return self._model is not None or self._cache_key in _HF_MODEL_CACHE

    def is_available(self) -> bool:
        # Check without importing torch: importing it at CLI startup is exactly
        # what lazy loading is meant to avoid.
        return all(
            importlib.util.find_spec(name) is not None
            for name in _LOCAL_EMBEDDING_MODULES
        )

    def warmup(self) -> None:
        """Load cached local weights without encoding text or using network.

        Only runs when ``embedding_local_files_only`` is enabled: an online
        model download stays opt-in and must never be triggered by a
        background startup path.  The load costs the same as the first cold
        encode but happens on the background backfill thread, so the first
        interactive recall is already warm.  Exceptions propagate to the
        caller, which logs them without failing recall or backfill.
        """

        if not self._local_files_only:
            logger.debug(
                "local-memory: skipping embedding warmup for %s because "
                "online model loading is enabled",
                self._model_name,
            )
            return
        self._ensure_model()

    @property
    def profile(self) -> LocalEmbeddingProfile:
        return self._profile

    def _resolve_dtype(self, device: str) -> str:
        requested = str(self._dtype or "auto").strip().lower()
        if requested in {"", "auto", "default"}:
            if device == "cpu":
                return "float32"
            if device == "mps":
                return "float16" if self._profile.float16_safe else "bfloat16"
            return "bfloat16"
        return requested

    def _torch_dtype(self) -> Any:
        import torch

        if self._dtype in {"float16", "fp16", "half"}:
            return torch.float16
        if self._dtype in {"bfloat16", "bf16"}:
            return torch.bfloat16
        return torch.float32

    def _ensure_model(self) -> Any:
        if self._model is not None:
            return self._model
        with _HF_MODEL_CACHE_LOCK:
            cached = _HF_MODEL_CACHE.get(self._cache_key)
            if cached is not None:
                self._model, self._lock = cached
                return self._model
            if not self.is_available():
                raise EmbeddingUnavailable(
                    "local Hugging Face embeddings need the optional "
                    f"'{_OPTIONAL_LOCAL_EMBEDDINGS_EXTRA}' extra "
                    "(torch, transformers, sentence-transformers) installed in "
                    "the environment running Hermes"
                )
            os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
            os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
            try:
                import torch
                from sentence_transformers import SentenceTransformer
                try:
                    from transformers.utils import logging as hf_logging

                    hf_logging.disable_progress_bar()
                    hf_logging.set_verbosity_error()
                except Exception:
                    pass
            except Exception as exc:
                raise EmbeddingUnavailable(
                    f"local embedding imports failed: {exc}"
                ) from exc

            device = self._device
            if device == "mps" and not torch.backends.mps.is_available():
                device = "cpu"
            self._dtype = self._resolve_dtype(device)
            model_kwargs: dict[str, Any] = {
                "torch_dtype": self._torch_dtype(),
            }
            if self._attn_implementation:
                model_kwargs["attn_implementation"] = self._attn_implementation
            load_kwargs: dict[str, Any] = {
                "device": device,
                "model_kwargs": model_kwargs,
                "local_files_only": self._local_files_only,
                "trust_remote_code": self._trust_remote_code,
            }
            try:
                model = SentenceTransformer(
                    self._model_name,
                    processor_kwargs={"padding_side": "left"},
                    **load_kwargs,
                )
            except TypeError:
                # Older sentence-transformers versions use tokenizer_kwargs
                # and may not accept local_files_only/trust_remote_code.
                load_kwargs.pop("local_files_only", None)
                load_kwargs.pop("trust_remote_code", None)
                model = SentenceTransformer(
                    self._model_name,
                    tokenizer_kwargs={"padding_side": "left"},
                    **load_kwargs,
                )
            except Exception as exc:
                self._load_error = str(exc)
                raise EmbeddingUnavailable(
                    f"could not load local embedding model {self._model_name}: {exc}"
                ) from exc
            try:
                model.max_seq_length = min(
                    int(getattr(model, "max_seq_length", self._max_seq_length) or self._max_seq_length),
                    self._max_seq_length,
                )
                tokenizer = getattr(model, "tokenizer", None)
                if tokenizer is not None:
                    tokenizer.padding_side = "left"
                model.eval()
                get_dimension = (
                    getattr(model, "get_embedding_dimension", None)
                    or getattr(model, "get_sentence_embedding_dimension", None)
                )
                dimension = int(
                    (get_dimension() if callable(get_dimension) else 0)
                    or self._native_dimensions
                    or self._dimensions
                )
                if dimension:
                    self._native_dimensions = dimension
                    target = self._configured_dimensions
                    if target <= 0:
                        target = dimension
                    elif self._profile.supports_mrl and target < dimension:
                        target = target
                    else:
                        if target != dimension:
                            logger.info(
                                "local-memory: %s native dimension %s overrides "
                                "configured %s (model is not MRL-truncatable)",
                                self._model_name,
                                dimension,
                                target,
                            )
                        target = dimension
                    self._dimensions = max(0, target)
            except Exception:
                logger.debug("local-memory: could not inspect local model", exc_info=True)
            model_lock = threading.RLock()
            self._model = model
            self._lock = model_lock
            _HF_MODEL_CACHE[self._cache_key] = (model, model_lock)
            logger.info(
                "local-memory: loaded local embedding model %s on %s (%s, max_seq=%s)",
                self._model_name,
                device,
                self._dtype,
                self._max_seq_length,
            )
            return model

    def _call_model_encode(
        self,
        model: Any,
        texts: Sequence[str],
        *,
        prompt_name: str,
        query: bool,
        fallback_prefix: str,
        original_texts: Sequence[str],
    ) -> Any:
        """Call the ST model with an optional named prompt and safe fallbacks."""

        kwargs: dict[str, Any] = {
            "batch_size": 1 if query else self._batch_size,
            "normalize_embeddings": True,
            "show_progress_bar": False,
            "convert_to_numpy": True,
        }
        if prompt_name:
            try:
                return model.encode(
                    list(texts), prompt_name=prompt_name, **kwargs
                )
            except (AttributeError, KeyError, TypeError, ValueError):
                # Fake/legacy models and revisions without prompt metadata.
                legacy_name = "encode_query" if query else "encode_document"
                legacy = getattr(model, legacy_name, None)
                if callable(legacy) and prompt_name in {"query", "document"}:
                    return legacy(list(texts), **kwargs)
                if fallback_prefix:
                    prefixed = [
                        f"{fallback_prefix}{text}" for text in original_texts
                    ]
                    return model.encode(prefixed, **kwargs)
                return model.encode(list(texts), **kwargs)
        try:
            return model.encode(list(texts), **kwargs)
        except AttributeError:
            legacy_name = "encode_query" if query else "encode_document"
            legacy = getattr(model, legacy_name, None)
            if callable(legacy):
                return legacy(list(texts), **kwargs)
            raise

    def _encode(
        self,
        texts: Sequence[str],
        *,
        query: bool,
    ) -> list[list[float]]:
        if not texts:
            return []
        model = self._ensure_model()
        try:
            import torch

            inference = torch.inference_mode()
        except Exception:
            inference = contextlib.nullcontext()

        with self._lock, inference:
            plan = self._query_plan if query else self._document_plan
            payload = list(texts)
            if plan.prefix:
                payload = [f"{plan.prefix}{text}" for text in payload]
            vectors = self._call_model_encode(
                model,
                payload,
                prompt_name=plan.prompt_name,
                query=query,
                fallback_prefix=plan.fallback_prefix,
                original_texts=list(texts),
            )
        result: list[list[float]] = []
        target_dimensions = int(self._dimensions or 0)
        for vector in vectors:
            values = vector.tolist() if hasattr(vector, "tolist") else list(vector)
            if target_dimensions > 0 and len(values) > target_dimensions:
                values = values[:target_dimensions]
            result.append(_normalize(values))
        return result

    def empty_cache(self) -> None:
        try:
            import torch

            if torch.backends.mps.is_available():
                torch.mps.empty_cache()
        except Exception:
            pass

    def embed(
        self, texts: Sequence[str], *, timeout: float | None = None
    ) -> list[list[float]]:
        del timeout
        return self._encode(texts, query=False)

    def embed_query(
        self, text: str, *, timeout: float | None = None
    ) -> list[float]:
        key_text = str(text or "").strip()
        if not key_text:
            return []
        cache_key = (
            self._cache_key,
            self._query_plan,
            self._dimensions,
            self._trust_remote_code,
            key_text,
        )
        with _HF_QUERY_CACHE_LOCK:
            cached = _HF_QUERY_CACHE.get(cache_key)
            if cached is not None:
                _HF_QUERY_CACHE.move_to_end(cache_key)
                return list(cached)
        deadline = float(timeout if timeout is not None else self._config.timeout)
        if deadline <= 0:
            raise EmbeddingTimeoutError("query embed deadline is non-positive")
        rows = self._run_interactive(lambda: self._encode([text], query=True), deadline)
        vector = rows[0] if rows else []
        if vector:
            with _HF_QUERY_CACHE_LOCK:
                _HF_QUERY_CACHE[cache_key] = list(vector)
                _HF_QUERY_CACHE.move_to_end(cache_key)
                while len(_HF_QUERY_CACHE) > _QUERY_CACHE_ENTRIES:
                    _HF_QUERY_CACHE.popitem(last=False)
        return vector

    def _run_interactive(
        self, fn: Callable[[], list[list[float]]], timeout: float
    ) -> list[list[float]]:
        """Run one encode on the bounded lane with a wall-clock deadline.

        The caller never holds the model lock or the lifecycle lock; it
        waits on a future.  If the lane is busy or the deadline passes the
        call raises EmbeddingTimeoutError and the caller falls back to
        lexical recall.  The in-flight encode is left to finish in the
        background (MPS kernels cannot be cancelled); its result is simply
        not used.
        """

        self._interactive_event.set()
        acquired = False
        try:
            acquired = self._query_lock.acquire(blocking=False)
            if not acquired:
                raise EmbeddingTimeoutError(
                    "interactive embedding lane is busy; falling back to lexical recall"
                )
            executor = self._get_executor()
            future = executor.submit(fn)
            try:
                return future.result(timeout=timeout)
            except FuturesTimeoutError as exc:
                future.cancel()
                raise EmbeddingTimeoutError(
                    f"interactive embedding exceeded {timeout:.1f}s deadline"
                ) from exc
        finally:
            if acquired:
                self._query_lock.release()
            self._interactive_event.clear()


class BytePlusEmbeddingProvider(EmbeddingProvider):
    """BytePlus ModelArk multimodal embeddings (Skylark).

    Ark does not expose the standard OpenAI ``/embeddings`` shape.  Each
    request accepts one mixed-modality input list and returns exactly one
    vector, so a batch of N texts is N requests.  Requests are fanned out with
    a small thread pool; Ark's published RPM limit is high enough for a
    personal memory store.
    """

    _SUPPORTED_DIMENSIONS = frozenset({1024, 2048})

    def __init__(self, config: EmbeddingConfig) -> None:
        self._config = config
        base = (config.base_url or "https://ark.ap-southeast.bytepluses.com/api/v3").rstrip("/")
        if base.endswith("/embeddings/multimodal"):
            self._endpoint = base
        else:
            self._endpoint = f"{base}/embeddings/multimodal"
        self._model = config.model
        self._dimensions = (
            config.dimensions
            if config.dimensions in self._SUPPORTED_DIMENSIONS
            else 1024
        )
        self._timeout = config.timeout
        self._concurrency = max(1, min(8, int(config.concurrency)))
        self._query_instruction = str(config.query_instruction or "").strip()
        self._corpus_instruction = str(config.corpus_instruction or "").strip()
        self._target_modality = str(
            config.instruction_target_modality or "text"
        ).strip() or "text"
        self._disabled = False
        self._disabled_reason = ""

    @property
    def model(self) -> str:
        return self._model

    @property
    def provider_name(self) -> str:
        return "byteplus"

    @property
    def dimensions(self) -> int:
        return self._dimensions

    @property
    def api_key(self) -> str:
        return resolve_secret_value(
            self._config.api_key_env,
            self._config.hermes_home,
        )

    def is_available(self) -> bool:
        return bool(self._endpoint and self.api_key and not self._disabled)

    def _instructions(self, instruction: str) -> str:
        value = str(instruction or "").strip()
        if not value:
            return ""
        return (
            f"Target_modality: {self._target_modality}.\n"
            f"Instruction:{value}\nQuery:"
        )

    def _request(
        self,
        text: str,
        *,
        instruction: str = "",
        timeout: float | None = None,
    ) -> list[float]:
        if not self.is_available():
            reason = self._disabled_reason or "missing API key"
            raise EmbeddingUnavailable(f"byteplus embeddings unavailable: {reason}")
        payload: dict[str, Any] = {
            "model": self._model,
            "encoding_format": "float",
            "dimensions": self._dimensions,
            "input": [{"type": "text", "text": text}],
        }
        instructions = self._instructions(instruction)
        if instructions:
            payload["instructions"] = instructions
        request = urllib.request.Request(
            self._endpoint,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        try:
            with _open_embedding_request(
                request, timeout=float(timeout or self._timeout)
            ) as response:
                body = response.read().decode("utf-8", "replace")
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", "replace")
            try:
                error = json.loads(detail).get("error", {})
                code = str(error.get("code") or "")
                message = str(error.get("message") or detail)
            except (ValueError, AttributeError):
                code, message = "", detail
            if "ModelNotOpen" in code or "not activated" in message:
                self._disabled = True
                self._disabled_reason = (
                    "model is not activated in the Ark console; activate "
                    f"{self._model} and restart"
                )
            raise EmbeddingUnavailable(
                f"byteplus embeddings HTTP {exc.code}"
                + (f" ({code})" if code else "")
                + f": {_redact_error_text(message, secrets=(self.api_key,))}"
            ) from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise EmbeddingUnavailable(
                "byteplus embedding request failed: "
                + _redact_error_text(
                    str(getattr(exc, "reason", exc)),
                    secrets=(self.api_key,),
                )
            ) from exc
        try:
            parsed = json.loads(body)
            data = parsed.get("data")
            if isinstance(data, dict):
                vector = data.get("embedding")
            elif isinstance(data, list) and data:
                vector = data[0].get("embedding")
            else:
                vector = None
            if not isinstance(vector, list) or not vector:
                raise ValueError("missing data.embedding")
            values = [float(value) for value in vector]
        except (ValueError, TypeError, AttributeError) as exc:
            raise EmbeddingUnavailable(
                f"byteplus embedding response was not recognized: {body[:300]!r}"
            ) from exc
        if values and len(values) != self._dimensions:
            self._dimensions = len(values)
        return _normalize(values)

    def embed(
        self, texts: Sequence[str], *, timeout: float | None = None
    ) -> list[list[float]]:
        if not texts:
            return []
        workers = min(self._concurrency, len(texts))
        if workers <= 1:
            return [
                self._request(
                    text,
                    instruction=self._corpus_instruction,
                    timeout=timeout,
                )
                for text in texts
            ]
        with ThreadPoolExecutor(max_workers=workers) as pool:
            return list(
                pool.map(
                    lambda text: self._request(
                        text,
                        instruction=self._corpus_instruction,
                        timeout=timeout,
                    ),
                    texts,
                )
            )

    def embed_query(
        self, text: str, *, timeout: float | None = None
    ) -> list[float]:
        return self._request(
            text,
            instruction=self._query_instruction,
            timeout=timeout,
        )


def _sanitize_embedding_text(text: Any) -> str:
    """Redact before any text reaches an embedding provider."""

    try:
        try:
            from .store import redact_for_storage
        except ImportError:
            from core.store import redact_for_storage
        return redact_for_storage(text, field="embedding text")
    except ValueError:
        return ""
    except Exception:
        # During unusual import orders, fail closed rather than risk sending
        # raw text to a remote provider.
        return ""


class CachedEmbedder(EmbeddingProvider):
    """Small LRU wrapper for query embeddings."""

    def __init__(self, provider: EmbeddingProvider, max_entries: int = 128) -> None:
        self._provider = provider
        self._max_entries = max(8, int(max_entries))
        self._cache: OrderedDict[Any, list[float]] = OrderedDict()
        self._lock = threading.Lock()

    @property
    def model(self) -> str:
        return self._provider.model

    @property
    def provider_name(self) -> str:
        return self._provider.provider_name

    @property
    def dimensions(self) -> int:
        return self._provider.dimensions

    @property
    def loaded(self) -> bool:
        return bool(getattr(self._provider, "loaded", True))

    def is_available(self) -> bool:
        return self._provider.is_available()

    def embed(
        self, texts: Sequence[str], *, timeout: float | None = None
    ) -> list[list[float]]:
        safe_texts = [_sanitize_embedding_text(text) for text in texts]
        if not any(safe_texts):
            return []
        return self._provider.embed(safe_texts, timeout=timeout)

    def _embed_cached(
        self,
        kind: str,
        text: str,
        *,
        timeout: float | None = None,
    ) -> list[float]:
        key = _sanitize_embedding_text(text).strip()
        if not key:
            return []
        cache_key = (kind, key)
        with self._lock:
            cached = self._cache.get(cache_key)
            if cached is not None:
                self._cache.move_to_end(cache_key)
                return cached
        if kind == "query":
            embed_query = getattr(self._provider, "embed_query", None)
            vector = (
                embed_query(key, timeout=timeout)
                if embed_query is not None
                else self._provider.embed_one(key, timeout=timeout)
            )
        else:
            vector = self._provider.embed_one(key, timeout=timeout)
        if vector:
            with self._lock:
                self._cache[cache_key] = vector
                self._cache.move_to_end(cache_key)
                while len(self._cache) > self._max_entries:
                    self._cache.popitem(last=False)
        return vector

    def embed_one(
        self, text: str, *, timeout: float | None = None
    ) -> list[float]:
        return self._embed_cached("document", text, timeout=timeout)

    def embed_query(
        self, text: str, *, timeout: float | None = None
    ) -> list[float]:
        return self._embed_cached("query", text, timeout=timeout)

    def empty_cache(self) -> None:
        empty = getattr(self._provider, "empty_cache", None)
        if empty is not None:
            empty()

    def warmup(self) -> Any:
        """Delegate to the wrapped provider's warmup when it has one."""

        warmup = getattr(self._provider, "warmup", None)
        if warmup is None:
            return None
        return warmup()

    def interactive_active(self) -> threading.Event:
        getter = getattr(self._provider, "interactive_active", None)
        if getter is not None:
            return getter()
        return threading.Event()

    def close(self) -> None:
        closer = getattr(self._provider, "close", None)
        if closer is not None:
            closer()


def build_embedder(
    config: dict[str, Any],
    *,
    hermes_home: str | Path | None = None,
) -> EmbeddingProvider | None:
    """Build an embedder from the provider's JSON config, or ``None``."""
    parsed = EmbeddingConfig.from_config(config, hermes_home=hermes_home)
    if not parsed.enabled:
        return None
    provider_name = parsed.provider
    if provider_name in {"hash", "local-hash"}:
        return CachedEmbedder(HashEmbeddingProvider(parsed.dimensions or 256))
    if provider_name in {"byteplus", "modelark", "ark", "byteplus-multimodal"}:
        provider = BytePlusEmbeddingProvider(parsed)
        if not provider.is_available():
            logger.warning(
                "local-memory: semantic recall is enabled but BytePlus embeddings "
                "are unavailable (set the configured API-key environment "
                "variable, and activate %s in the Ark console)",
                parsed.model,
            )
            return None
        return CachedEmbedder(provider)
    if provider_name in {"huggingface", "local_hf", "local-hf", "qwen", "qwen3"}:
        provider = LocalHFEmbeddingProvider(parsed)
        if not provider.is_available():
            logger.warning(
                "local-memory: local Hugging Face embeddings are configured but "
                "the optional '%s' extra is missing (torch, transformers, "
                "sentence-transformers); install it in the environment running "
                "Hermes or switch to FTS5/BYOK",
                _OPTIONAL_LOCAL_EMBEDDINGS_EXTRA,
            )
            return None
        return CachedEmbedder(provider, max_entries=_QUERY_CACHE_ENTRIES)
    if provider_name in {
        "openai",
        "openai-compatible",
        "openai_compatible",
        "ollama",
        "lmstudio",
        "vllm",
        "openrouter",
        "jina",
        "voyage",
        "gemini",
        "custom",
    }:
        provider = OpenAIEmbeddingProvider(parsed)
        if not provider.is_available():
            logger.warning(
                "local-memory: semantic recall is enabled but embedding provider %r "
                "is unavailable (set the configured API-key environment "
                "variable or change embedding_provider)",
                provider_name,
            )
            return None
        return CachedEmbedder(provider)
    logger.warning("local-memory: unknown embedding provider %r", provider_name)
    return None


def embedding_index_coverage(
    connection: sqlite3.Connection,
    model: str,
    *,
    provider: str = "",
    now: str = "",
) -> dict[str, Any]:
    """Return model-aware vector coverage without loading an embedding model.

    Coverage is measured against the same rows that ``EmbeddingIndex.backfill``
    indexes: active facts (including future time-bound facts, excluding expired
    and retired ones) plus session summaries.  Counting all embedding rows
    (including orphans and vectors for a previous model) hides the exact drift
    that a model swap creates, so the two totals are kept separate.

    Semantic-off mode (``model == ""``) always reports ``coverage`` 0.0 and
    ``coverage_status == "semantic_off"``: stored vectors belong to inactive
    models and are reported separately as ``inactive_vectors``.  They remain in
    the database until an explicit prune.
    """

    active_model = str(model or "")
    current = str(now or utc_now())
    semantic_off = not active_model
    result: dict[str, Any] = {
        "available": False,
        "model": active_model,
        "provider": str(provider or ""),
        "coverage_status": "semantic_off" if semantic_off else "unavailable",
        "facts_total": 0,
        "fact_vectors": 0,
        "summaries_total": 0,
        "summary_vectors": 0,
        "eligible_total": 0,
        "embedded_total": 0,
        "coverage": 0.0,
        "fact_coverage": 0.0,
        "summary_coverage": 0.0,
        "complete": False,
        "models": [],
        "stale_models": [],
        "active_vectors": 0,
        "inactive_vectors": 0,
        "stale_vectors": 0,
        "total_vectors": 0,
    }

    def table_exists(name: str) -> bool:
        try:
            row = connection.execute(
                "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?",
                (name,),
            ).fetchone()
        except sqlite3.Error:
            return False
        return row is not None

    def scalar(sql: str, params: tuple[Any, ...] = ()) -> int:
        try:
            row = connection.execute(sql, params).fetchone()
        except sqlite3.Error:
            return 0
        return int(row[0] or 0) if row is not None else 0

    if not table_exists("embeddings"):
        return result
    result["available"] = True

    if table_exists("facts"):
        result["facts_total"] = scalar(
            f"SELECT COUNT(*) FROM facts f WHERE {active_fact_sql('f')}",
            (current,),
        )
        if not semantic_off:
            result["fact_vectors"] = scalar(
                "SELECT COUNT(DISTINCT e.owner_id) FROM embeddings e "
                "JOIN facts f ON CAST(f.id AS TEXT) = e.owner_id "
                "WHERE e.owner_type = 'fact' AND e.model = ? "
                f"AND {active_fact_sql('f')}",
                (active_model, current),
            )
    if table_exists("session_summaries"):
        result["summaries_total"] = scalar(
            "SELECT COUNT(*) FROM session_summaries"
        )
        if not semantic_off:
            result["summary_vectors"] = scalar(
                "SELECT COUNT(DISTINCT e.owner_id) FROM embeddings e "
                "JOIN session_summaries s ON s.session_id = e.owner_id "
                "WHERE e.owner_type = 'summary' AND e.model = ?",
                (active_model,),
            )

    eligible = int(result["facts_total"]) + int(result["summaries_total"])
    embedded = int(result["fact_vectors"]) + int(result["summary_vectors"])
    result["eligible_total"] = eligible
    result["embedded_total"] = embedded
    if semantic_off:
        result["coverage"] = 0.0
        result["fact_coverage"] = 0.0
        result["summary_coverage"] = 0.0
        result["complete"] = False
        result["coverage_status"] = "semantic_off"
    else:
        result["coverage"] = round(embedded / eligible, 4) if eligible else 0.0
        result["fact_coverage"] = (
            round(result["fact_vectors"] / result["facts_total"], 4)
            if result["facts_total"]
            else 0.0
        )
        result["summary_coverage"] = (
            round(result["summary_vectors"] / result["summaries_total"], 4)
            if result["summaries_total"]
            else 0.0
        )
        result["complete"] = eligible == 0 or embedded >= eligible
        if eligible == 0:
            result["coverage_status"] = "empty"
        elif result["complete"]:
            result["coverage_status"] = "complete"
        else:
            result["coverage_status"] = "partial"

    by_model: dict[str, dict[str, int]] = {}
    try:
        rows = connection.execute(
            "SELECT COALESCE(model, ''), owner_type, COUNT(*) "
            "FROM embeddings GROUP BY COALESCE(model, ''), owner_type"
        ).fetchall()
    except sqlite3.Error:
        rows = []
    for row in rows:
        name = str(row[0] or "")
        owner_type = str(row[1] or "")
        count = int(row[2] or 0)
        item = by_model.setdefault(
            name, {"model": name, "total": 0, "facts": 0, "summaries": 0, "other": 0}
        )
        item["total"] += count
        if owner_type == "fact":
            item["facts"] += count
        elif owner_type == "summary":
            item["summaries"] += count
        else:
            item["other"] += count
    models = sorted(
        by_model.values(), key=lambda item: (-item["total"], item["model"])
    )
    for item in models:
        item["active"] = bool(active_model) and item["model"] == active_model
    result["models"] = models
    result["total_vectors"] = sum(int(item["total"]) for item in models)
    result["active_vectors"] = sum(
        int(item["total"]) for item in models if item["active"]
    )
    result["inactive_vectors"] = sum(
        int(item["total"]) for item in models if not item["active"]
    )
    if active_model:
        result["stale_models"] = [
            item for item in models if item["model"] != active_model
        ]
        result["stale_vectors"] = result["inactive_vectors"]
    else:
        result["stale_models"] = []
        result["stale_vectors"] = 0
    return result


def chunk_embedding_coverage(
    connection: sqlite3.Connection,
    model: str,
) -> dict[str, Any]:
    """Return model-aware coverage for inline turn-chunk vectors.

    Turn chunks keep one inline embedding per row (not in the shared
    ``embeddings`` table), so a model switch leaves old-model blobs behind
    until the chunk is re-embedded.  This read-only helper makes that drift
    visible to ``stats``, ``doctor``, and ``compact`` without loading a model.
    """

    active_model = str(model or "")
    semantic_off = not active_model
    result: dict[str, Any] = {
        "available": False,
        "model": active_model,
        "coverage_status": "semantic_off" if semantic_off else "unavailable",
        "total": 0,
        "current_vectors": 0,
        "missing": 0,
        "inactive_vectors": 0,
        "stale_vectors": 0,
        "coverage": 0.0,
        "complete": False,
        "models": [],
    }
    try:
        row = connection.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' "
            "AND name = 'event_chunks'"
        ).fetchone()
    except sqlite3.Error:
        return result
    if row is None:
        return result
    result["available"] = True

    def scalar(sql: str, params: tuple[Any, ...] = ()) -> int:
        try:
            found = connection.execute(sql, params).fetchone()
        except sqlite3.Error:
            return 0
        return int(found[0] or 0) if found is not None else 0

    result["total"] = scalar("SELECT COUNT(*) FROM event_chunks")
    result["missing"] = scalar(
        "SELECT COUNT(*) FROM event_chunks WHERE embedding IS NULL"
    )
    total = int(result["total"])
    non_null = max(0, total - int(result["missing"]))
    if not semantic_off:
        result["current_vectors"] = scalar(
            "SELECT COUNT(*) FROM event_chunks "
            "WHERE embedding IS NOT NULL AND embedding_model = ?",
            (active_model,),
        )
        result["inactive_vectors"] = max(
            0, non_null - int(result["current_vectors"])
        )
        result["stale_vectors"] = result["inactive_vectors"]
        result["coverage"] = (
            round(int(result["current_vectors"]) / total, 4) if total else 0.0
        )
        result["complete"] = bool(
            total == 0
            or (result["missing"] == 0 and result["stale_vectors"] == 0)
        )
        if total == 0:
            result["coverage_status"] = "empty"
        elif result["complete"]:
            result["coverage_status"] = "complete"
        else:
            result["coverage_status"] = "partial"
    else:
        result["current_vectors"] = 0
        result["inactive_vectors"] = non_null
        result["stale_vectors"] = 0
        result["coverage"] = 0.0
        result["complete"] = False
        result["coverage_status"] = "semantic_off"
    try:
        rows = connection.execute(
            "SELECT COALESCE(embedding_model, ''), embedding_dim, COUNT(*) "
            "FROM event_chunks WHERE embedding IS NOT NULL "
            "GROUP BY COALESCE(embedding_model, ''), embedding_dim"
        ).fetchall()
    except sqlite3.Error:
        rows = []
    result["models"] = sorted(
        (
            {
                "model": str(row[0] or ""),
                "dimensions": int(row[1] or 0),
                "vectors": int(row[2] or 0),
                "active": bool(active_model) and str(row[0] or "") == active_model,
            }
            for row in rows
        ),
        key=lambda item: (-item["vectors"], item["model"]),
    )
    return result


def _normalize(vector: Sequence[float]) -> list[float]:
    values = [float(value) for value in vector]
    norm = math.sqrt(sum(value * value for value in values))
    if norm <= 0.0:
        return values
    return [value / norm for value in values]


# Below this many rows the NumPy import/marshalling cost is not worth it; the
# scalar path is already fast for tiny corpora (and keeps "no numpy" installs
# working unchanged).
_NUMPY_SCORE_MIN_ROWS = 32
# Tiny tables stay on the historical SQL fetch path so existing scalar parity
# and fallback behavior remain untouched; larger tables get the cache.
_VECTOR_CACHE_MIN_ROWS = 64
EMBEDDING_CACHE_MAX_ROWS = 50_000
EMBEDDING_CACHE_MAX_BYTES = 64 * 1024 * 1024


def pack_vector(vector: Sequence[float]) -> bytes:
    return array("f", (float(value) for value in vector)).tobytes()


def unpack_vector(blob: bytes, dim: int | None = None) -> list[float]:
    return decode_vector_list(blob, dim)


def cosine(left: Sequence[float], right: Sequence[float]) -> float:
    if not left or not right or len(left) != len(right):
        return 0.0
    dot = 0.0
    left_norm = 0.0
    right_norm = 0.0
    for a, b in zip(left, right, strict=False):
        dot += a * b
        left_norm += a * a
        right_norm += b * b
    if left_norm <= 0.0 or right_norm <= 0.0:
        return 0.0
    return dot / math.sqrt(left_norm * right_norm)


class EmbeddingIndex:
    """SQLite-backed vector storage for facts and session summaries.

    One short-lived instance is owned by the memory provider.  It uses its own
    connection because the provider already has two (facts and sessions);
    SQLite WAL keeps readers concurrent.
    """

    def __init__(
        self,
        db_path: str | Path,
        embedder: EmbeddingProvider,
        *,
        vector_format: str = VECTOR_FORMAT_FLOAT32,
    ) -> None:
        self.db_path = Path(db_path).expanduser()
        if not self.db_path.is_absolute():
            self.db_path = self.db_path.resolve()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._embedder = embedder
        self.vector_format = normalize_vector_format(vector_format)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(
            str(self.db_path), check_same_thread=False, timeout=5.0
        )
        try:
            self._conn.row_factory = sqlite3.Row
            try:
                from .store import configure_connection
            except ImportError:  # direct import from the plugin directory
                from core.store import configure_connection

            configure_connection(self._conn)
            with self._lock, self._conn:
                self._conn.executescript(EMBEDDING_TABLE_SQL)
                try:
                    self._conn.execute(
                        "INSERT OR IGNORE INTO meta (key, value) VALUES (?, ?)",
                        (EMBEDDING_CACHE_EPOCH_KEY, "0"),
                    )
                except sqlite3.Error:
                    pass
            self._vector_cache = VectorMatrixCache(
                self._conn,
                name="embeddings",
                lock=self._lock,
                max_rows=EMBEDDING_CACHE_MAX_ROWS,
                max_bytes=EMBEDDING_CACHE_MAX_BYTES,
                change_token=self._embedding_cache_epoch,
            )
            self._dimension_mismatch = False
            self._model_changed = False
            self._provider_changed = False
            self._mismatch_details: dict[str, Any] = {}
            self._refresh_dimension_state()
            # Existing v1.17.0 databases have vectors but no fingerprint rows.
            # If the stored width already matches the active provider, adopt the
            # fingerprint instead of waiting for the next backfill/reindex.
            if (
                not self._dimension_mismatch
                and int(self.dimensions or 0) > 0
                and self._stored_dimension() == int(self.dimensions or 0)
                and (
                    not self._get_meta("embedding_index_model")
                    or int(self._get_meta("embedding_index_dimensions", "0") or 0) == 0
                )
            ):
                self.refresh_fingerprint()
        except BaseException:
            try:
                self._conn.close()
            except Exception:
                pass
            raise

    @property
    def model(self) -> str:
        return self._embedder.model

    @property
    def provider_name(self) -> str:
        return self._embedder.provider_name

    @property
    def dimensions(self) -> int:
        return self._embedder.dimensions

    @property
    def dimension_mismatch(self) -> bool:
        return bool(self._dimension_mismatch)

    @property
    def model_changed(self) -> bool:
        """True when the active model differs from the last index fingerprint."""

        return bool(self._model_changed)

    @property
    def provider_changed(self) -> bool:
        """True when the active provider differs from the last index fingerprint."""

        return bool(self._provider_changed)

    def coverage(self) -> dict[str, Any]:
        """Return model-aware fact/summary coverage without an embedding call."""

        return embedding_index_coverage(
            self._conn, self.model, provider=self.provider_name
        )

    def _get_meta(self, key: str, default: str = "") -> str:
        try:
            row = self._conn.execute(
                "SELECT value FROM meta WHERE key = ?", (str(key),)
            ).fetchone()
        except sqlite3.Error:
            return default
        return str(row["value"]) if row is not None else default

    def _embedding_cache_epoch(self) -> str:
        return self._get_meta(EMBEDDING_CACHE_EPOCH_KEY, "")

    def _set_meta(self, key: str, value: Any) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT INTO meta (key, value) VALUES (?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (str(key), str(value)),
            )

    def _delete_meta(self, key: str) -> None:
        with self._lock, self._conn:
            self._conn.execute("DELETE FROM meta WHERE key = ?", (str(key),))

    def _stored_dimension(self) -> int:
        try:
            row = self._conn.execute(
                "SELECT dim FROM embeddings WHERE model = ? LIMIT 1",
                (self.model,),
            ).fetchone()
        except sqlite3.Error:
            return 0
        return int(row["dim"]) if row is not None else 0

    def _refresh_dimension_state(self) -> None:
        expected = int(self.dimensions or 0)
        stored = self._stored_dimension()
        meta_model = self._get_meta("embedding_index_model", "")
        meta_provider = self._get_meta("embedding_index_provider", "")
        try:
            meta_dim = int(self._get_meta("embedding_index_dimensions", "0") or 0)
        except ValueError:
            meta_dim = 0
        mismatch = False
        reason = ""
        model_changed = bool(meta_model and meta_model != self.model)
        provider_changed = bool(
            meta_provider and meta_provider != self.provider_name
        )
        if expected > 0 and stored > 0 and expected != stored:
            mismatch = True
            reason = "stored vectors have a different width"
        elif (
            expected > 0
            and meta_dim > 0
            and meta_model == self.model
            and meta_dim != expected
        ):
            mismatch = True
            reason = "embedding metadata has a different width"
        self._dimension_mismatch = mismatch
        self._model_changed = model_changed
        self._provider_changed = provider_changed
        self._mismatch_details = {
            "dimension_mismatch": mismatch,
            "model_changed": model_changed,
            "provider_changed": provider_changed,
            "reason": reason,
            "provider": self.provider_name,
            "configured_provider": meta_provider,
            "model": self.model,
            "configured_model": meta_model,
            "configured_dimensions": expected,
            "stored_dimensions": stored or meta_dim,
            "meta_model": meta_model,
        }
        if mismatch:
            logger.warning(
                "local-memory: embedding dimension mismatch for %s: "
                "configured=%s stored=%s; vector recall disabled until reindex",
                self.model,
                expected,
                stored or meta_dim,
            )
        elif model_changed:
            logger.warning(
                "local-memory: embedding model changed from %s to %s; "
                "vectors for the previous model are ignored until backfill "
                "coverage is complete",
                meta_model,
                self.model,
            )

    def refresh_fingerprint(self) -> dict[str, Any]:
        self._set_meta("embedding_index_provider", self.provider_name)
        self._set_meta("embedding_index_model", self.model)
        self._set_meta("embedding_index_dimensions", int(self.dimensions or 0))
        self._set_meta(
            "embedding_index_updated_at",
            datetime.now(timezone.utc).isoformat(timespec="seconds"),
        )
        self._refresh_dimension_state()
        return self.fingerprint()

    def fingerprint(self) -> dict[str, Any]:
        return {
            "provider": self.provider_name,
            "model": self.model,
            "dimensions": int(self.dimensions or 0),
            "dimension_mismatch": self.dimension_mismatch,
            "model_changed": self.model_changed,
            "provider_changed": self.provider_changed,
            **self._mismatch_details,
        }

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def vector_cache_stats(self) -> dict[str, Any]:
        """Return in-memory vector cache counters (diagnostics/tests)."""

        return self._vector_cache.stats()

    def warmup(self) -> Any:
        """Preload the embedder's local state; no-op without a warmup hook."""

        warmup = getattr(self._embedder, "warmup", None)
        if warmup is None:
            return None
        return warmup()

    def upsert(
        self,
        owner_type: str,
        owner_id: str | int,
        vector: Sequence[float],
        *,
        model: str | None = None,
    ) -> None:
        if not vector:
            return
        if self._dimension_mismatch:
            logger.warning(
                "local-memory: refusing to store a vector while embedding "
                "dimensions are mismatched; run local-memory reindex --force"
            )
            return
        values = _normalize(vector)
        model_name = model or self.model
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        with self._lock:
            with self._conn:
                self._conn.execute(
                    "DELETE FROM embeddings WHERE owner_type = ? AND owner_id = ? AND model = ?",
                    (owner_type, str(owner_id), model_name),
                )
                self._conn.execute(
                    """
                    INSERT INTO embeddings
                        (owner_type, owner_id, model, dim, vector, norm, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        owner_type,
                        str(owner_id),
                        model_name,
                        len(values),
                        encode_vector(values, self.vector_format),
                        1.0,
                        now,
                    ),
                )
                bump_embedding_cache_epoch(self._conn)
            self._vector_cache.invalidate()

    def get(
        self, owner_type: str, owner_id: str | int, *, model: str | None = None
    ) -> list[float] | None:
        if self._dimension_mismatch:
            return None
        model_name = model or self.model
        with self._lock:
            row = self._conn.execute(
                "SELECT vector, dim FROM embeddings "
                "WHERE owner_type = ? AND owner_id = ? AND model = ?",
                (owner_type, str(owner_id), model_name),
            ).fetchone()
        return unpack_vector(row["vector"], int(row["dim"])) if row else None

    def vectors(self, owner_type: str) -> dict[str, list[float]]:
        """Return every stored vector of one owner type, keyed by owner id."""
        if self._dimension_mismatch:
            return {}
        with self._lock:
            rows = self._conn.execute(
                "SELECT owner_id, vector, dim FROM embeddings "
                "WHERE owner_type = ? AND model = ?",
                (owner_type, self.model),
            ).fetchall()
        return {
            str(row["owner_id"]): unpack_vector(row["vector"], int(row["dim"]))
            for row in rows
        }

    def count(self, owner_type: str | None = None) -> int:
        with self._lock:
            if owner_type:
                row = self._conn.execute(
                    "SELECT COUNT(*) AS n FROM embeddings WHERE owner_type = ?",
                    (owner_type,),
                ).fetchone()
            else:
                row = self._conn.execute("SELECT COUNT(*) AS n FROM embeddings").fetchone()
        return int(row["n"]) if row else 0

    def clear(
        self, *, model: str | None = None, owner_type: str | None = None
    ) -> int:
        """Delete stored vectors for one model, e.g. before a forced reindex."""

        model_name = model or self.model
        sql = "DELETE FROM embeddings WHERE model = ?"
        params: list[Any] = [model_name]
        if owner_type:
            sql += " AND owner_type = ?"
            params.append(str(owner_type))
        with self._lock:
            with self._conn:
                cursor = self._conn.execute(sql, tuple(params))
                cleared = int(cursor.rowcount or 0)
                if cleared:
                    bump_embedding_cache_epoch(self._conn)
            self._vector_cache.invalidate()
        if model_name == self.model and not owner_type:
            self._dimension_mismatch = False
            self._mismatch_details = {}
            for key in (
                "embedding_index_provider",
                "embedding_index_model",
                "embedding_index_dimensions",
                "embedding_index_updated_at",
            ):
                self._delete_meta(key)
        return cleared

    def clear_other_models(self) -> int:
        """Delete vectors belonging to inactive models, keeping the active one."""

        with self._lock:
            with self._conn:
                cursor = self._conn.execute(
                    "DELETE FROM embeddings WHERE model <> ?", (self.model,)
                )
                cleared = int(cursor.rowcount or 0)
                if cleared:
                    bump_embedding_cache_epoch(self._conn)
            self._vector_cache.invalidate()
        return cleared

    def clear_all_models(self, owner_type: str | None = None) -> int:
        """Delete vectors for every model, optionally scoped by owner type."""

        with self._lock:
            with self._conn:
                if owner_type:
                    cursor = self._conn.execute(
                        "DELETE FROM embeddings WHERE owner_type = ?",
                        (str(owner_type),),
                    )
                else:
                    cursor = self._conn.execute("DELETE FROM embeddings")
                    for key in (
                        "embedding_index_provider",
                        "embedding_index_model",
                        "embedding_index_dimensions",
                        "embedding_index_updated_at",
                    ):
                        self._conn.execute("DELETE FROM meta WHERE key = ?", (key,))
                cleared = int(cursor.rowcount or 0)
                if cleared:
                    bump_embedding_cache_epoch(self._conn)
            self._vector_cache.invalidate()
        if not owner_type:
            self._dimension_mismatch = False
            self._mismatch_details = {}
        return cleared

    def scores(
        self,
        query_vector: Sequence[float],
        owner_type: str,
        *,
        candidate_ids: Sequence[str | int] | None = None,
        limit: int = 50,
    ) -> dict[str, float]:
        """Return ``{owner_id: cosine}`` for stored vectors of one type.

        Large scans go through NumPy when the host provides it; any missing
        module, empty result, or suspicious row falls back to the scalar path
        so the returned ranking matches the pure-Python implementation.
        """
        if not query_vector or self._dimension_mismatch:
            return {}
        if candidate_ids is not None:
            candidate_ids = [str(item) for item in candidate_ids]
            if not candidate_ids:
                return {}
        model_name = self.model
        dimension = len(query_vector)
        numpy = optional_numpy()
        if numpy is not None:
            cache_key = (owner_type, model_name, dimension)
            use_cache = self._vector_cache.has(cache_key)
            if not use_cache:
                try:
                    with self._lock:
                        count_row = self._conn.execute(
                            "SELECT COUNT(*) AS n FROM embeddings "
                            "WHERE owner_type = ? AND model = ?",
                            (owner_type, model_name),
                        ).fetchone()
                    use_cache = (
                        int(count_row["n"] if count_row is not None else 0)
                        >= _VECTOR_CACHE_MIN_ROWS
                    )
                except sqlite3.Error:
                    use_cache = False
            if use_cache:

                def loader() -> tuple[list[str], Any] | None:
                    max_rows = (
                        self._vector_cache.max_rows or EMBEDDING_CACHE_MAX_ROWS
                    )
                    max_bytes = (
                        self._vector_cache.max_bytes or EMBEDDING_CACHE_MAX_BYTES
                    )
                    row_budget = min(
                        max_rows,
                        max(1, max_bytes // max(1, dimension * 4)),
                    )
                    with self._lock:
                        count_row = self._conn.execute(
                            "SELECT COUNT(*) AS n FROM embeddings "
                            "WHERE owner_type = ? AND model = ?",
                            (owner_type, model_name),
                        ).fetchone()
                        count = (
                            int(count_row["n"] or 0)
                            if count_row is not None
                            else 0
                        )
                        if count > row_budget:
                            raise VectorCacheBudgetExceeded(
                                "embedding vector cache needs "
                                f"{count} rows, budget is {row_budget}"
                            )
                        cached_rows = self._conn.execute(
                            "SELECT owner_id, vector, dim FROM embeddings "
                            "WHERE owner_type = ? AND model = ? LIMIT ?",
                            (owner_type, model_name, row_budget),
                        ).fetchall()
                    return build_vector_matrix(
                        cached_rows,
                        id_key="owner_id",
                        blob_key="vector",
                        dim_key="dim",
                        expected_dim=dimension,
                        strict=True,
                    )

                cached_scores = self._vector_cache.search(
                    cache_key,
                    loader,
                    query_vector,
                    candidate_ids=candidate_ids,
                    limit=limit,
                )
                if cached_scores is not None:
                    return cached_scores
        sql = (
            "SELECT owner_id, vector, dim FROM embeddings "
            "WHERE owner_type = ? AND model = ?"
        )
        params: list[Any] = [owner_type, model_name]
        if candidate_ids is not None:
            placeholders = ",".join("?" for _ in candidate_ids)
            sql += f" AND owner_id IN ({placeholders})"
            params.extend(candidate_ids)
        with self._lock:
            rows = self._conn.execute(sql, tuple(params)).fetchall()
        accelerated = self._scores_numpy(rows, query_vector, limit)
        if accelerated is not None:
            return accelerated
        return self._scores_scalar(rows, query_vector, limit)

    def _scores_scalar(
        self,
        rows: Sequence[Any],
        query_vector: Sequence[float],
        limit: int,
    ) -> dict[str, float]:
        scored: list[tuple[str, float]] = []
        for row in rows:
            if int(row["dim"]) != len(query_vector):
                continue
            score = cosine(query_vector, unpack_vector(row["vector"], int(row["dim"])))
            if score > 0.0:
                scored.append((str(row["owner_id"]), score))
        scored.sort(key=lambda item: item[1], reverse=True)
        if limit > 0:
            scored = scored[:limit]
        return dict(scored)

    def _scores_numpy(
        self,
        rows: Sequence[Any],
        query_vector: Sequence[float],
        limit: int,
    ) -> dict[str, float] | None:
        """NumPy cosine scan; ``None`` means "use the scalar path instead".

        Parity notes: vectors are decoded as float32 exactly like
        :func:`unpack_vector`, promoted to float64 for accumulation, only
        strictly-positive scores are kept, and a stable descending sort keeps
        equal scores in stored-row order like the scalar path.
        """
        numpy = optional_numpy()
        if numpy is None or len(rows) < _NUMPY_SCORE_MIN_ROWS:
            return None
        if (
            len(rows) > EMBEDDING_CACHE_MAX_ROWS
            or len(rows) * len(query_vector) * 4 > EMBEDDING_CACHE_MAX_BYTES
        ):
            return None
        try:
            dimension = len(query_vector)
            valid_rows: list[Any] = []
            vectors: list[Any] = []
            for row in rows:
                if int(row["dim"]) != dimension:
                    continue
                try:
                    if is_container_vector_blob(row["vector"]):
                        vector = decode_vector_array(row["vector"], dimension)
                        if vector is None:
                            return None
                    else:
                        vector = numpy.frombuffer(
                            row["vector"], dtype=numpy.float32
                        )
                except Exception:
                    return None
                if int(vector.size) != dimension:
                    return None
                valid_rows.append(row)
                vectors.append(vector)
            if not vectors:
                return {}
            query_array = numpy.asarray(query_vector, dtype=numpy.float64)
            query_norm = float(numpy.linalg.norm(query_array))
            if query_norm <= 0.0:
                return {}
            matrix = numpy.vstack(vectors).astype(numpy.float64, copy=False)
            norms = numpy.linalg.norm(matrix, axis=1) * query_norm
            scores = numpy.zeros(len(valid_rows), dtype=numpy.float64)
            nonzero = norms > 0.0
            if bool(numpy.any(nonzero)):
                scores[nonzero] = (
                    matrix[nonzero].dot(query_array) / norms[nonzero]
                )
            positive = scores > 0.0
            positive_count = int(numpy.count_nonzero(positive))
            if positive_count == 0:
                return {}
            order = numpy.argsort(-scores[positive], kind="stable")
            order = numpy.flatnonzero(positive)[order]
            if limit > 0:
                order = order[:limit]
            return {
                str(valid_rows[int(index)]["owner_id"]): float(scores[index])
                for index in order
            }
        except Exception:
            return None

    def backfill(
        self,
        *,
        target: str = "all",
        batch_size: int = 32,
    ) -> dict[str, Any]:
        """Embed facts and session summaries that do not have a vector yet.

        Between small batches the loop checks the embedder's interactive
        lane and pauses early if a user query is in flight or queued, so a
        long backfill never starves interactive recall.  Remaining vectors
        are resumed on the next backfill pass (init or maintenance).
        """
        if not self._embedder.is_available():
            return {"status": "unavailable", "facts": 0, "summaries": 0}
        batch_size = max(1, min(128, int(batch_size)))
        interactive_getter = getattr(self._embedder, "interactive_active", None)
        interactive_event = (
            interactive_getter() if callable(interactive_getter) else None
        )

        def interactive_active() -> bool:
            return bool(
                interactive_event is not None and interactive_event.is_set()
            )

        result = {"status": "ok", "facts": 0, "summaries": 0}
        if target in {"all", "facts"}:
            result["facts"] = self._backfill_facts(batch_size, interactive_active)
        if interactive_active():
            result["status"] = "paused"
        if target in {"all", "summaries"} and not interactive_active():
            result["summaries"] = self._backfill_summaries(
                batch_size, interactive_active
            )
        if interactive_active():
            result["status"] = "paused"
        if result["status"] == "paused":
            logger.info(
                "local-memory: embedding backfill paused for interactive query; "
                "remaining vectors resume on next pass"
            )
        try:
            self._embedder.empty_cache()
        except Exception:
            pass
        if result["status"] != "unavailable":
            self.refresh_fingerprint()
        return result

    def _table_exists(self, table: str) -> bool:
        row = self._conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table' AND name = ?",
            (table,),
        ).fetchone()
        return row is not None

    def _existing(self, owner_type: str) -> set[str]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT owner_id FROM embeddings WHERE owner_type = ? AND model = ?",
                (owner_type, self.model),
            ).fetchall()
        return {str(row["owner_id"]) for row in rows}

    def _backfill_facts(
        self,
        batch_size: int,
        should_pause: Callable[[], bool] | None = None,
    ) -> int:
        if not self._table_exists("facts"):
            return 0
        existing = self._existing("fact")
        current = utc_now()
        with self._lock:
            rows = self._conn.execute(
                "SELECT id, text FROM facts f WHERE "
                f"{active_fact_sql('f')} ORDER BY f.id",
                (current,),
            ).fetchall()
        pending = [(str(row["id"]), row["text"]) for row in rows if str(row["id"]) not in existing]
        inserted = 0
        for start in range(0, len(pending), batch_size):
            if should_pause is not None and should_pause():
                logger.info(
                    "local-memory: fact backfill paused for interactive query"
                )
                break
            batch = pending[start:start + batch_size]
            try:
                vectors = self._embedder.embed([text for _, text in batch])
            except Exception as exc:
                logger.warning("local-memory: fact embedding batch failed: %s", exc)
                break
            for (owner_id, _), vector in zip(batch, vectors, strict=False):
                self.upsert("fact", owner_id, vector)
                inserted += 1
        return inserted

    def _backfill_summaries(
        self,
        batch_size: int,
        should_pause: Callable[[], bool] | None = None,
    ) -> int:
        if not self._table_exists("session_summaries"):
            return 0
        existing = self._existing("summary")
        with self._lock:
            columns = {
                str(row["name"])
                for row in self._conn.execute(
                    "PRAGMA table_info(session_summaries)"
                ).fetchall()
            }
            if "card" in columns:
                rows = self._conn.execute(
                    "SELECT session_id, title, summary, topics, card "
                    "FROM session_summaries"
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT session_id, title, summary, topics "
                    "FROM session_summaries"
                ).fetchall()
        pending = [
            (
                str(row["session_id"]),
                build_session_index_text(
                    str(row["title"] or ""),
                    str(row["card"] or "") if "card" in columns else "",
                    str(row["summary"] or ""),
                ),
            )
            for row in rows
            if str(row["session_id"]) not in existing
        ]
        inserted = 0
        for start in range(0, len(pending), batch_size):
            if should_pause is not None and should_pause():
                logger.info(
                    "local-memory: summary backfill paused for interactive query"
                )
                break
            batch = pending[start:start + batch_size]
            try:
                vectors = self._embedder.embed([text for _, text in batch])
            except Exception as exc:
                logger.warning("local-memory: summary embedding batch failed: %s", exc)
                break
            for (owner_id, _), vector in zip(batch, vectors, strict=False):
                self.upsert("summary", owner_id, vector)
                inserted += 1
        return inserted
