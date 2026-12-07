"""v1.14.1 secret-redaction and embedding-boundary tests."""

from __future__ import annotations

import sys
import tempfile
import threading
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from core.builtin_import import import_builtin_memories
from core.embeddings import CachedEmbedder
from core.extraction import ObservationResolver
from core.resolution import apply_mem0_decisions
from core.store import MemoryStore, redact_for_storage, redact_secrets


class _SpyProvider:
    model = "spy"
    dimensions = 2

    def __init__(self) -> None:
        self.texts: list[str] = []

    def is_available(self) -> bool:
        return True

    def embed(self, texts, *, timeout=None):
        self.texts.extend(texts)
        return [[0.1, 0.2] for _ in texts]

    def embed_one(self, text, *, timeout=None):
        self.texts.append(text)
        return [0.1, 0.2]

    def embed_query(self, text, *, timeout=None):
        self.texts.append(text)
        return [0.1, 0.2]


class _SpyIndex:
    def __init__(self) -> None:
        self.texts: list[str] = []
        self.event = threading.Event()

    def scores(self, *args, **kwargs):
        return {}

    def upsert(self, owner_type, owner_id, vector):
        self.texts.append(str(owner_id))
        self.event.set()


class RedactionV1141Tests(unittest.TestCase):
    def test_authorization_schemes_and_json_keys_are_redacted(self) -> None:
        samples = {
            "Authorization: Bearer abcdefghijklmnopqrstuvwxyz123456": "abcdefghijklmnopqrstuvwxyz123456",
            "Authorization: Basic dXNlcjpwYXNzd29yZA==": "dXNlcjpwYXNzd29yZA==",
            '{"api_key": "abc123def456", "token": "xyz789"}': "abc123def456",
            '{"client_secret": "s3cr3t-value-123"}': "s3cr3t-value-123",
            'password: "hunter2"': "hunter2",
        }
        for raw, secret in samples.items():
            redacted = redact_secrets(raw)
            self.assertNotIn(secret, redacted)
            self.assertIn("[REDACTED]", redacted)

    def test_basic_prose_is_not_misclassified_as_a_secret(self) -> None:
        text = "Basic training covers authentication basics"
        self.assertEqual(redact_secrets(text), text)
        self.assertEqual(redact_for_storage(text), text)

    def test_long_pem_is_redacted_before_truncation(self) -> None:
        for kind in ("PRIVATE KEY", "RSA PRIVATE KEY", "OPENSSH PRIVATE KEY"):
            raw = (
                f"prefix -----BEGIN {kind}-----"
                + "A" * 9000
                + f"-----END {kind}----- suffix"
            )
            clean = redact_for_storage(raw, field="fact text")
            self.assertLessEqual(len(clean), 8000)
            self.assertNotIn("A" * 100, clean)
            self.assertIn("[REDACTED]", clean)
        with self.assertRaises(ValueError):
            redact_for_storage(
                "-----BEGIN " + "PRIVATE KEY-----" + "A" * 9000,
                field="fact text",
            )

    def test_cached_embedder_never_receives_raw_secrets(self) -> None:
        spy = _SpyProvider()
        embedder = CachedEmbedder(spy)
        vector = embedder.embed_one(
            "Use Authorization: Bearer abcdefghijklmnopqrstuvwxyz123456 in the header"
        )
        self.assertEqual(vector, [0.1, 0.2])
        embedder.embed(['{"api_key": "abc123def456"}'])
        joined = "\n".join(spy.texts)
        self.assertNotIn("abcdefghijklmnopqrstuvwxyz123456", joined)
        self.assertNotIn("abc123def456", joined)
        self.assertIn("[REDACTED]", joined)

    def test_builtin_import_embeds_stored_redacted_text(self) -> None:
        seen: list[str] = []
        with tempfile.TemporaryDirectory(prefix="lm-redact-import-") as tmp:
            store = MemoryStore(Path(tmp) / "memory.db")
            try:
                import_builtin_memories(
                    store,
                    entries={
                        "memory": [
                            "Project uses API_KEY=sk-abcdefghijklmnop for auth"
                        ]
                    },
                    embed_fact=lambda _fact_id, text: seen.append(text),
                )
                stored = store.list_active_facts()[0]["text"]
            finally:
                store.close()
        self.assertIn("[REDACTED]", stored)
        self.assertTrue(seen)
        self.assertNotIn("sk-abcdefghijklmnop", "\n".join(seen))
        self.assertIn("[REDACTED]", "\n".join(seen))

    def test_extraction_resolver_embeds_redacted_text(self) -> None:
        seen: list[str] = []
        with tempfile.TemporaryDirectory(prefix="lm-redact-resolver-") as tmp:
            store = MemoryStore(Path(tmp) / "memory.db")
            try:
                resolver = ObservationResolver(
                    store, embed_fact=lambda _id, text: seen.append(text)
                )
                observation = store.add_observation(
                    "s1",
                    "Use Authorization: Bearer abcdefghijklmnopqrstuvwxyz123456",
                    type="project",
                    confidence=0.9,
                )
                result = resolver.resolve(observation)
            finally:
                store.close()
        self.assertEqual(result["status"], "created")
        self.assertTrue(seen)
        self.assertNotIn(
            "abcdefghijklmnopqrstuvwxyz123456", "\n".join(seen)
        )
        self.assertIn("[REDACTED]", "\n".join(seen))

    def test_mem0_resolution_embeds_stored_redacted_text(self) -> None:
        seen: list[str] = []
        with tempfile.TemporaryDirectory(prefix="lm-redact-mem0-") as tmp:
            store = MemoryStore(Path(tmp) / "memory.db")
            try:
                observation = store.add_observation(
                    "s1",
                    'Project key "api_key": "abc123def456" is configured',
                    type="project",
                    confidence=0.9,
                )
                outcome = apply_mem0_decisions(
                    store,
                    [(observation, observation)],
                    {0: {"event": "ADD", "reason": "durable"}},
                    peer_id="local-user",
                    workspace_id="hermes",
                    scope_id="",
                    embed_fact=lambda _id, text: seen.append(text),
                )
            finally:
                store.close()
        self.assertEqual(outcome["applied"], 1)
        self.assertTrue(seen)
        self.assertNotIn("abc123def456", "\n".join(seen))
        self.assertIn("[REDACTED]", "\n".join(seen))

    def test_provider_write_and_query_embedding_are_sanitized(self) -> None:
        from test_prefetch import _load_provider_module

        module = _load_provider_module()
        with tempfile.TemporaryDirectory(prefix="lm-redact-provider-") as tmp:
            store = MemoryStore(Path(tmp) / "memory.db")
            try:
                provider = object.__new__(module.LocalMemoryProvider)
                provider._store = store
                provider._sessions = None
                provider._embedder = _SpyProvider()
                provider._embedding_index = _SpyIndex()
                provider._config = dict(module.DEFAULT_CONFIG)
                provider._peer_id = "local-user"
                provider._workspace_id = "hermes"
                provider._scope_id = ""
                provider._active_scope = ""
                provider._scope_context = None
                provider._scope_auto_resolved = False
                provider._embedding_failures = 0
                provider._embedding_circuit_open_until = 0.0
                provider._embedding_last_error = ""
                provider._embedding_lock = threading.Lock()
                provider._stopping = threading.Event()
                provider._embedding_workers_lock = threading.Lock()
                provider._embedding_workers = set()
                provider._embedding_slots = threading.BoundedSemaphore(2)
                result = provider._store_fact_with_conflict(
                    'Project uses "api_key": "abc123def456" for auth',
                    category="project",
                    peer_id="local-user",
                    scope_id="",
                )
                index = provider._embedding_index
                self.assertTrue(index.event.wait(2.0))
                self.assertIn("[REDACTED]", result["text"])
                self.assertTrue(provider._embedder.texts)
                self.assertNotIn(
                    "abc123def456", "\n".join(provider._embedder.texts)
                )
                provider._embedding_failures = 0
                provider._embed_query('token: "abc123def456"')
                self.assertNotIn(
                    "abc123def456", "\n".join(provider._embedder.texts)
                )
            finally:
                store.close()


if __name__ == "__main__":
    unittest.main()