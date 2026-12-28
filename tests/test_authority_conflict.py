"""Cross-source authority rules for conflict reconciliation (schema v24)."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from core.config import DEFAULT_CONFIG, _coerce_config
from core.conflict import ConflictCandidate, ConflictDetector
from core.extraction import ObservationResolver
from core.store import MemoryStore

THRESHOLDS = {
    "auto_supersede_threshold": 0.40,
    "conflict_review_threshold": 0.90,
    "conflict_duplicate_threshold": 0.95,
}
OLD_TEXT = "Project database is PostgreSQL"
NEW_TEXT = "Project database is MySQL"


def _candidate(
    text: str = OLD_TEXT,
    *,
    provenance: str = "turn",
    trust_tier: str = "agent_extracted",
    pinned: bool = False,
    confidence: float = 0.85,
    semantic: float = 0.5,
    lexical: float = 0.5,
) -> ConflictCandidate:
    return ConflictCandidate(
        fact={
            "id": 7,
            "text": text,
            "provenance_kind": provenance,
            "trust_tier": trust_tier,
            "pinned": pinned,
            "confidence": confidence,
        },
        semantic=semantic,
        lexical=lexical,
        entity=0.0,
        score=max(semantic, lexical),
    )


class ConflictAuthorityUnitTests(unittest.TestCase):
    def _classify(self, candidate: ConflictCandidate, **kwargs):
        config = dict(THRESHOLDS)
        config.update(kwargs.pop("config", {}))
        detector = ConflictDetector(None, config=config)
        return detector.classify(
            NEW_TEXT, candidate, category="project", **kwargs
        )

    def test_same_provenance_supersedes(self) -> None:
        decision = self._classify(
            _candidate(provenance="turn"),
            provenance_kind="turn",
            confidence=0.85,
        )
        self.assertEqual(decision.action, "supersede")
        self.assertEqual(decision.fact_id, 7)

    def test_cross_provenance_becomes_uncertainty(self) -> None:
        decision = self._classify(
            _candidate(provenance="document"),
            provenance_kind="turn",
            confidence=0.95,
        )
        self.assertEqual(decision.action, "ambiguous")
        self.assertIn(
            "cross-source conflict: document -> turn", decision.reason
        )
        self.assertEqual(decision.fact_id, 7)

    def test_policy_supersede_restores_old_behaviour(self) -> None:
        decision = self._classify(
            _candidate(provenance="document"),
            provenance_kind="turn",
            confidence=0.95,
            config={"reconciliation_cross_source_policy": "supersede"},
        )
        self.assertEqual(decision.action, "supersede")

    def test_pinned_and_human_direct_targets_need_review(self) -> None:
        for kwargs in ({"pinned": True}, {"trust_tier": "human_direct"}):
            with self.subTest(**kwargs):
                decision = self._classify(
                    _candidate(**kwargs),
                    provenance_kind="turn",
                    confidence=0.95,
                )
                self.assertEqual(decision.action, "ambiguous")
                self.assertIn("human-owned fact", decision.reason)

    def test_confidence_floor_blocks_supersede(self) -> None:
        decision = self._classify(
            _candidate(provenance="turn", confidence=0.85),
            provenance_kind="turn",
            confidence=0.60,
        )
        self.assertEqual(decision.action, "ambiguous")
        self.assertIn("below the reconciliation floor", decision.reason)

    def test_lower_confidence_needs_review(self) -> None:
        decision = self._classify(
            _candidate(provenance="turn", confidence=0.95),
            provenance_kind="turn",
            confidence=0.75,
        )
        self.assertEqual(decision.action, "ambiguous")
        self.assertEqual(decision.reason, "lower-confidence update needs review")

    def test_exact_duplicate_is_still_duplicate_across_provenance(self) -> None:
        detector = ConflictDetector(None, config=dict(THRESHOLDS))
        decision = detector.classify(
            OLD_TEXT,
            _candidate(provenance="document"),
            category="project",
            provenance_kind="turn",
            confidence=0.95,
        )
        self.assertEqual(decision.action, "duplicate")


class AuthorityStoreTests(unittest.TestCase):
    def _provider(self, module, store, **overrides):
        provider = object.__new__(module.LocalMemoryProvider)
        provider._store = store
        provider._sessions = None
        provider._embedder = None
        provider._embedding_index = None
        provider._config = dict(module.DEFAULT_CONFIG)
        provider._config.update(THRESHOLDS)
        provider._config.update(overrides)
        provider._peer_id = "local-user"
        provider._workspace_id = "hermes"
        provider._scope_id = ""
        provider._active_scope = ""
        provider._scope_auto_resolved = True
        provider._turn_memory_written = False
        provider._session_id = "s1"
        provider._last_recall_count = 0
        provider._embedding_failures = 0
        provider._embedding_circuit_open_until = 0.0
        provider._embedding_last_error = ""
        provider._llm = None
        return provider

    def test_config_defaults_and_coercion(self) -> None:
        self.assertEqual(
            DEFAULT_CONFIG["reconciliation_cross_source_policy"], "uncertainty"
        )
        self.assertEqual(DEFAULT_CONFIG["reconcile_confidence_floor"], 0.7)
        coerced = _coerce_config(
            {
                "reconciliation_cross_source_policy": "NOPE",
                "reconcile_confidence_floor": 5,
            }
        )
        self.assertEqual(
            coerced["reconciliation_cross_source_policy"], "uncertainty"
        )
        self.assertEqual(coerced["reconcile_confidence_floor"], 1.0)
        explicit = _coerce_config(
            {"reconciliation_cross_source_policy": "supersede"}
        )
        self.assertEqual(
            explicit["reconciliation_cross_source_policy"], "supersede"
        )

    def test_turn_write_does_not_overwrite_document_fact(self) -> None:
        from test_prefetch import _load_provider_module

        module = _load_provider_module()
        with tempfile.TemporaryDirectory(prefix="lm-authority-") as tmp:
            store = MemoryStore(Path(tmp) / "memory.db")
            try:
                provider = self._provider(module, store)
                old = store.add_fact(
                    OLD_TEXT,
                    category="project",
                    source="builtin-memory",
                    confidence=0.85,
                    trust=0.8,
                )
                self.assertEqual(old["provenance_kind"], "document")
                result = provider._store_fact_with_conflict(
                    NEW_TEXT,
                    category="project",
                    peer_id="local-user",
                    scope_id="",
                    session_id="s1",
                    confidence=0.95,
                    provenance_kind="turn",
                )
                self.assertEqual(result["status"], "pending_conflict")
                self.assertEqual(int(result["conflicts_with"]), int(old["id"]))
                self.assertIn("cross-source conflict", result["reason"])
                kept = store.get_fact(int(old["id"]))
                self.assertIsNotNone(kept)
                self.assertEqual(kept["text"], OLD_TEXT)
                self.assertEqual(kept["confidence"], 0.85)
                observation = store.get_observation(
                    int(result["observation_id"])
                )
                self.assertEqual(int(observation["conflicts_with"]), int(old["id"]))
                self.assertIn(
                    "cross-source conflict", observation["conflict_reason"]
                )
                active = store.list_active_facts(limit=10)
                self.assertEqual([row["text"] for row in active], [OLD_TEXT])
            finally:
                store.close()

    def test_same_provenance_turn_write_supersedes(self) -> None:
        from test_prefetch import _load_provider_module

        module = _load_provider_module()
        with tempfile.TemporaryDirectory(prefix="lm-authority-same-") as tmp:
            store = MemoryStore(Path(tmp) / "memory.db")
            try:
                provider = self._provider(module, store)
                old = store.add_fact(
                    OLD_TEXT,
                    category="project",
                    source="llm-extraction",
                    confidence=0.80,
                )
                self.assertEqual(old["provenance_kind"], "turn")
                result = provider._store_fact_with_conflict(
                    NEW_TEXT,
                    category="project",
                    peer_id="local-user",
                    scope_id="",
                    session_id="s1",
                    confidence=0.90,
                    provenance_kind="turn",
                )
                self.assertEqual(result["status"], "superseded")
                self.assertIsNone(store.get_fact(int(old["id"])))
                new_row = store.get_fact(int(result["id"]))
                self.assertEqual(new_row["memory_kind"], "knowledge")
                self.assertEqual(new_row["provenance_kind"], "turn")
            finally:
                store.close()

    def test_provenance_is_derived_from_source_when_omitted(self) -> None:
        from test_prefetch import _load_provider_module

        module = _load_provider_module()
        with tempfile.TemporaryDirectory(prefix="lm-authority-derive-") as tmp:
            store = MemoryStore(Path(tmp) / "memory.db")
            try:
                provider = self._provider(module, store)
                old = store.add_fact(
                    OLD_TEXT,
                    category="project",
                    source="builtin-memory",
                    confidence=0.85,
                )
                # source="agent" derives provenance "turn", so the document
                # fact must still be protected without an explicit argument.
                result = provider._store_fact_with_conflict(
                    NEW_TEXT,
                    category="project",
                    peer_id="local-user",
                    scope_id="",
                    session_id="s1",
                    confidence=0.95,
                )
                self.assertEqual(result["status"], "pending_conflict")
                self.assertIn("cross-source conflict", result["reason"])
                self.assertIsNotNone(store.get_fact(int(old["id"])))
            finally:
                store.close()

    def test_human_direct_target_is_not_superseded(self) -> None:
        from test_prefetch import _load_provider_module

        module = _load_provider_module()
        with tempfile.TemporaryDirectory(prefix="lm-authority-human-") as tmp:
            store = MemoryStore(Path(tmp) / "memory.db")
            try:
                provider = self._provider(module, store)
                old = store.add_fact(
                    OLD_TEXT,
                    category="project",
                    source="cli",
                    trust_tier="human_direct",
                    confidence=0.90,
                )
                result = provider._store_fact_with_conflict(
                    NEW_TEXT,
                    category="project",
                    peer_id="local-user",
                    scope_id="",
                    session_id="s1",
                    confidence=0.95,
                    provenance_kind="turn",
                )
                self.assertEqual(result["status"], "pending_conflict")
                self.assertIn("human-owned fact", result["reason"])
                self.assertIsNotNone(store.get_fact(int(old["id"])))
            finally:
                store.close()

    def test_confidence_floor_blocks_same_provenance_supersede(self) -> None:
        from test_prefetch import _load_provider_module

        module = _load_provider_module()
        with tempfile.TemporaryDirectory(prefix="lm-authority-floor-") as tmp:
            store = MemoryStore(Path(tmp) / "memory.db")
            try:
                provider = self._provider(module, store)
                old = store.add_fact(
                    OLD_TEXT,
                    category="project",
                    source="llm-extraction",
                    confidence=0.85,
                )
                result = provider._store_fact_with_conflict(
                    NEW_TEXT,
                    category="project",
                    peer_id="local-user",
                    scope_id="",
                    session_id="s1",
                    confidence=0.60,
                    provenance_kind="turn",
                )
                self.assertEqual(result["status"], "pending_conflict")
                self.assertIn(
                    "below the reconciliation floor", result["reason"]
                )
                self.assertIsNotNone(store.get_fact(int(old["id"])))
            finally:
                store.close()

    def test_policy_supersede_restores_cross_source_overwrite(self) -> None:
        from test_prefetch import _load_provider_module

        module = _load_provider_module()
        with tempfile.TemporaryDirectory(prefix="lm-authority-policy-") as tmp:
            store = MemoryStore(Path(tmp) / "memory.db")
            try:
                provider = self._provider(
                    module,
                    store,
                    reconciliation_cross_source_policy="supersede",
                )
                old = store.add_fact(
                    OLD_TEXT,
                    category="project",
                    source="builtin-memory",
                    confidence=0.85,
                )
                result = provider._store_fact_with_conflict(
                    NEW_TEXT,
                    category="project",
                    peer_id="local-user",
                    scope_id="",
                    session_id="s1",
                    confidence=0.95,
                    provenance_kind="turn",
                )
                self.assertEqual(result["status"], "superseded")
                self.assertIsNone(store.get_fact(int(old["id"])))
            finally:
                store.close()

    def test_observation_resolver_applies_authority_policy(self) -> None:
        from test_prefetch import _load_provider_module

        module = _load_provider_module()
        with tempfile.TemporaryDirectory(prefix="lm-authority-obs-") as tmp:
            store = MemoryStore(Path(tmp) / "memory.db")
            try:
                provider = self._provider(module, store)
                old = store.add_fact(
                    OLD_TEXT,
                    category="project",
                    source="builtin-memory",
                    confidence=0.85,
                )
                observation = store.add_observation(
                    "s1", NEW_TEXT, type="project", confidence=0.95
                )
                resolver = ObservationResolver(
                    store,
                    conflict_handler=provider._observation_conflict_handler,
                )
                result = resolver.resolve(
                    observation,
                    peer_id="local-user",
                    workspace_id="hermes",
                    scope_id="",
                )
                self.assertEqual(result["status"], "pending_conflict")
                self.assertIn("cross-source conflict", result["reason"])
                self.assertIsNotNone(store.get_fact(int(old["id"])))
                active = store.list_active_facts(limit=10)
                self.assertEqual([row["text"] for row in active], [OLD_TEXT])
            finally:
                store.close()


if __name__ == "__main__":
    unittest.main()
