"""Read-only conflict audit and cross-boundary review tests."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from core.conflict import _single_value_update, audit_fact_conflicts
from core.scoping import ScopeContext
from core.store import MemoryStore, utc_now


class IndonesianSlotTests(unittest.TestCase):
    def test_indonesian_use_and_model_slots_are_single_valued(self) -> None:
        self.assertTrue(
            _single_value_update(
                "Aku pakai model Qwen3 Embedding",
                "Aku pakai model BGE-M3",
            )
        )
        self.assertTrue(
            _single_value_update(
                "Proyek ini memakai versi 1.0",
                "Proyek ini memakai versi 2.0",
            )
        )
        self.assertTrue(
            _single_value_update(
                "Aku menggunakan PostgreSQL untuk database",
                "Aku menggunakan MySQL untuk database",
            )
        )
        self.assertFalse(
            _single_value_update(
                "Aku pakai Python untuk scripting",
                "Aku pakai Python untuk data",
            )
        )
        self.assertFalse(
            _single_value_update(
                "Aku pakai model Qwen3 Embedding",
                "Dia pakai model BGE-M3",
            )
        )
        self.assertFalse(
            _single_value_update(
                "Aku pakai model Qwen3 Embedding",
                "Aku pakai editor Zed",
            )
        )


class ConflictAuditTests(unittest.TestCase):
    def test_audit_groups_duplicates_and_cross_boundary_conflicts(self) -> None:
        facts = [
            {
                "id": 1,
                "text": "Aku pakai model Qwen3 Embedding",
                "category": "tool",
                "scope_id": "git:alpha",
            },
            {
                "id": 2,
                "text": "Aku pakai model BGE-M3",
                "category": "tool",
                "scope_id": "git:beta",
            },
            {
                "id": 3,
                "text": "User suka kopi tanpa gula",
                "category": "user_pref",
                "scope_id": "",
            },
            {
                "id": 4,
                "text": "User suka kopi tanpa gula",
                "category": "project",
                "scope_id": "git:alpha",
            },
            {
                "id": 5,
                "text": "User suka teh tanpa gula",
                "category": "user_pref",
                "scope_id": "",
            },
        ]
        audit = audit_fact_conflicts(facts)
        self.assertTrue(audit["read_only"])
        self.assertEqual(audit["facts_scanned"], 5)
        self.assertEqual(audit["pairs_total"], 10)
        self.assertEqual(audit["pairs_scanned"], 10)
        self.assertFalse(audit["truncated"])
        self.assertEqual(audit["totals"]["duplicate"], 1)
        self.assertGreaterEqual(audit["totals"]["conflict"], 1)
        duplicate = next(
            group for group in audit["groups"] if group["kind"] == "duplicate"
        )
        self.assertEqual(duplicate["scope_relation"], "cross_scope")
        self.assertEqual(duplicate["category_relation"], "cross_category")
        self.assertEqual(duplicate["pairs"][0]["evidence"]["lexical"], 1.0)
        conflict = next(
            group
            for group in audit["groups"]
            if group["kind"] == "conflict"
        )
        self.assertTrue(
            any(
                pair["evidence"]["single_value_update"]
                for pair in conflict["pairs"]
            )
        )
        self.assertTrue(
            all(pair["review_required"] for pair in conflict["pairs"])
        )

    def test_audit_is_bounded(self) -> None:
        facts = [
            {"id": index, "text": f"fact {index}", "category": "general"}
            for index in range(1, 8)
        ]
        audit = audit_fact_conflicts(facts, max_pairs=3)
        self.assertEqual(audit["pairs_scanned"], 3)
        self.assertEqual(audit["pairs_total"], 21)
        self.assertTrue(audit["truncated"])


class ConflictAuditCoverageTests(unittest.TestCase):
    def test_default_audit_scans_every_pair(self) -> None:
        facts = [
            {
                "id": index + 1,
                "text": f"Note{index} zebra quokka{index}",
                "category": "general",
            }
            for index in range(20)
        ]
        audit = audit_fact_conflicts(facts)
        self.assertEqual(audit["pairs_total"], 190)
        self.assertEqual(audit["pairs_scanned"], 190)
        self.assertEqual(audit["max_pairs"], 190)
        self.assertFalse(audit["truncated"])

    def test_large_sets_fall_back_to_finite_cap(self) -> None:
        facts = [
            {
                "id": index + 1,
                "text": f"Note{index} zebra quokka{index}",
                "category": "general",
            }
            for index in range(550)
        ]
        audit = audit_fact_conflicts(facts)
        self.assertEqual(audit["pairs_total"], 550 * 549 // 2)
        self.assertEqual(audit["pairs_scanned"], 30000)
        self.assertEqual(audit["max_pairs"], 30000)
        self.assertTrue(audit["truncated"])

    def test_features_are_computed_once_per_fact(self) -> None:
        from unittest import mock

        import core.conflict as conflict_module

        facts = [
            {
                "id": index + 1,
                "text": f"Note{index} zebra quokka{index}",
                "category": "general",
            }
            for index in range(12)
        ]
        real_normalize = conflict_module.normalize_text
        with mock.patch.object(
            conflict_module,
            "normalize_text",
            wraps=real_normalize,
        ) as wrapped:
            audit_fact_conflicts(facts)
        self.assertEqual(wrapped.call_count, len(facts))


class DuplicateCleanupTests(unittest.TestCase):
    def test_add_fact_retires_every_exact_duplicate_in_one_transaction(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-duplicate-") as tmp:
            store = MemoryStore(Path(tmp) / "memory.db")
            try:
                original = store.add_fact("Exact duplicate fact")
                now = utc_now()
                for _ in range(2):
                    store._conn.execute(
                        "INSERT INTO facts "
                        "(text, valid_from, created_at, updated_at) "
                        "VALUES (?, ?, ?, ?)",
                        ("Exact duplicate fact", now, now, now),
                    )
                store._conn.commit()
                result = store.add_fact("Exact duplicate fact")
                self.assertEqual(result["status"], "duplicate")
                self.assertEqual(len(result["duplicates_retired"]), 2)
                active = store.list_active_facts()
                self.assertEqual(len(active), 1)
                self.assertNotEqual(int(active[0]["id"]), int(original["id"]))
                retired = store._conn.execute(
                    "SELECT id, superseded_by, supersede_reason FROM facts "
                    "WHERE id IN (?, ?)",
                    tuple(result["duplicates_retired"]),
                ).fetchall()
                self.assertEqual(len(retired), 2)
                for row in retired:
                    self.assertEqual(
                        int(row["superseded_by"]), int(active[0]["id"])
                    )
                    self.assertEqual(
                        row["supersede_reason"], "exact duplicate consolidation"
                    )
            finally:
                store.close()


class BoundaryReviewTests(unittest.TestCase):
    def _provider(self, module, store, **overrides):
        provider = object.__new__(module.LocalMemoryProvider)
        provider._store = store
        provider._sessions = None
        provider._embedder = None
        provider._embedding_index = None
        provider._config = dict(module.DEFAULT_CONFIG)
        provider._config.update(overrides)
        provider._peer_id = "local-user"
        provider._workspace_id = "hermes"
        provider._scope_id = ""
        provider._active_scope = "git:beta"
        provider._scope_context = ScopeContext("git:beta", None, "git")
        provider._scope_auto_resolved = True
        provider._turn_memory_written = False
        provider._session_id = "s"
        provider._last_recall_count = 0
        provider._embedding_failures = 0
        provider._embedding_circuit_open_until = 0.0
        provider._embedding_last_error = ""
        provider._llm = None
        return provider

    def test_cross_scope_conflict_stages_review_without_auto_supersede(self) -> None:
        from test_prefetch import _load_provider_module

        module = _load_provider_module()
        with tempfile.TemporaryDirectory(prefix="lm-boundary-") as tmp:
            store = MemoryStore(Path(tmp) / "memory.db")
            try:
                provider = self._provider(module, store)
                old = store.add_fact(
                    "Aku pakai model Qwen3 Embedding",
                    category="tool",
                    scope_id="git:alpha",
                )
                result = provider._store_fact_with_conflict(
                    "Aku pakai model BGE-M3",
                    category="tool",
                    peer_id="local-user",
                    scope_id="git:beta",
                    session_id="s1",
                )
                self.assertEqual(result["status"], "pending_conflict")
                observation = store.get_observation(int(result["observation_id"]))
                self.assertEqual(
                    int(observation["conflicts_with"]), int(old["id"])
                )
                self.assertIn("cross-scope", observation["conflict_reason"])
                self.assertIsNotNone(store.get_fact(int(old["id"])))
                self.assertIsNone(
                    store.find_active_by_text(
                        "Aku pakai model BGE-M3",
                        workspace_id="hermes",
                        scope_id="git:beta",
                    )
                )
            finally:
                store.close()

    def test_cross_category_conflict_stages_review(self) -> None:
        from test_prefetch import _load_provider_module

        module = _load_provider_module()
        with tempfile.TemporaryDirectory(prefix="lm-boundary-category-") as tmp:
            store = MemoryStore(Path(tmp) / "memory.db")
            try:
                provider = self._provider(module, store)
                old = store.add_fact(
                    "Aku pakai model Qwen3 Embedding",
                    category="tool",
                    scope_id="",
                )
                result = provider._store_fact_with_conflict(
                    "Aku pakai model BGE-M3",
                    category="project",
                    peer_id="local-user",
                    scope_id="",
                    session_id="s1",
                )
                self.assertEqual(result["status"], "pending_conflict")
                observation = store.get_observation(int(result["observation_id"]))
                self.assertEqual(
                    int(observation["conflicts_with"]), int(old["id"])
                )
                self.assertIn("cross-category", observation["conflict_reason"])
                self.assertIsNotNone(store.get_fact(int(old["id"])))
            finally:
                store.close()


if __name__ == "__main__":
    unittest.main()
