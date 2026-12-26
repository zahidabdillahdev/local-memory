"""Phase 3c structural tests for the MemoryStore mixin split."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import core.store as store  # noqa: E402
from core.store import MemoryStore  # noqa: E402
from core.store_admin import StoreAdminMixin  # noqa: E402
from core.store_common import (  # noqa: E402
    _clamp,
    _message_text,
    _recency_score,
    _scope_predicate,
)
from core.store_facts import StoreFactsMixin  # noqa: E402
from core.store_graph import StoreGraphMixin  # noqa: E402
from core.store_schema import StoreSchemaMixin  # noqa: E402
from core.store_search import StoreSearchMixin  # noqa: E402


class StoreSplitStructureTests(unittest.TestCase):
    def test_memory_store_is_composed_from_responsibility_mixins(self) -> None:
        self.assertEqual(MemoryStore.__module__, "core.store")
        for mixin in (
            StoreSchemaMixin,
            StoreFactsMixin,
            StoreSearchMixin,
            StoreGraphMixin,
            StoreAdminMixin,
        ):
            self.assertIn(mixin, MemoryStore.__mro__)
        self.assertTrue(hasattr(MemoryStore, "_REQUIRED_TABLES"))

    def test_methods_resolve_through_expected_modules(self) -> None:
        expected = {
            "_migrate": "core.store_schema",
            "add_fact": "core.store_facts",
            "search_hybrid": "core.store_search",
            "add_link": "core.store_graph",
            "job_health": "core.store_admin",
        }
        for name, module in expected.items():
            self.assertEqual(getattr(MemoryStore, name).__module__, module, name)

    def test_existing_module_level_helpers_remain_reachable(self) -> None:
        self.assertIs(store._clamp, _clamp)
        self.assertIs(store._message_text, _message_text)
        self.assertIs(store._recency_score, _recency_score)
        self.assertIs(store._scope_predicate, _scope_predicate)
        for name in (
            "SCHEMA_SQL",
            "SCHEMA_VERSION",
            "SchemaVersionError",
            "PinnedFactError",
            "normalize_text",
            "redact_secrets",
            "query_terms",
            "utc_now",
            "_active_fact_sql",
            "_optional_numpy",
            "_embedding_prune_summary",
            "_feedback_modifier",
            "pack_vector",
        ):
            self.assertTrue(hasattr(store, name), name)
        self.assertEqual(store.SCHEMA_VERSION, 23)

    def test_readonly_store_aliases_still_resolve(self) -> None:
        for name in (
            "schema_version",
            "get_fact",
            "merge_pending_observation",
            "drift_audit",
            "_fts_search",
        ):
            self.assertTrue(hasattr(store.ReadOnlyStore, name), name)
            self.assertTrue(hasattr(MemoryStore, name), name)


if __name__ == "__main__":
    unittest.main()
