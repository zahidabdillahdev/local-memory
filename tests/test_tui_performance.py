"""Regression tests for the TUI hot paths and bounded review rendering."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.review import build_review_queue  # noqa: E402
from core.store import MemoryStore  # noqa: E402
from tui.data import MemoryTUI  # noqa: E402


class ReviewQueueBoundTests(unittest.TestCase):
    def test_review_items_are_capped_but_counts_keep_totals(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-review-cap-") as tmp:
            store = MemoryStore(Path(tmp) / "m.db")
            try:
                for index in range(15):
                    store.add_fact(
                        f"Service alpha {index} listens on port {8000 + index}",
                        category="tool",
                    )
                    store.add_fact(
                        f"Service alpha {index} listens on port {9000 + index}",
                        category="tool",
                    )
                queue = build_review_queue(
                    store,
                    workspace_id="",
                    scope_ids=[""],
                    item_limit=5,
                    facts_limit=100,
                )
                self.assertLessEqual(len(queue["items"]), 5)
                self.assertGreater(queue["counts"]["total"], 5)
                self.assertEqual(
                    queue["coverage"]["items"]["shown"], len(queue["items"])
                )
                self.assertEqual(
                    queue["coverage"]["items"]["total"],
                    queue["counts"]["total"],
                )
                self.assertTrue(queue["coverage"]["partial"])
            finally:
                store.close()


class TUIDetailAndCacheTests(unittest.TestCase):
    def test_fact_detail_cache_avoids_repeated_queries(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-tui-detail-") as tmp:
            db_path = Path(tmp) / "m.db"
            store = MemoryStore(db_path)
            for index in range(3):
                store.add_fact(f"Fact {index}")
            store.close()
            model = MemoryTUI(db_path, home=Path(tmp))
            try:
                wraps = model.store.get_fact
                with mock.patch.object(
                    model.store, "get_fact", wraps=wraps
                ) as get_fact:
                    first = model.selected_fact()
                    second = model.selected_fact()
                    self.assertIs(first, second)
                    self.assertEqual(get_fact.call_count, 1)
                    model.refresh(include_trash=False)
                    model.selected_fact()
                    self.assertEqual(get_fact.call_count, 2)
            finally:
                model.close()

    def test_trash_rows_deferred_until_requested(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-tui-trash-") as tmp:
            db_path = Path(tmp) / "m.db"
            store = MemoryStore(db_path)
            fact = store.add_fact("A fact to trash")
            store.forget_fact(int(fact["id"]))
            store.close()
            model = MemoryTUI(db_path, home=Path(tmp), deferred=True)
            model.load(include_trash=False)
            try:
                self.assertFalse(model._trash_rows_loaded)
                self.assertEqual(model.trash_count, 1)
                self.assertEqual(model.trash_rows, [])
                model.ensure_trash_rows()
                self.assertTrue(model._trash_rows_loaded)
                self.assertEqual(len(model.trash_rows), 1)
            finally:
                model.close()

    def test_review_cache_survives_unrelated_refresh(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-tui-review-") as tmp:
            db_path = Path(tmp) / "m.db"
            store = MemoryStore(db_path)
            store.add_fact("Stable fact")
            store.close()
            model = MemoryTUI(db_path, home=Path(tmp))
            try:
                model.load_review(force=True)
                self.assertTrue(model.review_loaded)
                model.refresh(include_trash=False)
                self.assertTrue(model.review_loaded)
                store = MemoryStore(db_path)
                store.add_observation("s", "New review input")
                store.close()
                model.refresh(include_trash=False)
                self.assertFalse(model.review_loaded)
            finally:
                model.close()


if __name__ == "__main__":
    unittest.main()
