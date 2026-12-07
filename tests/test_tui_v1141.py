"""v1.14.1 TUI search and command-palette safety tests."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.store import MemoryStore

try:
    from tui.app import MemoryTUIApp
    from tui.commands import MemoryCommandProvider

    TEXTUAL_AVAILABLE = True
except ImportError:
    TEXTUAL_AVAILABLE = False


@unittest.skipUnless(TEXTUAL_AVAILABLE, "textual is not installed")
class TUISearchAndPaletteV1141Tests(unittest.IsolatedAsyncioTestCase):
    async def test_debounced_search_does_not_touch_recall_or_health(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-tui-search-") as tmp:
            db_path = Path(tmp) / "memory.db"
            store = MemoryStore(db_path)
            fact = store.add_fact("User suka kopi", category="user_pref")
            store.close()

            app = MemoryTUIApp(db_path)
            async with app.run_test(size=(120, 40)) as pilot:
                await pilot.pause()
                with mock.patch.object(
                    app.model,
                    "health_snapshot",
                    side_effect=AssertionError("health refreshed during search"),
                ) as health:
                    search = app.query_one("#search")
                    search.value = "kopi"
                    await pilot.pause(0.1)
                    health.assert_not_called()
                    await pilot.pause(0.3)
                    health.assert_not_called()
                self.assertEqual(app.model.query, "kopi")
                self.assertEqual(len(app.model.fact_rows), 1)
                stored = app.model.store.get_fact(int(fact["id"]))
                self.assertEqual(int(stored["recall_count"] or 0), 0)
                self.assertIsNone(stored["last_recalled_at"])
                await pilot.press("ctrl+c")

    async def test_palette_actions_follow_tab_guards(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-tui-palette-") as tmp:
            db_path = Path(tmp) / "memory.db"
            store = MemoryStore(db_path)
            store.add_fact("Alpha fact", category="project", scope_id="git:alpha")
            store.add_observation(
                "s1",
                "Pending observation",
                type="project",
                confidence=0.9,
            )
            store.close()

            app = MemoryTUIApp(db_path)
            async with app.run_test(size=(120, 40)) as pilot:
                await pilot.pause()
                expected = {
                    "facts": {
                        "Add fact",
                        "Edit fact",
                        "Un-supersede fact",
                    },
                    "sessions": {"Move to Trash", "Undo delete"},
                    "pending": {
                        "Approve observation",
                        "Reject observation",
                    },
                    "health": {"Run Doctor Check"},
                    "trash": {
                        "Restore from Trash",
                        "Delete Forever",
                        "Empty Trash",
                    },
                }
                forbidden = {
                    "facts": {
                        "Delete Forever",
                        "Empty Trash",
                        "Approve observation",
                        "Run Doctor Check",
                    },
                    "sessions": {"Add fact", "Approve observation"},
                    "pending": {"Add fact", "Delete Forever"},
                    "health": {"Add fact", "Delete Forever"},
                    "trash": {"Add fact", "Approve observation"},
                }
                for tab in ("facts", "sessions", "pending", "health", "trash"):
                    app.action_show_tab(tab)
                    await pilot.pause()
                    provider = MemoryCommandProvider(app.screen)
                    titles = {
                        hit.text async for hit in provider.discover()
                    }
                    self.assertTrue(
                        expected[tab].issubset(titles),
                        (tab, expected[tab] - titles),
                    )
                    self.assertTrue(
                        forbidden[tab].isdisjoint(titles),
                        (tab, forbidden[tab] & titles),
                    )
                await pilot.press("ctrl+c")


if __name__ == "__main__":
    unittest.main()