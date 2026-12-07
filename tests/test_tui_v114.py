"""Textual/data-model coverage for v1.14 scopes and conflict lineage."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.store import MemoryStore
from tui.data import MemoryTUI

try:
    from tui.app import MemoryTUIApp
    from tui.widgets import DetailPane, FactTable, PendingTable

    TEXTUAL_AVAILABLE = True
except ImportError:
    TEXTUAL_AVAILABLE = False


class ScopeConflictDataTests(unittest.TestCase):
    def test_scope_sidebar_edit_scope_and_unsupersede(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-tui114-data-") as tmp:
            db_path = Path(tmp) / "memory.db"
            store = MemoryStore(db_path)
            store.add_fact("Global preference", category="user_pref", scope_id="")
            old = store.add_fact(
                "Alpha old database", category="project", scope_id="git:alpha"
            )
            store.add_fact(
                "Beta fact", category="project", scope_id="git:beta"
            )
            store.close()

            model = MemoryTUI(db_path, scope_id="git:alpha")
            try:
                labels = {row.get("label") for row in model.scopes}
                self.assertIn("Global", labels)
                self.assertIn("git:alpha", labels)
                self.assertIn("git:beta", labels)
                self.assertIn("git:alpha", model.scope_label)

                model.scope_index = next(
                    index
                    for index, row in enumerate(model.scopes)
                    if row.get("scope_id") == "git:alpha"
                )
                project = model.add_fact(
                    "Alpha uses PostgreSQL", category="project"
                )
                self.assertEqual(
                    model.store.get_fact(int(project["id"]))["scope_id"],
                    "git:alpha",
                )
                pref = model.add_fact(
                    "User likes concise output", category="user_pref"
                )
                self.assertEqual(
                    model.store.get_fact(int(pref["id"]))["scope_id"], ""
                )

                model.refresh()
                model.fact_index = next(
                    index
                    for index, row in enumerate(model.fact_rows)
                    if int(row["id"]) == int(old["id"])
                )
                edited = model.edit_selected("Alpha old database", scope_id="")
                self.assertIsNotNone(edited)
                new_fact = model.store.get_fact(int(edited["id"]))
                self.assertEqual(new_fact["scope_id"], "")
                self.assertIsNone(model.store.get_fact(int(old["id"])))

                model.refresh()
                model.fact_index = next(
                    index
                    for index, row in enumerate(model.fact_rows)
                    if int(row["id"]) == int(edited["id"])
                )
                restored = model.unsupersede_selected()
                self.assertEqual(restored["status"], "restored")
                self.assertIsNotNone(model.store.get_fact(int(old["id"])))
            finally:
                model.close()


@unittest.skipUnless(TEXTUAL_AVAILABLE, "textual is not installed")
class ScopeConflictTextualTests(unittest.IsolatedAsyncioTestCase):
    async def test_scope_column_lineage_pending_annotation_and_unsupersede(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-tui114-pilot-") as tmp:
            db_path = Path(tmp) / "memory.db"
            store = MemoryStore(db_path)
            old = store.add_fact(
                "Alpha old database",
                category="project",
                scope_id="git:alpha",
            )
            new = store.add_fact(
                "Alpha new database",
                category="project",
                scope_id="git:alpha",
                supersedes_id=int(old["id"]),
                reason="test update",
            )
            store.add_observation(
                "s1",
                "Alpha conflicting database",
                type="project",
                confidence=0.8,
                workspace_id="hermes",
                scope_id="git:alpha",
                conflicts_with=int(old["id"]),
                conflict_reason="test conflict",
            )
            store.close()

            app = MemoryTUIApp(db_path, scope_id="git:alpha")
            async with app.run_test(size=(140, 40)) as pilot:
                await pilot.pause()
                fact_columns = {
                    str(column.label) for column in app.query_one(FactTable).columns.values()
                }
                self.assertIn("Scope", fact_columns)
                pending_columns = {
                    str(column.label)
                    for column in app.query_one(PendingTable).columns.values()
                }
                self.assertIn("Conflict", pending_columns)

                app.model.refresh()
                app.model.fact_index = next(
                    index
                    for index, row in enumerate(app.model.fact_rows)
                    if int(row["id"]) == int(new["id"])
                )
                fact_detail = app.query_one("#fact-detail", DetailPane)
                fact_detail.show_fact(app.model.selected_fact())
                rendered = str(fact_detail.render())
                self.assertIn("supersedes", rendered)
                self.assertIn(f"#{old['id']}", rendered)
                self.assertIn("test update", rendered)

                app.model.pending_index = 0
                pending_detail = app.query_one("#pending-detail", DetailPane)
                pending_detail.show_pending(app.model.selected_pending())
                pending_text = str(pending_detail.render())
                self.assertIn(f"conflicts_with: #{old['id']}", pending_text)
                self.assertIn("approve and supersede", pending_text)

                app.action_show_tab("facts")
                app.model.fact_index = next(
                    index
                    for index, row in enumerate(app.model.fact_rows)
                    if int(row["id"]) == int(new["id"])
                )
                await pilot.press("U")
                await pilot.pause()
                self.assertIsNotNone(app.model.store.get_fact(int(old["id"])))
                await pilot.press("ctrl+c")


if __name__ == "__main__":
    unittest.main()