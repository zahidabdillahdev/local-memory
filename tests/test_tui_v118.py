"""v1.18 TUI outcome and link detail visibility."""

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
    from tui.widgets import DetailPane

    TEXTUAL_AVAILABLE = True
except ImportError:
    TEXTUAL_AVAILABLE = False

SCOPE = "git:alpha-11111111"


class OutcomeLinkDataV118Tests(unittest.TestCase):
    def test_selected_fact_exposes_outcome_and_links(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-v118-tui-") as tmp:
            db_path = Path(tmp) / "memory.db"
            store = MemoryStore(db_path)
            base = store.add_fact(
                "Alpha uses PostgreSQL", category="project", scope_id=SCOPE
            )
            outcome = store.record_outcome(
                "Migration failed with duplicate table",
                outcome_status="failure",
                related_to=int(base["id"]),
                scope_id=SCOPE,
                trust_tier="human_direct",
                evidence_exit_code=1,
                evidence_summary="ERROR token=abc123",
                verified_by="command",
            )
            store.close()
            model = MemoryTUI(db_path, scope_id=SCOPE, home=Path(tmp))
            try:
                index = next(
                    index
                    for index, row in enumerate(model.fact_rows)
                    if int(row["id"]) == int(outcome["id"])
                )
                model.fact_index = index
                fact = model.selected_fact()
                self.assertIsNotNone(fact)
                self.assertEqual(fact["category"], "outcome")
                self.assertEqual(fact["outcome_status"], "failure")
                lineage = fact.get("_lineage") or {}
                self.assertEqual(lineage["outcome"]["outcome_status"], "failure")
                self.assertEqual(len(lineage["links"]), 1)
                self.assertEqual(
                    lineage["links"][0]["relation"], "outcome_of"
                )
            finally:
                model.close()


@unittest.skipUnless(TEXTUAL_AVAILABLE, "textual is not installed")
class OutcomeLinkTextualV118Tests(unittest.IsolatedAsyncioTestCase):
    async def test_fact_detail_renders_outcome_and_links(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-v118-tui-textual-") as tmp:
            db_path = Path(tmp) / "memory.db"
            store = MemoryStore(db_path)
            base = store.add_fact(
                "Alpha uses PostgreSQL", category="project", scope_id=SCOPE
            )
            outcome = store.record_outcome(
                "Migration failed with duplicate table",
                outcome_status="failure",
                related_to=int(base["id"]),
                scope_id=SCOPE,
                trust_tier="human_direct",
                evidence_exit_code=1,
                evidence_summary="ERROR token=abc123",
                verified_by="command",
            )
            store.close()
            app = MemoryTUIApp(db_path, scope_id=SCOPE)
            async with app.run_test(size=(120, 40)) as pilot:
                await pilot.pause()
                index = next(
                    index
                    for index, row in enumerate(app.model.fact_rows)
                    if int(row["id"]) == int(outcome["id"])
                )
                app.model.fact_index = index
                detail = app.query_one("#fact-detail", DetailPane)
                detail.show_fact(app.model.selected_fact())
                rendered = str(
                    getattr(detail, "renderable", detail.render())
                ).lower()
                self.assertIn("outcome:", rendered)
                self.assertIn("[outcome:failure]", rendered)
                self.assertIn("links:", rendered)
                self.assertIn("outcome_of", rendered)
                await pilot.press("ctrl+c")


if __name__ == "__main__":
    unittest.main()
