"""v1.19.0 TUI typed-scope visibility and quick retrieval feedback."""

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
    from tui.screens import TraceScreen
    from tui.widgets import DetailPane

    TEXTUAL_AVAILABLE = True
except ImportError:
    TEXTUAL_AVAILABLE = False

AGENT_SCOPE = "agent:tui-researcher"


class TypedScopeDataV119Tests(unittest.TestCase):
    def test_typed_scope_is_listed_and_switchable(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-v119-tui-") as tmp:
            db_path = Path(tmp) / "memory.db"
            store = MemoryStore(db_path)
            store.add_fact(
                "tui agent finding", category="tool", scope_id=AGENT_SCOPE
            )
            store.add_fact("global rule", category="user_pref", scope_id="")
            store.close()
            model = MemoryTUI(db_path, home=Path(tmp))
            try:
                scopes = {row["scope_id"] for row in model.scopes}
                self.assertIn(AGENT_SCOPE, scopes)
                agent_row = next(
                    row
                    for row in model.scopes
                    if row.get("scope_id") == AGENT_SCOPE
                )
                self.assertEqual(agent_row["kind"], "agent")
                self.assertTrue(agent_row["is_isolated"])
                index = model.scopes.index(agent_row)
                model.scope_index = index
                model.refresh()
                self.assertIn("agent", model.scope_label.lower())
                read_scope = model._read_scope_kwargs()
                self.assertIn(AGENT_SCOPE, read_scope["scope_ids"])
                self.assertEqual(read_scope["scope_ids"][0], "")
            finally:
                model.close()

    def test_record_feedback_selected_and_trace_payload(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-v119-tui-fb-") as tmp:
            db_path = Path(tmp) / "memory.db"
            store = MemoryStore(db_path)
            fact = store.add_fact(
                "tui feedback deploy fact", category="project", scope_id=""
            )
            store.close()
            model = MemoryTUI(db_path, home=Path(tmp))
            try:
                model.fact_index = next(
                    index
                    for index, row in enumerate(model.fact_rows)
                    if int(row["id"]) == int(fact["id"])
                )
                record = model.record_feedback_selected("helpful")
                self.assertEqual(record["signal"], "helpful")
                self.assertEqual(record["source"], "tui")
                self.assertIn("helpful feedback saved", model.message)
                stats = model.feedback_stats()
                self.assertEqual(stats["helpful_count"], 1)
                selected = model.selected_fact()
                self.assertIsNotNone(selected)
                self.assertEqual(selected["feedback"]["helpful"], 1)
                model.query = "tui feedback deploy"
                model.refresh()
                trace = model.trace_snapshot("tui feedback deploy")
                feedback = trace.get("feedback") or {}
                self.assertEqual(feedback["modifier_bounds"], [-0.09, 0.09])
                self.assertTrue(feedback["harmful_suppressed"])
                self.assertTrue(feedback["selected"])
            finally:
                model.close()

    def test_detail_pane_renders_feedback_counts(self) -> None:
        if not TEXTUAL_AVAILABLE:
            self.skipTest("textual is not installed")
        pane = DetailPane(id="feedback-detail")
        row = {
            "id": 5,
            "text": "deploy fact",
            "category": "project",
            "scope_id": "",
            "created_at": "2026-01-01T00:00:00+00:00",
            "feedback": {
                "helpful": 2,
                "unhelpful": 0,
                "harmful": 0,
                "stale": 1,
                "total": 3,
            },
        }
        pane.show_fact(row)
        rendered = str(getattr(pane, "renderable", pane.render())).lower()
        self.assertIn("feedback:", rendered)
        self.assertIn("helpful=2", rendered)
        self.assertIn("stale=1", rendered)


@unittest.skipUnless(TEXTUAL_AVAILABLE, "textual is not installed")
class FeedbackTextualV119Tests(unittest.IsolatedAsyncioTestCase):
    async def test_helpful_key_on_facts_tab_records_feedback(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-v119-tui-pilot-") as tmp:
            db_path = Path(tmp) / "memory.db"
            store = MemoryStore(db_path)
            fact = store.add_fact("pilot facts feedback fact", category="general")
            store.close()
            app = MemoryTUIApp(db_path)
            async with app.run_test(size=(120, 40)) as pilot:
                await pilot.pause()
                app.model.fact_index = next(
                    index
                    for index, row in enumerate(app.model.fact_rows)
                    if int(row["id"]) == int(fact["id"])
                )
                await pilot.press("h")
                await pilot.pause()
                store = MemoryStore(db_path)
                try:
                    rows = store.feedback_for_fact(int(fact["id"]))
                finally:
                    store.close()
                self.assertEqual(len(rows), 1)
                self.assertEqual(rows[0]["signal"], "helpful")
                self.assertEqual(rows[0]["source"], "tui")
                self.assertIn("helpful", app.model.message)
                await pilot.press("ctrl+c")

    async def test_trace_modal_keeps_modified_fact_in_view(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-v119-tui-trace-") as tmp:
            db_path = Path(tmp) / "memory.db"
            store = MemoryStore(db_path)
            store.add_fact(
                "trace query nightly deploy", category="project", scope_id=""
            )
            store.close()
            app = MemoryTUIApp(db_path)
            async with app.run_test(size=(120, 40)) as pilot:
                await pilot.pause()
                app.model.query = "nightly deploy"
                app.model.refresh()
                trace = app.model.trace_snapshot("nightly deploy")
                expected_ids = trace.get("fusion", {}).get(
                    "selected_fact_ids"
                ) or []
                self.assertTrue(expected_ids)
                app.action_trace_inspector()
                await pilot.pause()
                self.assertIsInstance(app.screen, TraceScreen)
                await pilot.press("h")
                await pilot.pause()
                store = MemoryStore(db_path)
                try:
                    rows = store.feedback_for_fact(int(expected_ids[0]))
                finally:
                    store.close()
                self.assertEqual(len(rows), 1)
                self.assertEqual(rows[0]["signal"], "helpful")
                self.assertEqual(rows[0]["source"], "tui")
                self.assertIn("recorded helpful", app.screen._feedback_status)
                await pilot.press("escape")
                await pilot.pause()
                await pilot.press("ctrl+c")


if __name__ == "__main__":
    unittest.main()
