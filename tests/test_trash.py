"""Unified fact/session Trash workflow and persistence tests."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.sessions import SessionRecall
from core.store import MemoryStore
from tui.data import MemoryTUI

try:
    from textual.widgets import TabbedContent

    from tui.app import MemoryTUIApp
    from tui.screens import ConfirmScreen, SessionPurgeScreen
    from tui.widgets import TrashTable

    TEXTUAL_AVAILABLE = True
except ImportError:
    TEXTUAL_AVAILABLE = False


class SessionTrashTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tempdir = tempfile.TemporaryDirectory(prefix="lm-trash-")
        self.db_path = Path(self.tempdir.name) / "memory.db"
        self.store = MemoryStore(self.db_path)
        self.sessions = SessionRecall(self.db_path, store=self.store)
        self.store.archive_turn(
            "s1",
            "Aku suka kopi untuk proyek analytics dan PostgreSQL",
            "Dicatat, preferensi itu akan dipakai untuk rekomendasi.",
            turn_id="turn-1",
        )
        self.event_id = self.store.find_event_id("s1", "turn-1")
        self.store.add_fact(
            "User suka kopi", source_event_id=self.event_id, source="test"
        )
        self.store.index_session_turns("s1")
        self.sessions.upsert_summary(
            "s1", "Ringkasan sesi kopi", title="Sesi kopi"
        )
        self.store._conn.execute(
            "INSERT INTO embeddings (owner_type, owner_id, model, dim, vector, norm, created_at) "
            "VALUES ('summary', 's1', 'test', 1, ?, 1.0, '2026-01-01')",
            (b"\x00" * 4,),
        )
        self.store._conn.commit()

    def tearDown(self) -> None:
        self.sessions.close()
        self.store.close()
        self.tempdir.cleanup()

    def test_soft_delete_excludes_session_from_active_lists_and_recall(self) -> None:
        result = self.sessions.soft_delete_session("s1")
        self.assertEqual(result["status"], "trashed")
        self.assertEqual(self.sessions.deleted_session_count(), 1)
        self.assertEqual(self.sessions.recent_summaries(), [])
        self.assertEqual(self.sessions.search_summaries("kopi"), [])
        self.assertEqual(self.sessions.search_events("kopi"), [])
        self.assertEqual(self.store.search_turn_chunks("kopi"), [])
        self.assertIsNone(self.sessions.get_summary("s1"))
        self.assertEqual(self.sessions.stats()["sessions_deleted"], 1)
        # Durable facts are independent of session Trash.
        self.assertTrue(self.store.search("kopi"))

    def test_restore_session_returns_it_to_active_lists_and_recall(self) -> None:
        self.sessions.soft_delete_session("s1")
        result = self.sessions.restore_session("s1")
        self.assertEqual(result["status"], "restored")
        self.assertEqual(self.sessions.deleted_session_count(), 0)
        self.assertEqual(len(self.sessions.recent_summaries()), 1)
        self.assertTrue(self.sessions.search_events("kopi"))
        self.assertTrue(self.store.search_turn_chunks("kopi"))
        self.assertIsNotNone(self.sessions.get_summary("s1"))
        self.assertIsNone(
            self.sessions.get_summary("s1", include_deleted=True)["deleted_at"]
        )

    def test_purge_session_removes_summary_events_chunks_and_embeddings(self) -> None:
        self.sessions.soft_delete_session("s1")
        result = self.sessions.purge_session("s1")
        self.assertEqual(result["summaries_deleted"], 1)
        self.assertEqual(result["events_deleted"], 2)
        self.assertGreaterEqual(result["turn_chunks_deleted"], 1)
        self.assertGreaterEqual(result["embeddings_deleted"], 1)
        self.assertEqual(result["trash_entries_deleted"], 1)
        self.assertEqual(result["facts_deleted"], 0)
        for table in (
            "session_summaries",
            "events",
            "event_chunks",
            "deleted_sessions",
        ):
            count = self.store._conn.execute(
                f"SELECT COUNT(*) FROM {table}"
            ).fetchone()[0]
            self.assertEqual(count, 0, table)
        self.assertEqual(
            self.store._conn.execute(
                "SELECT COUNT(*) FROM embeddings WHERE owner_type = 'summary'"
            ).fetchone()[0],
            0,
        )
        self.assertTrue(self.store.search("kopi"))


class TrashDataModelTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tempdir = tempfile.TemporaryDirectory(prefix="lm-trash-data-")
        self.db_path = Path(self.tempdir.name) / "memory.db"
        self.store = MemoryStore(self.db_path)
        self.sessions = SessionRecall(self.db_path, store=self.store)
        self.store.add_fact("Fact to trash", category="general")
        self.store.archive_turn("s1", "hello", "hi")
        self.sessions.upsert_summary("s1", "Session summary", title="Session")
        self.sessions.close()
        self.store.close()
        self.model = MemoryTUI(self.db_path)

    def tearDown(self) -> None:
        self.model.close()
        self.tempdir.cleanup()

    def test_scope_survives_when_its_last_active_item_is_trashed(self) -> None:
        self.model.store.add_fact(
            "Alpha fact", workspace_id="alpha", scope_id="one"
        )
        self.model.store.add_fact(
            "Beta fact", workspace_id="beta", scope_id="two"
        )
        self.model.refresh()
        self.model.scope_index = next(
            index
            for index, scope in enumerate(self.model.scopes)
            if scope["workspace_id"] == "alpha"
        )
        self.model.refresh()
        self.assertEqual(self.model.scope_label, "alpha/one")

        self.model.fact_index = 0
        self.model.soft_delete_fact()

        self.assertEqual(self.model.scope_label, "alpha/one")
        self.assertEqual(self.model.trash_fact_count, 1)
        self.assertEqual(self.model.trash_rows[0]["workspace_id"], "alpha")

    def test_fact_and_session_trash_restore_and_empty(self) -> None:
        self.model.fact_index = 0
        self.model.soft_delete_fact()
        self.assertEqual(self.model.trash_fact_count, 1)
        self.assertEqual(self.model.trash_count, 1)
        self.assertEqual(self.model.trash_rows[0]["kind"], "fact")

        self.model.session_index = 0
        self.model.soft_delete_session()
        self.assertEqual(self.model.trash_session_count, 1)
        self.assertEqual(self.model.trash_count, 2)
        self.assertEqual(len(self.model.session_rows), 0)

        self.model.trash_index = next(
            index
            for index, row in enumerate(self.model.trash_rows)
            if row["kind"] == "session"
        )
        self.model.restore_selected_trash()
        self.assertEqual(self.model.trash_session_count, 0)
        self.assertEqual(len(self.model.session_rows), 1)

        self.model.empty_trash()
        self.assertEqual(self.model.trash_count, 0)
        self.assertEqual(self.model.trash_rows, [])


@unittest.skipUnless(TEXTUAL_AVAILABLE, "textual is not installed")
class TrashTUITests(unittest.IsolatedAsyncioTestCase):
    async def test_trash_tab_count_restore_and_empty_confirmation(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-trash-tui-") as tmp:
            db_path = Path(tmp) / "tui.db"
            store = MemoryStore(db_path)
            store.add_fact("Fact to trash")
            store.add_fact("Fact to keep")
            store.archive_turn("s1", "hello", "hi")
            sessions = SessionRecall(db_path, store=store)
            sessions.upsert_summary("s1", "Session summary", title="Session")
            sessions.close()
            store.close()

            app = MemoryTUIApp(db_path)
            async with app.run_test(size=(140, 40)) as pilot:
                await pilot.pause()
                tabs = app.query_one("#tabs", TabbedContent)
                self.assertIn("5 Trash (0)", str(tabs.get_tab("trash").label))

                app.model.fact_index = 0
                await pilot.press("d")
                await pilot.pause()
                self.assertIn("Moved Fact", app.model.message)
                self.assertIn("5 Trash (1)", str(tabs.get_tab("trash").label))

                await pilot.press("2")
                await pilot.pause()
                app.model.session_index = 0
                await pilot.press("d")
                await pilot.pause()
                self.assertIsInstance(app.screen, SessionPurgeScreen)
                await pilot.press("escape")
                await pilot.pause()
                self.assertEqual(len(app.model.session_rows), 1)
                self.assertIn("5 Trash (1)", str(tabs.get_tab("trash").label))

                # The palette keeps the reversible session-to-Trash action.
                app.action_delete_selected()
                await pilot.pause()
                self.assertIn("Moved Session", app.model.message)
                self.assertIn("5 Trash (2)", str(tabs.get_tab("trash").label))
                self.assertEqual(app.model.session_rows, [])

                await pilot.press("t")
                await pilot.pause()
                self.assertEqual(tabs.active, "trash")
                self.assertEqual(app.focused.id, "trash-table")
                self.assertEqual(len(app.query_one(TrashTable).rows), 2)

                await pilot.press("t")
                await pilot.pause()
                self.assertEqual(tabs.active, "sessions")
                await pilot.press("t")
                await pilot.pause()
                self.assertEqual(tabs.active, "trash")

                app.model.trash_index = 0
                await pilot.press("u")
                await pilot.pause()
                self.assertIn("Restored", app.model.message)
                self.assertIn("5 Trash (1)", str(tabs.get_tab("trash").label))

                await pilot.press("X")
                await pilot.pause()
                self.assertIsInstance(app.screen, ConfirmScreen)
                await pilot.press("enter")
                await pilot.pause()
                self.assertIn("Emptied Trash", app.model.message)
                self.assertIn("5 Trash (0)", str(tabs.get_tab("trash").label))
                await pilot.press("ctrl+c")


if __name__ == "__main__":
    unittest.main()