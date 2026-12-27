"""Tests for the TUI data path, Textual shell, and CLI surface."""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import core.cli as cli
import tui
from core.store import MemoryStore

try:
    from textual.command import SearchIcon
    from textual.widgets import Checkbox, Footer, Input, Static, TabbedContent
    from textual.widgets._footer import FooterKey

    from core.sessions import SessionRecall
    from tui.app import MemoryTUIApp, _emit_terminal_title, _short_path
    from tui.screens import (
        FactEditorScreen,
        HelpScreen,
        SessionPurgeScreen,
        ThemePickerScreen,
    )
    from tui.screens.splash import SplashScreen, StartupErrorScreen
    from tui.theme import LOCAL_MEMORY_THEME, THEME_NAME
    from tui.widgets import BrandBanner, ReviewTable
    from tui.widgets.banner import BANNER_TEXT
    from tui.widgets.detail import _timestamp

    TEXTUAL_AVAILABLE = True
except ImportError:  # the headless data path still works without Textual
    TEXTUAL_AVAILABLE = False


class TUITests(unittest.TestCase):
    def test_smoke_test_exercises_store_and_restore(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-tui-") as tmp:
            result = tui.smoke_test(Path(tmp) / "tui.db")
        self.assertEqual(result["status"], "ok")
        self.assertTrue(result["restored"])
        self.assertGreaterEqual(result["search_hits"], 1)

    def test_smoke_test_runs_through_compatibility_entrypoint(self) -> None:
        plugin_dir = Path(__file__).resolve().parents[1]
        completed = subprocess.run(
            [sys.executable, "tui.py", "--smoke-test"],
            cwd=plugin_dir,
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        payload = json.loads(completed.stdout)
        self.assertEqual(payload["status"], "ok")
        self.assertNotIn("\033]0;", completed.stdout)

    def test_title_uses_dynamic_plugin_version(self) -> None:
        from tui.version import PLUGIN_VERSION, TUI_TITLE

        self.assertEqual(PLUGIN_VERSION, "1.5.0")
        self.assertEqual(TUI_TITLE, "local-memory v1.5.0")

    def test_pending_approve_and_reject_behavior(self) -> None:
        from tui.data import MemoryTUI

        with tempfile.TemporaryDirectory(prefix="lm-tui-pending-") as tmp:
            db_path = Path(tmp) / "tui.db"
            store = MemoryStore(db_path)
            approved = store.add_observation(
                "s-pending",
                "User prefers durable pending approvals",
                type="preference",
                confidence=0.95,
            )
            rejected = store.add_observation(
                "s-pending",
                "User prefers a pending item to reject",
                type="preference",
                confidence=0.95,
            )
            store.close()
            model = MemoryTUI(db_path)
            try:
                model.pending_index = next(
                    index
                    for index, row in enumerate(model.pending_rows)
                    if int(row["id"]) == int(approved["id"])
                )
                model.approve_selected()
                accepted = model.store.get_observation(int(approved["id"]))
                self.assertEqual(accepted["status"], "accepted")
                self.assertEqual(
                    [row["text"] for row in model.store.list_facts(limit=10)],
                    ["User prefers durable pending approvals"],
                )
                self.assertEqual(model.trash_count, 0)

                model.pending_index = next(
                    index
                    for index, row in enumerate(model.pending_rows)
                    if int(row["id"]) == int(rejected["id"])
                )
                model.reject_selected()
                rejected_row = model.store.get_observation(int(rejected["id"]))
                self.assertEqual(rejected_row["status"], "rejected")
                self.assertEqual(
                    [row["text"] for row in model.store.list_facts(limit=10)],
                    ["User prefers durable pending approvals"],
                )
                self.assertEqual(model.trash_count, 0)
            finally:
                model.close()


    def test_pending_approval_writes_one_audit_row_with_tui_actor(self) -> None:
        from tui.data import MemoryTUI

        with tempfile.TemporaryDirectory(prefix="lm-tui-approval-") as tmp:
            db_path = Path(tmp) / "tui.db"
            store = MemoryStore(db_path)
            target = store.add_fact("The API port is 8080", category="tool")
            observation = store.add_observation(
                "s-audit",
                "The API port is 9090",
                conflicts_with=int(target["id"]),
            )
            store.close()
            model = MemoryTUI(db_path)
            try:
                model.pending_index = next(
                    index
                    for index, row in enumerate(model.pending_rows)
                    if int(row.get("id") or 0) == int(observation["id"])
                )
                model.approve_selected()
                resolutions = model.store.conflict_resolutions_for_fact(
                    int(target["id"])
                )
                self.assertEqual(len(resolutions), 1)
                self.assertEqual(resolutions[0]["resolved_by"], "tui")
                self.assertEqual(
                    int(resolutions[0]["conflicting_fact_id"]),
                    int(target["id"]),
                )
                stored = model.store.get_observation(
                    int(observation["id"])
                )
                self.assertEqual(stored["status"], "accepted")
            finally:
                model.close()

    def test_review_badge_shows_coverage_and_partial_marker(self) -> None:
        from tui.data import review_badge

        coverage = {
            "pending": {"shown": 60, "total": 153},
            "lessons": {"shown": 60, "total": 60},
            "partial": True,
        }
        self.assertEqual(review_badge(120, coverage), "120/213 partial")
        self.assertEqual(
            review_badge(
                2,
                {
                    "pending": {"shown": 1, "total": 1},
                    "lessons": {"shown": 0, "total": 0},
                    "partial": False,
                },
            ),
            "2/2",
        )
        self.assertEqual(review_badge(0, None), "0/0")

    def test_load_review_uses_200_item_limit_and_stores_coverage(self) -> None:
        from tui.data import MemoryTUI

        with tempfile.TemporaryDirectory(prefix="lm-tui-review-limit-") as tmp:
            db_path = Path(tmp) / "tui.db"
            store = MemoryStore(db_path)
            for index in range(201):
                store.add_observation("s", f"Pending observation {index}")
            store.close()
            model = MemoryTUI(db_path)
            try:
                queue = model.load_review(force=True)
                self.assertEqual(len(model.review_items), 200)
                self.assertEqual(len(model.pending_rows), 200)
                self.assertEqual(
                    queue["coverage"]["pending"], {"shown": 200, "total": 201}
                )
                self.assertTrue(model.review_coverage["partial"])
            finally:
                model.close()

    def test_tui_pending_rows_isolate_peer_workspace_and_scope(self) -> None:
        from tui.data import MemoryTUI

        with tempfile.TemporaryDirectory(prefix="lm-tui-pending-scope-") as tmp:
            db_path = Path(tmp) / "tui.db"
            store = MemoryStore(db_path)
            store.add_observation(
                "s-alpha", "Alpha pending observation", scope_id="git:alpha"
            )
            store.add_observation(
                "s-beta", "Beta pending observation", scope_id="git:beta"
            )
            store.add_observation(
                "s-peer",
                "Other peer pending observation",
                peer_id="peer-b",
                scope_id="git:alpha",
            )
            store.add_session_learning(
                session_id="s-alpha",
                text="Alpha pending lesson",
                content_hash="c-alpha",
                watermark="1",
                workspace_id="hermes",
                scope_id="git:alpha",
            )
            store.add_session_learning(
                session_id="s-beta",
                text="Beta pending lesson",
                content_hash="c-beta",
                watermark="1",
                workspace_id="hermes",
                scope_id="git:beta",
            )
            store.close()
            model = MemoryTUI(db_path)
            try:
                model.scope_index = next(
                    index
                    for index, row in enumerate(model.scopes)
                    if row.get("workspace_id") == "hermes"
                    and row.get("scope_id") == "git:alpha"
                )
                model.refresh()
                texts = [str(row.get("text") or "") for row in model.pending_rows]
                self.assertIn("Alpha pending observation", texts)
                self.assertIn("Alpha pending lesson", texts)
                self.assertNotIn("Beta pending observation", texts)
                self.assertNotIn("Beta pending lesson", texts)
                self.assertNotIn("Other peer pending observation", texts)
            finally:
                model.close()

    def test_health_snapshot_caches_expensive_probes(self) -> None:
        from tui.data import MemoryTUI

        with tempfile.TemporaryDirectory(prefix="lm-tui-health-cache-") as tmp:
            db_path = Path(tmp) / "tui.db"
            store = MemoryStore(db_path)
            store.close()
            model = MemoryTUI(db_path)
            try:
                with mock.patch.object(
                    model.store, "quick_check", return_value="ok"
                ) as quick, mock.patch(
                    "tui.data.backup_status", return_value={"ok": True}
                ) as backup:
                    model.health_snapshot()
                    model.health_snapshot()
                self.assertEqual(quick.call_count, 1)
                self.assertEqual(backup.call_count, 1)
                model._health_cache = {}
                with mock.patch.object(
                    model.store, "quick_check", return_value="ok"
                ) as quick_again, mock.patch(
                    "tui.data.backup_status", return_value={"ok": True}
                ) as backup_again:
                    model.health_snapshot()
                self.assertEqual(quick_again.call_count, 1)
                self.assertEqual(backup_again.call_count, 1)
            finally:
                model.close()

    def test_compaction_invalidates_cached_health_probes(self) -> None:
        from tui.data import MemoryTUI

        with tempfile.TemporaryDirectory(prefix="lm-tui-health-invalidate-") as tmp:
            db_path = Path(tmp) / "tui.db"
            store = MemoryStore(db_path)
            store.add_fact("Fact kept across compaction")
            store.close()
            model = MemoryTUI(db_path)
            try:
                with mock.patch.object(
                    model.store, "quick_check", return_value="ok"
                ) as quick, mock.patch(
                    "tui.data.backup_status", return_value={"ok": True}
                ):
                    model.health_snapshot()
                    self.assertEqual(quick.call_count, 1)
                    # Compaction rewrites the database file, so the cached
                    # integrity probe must be re-measured, not served stale.
                    model.compact_database()
                    model.health_snapshot()
                self.assertEqual(quick.call_count, 2)
            finally:
                model.close()

    def test_soft_delete_and_undo(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-tui-") as tmp:
            store = MemoryStore(Path(tmp) / "tui.db")
            try:
                fact = store.add_fact("temporary", workspace_id="hermes")
                result = store.forget_fact(
                    int(fact["id"]), workspace_id="hermes"
                )
                self.assertEqual(result["status"], "forgotten")
                self.assertEqual(store.list_facts(workspace_id="hermes"), [])
                restored = store.restore_fact(
                    int(fact["id"]), workspace_id="hermes"
                )
                self.assertEqual(restored["status"], "restored")
                self.assertEqual(
                    store.list_facts(workspace_id="hermes")[0]["text"],
                    "temporary",
                )
            finally:
                store.close()

    def test_all_cli_subcommands_have_help(self) -> None:
        parser = argparse.ArgumentParser(prog="hermes")
        subs = parser.add_subparsers()
        lm = subs.add_parser("local-memory")
        cli.register_cli(lm)
        action = next(
            item
            for item in lm._actions
            if isinstance(item, argparse._SubParsersAction)
        )
        for name in action.choices:
            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout):
                with self.assertRaises(SystemExit) as raised:
                    parser.parse_args(["local-memory", name, "--help"])
            self.assertEqual(raised.exception.code, 0)
            self.assertIn("usage:", stdout.getvalue())


@unittest.skipUnless(TEXTUAL_AVAILABLE, "textual is not installed")
class TextualTUITests(unittest.IsolatedAsyncioTestCase):
    async def _wait_until(self, pilot, predicate, *, timeout: float = 5.0) -> None:
        """Boundedly pump Textual's message pump until state settles."""

        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if predicate():
                return
            await pilot.pause(0.05)
        self.assertTrue(predicate(), "Textual state did not settle before timeout")

    def test_app_title_and_tty_only_osc_sequence(self) -> None:
        self.assertEqual(MemoryTUIApp.TITLE, "local-memory v1.5.0")

        class TTY(io.StringIO):
            def isatty(self) -> bool:
                return True

        tty = TTY()
        self.assertTrue(
            _emit_terminal_title("local-memory v1.5.0", stream=tty)
        )
        self.assertEqual(tty.getvalue(), "\033]0;local-memory v1.5.0\007")

        plain = io.StringIO()
        self.assertFalse(
            _emit_terminal_title("local-memory v1.5.0", stream=plain)
        )
        self.assertEqual(plain.getvalue(), "")

    def test_short_path_and_compact_timestamps(self) -> None:
        self.assertEqual(
            _short_path(Path.home() / ".hermes" / "local_memory.db"),
            "~/.hermes/local_memory.db",
        )
        self.assertEqual(
            _timestamp("2026-12-03T15:36:27+00:00"),
            "2026-12-03 15:36",
        )

    async def test_context_preview_tab_renders_block_and_budget(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-tui-preview-") as tmp:
            db_path = Path(tmp) / "tui.db"
            store = MemoryStore(db_path)
            store.add_fact("User prefers coffee", category="user_pref")
            store.close()
            app = MemoryTUIApp(db_path)
            async with app.run_test(size=(120, 40)) as pilot:
                await pilot.press("7")
                tabs = app.query_one("#tabs", TabbedContent)
                await self._wait_until(pilot, lambda: tabs.active == "context")
                query = app.query_one("#preview-query", Input)
                budget = app.query_one("#preview-budget", Input)
                output_widget = app.query_one("#preview-output", Static)
                await self._wait_until(
                    pilot,
                    lambda: (
                        query.region.width > 0
                        and query.region.height > 0
                        and budget.region.width > 0
                        and budget.region.height > 0
                        and output_widget.region.width > 0
                        and output_widget.region.height > 0
                        and "Local Memory preview"
                        in str(getattr(output_widget, "visual", ""))
                    ),
                    timeout=10.0,
                )
                self.assertGreater(query.region.width, 0)
                self.assertGreater(query.region.height, 0)
                self.assertGreater(budget.region.width, 0)
                self.assertGreater(budget.region.height, 0)
                self.assertGreater(output_widget.region.width, 0)
                self.assertGreater(output_widget.region.height, 0)
                self.assertIn(
                    "Local Memory preview",
                    str(getattr(output_widget, "visual", "")),
                )

                query.value = "coffee"
                app.action_preview_context()
                await self._wait_until(
                    pilot,
                    lambda: "FACTS"
                    in str(getattr(output_widget, "visual", "")),
                    timeout=10.0,
                )
                output = str(getattr(output_widget, "visual", ""))
                self.assertIn("FACTS", output)
                self.assertIn("Budget & diagnostics", output)
                self.assertIn("historical", output.lower())
                self.assertIn("fact pool", output)

                app._set_status("Feedback: switch to 1 Facts and select a fact first")
                app.action_show_tab("facts")
                await self._wait_until(
                    pilot,
                    lambda: "Feedback:"
                    not in str(
                        getattr(
                            app.query_one("#status-line", Static),
                            "visual",
                            "",
                        )
                    ),
                )
                await pilot.press("ctrl+c")
                await self._wait_until(pilot, lambda: not app.is_running)

    async def test_escape_clears_search_and_restores_table_focus(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-tui-") as tmp:
            db_path = Path(tmp) / "tui.db"
            store = MemoryStore(db_path)
            store.add_fact("User suka kopi", category="user_pref")
            store.close()
            app = MemoryTUIApp(db_path)
            async with app.run_test(size=(120, 40)) as pilot:
                await pilot.press("/")
                await pilot.press("k", "o", "p", "i")
                await pilot.pause()
                self.assertEqual(app.model.query, "kopi")
                self.assertEqual(app.focused.id, "search")

                await pilot.press("escape")
                await pilot.pause()
                self.assertEqual(app.model.query, "")
                self.assertEqual(app.query_one("#search").value, "")
                self.assertEqual(app.focused.id, "facts-table")
                await pilot.press("ctrl+c")

    async def test_escape_dismisses_editor_help_and_palette(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-tui-") as tmp:
            db_path = Path(tmp) / "tui.db"
            store = MemoryStore(db_path)
            store.add_fact("User suka kopi")
            store.close()
            app = MemoryTUIApp(db_path)
            async with app.run_test(size=(120, 40)) as pilot:
                await pilot.press("n")
                await pilot.pause()
                self.assertIsInstance(app.screen, FactEditorScreen)
                await pilot.press("escape")
                await pilot.pause()
                self.assertNotIsInstance(app.screen, FactEditorScreen)

                await pilot.press("?")
                await pilot.pause()
                self.assertIsInstance(app.screen, HelpScreen)
                await pilot.press("escape")
                for _ in range(20):
                    if not isinstance(app.screen, HelpScreen):
                        break
                    await pilot.pause(0.05)
                self.assertNotIsInstance(app.screen, HelpScreen)

                await pilot.press("ctrl+p")
                await pilot.pause()
                self.assertEqual(type(app.screen).__name__, "CommandPalette")
                await pilot.press("escape")
                await pilot.pause()
                self.assertNotEqual(type(app.screen).__name__, "CommandPalette")
                await pilot.press("ctrl+c")

    async def test_custom_theme_live_preview_apply_and_revert(self) -> None:
        self.assertEqual(LOCAL_MEMORY_THEME.name, THEME_NAME)
        self.assertEqual(LOCAL_MEMORY_THEME.primary, "#10B981")
        with tempfile.TemporaryDirectory(prefix="lm-tui-") as tmp:
            db_path = Path(tmp) / "tui.db"
            store = MemoryStore(db_path)
            store.add_fact("User suka kopi")
            store.close()
            app = MemoryTUIApp(db_path)
            async with app.run_test(size=(120, 40)) as pilot:
                await pilot.pause()
                self.assertEqual(app.theme, THEME_NAME)
                self.assertIn(THEME_NAME, app.available_themes)

                original_background = app.screen.styles.background
                app.theme = "textual-light"
                await pilot.pause()
                self.assertNotEqual(
                    app.screen.styles.background, original_background
                )
                app.theme = THEME_NAME
                await pilot.pause()

                original = app.theme
                app.action_change_theme()
                await pilot.pause()
                self.assertIsInstance(app.screen, ThemePickerScreen)
                await pilot.press("down")
                await pilot.pause()
                self.assertNotEqual(app.theme, original)

                await pilot.press("escape")
                await pilot.pause()
                self.assertEqual(app.theme, original)
                self.assertNotIsInstance(app.screen, ThemePickerScreen)

                app.action_change_theme()
                await pilot.pause()
                await pilot.press("down")
                await pilot.pause()
                previewed = app.theme
                await pilot.press("enter")
                await pilot.pause()
                self.assertEqual(app.theme, previewed)
                self.assertNotIsInstance(app.screen, ThemePickerScreen)
                await pilot.press("ctrl+c")

    async def test_command_palette_hides_search_icon(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-tui-") as tmp:
            db_path = Path(tmp) / "tui.db"
            store = MemoryStore(db_path)
            store.add_fact("User suka kopi")
            store.close()
            app = MemoryTUIApp(db_path)
            async with app.run_test(size=(120, 40)) as pilot:
                await pilot.press("ctrl+p")
                await pilot.pause()
                icons = list(app.screen.query(SearchIcon))
                self.assertEqual(len(icons), 1)
                self.assertFalse(icons[0].display)
                await pilot.press("escape")
                await pilot.press("ctrl+c")

    async def test_banner_asset_and_single_palette_entry(self) -> None:
        self.assertEqual(len(BANNER_TEXT.splitlines()), 3)
        self.assertIn(
            "Local-first memory for AI agents · One SQLite file, zero cloud",
            BANNER_TEXT,
        )
        with tempfile.TemporaryDirectory(prefix="lm-tui-") as tmp:
            db_path = Path(tmp) / "tui.db"
            store = MemoryStore(db_path)
            store.add_fact("User suka kopi")
            store.close()
            app = MemoryTUIApp(db_path)
            async with app.run_test(size=(120, 40)) as pilot:
                await pilot.pause()
                self.assertEqual(list(app.query(BrandBanner)), [])
                palette_entries = [
                    key
                    for key in app.query_one(Footer).query(FooterKey)
                    if key.key == "ctrl+p"
                ]
                self.assertEqual(len(palette_entries), 1)

                await pilot.resize_terminal(80, 24)
                await pilot.pause()
                self.assertEqual(list(app.query(BrandBanner)), [])
                await pilot.press("ctrl+c")

    def _seed_purge_session(self, db_path: Path, *, session_id: str = "s1") -> None:
        store = MemoryStore(db_path)
        try:
            store.archive_turn(
                session_id,
                "We discussed a durable project convention for the TUI.",
                "Noted, that convention is durable and specific.",
                turn_id="turn-1",
            )
            store.add_fact(
                "Session-linked durable fact",
                source_session_id=session_id,
            )
            sessions = SessionRecall(db_path, store=store)
            sessions.upsert_summary(
                session_id,
                "We discussed a durable project convention.",
                title="Purge test session",
                message_count=2,
            )
        finally:
            store.close()

    async def test_footer_is_compact_and_contextual(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-tui-footer-") as tmp:
            db_path = Path(tmp) / "tui.db"
            store = MemoryStore(db_path)
            store.add_fact("User suka kopi")
            store.close()
            app = MemoryTUIApp(db_path)
            async with app.run_test(size=(80, 24)) as pilot:
                await pilot.pause()

                def entries() -> set[tuple[str, str]]:
                    return {
                        (key.key_display, key.description)
                        for key in app.query_one(Footer).query(FooterKey)
                    }

                global_entries = {
                    ("q", "Quit"),
                    ("?", "Help"),
                    ("/", "Search"),
                    ("^p", "Palette"),
                }
                facts = entries()
                self.assertEqual(
                    facts,
                    global_entries
                    | {
                        ("n", "Add"),
                        ("e", "Edit"),
                        ("P", "Pin"),
                        ("d", "Delete"),
                        ("u", "Undo"),
                    },
                )
                self.assertEqual(
                    len(
                        [
                            key
                            for key in app.query_one(Footer).query(FooterKey)
                            if key.key == "ctrl+p"
                        ]
                    ),
                    1,
                )
                footer = app.query_one(Footer)
                self.assertLessEqual(footer.virtual_size.width, footer.size.width)

                tabs = app.query_one("#tabs", TabbedContent)
                await pilot.press("3")
                await self._wait_until(pilot, lambda: tabs.active == "sessions")
                await pilot.pause()
                self.assertEqual(
                    entries(),
                    global_entries
                    | {("⏎", "Inspect"), ("d", "Purge session")},
                )

                await pilot.press("5")
                await self._wait_until(pilot, lambda: tabs.active == "health")
                await pilot.pause()
                self.assertEqual(
                    entries(), global_entries | {("c", "Compact DB")}
                )

                await pilot.press("4")
                await self._wait_until(pilot, lambda: tabs.active == "pending")
                await pilot.pause()
                self.assertEqual(
                    entries(),
                    global_entries
                    | {("a", "Approve"), ("x", "Reject")},
                )
                footer = app.query_one(Footer)
                self.assertLessEqual(footer.virtual_size.width, footer.size.width)

                await pilot.press("2")
                await self._wait_until(pilot, lambda: tabs.active == "facts")
                descriptions = {description for _, description in entries()}
                for hidden in (
                    "Refresh",
                    "Preview context",
                    "Un-supersede",
                    "Helpful",
                    "Trace/Trash",
                ):
                    self.assertNotIn(hidden, descriptions)
                await pilot.press("ctrl+c")
                await self._wait_until(pilot, lambda: not app.is_running)

    async def test_pending_footer_actions_approve_reject_and_empty_safety(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-tui-pending-actions-") as tmp:
            db_path = Path(tmp) / "tui.db"
            store = MemoryStore(db_path)
            approved = store.add_observation(
                "s-pending",
                "Approve through the pending footer",
                type="preference",
                confidence=0.95,
            )
            rejected = store.add_observation(
                "s-pending",
                "Reject through the pending footer",
                type="preference",
                confidence=0.95,
            )
            store.close()
            app = MemoryTUIApp(db_path)
            async with app.run_test(size=(80, 24)) as pilot:
                tabs = app.query_one("#tabs", TabbedContent)
                await pilot.press("4")
                await self._wait_until(pilot, lambda: tabs.active == "pending")
                await pilot.pause()

                app.model.pending_index = next(
                    index
                    for index, row in enumerate(app.model.pending_rows)
                    if int(row["id"]) == int(approved["id"])
                )
                await pilot.press("a")
                await self._wait_until(
                    pilot,
                    lambda: app.model.store.get_observation(
                        int(approved["id"])
                    )["status"]
                    == "accepted",
                )
                self.assertEqual(app.model.trash_count, 0)
                self.assertIn("Observation", app.model.message)

                app.model.pending_index = next(
                    index
                    for index, row in enumerate(app.model.pending_rows)
                    if int(row["id"]) == int(rejected["id"])
                )
                await pilot.press("x")
                await self._wait_until(
                    pilot,
                    lambda: app.model.store.get_observation(
                        int(rejected["id"])
                    )["status"]
                    == "rejected",
                )
                self.assertEqual(app.model.trash_count, 0)
                self.assertIn("Rejected observation", app.model.message)

                await pilot.press("a")
                await pilot.pause()
                self.assertEqual(
                    app.model.message, "No pending item selected"
                )
                await pilot.press("x")
                await pilot.pause()
                self.assertEqual(
                    app.model.message, "No pending item selected"
                )
                await pilot.press("ctrl+c")
                await self._wait_until(pilot, lambda: not app.is_running)

    async def test_session_purge_modal_defaults_to_keeping_facts(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-tui-purge-") as tmp:
            db_path = Path(tmp) / "tui.db"
            self._seed_purge_session(db_path)
            app = MemoryTUIApp(db_path)
            async with app.run_test(size=(120, 40)) as pilot:
                await pilot.press("3")
                await pilot.pause()
                await pilot.press("d")
                await self._wait_until(
                    pilot, lambda: isinstance(app.screen, SessionPurgeScreen)
                )
                checkbox = app.screen.query_one(
                    "#purge-include-facts", Checkbox
                )
                self.assertFalse(checkbox.value)
                await pilot.press("enter")
                await self._wait_until(
                    pilot, lambda: len(app.model.session_rows) == 0
                )
                facts = app.model.store.list_facts(limit=10)
                self.assertEqual(
                    [row["text"] for row in facts],
                    ["Session-linked durable fact"],
                )
                await pilot.press("ctrl+c")
                await self._wait_until(pilot, lambda: not app.is_running)

    async def test_session_purge_modal_can_include_facts(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-tui-purge-") as tmp:
            db_path = Path(tmp) / "tui.db"
            self._seed_purge_session(db_path)
            app = MemoryTUIApp(db_path)
            async with app.run_test(size=(120, 40)) as pilot:
                await pilot.press("3")
                await pilot.pause()
                await pilot.press("d")
                await self._wait_until(
                    pilot, lambda: isinstance(app.screen, SessionPurgeScreen)
                )
                checkbox = app.screen.query_one(
                    "#purge-include-facts", Checkbox
                )
                checkbox.value = True
                await pilot.pause()
                await pilot.press("enter")
                await self._wait_until(
                    pilot, lambda: len(app.model.session_rows) == 0
                )
                self.assertEqual(app.model.store.list_facts(limit=10), [])
                await pilot.press("ctrl+c")
                await self._wait_until(pilot, lambda: not app.is_running)

    async def test_session_purge_cancel_changes_nothing(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-tui-purge-") as tmp:
            db_path = Path(tmp) / "tui.db"
            self._seed_purge_session(db_path)
            app = MemoryTUIApp(db_path)
            async with app.run_test(size=(120, 40)) as pilot:
                await pilot.press("3")
                await pilot.pause()
                await pilot.press("d")
                await self._wait_until(
                    pilot, lambda: isinstance(app.screen, SessionPurgeScreen)
                )
                await pilot.press("escape")
                await self._wait_until(
                    pilot, lambda: not isinstance(app.screen, SessionPurgeScreen)
                )
                self.assertEqual(len(app.model.session_rows), 1)
                self.assertEqual(
                    [row["text"] for row in app.model.store.list_facts(limit=10)],
                    ["Session-linked durable fact"],
                )
                await pilot.press("ctrl+c")
                await self._wait_until(pilot, lambda: not app.is_running)

    async def test_health_compact_action_reports_result(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-tui-compact-") as tmp:
            db_path = Path(tmp) / "tui.db"
            store = MemoryStore(db_path)
            store.add_fact("User suka kopi")
            store.close()
            app = MemoryTUIApp(db_path)
            async with app.run_test(size=(120, 40)) as pilot:
                await pilot.press("5")
                tabs = app.query_one("#tabs", TabbedContent)
                await self._wait_until(pilot, lambda: tabs.active == "health")
                await pilot.press("c")
                await self._wait_until(
                    pilot, lambda: "Compacted database" in app.model.message
                )
                status = app.query_one("#status-line", Static)
                self.assertIn(
                    "Compacted database",
                    str(getattr(status, "visual", "")),
                )
                self.assertEqual(app.model.store.quick_check(), "ok")
                await pilot.press("ctrl+c")
                await self._wait_until(pilot, lambda: not app.is_running)

    async def test_numbered_tabs_help_palette_and_graceful_quit(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-tui-") as tmp:
            db_path = Path(tmp) / "tui.db"
            store = MemoryStore(db_path)
            store.add_fact("User suka kopi", category="user_pref")
            store.add_observation(
                "s1", "User mencoba Textual", type="project", confidence=0.8
            )
            store.close()

            app = MemoryTUIApp(db_path)
            async with app.run_test(size=(120, 40)) as pilot:
                tabs = app.query_one("#tabs", TabbedContent)
                await self._wait_until(
                    pilot,
                    lambda: app._snapshot_ready and tabs.active == "facts",
                )
                self.assertTrue(app.query(Footer))

                await pilot.press("3")
                await self._wait_until(pilot, lambda: tabs.active == "sessions")

                await pilot.press("4")
                await self._wait_until(pilot, lambda: tabs.active == "pending")

                await pilot.press("2")
                await self._wait_until(pilot, lambda: tabs.active == "facts")
                await pilot.press("/")
                await self._wait_until(
                    pilot,
                    lambda: app.focused is not None
                    and app.focused.id == "search",
                )
                await pilot.press("k", "o", "p", "i")
                await self._wait_until(
                    pilot,
                    lambda: app.model.query == "kopi"
                    and len(app.model.fact_rows) == 1,
                )

                await pilot.press("ctrl+p")
                await self._wait_until(
                    pilot, lambda: type(app.screen).__name__ == "CommandPalette"
                )

                await pilot.press("escape")
                await self._wait_until(pilot, lambda: len(app.screen_stack) == 1)

                await pilot.press("?")
                await self._wait_until(pilot, lambda: isinstance(app.screen, HelpScreen))
                app.screen.dismiss(None)
                await self._wait_until(
                    pilot, lambda: not isinstance(app.screen, HelpScreen)
                )
                await pilot.press("ctrl+c")
                await self._wait_until(pilot, lambda: not app.is_running)
                self.assertFalse(app.is_running)


    def test_review_empty_state_reports_partial_scan(self) -> None:
        from tui.widgets.detail import DetailPane

        pane = DetailPane()
        pane.show_review(
            None,
            coverage={
                "facts": {"shown": 500, "total": 501},
                "pending": {"shown": 0, "total": 0},
                "lessons": {"shown": 0, "total": 0},
                "pairs": {"scanned": 3, "total": 10},
                "partial": True,
            },
        )
        text = str(
            getattr(pane, "renderable", getattr(pane, "content", ""))
        )
        self.assertIn("scanned subset", text)
        self.assertIn("facts 500/501", text)
        self.assertIn("partial", text)
        pane.show_review(None, coverage={"partial": False})
        text = str(
            getattr(pane, "renderable", getattr(pane, "content", ""))
        )
        self.assertEqual(text, "Review queue is clear.")

    async def test_review_tab_renders_and_resolves_conflict_and_pending(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-tui-review-") as tmp:
            db_path = Path(tmp) / "tui.db"
            store = MemoryStore(db_path)
            store.add_fact("The API port is 8080", category="tool")
            store.add_fact("The API port is 9090", category="tool")
            store.add_observation("s-review", "User prefers dark mode")
            store.close()

            app = MemoryTUIApp(db_path)
            async with app.run_test(size=(120, 40)) as pilot:
                tabs = app.query_one("#tabs", TabbedContent)
                await pilot.press("1")
                await self._wait_until(pilot, lambda: tabs.active == "review")
                await self._wait_until(
                    pilot, lambda: len(app.model.review_items) == 2
                )
                self.assertEqual(app.focused.id, "review-table")
                self.assertEqual(len(app.query_one(ReviewTable).rows), 2)
                self.assertIn("1 Review (2/2)", str(tabs.get_tab("review").label))

                await pilot.press("k")
                await self._wait_until(
                    pilot,
                    lambda: app.model.review_counts.get("conflict") == 0
                    and len(app.model.review_items) == 1,
                )
                self.assertIn("kept", app.model.message)
                facts = app.model.store.list_active_facts(limit=10)
                self.assertEqual(
                    [row["text"] for row in facts], ["The API port is 8080"]
                )

                await pilot.press("a")
                await self._wait_until(
                    pilot,
                    lambda: app.model.review_counts.get("pending") == 0
                    and not app.model.review_items,
                )
                self.assertIn("approved", app.model.message)
                self.assertIsNone(app.model.selected_review())
                await pilot.press("ctrl+c")
                await self._wait_until(pilot, lambda: not app.is_running)


@unittest.skipUnless(TEXTUAL_AVAILABLE, "textual is not installed")
class TUIStartupAndNavigationTests(unittest.IsolatedAsyncioTestCase):
    """Regressions for the v1.0.4-style fast startup and instant navigation."""

    async def _wait_until(self, pilot, predicate, *, timeout: float = 5.0) -> None:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if predicate():
                return
            await pilot.pause(0.05)
        self.assertTrue(predicate(), "TUI state did not settle before timeout")

    async def _wait_ready(self, pilot, app, *, timeout: float = 5.0) -> None:
        await self._wait_until(pilot, lambda: app._snapshot_ready, timeout=timeout)

    def _seed(self, db_path: Path) -> None:
        store = MemoryStore(db_path)
        try:
            store.add_fact("User suka kopi", category="user_pref")
            store.add_observation(
                "s1",
                "User prefers tea",
                type="preference",
                confidence=0.9,
            )
        finally:
            store.close()

    def test_constructor_defers_database_work(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-tui-defer-") as tmp:
            db_path = Path(tmp) / "tui.db"
            with mock.patch("tui.data.MemoryStore") as memory_store:
                app = MemoryTUIApp(db_path)
                self.assertFalse(memory_store.called)
                self.assertIsNone(app.model.store)
                self.assertFalse(app._load_started)
                self.assertFalse(db_path.exists())
            app.model.close()

    async def test_splash_mounts_before_initial_load_completes(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-tui-splash-load-") as tmp:
            db_path = Path(tmp) / "tui.db"
            self._seed(db_path)
            app = MemoryTUIApp(db_path, show_splash=True)
            started = threading.Event()
            release = threading.Event()
            original_load = app._load_initial_model

            def slow_load():
                started.set()
                release.wait(10.0)
                return original_load()

            app._load_initial_model = slow_load
            with mock.patch.object(
                SplashScreen, "_auto_dismiss", lambda self: None
            ):
                async with app.run_test(size=(120, 40)) as pilot:
                    await self._wait_until(pilot, started.is_set)
                    self.assertIsInstance(app.screen, SplashScreen)
                    self.assertFalse(app._snapshot_ready)
                    self.assertIsNone(app.model.store)
                    release.set()
                    await self._wait_ready(pilot, app)
                    self.assertIsInstance(app.screen, SplashScreen)
                    await pilot.press("enter")
                    await self._wait_until(
                        pilot,
                        lambda: not isinstance(app.screen, SplashScreen),
                    )
                    await pilot.pause()
                    self.assertEqual(len(app.model.fact_rows), 1)
                    await pilot.press("ctrl+c")
                    await self._wait_until(
                        pilot, lambda: not app.is_running
                    )

    async def test_slow_loader_keeps_splash_timers_and_keys_live(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-tui-slow-load-") as tmp:
            db_path = Path(tmp) / "tui.db"
            self._seed(db_path)
            app = MemoryTUIApp(db_path, show_splash=True)
            started = threading.Event()
            release = threading.Event()
            original_load = app._load_initial_model

            def slow_load():
                started.set()
                release.wait(10.0)
                return original_load()

            app._load_initial_model = slow_load
            with mock.patch.object(
                SplashScreen, "_auto_dismiss", lambda self: None
            ):
                async with app.run_test(size=(120, 40)) as pilot:
                    await self._wait_until(pilot, started.is_set)
                    splash = app.screen
                    self.assertIsInstance(splash, SplashScreen)
                    frame = splash._frame
                    await self._wait_until(
                        pilot, lambda: splash._frame > frame
                    )
                    self.assertIsInstance(app.screen, SplashScreen)
                    self.assertGreater(splash._frame, frame)
                    # A key must skip the splash while the loader is paused.
                    await pilot.press("enter")
                    await self._wait_until(
                        pilot,
                        lambda: not isinstance(app.screen, SplashScreen),
                    )
                    self.assertTrue(app.is_running)
                    release.set()
                    await self._wait_ready(pilot, app)
                    await pilot.press("ctrl+c")
                    await self._wait_until(
                        pilot, lambda: not app.is_running
                    )

    async def test_database_failure_shows_error_and_exits_cleanly(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-tui-fail-") as tmp:
            db_path = Path(tmp) / "not-a-database"
            db_path.mkdir()
            app = MemoryTUIApp(db_path)
            async with app.run_test(size=(120, 40)) as pilot:
                await self._wait_until(
                    pilot,
                    lambda: isinstance(app.screen, StartupErrorScreen),
                    timeout=10.0,
                )
                self.assertEqual(app._exit_code, 1)
                self.assertTrue(app._startup_error)
                await pilot.press("q")
                await self._wait_until(pilot, lambda: not app.is_running)

    async def test_review_tab_render_uses_cached_queue(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-tui-review-cache-") as tmp:
            db_path = Path(tmp) / "tui.db"
            self._seed(db_path)
            app = MemoryTUIApp(db_path)
            async with app.run_test(size=(120, 40)) as pilot:
                await self._wait_ready(pilot, app)
                calls: list[bool] = []
                original = app.model.load_review

                def counting(*args, **kwargs):
                    calls.append(bool(kwargs.get("force")))
                    return original(*args, **kwargs)

                app.model.load_review = counting
                tabs = app.query_one("#tabs", TabbedContent)
                await pilot.press("1")
                await self._wait_until(
                    pilot,
                    lambda: tabs.active == "review"
                    and not app._review_loading
                    and len(app.model.review_items) == 1,
                )
                self.assertEqual(calls, [True])
                await pilot.press("2")
                await self._wait_until(
                    pilot, lambda: tabs.active == "facts"
                )
                await pilot.press("1")
                await self._wait_until(
                    pilot, lambda: tabs.active == "review"
                )
                await pilot.pause(0.2)
                self.assertEqual(calls, [True])
                self.assertIn(
                    "1 Review (1/1)", str(tabs.get_tab("review").label)
                )
                self.assertEqual(app.focused.id, "review-table")
                await pilot.press("ctrl+c")
                await self._wait_until(pilot, lambda: not app.is_running)

    async def test_health_tab_starts_one_background_refresh(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-tui-health-") as tmp:
            db_path = Path(tmp) / "tui.db"
            self._seed(db_path)
            app = MemoryTUIApp(db_path)
            async with app.run_test(size=(120, 40)) as pilot:
                await self._wait_ready(pilot, app)
                calls: list[int] = []
                original = app.model.health_snapshot

                def counting():
                    calls.append(1)
                    return original()

                app.model.health_snapshot = counting
                tabs = app.query_one("#tabs", TabbedContent)
                await pilot.press("5")
                await self._wait_until(
                    pilot,
                    lambda: tabs.active == "health"
                    and not app._health_loading
                    and len(calls) == 1,
                )
                self.assertEqual(len(calls), 1)
                await pilot.press("4")
                await self._wait_until(
                    pilot, lambda: tabs.active == "pending"
                )
                await pilot.press("5")
                await self._wait_until(
                    pilot,
                    lambda: tabs.active == "health"
                    and not app._health_loading
                    and len(calls) == 2,
                )
                self.assertEqual(len(calls), 2)
                await pilot.press("ctrl+c")
                await self._wait_until(pilot, lambda: not app.is_running)

    async def test_review_badge_waits_for_coverage_snapshot(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-tui-badge-") as tmp:
            db_path = Path(tmp) / "tui.db"
            self._seed(db_path)
            app = MemoryTUIApp(db_path)
            async with app.run_test(size=(120, 40)) as pilot:
                await self._wait_ready(pilot, app)
                tabs = app.query_one("#tabs", TabbedContent)
                self.assertEqual(
                    str(tabs.get_tab("review").label), "1 Review (0)"
                )
                await pilot.press("1")
                await self._wait_until(
                    pilot,
                    lambda: tabs.active == "review"
                    and not app._review_loading
                    and "/" in str(tabs.get_tab("review").label),
                )
                self.assertIn("1/1", str(tabs.get_tab("review").label))
                await pilot.press("ctrl+c")
                await self._wait_until(pilot, lambda: not app.is_running)

    async def test_mouse_tab_click_focuses_active_pane(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-tui-mouse-") as tmp:
            db_path = Path(tmp) / "tui.db"
            self._seed(db_path)
            app = MemoryTUIApp(db_path)
            async with app.run_test(size=(120, 40)) as pilot:
                await self._wait_ready(pilot, app)
                tabs = app.query_one("#tabs", TabbedContent)
                for tab, table_id in (
                    ("sessions", "sessions-table"),
                    ("pending", "pending-table"),
                    ("facts", "facts-table"),
                ):
                    await pilot.click(tabs.get_tab(tab))
                    await self._wait_until(
                        pilot, lambda t=tab: tabs.active == t
                    )
                    await self._wait_until(
                        pilot,
                        lambda widget=table_id: getattr(
                            app.focused, "id", None
                        )
                        == widget,
                    )
                await pilot.press("ctrl+c")
                await self._wait_until(pilot, lambda: not app.is_running)

    async def test_automatic_focus_keeps_explicit_search_focus(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-tui-search-focus-") as tmp:
            db_path = Path(tmp) / "tui.db"
            self._seed(db_path)
            app = MemoryTUIApp(db_path)
            async with app.run_test(size=(120, 40)) as pilot:
                await self._wait_ready(pilot, app)
                await pilot.press("/")
                await pilot.press("k", "o", "p", "i")
                await pilot.pause(0.4)
                self.assertEqual(app.focused.id, "search")
                self.assertEqual(app.model.query, "kopi")
                await pilot.press("ctrl+c")
                await self._wait_until(pilot, lambda: not app.is_running)

    async def test_navigation_does_not_reload_cached_data(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-tui-nav-") as tmp:
            db_path = Path(tmp) / "tui.db"
            self._seed(db_path)
            app = MemoryTUIApp(db_path)
            async with app.run_test(size=(120, 40)) as pilot:
                await self._wait_ready(pilot, app)
                version = app.model.data_version
                tabs = app.query_one("#tabs", TabbedContent)
                with mock.patch.object(
                    app.model, "refresh", wraps=app.model.refresh
                ) as refresh:
                    for key, tab in (
                        ("2", "facts"),
                        ("3", "sessions"),
                        ("4", "pending"),
                        ("5", "health"),
                        ("6", "trash"),
                        ("7", "context"),
                    ):
                        await pilot.press(key)
                        await self._wait_until(
                            pilot, lambda t=tab: tabs.active == t
                        )
                    await self._wait_until(
                        pilot, lambda: not app._preview_loading
                    )
                    await self._wait_until(
                        pilot, lambda: not app._health_loading
                    )
                    self.assertEqual(refresh.call_count, 0)
                self.assertEqual(app.model.data_version, version)
                await pilot.press("ctrl+c")
                await self._wait_until(pilot, lambda: not app.is_running)


if __name__ == "__main__":
    unittest.main()