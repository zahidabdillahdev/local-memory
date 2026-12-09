"""Textual application for local-memory TUI v2."""

from __future__ import annotations

import sqlite3
import sys
from pathlib import Path
from typing import Any, Sequence

from textual import events
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.widgets import Footer, Header, Input, Static, TabbedContent, TabPane
from textual.worker import Worker, WorkerState

from .commands import MemoryCommandProvider
from .data import MemoryTUI, TUIStartupError
from .screens import (
    ConfirmScreen,
    FactEditorScreen,
    HelpScreen,
    SessionPurgeScreen,
    SplashScreen,
    ThemePickerScreen,
    TraceScreen,
)
from .theme import LOCAL_MEMORY_THEME, THEME_NAME
from .version import TUI_TITLE
from .widgets import (
    DetailPane,
    DoctorPane,
    FactTable,
    PendingTable,
    ReviewTable,
    ScopeList,
    SessionTable,
    TrashTable,
)

try:
    from ..core.config import save_user_config_keys
except ImportError:  # direct import from the plugin directory
    from core.config import save_user_config_keys

TAB_IDS = (
    "review",
    "facts",
    "sessions",
    "pending",
    "health",
    "trash",
    "context",
)


def _short_path(path: str | Path) -> str:
    """Render a home-relative path with ``~`` when possible."""

    value = Path(path).expanduser()
    try:
        return f"~/{value.relative_to(Path.home())}"
    except ValueError:
        return str(value)


def _emit_terminal_title(title: str, *, stream: Any = None) -> bool:
    """Set the terminal title only for an interactive TTY stream."""

    output = sys.stdout if stream is None else stream
    isatty = getattr(output, "isatty", None)
    if not callable(isatty) or not isatty():
        return False
    output.write(f"\033]0;{title}\007")
    flush = getattr(output, "flush", None)
    if callable(flush):
        flush()
    return True


class MemoryTUIApp(App[None]):
    """Keyboard-first local-memory browser with numbered tabs."""

    CSS_PATH = "styles.tcss"
    TITLE = TUI_TITLE
    COMMAND_PALETTE_BINDING = "ctrl+p"
    COMMANDS = set(App.COMMANDS) | {MemoryCommandProvider}
    BINDINGS = [
        Binding("ctrl+c", "quit", "Quit", show=False, priority=True),
        Binding("escape", "escape", "Back", show=False),
        Binding("q", "quit", "Quit"),
        Binding(
            "ctrl+p",
            "app.command_palette",
            "Palette",
            show=False,
            priority=True,
            key_display="^p",
        ),
        Binding("question_mark", "help", "Help", priority=True),
        Binding("?", "help", "Help", show=False, priority=True),
        Binding("1", "show_tab('review')", "Review", show=False),
        Binding("2", "show_tab('facts')", "Facts", show=False),
        Binding("3", "show_tab('sessions')", "Sessions", show=False),
        Binding("4", "show_tab('pending')", "Pending", show=False),
        Binding("5", "show_tab('health')", "Health", show=False),
        Binding("6", "show_tab('trash')", "Trash", show=False),
        Binding("7", "show_tab('context')", "Context", show=False),
        Binding("tab", "next_tab", "Next tab", show=False),
        Binding("shift+tab", "previous_tab", "Previous tab", show=False),
        Binding("slash", "focus_search", "Search"),
        Binding("/", "focus_search", "Search", show=False),
        # Hidden global and contextual actions remain in Help and the palette.
        Binding("ctrl+r", "preview_context", "Preview context", show=False),
        Binding("D", "doctor_check", "Doctor", show=False),
        Binding("shift+d", "doctor_check", "Doctor", show=False),
        Binding("r", "refresh", "Refresh", show=False),
        Binding("U", "unsupersede_fact", "Un-supersede", show=False),
        Binding("shift+u", "unsupersede_fact", "Un-supersede", show=False),
        Binding("t", "trace_or_trash", "Trace/Trash", show=False),
        Binding("l", "toggle_links", "Links", show=False),
        Binding("o", "toggle_outcomes", "Outcomes", show=False),
        Binding("s", "focus_scopes", "Scopes", show=False),
        Binding("i", "improve_dry_run", "Improve dry-run", show=False),
        Binding("I", "improve_run", "Improve", show=False),
        Binding("g", "consolidate_dry_run", "Consolidate dry-run", show=False),
        Binding("C", "consolidate_run", "Consolidate", show=False),
        Binding("z", "dream_dry_run", "Dream dry-run", show=False),
        Binding("Z", "dream_run", "Dream", show=False),
        Binding("h", "feedback_helpful", "Helpful", show=False),
        Binding("H", "feedback_harmful", "Harmful", show=False),
        Binding("J", "feedback_unhelpful", "Unhelpful", show=False),
        Binding("S", "feedback_stale", "Stale", show=False),
        # Compact, contextual footer.
        Binding("n", "add_fact", "Add", show=True),
        Binding("e", "edit_fact", "Edit", show=True),
        Binding("P", "toggle_pin", "Pin", show=True),
        Binding("d", "delete_fact", "Delete", show=True),
        Binding("u", "undo_delete", "Undo", show=True),
        Binding("enter", "inspect_session", "Inspect", show=True, priority=True),
        Binding("d", "purge_session", "Purge session", show=True),
        Binding("c", "compact_database", "Compact DB", show=True),
        # Hidden actions retained for help, palette, and Trash/Pending.
        Binding("d", "delete_forever", "Delete Forever", show=False),
        Binding("u", "restore_trash", "Restore", show=False),
        Binding(
            "enter",
            "restore_trash_enter",
            "Restore",
            show=False,
            priority=True,
        ),
        Binding("a", "approve_pending", "Approve", show=True),
        Binding("x", "reject_pending", "Reject", show=True),
        Binding("k", "review_keep_left", "Keep left", show=True),
        Binding("K", "review_keep_right", "Keep right", show=True),
        Binding("b", "review_coexist", "Both valid", show=True),
        Binding("A", "review_archive", "Archive", show=True),
        Binding("x", "delete_forever_x", "Delete Forever", show=False),
        Binding("X", "empty_trash", "Empty Trash", show=False),
        Binding("shift+x", "empty_trash", "Empty Trash", show=False),
    ]

    def __init__(
        self,
        db_path: str | Path,
        *,
        peer_id: str = "local-user",
        workspace_id: str = "hermes",
        scope_id: str = "",
        home: str | Path | None = None,
        backup_dir: str | Path | None = None,
        config_path: str | Path | None = None,
        theme: str = "local-memory",
        show_splash: bool = False,
    ) -> None:
        super().__init__()
        self.register_theme(LOCAL_MEMORY_THEME)
        self._config_path = (
            Path(config_path).expanduser() if config_path is not None else None
        )
        self._configured_theme = str(theme or "local-memory").strip() or "local-memory"
        self._show_splash = bool(show_splash)
        self._theme_initialized = False
        self._theme_previewing = False
        self._last_persisted_theme = ""
        self._theme_save_error = ""
        self._theme_fallback = ""
        startup_theme = self._configured_theme
        if startup_theme not in self.available_themes:
            startup_theme = THEME_NAME
            self._theme_fallback = self._configured_theme
        self.theme = startup_theme
        self._theme_initialized = True
        self.model = MemoryTUI(
            db_path,
            peer_id=peer_id,
            workspace_id=workspace_id,
            scope_id=scope_id,
            home=home,
            backup_dir=backup_dir,
        )
        self._refreshing = False
        self._last_non_trash_tab = "facts"
        self._doctor_report: Any = None
        self._doctor_error = ""
        self._doctor_running = False
        self._search_timer: Any = None
        self._fact_show_links = True
        self._fact_show_outcomes = True

    # -- layout -----------------------------------------------------------
    def compose(self) -> ComposeResult:
        yield Header(show_clock=True)
        yield Static(self._context_text(), id="context-bar")
        with Horizontal(id="body"):
            yield ScopeList()
            with Vertical(id="main"):
                with TabbedContent(initial="facts", id="tabs"):
                    with TabPane("1 Review (0)", id="review"):
                        with Horizontal(classes="split"):
                            yield ReviewTable()
                            yield DetailPane(
                                id="review-detail", classes="detail-pane"
                            )
                    with TabPane("2 Facts", id="facts"):
                        yield Input(
                            placeholder="Live search (/, Esc clears)",
                            id="search",
                        )
                        with Horizontal(classes="split"):
                            yield FactTable()
                            yield DetailPane(
                                id="fact-detail", classes="detail-pane"
                            )
                    with TabPane("3 Sessions", id="sessions"):
                        with Horizontal(classes="split"):
                            yield SessionTable()
                            yield DetailPane(
                                id="session-detail", classes="detail-pane"
                            )
                    with TabPane("4 Pending", id="pending"):
                        with Horizontal(classes="split"):
                            yield PendingTable()
                            yield DetailPane(
                                id="pending-detail", classes="detail-pane"
                            )
                    with TabPane("5 Health", id="health"):
                        with VerticalScroll(id="health-scroll"):
                            yield DetailPane(id="health-view")
                            yield DoctorPane(id="doctor-panel")
                    with TabPane("6 Trash (0)", id="trash"):
                        with Horizontal(classes="split"):
                            yield TrashTable()
                            yield DetailPane(
                                id="trash-detail", classes="detail-pane"
                            )
                    with TabPane("7 Context", id="context"):
                        with Vertical(id="preview-pane"):
                            yield Input(
                                placeholder=(
                                    "Preview query (blank = baseline profile); "
                                    "press Enter or Ctrl+R"
                                ),
                                id="preview-query",
                            )
                            yield Input(
                                value=str(
                                    self.model.config.get(
                                        "prefetch_char_limit", 6000
                                    )
                                ),
                                placeholder="Budget chars",
                                id="preview-budget",
                            )
                            with VerticalScroll(id="preview-scroll"):
                                yield Static(
                                    "Press Enter in the query box to inspect "
                                    "the exact next-turn prefetch block.",
                                    id="preview-output",
                                )
                yield Static("", id="status-line")
        yield Footer()

    def on_mount(self) -> None:
        self.title = TUI_TITLE
        self.sub_title = _short_path(self.model.db_path)
        if not self.is_headless:
            _emit_terminal_title(self.title)
        self.refresh_all(include_health=True)
        self._start_doctor_check(reveal=False)
        if self._theme_fallback:
            self._set_status(
                f"Saved theme {self._theme_fallback!r} is unavailable; "
                f"using {THEME_NAME!r}. Saved config was not changed."
            )
        if self._show_splash:
            self.push_screen(SplashScreen(), self._on_splash_dismissed)

    def _on_splash_dismissed(self, _result: Any = None) -> None:
        if self._doctor_report is not None:
            self._render_doctor_report()

    def on_unmount(self) -> None:
        if self._search_timer is not None:
            self._search_timer.stop()
            self._search_timer = None
        self.model.close()

    def watch_theme(self, theme_name: str) -> None:
        if not getattr(self, "_theme_initialized", False):
            return
        if getattr(self, "_theme_previewing", False):
            return
        self._persist_theme(theme_name)

    def _persist_theme(self, theme_name: str) -> None:
        if self._config_path is None or not theme_name:
            return
        if theme_name == self._last_persisted_theme:
            return
        try:
            save_user_config_keys(
                self._config_path, {"tui_theme": str(theme_name)}
            )
        except Exception as exc:
            self._theme_save_error = str(exc)
            try:
                self._set_status(f"Theme not saved: {exc}")
            except Exception:
                pass
            return
        self._theme_save_error = ""
        self._last_persisted_theme = str(theme_name)

    def _on_theme_picked(self, theme_name: str | None) -> None:
        if theme_name:
            self._persist_theme(str(theme_name))

    async def on_event(self, event: events.Event) -> None:
        # Textual's Input consumes printable characters before normal App
        # bindings.  Keep ``?`` as a global help key even while typing.
        if isinstance(event, events.Key) and event.key == "question_mark":
            if len(self.screen_stack) == 1:
                event.stop()
                self.action_help()
                return
            if isinstance(self.screen, HelpScreen):
                event.stop()
                self.screen.action_close()
                return
        await super().on_event(event)

    # -- rendering --------------------------------------------------------
    def _context_text(self) -> str:
        mode = "trash" if self.model.trash else "facts"
        return (
            f" {self.model.scope_label}  |  {mode}  |  "
            f"query: {self.model.query or '-'}"
        )

    def _set_status(self, message: str) -> None:
        """Update the status line when it is reachable.

        Older Textual routes ``App.query_one`` through the active screen, so a
        modal (e.g. the Trace inspector with a pending feedback callback) can
        make the status line unreachable; the notification and model message
        still report the result.
        """

        try:
            self.query_one("#status-line", Static).update(message or "")
        except Exception:
            pass

    def refresh_health(self) -> None:
        self.query_one("#health-view", DetailPane).show_health(
            self.model.health_snapshot()
        )

    def refresh_all(
        self, *, reload: bool = True, include_health: bool = False
    ) -> None:
        if self._refreshing:
            return
        self._refreshing = True
        try:
            if reload:
                self.model.refresh()
            self.query_one("#context-bar", Static).update(self._context_text())
            self.query_one(ScopeList).show_scopes(
                self.model.scopes, self.model.scope_index
            )

            facts = self.query_one(FactTable)
            facts.show_facts(self.model.fact_rows)
            if self.model.fact_rows:
                facts.move_cursor(row=min(self.model.fact_index, len(self.model.fact_rows) - 1))

            self.model.load_review()
            review = self.query_one(ReviewTable)
            review.show_review(self.model.review_items)
            if self.model.review_items:
                review.move_cursor(
                    row=min(
                        self.model.review_index,
                        len(self.model.review_items) - 1,
                    )
                )

            sessions = self.query_one(SessionTable)
            sessions.show_sessions(self.model.session_rows)
            if self.model.session_rows:
                sessions.move_cursor(
                    row=min(
                        self.model.session_index,
                        len(self.model.session_rows) - 1,
                    )
                )

            pending = self.query_one(PendingTable)
            pending.show_pending(self.model.pending_rows)
            if self.model.pending_rows:
                pending.move_cursor(
                    row=min(
                        self.model.pending_index,
                        len(self.model.pending_rows) - 1,
                    )
                )

            trash = self.query_one(TrashTable)
            trash.show_trash(self.model.trash_rows)
            if self.model.trash_rows:
                trash.move_cursor(
                    row=min(
                        self.model.trash_index,
                        len(self.model.trash_rows) - 1,
                    )
                )

            tabs = self.query_one("#tabs", TabbedContent)
            tabs.get_tab("review").label = (
                f"1 Review ({self.model.review_counts.get('total', 0)})"
            )
            tabs.get_tab("trash").label = (
                f"6 Trash ({self.model.trash_count})"
            )
            self._update_details()
            if include_health:
                self.refresh_health()
            self._render_doctor_report()
            self._set_status(self.model.message)
            self.refresh_bindings()
        except (sqlite3.Error, OSError) as exc:
            self.model.message = f"Refresh failed: {exc}"
            self._set_status(self.model.message)
        finally:
            self._refreshing = False

    def _update_details(self) -> None:
        self.query_one("#review-detail", DetailPane).show_review(
            self.model.selected_review()
        )
        self.query_one("#fact-detail", DetailPane).show_fact(
            self.model.selected_fact(),
            show_links=self._fact_show_links,
            show_outcomes=self._fact_show_outcomes,
        )
        self.query_one("#session-detail", DetailPane).show_session(
            self.model.selected_session()
        )
        self.query_one("#pending-detail", DetailPane).show_pending(
            self.model.selected_pending()
        )
        self.query_one("#trash-detail", DetailPane).show_trash_item(
            self.model.selected_trash()
        )

    # -- events -----------------------------------------------------------
    def on_option_list_option_selected(
        self, event: ScopeList.OptionSelected
    ) -> None:
        if self._refreshing:
            return
        self.model.scope_index = int(event.option_index)
        self.model.query = ""
        search = self.query_one("#search", Input)
        if search.value:
            self._refreshing = True
            try:
                search.value = ""
            finally:
                self._refreshing = False
        self.model.message = f"Scope: {self.model.scope_label}"
        self.refresh_all()

    def on_input_changed(self, event: Input.Changed) -> None:
        if event.input.id != "search" or self._refreshing:
            return
        self.model.query = event.value
        self.model.message = f"Search: {event.value or '-'}"
        if self._search_timer is not None:
            self._search_timer.stop()
        self._search_timer = self.set_timer(0.25, self._apply_search_refresh)

    def _apply_search_refresh(self) -> None:
        self._search_timer = None
        self.refresh_all()

    def on_data_table_row_highlighted(
        self, event: Any
    ) -> None:
        if self._refreshing:
            return
        table_id = getattr(getattr(event, "data_table", None), "id", "")
        row = max(0, int(getattr(event, "cursor_row", 0) or 0))
        if table_id == "review-table":
            self.model.review_index = row
            self.query_one("#review-detail", DetailPane).show_review(
                self.model.selected_review()
            )
        elif table_id == "facts-table":
            self.model.fact_index = row
            self.query_one("#fact-detail", DetailPane).show_fact(
                self.model.selected_fact(),
                show_links=self._fact_show_links,
                show_outcomes=self._fact_show_outcomes,
            )
        elif table_id == "sessions-table":
            self.model.session_index = row
            self.query_one("#session-detail", DetailPane).show_session(
                self.model.selected_session()
            )
        elif table_id == "pending-table":
            self.model.pending_index = row
            self.query_one("#pending-detail", DetailPane).show_pending(
                self.model.selected_pending()
            )
        elif table_id == "trash-table":
            self.model.trash_index = row
            self.query_one("#trash-detail", DetailPane).show_trash_item(
                self.model.selected_trash()
            )

    def on_tabbed_content_tab_activated(
        self, event: TabbedContent.TabActivated
    ) -> None:
        if isinstance(self.screen, SplashScreen):
            return
        active = self.query_one("#tabs", TabbedContent).active
        self._set_status("")
        self.model.trash = active == "trash"
        if active != "trash":
            self._last_non_trash_tab = active
        self.query_one("#context-bar", Static).update(self._context_text())
        if active == "review":
            self.model.load_review(force=True)
            review = self.query_one(ReviewTable)
            review.show_review(self.model.review_items)
            if self.model.review_items:
                review.move_cursor(
                    row=min(
                        self.model.review_index,
                        len(self.model.review_items) - 1,
                    )
                )
            self.query_one("#review-detail", DetailPane).show_review(
                self.model.selected_review()
            )
        if active == "health":
            self.refresh_health()
        if active == "context":
            self.action_preview_context()
        self.refresh_bindings()

    # -- actions ----------------------------------------------------------
    @staticmethod
    def _action_allowed_for_tab(action: str, active: str) -> bool:
        if action in {
            "restore_trash",
            "restore_trash_enter",
            "delete_forever",
            "delete_forever_x",
            "empty_trash",
        }:
            return active == "trash"
        if action in {
            "add_fact",
            "edit_fact",
            "toggle_pin",
            "delete_fact",
            "undo_delete",
            "unsupersede_fact",
            "toggle_links",
            "toggle_outcomes",
        }:
            return active == "facts"
        if action in {"delete_selected", "undo_selected"}:
            return active in {"facts", "sessions"}
        if action in {"inspect_session", "purge_session"}:
            return active == "sessions"
        if action in {"approve_pending", "reject_pending"}:
            return active in {"pending", "review"}
        if action in {
            "review_keep_left",
            "review_keep_right",
            "review_coexist",
            "review_archive",
        }:
            return active == "review"
        if action in {
            "compact_database",
            "doctor_check",
            "trace_inspector",
            "improve_dry_run",
            "improve_run",
            "consolidate_dry_run",
            "consolidate_run",
            "dream_dry_run",
            "dream_run",
        }:
            return active == "health"
        if action == "focus_scopes":
            return True
        return True

    def check_action(
        self, action: str, parameters: tuple[object, ...]
    ) -> bool | None:
        if len(self.screen_stack) > 1:
            return True if action == "quit" else False
        try:
            active = self.query_one("#tabs", TabbedContent).active
        except Exception:
            return True
        return self._action_allowed_for_tab(action, active)

    def palette_action_allowed(self, action: str) -> bool:
        """Apply key-binding tab guards while the palette modal is open."""

        try:
            active = self.query_one("#tabs", TabbedContent).active
        except Exception:
            return True
        return self._action_allowed_for_tab(action, active)

    def _focus_active_pane(self) -> None:
        active = self.query_one("#tabs", TabbedContent).active
        if active == "review":
            self.query_one(ReviewTable).focus()
        elif active == "facts":
            self.query_one(FactTable).focus()
        elif active == "sessions":
            self.query_one(SessionTable).focus()
        elif active == "pending":
            self.query_one(PendingTable).focus()
        elif active == "trash":
            self.query_one(TrashTable).focus()
        elif active == "context":
            self.query_one("#preview-query", Input).focus()
        else:
            self.query_one("#tabs", TabbedContent).focus()

    def action_escape(self) -> None:
        if len(self.screen_stack) > 1:
            self.screen.dismiss(None)
            return
        search = self.query_one("#search", Input)
        was_search = search.has_focus
        had_query = bool(self.model.query or search.value)
        if had_query:
            self.model.query = ""
            if search.value:
                self._refreshing = True
                try:
                    search.value = ""
                finally:
                    self._refreshing = False
            self.model.message = "Search cleared"
            self.refresh_all()
        if was_search:
            self.query_one("#tabs", TabbedContent).active = "facts"
        self._focus_active_pane()

    def action_change_theme(self) -> None:
        if isinstance(self.screen, ThemePickerScreen):
            return
        self.push_screen(ThemePickerScreen(), self._on_theme_picked)

    def search_themes(self) -> None:
        self.action_change_theme()

    def action_show_tab(self, tab: str) -> None:
        if tab not in TAB_IDS:
            return
        # A tab switch ends any transient feedback/status notice.
        self._set_status("")
        self.query_one("#tabs", TabbedContent).active = tab
        self.model.trash = tab == "trash"
        if tab != "trash":
            self._last_non_trash_tab = tab
        if tab == "review":
            self.query_one(ReviewTable).focus()
        elif tab == "facts":
            self.query_one(FactTable).focus()
        elif tab == "sessions":
            self.query_one(SessionTable).focus()
        elif tab == "pending":
            self.query_one(PendingTable).focus()
        elif tab == "trash":
            self.query_one(TrashTable).focus()
        elif tab == "context":
            self.query_one("#preview-query", Input).focus()
        self.query_one("#context-bar", Static).update(self._context_text())
        if tab == "health":
            self.refresh_health()
        self.refresh_bindings()

    def action_next_tab(self) -> None:
        tabs = self.query_one("#tabs", TabbedContent)
        current = tabs.active if tabs.active in TAB_IDS else "facts"
        self.action_show_tab(TAB_IDS[(TAB_IDS.index(current) + 1) % len(TAB_IDS)])

    def action_previous_tab(self) -> None:
        tabs = self.query_one("#tabs", TabbedContent)
        current = tabs.active if tabs.active in TAB_IDS else "facts"
        self.action_show_tab(TAB_IDS[(TAB_IDS.index(current) - 1) % len(TAB_IDS)])

    def action_focus_search(self) -> None:
        self.action_show_tab("facts")
        self.query_one("#search", Input).focus()

    def action_refresh(self) -> None:
        self.model.message = "Refreshed"
        self.refresh_all(include_health=True)

    def _render_preview(self, payload: dict[str, Any]) -> None:
        try:
            from ..core.preview import format_preview
        except ImportError:
            from core.preview import format_preview
        output = self.query_one("#preview-output", Static)
        width = max(50, int(getattr(self.size, "width", 100)) - 4)
        output.update(format_preview(payload, width=width, color=False))

    def action_preview_context(self) -> None:
        query = self.query_one("#preview-query", Input).value
        raw_budget = self.query_one("#preview-budget", Input).value.strip()
        budget: int | None = None
        if raw_budget:
            try:
                budget = int(raw_budget)
            except ValueError:
                self._set_status("Preview budget must be an integer")
                return
            if budget <= 0:
                self._set_status("Preview budget must be positive")
                return
        self.query_one("#preview-output", Static).update("Building preview...")
        self._set_status("Building context preview")
        self.run_worker(
            lambda: self.model.preview_snapshot(query, budget=budget),
            name="preview",
            group="preview",
            thread=True,
            exclusive=True,
        )

    async def on_input_submitted(self, event: Any) -> None:
        input_id = str(getattr(getattr(event, "input", None), "id", "") or "")
        if input_id in {"preview-query", "preview-budget"}:
            event.stop()
            self.action_preview_context()

    def _start_doctor_check(self, *, reveal: bool) -> None:
        if reveal:
            self.action_show_tab("health")
        if self._doctor_running:
            return
        self._doctor_running = True
        self.query_one(DoctorPane).show_loading()

        def work() -> Any:
            return self.model.doctor_snapshot()

        self.run_worker(
            work,
            name="doctor",
            group="doctor",
            thread=True,
            exclusive=True,
        )

    def action_doctor_check(self) -> None:
        self._start_doctor_check(reveal=True)

    def on_worker_state_changed(self, event: Worker.StateChanged) -> None:
        if event.worker.name == "preview":
            if event.state == WorkerState.SUCCESS:
                payload = event.worker.result
                if isinstance(payload, dict):
                    self._render_preview(payload)
                    self._set_status("Context preview ready")
                else:
                    self._set_status("Preview returned no data")
            elif event.state == WorkerState.ERROR:
                self._set_status(f"Preview failed: {event.worker.error}")
            return
        if event.worker.name != "doctor":
            return
        if event.state == WorkerState.SUCCESS:
            self._doctor_running = False
            self._doctor_error = ""
            self._doctor_report = event.worker.result
            self._render_doctor_report()
        elif event.state == WorkerState.ERROR:
            self._doctor_running = False
            self._doctor_error = str(event.worker.error or "unknown error")
            self._render_doctor_report()
        elif event.state == WorkerState.CANCELLED:
            self._doctor_running = False

    def _render_doctor_report(self) -> None:
        if isinstance(self.screen, SplashScreen):
            return
        if self._doctor_error:
            self.query_one(DoctorPane).show_error(self._doctor_error)
        elif self._doctor_report is not None:
            self.query_one(DoctorPane).show_report(self._doctor_report)

    def action_add_fact(self) -> None:
        def _done(result: dict[str, str] | None) -> None:
            if not result:
                return
            try:
                self.model.add_fact(
                    result["text"],
                    result["category"],
                    scope_id=result.get("scope_id"),
                )
            except Exception as exc:
                self.model.message = f"Add failed: {exc}"
            self.refresh_all(reload=False)

        self.push_screen(FactEditorScreen(), _done)

    def action_edit_fact(self) -> None:
        fact = self.model.selected_fact()
        if not fact:
            self.model.message = "No fact selected"
            self._set_status(self.model.message)
            return

        def _done(result: dict[str, str] | None) -> None:
            if not result:
                return
            try:
                self.model.edit_selected(
                    result["text"],
                    category=result.get("category"),
                    scope_id=result.get("scope_id"),
                )
            except Exception as exc:
                self.model.message = f"Edit failed: {exc}"
            self.refresh_all(reload=False)

        self.push_screen(
            FactEditorScreen(
                title=f"Edit fact {fact.get('id')}",
                text=str(fact.get("text") or ""),
                category=str(fact.get("category") or "general"),
                scope_id=str(fact.get("scope_id") or ""),
            ),
            _done,
        )

    def action_inspect_session(self) -> None:
        row = self.model.selected_session()
        if not row:
            self._set_status("No session selected")
            return
        self._update_details()
        session_id = str(row.get("session_id") or "")
        title = str(row.get("title") or session_id)
        self._set_status(f"Session {session_id} — {title}")

    def action_purge_session(self) -> None:
        row = self.model.selected_session()
        if not row:
            self._set_status("No session selected")
            return
        session_id = str(row.get("session_id") or "")
        try:
            preview = self.model.session_purge_preview(session_id)
        except Exception as exc:
            self._set_status(f"Could not preview session: {exc}")
            return

        def _confirmed(result: dict[str, Any] | None) -> None:
            if not result:
                return
            include_facts = bool(result.get("include_facts"))
            try:
                self.model.purge_session(
                    session_id, include_facts=include_facts
                )
            except Exception as exc:
                self._set_status(f"Session purge failed: {exc}")
                return
            self.refresh_all()
            self._set_status(self.model.message)
            self.notify(self.model.message, timeout=5)

        self.push_screen(
            SessionPurgeScreen(
                session_id=session_id,
                title=str(row.get("title") or session_id),
                counts=preview,
            ),
            _confirmed,
        )

    def action_compact_database(self) -> None:
        try:
            self.model.compact_database()
        except Exception as exc:
            self._set_status(f"Database compaction failed: {exc}")
            return
        self.refresh_all(include_health=True)
        self._set_status(self.model.message)
        self.notify(self.model.message, timeout=5)

    def action_unsupersede_fact(self) -> None:
        self.model.unsupersede_selected()
        self.refresh_all(reload=False)

    def action_toggle_pin(self) -> None:
        self.model.toggle_pin_selected()
        self.refresh_all(reload=False)

    def action_delete_selected(self) -> None:
        """Palette alias: trash a fact, or soft-delete a session."""

        self.action_delete_fact()

    def action_undo_selected(self) -> None:
        """Palette alias: undo the last fact or session delete."""

        self.action_undo_delete()

    def action_delete_fact(self) -> None:
        active = self.query_one("#tabs", TabbedContent).active
        if active == "sessions":
            self.model.soft_delete_session()
        else:
            self.model.soft_delete_fact()
        self.refresh_all(reload=False)

    def action_undo_delete(self) -> None:
        self.model.undo_delete()
        self.refresh_all(reload=False)

    def action_trace_or_trash(self) -> None:
        try:
            active = self.query_one("#tabs", TabbedContent).active
        except Exception:
            active = "facts"
        if active == "health":
            self.action_trace_inspector()
        else:
            self.action_toggle_trash()

    def action_trace_inspector(self) -> None:
        query = self.model.query or ""
        try:
            trace = self.model.trace_snapshot(query)
        except Exception as exc:
            trace = {"error": str(exc)}
        self.push_screen(
            TraceScreen(query, trace, on_feedback=self._feedback_from_trace)
        )

    def _feedback_from_trace(self, fact_id: int, signal: str) -> Any:
        try:
            record = self.model.record_feedback_for_fact(
                int(fact_id), signal, query=self.model.query or ""
            )
        except Exception as exc:
            self._set_status(f"Feedback failed: {exc}")
            self.notify(f"Feedback failed: {exc}", severity="error")
            return None
        self._set_status(self.model.message)
        self.notify(
            f"{record['signal']}: fact {record['fact_id']}",
            title="local-memory feedback",
            timeout=3,
        )
        return record

    def _apply_feedback(self, signal: str) -> None:
        try:
            active = self.query_one("#tabs", TabbedContent).active
        except Exception:
            active = "facts"
        if active != "facts":
            self._set_status(
                "Feedback: switch to 1 Facts and select a fact first"
            )
            self.notify(
                "Select a fact on the Facts tab first", severity="warning"
            )
            return
        try:
            record = self.model.record_feedback_selected(signal)
        except Exception as exc:
            self._set_status(f"Feedback failed: {exc}")
            self.notify(f"Feedback failed: {exc}", severity="error")
            return
        self._set_status(self.model.message)
        self.notify(
            f"{record['signal']}: fact {record['fact_id']}",
            title="local-memory feedback",
            timeout=3,
        )
        self.refresh_all()

    def action_feedback_helpful(self) -> None:
        self._apply_feedback("helpful")

    def action_feedback_harmful(self) -> None:
        self._apply_feedback("harmful")

    def action_feedback_unhelpful(self) -> None:
        self._apply_feedback("unhelpful")

    def action_feedback_stale(self) -> None:
        self._apply_feedback("stale")

    def action_toggle_links(self) -> None:
        self._fact_show_links = not self._fact_show_links
        self.model.message = (
            f"Fact detail links {'shown' if self._fact_show_links else 'hidden'}"
        )
        self._update_details()
        self._set_status(self.model.message)

    def action_toggle_outcomes(self) -> None:
        self.model.outcome_only = not self.model.outcome_only
        self.model.message = (
            "Outcomes-only fact view"
            if self.model.outcome_only
            else "All facts view"
        )
        self.refresh_all()
        self._set_status(self.model.message)

    def action_focus_scopes(self) -> None:
        self.query_one(ScopeList).focus()

    def _run_operator(self, label: str, fn: Any) -> None:
        try:
            fn()
            self.model.message = f"{label}: {self.model.message}"
        except Exception as exc:
            self.model.message = f"{label} failed: {exc}"
        self.refresh_all(include_health=True)

    def action_improve_dry_run(self) -> None:
        self._run_operator(
            "Improve dry-run", lambda: self.model.improve(dry_run=True)
        )

    def action_improve_run(self) -> None:
        self._run_operator(
            "Improve", lambda: self.model.improve(dry_run=False)
        )

    def action_consolidate_dry_run(self) -> None:
        self._run_operator(
            "Consolidate dry-run",
            lambda: self.model.consolidate(dry_run=True),
        )

    def action_consolidate_run(self) -> None:
        self._run_operator(
            "Consolidate", lambda: self.model.consolidate(dry_run=False)
        )

    def action_dream_dry_run(self) -> None:
        self._run_operator(
            "Dream dry-run", lambda: self.model.dream(dry_run=True)
        )

    def action_dream_run(self) -> None:
        self._run_operator(
            "Dream", lambda: self.model.dream(dry_run=False)
        )

    def action_toggle_trash(self) -> None:
        active = self.query_one("#tabs", TabbedContent).active
        if active == "trash":
            self.action_show_tab(self._last_non_trash_tab)
        else:
            self._last_non_trash_tab = active
            self.action_show_tab("trash")

    def _restore_trash_action(self) -> None:
        self.model.restore_selected_trash()
        self.refresh_all(reload=False)

    def action_restore_trash(self) -> None:
        self._restore_trash_action()

    def action_restore_trash_enter(self) -> None:
        self._restore_trash_action()

    def _delete_forever(self) -> None:
        row = self.model.selected_trash()
        if not row:
            self.model.message = "Trash is empty"
            self._set_status(self.model.message)
            return
        label = (
            f"Fact #{row.get('id')}"
            if row.get("kind") == "fact"
            else f"Session {row.get('id')}"
        )

        def _confirmed(confirmed: bool | None) -> None:
            if not confirmed:
                return
            self.model.hard_delete_selected_trash()
            self.refresh_all(reload=False)

        self.push_screen(
            ConfirmScreen(
                title="Delete Forever",
                message=(
                    f"Permanently delete {label}?\n\n"
                    "This cannot be undone."
                ),
                confirm_label="Delete Forever",
            ),
            _confirmed,
        )

    def action_delete_forever(self) -> None:
        self._delete_forever()

    def action_delete_forever_x(self) -> None:
        self._delete_forever()

    def action_empty_trash(self) -> None:
        facts = self.model.trash_fact_count
        sessions = self.model.trash_session_count
        if not facts and not sessions:
            self.model.message = "Trash is already empty"
            self._set_status(self.model.message)
            return

        def _confirmed(confirmed: bool | None) -> None:
            if not confirmed:
                return
            self.model.empty_trash()
            self.refresh_all(reload=False)

        self.push_screen(
            ConfirmScreen(
                title="Empty Trash",
                message=(
                    f"Permanently delete {facts} facts and "
                    f"{sessions} sessions?\n\n"
                    "This cannot be undone."
                ),
                confirm_label="Empty Trash",
            ),
            _confirmed,
        )

    def action_approve_pending(self) -> None:
        active = self.query_one("#tabs", TabbedContent).active
        if active == "review":
            self.model.review_action("approve")
        else:
            self.model.approve_selected()
        self.refresh_all(reload=False)

    def action_reject_pending(self) -> None:
        active = self.query_one("#tabs", TabbedContent).active
        if active == "review":
            self.model.review_action("reject")
        else:
            self.model.reject_selected()
        self.refresh_all(reload=False)

    def action_review_keep_left(self) -> None:
        self.model.review_action("keep_left")
        self.refresh_all(reload=False)

    def action_review_keep_right(self) -> None:
        self.model.review_action("keep_right")
        self.refresh_all(reload=False)

    def action_review_coexist(self) -> None:
        self.model.review_action("coexist")
        self.refresh_all(reload=False)

    def action_review_archive(self) -> None:
        self.model.review_action("archive")
        self.refresh_all(reload=False)

    def action_help(self) -> None:
        self.push_screen(HelpScreen())

    def action_quit(self) -> None:
        self.exit()


def run_tui(
    db_path: str | Path,
    *,
    peer_id: str = "local-user",
    workspace_id: str = "hermes",
    scope_id: str = "",
    home: str | Path | None = None,
    backup_dir: str | Path | None = None,
    config_path: str | Path | None = None,
    theme: str = "local-memory",
    show_splash: bool = False,
) -> int:
    try:
        app = MemoryTUIApp(
            db_path,
            peer_id=peer_id,
            workspace_id=workspace_id,
            scope_id=scope_id,
            home=home,
            backup_dir=backup_dir,
            config_path=config_path,
            theme=theme,
            show_splash=show_splash,
        )
    except TUIStartupError as exc:
        print(f"local-memory tui: {exc}", file=sys.stderr)
        return 1
    app.run()
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Compatibility wrapper; the real parser lives in :mod:`tui.cli`."""

    from .cli import main as cli_main

    return cli_main(argv)


__all__ = ["MemoryTUIApp", "main", "run_tui"]