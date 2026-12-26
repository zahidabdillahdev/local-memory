"""Textual application for local-memory TUI v2."""

from __future__ import annotations

import sqlite3
import sys
import threading
from pathlib import Path
from typing import Any, Sequence

from textual import events
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.widgets import Footer, Header, Input, Static, TabbedContent, TabPane
from textual.worker import Worker, WorkerState

from .commands import MemoryCommandProvider
from .data import MemoryTUI, TUIStartupError, review_badge
from .screens import (
    ConfirmScreen,
    FactEditorScreen,
    HelpScreen,
    SessionPurgeScreen,
    ThemePickerScreen,
    TraceScreen,
)
from .screens.splash import SplashScreen, StartupErrorScreen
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
        peer_id: str | None = None,
        workspace_id: str = "hermes",
        scope_id: str = "",
        home: str | Path | None = None,
        backup_dir: str | Path | None = None,
        config_path: str | Path | None = None,
        theme: str = "local-memory",
        show_splash: bool = False,
        config: dict[str, Any] | None = None,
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
        # The constructor stays free of SQLite work: the deferred model only
        # resolves paths and configuration until the splash has painted.
        self._db_path = Path(db_path).expanduser()
        self._runtime_config = dict(config) if config else {}
        self._preview_char_limit = self._positive_int(
            self._runtime_config.get("prefetch_char_limit", 6000), 6000
        )
        self.model = MemoryTUI(
            self._db_path,
            peer_id=peer_id,
            workspace_id=workspace_id,
            scope_id=scope_id,
            home=home,
            backup_dir=backup_dir,
            deferred=True,
            load_review=False,
            config=self._runtime_config or None,
            config_path=self._config_path,
        )
        self._refreshing = False
        self._snapshot_ready = False
        self._load_started = False
        self._load_finished = threading.Event()
        self._closing = False
        self._quitting = False
        self._startup_failed = False
        self._startup_error = ""
        self._exit_code = 0
        self._exit_message = ""
        self._startup_notice = ""
        self._splash_screen: SplashScreen | None = None
        self._focus_generation = 0
        self._suppress_pane_focus = False
        self._suppress_focus_activations = 0
        self._search_dirty = False
        self._last_non_trash_tab = "facts"
        self._doctor_report: Any = None
        self._doctor_error = ""
        self._doctor_running = False
        self._doctor_requested = False
        self._health_loading = False
        self._health_report: dict[str, Any] | None = None
        self._health_error = ""
        self._health_requested = False
        self._health_status_pending = False
        self._review_loading = False
        self._review_reload_pending = False
        self._review_requested = False
        self._review_table_version = -1
        self._review_table_rendered = False
        self._preview_loading = False
        self._preview_request_key: tuple[str, int | None] | None = None
        self._preview_rendered_key: tuple[str, int | None] | None = None
        self._preview_requested = False
        self._search_timer: Any = None
        self._fact_detail_timer: Any = None
        self._fact_detail_pending_index: int | None = None
        self._refresh_loading = False
        self._refresh_pending = False
        self._refresh_pending_health = False
        self._refresh_pending_review_dirty = False
        self._refresh_include_health = False
        self._refresh_review_dirty = False
        self._refresh_active_tab = "facts"
        self._dirty_tabs: set[str] = set(TAB_IDS)
        self._tab_versions: dict[str, int] = {}
        self._fact_show_links = True
        self._fact_show_outcomes = True

    @staticmethod
    def _positive_int(value: Any, default: int) -> int:
        try:
            parsed = int(value)
        except (TypeError, ValueError):
            return default
        return parsed if parsed > 0 else default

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
                                value=str(self._preview_char_limit),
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
        self.sub_title = _short_path(self._db_path)
        if not self.is_headless:
            _emit_terminal_title(self.title)
        self._install_animation_guard()
        if self._theme_fallback:
            self._startup_notice = (
                f"Saved theme {self._theme_fallback!r} is unavailable; "
                f"using {THEME_NAME!r}. Saved config was not changed."
            )
        self._set_status("Loading local memory...")
        if self._show_splash:
            splash = SplashScreen(on_ready=self._on_splash_ready)
            self._splash_screen = splash
            self.push_screen(splash, self._on_splash_dismissed)
        else:
            self.call_after_refresh(self._start_initial_load)

    def _install_animation_guard(self) -> None:
        """Ignore animation requests once the app has started quitting.

        Textual may invoke a queued tab-underline animation after the
        animator has stopped during shutdown.  That animation never completes
        and leaves ``wait_until_complete()`` waiting forever.
        """

        try:
            animator = self.animator
            original_animate = animator.animate
        except Exception:
            return

        def guarded(*args: Any, **kwargs: Any) -> None:
            if self._quitting:
                return
            original_animate(*args, **kwargs)

        try:
            animator.animate = guarded  # type: ignore[method-assign]
        except Exception:
            pass

    def _on_splash_ready(self) -> None:
        """Start the first load only after the splash has painted."""

        self._start_initial_load()

    def _on_splash_dismissed(self, _result: Any = None) -> None:
        self._splash_screen = None
        if self._startup_failed:
            return
        self._render_doctor_report()
        self._suppress_pane_focus = False
        self.call_after_refresh(self._apply_pane_focus)

    def _start_initial_load(self) -> None:
        if self._load_started or self._closing:
            return
        self._load_started = True
        self.run_worker(
            self._load_initial_model,
            name="bootstrap",
            group="bootstrap",
            thread=True,
            exclusive=True,
            exit_on_error=False,
        )

    def _load_initial_model(self) -> MemoryTUI | None:
        """Open the store and build the first snapshot in a worker thread."""

        try:
            self.model.load(include_trash=False)
        except BaseException:
            self._load_finished.set()
            if self._closing:
                self.model.close()
            raise
        self._load_finished.set()
        if self._closing:
            self.model.close()
            return None
        return self.model

    def _on_model_loaded(self) -> None:
        self._snapshot_ready = True
        self._apply_initial_snapshot()

    def _apply_initial_snapshot(self) -> None:
        self._sync_runtime_config()
        self._sync_preview_budget()
        search = self._main_query("#search", Input)
        if search.value != self.model.query:
            self.model.query = search.value
            self._search_dirty = True
        if self._search_dirty:
            self.model.refresh()
            self._search_dirty = False
        self._render_snapshot()
        self._set_status(self._startup_notice or self.model.message)
        active = self._main_query("#tabs", TabbedContent).active
        if active == "review" or self._review_requested:
            self._ensure_review_panel()
        if active == "context" or self._preview_requested:
            self._autostart_preview()
        if active == "health" or self._health_requested:
            self.refresh_health()
            self._ensure_doctor_check()
        splash = self._splash_screen
        if splash is not None:
            splash.mark_data_ready()
        elif not self._show_splash:
            self.call_after_refresh(self._apply_pane_focus)

    def _on_model_failed(self, error: BaseException | str) -> None:
        if self._closing or self._startup_failed:
            return
        self._startup_failed = True
        self._exit_code = 1
        message = str(error or "unknown error")
        self._startup_error = message
        self._exit_message = f"local-memory tui: {message}"
        self._set_status(f"Error: {message}")
        try:
            self._main_query("#context-bar", Static).update(
                f" Error: {message}"
            )
        except Exception:
            pass
        splash = self._splash_screen
        self._splash_screen = None
        if splash is not None:
            try:
                splash.abort()
            except Exception:
                pass
        try:
            self.push_screen(StartupErrorScreen(message))
        except Exception:
            pass
        self.set_timer(1.5, self._abort_startup)

    def _abort_startup(self) -> None:
        self._discard_pending_callbacks()
        self._exit_code = 1
        self.exit()

    def _discard_pending_callbacks(self) -> None:
        """Drop queued after-refresh UI work when the app is quitting.

        A tab-underline animation scheduled for the next repaint would start
        after the animator has been stopped, which can leave Textual waiting
        on an animation that never completes during shutdown.
        """

        self._quitting = True
        if self._fact_detail_timer is not None:
            try:
                self._fact_detail_timer.stop()
            except Exception:
                pass
            self._fact_detail_timer = None
        try:
            screen = self.screen
        except Exception:
            return
        callbacks = getattr(screen, "_callbacks", None)
        if callbacks:
            callbacks.clear()

    def _sync_preview_budget(self) -> None:
        try:
            budget = self._main_query("#preview-budget", Input)
        except Exception:
            return
        configured = self.model.config.get(
            "prefetch_char_limit", self._preview_char_limit
        )
        try:
            configured_value = int(configured)
        except (TypeError, ValueError):
            configured_value = self._preview_char_limit
        if configured_value <= 0:
            configured_value = self._preview_char_limit
        current = budget.value.strip()
        if current in {"", str(self._preview_char_limit)}:
            if current != str(configured_value):
                budget.value = str(configured_value)

    def _sync_runtime_config(self) -> None:
        """Keep app runtime config aligned with the model's loaded config."""

        model_config = dict(getattr(self.model, "config", None) or {})
        if not model_config:
            return
        self._runtime_config = model_config
        self._preview_char_limit = self._positive_int(
            self._runtime_config.get("prefetch_char_limit", 6000),
            self._preview_char_limit,
        )

    def on_unmount(self) -> None:
        self._closing = True
        if self._search_timer is not None:
            self._search_timer.stop()
            self._search_timer = None
        try:
            self.workers.cancel_all()
        except Exception:
            pass
        if self._load_finished.is_set() or not self._load_started:
            self.model.close()
        # Otherwise the bootstrap worker closes the store when it finishes.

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
        if not self._snapshot_ready:
            return " Loading local memory..."
        mode = "trash" if self.model.trash else "facts"
        return (
            f" {self.model.scope_label}  |  {mode}  |  "
            f"query: {self.model.query or '-'}"
        )

    def _main_screen(self) -> Any:
        """Return the workspace screen even when a splash or modal is active."""

        try:
            return self.screen_stack[0]
        except Exception:
            return self.screen

    def _main_query(self, selector: Any, expect_type: Any = None) -> Any:
        """Query workspace widgets; older Textual is scoped to the active screen."""

        screen = self._main_screen()
        if expect_type is None:
            return screen.query_one(selector)
        return screen.query_one(selector, expect_type)

    def _set_status(self, message: str) -> None:
        """Update the status line when it is reachable.

        Older Textual routes ``App.query_one`` through the active screen, so a
        modal (e.g. the Trace inspector with a pending feedback callback) can
        make the status line unreachable; the workspace query keeps it updated.
        """

        self._health_status_pending = message == "Refreshing health..."
        try:
            self._main_query("#status-line", Static).update(message or "")
        except Exception:
            pass

    def refresh_health(self) -> None:
        """Show the cached health report and request one new snapshot."""

        if self._closing:
            return
        self._health_requested = True
        if self._health_error:
            self._render_health_report()
        elif self._health_report is not None:
            self._render_health_report()
        self._start_health_refresh()

    def _render_health_report(self) -> None:
        try:
            view = self._main_query("#health-view", DetailPane)
        except Exception:
            return
        if self._health_error:
            view.update(f"Health unavailable: {self._health_error}")
        elif self._health_report is not None:
            view.show_health(self._health_report)
        else:
            view.update("Refreshing health...")

    def _start_health_refresh(self) -> None:
        if self._closing or self._health_loading:
            return
        if not self._snapshot_ready:
            self._health_requested = True
            return
        self._health_loading = True
        self._set_status("Refreshing health...")
        self.run_worker(
            self._health_worker,
            name="health",
            group="health",
            thread=True,
            exclusive=True,
            exit_on_error=False,
        )

    def _health_worker(self) -> dict[str, Any]:
        return self.model.health_snapshot()

    def _render_health_success(self, report: dict[str, Any]) -> None:
        self._health_report = report
        self._health_error = ""
        if not self._snapshot_ready or self._closing:
            return
        self._render_health_report()
        try:
            active = self.query_one("#tabs", TabbedContent).active
        except Exception:
            active = ""
        if active == "health" and self._health_status_pending:
            self._set_status("")

    def refresh_all(
        self,
        *,
        reload: bool = True,
        include_health: bool = False,
        review_dirty: bool = False,
    ) -> None:
        """Refresh data without blocking the UI loop.

        Reloads run in one single-flight Textual worker. While it runs, later
        requests are coalesced into one follow-up pass. Rendering stays scoped
        to the active tab; inactive panes are repainted when first visited.
        """

        if self._closing:
            return
        if not reload:
            self._snapshot_ready = True
            self._dirty_tabs.update(TAB_IDS)
            self._render_active_tab(force=True)
            if self._review_requested:
                self._ensure_review_panel()
            if include_health:
                self.refresh_health()
            self._render_doctor_report()
            self._set_status(self.model.message)
            self.refresh_bindings()
            return
        if self._refresh_loading:
            self._refresh_pending = True
            self._refresh_pending_health = (
                self._refresh_pending_health or include_health
            )
            self._refresh_pending_review_dirty = (
                self._refresh_pending_review_dirty or review_dirty
            )
            return
        self._refresh_loading = True
        self._refreshing = True
        self._refresh_include_health = include_health
        self._refresh_review_dirty = review_dirty
        try:
            active = self.query_one("#tabs", TabbedContent).active
        except Exception:
            active = "facts"
        self._refresh_active_tab = active
        self.run_worker(
            self._refresh_worker,
            name="refresh",
            group="refresh",
            thread=True,
            exclusive=True,
            exit_on_error=False,
        )

    def _refresh_worker(self) -> int:
        self.model.refresh(
            include_trash=self._refresh_active_tab == "trash",
            review_dirty=self._refresh_review_dirty,
        )
        return self.model.data_version

    def _handle_refresh_state(self, event: Worker.StateChanged) -> None:
        if event.state == WorkerState.SUCCESS:
            self._refresh_loading = False
            self._refreshing = False
            if self._closing:
                return
            if self._refresh_pending:
                self._refresh_pending = False
                health = self._refresh_pending_health
                review_dirty = self._refresh_pending_review_dirty
                self._refresh_pending_health = False
                self._refresh_pending_review_dirty = False
                self.refresh_all(
                    include_health=health, review_dirty=review_dirty
                )
                return
            self._snapshot_ready = True
            self._dirty_tabs.update(TAB_IDS)
            self._render_active_tab()
            if self._review_requested:
                self._ensure_review_panel()
            if self._refresh_include_health:
                self.refresh_health()
            self._render_doctor_report()
            self._set_status(self.model.message)
            self.refresh_bindings()
        elif event.state == WorkerState.ERROR:
            self._refresh_loading = False
            self._refreshing = False
            self._refresh_pending = False
            self._refresh_pending_health = False
            self._refresh_pending_review_dirty = False
            self.model.message = f"Refresh failed: {event.worker.error}"
            self._set_status(self.model.message)
        elif event.state == WorkerState.CANCELLED:
            self._refresh_loading = False
            self._refreshing = False

    def _render_active_tab(self, *, force: bool = False) -> None:
        """Repaint only the currently visible tab and its detail pane."""

        try:
            active = self.query_one("#tabs", TabbedContent).active
        except Exception:
            active = "facts"
        self._main_query("#context-bar", Static).update(self._context_text())
        self._main_query(ScopeList).show_scopes(
            self.model.scopes, self.model.scope_index
        )
        self._render_tab(active, force=force)
        self._update_tab_badges()
        self._update_details(active)

    def _render_tab(self, tab: str, *, force: bool = False) -> None:
        version = self.model.data_version
        if not force and tab not in self._dirty_tabs:
            if self._tab_versions.get(tab) == version:
                return

        if tab == "facts":
            table = self._main_query(FactTable)
            table.show_facts(self.model.fact_rows)
            if self.model.fact_rows:
                table.move_cursor(
                    row=min(
                        self.model.fact_index, len(self.model.fact_rows) - 1
                    )
                )
        elif tab == "sessions":
            table = self._main_query(SessionTable)
            table.show_sessions(self.model.session_rows)
            if self.model.session_rows:
                table.move_cursor(
                    row=min(
                        self.model.session_index,
                        len(self.model.session_rows) - 1,
                    )
                )
        elif tab == "pending":
            table = self._main_query(PendingTable)
            table.show_pending(self.model.pending_rows)
            if self.model.pending_rows:
                table.move_cursor(
                    row=min(
                        self.model.pending_index,
                        len(self.model.pending_rows) - 1,
                    )
                )
        elif tab == "trash":
            self.model.ensure_trash_rows()
            table = self._main_query(TrashTable)
            table.show_trash(self.model.trash_rows)
            if self.model.trash_rows:
                table.move_cursor(
                    row=min(
                        self.model.trash_index,
                        len(self.model.trash_rows) - 1,
                    )
                )
        self._tab_versions[tab] = version
        self._dirty_tabs.discard(tab)

    def _render_snapshot(self) -> None:
        """Compatibility wrapper: repaint the active tab only."""

        self._dirty_tabs.update(TAB_IDS)
        self._render_active_tab(force=True)

    def _update_tab_badges(self) -> None:
        """Update the review/trash counts only when they actually changed."""

        try:
            tabs = self._main_query("#tabs", TabbedContent)
        except Exception:
            return
        if self.model.review_coverage:
            review_label = (
                "1 Review ("
                + review_badge(
                    len(self.model.review_items), self.model.review_coverage
                )
                + ")"
            )
        else:
            # No coverage snapshot yet: keep the static compose label so the tab
            # bar does not relayout before the queue is actually loaded.
            review_label = (
                f"1 Review ({int(self.model.review_counts.get('total', 0) or 0)})"
            )
        review_tab = tabs.get_tab("review")
        if str(review_tab.label) != review_label:
            review_tab.label = review_label
        trash_label = f"6 Trash ({self.model.trash_count})"
        trash_tab = tabs.get_tab("trash")
        if str(trash_tab.label) != trash_label:
            trash_tab.label = trash_label

    def _update_details(self, active: str | None = None) -> None:
        """Repaint only the active tab's detail pane."""

        if active is None:
            try:
                active = self.query_one("#tabs", TabbedContent).active
            except Exception:
                active = "facts"
        if active == "review":
            self._main_query("#review-detail", DetailPane).show_review(
                self.model.selected_review(),
                coverage=self.model.review_coverage,
            )
        elif active == "facts":
            self._main_query("#fact-detail", DetailPane).show_fact(
                self.model.selected_fact(),
                show_links=self._fact_show_links,
                show_outcomes=self._fact_show_outcomes,
            )
        elif active == "sessions":
            self._main_query("#session-detail", DetailPane).show_session(
                self.model.selected_session()
            )
        elif active == "pending":
            self._main_query("#pending-detail", DetailPane).show_pending(
                self.model.selected_pending()
            )
        elif active == "trash":
            self._main_query("#trash-detail", DetailPane).show_trash_item(
                self.model.selected_trash()
            )

    # -- review center ----------------------------------------------------
    def _ensure_review_panel(self) -> None:
        """Render the cached review queue or start one background rebuild."""

        self._review_requested = True
        if not self._snapshot_ready or self._closing:
            return
        model = self.model
        cache_valid = (
            model.review_loaded and model.review_version == model.data_version
        )
        if cache_valid:
            if (
                not self._review_table_rendered
                or self._review_table_version != model.review_version
            ):
                self._render_review_panel()
            return
        if not self._review_table_rendered:
            self._render_review_panel()
        self._request_review_load()

    def _render_review_panel(self) -> None:
        try:
            review = self._main_query(ReviewTable)
        except Exception:
            return
        review.show_review(self.model.review_items)
        if self.model.review_items:
            review.move_cursor(
                row=min(
                    self.model.review_index,
                    len(self.model.review_items) - 1,
                )
            )
        self._main_query("#review-detail", DetailPane).show_review(
            self.model.selected_review(),
            coverage=self.model.review_coverage,
        )
        self._update_tab_badges()
        self._review_table_version = self.model.review_version
        self._review_table_rendered = True

    def _request_review_load(self) -> None:
        if self._closing or not self._snapshot_ready:
            return
        if self._review_loading:
            self._review_reload_pending = True
            return
        self._review_loading = True
        self._review_reload_pending = False
        self._set_status("Refreshing review queue...")
        self.run_worker(
            self._review_worker,
            name="review",
            group="review",
            thread=True,
            exclusive=True,
            exit_on_error=False,
        )

    def _review_worker(self) -> tuple[int, int]:
        model = self.model
        start_version = model.data_version
        model.load_review(force=True)
        return start_version, model.data_version

    def _handle_review_loaded(self, result: Any) -> None:
        self._review_loading = False
        stable = (
            isinstance(result, tuple)
            and len(result) == 2
            and result[0] == result[1] == self.model.data_version
        )
        if not stable or self._review_reload_pending:
            self._review_reload_pending = False
            self._request_review_load()
            return
        if self._closing:
            return
        if self._snapshot_ready:
            self._render_review_panel()
        try:
            active = self.query_one("#tabs", TabbedContent).active
        except Exception:
            active = ""
        if active == "review":
            self._set_status(self.model.message)
        self.refresh_bindings()

    # -- context preview --------------------------------------------------
    def _read_preview_inputs(self) -> tuple[str, int | None] | None:
        query = self._main_query("#preview-query", Input).value
        raw_budget = self._main_query("#preview-budget", Input).value.strip()
        budget: int | None = None
        if raw_budget:
            try:
                budget = int(raw_budget)
            except ValueError:
                self._set_status("Preview budget must be an integer")
                return None
            if budget <= 0:
                self._set_status("Preview budget must be positive")
                return None
        return query, budget

    def _start_preview(self, query: str, budget: int | None) -> None:
        self._preview_loading = True
        self._preview_request_key = (query, budget)
        self._main_query("#preview-output", Static).update("Building preview...")
        self._set_status("Building context preview")
        self.run_worker(
            lambda: self.model.preview_snapshot(query, budget=budget),
            name="preview",
            group="preview",
            thread=True,
            exclusive=True,
        )

    def _autostart_preview(self) -> None:
        """Start a preview only when the query or budget actually changed."""

        if self._closing:
            return
        self._preview_requested = True
        if not self._snapshot_ready:
            return
        inputs = self._read_preview_inputs()
        if inputs is None:
            return
        key = inputs
        if self._preview_request_key == key and (
            self._preview_loading or self._preview_rendered_key == key
        ):
            return
        self._start_preview(*inputs)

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
        self._search_dirty = True
        if self._search_timer is not None:
            self._search_timer.stop()
            self._search_timer = None
        if self._snapshot_ready:
            self._search_timer = self.set_timer(
                0.25, self._apply_search_refresh
            )

    def _apply_search_refresh(self) -> None:
        self._search_timer = None
        self._search_dirty = False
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
            self._main_query("#review-detail", DetailPane).show_review(
                self.model.selected_review(),
                coverage=self.model.review_coverage,
            )
        elif table_id == "facts-table":
            self.model.fact_index = row
            self._schedule_fact_detail()
        elif table_id == "sessions-table":
            self.model.session_index = row
            self._main_query("#session-detail", DetailPane).show_session(
                self.model.selected_session()
            )
        elif table_id == "pending-table":
            self.model.pending_index = row
            self._main_query("#pending-detail", DetailPane).show_pending(
                self.model.selected_pending()
            )
        elif table_id == "trash-table":
            self.model.trash_index = row
            self._main_query("#trash-detail", DetailPane).show_trash_item(
                self.model.selected_trash()
            )

    def _schedule_fact_detail(self) -> None:
        """Debounce the expensive SQLite detail load while scrolling."""

        if self._fact_detail_timer is not None:
            try:
                self._fact_detail_timer.stop()
            except Exception:
                pass
        self._fact_detail_pending_index = self.model.fact_index
        cached = self.model.cached_fact_detail()
        if cached is not None:
            self._main_query("#fact-detail", DetailPane).show_fact(
                cached,
                show_links=self._fact_show_links,
                show_outcomes=self._fact_show_outcomes,
            )
        self._fact_detail_timer = self.set_timer(
            0.08, self._apply_fact_detail
        )

    def _apply_fact_detail(self) -> None:
        self._fact_detail_timer = None
        if self._closing or not self._snapshot_ready or self._refreshing:
            return
        try:
            active = self.query_one("#tabs", TabbedContent).active
        except Exception:
            return
        if active != "facts":
            return
        try:
            fact = self.model.selected_fact()
        except (sqlite3.Error, OSError) as exc:
            self._set_status(f"Fact detail failed: {exc}")
            return
        self._main_query("#fact-detail", DetailPane).show_fact(
            fact,
            show_links=self._fact_show_links,
            show_outcomes=self._fact_show_outcomes,
        )

    def on_tabbed_content_tab_activated(
        self, event: TabbedContent.TabActivated
    ) -> None:
        del event
        # Mouse clicks and numeric shortcuts both land here; the activation
        # work is render-only unless the active pane needs a cache refresh.
        if self._closing:
            return
        if isinstance(self.screen, (SplashScreen, StartupErrorScreen)):
            return
        try:
            active = self.query_one("#tabs", TabbedContent).active
        except Exception:
            return
        if active not in TAB_IDS:
            return
        suppressed = self._suppress_focus_activations > 0
        if suppressed:
            self._suppress_focus_activations -= 1
        self._activate_tab(active, focus_pane=not suppressed)

    # -- tab activation ---------------------------------------------------
    def _activate_tab(self, tab: str, *, focus_pane: bool = True) -> None:
        if self._closing:
            return
        self._set_status("")
        self.model.trash = tab == "trash"
        if tab != "trash":
            self._last_non_trash_tab = tab
        self._main_query("#context-bar", Static).update(self._context_text())
        if not self._snapshot_ready:
            if tab == "review":
                self._review_requested = True
            elif tab == "health":
                self._health_requested = True
            elif tab == "context":
                self._preview_requested = True
        elif tab == "review":
            self._ensure_review_panel()
        elif tab == "health":
            self._health_requested = True
            self.refresh_health()
            self._ensure_doctor_check()
        elif tab == "context":
            self._preview_requested = True
            self._autostart_preview()
        else:
            if tab == "trash":
                self.model.ensure_trash_rows()
            self._render_tab(tab)
            self._update_details(tab)
            self._update_tab_badges()
        self.refresh_bindings()
        self._focus_generation += 1
        if not focus_pane:
            return
        self._suppress_pane_focus = False
        self.call_after_refresh(
            self._apply_pane_focus, self._focus_generation
        )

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

    def _apply_pane_focus(self, generation: int | None = None) -> None:
        """Focus the active pane unless an explicit focus target won."""

        if self._closing:
            return
        if generation is not None and generation != self._focus_generation:
            return
        if len(self.screen_stack) > 1:
            return
        if self._suppress_pane_focus:
            return
        self._focus_active_pane()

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
        del parameters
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

    def action_escape(self) -> None:
        if len(self.screen_stack) > 1:
            self.screen.dismiss(None)
            return
        search = self.query_one("#search", Input)
        was_search = search.has_focus
        had_query = bool(search.value) or (
            self._snapshot_ready and bool(self.model.query)
        )
        if had_query:
            self.model.query = ""
            self._search_dirty = False
            if search.value:
                self._refreshing = True
                try:
                    search.value = ""
                finally:
                    self._refreshing = False
            self.model.message = "Search cleared"
            if self._snapshot_ready:
                self.refresh_all()
        if was_search:
            self.query_one("#tabs", TabbedContent).active = "facts"
        self._suppress_pane_focus = False
        self._focus_active_pane()

    def action_change_theme(self) -> None:
        if isinstance(self.screen, ThemePickerScreen):
            return
        self.push_screen(ThemePickerScreen(), self._on_theme_picked)

    def search_themes(self) -> None:
        self.action_change_theme()

    def action_show_tab(self, tab: str) -> None:
        if tab not in TAB_IDS or self._closing:
            return
        tabs = self.query_one("#tabs", TabbedContent)
        if tabs.active == tab:
            # No TabActivated message fires for the current tab, so run the
            # same activation path the event handler would.
            self._activate_tab(tab)
            return
        tabs.active = tab

    def action_next_tab(self) -> None:
        tabs = self.query_one("#tabs", TabbedContent)
        current = tabs.active if tabs.active in TAB_IDS else "facts"
        self.action_show_tab(TAB_IDS[(TAB_IDS.index(current) + 1) % len(TAB_IDS)])

    def action_previous_tab(self) -> None:
        tabs = self.query_one("#tabs", TabbedContent)
        current = tabs.active if tabs.active in TAB_IDS else "facts"
        self.action_show_tab(TAB_IDS[(TAB_IDS.index(current) - 1) % len(TAB_IDS)])

    def action_focus_search(self) -> None:
        tabs = self.query_one("#tabs", TabbedContent)
        self._suppress_pane_focus = True
        self._focus_generation += 1
        if tabs.active != "facts":
            self._suppress_focus_activations += 1
            tabs.active = "facts"
        self.query_one("#search", Input).focus()

    def action_refresh(self) -> None:
        if not self._snapshot_ready:
            self._set_status("Loading local memory...")
            return
        self.model.message = "Refreshed"
        self.refresh_all(include_health=True)

    def _render_preview(self, payload: dict[str, Any]) -> None:
        try:
            from ..core.preview import format_preview
        except ImportError:
            from core.preview import format_preview
        output = self._main_query("#preview-output", Static)
        width = max(50, int(getattr(self.size, "width", 100)) - 4)
        output.update(format_preview(payload, width=width, color=False))

    def action_preview_context(self) -> None:
        self._preview_requested = True
        if not self._snapshot_ready:
            self._set_status("Loading local memory...")
            return
        inputs = self._read_preview_inputs()
        if inputs is None:
            return
        self._start_preview(*inputs)

    async def on_input_submitted(self, event: Any) -> None:
        input_id = str(getattr(getattr(event, "input", None), "id", "") or "")
        if input_id in {"preview-query", "preview-budget"}:
            event.stop()
            self.action_preview_context()

    def _ensure_doctor_check(self) -> None:
        if self._doctor_running or self._doctor_report is not None:
            return
        if self._doctor_error:
            return
        self._start_doctor_check(reveal=False)

    def _start_doctor_check(self, *, reveal: bool) -> None:
        self._doctor_requested = True
        if reveal:
            self.action_show_tab("health")
        if self._doctor_running or self._closing:
            return
        if not self._snapshot_ready:
            self._doctor_requested = True
            return
        self._doctor_running = True
        self._main_query(DoctorPane).show_loading()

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
        name = event.worker.name
        if name == "bootstrap":
            self._handle_bootstrap_state(event)
            return
        if name == "review":
            self._handle_review_state(event)
            return
        if name == "refresh":
            self._handle_refresh_state(event)
            return
        if name == "health":
            self._handle_health_state(event)
            return
        if name == "preview":
            if event.state == WorkerState.SUCCESS:
                payload = event.worker.result
                if isinstance(payload, dict):
                    self._render_preview(payload)
                    self._preview_rendered_key = self._preview_request_key
                    self._set_status("Context preview ready")
                else:
                    self._set_status("Preview returned no data")
            elif event.state == WorkerState.ERROR:
                self._set_status(f"Preview failed: {event.worker.error}")
            self._preview_loading = False
            return
        if name != "doctor":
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

    def _handle_bootstrap_state(self, event: Worker.StateChanged) -> None:
        if event.state == WorkerState.SUCCESS:
            if self._closing:
                return
            self._on_model_loaded()
        elif event.state == WorkerState.ERROR:
            if self._closing:
                return
            self._on_model_failed(event.worker.error or "unknown error")

    def _handle_review_state(self, event: Worker.StateChanged) -> None:
        if event.state == WorkerState.SUCCESS:
            self._handle_review_loaded(event.worker.result)
        elif event.state == WorkerState.ERROR:
            self._review_loading = False
            self._set_status(f"Review queue failed: {event.worker.error}")
        elif event.state == WorkerState.CANCELLED:
            self._review_loading = False

    def _handle_health_state(self, event: Worker.StateChanged) -> None:
        if event.state == WorkerState.SUCCESS:
            self._health_loading = False
            result = event.worker.result
            if isinstance(result, dict):
                self._render_health_success(result)
            else:
                self._health_error = "health snapshot returned no data"
                self._render_health_report()
        elif event.state == WorkerState.ERROR:
            self._health_loading = False
            self._health_error = str(event.worker.error or "unknown error")
            self._render_health_report()
            self._set_status(f"Health failed: {self._health_error}")
        elif event.state == WorkerState.CANCELLED:
            self._health_loading = False

    def _render_doctor_report(self) -> None:
        if isinstance(self.screen, (SplashScreen, StartupErrorScreen)):
            return
        if not self._snapshot_ready:
            return
        try:
            pane = self._main_query(DoctorPane)
        except Exception:
            return
        if self._doctor_error:
            pane.show_error(self._doctor_error)
        elif self._doctor_report is not None:
            pane.show_report(self._doctor_report)
        elif self._doctor_requested and not self._doctor_running:
            pane.show_loading()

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
            self.model.review_action("approve", reload_review=False)
        else:
            self.model.approve_selected()
        self.refresh_all(reload=False)

    def action_reject_pending(self) -> None:
        active = self.query_one("#tabs", TabbedContent).active
        if active == "review":
            self.model.review_action("reject", reload_review=False)
        else:
            self.model.reject_selected()
        self.refresh_all(reload=False)

    def action_review_keep_left(self) -> None:
        self.model.review_action("keep_left", reload_review=False)
        self.refresh_all(reload=False)

    def action_review_keep_right(self) -> None:
        self.model.review_action("keep_right", reload_review=False)
        self.refresh_all(reload=False)

    def action_review_coexist(self) -> None:
        self.model.review_action("coexist", reload_review=False)
        self.refresh_all(reload=False)

    def action_review_archive(self) -> None:
        self.model.review_action("archive", reload_review=False)
        self.refresh_all(reload=False)

    def action_help(self) -> None:
        self.push_screen(HelpScreen())

    def action_quit(self) -> None:
        self._discard_pending_callbacks()
        self.exit()


def _stdout_isatty() -> bool:
    isatty = getattr(sys.stdout, "isatty", None)
    return bool(callable(isatty) and isatty())


def _probe_database(db_path: str | Path) -> str:
    """Return an error message when a non-interactive run cannot open the DB."""

    model = MemoryTUI(db_path, deferred=True, load_review=False)
    try:
        model.load()
    except TUIStartupError as exc:
        return str(exc)
    finally:
        model.close()
    return ""


def run_tui(
    db_path: str | Path,
    *,
    peer_id: str | None = None,
    workspace_id: str = "hermes",
    scope_id: str = "",
    home: str | Path | None = None,
    backup_dir: str | Path | None = None,
    config_path: str | Path | None = None,
    theme: str = "local-memory",
    show_splash: bool = False,
    config: dict[str, Any] | None = None,
) -> int:
    if not _stdout_isatty():
        # A piped/redirected stdout cannot display the TUI; fail fast with a
        # readable message instead of painting escape sequences.
        error = _probe_database(db_path)
        if error:
            print(f"local-memory tui: {error}", file=sys.stderr)
            return 1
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
            config=config,
        )
    except TUIStartupError as exc:
        print(f"local-memory tui: {exc}", file=sys.stderr)
        return 1
    app.run()
    if app._exit_message:
        print(app._exit_message, file=sys.stderr)
    return int(app._exit_code)


def main(argv: Sequence[str] | None = None) -> int:
    """Compatibility wrapper; the real parser lives in :mod:`tui.cli`."""

    from .cli import main as cli_main

    return cli_main(argv)


__all__ = ["MemoryTUIApp", "main", "run_tui"]
