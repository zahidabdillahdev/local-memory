"""Short, skippable, theme-aware TUI splash screen."""

from __future__ import annotations

from typing import Any, Callable

from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Vertical
from textual.screen import ModalScreen
from textual.widgets import Static

from ..widgets.banner import BrandBanner

LOADING_FRAMES = (
    "Loading local memory ·  ",
    "Loading local memory ·· ",
    "Loading local memory ···",
)

SPLASH_MIN_SECONDS = 0.9


class SplashScreen(ModalScreen[None]):
    """Show the brand mark while the first data snapshot loads."""

    BINDINGS = [
        Binding("q", "quit_app", "Quit", priority=True),
        Binding("ctrl+c", "quit_app", "Quit", priority=True),
        Binding("enter", "dismiss_splash", "Continue", priority=True),
        Binding("space", "dismiss_splash", "Continue", priority=True),
        Binding("escape", "dismiss_splash", "Continue", priority=True),
    ]

    def __init__(self, *, on_ready: Callable[[], None] | None = None) -> None:
        super().__init__(id="splash")
        self._on_ready = on_ready
        self._done = False
        self._frame = 0
        self._minimum_elapsed = False
        self._data_ready = False
        self._dots_timer = None
        self._dismiss_timer = None

    def compose(self) -> ComposeResult:
        yield Vertical(
            BrandBanner(),
            Static(
                LOADING_FRAMES[0],
                id="splash-loading",
                markup=False,
            ),
            id="splash-panel",
        )

    def on_mount(self) -> None:
        self._dots_timer = self.set_interval(0.25, self._tick)
        self._dismiss_timer = self.set_timer(
            SPLASH_MIN_SECONDS, self._auto_dismiss
        )
        if self._on_ready is not None:
            # Wait for the first splash frame before starting database work.
            self.app.call_after_refresh(self._notify_ready)

    def _notify_ready(self) -> None:
        if self._done:
            return
        callback = self._on_ready
        self._on_ready = None
        if callback is not None:
            callback()

    def _tick(self) -> None:
        if self._done:
            return
        self._frame += 1
        try:
            self.query_one("#splash-loading", Static).update(
                LOADING_FRAMES[self._frame % len(LOADING_FRAMES)]
            )
        except Exception:
            pass

    def mark_data_ready(self) -> None:
        """Allow the auto-dismiss once the minimum visible time has passed."""

        self._data_ready = True
        self._maybe_auto_dismiss()

    def _dismiss(self) -> None:
        if self._done:
            return
        self._done = True
        if self._dots_timer is not None:
            self._dots_timer.stop()
        if self._dismiss_timer is not None:
            self._dismiss_timer.stop()
        if self.is_mounted:
            self.dismiss(None)

    def abort(self) -> None:
        """Dismiss the splash without waiting for data (fatal startup error)."""

        self._dismiss()

    def _auto_dismiss(self) -> None:
        self._minimum_elapsed = True
        self._maybe_auto_dismiss()

    def _maybe_auto_dismiss(self) -> None:
        if self._data_ready and self._minimum_elapsed:
            self._dismiss()

    def action_dismiss_splash(self) -> None:
        self._dismiss()

    def action_quit_app(self) -> None:
        self._done = True
        discard = getattr(self.app, "_discard_pending_callbacks", None)
        if callable(discard):
            discard()
        self.app.exit()

    def on_key(self, event: Any) -> None:
        # Any ordinary key skips the splash; q/Ctrl+C quit the app.
        if self._done:
            return
        event.stop()
        if event.key in {"q", "ctrl+c"}:
            self.action_quit_app()
            return
        self._dismiss()

    def on_unmount(self) -> None:
        if self._dots_timer is not None:
            self._dots_timer.stop()
            self._dots_timer = None
        if self._dismiss_timer is not None:
            self._dismiss_timer.stop()
            self._dismiss_timer = None


class StartupErrorScreen(ModalScreen[None]):
    """Readable fatal startup error; any key exits the app."""

    BINDINGS = [
        Binding("q", "quit_now", "Quit", priority=True),
        Binding("ctrl+c", "quit_now", "Quit", priority=True),
        Binding("enter", "quit_now", "Quit", priority=True),
        Binding("space", "quit_now", "Quit", priority=True),
        Binding("escape", "quit_now", "Quit", priority=True),
    ]

    def __init__(self, message: str) -> None:
        super().__init__(id="startup-error")
        self._message = str(message or "unknown error")

    def compose(self) -> ComposeResult:
        yield Vertical(
            Static(
                "local-memory could not start",
                id="startup-error-title",
                markup=False,
            ),
            Static(self._message, id="startup-error-body", markup=False),
            Static(
                "Press any key to exit.",
                id="startup-error-hint",
                markup=False,
            ),
            id="startup-error-panel",
        )

    def action_quit_now(self) -> None:
        discard = getattr(self.app, "_discard_pending_callbacks", None)
        if callable(discard):
            discard()
        self.app.exit()

    def on_key(self, event: Any) -> None:
        event.stop()
        self.action_quit_now()


__all__ = [
    "LOADING_FRAMES",
    "SPLASH_MIN_SECONDS",
    "SplashScreen",
    "StartupErrorScreen",
]
