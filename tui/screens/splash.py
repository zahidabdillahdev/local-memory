"""Short, skippable, theme-aware TUI splash screen."""

from __future__ import annotations

from typing import Any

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


class SplashScreen(ModalScreen[None]):
    """Show the brand mark briefly without delaying the workspace."""

    BINDINGS = [
        Binding("q", "quit_app", "Quit", priority=True),
        Binding("ctrl+c", "quit_app", "Quit", priority=True),
        Binding("enter", "dismiss_splash", "Continue", priority=True),
        Binding("space", "dismiss_splash", "Continue", priority=True),
        Binding("escape", "dismiss_splash", "Continue", priority=True),
    ]

    def __init__(self) -> None:
        super().__init__(id="splash")
        self._done = False
        self._frame = 0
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
        self._dismiss_timer = self.set_timer(0.9, self._auto_dismiss)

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

    def _auto_dismiss(self) -> None:
        self._dismiss()

    def action_dismiss_splash(self) -> None:
        self._dismiss()

    def action_quit_app(self) -> None:
        self._done = True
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


__all__ = ["LOADING_FRAMES", "SplashScreen"]
