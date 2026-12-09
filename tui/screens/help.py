"""Keyboard help modal."""

from __future__ import annotations

from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Vertical
from textual.screen import ModalScreen
from textual.widgets import Button, Static

HELP_TEXT = """\
Navigation
  1-7             switch tabs (Review, Facts, Sessions, Pending, Health, Trash, Context)
  Tab / Shift+Tab next / previous tab
  arrows          move selection
  /               focus live search
  r               refresh data (also in Ctrl+P)
  Ctrl+R          preview context (also in Ctrl+P)

Review Center
  a / x           approve / reject a pending observation or lesson
  k / K           conflict: keep the left / right fact
  b               conflict: both facts are valid (coexist)
  A               archive a stale or harmful fact
  CLI             hermes local-memory review --json

Facts
  n               add a fact
  e               edit the selected fact (text, category, scope)
  P               pin or unpin a fact
  d               move the selected fact to Trash
  u               undo the last delete
  U               un-supersede the stale fact replaced by this fact
  l / o           toggle links / outcomes in the fact detail

Sessions
  Enter           inspect the selected session
  d               purge the selected session (confirmation, include-facts toggle)

Health
  c               compact the SQLite database safely

Trash
  t / 6           jump to/from the Trash tab
  u / Enter       restore the selected item
  x / d           delete the selected item forever (confirmation)
  X (Shift+X)     empty Trash (confirmation)

Pending
  a               approve the selected observation
  x               reject the selected observation

CLI & Maintenance
  hermes local-memory review
  hermes local-memory doctor
  hermes local-memory doctor --fix
  hermes local-memory status --verbose
  hermes local-memory pending

Global
  Ctrl+P          command palette (all actions, including hidden shortcuts)
  ?               this help
  q / Ctrl+C      quit gracefully
  Esc             clear/exit search or close a dialog
"""


class HelpScreen(ModalScreen[None]):
    BINDINGS = [
        Binding("escape", "close", "Close", show=False),
        Binding("question_mark", "close", "Close", show=False),
        Binding("?", "close", "Close", show=False),
        Binding("enter", "close", "Close", show=False),
    ]

    def compose(self) -> ComposeResult:
        yield Vertical(
            Static("local-memory TUI", id="help-title"),
            Static(HELP_TEXT, id="help-body", markup=False),
            Button("Close", id="help-close", variant="primary"),
            id="help-dialog",
        )

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "help-close":
            self.dismiss(None)

    def action_close(self) -> None:
        self.dismiss(None)