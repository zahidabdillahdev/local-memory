"""Keyboard help modal."""

from __future__ import annotations

from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Vertical
from textual.screen import ModalScreen
from textual.widgets import Button, Static

HELP_TEXT = """\
Navigation
  1-5             switch tabs (Facts, Sessions, Pending, Health, Trash)
  Tab / Shift+Tab next / previous tab
  j/k or arrows   move selection
  /               focus live search
  r               refresh data

Facts / Sessions
  n               add a fact
  e               edit the selected fact (text, category, scope)
  U               un-supersede the stale fact replaced by this fact
  d               move the selected fact or session to Trash
                  (session facts are kept)
  u               undo the last delete

Trash
  t / 5           jump to/from the Trash tab
  u / Enter       restore the selected item
  x / d           delete the selected item forever (confirmation)
  X (Shift+X)     empty Trash (confirmation)

Pending
  a               approve the selected observation
  x               reject the selected observation

CLI & Maintenance
  hermes local-memory doctor
  hermes local-memory doctor --fix
  hermes local-memory status --verbose
  hermes local-memory pending

Global
  Ctrl+P          command palette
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