"""Modal editor for adding and superseding facts."""

from __future__ import annotations

from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.screen import ModalScreen
from textual.widgets import Button, Input, Static


class FactEditorScreen(ModalScreen[dict[str, str] | None]):
    BINDINGS = [
        Binding("escape", "cancel", "Cancel", show=False),
        Binding("ctrl+s", "save", "Save", show=False),
    ]

    def __init__(
        self,
        *,
        title: str = "Add fact",
        text: str = "",
        category: str = "general",
        scope_id: str = "",
    ) -> None:
        super().__init__()
        self._title = title
        self._text = text
        self._category = category
        self._scope_id = scope_id

    def compose(self) -> ComposeResult:
        yield Vertical(
            Static(self._title, id="editor-title"),
            Input(
                value=self._text,
                placeholder="Durable fact (no secrets)",
                id="fact-text",
            ),
            Input(
                value=self._category,
                placeholder="category: general",
                id="fact-category",
            ),
            Input(
                value=self._scope_id,
                placeholder="scope: Global (or git:repo / dir:folder)",
                id="fact-scope",
            ),
            Horizontal(
                Button("Save", id="save", variant="primary"),
                Button("Cancel", id="cancel"),
                id="editor-buttons",
            ),
            id="editor-dialog",
        )

    def on_mount(self) -> None:
        self.query_one("#fact-text", Input).focus()

    def on_input_submitted(self, event: Input.Submitted) -> None:
        if event.input.id == "fact-text":
            self.query_one("#fact-category", Input).focus()
        elif event.input.id == "fact-category":
            self.query_one("#fact-scope", Input).focus()
        else:
            self.action_save()

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "save":
            self.action_save()
        elif event.button.id == "cancel":
            self.action_cancel()

    def action_save(self) -> None:
        text = self.query_one("#fact-text", Input).value.strip()
        if not text:
            self.query_one("#fact-text", Input).focus()
            return
        category = self.query_one("#fact-category", Input).value.strip()
        scope_id = self.query_one("#fact-scope", Input).value.strip()
        self.dismiss(
            {
                "text": text,
                "category": category or "general",
                "scope_id": scope_id,
            }
        )

    def action_cancel(self) -> None:
        self.dismiss(None)