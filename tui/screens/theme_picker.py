"""Theme picker with live preview and cancel-to-revert semantics."""

from __future__ import annotations

from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Vertical
from textual.screen import ModalScreen
from textual.widgets import Input, OptionList, Static
from textual.widgets.option_list import Option


class ThemePickerScreen(ModalScreen[str | None]):
    """Fuzzy theme picker; arrows preview, Enter applies, Esc reverts."""

    BINDINGS = [
        Binding("up", "cursor_up", "Previous theme", show=False, priority=True),
        Binding("down", "cursor_down", "Next theme", show=False, priority=True),
        Binding("enter", "apply", "Apply theme", show=False, priority=True),
        Binding("escape", "cancel", "Cancel", show=False, priority=True),
    ]

    def __init__(self) -> None:
        super().__init__()
        self._original_theme = ""
        self._themes: list[str] = []
        self._visible: list[str] = []
        self._done = False

    def compose(self) -> ComposeResult:
        yield Vertical(
            Input(placeholder="Search for themes…", id="theme-search"),
            OptionList(id="theme-options"),
            Static(
                "↑/↓ preview · Enter apply · Esc cancel",
                id="theme-hint",
            ),
            id="theme-dialog",
        )

    def on_mount(self) -> None:
        self._original_theme = str(self.app.theme)
        self._themes = sorted(self.app.available_themes)
        self._refilter("")
        self.query_one("#theme-search", Input).focus()

    def _refilter(self, query: str) -> None:
        needle = query.strip().lower()
        self._visible = [
            name for name in self._themes if needle in name.lower()
        ]
        options = self.query_one("#theme-options", OptionList)
        options.clear_options()
        options.add_options(
            [Option(name, id=name) for name in self._visible]
        )
        if not self._visible:
            return
        selected = (
            self._original_theme
            if not needle and self._original_theme in self._visible
            else self._visible[0]
        )
        options.highlighted = self._visible.index(selected)
        self._preview(selected)

    def _set_theme_without_save(self, theme_name: str) -> None:
        app = self.app
        previous = bool(getattr(app, "_theme_previewing", False))
        app._theme_previewing = True
        try:
            app.theme = theme_name
        finally:
            app._theme_previewing = previous

    def _preview(self, theme_name: str | None) -> None:
        if not theme_name or theme_name == self.app.theme:
            return
        if theme_name in self.app.available_themes:
            self._set_theme_without_save(theme_name)

    def _selected_name(self) -> str | None:
        if not self._visible:
            return None
        options = self.query_one("#theme-options", OptionList)
        index = options.highlighted
        if index is None or not 0 <= int(index) < len(self._visible):
            index = 0
        return self._visible[int(index)]

    def on_input_changed(self, event: Input.Changed) -> None:
        if event.input.id == "theme-search":
            self._refilter(event.value)

    def on_input_submitted(self, event: Input.Submitted) -> None:
        if event.input.id == "theme-search":
            self.action_apply()

    def on_option_list_option_highlighted(
        self, event: OptionList.OptionHighlighted
    ) -> None:
        self._preview(event.option_id)

    def on_option_list_option_selected(
        self, event: OptionList.OptionSelected
    ) -> None:
        if event.option_id:
            self._set_theme_without_save(str(event.option_id))
        self.action_apply()

    def action_cursor_up(self) -> None:
        self.query_one("#theme-options", OptionList).action_cursor_up()

    def action_cursor_down(self) -> None:
        self.query_one("#theme-options", OptionList).action_cursor_down()

    def action_apply(self) -> None:
        if self._done:
            return
        self._done = True
        selected = self._selected_name()
        if selected:
            self._set_theme_without_save(selected)
            self._done = True
            self.dismiss(selected)
        else:
            self._set_theme_without_save(self._original_theme)
            self.dismiss(None)

    def action_cancel(self) -> None:
        if self._done:
            return
        self._done = True
        if self._original_theme:
            self._set_theme_without_save(self._original_theme)
        self.dismiss(None)


__all__ = ["ThemePickerScreen"]