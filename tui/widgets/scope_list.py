"""Workspace/scope selector widget."""

from __future__ import annotations

from typing import Any

from textual.widgets import OptionList
from textual.widgets.option_list import Option


class ScopeList(OptionList):
    """Compact scope picker with an ``all scopes`` entry first."""

    def __init__(self) -> None:
        super().__init__(id="scope-list")

    def show_scopes(
        self, scopes: list[dict[str, Any]], selected: int = 0
    ) -> None:
        self.clear_options()
        options: list[Option] = []
        for index, row in enumerate(scopes):
            workspace = str(row.get("workspace_id") or "")
            scope = str(row.get("scope_id") or "")
            if workspace == "*":
                label = "* all scopes"
            else:
                scope_label = str(row.get("label") or scope or "Global")
                label = f"{workspace}/{scope_label}"
                if row.get("is_active"):
                    label += "  ● active"
            options.append(Option(label, id=str(index)))
        self.add_options(options)
        if options:
            self.highlighted = max(0, min(int(selected), len(options) - 1))