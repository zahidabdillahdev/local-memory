"""Local-memory terminal UI package.

The interactive renderer requires Textual.  The data model, ``main`` parser,
and ``--smoke-test`` path remain importable without it.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

from .data import MemoryTUI, smoke_test
from .version import PLUGIN_VERSION, TUI_TITLE, plugin_version

KEYMAP = (
    ("1-4", "switch tabs"),
    ("Tab / Shift+Tab", "next / previous tab"),
    ("/", "live search"),
    ("j/k or arrows", "move selection"),
    ("n", "add fact"),
    ("e", "edit selected fact"),
    ("d", "soft-delete / restore"),
    ("u", "undo last delete"),
    ("t", "toggle trash"),
    ("a / x", "approve / reject pending"),
    ("r", "refresh"),
    ("Ctrl+P", "command palette"),
    ("?", "keymap help"),
    ("q / Ctrl+C", "quit"),
)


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
    from .app import run_tui as _run_tui

    return _run_tui(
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


def main(argv: Sequence[str] | None = None) -> int:
    from .cli import main as _main

    return _main(argv)


def __getattr__(name: str) -> Any:
    if name == "MemoryTUIApp":
        from .app import MemoryTUIApp

        return MemoryTUIApp
    raise AttributeError(name)


__all__ = [
    "KEYMAP",
    "MemoryTUI",
    "MemoryTUIApp",
    "PLUGIN_VERSION",
    "TUI_TITLE",
    "main",
    "plugin_version",
    "run_tui",
    "smoke_test",
]