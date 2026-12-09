"""Compatibility entrypoint for the local-memory TUI.

The implementation lives in the :mod:`tui` package.  This file remains so
existing ``python3 tui.py`` and ``local-memory-tui`` workflows keep working.
"""

from __future__ import annotations

from tui import KEYMAP, MemoryTUI, main, run_tui, smoke_test
from tui.version import PLUGIN_VERSION, TUI_TITLE, plugin_version

__all__ = [
    "KEYMAP",
    "MemoryTUI",
    "PLUGIN_VERSION",
    "TUI_TITLE",
    "main",
    "plugin_version",
    "run_tui",
    "smoke_test",
]


if __name__ == "__main__":
    raise SystemExit(main())