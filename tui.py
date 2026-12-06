"""Compatibility entrypoint for the local-memory TUI.

The implementation lives in the :mod:`tui` package.  This file remains so
existing ``python3 tui.py`` and ``local-memory-tui`` workflows keep working.
"""

from __future__ import annotations

from tui import KEYMAP, MemoryTUI, main, run_tui, smoke_test

__all__ = ["KEYMAP", "MemoryTUI", "main", "run_tui", "smoke_test"]


if __name__ == "__main__":
    raise SystemExit(main())