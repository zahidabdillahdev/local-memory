"""Shared filesystem path helpers for CLI, TUI, and provider output.

This module is dependency-free so the CLI parser can import it without loading
SQLite, embeddings, or any other runtime machinery.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any


def display_path(path: Any) -> str:
    """Render a home-relative path with ``~`` when possible."""

    expanded = Path(path).expanduser()
    try:
        return f"~/{expanded.relative_to(Path.home())}"
    except ValueError:
        return str(expanded)
