"""Compatibility entrypoint for the local-memory CLI.

Hermes discovers ``cli.py`` at the plugin root and calls ``register_cli``.
The implementation lives in :mod:`core.cli`; this thin wrapper preserves the
host contract and direct ``import cli`` usage without keeping internals at the
repository root.
"""

from __future__ import annotations

try:
    from .core.cli import (
        local_memory_command,
        register_cli,
    )
except ImportError:  # direct import from the plugin directory
    from core.cli import (
        local_memory_command,
        register_cli,
    )

__all__ = ["register_cli", "local_memory_command"]
