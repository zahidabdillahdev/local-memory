"""Argument parsing for the local-memory TUI.

This module deliberately imports the Textual app lazily so the headless smoke
test remains usable without the optional UI dependency installed.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path
from typing import Any, Sequence

try:
    from ..core.config import (
        CONFIG_FILENAME,
        _load_config,
        _resolve_db_path,
        resolve_hermes_home,
    )
    from ..core.maintenance import resolve_backup_dir
except ImportError:  # direct import from the plugin directory
    from core.config import (
        CONFIG_FILENAME,
        _load_config,
        _resolve_db_path,
        resolve_hermes_home,
    )
    from core.maintenance import resolve_backup_dir

from .data import TUIStartupError, smoke_test


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Keyboard-driven terminal UI for local-memory"
    )
    parser.add_argument("--db", default="", help="path to local_memory.db")
    parser.add_argument("--peer", default=None)
    parser.add_argument("--workspace", default=None)
    parser.add_argument("--scope", default=None)
    parser.add_argument("--home", default="", help=argparse.SUPPRESS)
    parser.add_argument("--backup-dir", default="", help=argparse.SUPPRESS)
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="exercise the TUI data path without starting Textual",
    )
    return parser


def resolve_runtime(args: argparse.Namespace) -> dict[str, Any]:
    """Resolve home, config, DB, workspace, scope, and backups consistently."""

    home = (
        Path(args.home).expanduser()
        if getattr(args, "home", "")
        else resolve_hermes_home()
    )
    config = _load_config(home)
    config_path = home / CONFIG_FILENAME
    db_path = (
        Path(args.db).expanduser()
        if getattr(args, "db", "")
        else _resolve_db_path(home, config)
    )
    workspace = str(
        getattr(args, "workspace", None)
        or config.get("workspace_id")
        or "hermes"
    )
    raw_peer = getattr(args, "peer", None)
    peer = str(
        raw_peer
        if raw_peer is not None
        else (config.get("peer_id") or "local-user")
    ).strip() or "local-user"
    scope_id = (
        str(args.scope)
        if getattr(args, "scope", None) is not None
        else str(config.get("scope_id") or "")
    )
    backup_dir = (
        Path(args.backup_dir).expanduser()
        if getattr(args, "backup_dir", "")
        else resolve_backup_dir(home, config.get("backup_dir"))
    )
    return {
        "home": home,
        "config": config,
        "config_path": config_path,
        "db_path": db_path,
        "workspace": workspace,
        "peer": peer,
        "scope_id": scope_id,
        "backup_dir": backup_dir,
    }


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.smoke_test and not args.home:
        # Standalone smoke runs must not need a hosted Hermes home or read the
        # live profile: use a throwaway home for both config and the database.
        with tempfile.TemporaryDirectory(prefix="local-memory-tui-home-") as tmp:
            args.home = tmp
            runtime = resolve_runtime(args)
            db_path = Path(args.db).expanduser() if args.db else Path(tmp) / "smoke.db"
            result = smoke_test(
                db_path,
                home=runtime["home"],
                config=runtime["config"],
                config_path=runtime["config_path"],
            )
            print(json.dumps(result, indent=2, ensure_ascii=False))
            return 0 if result.get("status") == "ok" else 1
    runtime = resolve_runtime(args)
    try:
        if args.smoke_test:
            result = smoke_test(
                runtime["db_path"],
                home=runtime["home"],
                config=runtime["config"],
                config_path=runtime["config_path"],
            )
            print(json.dumps(result, indent=2, ensure_ascii=False))
            return 0 if result.get("status") == "ok" else 1

        try:
            from .app import run_tui
        except ImportError as exc:
            print(
                "local-memory tui: Textual is required for the interactive UI. "
                "Install it with: python3 -m pip install 'textual>=0.86'\n"
                f"Import error: {exc}",
                file=sys.stderr,
            )
            return 2
        return run_tui(
            runtime["db_path"],
            peer_id=runtime["peer"],
            workspace_id=runtime["workspace"],
            scope_id=runtime["scope_id"],
            home=runtime["home"],
            backup_dir=runtime["backup_dir"],
            config_path=runtime["config_path"],
            theme=str(runtime["config"].get("tui_theme") or "local-memory"),
            show_splash=bool(runtime["config"].get("tui_splash", True)),
            config=runtime["config"],
        )
    except TUIStartupError as exc:
        print(f"local-memory tui: {exc}", file=sys.stderr)
        return 1


__all__ = ["build_parser", "main", "resolve_runtime"]
