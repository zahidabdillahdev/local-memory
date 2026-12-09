"""Small maintenance helpers for the local-memory SQLite database.

Automatic backups use SQLite's online backup API, verify the copy with
``PRAGMA quick_check``, and keep only the newest auto-backup files. Manual
backup files with other names are never touched.  New backups are private
(``0600``) and carry a SHA-256 checksum sidecar.
"""

from __future__ import annotations

import os
import sqlite3
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

try:
    from .hardening import (
        checksum_path_for,
        chmod_private,
        harden_database,
        verify_checksum,
        write_checksum,
    )
except ImportError:  # direct import from the plugin directory
    from core.hardening import (
        checksum_path_for,
        chmod_private,
        harden_database,
        verify_checksum,
        write_checksum,
    )

_BACKUP_PREFIX = "local_memory-auto-"
_BACKUP_SUFFIX = ".db"
_LOCK = threading.Lock()

# Public alias: callers often refer to backup verification, not checksums.
verify_backup = verify_checksum


def resolve_backup_dir(home: str | Path, raw: Any) -> Path:
    value = str(raw or "backups/local-memory")
    path = Path(os.path.expandvars(value)).expanduser()
    if not path.is_absolute():
        path = Path(home).expanduser() / path
    return path


def _backup_files(backup_dir: Path) -> list[Path]:
    if not backup_dir.exists():
        return []
    return sorted(
        backup_dir.glob(f"{_BACKUP_PREFIX}*{_BACKUP_SUFFIX}"),
        key=lambda path: path.name,
    )


def backup_status(db_path: str | Path, backup_dir: str | Path) -> dict[str, Any]:
    directory = Path(backup_dir).expanduser()
    files = _backup_files(directory)
    latest = files[-1] if files else None
    latest_at = ""
    checksum: dict[str, Any] = {
        "status": "missing_backup",
        "ok": False,
        "sha256": "",
        "checksum_path": "",
    }
    if latest is not None:
        latest_at = datetime.fromtimestamp(
            latest.stat().st_mtime, tz=timezone.utc
        ).isoformat(timespec="seconds")
        checksum = verify_checksum(latest)
    return {
        "dir": str(directory),
        "count": len(files),
        "latest": str(latest) if latest else "",
        "latest_at": latest_at,
        "db_path": str(db_path),
        "sha256": str(checksum.get("sha256") or ""),
        "latest_sha256": str(checksum.get("sha256") or ""),
        "checksum": str(checksum.get("sha256") or ""),
        "checksum_path": str(checksum.get("checksum_path") or ""),
        "checksum_status": str(checksum.get("status") or ""),
        "checksum_valid": bool(checksum.get("ok")),
    }


def _prune_backups(backup_dir: Path, keep: int) -> int:
    files = _backup_files(backup_dir)
    keep = max(1, int(keep))
    removed = 0
    for path in files[:-keep]:
        try:
            path.unlink(missing_ok=True)
            checksum_path_for(path).unlink(missing_ok=True)
            removed += 1
        except OSError:
            pass
    return removed


def backup_now(
    db_path: str | Path,
    backup_dir: str | Path,
    *,
    keep: int = 7,
) -> dict[str, Any]:
    """Create one verified backup immediately, even if a recent one exists."""

    return backup_if_due(
        db_path,
        backup_dir,
        interval_hours=0,
        keep=keep,
        now_ts=time.time(),
    )


def backup_if_due(
    db_path: str | Path,
    backup_dir: str | Path,
    *,
    interval_hours: float = 24.0,
    keep: int = 7,
    now_ts: float | None = None,
) -> dict[str, Any]:
    """Create one verified auto-backup unless the newest one is still fresh."""

    source_path = Path(db_path).expanduser()
    if not source_path.exists():
        return {"status": "missing_db", "path": ""}

    directory = Path(backup_dir).expanduser()
    directory.mkdir(parents=True, exist_ok=True, mode=0o700)
    chmod_private(directory, directory=True)

    with _LOCK:
        files = _backup_files(directory)
        current_time = time.time() if now_ts is None else float(now_ts)
        if files and interval_hours > 0:
            latest = files[-1]
            try:
                age_seconds = current_time - latest.stat().st_mtime
            except OSError:
                age_seconds = interval_hours * 3600 + 1
            if age_seconds < float(interval_hours) * 3600:
                checksum = verify_checksum(latest)
                if checksum.get("ok"):
                    return {
                        "status": "skipped",
                        "path": str(latest),
                        "sha256": str(checksum.get("sha256") or ""),
                        "checksum": str(checksum.get("sha256") or ""),
                        "checksum_path": str(checksum.get("checksum_path") or ""),
                        "checksum_status": str(checksum.get("status") or ""),
                        "checksum_valid": True,
                    }
                # A fresh but invalid/missing-checksum backup must not
                # suppress creation of a new verified backup.

        harden_database(source_path)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        target = directory / f"{_BACKUP_PREFIX}{stamp}{_BACKUP_SUFFIX}"
        temporary = target.with_name(target.name + ".tmp")

        source = sqlite3.connect(
            f"file:{source_path}?mode=ro", uri=True, timeout=5.0
        )
        destination = sqlite3.connect(str(temporary), timeout=5.0)
        success = False
        try:
            source.backup(destination)
            check = destination.execute("PRAGMA quick_check").fetchone()
            if check is None or str(check[0]) != "ok":
                raise RuntimeError("backup quick_check failed")
            success = True
        finally:
            destination.close()
            source.close()
            if not success:
                temporary.unlink(missing_ok=True)
                checksum_path_for(temporary).unlink(missing_ok=True)

        chmod_private(temporary)
        temporary.replace(target)
        harden_database(target)
        digest, checksum_path = write_checksum(target)
        removed = _prune_backups(directory, keep)
        return {
            "status": "created",
            "path": str(target),
            "size_bytes": target.stat().st_size,
            "sha256": digest,
            "checksum": digest,
            "checksum_path": str(checksum_path),
            "checksum_status": "ok",
            "checksum_valid": True,
            "removed": removed,
        }
