"""Small maintenance helpers for the local-memory SQLite database.

Automatic backups use SQLite's online backup API, verify the copy with
``PRAGMA quick_check``, and keep only the newest auto-backup files. Manual
backup files with other names are never touched.  New backups are private
(``0600``) and carry a SHA-256 checksum sidecar.
"""

from __future__ import annotations

import os
import re
import shutil
import sqlite3
import subprocess
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _normalize_trigger_sql(sql: Any) -> str:
    return " ".join(str(sql or "").split())


def _canonical_backup_triggers() -> dict[str, set[str]]:
    """Return the trigger SQL definitions shipped with this version.

    Names alone are not enough: a forged backup can reuse a legitimate trigger
    name with a malicious body.  Generate the current definitions from the
    schema constants so restores only accept trigger bodies we ship, while
    still accepting the two pre-v22 update-trigger bodies from older backups.
    """
    try:
        from .sessions import _SCHEMA as session_schema
        from .store import SCHEMA_SQL as store_schema
    except ImportError:  # direct import from the plugin directory
        from core.sessions import _SCHEMA as session_schema
        from core.store import SCHEMA_SQL as store_schema
    conn = sqlite3.connect(":memory:")
    try:
        conn.executescript(store_schema)
        conn.executescript(session_schema)
        rows = conn.execute(
            "SELECT name, sql FROM sqlite_master WHERE type = 'trigger'"
        ).fetchall()
    finally:
        conn.close()
    allowed: dict[str, set[str]] = {}
    for name, sql in rows:
        allowed.setdefault(str(name), set()).add(_normalize_trigger_sql(sql))
    allowed.setdefault("facts_au", set()).add(
        _normalize_trigger_sql(
            """
            CREATE TRIGGER facts_au AFTER UPDATE ON facts BEGIN
                INSERT INTO facts_fts (facts_fts, rowid, text, keywords, category)
                VALUES ('delete', old.id, old.text, old.keywords, old.category);
                INSERT INTO facts_fts (rowid, text, keywords, category)
                VALUES (new.id, new.text, new.keywords, new.category);
            END
            """
        )
    )
    allowed.setdefault("event_chunks_au", set()).add(
        _normalize_trigger_sql(
            """
            CREATE TRIGGER event_chunks_au AFTER UPDATE ON event_chunks BEGIN
                INSERT INTO event_chunks_fts (event_chunks_fts, rowid, content, role, session_id)
                VALUES ('delete', old.id, old.content, old.role, old.session_id);
                INSERT INTO event_chunks_fts (rowid, content, role, session_id)
                VALUES (new.id, new.content, new.role, new.session_id);
            END
            """
        )
    )
    return allowed


# Triggers created by local-memory itself.  A backup containing other triggers
# or views could alter or shadow behavior once restored as the live database.
_ALLOWED_BACKUP_TRIGGERS = frozenset(
    {
        "event_chunks_ad",
        "event_chunks_ai",
        "event_chunks_au",
        "events_fts_ad",
        "events_fts_ai",
        "facts_ad",
        "facts_ai",
        "facts_au",
        "session_summaries_fts_ad",
        "session_summaries_fts_ai",
        "session_summaries_fts_au",
    }
)

try:
    from .hardening import (
        checksum_path_for,
        chmod_private,
        harden_database,
        sqlite_readonly_uri,
        verify_checksum,
        write_checksum,
    )
except ImportError:  # direct import from the plugin directory
    from core.hardening import (
        checksum_path_for,
        chmod_private,
        harden_database,
        sqlite_readonly_uri,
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
            sqlite_readonly_uri(source_path), uri=True, timeout=5.0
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


def _all_backup_files(backup_dir: Path) -> list[Path]:
    """Return backup-sized SQLite files, newest first."""

    if not backup_dir.exists():
        return []
    files = [
        path
        for path in backup_dir.glob(f"*{_BACKUP_SUFFIX}")
        if path.is_file() and not path.name.endswith(".tmp")
    ]
    return sorted(
        files,
        key=lambda path: path.stat().st_mtime if path.exists() else 0,
        reverse=True,
    )


def _iso_mtime(path: Path) -> str:
    try:
        return datetime.fromtimestamp(
            path.stat().st_mtime, tz=timezone.utc
        ).isoformat(timespec="seconds")
    except OSError:
        return ""


def list_backups(backup_dir: str | Path) -> dict[str, Any]:
    """List local backup files without hashing every database.

    Use :func:`inspect_backup` or ``backup --verify`` when the caller needs a
    checksum and an integrity check.  Listing stays cheap even when backups
    are large.
    """

    directory = Path(backup_dir).expanduser()
    files = _all_backup_files(directory)
    backups: list[dict[str, Any]] = []
    for path in files:
        sidecar = checksum_path_for(path)
        backups.append(
            {
                "path": str(path),
                "name": path.name,
                "size_bytes": path.stat().st_size,
                "modified_at": _iso_mtime(path),
                "checksum_path": str(sidecar),
                "checksum_present": sidecar.is_file(),
                "checksum_status": (
                    "present" if sidecar.is_file() else "missing_checksum"
                ),
            }
        )
    return {
        "dir": str(directory),
        "count": len(backups),
        "latest": str(files[0]) if files else "",
        "backups": backups,
    }


def resolve_backup_path(value: str | Path | None, backup_dir: str | Path) -> Path | None:
    """Resolve ``latest``, an absolute path, or a name inside ``backup_dir``."""

    directory = Path(backup_dir).expanduser()
    raw = str(value or "latest").strip()
    if raw.lower() in {"", "latest", "newest"}:
        files = _all_backup_files(directory)
        return files[0] if files else None
    candidate = Path(raw).expanduser()
    if candidate.is_file():
        return candidate
    if not candidate.is_absolute():
        inside = directory / candidate
        if inside.is_file():
            return inside
    return candidate


def inspect_backup(
    backup_path: str | Path,
    *,
    expected_schema: int | None = None,
    allow_unverified: bool = False,
) -> dict[str, Any]:
    """Verify a backup's checksum, SQLite integrity, and schema version.

    The database is opened read-only.  A missing or mismatched checksum is a
    hard failure unless the caller explicitly opts into ``allow_unverified``.
    """

    path = Path(backup_path).expanduser()
    checksum = verify_checksum(path)
    result: dict[str, Any] = {
        "path": str(path),
        "exists": path.is_file(),
        "status": "missing_backup",
        "valid": False,
        "checksum_status": str(checksum.get("status") or ""),
        "checksum_valid": bool(checksum.get("ok")),
        "sha256": str(checksum.get("sha256") or ""),
        "checksum_path": str(checksum.get("checksum_path") or ""),
        "schema_version": 0,
        "meta_schema_version": 0,
        "facts": 0,
        "active_facts": 0,
        "size_bytes": 0,
        "quick_check": "",
        "foreign_key_errors": 0,
        "tables": [],
    }
    if not path.is_file():
        return result
    try:
        result["size_bytes"] = path.stat().st_size
    except OSError:
        pass
    if not checksum.get("ok") and not allow_unverified:
        result["status"] = str(checksum.get("status") or "checksum_failed")
        return result

    conn: sqlite3.Connection | None = None
    try:
        conn = sqlite3.connect(sqlite_readonly_uri(path), uri=True, timeout=5.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA query_only=ON")
        conn.execute("PRAGMA trusted_schema=OFF")
        checks = [str(row[0]) for row in conn.execute("PRAGMA quick_check")]
        result["quick_check"] = ",".join(checks)
        if checks != ["ok"]:
            result["status"] = "quick_check_failed"
            return result
        fk_rows = conn.execute("PRAGMA foreign_key_check").fetchall()
        result["foreign_key_errors"] = len(fk_rows)
        if fk_rows:
            result["status"] = "foreign_key_failed"
            return result

        result["schema_version"] = int(
            conn.execute("PRAGMA user_version").fetchone()[0] or 0
        )
        tables = {
            str(row[0])
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            ).fetchall()
        }
        result["tables"] = sorted(tables)
        if "meta" in tables:
            row = conn.execute(
                "SELECT value FROM meta WHERE key = 'schema_version'"
            ).fetchone()
            if row is not None:
                try:
                    result["meta_schema_version"] = int(row[0] or 0)
                except (TypeError, ValueError):
                    result["meta_schema_version"] = 0
        newest = max(
            int(result["schema_version"]), int(result["meta_schema_version"])
        )
        if not {"facts", "observations"}.issubset(tables):
            result["status"] = "not_a_local_memory_backup"
            return result
        if expected_schema is not None and newest > int(expected_schema):
            result["status"] = "future_schema"
            return result
        schema_rows = conn.execute(
            "SELECT type, name, sql FROM sqlite_master "
            "WHERE type IN ('table', 'view', 'trigger')"
        ).fetchall()
        views = sorted(
            str(row["name"]) for row in schema_rows if row["type"] == "view"
        )
        if views:
            result["status"] = "unexpected_schema_object"
            result["error"] = "backup contains views: " + ", ".join(views)[:200]
            return result
        unknown_triggers = sorted(
            str(row["name"])
            for row in schema_rows
            if row["type"] == "trigger"
            and str(row["name"]) not in _ALLOWED_BACKUP_TRIGGERS
        )
        if unknown_triggers:
            result["status"] = "unexpected_schema_object"
            result["error"] = (
                "backup contains unexpected triggers: "
                + ", ".join(unknown_triggers)[:200]
            )
            return result
        canonical_triggers = _canonical_backup_triggers()
        forged_triggers = sorted(
            str(row["name"])
            for row in schema_rows
            if row["type"] == "trigger"
            and _normalize_trigger_sql(row["sql"])
            not in canonical_triggers.get(str(row["name"]), set())
        )
        if forged_triggers:
            result["status"] = "unexpected_schema_object"
            result["error"] = (
                "backup triggers differ from shipped definitions: "
                + ", ".join(forged_triggers)[:200]
            )
            return result
        unsupported_virtual_tables = sorted(
            str(row["name"])
            for row in schema_rows
            if row["type"] == "table"
            and "VIRTUAL TABLE" in str(row["sql"] or "").upper()
            and not re.search(r"\bUSING\s+fts5\b", str(row["sql"] or ""), re.I)
        )
        if unsupported_virtual_tables:
            result["status"] = "unexpected_schema_object"
            result["error"] = (
                "backup contains unsupported virtual tables: "
                + ", ".join(unsupported_virtual_tables)[:200]
            )
            return result
        if "facts" in tables:
            result["facts"] = int(
                conn.execute("SELECT COUNT(*) FROM facts").fetchone()[0] or 0
            )
            result["active_facts"] = int(
                conn.execute(
                    "SELECT COUNT(*) FROM facts "
                    "WHERE valid_to IS NULL OR valid_to > ?",
                    (datetime.now(timezone.utc).isoformat(timespec="seconds"),),
                ).fetchone()[0]
                or 0
            )
        result["status"] = "ok" if checksum.get("ok") else "ok_unverified"
        result["valid"] = True
        return result
    except (OSError, sqlite3.DatabaseError, ValueError) as exc:
        result["status"] = "invalid_sqlite"
        result["error"] = str(exc)[:300]
        return result
    finally:
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass


def _open_by_other_process(db_path: Path) -> bool:
    """Best-effort check for another process holding the live database open."""

    lsof = shutil.which("lsof")
    if not lsof:
        return False
    try:
        result = subprocess.run(
            [lsof, "-t", str(db_path)],
            capture_output=True,
            text=True,
            timeout=2,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    pids = [line.strip() for line in result.stdout.splitlines() if line.strip()]
    return bool(pids)


def _copy_sqlite(source_path: Path, target_path: Path) -> None:
    """Copy a SQLite database through the online backup API."""

    target_path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    chmod_private(target_path.parent, directory=True)
    temporary = target_path.with_name(target_path.name + ".tmp")
    temporary.unlink(missing_ok=True)
    source: sqlite3.Connection | None = None
    destination: sqlite3.Connection | None = None
    success = False
    try:
        source = sqlite3.connect(
            sqlite_readonly_uri(source_path), uri=True, timeout=5.0
        )
        destination = sqlite3.connect(str(temporary), timeout=5.0)
        source.backup(destination)
        check = destination.execute("PRAGMA quick_check").fetchone()
        if check is None or str(check[0]) != "ok":
            raise RuntimeError("restored database quick_check failed")
        success = True
    finally:
        if destination is not None:
            destination.close()
        if source is not None:
            source.close()
        if not success:
            temporary.unlink(missing_ok=True)
    chmod_private(temporary)
    os.replace(temporary, target_path)
    harden_database(target_path)


def _has_live_wal(db_path: Path) -> bool:
    sidecar = Path(f"{db_path}-wal")
    try:
        return sidecar.exists() and sidecar.stat().st_size > 0
    except OSError:
        return True


def _prepare_live_database(db_path: Path) -> str:
    """Checkpoint and check that the live database is safe to replace.

    Returns an empty string when the database is quiescent, otherwise a short
    refusal reason.  A busy checkpoint means another writer/reader is active.
    """

    probe: sqlite3.Connection | None = None
    try:
        probe = sqlite3.connect(str(db_path), timeout=1.0)
        row = probe.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()
        busy = int(row[0]) if row is not None else 0
        if busy:
            return "live_database_locked_close_hermes"
    except sqlite3.OperationalError:
        return "live_database_locked_close_hermes"
    finally:
        if probe is not None:
            try:
                probe.close()
            except Exception:
                pass
    for suffix in ("-wal", "-shm"):
        sidecar = Path(f"{db_path}{suffix}")
        try:
            if suffix == "-wal" and sidecar.exists() and sidecar.stat().st_size > 0:
                return "live_database_has_wal_close_hermes"
            sidecar.unlink(missing_ok=True)
        except OSError:
            return "live_database_has_wal_close_hermes"
    return ""


def restore_backup(
    backup_path: str | Path,
    db_path: str | Path,
    *,
    target_path: str | Path | None = None,
    replace: bool = False,
    dry_run: bool = True,
    yes: bool = False,
    expected_schema: int | None = None,
    allow_unverified: bool = False,
    backup_dir: str | Path | None = None,
    keep: int = 7,
) -> dict[str, Any]:
    """Restore a verified backup to a side file or over the live database.

    Restoring to a side file is the safe default.  ``replace=True`` rewrites
    the live database only after creating a fresh pre-restore safety backup and
    confirming that no active WAL or writer is present.  Destructive work is a
    dry run until ``yes=True``.
    """

    source = Path(backup_path).expanduser()
    live = Path(db_path).expanduser()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    if replace and target_path is not None:
        raise ValueError("target_path and replace are mutually exclusive")
    if replace:
        target = live
    elif target_path is not None:
        target = Path(target_path).expanduser()
    else:
        target = live.with_name(f"{live.stem}.restored-{stamp}{live.suffix}")

    report = inspect_backup(
        source,
        expected_schema=expected_schema,
        allow_unverified=allow_unverified,
    )
    base: dict[str, Any] = {
        "backup": report,
        "source": str(source),
        "target": str(target),
        "replace": bool(replace),
        "dry_run": bool(dry_run),
    }
    if not report.get("valid"):
        return {
            **base,
            "status": "refused",
            "reason": str(report.get("status") or "invalid_backup"),
        }
    if source.resolve() == target.resolve():
        return {**base, "status": "refused", "reason": "source_equals_target"}
    if target.exists() and target != live:
        return {**base, "status": "refused", "reason": "target_exists"}
    if replace and not live.exists():
        return {**base, "status": "refused", "reason": "missing_live_database"}
    if dry_run:
        return {
            **base,
            "status": "dry_run",
            "would_create_safety_backup": bool(replace),
            "facts": int(report.get("facts") or 0),
            "active_facts": int(report.get("active_facts") or 0),
            "schema_version": int(report.get("schema_version") or 0),
        }
    if not yes:
        return {**base, "status": "confirmation_required"}

    if replace:
        if _open_by_other_process(live):
            return {
                **base,
                "status": "refused",
                "reason": "live_database_open_close_hermes",
            }
        staged = live.with_name(f".restore-source-{stamp}.db")
        try:
            _copy_sqlite(source, staged)
        except (OSError, sqlite3.DatabaseError, RuntimeError) as exc:
            staged.unlink(missing_ok=True)
            return {
                **base,
                "status": "refused",
                "reason": "staging_failed",
                "error": str(exc)[:300],
            }
        safety_dir = (
            Path(backup_dir).expanduser()
            if backup_dir is not None
            else live.parent / "backups"
        )
        try:
            safety = backup_now(live, safety_dir, keep=keep)
            if safety.get("status") != "created":
                return {
                    **base,
                    "status": "refused",
                    "reason": "safety_backup_failed",
                    "safety_backup": safety,
                }
            base["safety_backup"] = safety
            reason = _prepare_live_database(live)
            if reason:
                return {
                    **base,
                    "status": "refused",
                    "reason": reason,
                }
            if _open_by_other_process(live):
                return {
                    **base,
                    "status": "refused",
                    "reason": "live_database_open_close_hermes",
                }
            _copy_sqlite(staged, live)
        finally:
            staged.unlink(missing_ok=True)
        for suffix in ("-wal", "-shm"):
            Path(f"{live}{suffix}").unlink(missing_ok=True)
        harden_database(live)
        mode = "replaced_live"
    else:
        _copy_sqlite(source, target)
        mode = "copied"

    final = inspect_backup(target, expected_schema=expected_schema, allow_unverified=True)
    if not final.get("valid"):
        return {
            **base,
            "status": "restore_failed",
            "reason": str(final.get("status") or "verification_failed"),
            "verification": final,
        }
    return {
        **base,
        "status": "restored",
        "mode": mode,
        "facts": int(final.get("facts") or 0),
        "active_facts": int(final.get("active_facts") or 0),
        "schema_version": int(final.get("schema_version") or 0),
        "verification": final,
    }
