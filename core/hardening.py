"""Small, dependency-free security helpers for local-memory.

The database and its backups contain private conversation history.  Keep them
readable only by the current user, and make backup integrity explicit with a
standard ``sha256sum``-compatible sidecar file.
"""

from __future__ import annotations

import hashlib
import hmac
import os
import re
import unicodedata
from pathlib import Path
from typing import Any

PRIVATE_FILE_MODE = 0o600
PRIVATE_DIR_MODE = 0o700
CHECKSUM_SUFFIX = ".sha256"
_CHECKSUM_RE = re.compile(r"^[0-9a-fA-F]{64}$")


def normalize_unicode_text(value: Any) -> str:
    """Normalize compatible glyphs and remove invisible format characters.

    The poisoning and secret detectors must see the same text a reader would
    perceive.  NFKC folds compatibility forms, while Unicode ``Cf`` characters
    (zero-width spaces, bidi controls, BOM, word joiners) are removed.
    """

    text = unicodedata.normalize("NFKC", str(value or ""))
    return "".join(char for char in text if unicodedata.category(char) != "Cf")


def chmod_private(
    path: str | Path,
    *,
    directory: bool = False,
    missing_ok: bool = True,
) -> bool:
    """Best-effort ``chmod 600`` (or ``700`` for directories).

    Returns ``True`` when the mode was applied.  Missing files are ignored by
    default because SQLite creates ``-wal``/``-shm`` sidecars lazily.
    """

    target = Path(path)
    try:
        os.chmod(target, PRIVATE_DIR_MODE if directory else PRIVATE_FILE_MODE)
    except FileNotFoundError:
        if not missing_ok:
            raise
        return False
    except OSError:
        return False
    return True

def harden_database(path: str | Path) -> dict[str, bool]:
    """Restrict the SQLite database and any live sidecar files."""

    database = Path(path)
    result: dict[str, bool] = {}
    for suffix in ("", "-wal", "-shm", "-journal"):
        key = suffix.lstrip("-") or "db"
        result[key] = chmod_private(Path(f"{database}{suffix}"))
    return result

def sha256_file(path: str | Path) -> str:
    """Return the hex SHA-256 digest of a file, read in bounded chunks."""

    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

def checksum_path_for(path: str | Path) -> Path:
    """Return the sidecar path for a backup (or any other file)."""

    return Path(f"{Path(path)}{CHECKSUM_SUFFIX}")


def sqlite_readonly_uri(path: str | Path) -> str:
    """Return a percent-encoded SQLite URI that opens *path* read-only."""

    uri = Path(path).expanduser().resolve().as_uri()
    separator = "&" if "?" in uri else "?"
    return f"{uri}{separator}mode=ro"


def write_checksum(path: str | Path) -> tuple[str, Path]:
    """Write a ``sha256sum``-compatible sidecar and return digest and path."""

    target = Path(path)
    digest = sha256_file(target)
    checksum_path = checksum_path_for(target)
    temporary = checksum_path.with_name(checksum_path.name + ".tmp")
    temporary.write_text(f"{digest}  {target.name}\n", encoding="utf-8")
    chmod_private(temporary)
    temporary.replace(checksum_path)
    chmod_private(checksum_path)
    return digest, checksum_path

def verify_checksum(path: str | Path) -> dict[str, Any]:
    """Verify a file against its ``.sha256`` sidecar without modifying it."""

    target = Path(path)
    checksum_path = checksum_path_for(target)
    result: dict[str, Any] = {
        "path": str(target),
        "checksum_path": str(checksum_path),
        "status": "missing_backup",
        "ok": False,
        "sha256": "",
        "expected": "",
    }
    if not target.is_file():
        return result
    actual = sha256_file(target)
    result["sha256"] = actual
    if not checksum_path.is_file():
        result["status"] = "missing_checksum"
        return result
    try:
        first_line = checksum_path.read_text(encoding="utf-8").splitlines()[0]
        expected = first_line.split()[0].strip().lower()
    except (OSError, IndexError, ValueError):
        result["status"] = "invalid_checksum"
        return result
    if not _CHECKSUM_RE.match(expected):
        result["status"] = "invalid_checksum"
        return result
    result["expected"] = expected
    if hmac.compare_digest(actual.lower(), expected):
        result["status"] = "ok"
        result["ok"] = True
    else:
        result["status"] = "mismatch"
    return result


# Descriptive aliases used by callers and tests.
verify_backup = verify_checksum
ensure_private_file = chmod_private
secure_database = harden_database