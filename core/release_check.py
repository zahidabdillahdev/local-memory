"""Lightweight release check for local-memory.

The doctor's human output uses this module to detect a newer published
release. The check is deliberately fail-open: offline machines, DNS/HTTP
errors, timeouts, GitHub rate limits, or malformed responses all mean "no
update information" rather than a doctor failure. Results are cached briefly
so repeated doctor runs do not hammer the public API.

Set ``LOCAL_MEMORY_UPDATE_CHECK=0`` to disable the check, or override the
cache path with ``LOCAL_MEMORY_UPDATE_CACHE``. The cache defaults to the OS
temporary directory, never the Hermes profile.
"""

from __future__ import annotations

import json
import os
import re
import tempfile
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

RELEASES_URL = (
    "https://api.github.com/repos/zahidabdillahdev/local-memory/releases/latest"
)
UPDATE_COMMAND = "hermes plugins update local-memory"
DEFAULT_TIMEOUT = 1.5
CACHE_TTL_SECONDS = 6 * 60 * 60
FAILURE_CACHE_TTL_SECONDS = 5 * 60
CACHE_FILENAME = "local-memory-release-check.json"
OPT_OUT_ENV = "LOCAL_MEMORY_UPDATE_CHECK"
CACHE_ENV = "LOCAL_MEMORY_UPDATE_CACHE"
_DISABLED_VALUES = {"0", "false", "no", "off", "disabled"}
_NO_CACHE = object()


@dataclass(frozen=True)
class UpdateInfo:
    """A newer local-memory release than the running plugin."""

    current: str
    latest: str
    tag: str
    url: str

    def to_dict(self) -> dict[str, str]:
        return {
            "current": self.current,
            "latest": self.latest,
            "tag": self.tag,
            "url": self.url,
        }

    def notice(self) -> str:
        """Return the exact user-facing orange update notice copy."""

        return (
            f"Update available: local-memory v{self.latest} is out "
            f"(you're on v{self.current}) — includes proactive memory "
            "evolution and associative recall. Update via Hermes "
            f"Market/plugin manager or run {UPDATE_COMMAND}."
        )


def updates_disabled() -> bool:
    """Return True when the release check is explicitly opted out."""

    return os.environ.get(OPT_OUT_ENV, "").strip().lower() in _DISABLED_VALUES


def _version_key(value: str) -> tuple[int, ...]:
    cleaned = str(value or "").strip().lower()
    if cleaned.startswith("v"):
        cleaned = cleaned[1:]
    # Numeric comparison is enough for local-memory's stable vX.Y.Z tags.
    return tuple(int(part) for part in re.findall(r"\d+", cleaned))


def _cache_path() -> Path | None:
    override = os.environ.get(CACHE_ENV, "").strip()
    if override.lower() in _DISABLED_VALUES:
        return None
    if override:
        return Path(override).expanduser()
    return Path(tempfile.gettempdir()) / CACHE_FILENAME


def _read_cache() -> Any:
    path = _cache_path()
    if path is None:
        return _NO_CACHE
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        checked_at = float(payload["checked_at"])
        ok = bool(payload.get("ok"))
        ttl = CACHE_TTL_SECONDS if ok else FAILURE_CACHE_TTL_SECONDS
        if time.time() - checked_at > ttl:
            return _NO_CACHE
        if not ok:
            return None
        version = str(payload.get("version") or "").strip()
        if not version:
            return _NO_CACHE
        return {
            "version": version,
            "tag": str(payload.get("tag") or f"v{version}"),
            "url": str(payload.get("url") or ""),
        }
    except (OSError, ValueError, KeyError, TypeError):
        return _NO_CACHE


def _write_cache(release: dict[str, Any] | None) -> None:
    path = _cache_path()
    if path is None:
        return
    payload: dict[str, Any] = {
        "checked_at": time.time(),
        "ok": bool(release),
    }
    if release:
        payload.update(
            {
                "version": str(release.get("version") or ""),
                "tag": str(release.get("tag") or ""),
                "url": str(release.get("url") or ""),
            }
        )
    temp_path: Path | None = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=str(path.parent),
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temp_path = Path(handle.name)
            json.dump(payload, handle, separators=(",", ":"))
        os.chmod(temp_path, 0o600)
        os.replace(temp_path, path)
    except (OSError, ValueError, TypeError):
        if temp_path is not None:
            try:
                temp_path.unlink(missing_ok=True)
            except OSError:
                pass


def _fetch_latest_release(timeout: float = DEFAULT_TIMEOUT) -> dict[str, Any] | None:
    """Fetch the latest public release, returning None on any failure."""

    request = urllib.request.Request(
        RELEASES_URL,
        headers={
            "Accept": "application/vnd.github+json",
            "User-Agent": "hermes-local-memory-release-check",
        },
        method="GET",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            if int(getattr(response, "status", 0) or 0) != 200:
                return None
            payload = json.loads(response.read(65536).decode("utf-8"))
    except (
        OSError,
        TimeoutError,
        ValueError,
        urllib.error.HTTPError,
        urllib.error.URLError,
    ):
        return None
    if not isinstance(payload, dict):
        return None
    tag = str(payload.get("tag_name") or "").strip()
    version = tag[1:] if tag[:1].lower() == "v" else tag
    if not version:
        return None
    return {
        "version": version,
        "tag": tag,
        "url": str(payload.get("html_url") or ""),
    }


def latest_release(timeout: float = DEFAULT_TIMEOUT) -> dict[str, Any] | None:
    """Return cached/fetched latest-release metadata, or None on failure."""

    if updates_disabled():
        return None
    cached = _read_cache()
    if cached is not _NO_CACHE:
        return cached
    try:
        release = _fetch_latest_release(timeout=timeout)
    except Exception:  # noqa: BLE001 - release checks must never break doctor
        release = None
    try:
        _write_cache(release)
    except Exception:  # noqa: BLE001 - cache failures are never user-facing
        pass
    return release


def check_for_update(
    current_version: str,
    *,
    timeout: float = DEFAULT_TIMEOUT,
) -> UpdateInfo | None:
    """Return UpdateInfo when a newer release exists; never raise or warn."""

    try:
        if updates_disabled():
            return None
        current = str(current_version or "").strip()
        current_key = _version_key(current)
        if not current_key:
            return None
        release = latest_release(timeout=timeout)
        if not release:
            return None
        latest = str(release.get("version") or "").strip()
        if not latest or _version_key(latest) <= current_key:
            return None
        tag = str(release.get("tag") or f"v{latest}")
        return UpdateInfo(
            current=current,
            latest=latest,
            tag=tag,
            url=str(release.get("url") or ""),
        )
    except Exception:  # noqa: BLE001 - release checks must never break doctor
        return None


__all__ = [
    "CACHE_ENV",
    "CACHE_TTL_SECONDS",
    "DEFAULT_TIMEOUT",
    "OPT_OUT_ENV",
    "UPDATE_COMMAND",
    "UpdateInfo",
    "check_for_update",
    "latest_release",
    "updates_disabled",
]
