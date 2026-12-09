"""Resolve the local-memory plugin version for the TUI title."""

from __future__ import annotations

import re
from importlib import metadata
from pathlib import Path

_PACKAGE_NAME = "hermes-local-memory"


def _version_from_init(path: Path) -> str:
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return ""
    match = re.search(
        r"^_PLUGIN_VERSION\s*=\s*[\"']([^\"']+)[\"']",
        text,
        flags=re.MULTILINE,
    )
    return match.group(1).strip() if match else ""


def _version_from_plugin_yaml(path: Path) -> str:
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return ""
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("version:"):
            return stripped.split(":", 1)[1].strip().strip('"').strip("'")
    return ""


def plugin_version() -> str:
    """Return the loaded plugin version using local-first fallbacks.

    Resolution order:
    1. The provider module's ``_PLUGIN_VERSION`` when loaded as a package.
    2. The plugin root's ``__init__.py`` literal (standalone ``tui.py`` runs).
    3. ``plugin.yaml`` next to the plugin root.
    4. Installed package metadata.
    5. An empty string, so callers can render a clean unversioned title.
    """

    try:
        from .. import _PLUGIN_VERSION

        version = str(_PLUGIN_VERSION or "").strip()
        if version:
            return version
    except Exception:
        pass

    root = Path(__file__).resolve().parents[1]
    version = _version_from_init(root / "__init__.py")
    if version:
        return version
    version = _version_from_plugin_yaml(root / "plugin.yaml")
    if version:
        return version
    try:
        version = metadata.version(_PACKAGE_NAME).strip()
    except metadata.PackageNotFoundError:
        return ""
    except Exception:
        return ""
    return version


PLUGIN_VERSION = plugin_version()
TUI_TITLE = (
    f"local-memory v{PLUGIN_VERSION}" if PLUGIN_VERSION else "local-memory"
)

__all__ = ["PLUGIN_VERSION", "TUI_TITLE", "plugin_version"]
