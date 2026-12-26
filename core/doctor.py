"""Read-only diagnostics and safe repairs for local-memory.

Checks are read-only.  Explicit ``--fix`` repairs are limited to file
permissions, missing checksum sidecars, and removing orphaned ``fact_links`` /
``fact_outcomes`` rows that point to nonexistent facts.  It never invokes pip:
Hermes installs the plugin's declared base ``python_dependencies`` when the
plugin is enabled; local HF embeddings use the optional ``local-embeddings``
extra, which doctor reports but never installs.
"""

from __future__ import annotations

import http.client
import importlib.util
import json
import os
import re
import sqlite3
import stat
import sys
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

try:
    from .config import _coerce_bool
    from .embeddings import _safe_url, resolve_secret_value
    from .hardening import (
        checksum_path_for,
        chmod_private,
        sha256_file,
        sqlite_readonly_uri,
        verify_checksum,
    )
    from .maintenance import resolve_backup_dir
except ImportError:  # direct import from the plugin directory
    from core.config import _coerce_bool
    from core.embeddings import _safe_url, resolve_secret_value
    from core.hardening import (
        checksum_path_for,
        chmod_private,
        sha256_file,
        sqlite_readonly_uri,
        verify_checksum,
    )
    from core.maintenance import resolve_backup_dir

EXPECTED_PLUGIN_VERSION = "1.5.0"
EXPECTED_SCHEMA_VERSION = 23
MIN_PYTHON = (3, 10)
MIN_RICH = "13.7"
MIN_TEXTUAL = "0.86"
MIN_TRANSFORMERS = "4.51.0"
MIN_SENTENCE_TRANSFORMERS = "5.0.0"
OPTIONAL_LOCAL_EMBEDDINGS_EXTRA = "local-embeddings"
PROVENANCE_FIX_HINT = "hermes local-memory maintain --provenance --dry-run"

OK = "ok"
WARN = "warn"
DEGRADED = "degraded"
FAIL = "fail"


@dataclass
class Check:
    id: str
    category: str
    name: str
    status: str
    message: str
    details: dict[str, Any] = field(default_factory=dict)
    repairable: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "category": self.category,
            "name": self.name,
            "status": self.status,
            "message": self.message,
            "details": self.details,
            "repairable": self.repairable,
        }


@dataclass
class DoctorReport:
    checks: list[Check]
    repairs: list[dict[str, Any]] = field(default_factory=list)

    @property
    def summary(self) -> dict[str, int]:
        counts = {OK: 0, WARN: 0, DEGRADED: 0, FAIL: 0}
        for check in self.checks:
            counts[check.status] = counts.get(check.status, 0) + 1
        return counts

    @property
    def status(self) -> str:
        counts = self.summary
        if counts[FAIL]:
            return FAIL
        if counts.get(DEGRADED):
            return DEGRADED
        if counts[WARN]:
            return WARN
        return OK

    @property
    def exit_code(self) -> int:
        return 1 if self.summary[FAIL] else 0

    @property
    def repairable(self) -> bool:
        return any(check.repairable for check in self.checks)

    @property
    def embedding_status(self) -> str:
        for check in self.checks:
            if check.id == "embedding:status":
                return str(check.details.get("embedding_status") or "")
        return ""

    @property
    def hermes_version(self) -> str:
        for check in self.checks:
            if check.id == "runtime:hermes":
                return str(check.details.get("hermes_version") or "")
        return ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "summary": self.summary,
            "embedding_status": self.embedding_status,
            "hermes_version": self.hermes_version,
            "checks": [check.to_dict() for check in self.checks],
            "repairs": self.repairs,
            "next_steps": next_steps(self),
        }


def _version_tuple(value: str) -> tuple[int, ...]:
    parts: list[int] = []
    for piece in str(value or "").replace("-", ".").split("."):
        digits = ""
        for char in piece:
            if char.isdigit():
                digits += char
            else:
                break
        if digits:
            parts.append(int(digits))
    return tuple(parts)


def _version_at_least(installed: str, minimum: str) -> bool:
    current = _version_tuple(installed)
    required = _version_tuple(minimum)
    if not current:
        return False
    width = max(len(current), len(required))
    return current + (0,) * (width - len(current)) >= required + (0,) * (
        width - len(required)
    )


def _package_version(import_name: str) -> str:
    try:
        from importlib.metadata import PackageNotFoundError, version
    except ImportError:
        return ""
    candidates = {
        "sentence_transformers": ["sentence-transformers"],
        "rich": ["rich"],
        "textual": ["textual"],
        "torch": ["torch"],
        "transformers": ["transformers"],
        "numpy": ["numpy"],
    }.get(import_name, [import_name])
    for package in candidates:
        try:
            return version(package)
        except PackageNotFoundError:
            continue
    return ""


def _package_available(import_name: str) -> bool:
    try:
        from importlib.util import find_spec

        return find_spec(import_name) is not None
    except (ImportError, ModuleNotFoundError, ValueError):
        return False


def _check_package(
    import_name: str,
    *,
    pip_name: str | None = None,
    minimum: str = "",
    label: str = "",
    category: str = "CLI & TUI Dependencies",
    optional_extra: str = "",
) -> Check:
    pip_name = pip_name or import_name
    name = label or import_name
    install_via = (
        (
            f"Install the optional '{optional_extra}' extra in the Python "
            "environment running Hermes, then restart; doctor never installs "
            "packages."
        )
        if optional_extra
        else (
            "Hermes installs python_dependencies when the plugin is "
            "enabled; re-enable the plugin and restart Hermes"
        )
    )
    if not _package_available(import_name):
        details: dict[str, Any] = {
            "package": pip_name,
            "import_name": import_name,
            "install_via": install_via,
        }
        if optional_extra:
            details["optional_extra"] = optional_extra
        return Check(
            id=f"package:{import_name}",
            category=category,
            name=name,
            status=FAIL,
            message=f"{name} is not installed",
            details=details,
            repairable=False,
        )
    installed = _package_version(import_name)
    if minimum and installed and not _version_at_least(installed, minimum):
        details = {
            "package": pip_name,
            "import_name": import_name,
            "installed": installed,
            "minimum": minimum,
            "install_via": install_via,
        }
        if optional_extra:
            details["optional_extra"] = optional_extra
        return Check(
            id=f"package:{import_name}",
            category=category,
            name=name,
            status=WARN,
            message=f"{name} {installed} is below {minimum}",
            details=details,
            repairable=False,
        )
    return Check(
        id=f"package:{import_name}",
        category=category,
        name=name,
        status=OK,
        message=f"{name} {installed or 'installed'}",
        details={
            "package": pip_name,
            "import_name": import_name,
            "installed": installed,
            "minimum": minimum,
        },
    )


def _plugin_file_version(path: Path) -> str:
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return ""
    if path.suffix == ".json":
        try:
            value = json.loads(text).get("version", "")
            return str(value or "")
        except (ValueError, AttributeError):
            return ""
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("version:"):
            return stripped.split(":", 1)[1].strip().strip('"').strip("'")
        if stripped.startswith("version") and "=" in stripped:
            return stripped.split("=", 1)[1].strip().strip('"').strip("'")
    return ""


def _plugin_root() -> Path:
    module_dir = Path(__file__).resolve().parent
    return module_dir.parent if module_dir.name == "core" else module_dir


def _init_version(path: Path) -> str:
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return ""
    match = re.search(
        r"^_PLUGIN_VERSION\s*=\s*[\"']([^\"']+)[\"']",
        text,
        flags=re.MULTILINE,
    )
    return match.group(1) if match else ""


def _changelog_version(path: Path) -> str:
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return ""
    for line in lines:
        match = re.match(r"^##\s+\[(\d+\.\d+\.\d+)\]", line.strip())
        if match:
            return match.group(1)
    return ""


def _release_metadata_check() -> Check:
    root = _plugin_root()
    versions = {
        "plugin.yaml": _plugin_file_version(root / "plugin.yaml"),
        "pyproject.toml": _plugin_file_version(root / "pyproject.toml"),
        "__init__.py": _init_version(root / "__init__.py"),
        "CHANGELOG.md": _changelog_version(root / "CHANGELOG.md"),
    }
    mismatches = [
        name
        for name, value in versions.items()
        if value != EXPECTED_PLUGIN_VERSION
    ]
    status = OK if not mismatches else FAIL
    if status == OK:
        message = f"release metadata aligned at {EXPECTED_PLUGIN_VERSION}"
    else:
        rendered = ", ".join(
            f"{name}={value or 'missing'}" for name, value in versions.items()
        )
        message = (
            "version drift: "
            f"expected {EXPECTED_PLUGIN_VERSION}; {rendered}"
        )
    return Check(
        id="release:metadata",
        category="Runtime & Plugin",
        name="Release metadata",
        status=status,
        message=message,
        details={
            "expected": EXPECTED_PLUGIN_VERSION,
            "versions": versions,
            "mismatches": mismatches,
        },
    )


def _hermes_version() -> str:
    """Return Hermes's base version through its published plugin API.

    ``hermes_user_agent`` is the documented public version seam for plugins;
    the previous ``get_version_info`` import was private to the CLI.  Keep the
    standalone-context fallback for direct doctor tests that do not run inside
    Hermes.
    """

    try:
        from hermes_cli.version_info import hermes_user_agent

        probe = str(hermes_user_agent("hermes") or "").strip()
        if "/" in probe:
            version = probe.rsplit("/", 1)[1].strip()
            if version:
                return version
    except Exception:
        pass
    return str(os.environ.get("HERMES_VERSION") or "")


def _runtime_checks() -> list[Check]:
    version = ".".join(str(part) for part in sys.version_info[:3])
    python_ok = tuple(sys.version_info[:2]) >= MIN_PYTHON
    checks = [
        Check(
            id="runtime:python",
            category="Runtime & Plugin",
            name="Python",
            status=OK if python_ok else FAIL,
            message=(
                f"Python {version} at {sys.executable}"
                if python_ok
                else f"Python {version} is below 3.10"
            ),
            details={
                "version": version,
                "executable": sys.executable,
                "active_python": sys.executable,
                "minimum": ".".join(str(part) for part in MIN_PYTHON),
            },
        )
    ]
    module_dir = Path(__file__).resolve().parent
    plugin_root = _plugin_root()
    plugin_version = _plugin_file_version(plugin_root / "plugin.yaml")
    pyproject_version = _plugin_file_version(plugin_root / "pyproject.toml")
    aligned = plugin_version == EXPECTED_PLUGIN_VERSION
    if pyproject_version:
        aligned = aligned and pyproject_version == EXPECTED_PLUGIN_VERSION
    checks.append(
        Check(
            id="runtime:plugin-version",
            category="Runtime & Plugin",
            name="Plugin version",
            status=OK if aligned else FAIL,
            message=(
                f"local-memory {plugin_version or 'unknown'} "
                f"(expected {EXPECTED_PLUGIN_VERSION})"
            ),
            details={
                "plugin_yaml": plugin_version,
                "pyproject": pyproject_version,
                "expected": EXPECTED_PLUGIN_VERSION,
                "module_dir": str(module_dir),
            },
        )
    )
    checks.append(_release_metadata_check())
    hermes_version = _hermes_version()
    checks.append(
        Check(
            id="runtime:hermes",
            category="Runtime & Plugin",
            name="Hermes version",
            status=OK,
            message=(
                f"Hermes {hermes_version}"
                if hermes_version
                else "Hermes version unavailable in this standalone test context"
            ),
            details={
                "hermes_version": hermes_version,
                "requires_hermes": ">=0.21.6",
            },
        )
    )
    return checks


def _config_check(home: Path) -> Check:
    path = home / "local_memory.json"
    if not path.exists():
        return Check(
            id="runtime:config",
            category="Runtime & Plugin",
            name="local_memory.json",
            status=OK,
            message="No local_memory.json; defaults are in use",
            details={"path": str(path), "exists": False},
        )
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError("top-level JSON value must be an object")
    except (OSError, ValueError) as exc:
        return Check(
            id="runtime:config",
            category="Runtime & Plugin",
            name="local_memory.json",
            status=FAIL,
            message=f"Cannot read config: {exc}",
            details={"path": str(path), "exists": True},
        )
    return Check(
        id="runtime:config",
        category="Runtime & Plugin",
        name="local_memory.json",
        status=OK,
        message="Configuration is readable",
        details={"path": str(path), "exists": True},
    )


def _as_bool(value: Any, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if not text:
        return default
    return text not in {"0", "false", "no", "off", "disabled"}


def _llm_feature_check(config: dict[str, Any]) -> Check:
    session_summary = _as_bool(config.get("session_summary_llm"), True)
    extraction = _as_bool(config.get("llm_extraction"), False)
    representation = _as_bool(config.get("representation_llm_enabled"), False)
    active = [
        name
        for name, enabled in (
            ("session_summary_llm", session_summary),
            ("llm_extraction", extraction),
            ("representation_llm_enabled", representation),
        )
        if enabled
    ]
    if active:
        message = (
            "Optional LLM features active: "
            + ", ".join(active)
            + "; redacted/capped context may be sent to the configured "
            "Hermes model provider."
        )
    else:
        message = "Optional LLM features are disabled."
    return Check(
        id="runtime:llm-features",
        category="Runtime & Plugin",
        name="Optional LLM features",
        status=OK,
        message=message,
        details={
            "session_summary_llm": session_summary,
            "llm_extraction": extraction,
            "representation_llm_enabled": representation,
            "active_features": active,
            "informational": True,
        },
    )


def _retention_check(db_path: Path, config: dict[str, Any]) -> Check:
    try:
        days = max(0, int(float(config.get("event_retention_days", 0) or 0)))
    except (TypeError, ValueError):
        days = 0
    try:
        max_events = max(0, int(float(config.get("max_events", 0) or 0)))
    except (TypeError, ValueError):
        max_events = 0
    event_count: int | None = None
    if db_path.is_file():
        try:
            connection = sqlite3.connect(
                sqlite_readonly_uri(db_path), uri=True, timeout=2.0
            )
            try:
                row = connection.execute("SELECT COUNT(*) FROM events").fetchone()
                event_count = int(row[0]) if row else 0
            finally:
                connection.close()
        except (sqlite3.Error, OSError, TypeError, ValueError):
            event_count = None
    unbounded = days <= 0 and max_events <= 0
    if unbounded:
        message = (
            "Event retention is unbounded (event_retention_days=0, "
            "max_events=0); consider event_retention_days=90 and "
            "max_events=50000. 0 means unlimited."
        )
    else:
        parts = []
        if days > 0:
            parts.append(f"event_retention_days={days}")
        if max_events > 0:
            parts.append(f"max_events={max_events}")
        message = "Event retention is bounded: " + ", ".join(parts)
    return Check(
        id="database:event-retention",
        category="Database Health & Permissions",
        name="Event retention",
        status=OK,
        message=message,
        details={
            "event_retention_days": days,
            "max_events": max_events,
            "events": event_count,
            "unbounded": unbounded,
            "recommended": {
                "event_retention_days": 90,
                "max_events": 50000,
            },
            "informational": True,
        },
    )


def _format_bytes(count: int | float) -> str:
    value = max(0.0, float(count or 0))
    units = ("B", "KB", "MB", "GB", "TB")
    for unit in units:
        if value < 1024.0 or unit == units[-1]:
            return f"{value:.1f} {unit}" if unit != "B" else f"{int(value)} B"
        value /= 1024.0
    return f"{int(value)} B"


def _events_retention_check(db_path: Path, config: dict[str, Any]) -> Check:
    """Report event archive size and sessions that have no summary yet."""

    try:
        days = max(0, int(float(config.get("event_retention_days", 0) or 0)))
    except (TypeError, ValueError):
        days = 0
    try:
        max_events = max(0, int(float(config.get("max_events", 0) or 0)))
    except (TypeError, ValueError):
        max_events = 0
    events = 0
    sessions = 0
    sessions_without_summary = 0
    archive_bytes = 0
    database_bytes = db_path.stat().st_size if db_path.is_file() else 0
    oldest_event_at = ""
    newest_event_at = ""
    error = ""
    if db_path.is_file():
        try:
            uri = sqlite_readonly_uri(db_path)
            connection = sqlite3.connect(uri, uri=True, timeout=2.0)
            try:
                connection.execute("PRAGMA query_only=ON")
                has_events = connection.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name='events'"
                ).fetchone()
                if has_events:
                    row = connection.execute(
                        "SELECT COUNT(*), COUNT(DISTINCT session_id), "
                        "COALESCE(SUM(LENGTH(CAST(content AS BLOB))), 0), "
                        "MIN(created_at), MAX(created_at) FROM events"
                    ).fetchone()
                    if row:
                        events = int(row[0] or 0)
                        sessions = int(row[1] or 0)
                        archive_bytes = int(row[2] or 0)
                        oldest_event_at = str(row[3] or "")
                        newest_event_at = str(row[4] or "")
                    has_summaries = connection.execute(
                        "SELECT 1 FROM sqlite_master "
                        "WHERE type='table' AND name='session_summaries'"
                    ).fetchone()
                    if has_summaries and sessions:
                        row = connection.execute(
                            "SELECT COUNT(DISTINCT e.session_id) FROM events e "
                            "LEFT JOIN session_summaries s "
                            "ON s.session_id=e.session_id AND s.deleted_at IS NULL "
                            "WHERE s.session_id IS NULL"
                        ).fetchone()
                        sessions_without_summary = int(row[0] or 0) if row else 0
                    elif sessions:
                        sessions_without_summary = sessions
            finally:
                connection.close()
        except (sqlite3.Error, OSError, TypeError, ValueError) as exc:
            error = str(exc)
    if error:
        message = f"Could not inspect the event archive: {error}"
    elif not events:
        message = "Event archive is empty; no sessions are missing summaries."
    else:
        event_word = "event" if events == 1 else "events"
        session_word = "session" if sessions == 1 else "sessions"
        message = (
            f"{events} {event_word} across {sessions} {session_word}; "
            f"{sessions_without_summary} sessions without a summary; "
            f"event content {_format_bytes(archive_bytes)} "
            f"(database {_format_bytes(database_bytes)})."
        )
    return Check(
        id="events:retention",
        category="Database Health & Permissions",
        name="Event archive & summaries",
        status=WARN if error else OK,
        message=message,
        details={
            "events": events,
            "sessions": sessions,
            "sessions_without_summary": sessions_without_summary,
            "archive_bytes": archive_bytes,
            "archive_size": _format_bytes(archive_bytes),
            "database_bytes": database_bytes,
            "database_size": _format_bytes(database_bytes),
            "oldest_event_at": oldest_event_at,
            "newest_event_at": newest_event_at,
            "event_retention_days": days,
            "max_events": max_events,
            "read_only": True,
            "informational": True,
            **({"error": error} if error else {}),
        },
    )


def _dependency_checks() -> list[Check]:
    return [
        _check_package("rich", minimum=MIN_RICH, label="Rich"),
        _check_package("textual", minimum=MIN_TEXTUAL, label="Textual"),
    ]


def _hf_cache_dir(config: dict[str, Any], cache_dir: str | Path | None) -> Path:
    if cache_dir is not None:
        return Path(cache_dir).expanduser()
    configured = str(
        config.get("embedding_cache_dir")
        or config.get("huggingface_cache_dir")
        or ""
    ).strip()
    if configured:
        return Path(os.path.expandvars(configured)).expanduser()
    if os.environ.get("HUGGINGFACE_HUB_CACHE"):
        return Path(os.environ["HUGGINGFACE_HUB_CACHE"]).expanduser()
    if os.environ.get("HF_HOME"):
        return Path(os.environ["HF_HOME"]).expanduser() / "hub"
    if os.environ.get("TRANSFORMERS_CACHE"):
        return Path(os.environ["TRANSFORMERS_CACHE"]).expanduser()
    return Path.home() / ".cache" / "huggingface" / "hub"


def _model_cache_exists(cache_dir: Path, model: str) -> tuple[bool, Path]:
    model_path = Path(model).expanduser()
    if model_path.is_dir():
        return True, model_path
    model_dir = cache_dir / f"models--{model.replace('/', '--')}"
    try:
        if not model_dir.is_dir():
            return False, model_dir
        snapshots = model_dir / "snapshots"
        if snapshots.is_dir() and any(snapshots.iterdir()):
            return True, model_dir
        return any(model_dir.iterdir()), model_dir
    except OSError:
        return False, model_dir


def _model_cache_health(
    cache_dir: Path, model: str
) -> dict[str, Any]:
    """Inspect cache presence plus weight completeness.

    A directory alone is not enough: interrupted Hugging Face downloads leave
    ``.incomplete`` blobs and missing/broken snapshot symlinks.
    """

    exists, model_dir = _model_cache_exists(cache_dir, model)
    health: dict[str, Any] = {
        "exists": exists,
        "model_dir": str(model_dir),
        "weights_complete": False,
        "missing_weights": True,
        "incomplete_files": [],
        "weight_files": [],
    }
    if not exists:
        return health
    weight_paths: list[Path] = []
    incomplete: list[str] = []
    try:
        for path in model_dir.rglob("*"):
            name = path.name
            if name.endswith(".incomplete"):
                incomplete.append(str(path))
            elif name.endswith((".safetensors", ".bin")):
                weight_paths.append(path)
    except OSError:
        pass
    valid_weights: list[str] = []
    for path in weight_paths:
        try:
            if path.is_file() and path.stat().st_size > 0:
                valid_weights.append(str(path))
        except OSError:
            continue
    health["incomplete_files"] = sorted(incomplete)
    health["weight_files"] = sorted(valid_weights)
    health["missing_weights"] = not bool(valid_weights)
    health["weights_complete"] = bool(valid_weights) and not incomplete
    return health


def _reachability(url: str, *, timeout: float = 1.0) -> tuple[bool, str]:
    parsed = urlparse(url)
    if not parsed.scheme or not parsed.hostname:
        return False, "invalid URL"
    path = parsed.path or "/"
    if parsed.query:
        path = f"{path}?{parsed.query}"
    connection_cls = (
        http.client.HTTPSConnection
        if parsed.scheme == "https"
        else http.client.HTTPConnection
    )
    try:
        connection = connection_cls(
            parsed.hostname,
            parsed.port,
            timeout=max(0.2, min(float(timeout), 3.0)),
        )
        try:
            connection.request("HEAD", path)
            response = connection.getresponse()
            return True, f"HTTP {response.status}"
        finally:
            connection.close()
    except Exception as exc:
        return False, str(exc)[:160]


def _embedding_index_state(
    db_path: str | Path | None,
    model: str,
) -> dict[str, Any]:
    if db_path is None:
        return {}
    path = Path(db_path).expanduser()
    if not path.is_file():
        return {}
    try:
        connection = sqlite3.connect(sqlite_readonly_uri(path), uri=True, timeout=2.0)
        connection.row_factory = sqlite3.Row
        try:
            try:
                from .embeddings import (
                    chunk_embedding_coverage,
                    embedding_index_coverage,
                )
            except ImportError:
                from core.embeddings import (
                    chunk_embedding_coverage,
                    embedding_index_coverage,
                )

            meta: dict[str, str] = {}
            for row in connection.execute("SELECT key, value FROM meta").fetchall():
                meta[str(row["key"])] = str(row["value"])
            stored = 0
            row = connection.execute(
                "SELECT dim FROM embeddings WHERE model = ? LIMIT 1", (model,)
            ).fetchone()
            if row is not None:
                stored = int(row["dim"] or 0)
            coverage = embedding_index_coverage(connection, model)
            return {
                "chunk_coverage": chunk_embedding_coverage(connection, model),
                "stored_dimensions": stored,
                "meta_provider": meta.get("embedding_index_provider", ""),
                "meta_model": meta.get("embedding_index_model", ""),
                "meta_dimensions": int(meta.get("embedding_index_dimensions", "0") or 0),
                "updated_at": meta.get("embedding_index_updated_at", ""),
                "coverage": coverage,
            }
        finally:
            connection.close()
    except (OSError, sqlite3.Error, ValueError):
        return {}


_EMBEDDING_FALLBACK_REASONS = {
    "fts_only": "fts_only",
    "ready": "",
    "missing_api_key": "missing_api_key",
    "missing_dependencies": "missing_dependencies",
    "dimension_mismatch": "dimension_mismatch",
    "endpoint_error": "fts_fallback_error",
}


def embedding_fallback_reason(status: str) -> str:
    """Map an embedding status to the recall fallback reason shown in CLI."""

    return _EMBEDDING_FALLBACK_REASONS.get(
        str(status or ""), "fts_fallback_error"
    )


def _embedding_status(
    config: dict[str, Any],
    *,
    db_path: str | Path | None = None,
    network_error: bool = False,
) -> tuple[str, dict[str, Any]]:
    provider = str(config.get("embedding_provider") or "none").strip().lower()
    enabled = bool(config.get("semantic_recall", False)) and provider not in {
        "",
        "none",
        "off",
        "disabled",
    }
    model = str(config.get("embedding_model") or "")
    details: dict[str, Any] = {
        "provider": provider or "none",
        "preset": str(config.get("embedding_preset") or ""),
        "model": model,
        "enabled": enabled,
    }
    if not enabled:
        return "fts_only", details
    state = _embedding_index_state(db_path, model)
    details.update(state)
    meta_model = str(state.get("meta_model") or "")
    meta_provider = str(state.get("meta_provider") or "")
    details["model_changed"] = bool(meta_model and meta_model != model)
    details["provider_changed"] = bool(
        meta_provider and meta_provider != provider
    )
    configured = int(config.get("embedding_dimensions") or 0)
    stored = int(state.get("stored_dimensions") or 0)
    meta_dim = int(state.get("meta_dimensions") or 0)
    if configured > 0 and (
        (stored > 0 and stored != configured)
        or (meta_dim > 0 and meta_dim != configured)
    ):
        details["configured_dimensions"] = configured
        return "dimension_mismatch", details
    if provider in {"hash", "local-hash"}:
        return "ready", details
    if provider in {"huggingface", "local_hf", "local-hf", "qwen", "qwen3"}:
        modules = {
            "torch": "torch",
            "transformers": "transformers",
            "sentence_transformers": "sentence-transformers",
            "numpy": "numpy",
        }
        missing = [
            label
            for module, label in modules.items()
            if importlib.util.find_spec(module) is None
        ]
        details["missing_packages"] = missing
        details["optional_extra"] = OPTIONAL_LOCAL_EMBEDDINGS_EXTRA
        if missing:
            return "missing_dependencies", details
        cache = _hf_cache_dir(config, None)
        health = _model_cache_health(cache, model)
        details.update(
            {
                "model_cache": health["model_dir"],
                "model_cache_exists": health["exists"],
                "model_weights_complete": health["weights_complete"],
                "model_missing_weights": health["missing_weights"],
                "model_incomplete_files": len(health["incomplete_files"]),
            }
        )
        local_only = _coerce_bool(
            str(config.get("embedding_local_files_only", True)), False
        )
        if not health["weights_complete"] and local_only:
            return "incomplete_model_cache", details
        return "ready", details

    key_env = str(config.get("embedding_api_key_env") or "").strip()
    try:
        from .embeddings import embedding_requires_key
    except ImportError:
        from core.embeddings import embedding_requires_key
    requires_key = embedding_requires_key(config)
    key = resolve_secret_value(key_env, str(config.get("hermes_home") or ""))
    # Do not expose the environment-variable name: CodeQL treats credential
    # config identifiers as sensitive data and flags them in JSON/log output.
    details["requires_key"] = requires_key
    details["api_key_present"] = bool(key)
    if requires_key and not key:
        return "missing_api_key", details
    if network_error:
        return "endpoint_error", details
    return "ready", details


def _embedding_coverage_check(
    status: str, details: dict[str, Any]
) -> Check:
    """Report model-aware vector coverage as a warning, never a hard failure."""

    coverage = details.get("coverage")
    coverage_status = (
        str(coverage.get("coverage_status") or "")
        if isinstance(coverage, dict)
        else ""
    )
    if status == "fts_only" or coverage_status == "semantic_off":
        mode_message = (
            "Semantic recall is off (FTS5-only mode); embedding coverage is "
            "0.0% and is not evaluated"
            if status == "fts_only"
            else "Embedding model is not configured (semantic off); embedding "
            "coverage is 0.0% and is not evaluated"
        )
        return Check(
            id="embedding:coverage",
            category="Embedding Provider",
            name="Embedding coverage",
            status=OK,
            message=mode_message,
            details={
                "embedding_status": status,
                "coverage_status": "semantic_off",
                "coverage": coverage,
            },
            repairable=False,
        )
    if not isinstance(coverage, dict) or not coverage.get("available"):
        return Check(
            id="embedding:coverage",
            category="Embedding Provider",
            name="Embedding coverage",
            status=OK,
            message="Embedding index is not initialized yet",
            details={"embedding_status": status},
            repairable=False,
        )
    if status in {
        "missing_dependencies",
        "incomplete_model_cache",
        "missing_api_key",
        "dimension_mismatch",
    }:
        return Check(
            id="embedding:coverage",
            category="Embedding Provider",
            name="Embedding coverage",
            status=OK,
            message="Coverage check skipped until the embedding provider is ready",
            details={"embedding_status": status, "coverage": coverage},
            repairable=False,
        )

    eligible = int(coverage.get("eligible_total") or 0)
    embedded = int(coverage.get("embedded_total") or 0)
    percent = float(coverage.get("coverage") or 0.0) * 100
    fact_percent = float(coverage.get("fact_coverage") or 0.0) * 100
    summary_percent = float(coverage.get("summary_coverage") or 0.0) * 100
    stale_vectors = int(coverage.get("stale_vectors") or 0)
    model_changed = bool(details.get("model_changed"))
    previous_model = str(details.get("meta_model") or "")
    active_model = str(coverage.get("model") or "")
    base = {
        "embedding_status": status,
        "coverage": coverage,
        "threshold": 0.95,
        "model_changed": model_changed,
        "previous_model": previous_model,
    }
    if eligible <= 0:
        return Check(
            id="embedding:coverage",
            category="Embedding Provider",
            name="Embedding coverage",
            status=OK,
            message="No active facts or summaries require vectors yet",
            details=base,
            repairable=False,
        )
    if percent < 95.0:
        message = (
            f"Embedding coverage is {percent:.1f}% for {active_model or 'the active model'} "
            f"(facts {fact_percent:.1f}%, summaries {summary_percent:.1f}%)"
        )
        if model_changed and previous_model:
            message += f"; previous model {previous_model} still has {stale_vectors} vectors"
        elif stale_vectors:
            message += f"; {stale_vectors} vectors for other models also remain"
        message += (
            "; run `hermes local-memory reindex --force` or a backfill, "
            "then prune stale vectors after full coverage"
        )
        return Check(
            id="embedding:coverage",
            category="Embedding Provider",
            name="Embedding coverage",
            status=WARN,
            message=message,
            details=base,
            repairable=False,
        )
    if model_changed or stale_vectors:
        message = (
            f"Coverage is {percent:.1f}% for {active_model or 'the active model'}, "
            f"but {stale_vectors} vectors for other models remain; "
            "run `hermes local-memory compact --prune-stale-embeddings`"
        )
        return Check(
            id="embedding:coverage",
            category="Embedding Provider",
            name="Embedding coverage",
            status=WARN,
            message=message,
            details=base,
            repairable=False,
        )
    if embedded < eligible:
        return Check(
            id="embedding:coverage",
            category="Embedding Provider",
            name="Embedding coverage",
            status=OK,
            message=(
                f"Coverage is {percent:.1f}% ({embedded}/{eligible}); "
                "the 95% threshold is met, but full coverage is required "
                "before stale-vector pruning"
            ),
            details=base,
            repairable=False,
        )
    return Check(
        id="embedding:coverage",
        category="Embedding Provider",
        name="Embedding coverage",
        status=OK,
        message=(
            f"Embedding coverage is complete for {active_model or 'the active model'} "
            f"({embedded}/{eligible})"
        ),
        details=base,
        repairable=False,
    )


def _embedding_checks(
    config: dict[str, Any],
    *,
    cache_dir: str | Path | None = None,
    check_network: bool = True,
    db_path: str | Path | None = None,
) -> list[Check]:
    checks = _embedding_detail_checks(
        config, cache_dir=cache_dir, check_network=check_network
    )
    reachability = next(
        (check for check in checks if check.id == "embedding:reachability"),
        None,
    )
    status, details = _embedding_status(
        config,
        db_path=db_path,
        network_error=bool(reachability and reachability.status == WARN),
    )
    # A reachability probe is a warning, not a hard failure: offline laptops
    # still keep FTS5 recall.  The status is downgraded only for a real
    # provider/credential/dimension problem.
    mapped = {
        "fts_only": (OK, "FTS5/BM25 only; no embedding download required"),
        "ready": (OK, "Embedding provider is configured and ready"),
        "missing_dependencies": (
            FAIL,
            "Local Hugging Face dependencies are missing; install the "
            f"optional '{OPTIONAL_LOCAL_EMBEDDINGS_EXTRA}' extra",
        ),
        "incomplete_model_cache": (
            FAIL,
            "Local model cache is incomplete; finish the Hugging Face download",
        ),
        "missing_api_key": (FAIL, "Embedding API key is not set"),
        "dimension_mismatch": (
            FAIL,
            "Stored vectors do not match the configured dimensions; run "
            "`hermes local-memory reindex --force` to re-embed (facts, "
            "history, and links are preserved)",
        ),
        "endpoint_error": (WARN, "Embedding endpoint is unreachable"),
    }
    severity, message = mapped.get(status, (WARN, f"Unknown embedding status: {status}"))
    if status == "missing_dependencies":
        missing = [str(item) for item in details.get("missing_packages") or []]
        if missing:
            message = (
                "Local Hugging Face embeddings need the optional "
                f"'{OPTIONAL_LOCAL_EMBEDDINGS_EXTRA}' extra; missing: "
                + ", ".join(missing)
                + ". Doctor never installs packages."
            )
    return [Check(
        id="embedding:status",
        category="Embedding Provider",
        name="Embedding readiness",
        status=severity,
        message=message,
        details={"embedding_status": status, **details},
        repairable=False,
    ), _embedding_coverage_check(status, details), *checks]


_LOCAL_HF_PROVIDERS = frozenset(
    {"huggingface", "local_hf", "local-hf", "qwen", "qwen3"}
)

_BYOK_PROVIDERS = frozenset(
    {
        "openai",
        "openai-compatible",
        "openai_compatible",
        "ollama",
        "lmstudio",
        "vllm",
        "byteplus",
        "modelark",
        "ark",
        "byteplus-multimodal",
    }
)

_LOCAL_HF_PACKAGES: tuple[tuple[str, str], ...] = (
    ("torch", "PyTorch"),
    ("transformers", "Transformers"),
    ("sentence_transformers", "Sentence Transformers"),
    ("numpy", "NumPy"),
)


def _active_embedding_backend(config: dict[str, Any]) -> str:
    """Return ``fts5`` / ``hash`` / ``local_hf`` / ``remote`` / ``unknown``.

    Only ``local_hf`` requires the optional PyTorch/Transformers stack; every
    other backend must treat those packages as optional so a zero-download or
    BYOK install never shows a failing doctor check.
    """

    provider = str(config.get("embedding_provider") or "none").strip().lower()
    enabled = bool(config.get("semantic_recall", False)) and provider not in {
        "",
        "none",
        "off",
        "disabled",
    }
    if not enabled:
        return "fts5"
    if provider in {"hash", "local-hash"}:
        return "hash"
    if provider in _LOCAL_HF_PROVIDERS:
        return "local_hf"
    if provider in _BYOK_PROVIDERS:
        return "remote"
    return "unknown"


def _import_embedding_backend_module(name: str) -> Any:
    """Import one local embedding backend module; kept patchable for tests."""

    return importlib.import_module(name)


def _embedding_backend_check(
    config: dict[str, Any],
    *,
    cache_dir: str | Path | None = None,
) -> Check:
    """Verify the local embedding backend can actually import when needed."""

    provider = str(config.get("embedding_provider") or "none").strip().lower()
    backend = _active_embedding_backend(config)
    model = str(config.get("embedding_model") or "text-embedding-3-small")
    cache = _hf_cache_dir(config, cache_dir)
    cache_exists, model_dir = _model_cache_exists(cache, model)
    required = backend == "local_hf" or cache_exists
    details: dict[str, Any] = {
        "provider": provider or "none",
        "backend": backend,
        "cache_dir": str(cache),
        "model_dir": str(model_dir),
        "cache_exists": cache_exists,
        "required": required,
        "imports": {},
        "optional_extra": OPTIONAL_LOCAL_EMBEDDINGS_EXTRA,
    }
    if not required:
        return Check(
            id="runtime:embedding-backend",
            category="Runtime & Plugin",
            name="Embedding backend",
            status=OK,
            message=(
                f"{backend} backend does not require torch or "
                "sentence-transformers"
            ),
            details=details,
        )

    errors: dict[str, str] = {}
    imports: dict[str, str] = {}
    for module in ("torch", "transformers", "sentence_transformers"):
        try:
            _import_embedding_backend_module(module)
            imports[module] = "ok"
        except Exception as exc:
            imports[module] = "failed"
            errors[module] = f"{type(exc).__name__}: {exc}"[:300]
    details["imports"] = imports
    details["errors"] = errors
    details["hint"] = (
        "Local Hugging Face embeddings need the optional "
        f"'{OPTIONAL_LOCAL_EMBEDDINGS_EXTRA}' extra (torch, transformers, "
        "sentence-transformers) installed in the Python environment Hermes "
        "uses, then restart Hermes. If local HF embeddings are not wanted, "
        "switch to FTS5 or a BYOK/Ollama preset with "
        "'hermes local-memory setup --embedding=... --yes'. Doctor never "
        "installs packages."
    )
    if errors:
        return Check(
            id="runtime:embedding-backend",
            category="Runtime & Plugin",
            name="Embedding backend",
            status=DEGRADED,
            message=(
                "degraded: local embedding backend cannot import "
                + ", ".join(sorted(errors))
            ),
            details=details,
        )
    return Check(
        id="runtime:embedding-backend",
        category="Runtime & Plugin",
        name="Embedding backend",
        status=OK,
        message="local embedding backend imports successfully",
        details=details,
    )


def _optional_local_dependency_check(
    config: dict[str, Any],
) -> Check | None:
    """Report absent local-HF packages as optional unless local HF is active."""

    backend = _active_embedding_backend(config)
    if backend == "local_hf":
        # The active backend genuinely needs them; _embedding_detail_checks
        # reports the required per-package checks instead.
        return None
    missing = [
        label
        for module, label in _LOCAL_HF_PACKAGES
        if importlib.util.find_spec(module) is None
    ]
    suffix = (
        f" (missing: {', '.join(missing)})"
        if missing
        else "; local HF stack installed"
    )
    return Check(
        id="embedding:local-deps",
        category="Embedding Provider",
        name="Local HF dependencies (optional)",
        status=OK,
        message=(
            f"optional for the active {backend} backend; local HF uses the "
            f"'{OPTIONAL_LOCAL_EMBEDDINGS_EXTRA}' extra and base NumPy"
            f"{suffix}"
        ),
        details={
            "active_backend": backend,
            "optional": True,
            "optional_extra": OPTIONAL_LOCAL_EMBEDDINGS_EXTRA,
            "missing_packages": missing,
            "required_by_active_backend": False,
        },
        repairable=False,
    )


def _embedding_detail_checks(
    config: dict[str, Any],
    *,
    cache_dir: str | Path | None = None,
    check_network: bool = True,
) -> list[Check]:
    provider = str(config.get("embedding_provider") or "none").strip().lower()
    enabled = bool(config.get("semantic_recall", False)) and provider not in {
        "",
        "none",
        "off",
        "disabled",
    }
    if not enabled:
        checks = [
            Check(
                id="embedding:mode",
                category="Embedding Provider",
                name="Embeddings",
                status=OK,
                message="FTS5/BM25 lexical mode",
                details={"provider": provider or "none", "enabled": False},
            )
        ]
        optional = _optional_local_dependency_check(config)
        if optional is not None:
            checks.append(optional)
        return checks
    if provider in {"hash", "local-hash"}:
        checks = [
            Check(
                id="embedding:mode",
                category="Embedding Provider",
                name="Embeddings",
                status=OK,
                message="Deterministic hash embeddings",
                details={"provider": provider, "enabled": True},
            )
        ]
        optional = _optional_local_dependency_check(config)
        if optional is not None:
            checks.append(optional)
        return checks
    if provider in _LOCAL_HF_PROVIDERS:
        checks = [
            _check_package(
                "torch",
                pip_name="torch",
                label="PyTorch",
                category="Embedding Provider",
                optional_extra=OPTIONAL_LOCAL_EMBEDDINGS_EXTRA,
            ),
            _check_package(
                "transformers",
                pip_name="transformers",
                label="Transformers",
                minimum=MIN_TRANSFORMERS,
                category="Embedding Provider",
                optional_extra=OPTIONAL_LOCAL_EMBEDDINGS_EXTRA,
            ),
            _check_package(
                "sentence_transformers",
                pip_name="sentence-transformers",
                label="Sentence Transformers",
                minimum=MIN_SENTENCE_TRANSFORMERS,
                category="Embedding Provider",
                optional_extra=OPTIONAL_LOCAL_EMBEDDINGS_EXTRA,
            ),
            _check_package(
                "numpy",
                pip_name="numpy",
                label="NumPy",
                category="Embedding Provider",
            ),
        ]
        cache = _hf_cache_dir(config, cache_dir)
        model = str(config.get("embedding_model") or "text-embedding-3-small")
        health = _model_cache_health(cache, model)
        local_only = _coerce_bool(
            str(config.get("embedding_local_files_only", True)), False
        )
        complete = bool(health["weights_complete"])
        status = OK if complete else (FAIL if local_only else WARN)
        if not health["exists"]:
            message = f"{model} cache not found"
        elif health["missing_weights"]:
            message = f"{model} cache has no complete weight files"
        elif health["incomplete_files"]:
            message = (
                f"{model} cache has {len(health['incomplete_files'])} "
                "incomplete download file(s)"
            )
        else:
            message = f"{model} cache found"
        checks.append(
            Check(
                id="embedding:model-cache",
                category="Embedding Provider",
                name="Local model cache",
                status=status,
                message=message,
                details={
                    "model": model,
                    "cache_dir": str(cache),
                    "model_dir": health["model_dir"],
                    "local_files_only": local_only,
                    "model_cache_exists": health["exists"],
                    "model_weights_complete": complete,
                    "model_missing_weights": health["missing_weights"],
                    "model_incomplete_files": len(health["incomplete_files"]),
                    "model_weight_files": len(health["weight_files"]),
                },
                repairable=False,
            )
        )
        dtype = str(config.get("embedding_dtype") or "auto").strip().lower()
        device = str(config.get("embedding_device") or "mps").strip().lower()
        effective_dtype = (
            "float32" if dtype in {"", "auto", "default"} and device == "cpu"
            else dtype
        )
        dtype_ok = not (
            device == "cpu" and effective_dtype in {"float16", "fp16", "half"}
        )
        checks.append(
            Check(
                id="embedding:dtype",
                category="Embedding Provider",
                name="Local embedding dtype",
                status=OK if dtype_ok else FAIL,
                message=(
                    f"{effective_dtype or 'auto'} on {device}"
                    if dtype_ok
                    else "float16 is not supported for CPU inference; use "
                    "float32 or bfloat16"
                ),
                details={
                    "device": device,
                    "dtype": dtype or "auto",
                    "effective_dtype": effective_dtype or "auto",
                },
                repairable=False,
            )
        )
        return checks
    if provider in _BYOK_PROVIDERS:
        default_url = {
            "ollama": "http://localhost:11434",
            "lmstudio": "http://localhost:1234/v1",
            "vllm": "http://localhost:8000/v1",
        }.get(provider, "https://api.openai.com/v1")
        url = _safe_url(
            str(config.get("embedding_base_url") or default_url).rstrip("/")
        )
        key_env = str(
            config.get("embedding_api_key_env") or "OPENAI_API_KEY"
        ).strip()
        try:
            from .embeddings import embedding_requires_key
        except ImportError:
            from core.embeddings import embedding_requires_key
        requires_key = embedding_requires_key(config)
        has_key = bool(
            key_env
            and resolve_secret_value(
                key_env, str(config.get("hermes_home") or "")
            )
        )
        url_valid = url != "<invalid-url>"
        if not url_valid:
            config_status = FAIL
            config_message = "embedding_base_url is not a valid URL"
        elif has_key or not requires_key:
            config_status = OK
            config_message = f"{provider} endpoint {url}"
        else:
            config_status = FAIL
            config_message = (
                "the API-key environment variable is not set for " f"{provider}"
            )
        checks = [
            Check(
                id="embedding:config",
                category="Embedding Provider",
                name="Endpoint configuration",
                status=config_status,
                message=config_message,
                details={
                    "provider": provider,
                    "url": url,
                    "url_valid": url_valid,
                    "requires_key": requires_key,
                    "api_key_present": has_key,
                },
            )
        ]
        if check_network:
            reachable, detail = _reachability(url)
            checks.append(
                Check(
                    id="embedding:reachability",
                    category="Embedding Provider",
                    name="Endpoint reachability",
                    status=OK if reachable else WARN,
                    message=(
                        f"{url} reachable ({detail})"
                        if reachable
                        else f"{url} unreachable: {detail}"
                    ),
                    details={"url": url, "timeout_seconds": 1.0},
                )
            )
        optional = _optional_local_dependency_check(config)
        if optional is not None:
            checks.append(optional)
        return checks
    return [
        Check(
            id="embedding:config",
            category="Embedding Provider",
            name="Embedding provider",
            status=WARN,
            message=f"Unknown embedding provider: {provider}",
            details={"provider": provider},
        )
    ]


def _db_checks(
    db_path: Path, config: dict[str, Any], *, check_permissions: bool = True
) -> list[Check]:
    if not db_path.exists():
        return [
            Check(
                id="database:exists",
                category="Database Health & Permissions",
                name="Database",
                status=WARN,
                message="Database does not exist yet",
                details={"path": str(db_path)},
            )
        ]
    checks: list[Check] = []
    try:
        connection = sqlite3.connect(
            sqlite_readonly_uri(db_path), uri=True, timeout=2.0
        )
        try:
            connection.execute("PRAGMA query_only=ON")
            quick = connection.execute("PRAGMA quick_check").fetchone()
            quick_status = str(quick[0]) if quick else "unknown"
            version_row = connection.execute("PRAGMA user_version").fetchone()
            schema_version = int(version_row[0]) if version_row else 0
            meta_version = -1
            try:
                meta_row = connection.execute(
                    "SELECT value FROM meta WHERE key = 'schema_version'"
                ).fetchone()
                if meta_row is not None:
                    meta_version = int(meta_row[0])
            except (sqlite3.Error, TypeError, ValueError):
                meta_version = -1
            side_tables = {"fact_links", "fact_outcomes", "dream_runs"}
            try:
                existing_tables = {
                    str(row[0])
                    for row in connection.execute(
                        "SELECT name FROM sqlite_master WHERE type = 'table'"
                    ).fetchall()
                }
            except sqlite3.Error:
                existing_tables = set()
            missing_tables = sorted(side_tables - existing_tables)
            fk_violations: list[dict[str, Any]] = []
            orphan_chunks: list[dict[str, Any]] = []
            orphan_chunks_count = 0
            fk_error = ""
            if {"event_chunks", "events"}.issubset(existing_tables):
                try:
                    fk_violations = [
                        {
                            "table": str(row[0]),
                            "rowid": int(row[1]),
                            "parent": str(row[2]),
                            "fk_index": int(row[3]),
                        }
                        for row in connection.execute(
                            "PRAGMA foreign_key_check"
                        ).fetchall()
                    ]
                    orphan_chunks_count = int(
                        connection.execute(
                            "SELECT COUNT(*) FROM event_chunks c "
                            "WHERE NOT EXISTS (SELECT 1 FROM events e "
                            "WHERE e.id = c.event_id)"
                        ).fetchone()[0]
                    )
                    orphan_chunks = [
                        {
                            "id": int(row[0]),
                            "event_id": int(row[1]),
                            "session_id": str(row[2] or ""),
                        }
                        for row in connection.execute(
                            "SELECT c.id, c.event_id, c.session_id "
                            "FROM event_chunks c "
                            "WHERE NOT EXISTS (SELECT 1 FROM events e "
                            "WHERE e.id = c.event_id) "
                            "ORDER BY c.id LIMIT 100"
                        ).fetchall()
                    ]
                except sqlite3.Error as exc:
                    fk_error = str(exc)
            try:
                active_index = connection.execute(
                    "SELECT 1 FROM sqlite_master WHERE type = 'index' "
                    "AND name = 'idx_fact_links_active_unique'"
                ).fetchone()
            except sqlite3.Error:
                active_index = None
            orphan_links = 0
            orphan_outcomes = 0
            if not missing_tables:
                try:
                    orphan_links = int(
                        connection.execute(
                            "SELECT COUNT(*) FROM fact_links l "
                            "WHERE NOT EXISTS (SELECT 1 FROM facts s "
                            "WHERE s.id = l.source_fact_id) "
                            "OR NOT EXISTS (SELECT 1 FROM facts t "
                            "WHERE t.id = l.target_fact_id)"
                        ).fetchone()[0]
                    )
                    orphan_outcomes = int(
                        connection.execute(
                            "SELECT COUNT(*) FROM fact_outcomes o "
                            "WHERE NOT EXISTS (SELECT 1 FROM facts f "
                            "WHERE f.id = o.fact_id)"
                        ).fetchone()[0]
                    )
                except sqlite3.Error:
                    orphan_links = -1
                    orphan_outcomes = -1
            stale_after = float(config.get("job_stale_after_seconds", 900))
            now = datetime.now(timezone.utc)
            cutoff = (
                now - timedelta(seconds=max(1.0, stale_after))
            ).isoformat(timespec="seconds")
            try:
                stale_jobs = int(
                    connection.execute(
                        "SELECT COUNT(*) FROM jobs WHERE status = 'running' "
                        "AND ((lease_until IS NOT NULL AND lease_until < ?) "
                        "OR (lease_until IS NULL AND started_at IS NOT NULL "
                        "AND started_at < ?))",
                        (now.isoformat(timespec="seconds"), cutoff),
                    ).fetchone()[0]
                )
            except sqlite3.Error:
                stale_jobs = -1
        finally:
            connection.close()
    except sqlite3.Error as exc:
        return [
            Check(
                id="database:quick-check",
                category="Database Health & Permissions",
                name="SQLite quick_check",
                status=FAIL,
                message=f"Cannot open database: {exc}",
                details={"path": str(db_path)},
            )
        ]
    checks.append(
        Check(
            id="database:quick-check",
            category="Database Health & Permissions",
            name="SQLite quick_check",
            status=OK if quick_status == "ok" else FAIL,
            message=f"quick_check: {quick_status}",
            details={"path": str(db_path), "result": quick_status},
        )
    )
    schema_ok = schema_version == EXPECTED_SCHEMA_VERSION
    checks.append(
        Check(
            id="database:schema",
            category="Database Health & Permissions",
            name="Schema version",
            status=OK if schema_ok else FAIL,
            message=(
                f"schema v{schema_version}"
                if schema_ok
                else f"schema v{schema_version}, expected v{EXPECTED_SCHEMA_VERSION}"
            ),
            details={
                "version": schema_version,
                "expected": EXPECTED_SCHEMA_VERSION,
                "meta_version": meta_version,
            },
        )
    )
    meta_ok = meta_version == schema_version
    checks.append(
        Check(
            id="database:meta-schema",
            category="Database Health & Permissions",
            name="Meta schema version",
            status=OK if meta_ok else FAIL,
            message=(
                f"meta.schema_version={meta_version}"
                if meta_ok
                else f"meta.schema_version={meta_version}, "
                f"PRAGMA user_version={schema_version}"
            ),
            details={
                "version": meta_version,
                "user_version": schema_version,
            },
        )
    )
    missing_text = ", ".join(missing_tables) if missing_tables else "all present"
    checks.append(
        Check(
            id="database:side-tables",
            category="Database Health & Permissions",
            name="Schema v19 side tables",
            status=FAIL if missing_tables else OK,
            message=f"v19 side tables: {missing_text}",
            details={"missing": missing_tables},
        )
    )
    if schema_version >= 22:
        feedback_ok = "retrieval_feedback" in existing_tables
        checks.append(
            Check(
                id="database:feedback-table",
                category="Database Health & Permissions",
                name="Schema v22 feedback table",
                status=OK if feedback_ok else FAIL,
                message=(
                    "retrieval_feedback is present"
                    if feedback_ok
                    else "schema v22 retrieval_feedback table is missing"
                ),
                details={"table": "retrieval_feedback"},
            )
        )
    index_ok = active_index is not None
    checks.append(
        Check(
            id="database:active-link-index",
            category="Database Health & Permissions",
            name="Active link unique index",
            status=OK if index_ok else FAIL,
            message=(
                "idx_fact_links_active_unique is present"
                if index_ok
                else "idx_fact_links_active_unique is missing"
            ),
            details={"index": "idx_fact_links_active_unique"},
        )
    )
    if not missing_tables:
        orphans = max(0, orphan_links) + max(0, orphan_outcomes)
        checks.append(
            Check(
                id="database:orphans",
                category="Database Health & Permissions",
                name="Orphaned side rows",
                status=WARN if orphans else OK,
                message=(
                    f"{orphan_links} orphaned fact_links, "
                    f"{orphan_outcomes} orphaned fact_outcomes"
                ),
                details={
                    "db_path": str(db_path),
                    "fact_links": orphan_links,
                    "fact_outcomes": orphan_outcomes,
                },
                repairable=bool(orphans),
            )
        )
    if {"event_chunks", "events"}.issubset(existing_tables):
        orphan_total = orphan_chunks_count
        foreign_key_total = len(fk_violations)
        status = (
            FAIL
            if fk_error or orphan_total or foreign_key_total
            else OK
        )
        if fk_error:
            message = f"foreign_key_check failed: {fk_error}"
        elif orphan_total or foreign_key_total:
            message = (
                f"{foreign_key_total} foreign-key violation(s), "
                f"{orphan_total} orphan event_chunk(s)"
            )
        else:
            message = "foreign_key_check clean; no orphan event_chunks"
        details: dict[str, Any] = {
            "db_path": str(db_path),
            "foreign_key_violations": fk_violations,
            "orphan_chunks": orphan_chunks,
            "orphan_chunks_count": orphan_total,
            "foreign_key_violations_count": foreign_key_total,
            "error": fk_error,
            "fix_hint": (
                "Run 'hermes local-memory doctor --fix-orphans' to remove "
                "orphan event_chunks; read-only doctor never repairs them."
            ),
        }
        if fk_violations:
            details.update(fk_violations[0])
        elif orphan_chunks:
            details["table"] = "event_chunks"
            details["rowid"] = orphan_chunks[0]["id"]
            details["parent"] = "events"
            details["fk_index"] = 0
        checks.append(
            Check(
                id="database:foreign-keys",
                category="Database Health & Permissions",
                name="Foreign keys and orphan chunks",
                status=status,
                message=message,
                details=details,
                repairable=False,
            )
        )
    if stale_jobs >= 0:
        checks.append(
            Check(
                id="database:stale-jobs",
                category="Database Health & Permissions",
                name="Stale jobs",
                status=WARN if stale_jobs else OK,
                message=(
                    f"{stale_jobs} stale running job(s)"
                    if stale_jobs
                    else "No stale running jobs"
                ),
                details={"count": stale_jobs, "stale_after_seconds": stale_after},
            )
        )
    if check_permissions:
        paths = [db_path]
        for suffix in ("-wal", "-shm", "-journal"):
            sidecar = Path(f"{db_path}{suffix}")
            if sidecar.exists():
                paths.append(sidecar)
        open_paths = [
            path
            for path in paths
            if path.exists()
            and stat.S_IMODE(path.stat().st_mode) != 0o600
        ]
        checks.append(
            Check(
                id="database:permissions",
                category="Database Health & Permissions",
                name="Database permissions",
                status=WARN if open_paths else OK,
                message=(
                    "Permissions are not 0600"
                    if open_paths
                    else "Database files are 0600"
                ),
                details={
                    "paths": [str(path) for path in paths],
                    "chmod_paths": [str(path) for path in open_paths],
                },
                repairable=bool(open_paths),
            )
        )
    return checks


def _provenance_check(db_path: Path) -> Check:
    """Report dangling provenance references without repairing them.

    Counts come from :meth:`MemoryStore.dangling_provenance_preview` through a
    read-only store so doctor agrees with ``stats.health`` and never mutates
    the database.  Cleanup stays explicit via ``maintain --provenance``.
    """

    if not db_path.is_file():
        return Check(
            id="database:provenance",
            category="Database Health & Permissions",
            name="Dangling provenance",
            status=OK,
            message="No database yet",
            details={
                "db_path": str(db_path),
                "facts_source_events": 0,
                "observations_resolved_facts": 0,
                "observations_events": 0,
                "total": 0,
                "fix_hint": PROVENANCE_FIX_HINT,
                "read_only": True,
            },
        )
    try:
        from .store import ReadOnlyStore
    except ImportError:  # direct import from the plugin directory
        from core.store import ReadOnlyStore
    try:
        with ReadOnlyStore(db_path, timeout=2.0) as store:
            preview = store.dangling_provenance_preview()
    except (OSError, sqlite3.Error, TypeError, ValueError) as exc:
        return Check(
            id="database:provenance",
            category="Database Health & Permissions",
            name="Dangling provenance",
            status=WARN,
            message=f"Could not inspect dangling provenance: {exc}",
            details={
                "db_path": str(db_path),
                "error": str(exc),
                "fix_hint": PROVENANCE_FIX_HINT,
                "read_only": True,
            },
        )
    facts_source_events = int(preview.get("facts_source_events") or 0)
    observations_resolved_facts = int(
        preview.get("observations_resolved_facts") or 0
    )
    observations_events = int(preview.get("observations_events") or 0)
    total = facts_source_events + observations_resolved_facts + observations_events
    details: dict[str, Any] = {
        "db_path": str(db_path),
        "facts_source_events": facts_source_events,
        "observations_resolved_facts": observations_resolved_facts,
        "observations_events": observations_events,
        "total": total,
        "fix_hint": PROVENANCE_FIX_HINT,
        "read_only": True,
    }
    if total:
        return Check(
            id="database:provenance",
            category="Database Health & Permissions",
            name="Dangling provenance",
            status=WARN,
            message=(
                f"{facts_source_events} facts with missing source events, "
                f"{observations_resolved_facts} observations with missing "
                f"resolved facts, {observations_events} observations with "
                "missing events"
            ),
            details=details,
            repairable=True,
        )
    return Check(
        id="database:provenance",
        category="Database Health & Permissions",
        name="Dangling provenance",
        status=OK,
        message="No dangling provenance references",
        details=details,
    )


def _is_auto_backup(path: Path) -> bool:
    return path.name.startswith("local_memory-auto-") and path.suffix == ".db"


def _sqlite_backup_status(path: Path) -> tuple[bool, str]:
    """Return (valid, detail) from a read-only quick_check."""

    try:
        connection = sqlite3.connect(
            sqlite_readonly_uri(path), uri=True, timeout=2.0
        )
        try:
            connection.execute("PRAGMA query_only=ON")
            row = connection.execute("PRAGMA quick_check").fetchone()
        finally:
            connection.close()
    except sqlite3.Error as exc:
        return False, str(exc)
    detail = str(row[0]) if row else "unknown"
    return detail == "ok", detail


def _backup_checks(
    backup_dir: Path, *, verbose: bool = False
) -> list[Check]:
    del verbose
    if not backup_dir.exists():
        return [
            Check(
                id="backups:directory",
                category="Backups & Hardening",
                name="Backup directory",
                status=OK,
                message="No backup directory yet",
                details={"path": str(backup_dir)},
            )
        ]
    backups = sorted(backup_dir.glob("*.db"))
    if not backups:
        return [
            Check(
                id="backups:directory",
                category="Backups & Hardening",
                name="Backups",
                status=OK,
                message="No backup files present",
                details={"path": str(backup_dir)},
            )
        ]
    checks: list[Check] = []
    for backup in backups:
        auto = _is_auto_backup(backup)
        backup_class = "auto" if auto else "manual"
        checksum_path = checksum_path_for(backup)
        mode = stat.S_IMODE(backup.stat().st_mode)
        mode_ok = mode == 0o600
        if not checksum_path.exists():
            valid, quick = _sqlite_backup_status(backup)
            if not auto:
                checks.append(
                    Check(
                        id=f"backup:{backup.name}",
                        category="Backups & Hardening",
                        name=backup.name,
                        status=WARN,
                        message=(
                            "manual backup; checksum missing "
                            "(reported only, not auto-repaired)"
                        ),
                        details={
                            "path": str(backup),
                            "backup_class": backup_class,
                            "mode": oct(mode),
                            "checksum_path": str(checksum_path),
                            "checksum_status": "missing_checksum",
                            "sqlite_valid": valid,
                            "quick_check": quick,
                        },
                        repairable=False,
                    )
                )
                continue
            if not valid:
                checks.append(
                    Check(
                        id=f"backup:{backup.name}",
                        category="Backups & Hardening",
                        name=backup.name,
                        status=FAIL,
                        message=(
                            "invalid SQLite backup; checksum was not backfilled"
                        ),
                        details={
                            "path": str(backup),
                            "backup_class": backup_class,
                            "mode": oct(mode),
                            "checksum_path": str(checksum_path),
                            "checksum_status": "missing_checksum",
                            "sqlite_valid": False,
                            "quick_check": quick,
                        },
                        repairable=False,
                    )
                )
                continue
            checks.append(
                Check(
                    id=f"backup:{backup.name}",
                    category="Backups & Hardening",
                    name=backup.name,
                    status=WARN,
                    message="missing_checksum (legacy backup)",
                    details={
                        "path": str(backup),
                        "backup_class": backup_class,
                        "mode": oct(mode),
                        "checksum_path": str(checksum_path),
                        "checksum_status": "missing_checksum",
                        "sqlite_valid": True,
                        "quick_check": quick,
                        "missing_checksums": [str(backup)],
                        "chmod_paths": [] if mode_ok else [str(backup)],
                    },
                    repairable=True,
                )
            )
            continue
        checksum_mode = stat.S_IMODE(checksum_path.stat().st_mode)
        checksum_mode_ok = checksum_mode == 0o600
        verification = verify_checksum(backup)
        status = str(verification.get("status") or "")
        if status == "ok" and mode_ok and checksum_mode_ok:
            check_status = OK
            message = "Checksum verified"
        elif status == "ok":
            check_status = WARN
            message = "Checksum verified; permissions need repair"
        elif status == "mismatch":
            check_status = FAIL
            message = "checksum_mismatch (manual investigation required)"
        elif status == "invalid_checksum":
            check_status = FAIL
            message = "Invalid checksum sidecar"
        else:
            check_status = FAIL
            message = f"Checksum status: {status}"
        chmod_paths = []
        if auto:
            if not mode_ok:
                chmod_paths.append(str(backup))
            if not checksum_mode_ok:
                chmod_paths.append(str(checksum_path))
        if not auto and check_status == WARN:
            message = f"manual backup: {message} (not auto-repaired)"
        checks.append(
            Check(
                id=f"backup:{backup.name}",
                category="Backups & Hardening",
                name=backup.name,
                status=check_status,
                message=message,
                details={
                    "path": str(backup),
                    "backup_class": backup_class,
                    "mode": oct(mode),
                    "checksum_path": str(checksum_path),
                    "checksum_mode": oct(checksum_mode),
                    "checksum_status": (
                        "checksum_mismatch" if status == "mismatch" else status
                    ),
                    "sha256": verification.get("sha256", ""),
                    "expected": verification.get("expected", ""),
                    "chmod_paths": chmod_paths,
                },
                repairable=bool(chmod_paths),
            )
        )
    return checks


def _pipeline_check(db_path: Path) -> Check:
    if not db_path.is_file():
        return Check(
            id="pipeline:recent",
            category="Pipeline Runs",
            name="Recent stage runs",
            status=OK,
            message="No database yet",
            details={},
        )
    try:
        connection = sqlite3.connect(sqlite_readonly_uri(db_path), uri=True, timeout=2.0)
        connection.row_factory = sqlite3.Row
        try:
            tables = {
                str(row["name"])
                for row in connection.execute(
                    "SELECT name FROM sqlite_master WHERE type='table'"
                )
            }
            if "pipeline_runs" not in tables:
                return Check(
                    id="pipeline:recent",
                    category="Pipeline Runs",
                    name="Recent stage runs",
                    status=WARN,
                    message="pipeline_runs table is missing",
                    details={"db_path": str(db_path)},
                )
            rows = connection.execute(
                "SELECT kind, stage, status, reason, items_out, llm_calls, created_at "
                "FROM pipeline_runs ORDER BY id DESC LIMIT 10"
            ).fetchall()
            lessons = (
                int(
                    connection.execute(
                        "SELECT COUNT(*) FROM session_learnings WHERE status='candidate'"
                    ).fetchone()[0]
                )
                if "session_learnings" in tables
                else 0
            )
        finally:
            connection.close()
    except (OSError, sqlite3.Error):
        return Check(
            id="pipeline:recent",
            category="Pipeline Runs",
            name="Recent stage runs",
            status=WARN,
            message="pipeline_runs is not readable",
            details={"db_path": str(db_path)},
        )
    latest = [dict(row) for row in rows]
    return Check(
        id="pipeline:recent",
        category="Pipeline Runs",
        name="Recent stage runs",
        status=OK,
        message=(
            f"{len(latest)} recent run(s); {lessons} pending lesson candidate(s)"
            if latest
            else f"No stage runs yet; {lessons} pending lesson candidate(s)"
        ),
        details={"runs": latest, "pending_session_learnings": lessons},
    )


def collect_checks(
    home: str | Path,
    config: dict[str, Any],
    *,
    db_path: str | Path | None = None,
    backup_dir: str | Path | None = None,
    cache_dir: str | Path | None = None,
    verbose: bool = False,
    check_network: bool = True,
) -> DoctorReport:
    """Run all read-only checks and return a report."""

    try:
        from importlib import invalidate_caches

        invalidate_caches()
    except ImportError:
        pass
    home = Path(home).expanduser()
    raw_db = (
        str(db_path)
        if db_path is not None
        else str(config.get("db_path") or "local_memory.db")
    )
    database = Path(os.path.expandvars(raw_db)).expanduser()
    if not database.is_absolute():
        database = home / database
    backups = (
        Path(backup_dir).expanduser()
        if backup_dir is not None
        else resolve_backup_dir(home, config.get("backup_dir"))
    )
    checks: list[Check] = []
    checks.extend(_runtime_checks())
    checks.append(_config_check(home))
    checks.append(_llm_feature_check(config))
    checks.extend(_dependency_checks())
    embedding_config = dict(config)
    embedding_config.setdefault("hermes_home", str(home))
    checks.append(
        _embedding_backend_check(embedding_config, cache_dir=cache_dir)
    )
    checks.extend(
        _embedding_checks(
            embedding_config,
            cache_dir=cache_dir,
            check_network=check_network,
            db_path=database,
        )
    )
    checks.extend(_db_checks(database, config))
    checks.append(_provenance_check(database))
    checks.append(_retention_check(database, config))
    checks.append(_events_retention_check(database, config))
    checks.append(_pipeline_check(database))
    checks.extend(_backup_checks(backups, verbose=verbose))
    return DoctorReport(checks=checks)


def build_repair_plan(report: DoctorReport) -> list[dict[str, Any]]:
    """Return the exact safe repair actions implied by a report."""

    chmod_paths: list[str] = []
    missing_checksums: list[str] = []
    cleanup_db_path = ""
    cleanup_counts = {"fact_links": 0, "fact_outcomes": 0}
    for check in report.checks:
        if not check.repairable:
            continue
        if check.id == "database:orphans":
            cleanup_db_path = str(check.details.get("db_path") or "")
            cleanup_counts = {
                "fact_links": int(check.details.get("fact_links") or 0),
                "fact_outcomes": int(check.details.get("fact_outcomes") or 0),
            }
        for path in check.details.get("chmod_paths", []):
            if path not in chmod_paths:
                chmod_paths.append(str(path))
        for path in check.details.get("missing_checksums", []):
            if path not in missing_checksums:
                missing_checksums.append(str(path))
    plan: list[dict[str, Any]] = []
    for path in chmod_paths:
        plan.append({"action": "chmod", "path": path, "mode": "0600"})
    for path in missing_checksums:
        plan.append(
            {
                "action": "write_checksum",
                "path": path,
                "checksum_path": str(checksum_path_for(path)),
            }
        )
    if cleanup_db_path:
        plan.append(
            {
                "action": "cleanup_orphans",
                "db_path": cleanup_db_path,
                "fact_links": cleanup_counts["fact_links"],
                "fact_outcomes": cleanup_counts["fact_outcomes"],
            }
        )
    return plan


def _write_checksum_exclusive(path: str | Path) -> dict[str, Any]:
    target = Path(path)
    checksum_path = checksum_path_for(target)
    if checksum_path.exists():
        return {
            "action": "write_checksum",
            "status": "skipped",
            "path": str(target),
            "checksum_path": str(checksum_path),
            "reason": "checksum already exists",
        }
    valid, quick = _sqlite_backup_status(target)
    if not valid:
        return {
            "action": "write_checksum",
            "status": "failed",
            "path": str(target),
            "checksum_path": str(checksum_path),
            "reason": f"backup failed quick_check: {quick}",
        }
    digest = sha256_file(target)
    try:
        descriptor = os.open(
            checksum_path,
            os.O_WRONLY | os.O_CREAT | os.O_EXCL,
            0o600,
        )
    except FileExistsError:
        return {
            "action": "write_checksum",
            "status": "skipped",
            "path": str(target),
            "checksum_path": str(checksum_path),
            "reason": "checksum already exists",
        }
    with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
        handle.write(f"{digest}  {target.name}\n")
    chmod_private(checksum_path)
    return {
        "action": "write_checksum",
        "status": "ok",
        "path": str(target),
        "checksum_path": str(checksum_path),
        "sha256": digest,
    }


def _cleanup_orphans(db_path: str) -> dict[str, Any]:
    path = Path(db_path).expanduser()
    connection = sqlite3.connect(str(path), timeout=5.0)
    try:
        connection.execute("PRAGMA busy_timeout=5000")
        connection.execute("BEGIN IMMEDIATE")
        links = connection.execute(
            "DELETE FROM fact_links WHERE NOT EXISTS (SELECT 1 FROM facts s "
            "WHERE s.id = fact_links.source_fact_id) OR NOT EXISTS "
            "(SELECT 1 FROM facts t WHERE t.id = fact_links.target_fact_id)"
        ).rowcount
        outcomes = connection.execute(
            "DELETE FROM fact_outcomes WHERE NOT EXISTS (SELECT 1 FROM facts f "
            "WHERE f.id = fact_outcomes.fact_id)"
        ).rowcount
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()
    return {
        "action": "cleanup_orphans",
        "status": "ok",
        "db_path": str(path),
        "fact_links": int(links),
        "fact_outcomes": int(outcomes),
    }


def _orphan_chunk_count(db_path: str | Path) -> int:
    path = Path(db_path).expanduser()
    if not path.is_file():
        return 0
    try:
        connection = sqlite3.connect(
            sqlite_readonly_uri(path), uri=True, timeout=2.0
        )
        try:
            return int(
                connection.execute(
                    "SELECT COUNT(*) FROM event_chunks c "
                    "WHERE NOT EXISTS (SELECT 1 FROM events e "
                    "WHERE e.id = c.event_id)"
                ).fetchone()[0]
            )
        finally:
            connection.close()
    except sqlite3.Error:
        return 0


def fix_orphan_rows(
    db_path: str | Path, *, dry_run: bool = False
) -> list[dict[str, Any]]:
    """Explicit orphan repair for ``doctor --fix-orphans``.

    Never called from normal diagnostics.  Removes orphan ``event_chunks``
    through :meth:`SessionRecall.cleanup_orphan_chunks`, then removes orphan
    v18/v19 side rows and reports any remaining foreign-key violations.
    """

    path = Path(db_path).expanduser()
    if not path.is_file():
        return [
            {
                "action": "cleanup_orphan_chunks",
                "status": "skipped",
                "reason": "database not found",
                "db_path": str(path),
            }
        ]
    if dry_run:
        count = _orphan_chunk_count(path)
        return [
            {
                "action": "cleanup_orphan_chunks",
                "status": "planned",
                "dry_run": True,
                "orphan_chunks": count,
                "db_path": str(path),
            }
        ]

    from .sessions import SessionRecall

    recall = SessionRecall(path)
    try:
        chunk_result = recall.cleanup_orphan_chunks()
    finally:
        recall.close()
    results: list[dict[str, Any]] = [
        {
            "action": "cleanup_orphan_chunks",
            "status": "ok",
            **chunk_result,
            "db_path": str(path),
        }
    ]
    try:
        results.append(_cleanup_orphans(str(path)))
    except Exception as exc:
        results.append(
            {
                "action": "cleanup_orphans",
                "status": "skipped",
                "error": str(exc),
                "db_path": str(path),
            }
        )
    try:
        connection = sqlite3.connect(
            sqlite_readonly_uri(path), uri=True, timeout=2.0
        )
        try:
            violations = len(
                connection.execute("PRAGMA foreign_key_check").fetchall()
            )
        finally:
            connection.close()
        results.append(
            {
                "action": "verify_foreign_keys",
                "status": "ok" if violations == 0 else "failed",
                "violations": violations,
                "db_path": str(path),
            }
        )
    except sqlite3.Error as exc:
        results.append(
            {
                "action": "verify_foreign_keys",
                "status": "failed",
                "error": str(exc),
                "db_path": str(path),
            }
        )
    return results


def apply_repairs(plan: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Apply a repair plan; side-table orphans are the only memory-row repair.

    Package installation is intentionally absent: Hermes owns the plugin
    environment and installs declared base ``python_dependencies`` when a
    plugin is enabled.  Local HF packages are the optional
    ``local-embeddings`` extra and are never installed here.
    """

    results: list[dict[str, Any]] = []
    for item in plan:
        if item.get("action") == "chmod":
            path = Path(str(item.get("path") or ""))
            ok = chmod_private(path)
            results.append(
                {
                    "action": "chmod",
                    "status": "ok" if ok else "failed",
                    "path": str(path),
                    "mode": "0600",
                }
            )
    for item in plan:
        if item.get("action") == "write_checksum":
            results.append(_write_checksum_exclusive(str(item.get("path") or "")))
    for item in plan:
        if item.get("action") == "cleanup_orphans":
            try:
                results.append(_cleanup_orphans(str(item.get("db_path") or "")))
            except Exception as exc:
                results.append(
                    {
                        "action": "cleanup_orphans",
                        "status": "failed",
                        "error": str(exc),
                    }
                )
    return results


def next_steps(report: DoctorReport) -> list[str]:
    hints: list[str] = []
    if any(
        check.id == "backup:checksum_mismatch" or
        (check.details.get("checksum_status") == "checksum_mismatch")
        for check in report.checks
    ):
        hints.append(
            "Investigate checksum mismatches manually; doctor never overwrites "
            "an existing .sha256 file."
        )
    if any(
        check.id == "database:foreign-keys" and check.status == FAIL
        for check in report.checks
    ):
        hints.append(
            "Run 'hermes local-memory doctor --fix-orphans' to remove orphan "
            "event_chunks; normal doctor runs are read-only."
        )
    if any(
        check.id == "database:provenance"
        and check.status == WARN
        and int(check.details.get("total") or 0) > 0
        for check in report.checks
    ):
        hints.append(
            f"Run '{PROVENANCE_FIX_HINT}' to preview clearing dangling "
            "provenance references, then re-run with --yes to apply; doctor "
            "never repairs them."
        )
    missing_packages = [
        check
        for check in report.checks
        if check.id.startswith("package:") and check.status in {FAIL, WARN}
    ]
    optional_packages = [
        check for check in missing_packages if check.details.get("optional_extra")
    ]
    base_packages = [
        check for check in missing_packages if not check.details.get("optional_extra")
    ]
    if optional_packages:
        extras = sorted(
            {
                str(check.details.get("optional_extra") or "")
                for check in optional_packages
                if check.details.get("optional_extra")
            }
        )
        extra_text = ", ".join(f"'{extra}'" for extra in extras)
        hints.append(
            f"Local Hugging Face embeddings need the optional {extra_text} "
            "extra (torch, transformers, sentence-transformers) installed in "
            "the Python environment running Hermes, then a restart; doctor "
            "never installs packages. FTS5 and BYOK remain available without "
            "it."
        )
    if base_packages:
        hints.append(
            "Install missing Python packages through Hermes, not pip from "
            "doctor: re-enable the plugin so Hermes installs its declared "
            "python_dependencies (hermes plugins enable local-memory), then "
            "restart Hermes."
        )
    # Only advertise doctor --fix when it actually has a repair action; e.g.
    # dangling provenance is repairable via `maintain --provenance`, not --fix.
    if build_repair_plan(report):
        hints.append(
            "Run 'hermes local-memory doctor --fix' to fix permissions, "
            "backfill legacy checksums, and remove orphaned v18/v19 side rows."
        )
    return hints


__all__ = [
    "Check",
    "DEGRADED",
    "DoctorReport",
    "EXPECTED_PLUGIN_VERSION",
    "EXPECTED_SCHEMA_VERSION",
    "embedding_fallback_reason",
    "apply_repairs",
    "build_repair_plan",
    "collect_checks",
    "fix_orphan_rows",
    "next_steps",
]
