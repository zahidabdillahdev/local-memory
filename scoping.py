"""Deterministic global/project scope resolution for local-memory.

Project scopes are portable slugs such as ``git:local-memory`` or
``dir:scratchpad``.  They deliberately never contain absolute machine paths.
The empty scope remains the backward-compatible Global scope used by every
legacy unscoped row.
"""

from __future__ import annotations

import hashlib
import os
import re
import subprocess
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

GLOBAL_SCOPE = ""
GLOBAL_LABEL = "Global"

DEFAULT_GLOBAL_CATEGORIES = ("user_pref",)
DEFAULT_PROJECT_CATEGORIES = ("project", "decision", "tool", "outcome")

AGENT_PREFIX = "agent:"
TASK_PREFIX = "task:"
PROJECT_PREFIXES = ("git:", "dir:")

SCOPE_KIND_GLOBAL = "global"
SCOPE_KIND_PROJECT = "project"
SCOPE_KIND_AGENT = "agent"
SCOPE_KIND_TASK = "task"

_SCOPE_PREFIXES = (*PROJECT_PREFIXES, AGENT_PREFIX, TASK_PREFIX)
_SAFE_SLUG_RE = re.compile(r"[^A-Za-z0-9._-]+")


@dataclass(frozen=True)
class ScopeContext:
    """Resolved workspace context for one process/session."""

    scope_id: str | None
    root: Path | None = None
    source: str = "global"

    @property
    def is_global(self) -> bool:
        return not self.scope_id

    @property
    def label(self) -> str:
        return scope_label(self.scope_id)


def scope_kind(scope_id: str | None) -> str:
    """Classify a scope id into the typed taxonomy.

    ``global`` is the empty scope, ``agent:`` / ``task:`` are the isolated
    subagent / scheduled-run namespaces, and every other historical value
    (``git:``/``dir:``/plain slugs) stays project-class for compatibility.
    """

    value = str(scope_id or "").strip()
    if not value:
        return SCOPE_KIND_GLOBAL
    if value.startswith(AGENT_PREFIX) and len(value) > len(AGENT_PREFIX):
        return SCOPE_KIND_AGENT
    if value.startswith(TASK_PREFIX) and len(value) > len(TASK_PREFIX):
        return SCOPE_KIND_TASK
    return SCOPE_KIND_PROJECT


def is_agent_scope(scope_id: str | None) -> bool:
    return scope_kind(scope_id) == SCOPE_KIND_AGENT


def is_task_scope(scope_id: str | None) -> bool:
    return scope_kind(scope_id) == SCOPE_KIND_TASK


def is_isolated_scope(scope_id: str | None) -> bool:
    """True for subagent (``agent:``) and scheduled-run (``task:``) scopes."""

    return scope_kind(scope_id) in {SCOPE_KIND_AGENT, SCOPE_KIND_TASK}


def make_agent_scope(name: Any) -> str:
    """Return a deterministic ``agent:<slug>`` scope for a subagent."""

    slug = _slug(name) or "agent"
    return f"{AGENT_PREFIX}{slug}"


def make_task_scope(task_id: Any) -> str:
    """Return a deterministic ``task:<slug>`` scope for a cron/scheduled run."""

    slug = _slug(task_id) or "task"
    return f"{TASK_PREFIX}{slug}"


def session_kind(platform: Any = "", agent_context: Any = "") -> str:
    """Return ``primary`` / ``subagent`` / ``task`` for one provider session."""

    platform_text = str(platform or "").strip().lower()
    context_text = str(agent_context or "").strip().lower()
    if context_text == "subagent" or platform_text == "subagent":
        return "subagent"
    if context_text in {"cron", "task", "scheduled"} or platform_text in {
        "cron",
        "task",
        "scheduled",
    }:
        return "task"
    return "primary"


def isolated_session_scope(
    platform: Any = "",
    agent_context: Any = "",
    *,
    identity: Any = "",
) -> str:
    """Resolve the write scope for a subagent/cron session, or ``""``."""

    kind = session_kind(platform, agent_context)
    if kind == "subagent":
        return make_agent_scope(identity)
    if kind == "task":
        return make_task_scope(identity)
    return GLOBAL_SCOPE


def scope_label(scope_id: str | None) -> str:
    value = str(scope_id or "").strip()
    if not value:
        return GLOBAL_LABEL
    kind = scope_kind(value)
    if kind == SCOPE_KIND_AGENT:
        return f"Agent: {value[len(AGENT_PREFIX):]}"
    if kind == SCOPE_KIND_TASK:
        return f"Task: {value[len(TASK_PREFIX):]}"
    return value


def normalize_scope_id(value: Any) -> str:
    """Normalize user/config scope input without inventing absolute paths."""

    text = str(value or "").strip()
    if not text or text.lower() in {"global", "none", "null", "-", "*"}:
        return GLOBAL_SCOPE
    if text.startswith(_SCOPE_PREFIXES):
        prefix, _, name = text.partition(":")
        slug = _slug(name)
        return f"{prefix}:{slug}" if slug else GLOBAL_SCOPE
    # A path is accepted only as input; it is resolved to a portable slug.
    candidate = Path(text).expanduser()
    if candidate.is_absolute() or os.sep in text or (os.altsep and os.altsep in text):
        return resolve_scope(candidate).scope_id or GLOBAL_SCOPE
    slug = _slug(text)
    return slug


def _slug(value: Any) -> str:
    text = str(value or "").strip()
    if not text:
        return ""
    text = _SAFE_SLUG_RE.sub("-", text).strip("-._")
    return text[:120]


def _same_path(left: Path, right: Path) -> bool:
    try:
        return left.expanduser().resolve() == right.expanduser().resolve()
    except OSError:
        return left.expanduser().absolute() == right.expanduser().absolute()


@lru_cache(maxsize=256)
def _git_remote_cached(path_text: str) -> str:
    try:
        completed = subprocess.run(
            ["git", "-C", path_text, "config", "--get", "remote.origin.url"],
            capture_output=True,
            text=True,
            timeout=2.0,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return ""
    return str(completed.stdout or "").strip() if completed.returncode == 0 else ""


def _portable_identity_hash(identity: Any) -> str:
    text = str(identity or "").strip().casefold()
    if not text:
        return "0" * 8
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:8]


def _disambiguated_slug(prefix: str, name: Any, identity: Any) -> str:
    slug = _slug(name) or "scope"
    digest = _portable_identity_hash(identity or slug)
    return f"{prefix}:{slug}-{digest}"


_LEGACY_HASHED_SCOPE_RE = re.compile(r"^(git|dir):(.+)-[0-9a-f]{8}$")


def legacy_scope_alias(scope_id: Any) -> str:
    """Return the pre-v1.16 ``git:<name>`` alias for a hashed scope slug."""

    value = str(scope_id or "").strip()
    match = _LEGACY_HASHED_SCOPE_RE.match(value)
    if not match:
        return ""
    return f"{match.group(1)}:{match.group(2)}"


@lru_cache(maxsize=256)
def _git_root_cached(path_text: str) -> str:
    try:
        completed = subprocess.run(
            ["git", "-C", path_text, "rev-parse", "--show-toplevel"],
            capture_output=True,
            text=True,
            timeout=2.0,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return ""
    if completed.returncode != 0:
        return ""
    root = str(completed.stdout or "").strip()
    return str(Path(root).expanduser().resolve()) if root else ""


def git_root(path: str | Path | None = None) -> Path | None:
    """Return the enclosing Git worktree root, or ``None`` outside Git."""

    candidate = Path(path or Path.cwd()).expanduser()
    try:
        if candidate.is_file():
            candidate = candidate.parent
        candidate = candidate.resolve()
    except OSError:
        candidate = candidate.absolute()
    if not candidate.exists():
        candidate = candidate.parent
    root = _git_root_cached(str(candidate))
    return Path(root) if root else None


def resolve_scope(
    cwd: str | Path | None = None,
    *,
    explicit_scope: str | None = None,
    workspace: str | Path | None = None,
    home: str | Path | None = None,
    environ: Mapping[str, str] | None = None,
) -> ScopeContext:
    """Resolve the active scope from an override, workspace, or ``cwd``.

    Precedence: explicit scope override, explicit workspace/cwd, then process
    cwd.  ``$HOME`` and filesystem root are always Global.  Git repositories
    use the repository directory name; non-Git folders use their own name.
    """

    if explicit_scope is not None and str(explicit_scope).strip():
        normalized = normalize_scope_id(explicit_scope)
        return ScopeContext(normalized or None, None, "explicit")

    env = environ if environ is not None else os.environ
    raw_workspace = workspace
    if raw_workspace in (None, ""):
        raw_workspace = (
            env.get("HERMES_WORKSPACE")
            or env.get("HERMES_WORKSPACE_ROOT")
            or env.get("HERMES_PROJECT_ROOT")
            or ""
        )
    target = Path(raw_workspace).expanduser() if raw_workspace not in (None, "") else Path(cwd or Path.cwd())
    home_path = Path(home or Path.home()).expanduser()
    try:
        target = target.resolve()
    except OSError:
        target = target.absolute()

    if _same_path(target, home_path) or target == Path(target.anchor):
        return ScopeContext(None, target, "global")

    root = git_root(target)
    if root is not None:
        remote = _git_remote_cached(str(root))
        identity = remote or str(root)
        return ScopeContext(
            _disambiguated_slug("git", root.name, identity), root, "git"
        )

    name = _slug(target.name)
    if not name:
        return ScopeContext(None, target, "global")
    return ScopeContext(
        _disambiguated_slug("dir", name, str(target)), target, "directory"
    )


def route_scope(
    context: ScopeContext | str | None,
    category: str,
    *,
    explicit_scope: str | None = None,
    global_categories: Sequence[str] = DEFAULT_GLOBAL_CATEGORIES,
    project_categories: Sequence[str] = DEFAULT_PROJECT_CATEGORIES,
    isolated_scope: str = "",
) -> str:
    """Route a write to Global or the active project scope.

    An explicitly supplied scope always wins.  Isolated subagent/cron sessions
    (``isolated_scope``) write exclusively to their own typed scope so
    background runs never pollute primary user memory.  Global categories
    (personal preferences by default) otherwise stay global; project categories
    use the active scope; uncategorized/general facts stay Global unless
    explicitly scoped.
    """

    if explicit_scope is not None:
        return normalize_scope_id(explicit_scope)
    if str(isolated_scope or "").strip():
        return normalize_scope_id(isolated_scope)
    active = getattr(context, "scope_id", context)
    active = str(active or "").strip()
    if not active:
        return GLOBAL_SCOPE
    category = str(category or "general").strip().lower()
    if category in {str(item).lower() for item in global_categories}:
        return GLOBAL_SCOPE
    if category in {str(item).lower() for item in project_categories}:
        return active
    return GLOBAL_SCOPE


def read_scope_ids(
    active_scope: str | None,
    *,
    mode: str = "auto",
    explicit_scope: str | None = None,
    parent_scope: str = "",
) -> list[str] | None:
    """Return scope filters for a read.

    ``None`` means all scopes.  ``[""]`` means Global only, while
    ``["", "git:repo"]`` is the default leak-free Global+project view.

    Isolated agent/task sessions additionally read their parent project scope
    (when one is supplied) plus their own typed scope.  They can never read a
    sibling ``agent:``/``task:`` scope through this helper.
    """

    normalized_mode = str(mode or "auto").strip().lower()
    if normalized_mode in {"all", "all_scopes", "*"}:
        return None
    if normalized_mode in {"exact", "scope"} or explicit_scope is not None:
        value = normalize_scope_id(explicit_scope if explicit_scope is not None else active_scope)
        return [value]
    active = str(active_scope or "").strip()
    if not active:
        return [GLOBAL_SCOPE]
    kind = scope_kind(active)
    if kind in {SCOPE_KIND_AGENT, SCOPE_KIND_TASK}:
        values: list[str] = [GLOBAL_SCOPE]
        parent = normalize_scope_id(parent_scope) if str(parent_scope or "").strip() else ""
        if parent and scope_kind(parent) == SCOPE_KIND_PROJECT and parent not in values:
            values.append(parent)
        if active not in values:
            values.append(active)
        return values
    values = [GLOBAL_SCOPE, active]
    # Existing pre-v1.16 rows used ``git:<name>`` / ``dir:<name>`` without the
    # collision-resistant digest.  Keep them readable while all new resolved
    # writes use the hashed canonical scope.
    legacy = legacy_scope_alias(active)
    if legacy and legacy not in values:
        values.append(legacy)
    return values


def scope_rows(
    rows: Iterable[Mapping[str, Any]],
    active_scope: str | None,
) -> list[dict[str, Any]]:
    """Add display labels/markers to scope rows for the TUI."""

    active = str(active_scope or "").strip()
    result: list[dict[str, Any]] = []
    for row in rows:
        item = dict(row)
        scope = str(item.get("scope_id") or "")
        item["label"] = scope_label(scope)
        item["kind"] = scope_kind(scope)
        item["is_global"] = not scope
        item["is_isolated"] = is_isolated_scope(scope)
        item["is_active"] = bool(scope) and scope == active
        result.append(item)
    return result


__all__ = [
    "AGENT_PREFIX",
    "DEFAULT_GLOBAL_CATEGORIES",
    "DEFAULT_PROJECT_CATEGORIES",
    "GLOBAL_LABEL",
    "GLOBAL_SCOPE",
    "PROJECT_PREFIXES",
    "SCOPE_KIND_AGENT",
    "SCOPE_KIND_GLOBAL",
    "SCOPE_KIND_PROJECT",
    "SCOPE_KIND_TASK",
    "TASK_PREFIX",
    "ScopeContext",
    "git_root",
    "is_agent_scope",
    "is_isolated_scope",
    "is_task_scope",
    "isolated_session_scope",
    "legacy_scope_alias",
    "make_agent_scope",
    "make_task_scope",
    "normalize_scope_id",
    "read_scope_ids",
    "resolve_scope",
    "route_scope",
    "scope_kind",
    "scope_label",
    "scope_rows",
    "session_kind",
]