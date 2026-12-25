"""Textual-free data model and headless smoke test for the local-memory TUI."""

from __future__ import annotations

import json
import logging
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any

try:
    from ..core.config import DEFAULT_CONFIG, _coerce_config, _load_config
    from ..core.embeddings import EmbeddingIndex, build_embedder
    from ..core.extraction import approve_observation
    from ..core.maintenance import backup_status, resolve_backup_dir
    from ..core.review import apply_review_action, build_review_queue
    from ..core.scoping import (
        DEFAULT_GLOBAL_CATEGORIES,
        DEFAULT_PROJECT_CATEGORIES,
        ScopeContext,
        is_isolated_scope,
        normalize_scope_id,
        read_scope_ids,
        resolve_scope,
        route_scope,
        scope_label,
        scope_rows,
    )
    from ..core.sessions import SessionRecall
    from ..core.store import CATEGORIES, MemoryStore, SchemaVersionError
except ImportError:  # direct import from the plugin directory
    from core.config import DEFAULT_CONFIG, _coerce_config, _load_config
    from core.embeddings import EmbeddingIndex, build_embedder
    from core.extraction import approve_observation
    from core.maintenance import backup_status, resolve_backup_dir
    from core.review import apply_review_action, build_review_queue
    from core.scoping import (
        DEFAULT_GLOBAL_CATEGORIES,
        DEFAULT_PROJECT_CATEGORIES,
        ScopeContext,
        is_isolated_scope,
        normalize_scope_id,
        read_scope_ids,
        resolve_scope,
        route_scope,
        scope_label,
        scope_rows,
    )
    from core.sessions import SessionRecall
    from core.store import CATEGORIES, MemoryStore, SchemaVersionError

logger = logging.getLogger(__name__)

# Attributes that must be readable before the deferred model has opened SQLite.
# Everything else triggers :meth:`MemoryTUI.load` on first access so callers
# never observe a half-built model.
_LAZY_SAFE_ATTRIBUTES = frozenset(
    {
        "backup_dir",
        "close",
        "config",
        "config_path",
        "data_version",
        "db_path",
        "ensure_loaded",
        "home",
        "load",
        "peer_id",
        "review_version",
        "scope_id",
        "sessions",
        "store",
        "workspace_id",
    }
)


class TUIStartupError(RuntimeError):
    """Raised when the TUI data model cannot open the database safely."""


def _load_config_path(path: Path) -> dict[str, Any]:
    """Load one explicit TUI config file with the same defaults/coercion."""

    config = dict(DEFAULT_CONFIG)
    try:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return _coerce_config(config)
    except (OSError, ValueError) as exc:
        logger.warning("local-memory: cannot read %s: %s", path, exc)
        return _coerce_config(config)
    if isinstance(raw, dict):
        for key in DEFAULT_CONFIG:
            if key in raw and raw[key] is not None:
                config[key] = raw[key]
    return _coerce_config(config)


def review_badge(items_shown: int, coverage: dict[str, Any] | None) -> str:
    """Return the Review tab badge: ``shown/total`` plus a ``partial`` marker.

    ``total`` is the rendered queue plus any pending observation or session
    lesson rows the item limit could not load.  The pair/fact audit truncation
    is folded into the same marker so a partial scan is never presented as a
    complete one.
    """

    data = coverage or {}
    pending = data.get("pending") or {}
    lessons = data.get("lessons") or {}
    shown = max(0, int(items_shown))
    items = data.get("items") or {}
    if items:
        # The capped review queue already accounts for every item kind.
        unseen = max(
            0, int(items.get("total") or 0) - int(items.get("shown") or 0)
        )
    else:
        unseen = max(
            0, int(pending.get("total") or 0) - int(pending.get("shown") or 0)
        )
        unseen += max(
            0, int(lessons.get("total") or 0) - int(lessons.get("shown") or 0)
        )
    label = f"{shown}/{shown + unseen}"
    if data.get("partial"):
        return f"{label} partial"
    return label


class MemoryTUI:
    """Compatibility data model used by the old curses TUI.

    The name is kept for callers that imported ``MemoryTUI`` from ``tui.py``.
    It now contains only data/actions; rendering lives in :mod:`tui.app`.

    Constructing with ``deferred=True`` performs no I/O.  The database is
    opened lazily on the first data access, which lets the Textual app own the
    terminal and paint its splash before any SQLite work starts.
    """

    _loaded = True
    _loading_thread: int | None = None

    def __init__(
        self,
        db_path: str | Path,
        *,
        peer_id: str | None = None,
        workspace_id: str = "hermes",
        scope_id: str = "",
        home: str | Path | None = None,
        backup_dir: str | Path | None = None,
        deferred: bool = False,
        load_review: bool = True,
        config: dict[str, Any] | None = None,
        config_path: str | Path | None = None,
    ) -> None:
        self.db_path = Path(db_path).expanduser()
        self._peer_id_override = str(peer_id).strip() if peer_id is not None else ""
        self.peer_id = self._peer_id_override or "local-user"
        self.workspace_id = workspace_id
        self.scope_id = scope_id
        self.home = Path(home).expanduser() if home else self.db_path.parent
        self.config_path = (
            Path(config_path).expanduser()
            if config_path is not None
            else None
        )
        self._config_override = dict(config) if config else None
        self.backup_dir = (
            Path(backup_dir).expanduser()
            if backup_dir
            else resolve_backup_dir(self.home, None)
        )
        self.config: dict[str, Any] = {}
        self._scope_context: ScopeContext | None = None
        self.active_scope = ""
        self.store: MemoryStore | None = None
        self.sessions: SessionRecall | None = None
        self._load_lock = threading.RLock()
        self._loading_thread: int | None = None
        self._closed = False
        self._load_review_default = bool(load_review)
        self.scope_index = 0
        self._scope_initialized = False
        self.session_index = 0
        self.fact_index = 0
        self.pending_index = 0
        self.trash_index = 0
        self.review_index = 0
        self.query = ""
        self.outcome_only = False
        self.trash = False  # compatibility with the old hidden toggle
        self.message = ""
        self.refresh_error = ""
        self.focus = "scopes"  # compatibility with the old curses model
        self.search_mode = False
        self.show_help = False
        self.last_deleted: dict[str, Any] | None = None
        self.scopes: list[dict[str, str]] = []
        self.session_rows: list[dict[str, Any]] = []
        self.fact_rows: list[dict[str, Any]] = []
        self.pending_rows: list[dict[str, Any]] = []
        self.trash_rows: list[dict[str, Any]] = []
        self.review_items: list[dict[str, Any]] = []
        self.review_counts: dict[str, int] = {
            "total": 0,
            "conflict": 0,
            "pending": 0,
            "feedback": 0,
            "stale": 0,
        }
        self.review_queue: dict[str, Any] = {}
        self.review_coverage: dict[str, Any] = {}
        # Health probes (PRAGMA quick_check + backup sha256) are relatively
        # expensive; cache them so flipping through tabs stays snappy.
        self._health_cache: dict[str, Any] = {}
        self._health_cache_at = 0.0
        self._health_cache_seconds = 30.0
        self._fact_detail_cache: dict[int, tuple[int, dict[str, Any]]] = {}
        self._trash_rows_loaded = False
        self._review_signature: tuple[Any, ...] | None = None
        self.review_loaded = False
        self.review_version = -1
        self.review_error = ""
        self.data_version = 0
        self.trash_count = 0
        self.trash_fact_count = 0
        self.trash_session_count = 0
        self._loaded = False
        if not deferred:
            self.load(load_review=load_review)

    def __getattribute__(self, name: str) -> Any:
        """Open the database on demand after a deferred construction."""

        if name.startswith("_") or name in _LAZY_SAFE_ATTRIBUTES:
            return object.__getattribute__(self, name)
        if object.__getattribute__(self, "_loaded"):
            return object.__getattribute__(self, name)
        if object.__getattribute__(self, "_loading_thread") == threading.get_ident():
            return object.__getattribute__(self, name)
        object.__getattribute__(self, "load")()
        return object.__getattribute__(self, name)

    def load(
        self,
        *,
        load_review: bool | None = None,
        include_trash: bool = True,
    ) -> None:
        """Open the database and build the first in-memory snapshot.

        Safe to call from any thread and idempotent once loaded.  The app runs
        this in a Textual thread worker; callers that touch the model earlier
        block only for the remainder of that load.
        """

        with self._load_lock:
            if self._loaded or self._closed:
                return
            self._loading_thread = threading.get_ident()
            try:
                self.config = self._read_config()
                if not self._peer_id_override:
                    self.peer_id = (
                        str(self.config.get("peer_id") or "local-user").strip()
                        or "local-user"
                    )
                auto_scope = bool(self.config.get("auto_scope", True))
                if self.scope_id:
                    self._scope_context = resolve_scope(
                        explicit_scope=self.scope_id
                    )
                elif auto_scope:
                    self._scope_context = resolve_scope(Path.cwd())
                else:
                    self._scope_context = ScopeContext(None, None, "global")
                self.active_scope = str(self._scope_context.scope_id or "")
                try:
                    self.store = MemoryStore(self.db_path)
                    self.sessions = SessionRecall(
                        self.db_path, store=self.store
                    )
                except (sqlite3.Error, OSError, SchemaVersionError) as exc:
                    self._close_partial()
                    raise TUIStartupError(
                        f"cannot open local-memory database "
                        f"{self.db_path}: {exc}"
                    ) from exc
                self.refresh(include_trash=include_trash)
                if (
                    self._load_review_default
                    if load_review is None
                    else bool(load_review)
                ):
                    self.load_review(force=True)
                # Publish only after the first snapshot is complete; other
                # threads block on the load lock until then.
                self._loaded = True
            finally:
                self._loading_thread = None
    def ensure_loaded(self) -> None:
        """Load a deferred model immediately when it is still empty."""

        self.load()

    def _close_partial(self) -> None:
        """Best-effort cleanup when startup fails halfway through."""

        sessions = object.__getattribute__(self, "sessions")
        if sessions is not None:
            try:
                sessions.close()
            except Exception:
                pass
            self.sessions = None
        store = object.__getattribute__(self, "store")
        if store is not None:
            try:
                store.close()
            except Exception:
                pass
            self.store = None

    def _read_config(self) -> dict[str, Any]:
        if self._config_override is None and self.config_path is None:
            return _load_config(self.home)
        if self.config_path is not None:
            config = _load_config_path(self.config_path)
        else:
            config = _load_config(self.home)
        if self._config_override is not None:
            config.update(self._config_override)
        return _coerce_config(config)

    def close(self) -> None:
        """Release the store; safe before loading and after a failed load."""

        with self._load_lock:
            self._closed = True
            self._close_partial()

    # -- data -------------------------------------------------------------
    def _selected_scope_row(self) -> dict[str, Any]:
        if not self.scopes:
            return {"workspace_id": self.workspace_id, "scope_id": self.scope_id}
        return self.scopes[min(self.scope_index, len(self.scopes) - 1)]

    def _scope_filter(self) -> tuple[str, str]:
        selected = self._selected_scope_row()
        if selected.get("workspace_id") == "*":
            return "", ""
        return selected.get("workspace_id", ""), selected.get("scope_id", "")

    def _read_scope_kwargs(self) -> dict[str, Any]:
        selected = self._selected_scope_row()
        if selected.get("workspace_id") == "*":
            return {"all_scopes": True}
        scope = str(selected.get("scope_id") or "")
        if not scope:
            return {"scope_ids": [""]}
        if is_isolated_scope(scope):
            return {
                "scope_ids": read_scope_ids(
                    scope, parent_scope=self.active_scope
                )
            }
        return {"scope_ids": ["", scope]}

    def _write_scope_for_category(self, category: str) -> str:
        selected = self._selected_scope_row()
        if selected.get("workspace_id") == "*":
            context = self._scope_context
        elif not str(selected.get("scope_id") or ""):
            return ""
        else:
            context = ScopeContext(
                str(selected.get("scope_id") or "") or None, None, "tui"
            )
        return route_scope(
            context,
            category,
            global_categories=self.config.get(
                "global_categories", list(DEFAULT_GLOBAL_CATEGORIES)
            ),
            project_categories=self.config.get(
                "project_categories", list(DEFAULT_PROJECT_CATEGORIES)
            ),
        )

    @property
    def scope_label(self) -> str:
        selected = self._selected_scope_row()
        if selected.get("workspace_id") == "*":
            return "all scopes"
        label = str(selected.get("label") or scope_label(selected.get("scope_id")))
        workspace = str(selected.get("workspace_id") or self.workspace_id)
        return f"{workspace}/{label}"

    def _load_scopes(self) -> None:
        sql = """
            SELECT workspace_id, scope_id FROM facts WHERE peer_id = ?
            UNION
            SELECT workspace_id, scope_id FROM session_summaries WHERE peer_id = ?
            UNION
            SELECT workspace_id, scope_id FROM deleted_sessions WHERE peer_id = ?
            ORDER BY workspace_id, scope_id
        """
        with self.store._lock:
            rows = self.store._conn.execute(
                sql, (self.peer_id, self.peer_id, self.peer_id)
            ).fetchall()
        known = {
            (str(row["workspace_id"] or ""), str(row["scope_id"] or ""))
            for row in rows
        }
        try:
            for row in self.store.scope_stats(peer_id=self.peer_id):
                known.add(
                    (self.workspace_id, str(row.get("scope_id") or ""))
                )
        except Exception:
            logger.debug("local-memory: scope stats unavailable", exc_info=True)
        known.add((self.workspace_id, ""))
        if self.active_scope:
            known.add((self.workspace_id, self.active_scope))
        data_rows = [
            {"workspace_id": workspace, "scope_id": scope}
            for workspace, scope in sorted(known)
        ]
        labeled = scope_rows(data_rows, self.active_scope)
        scopes: list[dict[str, Any]] = [
            {
                "workspace_id": "*",
                "scope_id": "*",
                "label": "all scopes",
                "is_active": False,
                "is_global": False,
            }
        ]
        scopes.extend(labeled)
        self.scopes = scopes
        if not self._scope_initialized:
            target = self.active_scope
            self.scope_index = next(
                (
                    index
                    for index, row in enumerate(scopes)
                    if str(row.get("scope_id") or "") == target
                    and row.get("workspace_id") != "*"
                ),
                1 if len(scopes) > 1 else 0,
            )
            self._scope_initialized = True
        self.scope_index = min(self.scope_index, len(scopes) - 1)

    def _trashed_fact_filters(self) -> tuple[str, list[Any]]:
        sql = ""
        params: list[Any] = []
        if self.peer_id:
            sql += " AND peer_id = ?"
            params.append(self.peer_id)
        workspace, scope = self._scope_filter()
        if workspace:
            sql += " AND workspace_id = ?"
            params.append(workspace)
        read_scope = self._read_scope_kwargs()
        if "scope_ids" in read_scope:
            values = list(read_scope["scope_ids"])
            placeholders = ",".join("?" for _ in values)
            sql += f" AND scope_id IN ({placeholders})"
            params.extend(values)
        elif not read_scope.get("all_scopes") and scope:
            sql += " AND scope_id = ?"
            params.append(scope)
        return sql, params

    def _load_trash_counts(self) -> None:
        """Refresh Trash badge counts without loading up to 1,000 rows."""

        workspace, _scope = self._scope_filter()
        read_scope = self._read_scope_kwargs()
        fact_count = self.store.trashed_fact_count(
            peer_id=self.peer_id,
            workspace_id=workspace,
            **read_scope,
        )
        session_count = self.sessions.deleted_session_count(
            peer_id=self.peer_id,
            workspace_id=workspace,
            **read_scope,
        )
        self.trash_fact_count = fact_count
        self.trash_session_count = session_count
        self.trash_count = fact_count + session_count
        self._trash_rows_loaded = False

    def _load_trash_rows(self) -> None:
        if self._trash_rows_loaded:
            return
        workspace, _scope = self._scope_filter()
        read_scope = self._read_scope_kwargs()
        fact_rows = self.store.list_trashed_facts(
            peer_id=self.peer_id,
            workspace_id=workspace,
            **read_scope,
            limit=500,
        )
        session_rows = self.sessions.list_deleted_sessions(
            limit=500,
            peer_id=self.peer_id,
            workspace_id=workspace,
            **read_scope,
        )
        rows: list[dict[str, Any]] = []
        for row in fact_rows:
            rows.append(
                {
                    "kind": "fact",
                    "type": "fact",
                    "id": int(row["id"]),
                    "content": str(row.get("text") or ""),
                    "title": str(row.get("text") or ""),
                    "workspace_id": str(row.get("workspace_id") or ""),
                    "scope_id": str(row.get("scope_id") or ""),
                    "deleted_at": str(row.get("valid_to") or ""),
                    "raw": row,
                }
            )
        for row in session_rows:
            rows.append(
                {
                    "kind": "session",
                    "type": "session",
                    "id": str(row.get("session_id") or ""),
                    "content": str(
                        row.get("title")
                        or row.get("summary")
                        or row.get("session_id")
                        or ""
                    ),
                    "title": str(
                        row.get("title")
                        or row.get("summary")
                        or row.get("session_id")
                        or ""
                    ),
                    "workspace_id": str(row.get("workspace_id") or ""),
                    "scope_id": str(row.get("scope_id") or ""),
                    "deleted_at": str(row.get("deleted_at") or ""),
                    "raw": row,
                }
            )
        rows.sort(key=lambda row: str(row.get("deleted_at") or ""), reverse=True)
        self.trash_rows = rows
        self._trash_rows_loaded = True

    def ensure_trash_rows(self) -> None:
        """Load Trash rows on first tab activation, not on every refresh."""

        self._load_trash_counts()
        self._load_trash_rows()

    def _load_trash(self) -> None:
        self._load_trash_counts()
        self._load_trash_rows()

    def refresh(
        self, *, include_trash: bool = True, review_dirty: bool = False
    ) -> None:
        """Refresh UI data, preserving the last good view on DB errors.

        ``include_trash`` keeps the expensive Trash row scan out of refreshes
        while that tab is inactive; ``review_dirty`` forces the review cache
        to rebuild only when review inputs actually changed.
        """

        snapshot = {
            "scopes": self.scopes,
            "session_rows": self.session_rows,
            "fact_rows": self.fact_rows,
            "pending_rows": self.pending_rows,
            "trash_rows": self.trash_rows,
            "trash_count": self.trash_count,
            "trash_fact_count": self.trash_fact_count,
            "trash_session_count": self.trash_session_count,
            "session_index": self.session_index,
            "fact_index": self.fact_index,
            "pending_index": self.pending_index,
            "trash_index": self.trash_index,
            "message": self.message,
        }
        try:
            self._refresh_locked(include_trash=include_trash)
            self.refresh_error = ""
            self.data_version += 1
            self._fact_detail_cache.clear()
            if review_dirty:
                self.review_loaded = False
                self._review_signature = None
            else:
                signature = self._review_input_signature()
                if self.review_loaded and signature != self._review_signature:
                    self.review_loaded = False
                self._review_signature = signature
        except (sqlite3.Error, OSError) as exc:
            for name, value in snapshot.items():
                setattr(self, name, value)
            self.refresh_error = str(exc)
            self.message = f"Refresh failed: {exc}"

    def _review_input_signature(self) -> tuple[Any, ...]:
        """Cheap signature of the rows the Review queue is built from."""

        if self.query:
            # Search only filters the fact table; it does not change review
            # inputs, so keep the previous signature instead of invalidating.
            return self._review_signature or ()
        pending = tuple(
            (
                str(row.get("_kind") or ""),
                str(row.get("id") or ""),
                str(row.get("status") or ""),
            )
            for row in self.pending_rows
        )
        facts = tuple(
            (
                int(row.get("id") or 0),
                str(row.get("updated_at") or ""),
                bool(row.get("pinned")),
                bool(row.get("flagged_stale")),
                tuple(sorted((row.get("feedback") or {}).items())),
            )
            for row in self.fact_rows
        )
        return (len(pending), pending, len(facts), facts)

    def _refresh_locked(self, *, include_trash: bool = True) -> None:
        self._load_scopes()
        workspace, scope = self._scope_filter()
        read_scope = self._read_scope_kwargs()
        if self.query:
            self.session_rows = self.sessions.search_summaries(
                self.query,
                limit=50,
                peer_id=self.peer_id,
                workspace_id=workspace,
                **read_scope,
            )
        else:
            self.session_rows = self.sessions.recent_summaries(
                limit=20,
                peer_id=self.peer_id,
                workspace_id=workspace,
                **read_scope,
            )
        if self.query:
            self.fact_rows = self.store.search(
                self.query,
                limit=50,
                peer_id=self.peer_id,
                workspace_id=workspace,
                record_recall=False,
                **read_scope,
            )
        else:
            self.fact_rows = self.store.list_facts(
                limit=100,
                peer_id=self.peer_id,
                workspace_id=workspace,
                **read_scope,
            )
        if self.outcome_only:
            self.fact_rows = [
                row
                for row in self.fact_rows
                if str(row.get("category") or "") == "outcome"
            ]
        try:
            feedback_map = self.store.feedback_summary(
                int(row.get("id") or 0) for row in self.fact_rows
            )
        except Exception:
            feedback_map = {}
        for row in self.fact_rows:
            summary = feedback_map.get(int(row.get("id") or 0)) or {}
            row["feedback"] = summary
            row["flagged_stale"] = bool(summary.get("stale"))
        observation_rows = self.store.list_observations(
            status="candidate",
            limit=200,
            peer_id=self.peer_id,
            workspace_id=workspace,
            **read_scope,
        )
        lesson_rows = self.store.list_session_learnings(
            status="candidate",
            limit=200,
            peer_id=self.peer_id,
            workspace_id=workspace,
            **read_scope,
        )
        self.pending_rows = [
            {**row, "_kind": "observation"}
            for row in observation_rows
        ] + [
            {
                **row,
                "_kind": "lesson",
                "type": "session_learning",
                "confidence": row.get("helpfulness"),
                "evidence": row.get("evidence_summary"),
            }
            for row in lesson_rows
        ]
        if include_trash:
            self._load_trash()
        else:
            self._load_trash_counts()
        self.session_index = min(
            self.session_index, max(0, len(self.session_rows) - 1)
        )
        self.fact_index = min(self.fact_index, max(0, len(self.fact_rows) - 1))
        self.pending_index = min(
            self.pending_index, max(0, len(self.pending_rows) - 1)
        )

    def cached_fact_detail(self, fact_id: int | None = None) -> dict[str, Any] | None:
        """Return a cached detail payload for the selected/current fact."""

        if not self.fact_rows:
            return None
        if fact_id is None:
            row = self.fact_rows[min(self.fact_index, len(self.fact_rows) - 1)]
            fact_id = int(row["id"])
        cached = self._fact_detail_cache.get(int(fact_id))
        if cached is not None and cached[0] == self.data_version:
            return cached[1]
        return None

    def fact_detail(self, fact_id: int) -> dict[str, Any]:
        """Load and cache the expensive fact detail for one data version."""

        cached = self._fact_detail_cache.get(int(fact_id))
        if cached is not None and cached[0] == self.data_version:
            return cached[1]
        row = next(
            (item for item in self.fact_rows if int(item.get("id") or 0) == int(fact_id)),
            {"id": int(fact_id)},
        )
        full = self.store.get_fact(int(fact_id))
        fact = full or row
        lineage_fn = getattr(self.store, "fact_lineage", None)
        if callable(lineage_fn):
            lineage = lineage_fn(int(fact["id"]))
            fact = {**fact, "_lineage": lineage}
        summary = self.store.feedback_summary([int(fact["id"])]).get(
            int(fact["id"])
        )
        if summary:
            fact = {
                **fact,
                "feedback": summary,
                "flagged_stale": bool(summary.get("stale")),
            }
        self._fact_detail_cache[int(fact_id)] = (self.data_version, fact)
        if len(self._fact_detail_cache) > 64:
            oldest = next(iter(self._fact_detail_cache))
            self._fact_detail_cache.pop(oldest, None)
        return fact

    def selected_fact(self) -> dict[str, Any] | None:
        if not self.fact_rows:
            return None
        row = self.fact_rows[min(self.fact_index, len(self.fact_rows) - 1)]
        return self.fact_detail(int(row["id"]))

    def feedback_stats(self) -> dict[str, Any]:
        return self.store.feedback_stats()

    def record_feedback_for_fact(
        self,
        fact_id: int,
        signal: str,
        *,
        query: str = "",
        reason: str = "",
    ) -> dict[str, Any]:
        """Record deterministic feedback from the TUI and refresh rows."""

        record = self.store.record_feedback(
            int(fact_id),
            str(signal),
            query=query,
            reason=reason,
            source="tui",
        )
        self.message = (
            f"{record['signal']} feedback saved for fact {record['fact_id']}"
        )
        try:
            self.refresh()
        except Exception:
            logger.debug("local-memory: TUI refresh after feedback failed", exc_info=True)
        return record

    def record_feedback_selected(self, signal: str) -> dict[str, Any]:
        fact = self.selected_fact()
        if not fact:
            raise ValueError("no fact selected")
        return self.record_feedback_for_fact(
            int(fact["id"]), signal, query=self.query or ""
        )

    def selected_session(self) -> dict[str, Any] | None:
        if not self.session_rows:
            return None
        return self.session_rows[
            min(self.session_index, len(self.session_rows) - 1)
        ]

    def load_review(self, *, force: bool = False) -> dict[str, Any]:
        """Build the review queue from existing signals, with a small cache."""

        if self.review_loaded and not force:
            return self.review_queue
        workspace, _scope = self._scope_filter()
        try:
            queue = build_review_queue(
                self.store,
                peer_id=self.peer_id,
                workspace_id=workspace,
                item_limit=200,
                max_pairs=2000,
                **self._read_scope_kwargs(),
            )
        except Exception as exc:
            logger.debug("local-memory: review queue failed", exc_info=True)
            self.review_error = str(exc)
            self.review_items = []
            self.review_counts = {
                "total": 0,
                "conflict": 0,
                "pending": 0,
                "feedback": 0,
                "stale": 0,
            }
            self.review_queue = {}
            self.review_coverage = {}
            self.review_loaded = True
            self.review_version = -1
            return self.review_queue
        self.review_error = ""
        self.review_queue = queue
        self.review_items = list(queue.get("items") or [])
        self.review_counts = dict(queue.get("counts") or {})
        self.review_coverage = dict(queue.get("coverage") or {})
        self.review_index = min(
            self.review_index, max(0, len(self.review_items) - 1)
        )
        self.review_loaded = True
        self.review_version = self.data_version
        return queue

    def selected_review(self) -> dict[str, Any] | None:
        if not self.review_items:
            return None
        return self.review_items[
            min(self.review_index, len(self.review_items) - 1)
        ]

    def review_action(
        self, action: str, *, reload_review: bool = True
    ) -> dict[str, Any] | None:
        item = self.selected_review()
        if not item:
            self.message = "No review item selected"
            return None
        workspace, _scope = self._scope_filter()
        try:
            result = apply_review_action(
                self.store,
                item,
                action,
                peer_id=self.peer_id,
                workspace_id=workspace,
                actor="tui-review",
                evolution_config=self.config,
            )
        except Exception as exc:
            logger.debug("local-memory: review action failed", exc_info=True)
            self.message = f"Review action failed: {exc}"
            return {"status": "error", "action": action, "item": item.get("key")}
        status = str(result.get("status") or "")
        if status in {"kept", "coexist", "approved", "rejected", "archived"}:
            self.message = f"Review {action}: {status}"
        elif status == "invalid_action":
            self.message = f"Action {action} is not available for this item"
        else:
            detail = result.get("result") or {}
            reason = detail.get("status") if isinstance(detail, dict) else ""
            self.message = f"Review {action}: {status or reason or 'no change'}"
        self.refresh()
        if reload_review:
            self.load_review(force=True)
        return result

    def archive_review_selected(self) -> dict[str, Any] | None:
        return self.review_action("archive")

    def approve_selected(self) -> dict[str, Any] | None:
        pending = self.selected_pending()
        if not pending:
            self.message = "No pending item selected"
            return None
        return self.approve_pending(pending)

    def approve_pending(self, pending: dict[str, Any]) -> dict[str, Any] | None:
        if str(pending.get("_kind")) == "lesson":
            result = self.store.promote_session_learning(
                int(pending["id"]),
                resolved_by="tui",
                resolution_reason="approved in TUI",
                evolution_config=self.config,
            )
            self.message = f"Session learning {pending['id']}: durable"
            self.refresh()
            return result
        observation = pending
        result = approve_observation(
            self.store,
            observation,
            actor="tui",
            reason="approved in TUI",
            source_event_id=observation.get("event_id"),
            evolution_config=self.config,
        )
        self.message = f"Observation {observation['id']}: {result.get('status')}"
        self.refresh()
        return result

    def reject_selected(self) -> dict[str, Any] | None:
        pending = self.selected_pending()
        if not pending:
            self.message = "No pending item selected"
            return None
        return self.reject_pending(pending)

    def reject_pending(self, pending: dict[str, Any]) -> dict[str, Any] | None:
        if str(pending.get("_kind")) == "lesson":
            result = self.store.reject_session_learning(
                int(pending["id"]),
                resolved_by="tui",
                resolution_reason="rejected in TUI",
            )
            self.message = f"Rejected session learning {pending['id']}"
            self.refresh()
            return result
        result = self.store.resolve_observation(
            int(pending["id"]),
            "rejected",
            resolved_by="tui",
            resolution_reason="rejected in TUI",
        )
        self.message = f"Rejected observation {pending['id']}"
        self.refresh()
        return result

    def selected_pending(self) -> dict[str, Any] | None:
        if not self.pending_rows:
            return None
        return self.pending_rows[
            min(self.pending_index, len(self.pending_rows) - 1)
        ]

    def selected_trash(self) -> dict[str, Any] | None:
        if not self.trash_rows:
            return None
        return self.trash_rows[
            min(self.trash_index, len(self.trash_rows) - 1)
        ]

    def invalidate_health_cache(self) -> None:
        """Drop cached health probes so the next snapshot re-measures them.

        Compaction rewrites the database file, so a cached ``quick_check``
        result (and its WAL-related backup view) must not outlive it.
        """

        self._health_cache = {}

    def health_snapshot(self) -> dict[str, Any]:
        stats = self.store.stats()
        stats.update(self.sessions.stats())
        stats["schema_version"] = self.store.schema_version()
        now = time.monotonic()
        cache = self._health_cache
        if (
            not cache
            or now - self._health_cache_at > self._health_cache_seconds
        ):
            cache = {
                "quick_check": self.store.quick_check(),
                "backup": backup_status(self.store.db_path, self.backup_dir),
            }
            self._health_cache = cache
            self._health_cache_at = now
        stats["quick_check"] = cache["quick_check"]
        stats["backup"] = dict(cache["backup"])
        stats["job_health"] = self.store.job_health()
        stats["trash"] = {
            "facts": self.trash_fact_count,
            "sessions": self.trash_session_count,
        }
        stats["pipeline_runs"] = self.store.pipeline_summary(limit=20)
        stats["session_learnings"] = self.store.session_learning_stats()
        stats["quality"] = self.store.quality_report(since="", max_rows=500)
        return stats

    def preview_snapshot(
        self, query: str = "", *, budget: int | None = None
    ) -> dict[str, Any]:
        """Return the exact next-turn prefetch preview using the live pipeline."""

        try:
            from ..core.preview import preview_local_memory
        except ImportError:
            from core.preview import preview_local_memory
        scope_kwargs = self._read_scope_kwargs()
        return preview_local_memory(
            home=self.home,
            db_path=self.store.db_path,
            config=self.config,
            query=str(query or ""),
            scope_ids=scope_kwargs.get("scope_ids"),
            all_scopes=bool(scope_kwargs.get("all_scopes", False)),
            budget=budget,
        )

    def trace_snapshot(self, query: str) -> dict[str, Any]:
        try:
            from ..core.recall import build_prefetch_block
        except ImportError:
            from core.recall import build_prefetch_block
        trace: dict[str, Any] = {}
        facts = self.store.search_hybrid(
            query,
            limit=5,
            peer_id=self.peer_id,
            workspace_id=self._selected_scope_row().get("workspace_id", ""),
            **self._read_scope_kwargs(),
            record_recall=False,
            trace_out=trace,
        )
        session_trace: dict[str, Any] = {}
        sessions = self.sessions.search_summaries_hybrid(
            query,
            limit=3,
            peer_id=self.peer_id,
            workspace_id=self._selected_scope_row().get("workspace_id", ""),
            **self._read_scope_kwargs(),
            trace_out=session_trace,
        )
        packing: dict[str, Any] = {}
        block, recalled = build_prefetch_block(
            facts,
            sessions,
            budget=int(self.config.get("prefetch_char_limit", 6000)),
            query=query,
            include_ids=True,
            trace_out=packing,
        )
        feedback_selected: list[dict[str, Any]] = []
        for candidate in trace.get("candidates", []):
            modifier = candidate.get("feedback_modifier")
            signals = candidate.get("feedback") or {}
            if modifier is None and not signals:
                continue
            feedback_selected.append(
                {
                    "fact_id": int(candidate.get("fact_id") or 0),
                    "status": str(candidate.get("status") or ""),
                    "feedback_modifier": round(float(modifier or 0.0), 6),
                    "helpful": int(signals.get("helpful", 0) or 0),
                    "unhelpful": int(signals.get("unhelpful", 0) or 0),
                    "harmful": int(signals.get("harmful", 0) or 0),
                    "stale": int(signals.get("stale", 0) or 0),
                }
            )
        return {
            "query": query,
            "fusion": {
                "facts": trace.get("candidates", []),
                "sessions": session_trace.get("candidates", []),
                "selected_fact_ids": trace.get("selected_ids", []),
                "selected_session_ids": session_trace.get("selected_ids", []),
            },
            "feedback": {
                "modifier_bounds": [-0.09, 0.09],
                "harmful_suppressed": True,
                "selected": feedback_selected,
                "totals": self.store.feedback_stats(),
            },
            "gates": {
                "fact_candidate_count": trace.get("candidate_count", 0),
                "fact_passed": trace.get("passed", 0),
                "fact_gate_dropped": trace.get("gate_dropped", 0),
                "session_candidate_count": session_trace.get("candidate_count", 0),
                "session_passed": session_trace.get("passed", 0),
            },
            "packing": {**packing, "recalled": recalled, "block_chars": len(block)},
            "warming": "" if recalled else "empty",
        }

    def improve(self, *, dry_run: bool = True) -> dict[str, Any]:
        try:
            from ..core.distill import Distiller, DistillOptions
        except ImportError:
            from core.distill import Distiller, DistillOptions
        result = Distiller(
            self.store,
            self.sessions,
            llm=None,
            config=self.config,
        ).run(
            DistillOptions(
                dry_run=dry_run,
                peer_id=self.peer_id,
                workspace_id=self._selected_scope_row().get("workspace_id", "hermes"),
                scope_id=str(self._selected_scope_row().get("scope_id") or ""),
                scope_ids=self._read_scope_kwargs().get("scope_ids"),
                all_scopes=bool(self._read_scope_kwargs().get("all_scopes", False)),
            )
        )
        self.message = f"Improve: {result['overall']['status']}"
        self.refresh()
        return result

    def consolidate(self, *, dry_run: bool = True) -> dict[str, Any]:
        try:
            from ..core.consolidation import Consolidator
        except ImportError:
            from core.consolidation import Consolidator
        result = Consolidator(
            self.store, embeddings=None, config=self.config, llm=None
        ).run(
            peer_id=self.peer_id,
            workspace_id=self._selected_scope_row().get("workspace_id", "hermes"),
            scope_id=str(self._selected_scope_row().get("scope_id") or ""),
            dry_run=dry_run,
        )
        self.message = (
            f"Consolidate: merged={result.get('merged')} "
            f"superseded={result.get('superseded')}"
        )
        self.refresh()
        return result

    def dream(self, *, dry_run: bool = True) -> dict[str, Any]:
        try:
            from ..core.dream import Dreamer
        except ImportError:
            from core.dream import Dreamer
        result = Dreamer(self.store, embeddings=None, config=self.config).run(
            peer_id=self.peer_id,
            workspace_id=self._selected_scope_row().get("workspace_id", "hermes"),
            scope_id=str(self._selected_scope_row().get("scope_id") or ""),
            mode="dry_run" if dry_run else "apply",
        )
        self.message = (
            f"Dream: links={result.get('links_created')} "
            f"conflicts={result.get('conflicts_queued')}"
        )
        self.refresh()
        return result

    def doctor_snapshot(self) -> Any:
        try:
            from ..core.doctor import collect_checks
        except ImportError:  # direct import from the plugin directory
            from core.doctor import collect_checks

        return collect_checks(
            self.home,
            self.config,
            db_path=self.db_path,
            backup_dir=self.backup_dir,
        )

    # -- actions ----------------------------------------------------------
    def add_fact(
        self,
        text: str,
        category: str = "general",
        scope_id: str | None = None,
    ) -> dict[str, Any]:
        category = category if category in CATEGORIES else "general"
        target_scope = (
            normalize_scope_id(scope_id)
            if scope_id is not None
            else self._write_scope_for_category(category)
        )
        workspace, _selected_scope = self._scope_filter()
        result = self.store.add_fact(
            text,
            category=category,
            source="tui",
            peer_id=self.peer_id,
            workspace_id=workspace or self.workspace_id,
            scope_id=target_scope,
            trust_tier="human_direct",
            evolution_config=self.config,
        )
        self.message = f"Added fact {result.get('id')} · {scope_label(target_scope)}"
        self.refresh()
        return result

    def edit_selected(
        self,
        text: str,
        category: str | None = None,
        scope_id: str | None = None,
    ) -> dict[str, Any] | None:
        fact = self.selected_fact()
        if not fact:
            self.message = "No fact selected"
            return None
        target_category = category or str(fact.get("category") or "general")
        target_scope = (
            normalize_scope_id(scope_id)
            if scope_id is not None
            else str(fact.get("scope_id") or "")
        )
        result = self.store.add_fact(
            text,
            category=target_category,
            source="tui",
            supersedes_id=int(fact["id"]),
            reason="tui edit",
            supersede_reason="tui edit",
            peer_id=str(fact.get("peer_id") or self.peer_id),
            workspace_id=str(fact.get("workspace_id") or self.workspace_id),
            scope_id=target_scope,
            allow_scope_move=True,
            trust_tier="human_direct",
            pinned=bool(fact.get("pinned")),
            allow_pinned_override=True,
            evolution_config=self.config,
        )
        self.message = f"Updated fact {fact['id']} -> {result.get('id')}"
        self.refresh()
        return result

    def unsupersede_selected(self) -> dict[str, Any] | None:
        fact = self.selected_fact()
        if not fact:
            self.message = "No fact selected"
            return None
        result = self.store.unsupersede_fact(int(fact["id"]))
        if result.get("status") == "restored":
            self.message = (
                f"Restored Fact #{result.get('id')} from supersede history"
            )
        else:
            self.message = f"Fact {fact['id']} has no supersede history"
        self.refresh()
        return result

    def toggle_pin_selected(self) -> dict[str, Any] | None:
        fact = self.selected_fact()
        if not fact:
            self.message = "No fact selected"
            return None
        result = self.store.set_fact_pinned(
            int(fact["id"]),
            not bool(fact.get("pinned")),
            peer_id=self.peer_id,
            trust_tier="human_direct",
            reason="tui toggle",
        )
        if result.get("status") in {"pinned", "unpinned"}:
            self.message = (
                f"Fact #{fact['id']} "
                + ("pinned as human rule" if result.get("pinned") else "unpinned")
            )
        else:
            self.message = f"Fact {fact['id']} was not found"
        self.refresh()
        return result

    def soft_delete_fact(self) -> dict[str, Any] | None:
        fact = self.selected_fact()
        if not fact:
            self.message = "No fact selected"
            return None
        result = self.store.forget_fact(
            int(fact["id"]),
            reason="tui",
            peer_id=str(fact.get("peer_id") or self.peer_id),
            workspace_id=str(fact.get("workspace_id") or self.workspace_id),
            scope_ids=[str(fact.get("scope_id") or "")],
            allow_pinned_override=True,
        )
        if result.get("status") != "forgotten":
            self.message = f"Fact {fact['id']} was not moved to Trash"
            self.refresh()
            return result
        self.last_deleted = {"kind": "fact", "id": int(fact["id"])}
        self.message = (
            f"Moved Fact #{fact['id']} to Trash · u Undo · t/5 View Trash"
        )
        self.refresh()
        return result

    def soft_delete_session(self) -> dict[str, Any] | None:
        session = self.selected_session()
        if not session:
            self.message = "No session selected"
            return None
        session_id = str(session.get("session_id") or "")
        result = self.sessions.soft_delete_session(
            session_id,
            peer_id=str(session.get("peer_id") or self.peer_id),
            workspace_id=str(session.get("workspace_id") or self.workspace_id),
            scope_id=str(session.get("scope_id") or ""),
        )
        if result.get("status") == "not_found":
            self.message = f"Session {session_id} was not found"
            self.refresh()
            return result
        title = str(result.get("title") or session_id)
        self.last_deleted = {
            "kind": "session",
            "id": session_id,
            "title": title,
        }
        self.message = (
            f"Moved Session {title} to Trash · u Undo · t/5 View Trash"
        )
        self.refresh()
        return result

    def delete_or_restore(self) -> dict[str, Any] | None:
        """Backward-compatible action used by the headless smoke test."""

        if self.trash:
            return self.restore_selected_trash()
        return self.soft_delete_fact()

    def _reembed_restored_fact(self, result: dict[str, Any] | None) -> None:
        if not result or result.get("status") != "restored":
            return
        text = str(result.get("text") or "")
        if not text:
            return
        embedder = build_embedder(self.config)
        if embedder is None:
            return
        index = EmbeddingIndex(self.store.db_path, embedder)
        try:
            vector = embedder.embed_one(text)
            if vector:
                index.upsert("fact", int(result["id"]), vector)
        except Exception:
            logger.debug(
                "local-memory: TUI restore re-embedding failed", exc_info=True
            )
        finally:
            index.close()
            closer = getattr(embedder, "close", None)
            if callable(closer):
                try:
                    closer()
                except Exception:
                    pass

    def undo_delete(self) -> dict[str, Any] | None:
        if not self.last_deleted:
            self.message = "Nothing to undo"
            return None
        deleted = self.last_deleted
        if deleted.get("kind") == "session":
            result = self.sessions.restore_session(str(deleted.get("id") or ""))
            if result.get("status") == "restored":
                self.message = f"Restored Session {result.get('title')}"
        else:
            result = self.store.restore_fact(int(deleted.get("id") or 0))
            if result.get("status") == "restored":
                self._reembed_restored_fact(result)
                self.message = f"Restored Fact #{result.get('id')}"
        self.last_deleted = None
        self.refresh()
        return result

    def restore_selected_trash(self) -> dict[str, Any] | None:
        row = self.selected_trash()
        if not row:
            self.message = "Trash is empty"
            return None
        if row.get("kind") == "session":
            result = self.sessions.restore_session(str(row.get("id") or ""))
            if result.get("status") == "restored":
                self.message = f"Restored Session {result.get('title')}"
        else:
            result = self.store.restore_fact(int(row.get("id") or 0))
            if result.get("status") == "restored":
                self._reembed_restored_fact(result)
                self.message = f"Restored Fact #{result.get('id')}"
        self.last_deleted = None
        self.refresh()
        return result

    def session_purge_preview(self, session_id: str) -> dict[str, Any]:
        """Return a read-only purge preview for the Sessions tab."""

        return self.sessions.purge_session(
            str(session_id or ""), dry_run=True
        )

    def purge_session(
        self, session_id: str, *, include_facts: bool = False
    ) -> dict[str, Any]:
        """Permanently purge one session and refresh the TUI data."""

        result = self.sessions.purge_session(
            str(session_id or ""),
            include_facts=bool(include_facts),
            dry_run=False,
        )
        events = int(result.get("events_deleted") or 0)
        chunks = int(result.get("turn_chunks_deleted") or 0)
        facts = int(result.get("facts_deleted") or 0)
        self.message = (
            f"Purged session {session_id}: {events} events, {chunks} chunks, "
            f"{facts} facts"
        )
        self.refresh()
        return result

    def compact_database(self) -> dict[str, Any]:
        """Run safe SQLite compaction and refresh the health view."""

        report = self.store.compact_database(dry_run=False)
        self.invalidate_health_cache()
        saved = int(report.get("saved_bytes") or 0)
        orphans = int(report.get("orphaned_embeddings_removed") or 0)
        self.message = (
            f"Compacted database: {saved} bytes reclaimed, "
            f"{orphans} orphan embeddings removed"
        )
        self.refresh()
        return report

    def _purge_fact_forever(self, fact_id: int) -> dict[str, Any]:
        """Hard-delete a fact and safe source references it owns.

        Shared source events are left in place so other facts keep their
        provenance; the store redacts or removes unshared events when asked.
        """

        shared = False
        checker = getattr(self.store, "source_event_is_shared", None)
        if callable(checker):
            try:
                shared = bool(checker(int(fact_id)))
            except Exception:
                logger.debug(
                    "local-memory: shared source-event check failed",
                    exc_info=True,
                )
        return self.store.forget_fact(
            int(fact_id),
            hard=True,
            purge_source=not shared,
        )

    def hard_delete_selected_trash(self) -> dict[str, Any] | None:
        row = self.selected_trash()
        if not row:
            self.message = "Trash is empty"
            return None
        if row.get("kind") == "session":
            result = self.sessions.purge_session(str(row.get("id") or ""))
            self.message = f"Deleted Session {row.get('id')} forever"
        else:
            result = self._purge_fact_forever(int(row.get("id") or 0))
            self.message = f"Deleted Fact #{row.get('id')} forever"
        self.last_deleted = None
        self.refresh()
        return result

    def empty_trash(self) -> dict[str, Any]:
        fact_filter, params = self._trashed_fact_filters()
        with self.store._lock:
            fact_ids = [
                int(row["id"])
                for row in self.store._conn.execute(
                    "SELECT id FROM facts WHERE valid_to IS NOT NULL "
                    "AND superseded_by IS NULL "
                    "AND COALESCE(supersede_reason, '') <> 'valid_to_expiry'"
                    + fact_filter,
                    tuple(params),
                ).fetchall()
            ]
        workspace, _scope = self._scope_filter()
        read_scope = self._read_scope_kwargs()
        session_rows = self.sessions.list_deleted_sessions(
            limit=10000,
            peer_id=self.peer_id,
            workspace_id=workspace,
            **read_scope,
        )
        for fact_id in fact_ids:
            self._purge_fact_forever(fact_id)
        for row in session_rows:
            self.sessions.purge_session(str(row.get("session_id") or ""))
        self.message = (
            f"Emptied Trash: {len(fact_ids)} facts, "
            f"{len(session_rows)} sessions"
        )
        self.last_deleted = None
        self.refresh()
        return {
            "status": "emptied",
            "facts_deleted": len(fact_ids),
            "sessions_deleted": len(session_rows),
        }


def smoke_test(
    db_path: str | Path,
    *,
    home: str | Path | None = None,
    config: dict[str, Any] | None = None,
    config_path: str | Path | None = None,
) -> dict[str, Any]:
    """Exercise the TUI data path without starting Textual."""

    app = MemoryTUI(
        db_path,
        home=home,
        config=config,
        config_path=config_path,
    )
    try:
        app.add_fact("TUI smoke test fact", "general")
        agent_scope = "agent:tui-smoke"
        agent_fact = app.store.add_fact(
            "TUI smoke agent finding",
            category="tool",
            scope_id=agent_scope,
            evolution_config=app.config,
        )
        app.record_feedback_for_fact(
            int(agent_fact["id"]), "helpful", query="TUI smoke agent"
        )
        app.refresh()
        fact = next(
            row for row in app.fact_rows if row.get("text") == "TUI smoke test fact"
        )
        app.fact_index = app.fact_rows.index(fact)
        app.edit_selected("TUI smoke test fact (edited)")
        app.soft_delete_fact()
        deleted_id = app.last_deleted["id"] if app.last_deleted else None
        app.undo_delete()
        restored = app.store.get_fact(int(deleted_id or 0))
        app.query = "TUI smoke"
        app.refresh()
        app.store.add_session_learning(
            session_id="tui-smoke-session",
            text="TUI smoke lesson: prefer concise answers",
            content_hash="tui-smoke-lesson",
            watermark="tui-smoke-watermark",
            turn_ids=[1],
            source_event_id=None,
            evidence_summary="tui smoke",
        )
        app.refresh()
        lesson = next(
            (
                row for row in app.pending_rows
                if row.get("_kind") == "lesson"
            ),
            None,
        )
        if lesson is not None:
            app.pending_index = app.pending_rows.index(lesson)
            app.approve_selected()
        trace = app.trace_snapshot("TUI smoke")
        improve = app.improve(dry_run=True)
        consolidate = app.consolidate(dry_run=True)
        dream = app.dream(dry_run=True)
        if len(app.scopes) > 1:
            app.scope_index = 1
            app.refresh()
        result = {
            "status": "ok",
            "fact_id": deleted_id,
            "restored": bool(restored),
            "search_hits": len(app.fact_rows),
            "scopes": len(app.scopes),
            "lesson_reviewed": lesson is not None,
            "scopes_switchable": len(app.scopes) > 1,
            "trace_facts": (trace.get("gates") or {}).get("fact_candidate_count", 0),
            "improve_status": (improve.get("overall") or {}).get("status"),
            "consolidate_merged": int(consolidate.get("merged") or 0),
            "dream_links": int(dream.get("links_created") or 0),
            "typed_scope_listed": any(
                str(row.get("scope_id") or "").startswith("agent:")
                for row in app.scopes
            ),
            "feedback_recorded": bool(
                app.feedback_stats().get("total_signals")
            ),
            "trace_feedback_modifiers": len(
                (trace.get("feedback") or {}).get("selected") or []
            ),
        }
        if (
            not restored
            or not app.fact_rows
            or lesson is None
            or not result["typed_scope_listed"]
            or not result["feedback_recorded"]
        ):
            result["status"] = "failed"
        return result
    finally:
        app.close()
