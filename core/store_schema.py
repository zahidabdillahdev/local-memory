"""MemoryStore mixin: Schema detection, creation, migrations, connection lifecycle."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    try:
        from .store import MemoryStore
    except ImportError:  # direct import from the plugin directory
        from core.store import MemoryStore

try:
    from .store_common import (
        DELETED_SESSIONS_SQL,
        EMBEDDING_TABLE_SQL,
        SCHEMA_SQL,
        SCHEMA_VERSION,
        TURN_SCHEMA_SQL,
        V20_SCHEMA_SQL,
        V21_SCHEMA_SQL,
        V22_SCHEMA_SQL,
        Any,
        SchemaVersionError,
        _coerce_schema_version,
        _execute_script,
        _safe_sql_identifier,
        re,
        utc_now,
    )
except ImportError:  # direct import from the plugin directory
    from core.store_common import (
        DELETED_SESSIONS_SQL,
        EMBEDDING_TABLE_SQL,
        SCHEMA_SQL,
        SCHEMA_VERSION,
        TURN_SCHEMA_SQL,
        V20_SCHEMA_SQL,
        V21_SCHEMA_SQL,
        V22_SCHEMA_SQL,
        Any,
        SchemaVersionError,
        _coerce_schema_version,
        _execute_script,
        _safe_sql_identifier,
        re,
        utc_now,
    )


class StoreSchemaMixin:
    """Schema detection, creation, migrations, connection lifecycle."""


    def _schema_state(self) -> tuple[int, int]:
        """Return ``(PRAGMA user_version, meta schema_version)``."""

        user_version = _coerce_schema_version(
            self._conn.execute("PRAGMA user_version").fetchone()[0]
        )
        meta_version = 0
        if self._table_exists("meta"):
            row = self._conn.execute(
                "SELECT value FROM meta WHERE key = 'schema_version'"
            ).fetchone()
            if row is not None:
                meta_version = _coerce_schema_version(row["value"])
        return user_version, meta_version

    def _schema_is_current(self, user_version: int, meta_version: int) -> bool:
        if user_version != SCHEMA_VERSION or meta_version != SCHEMA_VERSION:
            return False
        if not all(self._table_exists(table) for table in self._REQUIRED_TABLES):
            return False
        return bool(
            self._conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type = 'index' "
                "AND name = 'idx_fact_links_active_unique'"
            ).fetchone()
        )

    def _ensure_schema(self) -> None:
        """Guard forward versions, fast-path current DBs, then migrate atomically.

        The migration runs under ``BEGIN IMMEDIATE`` so concurrent processes
        serialize before inspecting columns.  A second opener therefore sees
        the first opener's committed columns instead of racing two
        ``ALTER TABLE ... ADD COLUMN`` statements.
        """

        user_version, meta_version = self._schema_state()
        newest = max(user_version, meta_version)
        if newest > SCHEMA_VERSION:
            self._conn.close()
            raise SchemaVersionError(
                f"database schema v{newest} at {self.db_path} is newer than "
                f"supported v{SCHEMA_VERSION}; upgrade local-memory before "
                "opening this database"
            )
        if self._schema_is_current(user_version, meta_version):
            return
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            _execute_script(self._conn, SCHEMA_SQL)
            _execute_script(self._conn, EMBEDDING_TABLE_SQL)
            self._migrate()
            self._conn.commit()
        except Exception:
            self._conn.rollback()
            raise

    def _migrate(self) -> None:
        """Idempotent v1 -> v2 migration for existing profile databases."""
        start_version = max(self._schema_state())
        self._ensure_column("facts", "peer_id", "TEXT NOT NULL DEFAULT 'local-user'")
        self._ensure_column("facts", "workspace_id", "TEXT NOT NULL DEFAULT 'hermes'")
        self._ensure_column("facts", "scope_id", "TEXT NOT NULL DEFAULT ''")
        self._ensure_column("events", "peer_id", "TEXT NOT NULL DEFAULT 'local-user'")
        self._ensure_column("events", "workspace_id", "TEXT NOT NULL DEFAULT 'hermes'")
        self._ensure_column("events", "scope_id", "TEXT NOT NULL DEFAULT ''")
        self._ensure_column("events", "source", "TEXT NOT NULL DEFAULT 'turn'")
        self._ensure_column("events", "occurred_at", "TEXT")
        self._ensure_column("events", "learned_at", "TEXT")
        self._ensure_column("facts", "occurred_at", "TEXT")
        self._ensure_column("facts", "learned_at", "TEXT")
        self._conn.execute(
            "UPDATE events SET source = 'checkpoint' "
            "WHERE turn_id LIKE 'pre-compress%' OR turn_id LIKE 'state:%'"
        )
        self._ensure_column("observations", "workspace_id", "TEXT NOT NULL DEFAULT 'hermes'")
        self._ensure_column("observations", "scope_id", "TEXT NOT NULL DEFAULT ''")
        self._ensure_column("consolidation_runs", "workspace_id", "TEXT NOT NULL DEFAULT 'hermes'")
        self._ensure_column("representations", "workspace_id", "TEXT NOT NULL DEFAULT 'hermes'")
        self._ensure_column("jobs", "lease_until", "TEXT")
        self._ensure_column("jobs", "lease_token", "TEXT")
        self._ensure_column("recall_metrics", "embed_ms", "REAL NOT NULL DEFAULT 0")
        self._ensure_column("recall_metrics", "facts_ms", "REAL NOT NULL DEFAULT 0")
        self._ensure_column("recall_metrics", "sessions_ms", "REAL NOT NULL DEFAULT 0")
        self._ensure_column("recall_metrics", "profile_ms", "REAL NOT NULL DEFAULT 0")
        self._ensure_column("recall_metrics", "cold", "INTEGER NOT NULL DEFAULT 0")
        # session_summaries is owned by sessions.py, but an old database may not
        # have the column yet.  The table is created there; guard for missing table.
        if self._table_exists("session_summaries"):
            self._ensure_column(
                "session_summaries", "peer_id", "TEXT NOT NULL DEFAULT 'local-user'"
            )
            self._ensure_column(
                "session_summaries", "workspace_id", "TEXT NOT NULL DEFAULT 'hermes'"
            )
            self._ensure_column(
                "session_summaries", "scope_id", "TEXT NOT NULL DEFAULT ''"
            )
            self._ensure_column(
                "session_summaries", "card", "TEXT NOT NULL DEFAULT ''"
            )
            self._ensure_column("session_summaries", "deleted_at", "TEXT")
        # Schema 14 adds session tombstones for the Trash workflow.
        _execute_script(self._conn, DELETED_SESSIONS_SQL)
        # Schema 11 added the session card; record that step even when a
        # schema-10 database is opened directly by this schema-12 build.
        self._conn.execute(
            "INSERT OR IGNORE INTO schema_migrations (version, applied_at) "
            "VALUES (11, ?)",
            (utc_now(),),
        )
        # Schema 12 is additive and idempotent: create the selective turn
        # chunk index if it is not present yet.
        _execute_script(self._conn, TURN_SCHEMA_SQL)
        self._conn.execute(
            "INSERT OR IGNORE INTO schema_migrations (version, applied_at) "
            "VALUES (12, ?)",
            (utc_now(),),
        )
        # Schema 13 adds dual timestamps (event time vs. learning time) to
        # events, facts, session summaries, and turn chunks.
        self._ensure_column("event_chunks", "occurred_at", "TEXT")
        self._ensure_column("event_chunks", "learned_at", "TEXT")
        if self._table_exists("session_summaries"):
            self._ensure_column("session_summaries", "occurred_at", "TEXT")
            self._ensure_column("session_summaries", "learned_at", "TEXT")
        self._conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_events_peer ON events (peer_id, created_at)"
        )
        self._conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_facts_peer ON facts (peer_id, valid_to, category)"
        )
        self._conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_facts_workspace ON facts (workspace_id, scope_id, valid_to)"
        )
        self._conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_events_workspace ON events (workspace_id, scope_id, created_at)"
        )
        self._conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_observations_workspace ON observations (workspace_id, scope_id, status)"
        )
        self._conn.execute(
            "INSERT OR IGNORE INTO workspaces (id, name, created_at) VALUES ('hermes', 'Hermes', ?)",
            (utc_now(),),
        )
        # Keep one active singleton job per maintenance/consolidation kind.  Older
        # databases may already contain duplicates, so retire extras before the
        # unique index is created.
        self._conn.execute(
            """
            UPDATE jobs
               SET status = 'failed',
                   finished_at = COALESCE(finished_at, ?),
                   error = COALESCE(error, 'duplicate active job pruned by schema v9 migration')
             WHERE kind IN ('maintenance', 'consolidate', 'dream')
               AND status IN ('queued', 'running')
               AND id NOT IN (
                   SELECT MIN(id) FROM jobs
                    WHERE kind IN ('maintenance', 'consolidate', 'dream')
                      AND status IN ('queued', 'running')
                    GROUP BY kind
               )
            """,
            (utc_now(),),
        )
        self._conn.execute(
            "CREATE UNIQUE INDEX IF NOT EXISTS idx_jobs_singleton_active "
            "ON jobs (kind) WHERE status IN ('queued', 'running') "
            "AND kind IN ('maintenance', 'consolidate', 'dream')"
        )
        self._conn.execute(
            "INSERT OR IGNORE INTO schema_migrations (version, applied_at) VALUES (?, ?)",
            (13, utc_now()),
        )
        # Schema 15 adds conflict lineage/audit fields.  ``superseded_by``
        # already exists in v14, so the migration is additive and preserves
        # all historical rows and payloads.
        self._ensure_column("facts", "supersede_reason", "TEXT")
        self._ensure_column("observations", "conflicts_with", "INTEGER")
        self._ensure_column("observations", "conflict_reason", "TEXT")
        self._conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_facts_superseded_by "
            "ON facts (superseded_by)"
        )
        self._conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_observations_conflicts "
            "ON observations (conflicts_with, status)"
        )
        self._conn.execute(
            "INSERT OR IGNORE INTO schema_migrations (version, applied_at) VALUES (?, ?)",
            (14, utc_now()),
        )
        # Schema 16 scopes persisted representations so a project profile is
        # never injected into another project.
        self._ensure_column(
            "representations", "scope_id", "TEXT NOT NULL DEFAULT ''"
        )
        self._conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_representations_scope "
            "ON representations (peer_id, workspace_id, scope_id, version DESC)"
        )
        self._conn.execute(
            "INSERT OR IGNORE INTO schema_migrations (version, applied_at) VALUES (?, ?)",
            (15, utc_now()),
        )
        self._conn.execute(
            "INSERT OR IGNORE INTO schema_migrations (version, applied_at) VALUES (?, ?)",
            (16, utc_now()),
        )
        if start_version < 17:
            # Schema 17 adds trust/pinning, quarantine metadata, and bi-temporal
            # provenance fields.  All defaults are backward-compatible.
            # ALTER TABLE on an FTS5 external-content table can leave the FTS
            # triggers referencing a stale column layout; drop them for the
            # additive column pass and rebuild after the backfill.
            self._conn.execute("DROP TRIGGER IF EXISTS facts_ai")
            self._conn.execute("DROP TRIGGER IF EXISTS facts_ad")
            self._conn.execute("DROP TRIGGER IF EXISTS facts_au")
            self._conn.execute("DROP TABLE IF EXISTS facts_fts")
            self._ensure_column(
                "facts", "trust_tier", "TEXT NOT NULL DEFAULT 'agent_extracted'"
            )
            self._ensure_column("facts", "pinned", "INTEGER NOT NULL DEFAULT 0")
            self._ensure_column("facts", "quarantine_reason", "TEXT")
            self._ensure_column("facts", "source_session_id", "TEXT")
            self._ensure_column("facts", "recorded_at", "TEXT")
            self._ensure_column("facts", "superseded_at", "TEXT")
            self._ensure_column("observations", "quarantine_reason", "TEXT")
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_facts_temporal "
                "ON facts (valid_from, valid_to, recorded_at, superseded_at)"
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_facts_pinned "
                "ON facts (pinned, valid_to)"
            )
            self._conn.execute(
                "UPDATE facts SET recorded_at = created_at WHERE recorded_at IS NULL"
            )
            self._conn.execute(
                "UPDATE facts SET superseded_at = valid_to "
                "WHERE superseded_at IS NULL AND valid_to IS NOT NULL "
                "AND superseded_by IS NOT NULL"
            )
            self._conn.execute(
                "UPDATE facts SET source_session_id = ("
                "  SELECT e.session_id FROM events e WHERE e.id = facts.source_event_id"
                ") WHERE source_session_id IS NULL AND source_event_id IS NOT NULL"
            )
            _execute_script(self._conn, SCHEMA_SQL)
            self._conn.execute(
                "INSERT INTO facts_fts(facts_fts) VALUES ('rebuild')"
            )
            self._conn.execute(
                "INSERT OR IGNORE INTO schema_migrations (version, applied_at) VALUES (?, ?)",
                (17, utc_now()),
            )
        # Schema 18 adds Zettelkasten links, outcome evidence, and dream-run
        # auditing as additive side tables.  facts and facts_fts are untouched.
        self._conn.execute("DROP INDEX IF EXISTS idx_jobs_singleton_active")
        self._conn.execute(
            "CREATE UNIQUE INDEX IF NOT EXISTS idx_jobs_singleton_active "
            "ON jobs (kind) WHERE status IN ('queued', 'running') "
            "AND kind IN ('maintenance', 'consolidate', 'dream')"
        )
        self._conn.execute(
            "INSERT OR IGNORE INTO schema_migrations (version, applied_at) VALUES (?, ?)",
            (18, utc_now()),
        )
        # Schema 19 rebuilds fact_links with a partial unique index on active
        # rows only.  Retired rows remain immutable history for as_of queries.
        self._rebuild_fact_links_v19()
        self._conn.execute(
            "INSERT OR IGNORE INTO schema_migrations (version, applied_at) VALUES (?, ?)",
            (19, utc_now()),
        )
        # Schema 20 adds pipeline/stage run summaries, gated session
        # learnings, idempotent watermarks, and conflict-resolution metadata.
        self._ensure_column("observations", "resolved_at", "TEXT")
        self._ensure_column("observations", "resolved_by", "TEXT")
        self._ensure_column("observations", "resolution_reason", "TEXT")
        _execute_script(self._conn, V20_SCHEMA_SQL)
        self._conn.execute(
            "INSERT OR IGNORE INTO schema_migrations (version, applied_at) VALUES (?, ?)",
            (20, utc_now()),
        )
        # Schema 21 adds deterministic retrieval feedback used to calibrate
        # hybrid recall ranking and expose staleness to quality reports.
        # Additive table only: facts and their FTS triggers are untouched.
        _execute_script(self._conn, V21_SCHEMA_SQL)
        self._conn.execute(
            "INSERT OR IGNORE INTO schema_migrations (version, applied_at) VALUES (?, ?)",
            (21, utc_now()),
        )
        # Schema 22 scopes the two FTS update triggers to the indexed columns,
        # so recall-counter bumps and chunk embedding backfills stop rewriting
        # FTS rows.  Trigger-only and idempotent: no table is rebuilt, no row
        # is rewritten, and the DROP IF EXISTS makes the step safe to re-run.
        _execute_script(self._conn, V22_SCHEMA_SQL)
        self._conn.execute(
            "INSERT OR IGNORE INTO schema_migrations (version, applied_at) VALUES (?, ?)",
            (22, utc_now()),
        )
        # Schema 23 persists the extracted valid_to on pending observations so
        # it survives the review queue.  Additive only: existing rows keep NULL
        # and are not rewritten.
        self._ensure_column("observations", "valid_to", "TEXT")
        self._conn.execute(
            "INSERT OR IGNORE INTO schema_migrations (version, applied_at) VALUES (?, ?)",
            (23, utc_now()),
        )
        # Schema 24 adds provenance and memory-kind columns.  Additive only:
        # existing rows get defaults, then a deterministic backfill from the
        # legacy source and category columns.
        if start_version < 24:
            self._ensure_column(
                "facts", "memory_kind", "TEXT NOT NULL DEFAULT 'knowledge'"
            )
            self._ensure_column(
                "facts", "provenance_kind", "TEXT NOT NULL DEFAULT 'turn'"
            )
            self._ensure_column("facts", "source_span_start", "INTEGER")
            self._ensure_column("facts", "source_span_end", "INTEGER")
            self._ensure_column(
                "facts", "derived_from", "TEXT NOT NULL DEFAULT '[]'"
            )
            self._ensure_column(
                "observations", "memory_kind", "TEXT NOT NULL DEFAULT ''"
            )
            self._conn.execute(
                "UPDATE facts SET provenance_kind = 'document' "
                "WHERE source IN ('builtin-memory','builtin-import')"
            )
            self._conn.execute(
                "UPDATE facts SET provenance_kind = 'upsert' "
                "WHERE source IN ('cli','review-merge','restore','backfill','user')"
            )
            self._conn.execute(
                "UPDATE facts SET memory_kind = 'instruction' "
                "WHERE category = 'user_pref'"
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_facts_kind "
                "ON facts (memory_kind, valid_to)"
            )
            self._conn.execute(
                "INSERT OR IGNORE INTO schema_migrations (version, applied_at) "
                "VALUES (?, ?)",
                (24, utc_now()),
            )
        self._conn.execute(
            "INSERT OR REPLACE INTO meta (key, value) VALUES ('schema_version', ?)",
            (str(SCHEMA_VERSION),),
        )
        self._conn.execute(f"PRAGMA user_version={SCHEMA_VERSION}")

    def _rebuild_fact_links_v19(self) -> None:
        row = self._conn.execute(
            "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'fact_links'"
        ).fetchone()
        if row is None:
            return
        table_sql = str(row["sql"] or "")
        if not re.search(r"UNIQUE\s*\(\s*source_fact_id", table_sql, re.IGNORECASE):
            self._conn.execute(
                "CREATE UNIQUE INDEX IF NOT EXISTS idx_fact_links_active_unique "
                "ON fact_links (source_fact_id, target_fact_id, relation) "
                "WHERE valid_to IS NULL"
            )
            return
        self._conn.execute("DROP TABLE IF EXISTS fact_links_v19")
        self._conn.execute(
            """
            CREATE TABLE fact_links_v19 (
                id                    INTEGER PRIMARY KEY AUTOINCREMENT,
                source_fact_id        INTEGER NOT NULL,
                target_fact_id        INTEGER NOT NULL,
                relation              TEXT NOT NULL,
                weight                REAL NOT NULL DEFAULT 0.5,
                confidence            REAL NOT NULL DEFAULT 0.5,
                origin                TEXT NOT NULL DEFAULT 'manual',
                peer_id               TEXT NOT NULL,
                workspace_id          TEXT NOT NULL,
                scope_id              TEXT NOT NULL,
                valid_from            TEXT NOT NULL,
                valid_to              TEXT,
                recorded_at           TEXT NOT NULL,
                superseded_at         TEXT,
                created_at            TEXT NOT NULL,
                updated_at            TEXT NOT NULL,
                last_reinforced_at    TEXT,
                reinforcement_count   INTEGER NOT NULL DEFAULT 0,
                reason                TEXT
            )
            """
        )
        self._conn.execute(
            """
            INSERT INTO fact_links_v19 (
                id, source_fact_id, target_fact_id, relation, weight, confidence,
                origin, peer_id, workspace_id, scope_id, valid_from, valid_to,
                recorded_at, superseded_at, created_at, updated_at,
                last_reinforced_at, reinforcement_count, reason
            )
            SELECT
                id, source_fact_id, target_fact_id, relation, weight, confidence,
                origin, peer_id, workspace_id, scope_id, valid_from, valid_to,
                recorded_at, superseded_at, created_at, updated_at,
                last_reinforced_at, reinforcement_count, reason
            FROM fact_links
            """
        )
        self._conn.execute("DROP TABLE fact_links")
        self._conn.execute("ALTER TABLE fact_links_v19 RENAME TO fact_links")
        self._conn.execute(
            "CREATE UNIQUE INDEX IF NOT EXISTS idx_fact_links_active_unique "
            "ON fact_links (source_fact_id, target_fact_id, relation) "
            "WHERE valid_to IS NULL"
        )
        self._conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_fact_links_source "
            "ON fact_links (source_fact_id, valid_to)"
        )
        self._conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_fact_links_target "
            "ON fact_links (target_fact_id, valid_to)"
        )
        self._conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_fact_links_scope "
            "ON fact_links (scope_id, valid_to)"
        )
        self._conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_fact_links_relation "
            "ON fact_links (relation, valid_to)"
        )

    def _table_exists(self, table: str) -> bool:
        row = self._conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table' AND name = ?",
            (table,),
        ).fetchone()
        return row is not None

    def _ensure_column(self, table: str, column: str, definition: str) -> None:
        table_name = _safe_sql_identifier(table, kind="table")
        column_name = _safe_sql_identifier(column, kind="column")
        columns = {
            str(row["name"])
            for row in self._conn.execute(
                f"PRAGMA table_info({table_name})"
            ).fetchall()
        }
        if column_name not in columns:
            self._conn.execute(
                f"ALTER TABLE {table_name} ADD COLUMN {column_name} {definition}"
            )

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def __enter__(self) -> "MemoryStore":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def quick_check(self) -> str:
        with self._lock:
            row = self._conn.execute("PRAGMA quick_check").fetchone()
        return str(row[0]) if row else "unknown"

    def schema_version(self) -> int:
        with self._lock:
            row = self._conn.execute("PRAGMA user_version").fetchone()
        return int(row[0]) if row else 0
