import json
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from test_v119_scopes import ScopeContext, _load_provider_module, _provider

from core.maintenance import inspect_backup
from core.sessions import SessionRecall
from core.store import SCHEMA_VERSION, MemoryStore, PinnedFactError


class IsolatedScopeBoundaryTests(unittest.TestCase):
    def test_isolated_duplicate_does_not_reinforce_visible_global_fact(self) -> None:
        module = _load_provider_module()
        with tempfile.TemporaryDirectory(prefix="lm-security-dup-") as tmp:
            store = MemoryStore(Path(tmp) / "memory.db")
            try:
                shared = store.add_fact(
                    "shared duplicate memory", scope_id=""
                )
                before = store.get_fact(int(shared["id"]))
                self.assertIsNotNone(before)
                provider = _provider(
                    module, store, config={"conflict_detection": False}
                )
                provider._configure_session_scopes(
                    {
                        "platform": "subagent",
                        "agent_context": "subagent",
                        "session_title": "Researcher",
                    },
                    ScopeContext("git:alpha-12345678", None, "git"),
                    "",
                    "sess-1",
                )
                payload = json.loads(
                    provider._tool_add({"text": "shared duplicate memory"})
                )
                self.assertTrue(payload.get("ok"), payload)
                self.assertNotEqual(
                    int(payload.get("id") or 0), int(shared["id"])
                )
                after = store.get_fact(int(shared["id"]))
                self.assertEqual(
                    float(before["importance"]), float(after["importance"])
                )
                own = store._conn.execute(
                    "SELECT scope_id FROM facts WHERE id = ?",
                    (int(payload["id"]),),
                ).fetchone()
                self.assertIsNotNone(own)
                self.assertEqual(str(own["scope_id"]), "agent:Researcher")
            finally:
                store.close()

    def test_isolated_session_cannot_widen_or_mutate_outside_scope(self) -> None:
        module = _load_provider_module()
        with tempfile.TemporaryDirectory(prefix="lm-security-scope-") as tmp:
            store = MemoryStore(Path(tmp) / "memory.db")
            try:
                global_row = store.add_fact(
                    "zebrafish global preference",
                    category="user_pref",
                    scope_id="",
                )
                project_row = store.add_fact(
                    "zebrafish project fact",
                    category="project",
                    scope_id="git:alpha-12345678",
                )
                own_row = store.add_fact(
                    "zebrafish agent fact",
                    category="general",
                    scope_id="agent:Researcher",
                )
                other_row = store.add_fact(
                    "zebrafish sibling project fact",
                    category="project",
                    scope_id="git:beta-12345678",
                )
                provider = _provider(module, store)
                provider._configure_session_scopes(
                    {
                        "platform": "subagent",
                        "agent_context": "subagent",
                        "session_title": "Researcher",
                    },
                    ScopeContext("git:alpha-12345678", None, "git"),
                    "",
                    "sess-1",
                )
                allowed_ids = {
                    int(global_row["id"]),
                    int(project_row["id"]),
                    int(own_row["id"]),
                }
                for tool in (
                    lambda: provider._tool_search(
                        {"query": "zebrafish", "all_scopes": True}
                    ),
                    lambda: provider._tool_list({"all_scopes": True}),
                ):
                    payload = json.loads(tool())
                    ids = {int(row["id"]) for row in payload["results"]}
                    self.assertTrue(ids.issubset(allowed_ids), ids)
                    self.assertNotIn(int(other_row["id"]), ids)
                outside_search = json.loads(
                    provider._tool_search(
                        {"query": "zebrafish", "scope_id": "git:beta-12345678"}
                    )
                )
                self.assertEqual(outside_search["count"], 0)
                self.assertEqual(
                    provider._read_scope_kwargs(all_scopes=True)["scope_ids"],
                    ["", "git:alpha-12345678", "agent:Researcher"],
                )
                with self.assertRaises(ValueError):
                    provider._write_scope(
                        "project", explicit_scope="git:beta-12345678"
                    )

                update_outside = json.loads(
                    provider._tool_update(
                        {"fact_id": own_row["id"], "text": "changed", "scope_id": "git:beta-12345678"}
                    )
                )
                self.assertEqual(update_outside["error_code"], "SCOPE_ISOLATED")
                update_sibling = json.loads(
                    provider._tool_update(
                        {"fact_id": other_row["id"], "text": "changed"}
                    )
                )
                self.assertEqual(update_sibling["ok"], False)
                forget_global = json.loads(
                    provider._tool_forget({"fact_id": global_row["id"]})
                )
                self.assertEqual(forget_global["ok"], False)
                self.assertIsNotNone(store.get_fact(int(global_row["id"])))
                inspect_sibling = json.loads(
                    provider._tool_inspect_fact({"fact_id": other_row["id"]})
                )
                self.assertIn("error", inspect_sibling)
                self.assertNotIn("fact", inspect_sibling)
                inspect_own = json.loads(
                    provider._tool_inspect_fact({"fact_id": own_row["id"]})
                )
                self.assertEqual(inspect_own["ok"], True)
            finally:
                store.close()


class HandlerScopeAndPeerTests(unittest.TestCase):
    def test_lineage_and_observation_handlers_respect_owner_filters(self) -> None:
        module = _load_provider_module()
        with tempfile.TemporaryDirectory(prefix="lm-security-handlers-") as tmp:
            store = MemoryStore(Path(tmp) / "memory.db")
            try:
                visible = store.add_fact(
                    "visible lineage fact",
                    scope_id="git:alpha-12345678",
                )
                hidden = store.add_fact(
                    "hidden lineage fact",
                    scope_id="git:beta-12345678",
                )
                other_peer = store.add_fact(
                    "other peer fact",
                    peer_id="other-peer",
                    scope_id="git:alpha-12345678",
                )
                provider = _provider(module, store)
                read_scope = {"scope_ids": ["", "git:alpha-12345678"]}
                lineage = store.fact_lineage(
                    int(hidden["id"]),
                    peer_id="local-user",
                    workspace_id="hermes",
                    **read_scope,
                )
                self.assertIsNone(lineage["fact"])
                peer_lineage = store.fact_lineage(
                    int(other_peer["id"]),
                    peer_id="local-user",
                    workspace_id="hermes",
                    **read_scope,
                )
                self.assertIsNone(peer_lineage["fact"])
                visible_lineage = store.fact_lineage(
                    int(visible["id"]),
                    peer_id="local-user",
                    workspace_id="hermes",
                    **read_scope,
                )
                self.assertEqual(int(visible_lineage["fact"]["id"]), int(visible["id"]))

                hidden_obs = store.add_observation(
                    "sess-other",
                    "candidate outside scope",
                    scope_id="git:beta-12345678",
                )
                other_peer_obs = store.add_observation(
                    "sess-peer",
                    "candidate other peer",
                    peer_id="other-peer",
                    scope_id="git:alpha-12345678",
                )
                visible_obs = store.add_observation(
                    "sess-visible",
                    "candidate inside scope",
                    scope_id="git:alpha-12345678",
                )
                pending = json.loads(
                    provider._tool_pending({})
                )
                pending_ids = {int(row["id"]) for row in pending["results"]}
                self.assertIn(int(visible_obs["id"]), pending_ids)
                self.assertNotIn(int(hidden_obs["id"]), pending_ids)
                self.assertNotIn(int(other_peer_obs["id"]), pending_ids)
                reject_outside = json.loads(
                    provider._tool_reject({"id": int(hidden_obs["id"])})
                )
                self.assertIn("error", reject_outside)
                self.assertEqual(
                    store.get_observation(int(hidden_obs["id"]))["status"],
                    "candidate",
                )
                provider._resolver = object()
                self.assertEqual(
                    provider._approve_one(
                        int(hidden_obs["id"]), read_scope
                    )["status"],
                    "not_found",
                )
                blocked = json.loads(
                    provider.handle_tool_call(
                        "local_memory_approve",
                        {"id": int(hidden_obs["id"])},
                    )
                )
                self.assertIn("not available", blocked["error"])
            finally:
                store.close()


class SessionPurgeScopeTests(unittest.TestCase):
    def test_purge_checks_learning_and_watermark_owners(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-security-purge-learn-") as tmp:
            db_path = Path(tmp) / "memory.db"
            store = MemoryStore(db_path)
            recall = SessionRecall(db_path, store=store)
            try:
                store.add_session_learning(
                    session_id="sess-learning-only",
                    text="learning owned by another peer",
                    content_hash="learning-hash",
                    watermark="wm-1",
                    peer_id="other-peer",
                    workspace_id="other-workspace",
                    scope_id="git:alpha-12345678",
                )
                with self.assertRaisesRegex(
                    ValueError, "outside the current peer scope"
                ):
                    recall.purge_session(
                        "sess-learning-only",
                        peer_id="local-user",
                        workspace_id="hermes",
                        scope_id="git:alpha-12345678",
                    )
                with self.assertRaisesRegex(
                    ValueError, "outside the current workspace scope"
                ):
                    recall.purge_session(
                        "sess-learning-only",
                        peer_id="other-peer",
                        workspace_id="hermes",
                        scope_id="git:alpha-12345678",
                    )
                store.set_session_learning_watermark(
                    "sess-watermark-only",
                    "wm-2",
                    peer_id="other-peer",
                    workspace_id="other-workspace",
                    scope_id="git:alpha-12345678",
                )
                with self.assertRaisesRegex(
                    ValueError, "outside the current peer scope"
                ):
                    recall.purge_session(
                        "sess-watermark-only",
                        peer_id="local-user",
                        workspace_id="hermes",
                        scope_id="git:alpha-12345678",
                    )
            finally:
                recall.close()
                store.close()

    def test_scoped_purge_refuses_unknown_ownership(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-security-purge-owner-unknown-") as tmp:
            db_path = Path(tmp) / "memory.db"
            store = MemoryStore(db_path)
            recall = SessionRecall(db_path, store=store)
            try:
                recall._conn.execute(
                    "CREATE TABLE IF NOT EXISTS session_entities ("
                    "session_id TEXT NOT NULL, entity TEXT NOT NULL, "
                    "weight REAL NOT NULL DEFAULT 1.0, "
                    "PRIMARY KEY (session_id, entity))"
                )
                recall._conn.execute(
                    "INSERT INTO session_entities (session_id, entity, weight) "
                    "VALUES (?, ?, ?)",
                    ("sess-ownerless", "zebra", 1.0),
                )
                recall._conn.commit()
                with self.assertRaisesRegex(
                    ValueError, "ownership cannot be established"
                ):
                    recall.purge_session(
                        "sess-ownerless",
                        peer_id="local-user",
                        workspace_id="hermes",
                        scope_id="git:alpha-12345678",
                    )
            finally:
                recall.close()
                store.close()

    def test_scoped_purge_preview_counts_only_scoped_facts(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-security-purge-preview-") as tmp:
            db_path = Path(tmp) / "memory.db"
            store = MemoryStore(db_path)
            recall = SessionRecall(db_path, store=store)
            try:
                store.archive_turn(
                    "sess-mixed",
                    "mixed fact transcript",
                    "mixed fact reply",
                    scope_id="git:alpha-12345678",
                )
                event_id = int(
                    store._conn.execute(
                        "SELECT MIN(id) FROM events WHERE session_id = ?",
                        ("sess-mixed",),
                    ).fetchone()[0]
                )
                alpha = store.add_fact(
                    "alpha linked fact",
                    source_event_id=event_id,
                    scope_id="git:alpha-12345678",
                )
                beta = store.add_fact(
                    "beta linked fact",
                    source_event_id=event_id,
                    scope_id="git:beta-12345678",
                )
                preview = recall.purge_session(
                    "sess-mixed",
                    include_facts=True,
                    dry_run=True,
                    peer_id="local-user",
                    workspace_id="hermes",
                    scope_id="git:alpha-12345678",
                )
                self.assertEqual(int(preview["facts_deleted"]), 1)
                self.assertEqual(int(preview["facts_fts_deleted"]), 1)
                deleted = recall.purge_session(
                    "sess-mixed",
                    include_facts=True,
                    peer_id="local-user",
                    workspace_id="hermes",
                    scope_id="git:alpha-12345678",
                )
                self.assertEqual(int(deleted["facts_deleted"]), 1)
                self.assertIsNone(store.get_fact(int(alpha["id"])))
                self.assertIsNotNone(store.get_fact(int(beta["id"])))
            finally:
                recall.close()
                store.close()

    def test_purge_session_rejects_outside_scope_and_preserves_rows(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-security-purge-") as tmp:
            db_path = Path(tmp) / "memory.db"
            store = MemoryStore(db_path)
            try:
                store.archive_turn(
                    "sess-outside",
                    "outside scope transcript",
                    "outside scope reply",
                    scope_id="git:beta-12345678",
                )
                recall = SessionRecall(db_path)
                try:
                    with self.assertRaises(ValueError):
                        recall.purge_session(
                            "sess-outside",
                            peer_id="local-user",
                            workspace_id="hermes",
                            scope_ids=["", "git:alpha-12345678"],
                        )
                    result = recall.purge_session(
                        "sess-outside",
                        peer_id="local-user",
                        workspace_id="hermes",
                        scope_ids=["", "git:beta-12345678"],
                    )
                    self.assertTrue(result["session_found"])
                    self.assertEqual(result["events_deleted"], 2)
                finally:
                    recall.close()
            finally:
                store.close()


class OperatorToolScopeTests(unittest.TestCase):
    def _isolated_provider(self, module, store: MemoryStore):
        provider = _provider(module, store)
        provider._configure_session_scopes(
            {
                "platform": "subagent",
                "agent_context": "subagent",
                "session_title": "Researcher",
            },
            ScopeContext("git:alpha-12345678", None, "git"),
            "",
            "sess-1",
        )
        return provider

    def test_feedback_cannot_target_other_scopes(self) -> None:
        module = _load_provider_module()
        with tempfile.TemporaryDirectory(prefix="lm-security-feedback-") as tmp:
            store = MemoryStore(Path(tmp) / "memory.db")
            try:
                hidden = store.add_fact(
                    "hidden feedback fact", scope_id="git:beta-12345678"
                )
                own = store.add_fact(
                    "own feedback fact", scope_id="agent:Researcher"
                )
                provider = self._isolated_provider(module, store)
                blocked = json.loads(
                    provider._tool_feedback(
                        {"fact_id": int(hidden["id"]), "signal": "unhelpful"}
                    )
                )
                self.assertIn("error", blocked)
                count = store._conn.execute(
                    "SELECT COUNT(*) FROM retrieval_feedback WHERE fact_id = ?",
                    (int(hidden["id"]),),
                ).fetchone()[0]
                self.assertEqual(int(count), 0)
                allowed = json.loads(
                    provider._tool_feedback(
                        {"fact_id": int(own["id"]), "signal": "helpful"}
                    )
                )
                self.assertTrue(allowed["ok"])
            finally:
                store.close()

    def test_improve_respects_session_scope_and_isolated_writes(self) -> None:
        module = _load_provider_module()
        with tempfile.TemporaryDirectory(prefix="lm-security-improve-") as tmp:
            db_path = Path(tmp) / "memory.db"
            store = MemoryStore(db_path)
            recall = SessionRecall(db_path, store=store)
            try:
                store.archive_turn(
                    "sess-secret",
                    "Always use zebra protocol for secrets.",
                    "Noted.",
                    scope_id="git:beta-12345678",
                )
                recall.upsert_summary(
                    "sess-secret",
                    "Secret zebra protocol summary.",
                    title="Secret",
                    scope_id="git:beta-12345678",
                )
                store.archive_turn(
                    "sess-parent",
                    "Always use zebra deploy checklist.",
                    "Noted.",
                    scope_id="git:alpha-12345678",
                )
                recall.upsert_summary(
                    "sess-parent",
                    "Parent zebra deploy summary.",
                    title="Parent",
                    scope_id="git:alpha-12345678",
                )
                provider = self._isolated_provider(module, store)
                provider._sessions = recall
                hidden_read = json.loads(
                    provider._tool_improve(
                        {"session": "sess-secret", "dry_run": True}
                    )
                )
                self.assertEqual(hidden_read["runs"], [])
                self.assertNotIn(
                    "zebra", json.dumps(hidden_read).lower()
                )
                before = store._conn.execute(
                    "SELECT COUNT(*) FROM facts WHERE scope_id = ?",
                    ("git:alpha-12345678",),
                ).fetchone()[0]
                parent_write = json.loads(
                    provider._tool_improve(
                        {
                            "session": "sess-parent",
                            "auto_accept": True,
                            "dry_run": False,
                        }
                    )
                )
                self.assertFalse(parent_write["ok"])
                self.assertEqual(
                    parent_write["runs"][0]["status"], "errored"
                )
                self.assertIn(
                    "isolated session can only improve its own scope",
                    parent_write["runs"][0]["reason"],
                )
                after = store._conn.execute(
                    "SELECT COUNT(*) FROM facts WHERE scope_id = ?",
                    ("git:alpha-12345678",),
                ).fetchone()[0]
                self.assertEqual(int(before), int(after))
            finally:
                recall.close()
                store.close()


class BackupSchemaTests(unittest.TestCase):
    def _hostile_backup(self, path: Path, statement: str) -> None:
        conn = sqlite3.connect(path)
        try:
            conn.execute(
                "CREATE TABLE facts (id INTEGER PRIMARY KEY, text TEXT)"
            )
            conn.execute(
                "CREATE TABLE observations (id INTEGER PRIMARY KEY, text TEXT)"
            )
            conn.execute(statement)
            conn.commit()
        finally:
            conn.close()
        from core.hardening import write_checksum

        write_checksum(path)

    def test_backup_with_view_or_unexpected_trigger_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-security-backup-") as tmp:
            for name, statement in (
                ("view.db", "CREATE VIEW evil AS SELECT 1"),
                (
                    "trigger.db",
                    "CREATE TRIGGER evil AFTER INSERT ON facts BEGIN "
                    "DELETE FROM observations; END",
                ),
            ):
                path = Path(tmp) / name
                self._hostile_backup(path, statement)
                report = inspect_backup(path, expected_schema=SCHEMA_VERSION)
                self.assertEqual(report["status"], "unexpected_schema_object")
                self.assertFalse(report["valid"])

    def test_real_backup_still_passes_inspection(self) -> None:
        from core.maintenance import backup_now

        with tempfile.TemporaryDirectory(prefix="lm-security-backup-ok-") as tmp:
            store = MemoryStore(Path(tmp) / "memory.db")
            try:
                store.add_fact("valid backup fact")
                backup_dir = Path(tmp) / "backups"
                result = backup_now(store.db_path, backup_dir)
                report = inspect_backup(
                    result["path"], expected_schema=SCHEMA_VERSION
                )
                self.assertEqual(report["status"], "ok")
                self.assertTrue(report["valid"])
            finally:
                store.close()

    def test_same_name_forged_trigger_is_rejected(self) -> None:
        from core.hardening import write_checksum
        from core.maintenance import backup_now

        with tempfile.TemporaryDirectory(prefix="lm-security-backup-forge-") as tmp:
            store = MemoryStore(Path(tmp) / "memory.db")
            try:
                store.add_fact("valid backup fact")
                result = backup_now(store.db_path, Path(tmp) / "backups")
            finally:
                store.close()
            path = Path(result["path"])
            conn = sqlite3.connect(path)
            try:
                conn.executescript(
                    """
                    DROP TRIGGER facts_ai;
                    CREATE TRIGGER facts_ai AFTER INSERT ON facts BEGIN
                        DELETE FROM observations;
                    END;
                    """
                )
                conn.commit()
            finally:
                conn.close()
            write_checksum(path)
            report = inspect_backup(path, expected_schema=SCHEMA_VERSION)
            self.assertEqual(report["status"], "unexpected_schema_object")
            self.assertFalse(report["valid"])
            self.assertIn("differ from shipped definitions", report["error"])

    def test_scoped_purge_checks_summary_owner(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-security-purge-owner-") as tmp:
            db_path = Path(tmp) / "memory.db"
            store = MemoryStore(db_path)
            recall = SessionRecall(db_path, store=store)
            try:
                recall.upsert_summary(
                    "sess-summary-owner",
                    "summary owned by another peer",
                    title="Other",
                    peer_id="other-peer",
                    workspace_id="other-workspace",
                    scope_id="git:alpha-12345678",
                )
                with self.assertRaisesRegex(
                    ValueError, "outside the current peer scope"
                ):
                    recall.purge_session(
                        "sess-summary-owner",
                        dry_run=True,
                        peer_id="local-user",
                        workspace_id="hermes",
                        scope_id="git:alpha-12345678",
                    )
                with self.assertRaisesRegex(
                    ValueError, "outside the current workspace scope"
                ):
                    recall.purge_session(
                        "sess-summary-owner",
                        dry_run=True,
                        peer_id="other-peer",
                        workspace_id="hermes",
                        scope_id="git:alpha-12345678",
                    )
            finally:
                recall.close()
                store.close()


class PinnedErrorAndNoticeTests(unittest.TestCase):
    def test_pinned_delete_raises_typed_error(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-security-pin-") as tmp:
            store = MemoryStore(Path(tmp) / "memory.db")
            try:
                row = store.add_fact("pinned rule", pinned=True)
                with self.assertRaises(PinnedFactError):
                    store.forget_fact(int(row["id"]), hard=True)
            finally:
                store.close()

    def test_search_and_list_results_carry_untrusted_notice(self) -> None:
        module = _load_provider_module()
        with tempfile.TemporaryDirectory(prefix="lm-security-notice-") as tmp:
            store = MemoryStore(Path(tmp) / "memory.db")
            try:
                store.add_fact("readable notice fact")
                provider = _provider(module, store)
                search_payload = json.loads(
                    provider._tool_search({"query": "readable"})
                )
                list_payload = json.loads(provider._tool_list({}))
                self.assertTrue(search_payload["untrusted_notice"].startswith("[Local Memory]"))
                self.assertEqual(
                    search_payload["untrusted_notice"],
                    list_payload["untrusted_notice"],
                )
            finally:
                store.close()


if __name__ == "__main__":
    unittest.main()
