"""Phase E: TUI evolution config wiring, review triage, and health counters."""

from __future__ import annotations

import contextlib
import io
import json
import sys
import tempfile
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.store import MemoryStore  # noqa: E402
from tui import cli as tui_cli  # noqa: E402
from tui.data import MemoryTUI, smoke_test  # noqa: E402

try:
    from tui.app import MemoryTUIApp
    from tui.widgets.detail import DetailPane

    TEXTUAL_AVAILABLE = True
except ImportError:
    TEXTUAL_AVAILABLE = False


def _evolve_jobs(store: MemoryStore) -> list[dict]:
    rows = store._conn.execute(
        "SELECT payload, status FROM jobs WHERE kind = 'evolve_fact' ORDER BY id"
    ).fetchall()
    return [
        {"payload": json.loads(row["payload"]), "status": row["status"]}
        for row in rows
    ]


def _pane_text(pane: object) -> str:
    for attribute in ("renderable", "content"):
        value = getattr(pane, attribute, None)
        if value is not None:
            return str(value)
    return ""


class TUIEvolutionConfigTests(unittest.TestCase):
    def test_tui_add_and_edit_queue_one_job_by_default(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-tui-e-add-") as tmp:
            home = Path(tmp)
            db_path = home / "tui.db"
            model = MemoryTUI(db_path, home=home)
            try:
                added = model.add_fact("TUI evolution add fact", "general")
                self.assertEqual(added["status"], "created")
                jobs = _evolve_jobs(model.store)
                self.assertEqual(len(jobs), 1)
                self.assertEqual(
                    int(jobs[0]["payload"]["fact_id"]), int(added["id"])
                )
                self.assertEqual(jobs[0]["payload"]["source_session_id"], "")
                added_fact = model.store.get_fact(int(added["id"]))
                self.assertEqual(
                    jobs[0]["payload"]["scope"],
                    str((added_fact or {}).get("scope_id") or ""),
                )
                self.assertEqual(
                    model.store._conn.execute(
                        "SELECT COUNT(*) FROM fact_links"
                    ).fetchone()[0],
                    0,
                )
                model.refresh()
                model.fact_index = next(
                    index
                    for index, row in enumerate(model.fact_rows)
                    if int(row["id"]) == int(added["id"])
                )
                edited = model.edit_selected("TUI evolution add fact edited")
                self.assertEqual(edited["status"], "superseded")
                jobs = _evolve_jobs(model.store)
                self.assertEqual(len(jobs), 2)
                self.assertEqual(
                    int(jobs[1]["payload"]["fact_id"]), int(edited["id"])
                )
                self.assertEqual(jobs[1]["payload"]["source_session_id"], "")
                edited_fact = model.store.get_fact(int(edited["id"]))
                self.assertEqual(
                    jobs[1]["payload"]["scope"],
                    str((edited_fact or {}).get("scope_id") or ""),
                )
                self.assertEqual(len(model.store.list_active_facts(limit=20)), 1)
            finally:
                model.close()

    def test_tui_add_and_edit_honor_disabled_config(self) -> None:
        for label, use_file in (("explicit", False), ("file", True)):
            with self.subTest(source=label), tempfile.TemporaryDirectory(
                prefix="lm-tui-e-disabled-"
            ) as tmp:
                home = Path(tmp)
                if use_file:
                    (home / "local_memory.json").write_text(
                        json.dumps({"proactive_evolution_enabled": False}),
                        encoding="utf-8",
                    )
                    model = MemoryTUI(home / "tui.db", home=home)
                else:
                    model = MemoryTUI(
                        home / "tui.db",
                        home=home,
                        config={"proactive_evolution_enabled": False},
                    )
                try:
                    self.assertFalse(
                        model.config["proactive_evolution_enabled"]
                    )
                    added = model.add_fact("Disabled TUI evolution add")
                    self.assertEqual(added["status"], "created")
                    model.refresh()
                    model.fact_index = next(
                        index
                        for index, row in enumerate(model.fact_rows)
                        if int(row["id"]) == int(added["id"])
                    )
                    edited = model.edit_selected("Disabled TUI evolution edit")
                    self.assertEqual(edited["status"], "superseded")
                    self.assertEqual(_evolve_jobs(model.store), [])
                finally:
                    model.close()

    def test_tui_edit_pinned_fact_skips_evolution(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-tui-e-pinned-") as tmp:
            home = Path(tmp)
            db_path = home / "tui.db"
            store = MemoryStore(db_path)
            pinned = store.add_fact(
                "Pinned TUI rule", category="user_pref", pinned=True
            )
            store.close()
            model = MemoryTUI(db_path, home=home)
            try:
                model.refresh()
                model.fact_index = next(
                    index
                    for index, row in enumerate(model.fact_rows)
                    if int(row["id"]) == int(pinned["id"])
                )
                edited = model.edit_selected("Pinned TUI rule edited")
                self.assertEqual(edited["status"], "superseded")
                self.assertTrue(edited["pinned"])
                self.assertEqual(_evolve_jobs(model.store), [])
            finally:
                model.close()

    def test_smoke_helper_and_cli_honor_config(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-tui-e-smoke-") as tmp:
            base = Path(tmp)
            disabled_db = base / "disabled.db"
            result = smoke_test(
                disabled_db,
                config={"proactive_evolution_enabled": False},
            )
            self.assertEqual(result["status"], "ok")
            store = MemoryStore(disabled_db)
            try:
                self.assertEqual(_evolve_jobs(store), [])
            finally:
                store.close()

            enabled_db = base / "enabled.db"
            result = smoke_test(enabled_db)
            self.assertEqual(result["status"], "ok")
            store = MemoryStore(enabled_db)
            try:
                jobs = _evolve_jobs(store)
                self.assertEqual(len(jobs), 4)
                fact_ids = {
                    int(row["id"]) for row in store.list_active_facts(limit=20)
                }
                job_ids = {
                    int(job["payload"]["fact_id"]) for job in jobs
                }
                self.assertEqual(len(job_ids), 4)
                self.assertEqual(len(fact_ids), 3)
                self.assertTrue(fact_ids.issubset(job_ids))
                self.assertTrue(all(job["status"] == "queued" for job in jobs))
            finally:
                store.close()

            home = base / "home"
            home.mkdir()
            (home / "local_memory.json").write_text(
                json.dumps({"proactive_evolution_enabled": False}),
                encoding="utf-8",
            )
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                code = tui_cli.main(["--smoke-test", "--home", str(home)])
            self.assertEqual(code, 0)
            self.assertEqual(json.loads(out.getvalue())["status"], "ok")
            store = MemoryStore(home / "local_memory.db")
            try:
                self.assertEqual(_evolve_jobs(store), [])
            finally:
                store.close()

    def test_tui_approve_observation_honors_disabled_config(self) -> None:
        for enabled, expected in ((True, 1), (False, 0)):
            with self.subTest(enabled=enabled), tempfile.TemporaryDirectory(
                prefix="lm-tui-e-approve-"
            ) as tmp:
                home = Path(tmp)
                db_path = home / "tui.db"
                store = MemoryStore(db_path)
                observation = store.add_observation(
                    "s1", "TUI approval observation fact", confidence=0.9
                )
                store.close()
                model = MemoryTUI(
                    db_path,
                    home=home,
                    config={"proactive_evolution_enabled": enabled},
                )
                try:
                    model.pending_index = next(
                        index
                        for index, row in enumerate(model.pending_rows)
                        if row.get("_kind") == "observation"
                        and int(row["id"]) == int(observation["id"])
                    )
                    result = model.approve_pending(model.selected_pending())
                    self.assertEqual(result["status"], "created")
                    self.assertEqual(len(_evolve_jobs(model.store)), expected)
                finally:
                    model.close()

    def test_tui_promote_lesson_honors_disabled_config(self) -> None:
        for enabled, expected in ((True, 1), (False, 0)):
            with self.subTest(enabled=enabled), tempfile.TemporaryDirectory(
                prefix="lm-tui-e-promote-"
            ) as tmp:
                home = Path(tmp)
                db_path = home / "tui.db"
                store = MemoryStore(db_path)
                lesson = store.add_session_learning(
                    session_id="s1",
                    text="TUI promoted lesson fact",
                    content_hash="tui-promoted-lesson",
                    watermark="wm-tui-promote",
                )
                store.close()
                model = MemoryTUI(
                    db_path,
                    home=home,
                    config={"proactive_evolution_enabled": enabled},
                )
                try:
                    model.pending_index = next(
                        index
                        for index, row in enumerate(model.pending_rows)
                        if row.get("_kind") == "lesson"
                        and int(row["id"]) == int(lesson["id"])
                    )
                    result = model.approve_pending(model.selected_pending())
                    self.assertEqual(result["status"], "durable")
                    self.assertEqual(len(_evolve_jobs(model.store)), expected)
                finally:
                    model.close()

    def test_tui_review_actions_honor_disabled_config(self) -> None:
        for action, enabled, expected in (
            ("approve", True, 1),
            ("approve", False, 0),
        ):
            with self.subTest(
                action=action, enabled=enabled
            ), tempfile.TemporaryDirectory(
                prefix="lm-tui-e-review-action-"
            ) as tmp:
                home = Path(tmp)
                db_path = home / "tui.db"
                store = MemoryStore(db_path)
                observation = store.add_observation(
                    "s1", "TUI review action observation fact", confidence=0.9
                )
                store.close()
                model = MemoryTUI(
                    db_path,
                    home=home,
                    config={"proactive_evolution_enabled": enabled},
                )
                try:
                    model.load_review(force=True)
                    model.review_index = next(
                        index
                        for index, item in enumerate(model.review_items)
                        if item.get("kind") == "pending"
                        and item.get("subkind") == "observation"
                        and int((item.get("pending") or {}).get("id") or 0)
                        == int(observation["id"])
                    )
                    result = model.review_action(action)
                    self.assertEqual(result["status"], "approved")
                    self.assertEqual(len(_evolve_jobs(model.store)), expected)
                finally:
                    model.close()

        with tempfile.TemporaryDirectory(prefix="lm-tui-e-review-reject-") as tmp:
            home = Path(tmp)
            db_path = home / "tui.db"
            store = MemoryStore(db_path)
            observation = store.add_observation(
                "s1", "TUI review rejected observation", confidence=0.9
            )
            store.close()
            model = MemoryTUI(db_path, home=home)
            try:
                model.load_review(force=True)
                model.review_index = next(
                    index
                    for index, item in enumerate(model.review_items)
                    if item.get("kind") == "pending"
                    and int((item.get("pending") or {}).get("id") or 0)
                    == int(observation["id"])
                )
                result = model.review_action("reject")
                self.assertEqual(result["status"], "rejected")
                self.assertEqual(_evolve_jobs(model.store), [])
            finally:
                model.close()

    def test_model_uses_custom_config_path_and_merges_override(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-tui-e-config-path-") as tmp:
            root = Path(tmp)
            home = root / "home"
            home.mkdir()
            (home / "local_memory.json").write_text(
                json.dumps(
                    {
                        "prefetch_char_limit": 1111,
                        "proactive_evolution_enabled": True,
                    }
                ),
                encoding="utf-8",
            )
            custom = root / "custom.json"
            custom.write_text(
                json.dumps(
                    {
                        "prefetch_char_limit": 2222,
                        "proactive_evolution_enabled": False,
                    }
                ),
                encoding="utf-8",
            )
            model = MemoryTUI(home / "custom.db", home=home, config_path=custom)
            try:
                self.assertEqual(model.config["prefetch_char_limit"], 2222)
                self.assertFalse(
                    model.config["proactive_evolution_enabled"]
                )
                model.add_fact("Custom config path fact")
                self.assertEqual(_evolve_jobs(model.store), [])
            finally:
                model.close()

            model = MemoryTUI(
                home / "override.db",
                home=home,
                config_path=custom,
                config={"proactive_evolution_enabled": True},
            )
            try:
                self.assertEqual(model.config["prefetch_char_limit"], 2222)
                self.assertTrue(model.config["proactive_evolution_enabled"])
                model.add_fact("Override config fact")
                self.assertEqual(len(_evolve_jobs(model.store)), 1)
            finally:
                model.close()

    def test_tui_review_200_row_cap_remains_unchanged(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-tui-e-cap-") as tmp:
            db_path = Path(tmp) / "tui.db"
            store = MemoryStore(db_path)
            for index in range(201):
                store.add_observation(
                    "s", f"Pending TUI cap observation {index}"
                )
            store.close()
            model = MemoryTUI(db_path)
            try:
                queue = model.load_review(force=True)
                self.assertEqual(len(model.review_items), 200)
                self.assertEqual(len(model.pending_rows), 200)
                self.assertEqual(
                    queue["coverage"]["pending"],
                    {"shown": 200, "total": 201},
                )
                self.assertTrue(model.review_coverage["partial"])
                self.assertEqual(queue["limits"]["item_limit"], 200)
                self.assertGreaterEqual(queue["limits"]["max_pairs"], 2000)
                self.assertEqual(_evolve_jobs(model.store), [])
            finally:
                model.close()


@unittest.skipUnless(TEXTUAL_AVAILABLE, "textual is not installed")
class TUIReviewDetailPhaseETests(unittest.TestCase):
    def test_review_detail_shows_triage_and_duplicate_target(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-tui-e-detail-") as tmp:
            home = Path(tmp)
            db_path = home / "tui.db"
            store = MemoryStore(db_path)
            active = store.add_fact("TUI duplicate target fact", category="tool")
            duplicate = store.add_observation(
                "s1",
                "TUI duplicate target fact",
                type="tool",
                confidence=0.9,
            )
            target = store.add_fact(
                "TUI stale target fact", category="project"
            )
            stale = store.add_observation(
                "s1",
                "TUI stale annotation observation",
                type="project",
                confidence=0.9,
                conflicts_with=int(target["id"]),
                conflict_reason="similar",
            )
            store.supersede_fact(
                int(target["id"]),
                int(
                    store.add_fact(
                        "TUI stale replacement fact", category="project"
                    )["id"]
                ),
            )
            store.close()
            model = MemoryTUI(db_path, home=home)
            try:
                model.load_review(force=True)
                pane = DetailPane()
                dup_item = next(
                    item
                    for item in model.review_items
                    if item.get("kind") == "pending"
                    and int((item.get("pending") or {}).get("id") or 0)
                    == int(duplicate["id"])
                )
                self.assertEqual(
                    dup_item.get("triage_group"), "exact_duplicate"
                )
                self.assertEqual(
                    dup_item.get("classification"), "exact_duplicate"
                )
                self.assertEqual(
                    int(dup_item.get("duplicate_fact_id") or 0),
                    int(active["id"]),
                )
                pane.show_review(dup_item, coverage=model.review_coverage)
                text = _pane_text(pane)
                self.assertIn("triage_group: exact_duplicate", text)
                self.assertIn("classification: exact_duplicate", text)
                self.assertIn(
                    f"exact duplicate of fact #{int(active['id'])}", text
                )
                self.assertIn("actions:  approve, reject", text)
                self.assertIn("TUI duplicate target fact", text)

                stale_item = next(
                    item
                    for item in model.review_items
                    if item.get("kind") == "pending"
                    and int((item.get("pending") or {}).get("id") or 0)
                    == int(stale["id"])
                )
                self.assertEqual(
                    stale_item.get("triage_group"), "stale_annotation"
                )
                pane.show_review(stale_item)
                stale_text = _pane_text(pane)
                self.assertIn(
                    "triage_group: stale_annotation", stale_text
                )
                self.assertIn(
                    "classification: stale_annotation", stale_text
                )
                self.assertIn("actions:  approve, reject", stale_text)
                self.assertNotIn("exact duplicate of fact #", stale_text)
            finally:
                model.close()

    def test_review_detail_empty_and_partial_states_unchanged(self) -> None:
        pane = DetailPane()
        pane.show_review(None, coverage={"partial": False})
        self.assertEqual(_pane_text(pane), "Review queue is clear.")
        pane.show_review(
            None,
            coverage={
                "facts": {"shown": 500, "total": 501},
                "pending": {"shown": 0, "total": 0},
                "lessons": {"shown": 0, "total": 0},
                "pairs": {"scanned": 3, "total": 10},
                "partial": True,
            },
        )
        text = _pane_text(pane)
        self.assertIn("scanned subset", text)
        self.assertIn("facts 500/501", text)
        self.assertIn("partial", text)


@unittest.skipUnless(TEXTUAL_AVAILABLE, "textual is not installed")
class TUIHealthDetailPhaseETests(unittest.TestCase):
    def test_health_detail_renders_evolution_section(self) -> None:
        pane = DetailPane()
        stats = {
            "quick_check": "ok",
            "schema_version": 23,
            "facts_active": 3,
            "facts_total": 4,
            "events": 5,
            "session_summaries": 6,
            "observations_candidate": 1,
            "session_learnings": {"candidate": 2},
            "job_health": {
                "queued": 9,
                "running": 8,
                "done": 7,
                "failed": 6,
                "stale_running": 9,
                "evolve_fact": {
                    "queued": 1,
                    "running": 2,
                    "done": 3,
                    "failed": 4,
                },
            },
            "evolution": {
                "jobs": {
                    "queued": 1,
                    "running": 2,
                    "done": 3,
                    "failed": 4,
                },
                "links_by_relation": {
                    "related": 1,
                    "refines": 2,
                    "supports": 0,
                    "mitigates": 0,
                },
                "facts_with_history": 5,
                "latest_at": "2026-12-16T05:10:46+00:00",
                "latest_history_at": "2026-12-16T05:10:46+00:00",
                "latest_job_finished_at": "2026-12-16T05:11:00+00:00",
            },
            "backup": {
                "count": 2,
                "latest": "backup.db",
                "checksum_status": "ok",
                "sha256": "abc",
            },
        }
        pane.show_health(stats)
        text = _pane_text(pane)
        self.assertIn("quick_check:  ok", text)
        self.assertIn("facts:        3 active / 4 total", text)
        self.assertIn("Jobs", text)
        self.assertIn("  queued:     9", text)
        self.assertIn("Backups", text)
        self.assertIn("Evolution", text)
        self.assertIn(
            "queued 1 · running 2 · done 3 · failed 4", text
        )
        self.assertIn("links:              3 total", text)
        self.assertIn("related 1", text)
        self.assertIn("refines 2", text)
        self.assertIn("facts_with_history: 5", text)
        self.assertIn("latest:             2026-12-16 05:10", text)
        self.assertIn("checksum:   ok", text)

    def test_health_detail_missing_keys_and_job_fallback(self) -> None:
        pane = DetailPane()
        pane.show_health({"quick_check": "ok"})
        text = _pane_text(pane)
        self.assertIn("quick_check:  ok", text)
        self.assertIn("Evolution", text)
        self.assertIn(
            "queued - · running - · done - · failed -", text
        )
        self.assertIn("links:              -", text)
        self.assertIn("facts_with_history: -", text)
        self.assertIn("latest:             -", text)

        pane.show_health(
            {
                "quick_check": "ok",
                "job_health": {
                    "evolve_fact": {
                        "queued": 2,
                        "running": 0,
                        "done": 1,
                        "failed": 0,
                    }
                },
            }
        )
        text = _pane_text(pane)
        self.assertIn(
            "queued 2 · running 0 · done 1 · failed 0", text
        )
        self.assertIn("links:              -", text)
        self.assertIn("facts_with_history: -", text)
        self.assertIn("latest:             -", text)

    def test_health_snapshot_includes_evolution_for_detail(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-tui-e-health-") as tmp:
            home = Path(tmp)
            db_path = home / "tui.db"
            store = MemoryStore(db_path)
            fact = store.add_fact(
                "TUI health evolution fact", evolution_config={}
            )
            store.close()
            model = MemoryTUI(db_path, home=home)
            try:
                stats = model.health_snapshot()
                self.assertEqual(stats["evolution"]["jobs"]["queued"], 1)
                self.assertEqual(
                    stats["job_health"]["evolve_fact"]["queued"], 1
                )
                self.assertEqual(
                    stats["evolution"]["facts_with_history"], 0
                )
                pane = DetailPane()
                pane.show_health(stats)
                text = _pane_text(pane)
                self.assertIn("Evolution", text)
                self.assertIn(
                    "queued 1 · running 0 · done 0 · failed 0", text
                )
                self.assertIn("facts_with_history: 0", text)
                self.assertIn("links:", text)
                # Sanity: the fact itself is real and active.
                self.assertIsNotNone(
                    model.store.get_fact(int(fact["id"]))
                )
            finally:
                model.close()


@unittest.skipUnless(TEXTUAL_AVAILABLE, "textual is not installed")
class TUIAppConfigPhaseETests(unittest.IsolatedAsyncioTestCase):
    async def _wait_until(self, pilot, predicate, *, timeout: float = 5.0) -> None:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if predicate():
                return
            await pilot.pause(0.05)
        self.assertTrue(predicate(), "Textual state did not settle before timeout")

    async def test_app_custom_config_path_syncs_model_and_runtime(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-tui-e-app-") as tmp:
            root = Path(tmp)
            home = root / "home"
            home.mkdir()
            custom = root / "custom.json"
            custom.write_text(
                json.dumps(
                    {
                        "proactive_evolution_enabled": False,
                        "prefetch_char_limit": 1234,
                    }
                ),
                encoding="utf-8",
            )
            app = MemoryTUIApp(
                home / "tui.db",
                home=home,
                config_path=custom,
            )
            async with app.run_test(size=(100, 32)) as pilot:
                await self._wait_until(pilot, lambda: app._snapshot_ready)
                self.assertFalse(
                    app.model.config["proactive_evolution_enabled"]
                )
                self.assertFalse(
                    app._runtime_config["proactive_evolution_enabled"]
                )
                self.assertEqual(app.model.config["prefetch_char_limit"], 1234)
                self.assertEqual(app._runtime_config["prefetch_char_limit"], 1234)
                self.assertEqual(app._preview_char_limit, 1234)
                app.model.add_fact("TUI app custom config fact")
                self.assertEqual(_evolve_jobs(app.model.store), [])
                await pilot.press("ctrl+c")
                await self._wait_until(pilot, lambda: not app.is_running)

    async def test_app_explicit_runtime_config_honors_disabled_evolution(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-tui-e-app-runtime-") as tmp:
            home = Path(tmp)
            app = MemoryTUIApp(
                home / "tui.db",
                home=home,
                config={"proactive_evolution_enabled": False},
            )
            async with app.run_test(size=(100, 32)) as pilot:
                await self._wait_until(pilot, lambda: app._snapshot_ready)
                self.assertFalse(
                    app.model.config["proactive_evolution_enabled"]
                )
                self.assertFalse(
                    app._runtime_config["proactive_evolution_enabled"]
                )
                app.model.add_fact("TUI app runtime config fact")
                self.assertEqual(_evolve_jobs(app.model.store), [])
                await pilot.press("ctrl+c")
                await self._wait_until(pilot, lambda: not app.is_running)


if __name__ == "__main__":
    unittest.main()
