"""Reliability phase 8: bounded related links and count-or-time maintenance triggers."""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import sys
import tempfile
import threading
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_prefetch import _load_provider_module  # noqa: E402

import core.cli as cli  # noqa: E402
from core.stages import (  # noqa: E402
    record_stage,
    stage_from_consolidation,
    stage_from_dream,
)
from core.store import MemoryStore  # noqa: E402

SCOPE_A = "git:alpha-11111111"
SCOPE_B = "git:beta-22222222"


def _old_stamp(hours: int = 48) -> str:
    return (datetime.now(timezone.utc) - timedelta(hours=hours)).isoformat(
        timespec="seconds"
    )


def _make_provider(module, store: MemoryStore, home: Path, **overrides):
    provider = object.__new__(module.LocalMemoryProvider)
    provider._store = store
    provider._sessions = None
    provider._embedder = None
    provider._embedding_index = None
    provider._config = dict(module.DEFAULT_CONFIG)
    provider._config.update(overrides)
    provider._home = home
    provider._peer_id = "local-user"
    provider._workspace_id = "hermes"
    provider._scope_id = ""
    provider._scope_auto_resolved = False
    provider._active_scope = ""
    provider._isolated_scope = ""
    provider._primary = True
    provider._last_recall_count = 0
    provider._embedding_failures = 0
    provider._embedding_circuit_open_until = 0.0
    provider._embedding_last_error = ""
    provider._embedding_lock = threading.Lock()
    provider._llm = None
    provider._event_scope = lambda: ""
    return provider


def _run_cli(home: Path, *argv: str) -> tuple[int, str, str]:
    parser = argparse.ArgumentParser(prog="hermes")
    subs = parser.add_subparsers()
    local_memory = subs.add_parser("local-memory")
    cli.register_cli(local_memory)
    args = parser.parse_args(["local-memory", *argv])
    stdout, stderr = io.StringIO(), io.StringIO()
    with mock.patch.object(cli, "_home", return_value=home):
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(
            stderr
        ):
            code = args.func(args)
    return code, stdout.getvalue(), stderr.getvalue()


def _jobs(store: MemoryStore, kind: str) -> list[dict]:
    with store._lock:
        rows = [
            dict(row)
            for row in store._conn.execute(
                "SELECT * FROM jobs WHERE kind = ? ORDER BY id", (kind,)
            ).fetchall()
        ]
    for row in rows:
        row["payload"] = json.loads(str(row.get("payload") or "{}"))
    return rows


def _set_meta(store: MemoryStore, key: str, value: str) -> None:
    with store._lock, store._conn:
        store._conn.execute(
            "INSERT OR REPLACE INTO meta (key, value) VALUES (?, ?)",
            (key, value),
        )


def _age_consolidation_run(
    store: MemoryStore, run_id: int, hours: int = 48
) -> None:
    with store._lock, store._conn:
        store._conn.execute(
            "UPDATE consolidation_runs SET started_at = ? WHERE id = ?",
            (_old_stamp(hours), run_id),
        )


class RelatedLinksStoreTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory(prefix="lm-phase8-links-")
        self.home = Path(self.tmp.name)
        self.store = MemoryStore(self.home / "memory.db")

    def tearDown(self) -> None:
        self.store.close()
        self.tmp.cleanup()

    def _fact(self, text: str, *, scope_id: str = "") -> int:
        fact = self.store.add_fact(text, category="project", scope_id=scope_id)
        return int(fact["id"])

    def test_batch_helper_reports_direction_relation_and_snippet(self) -> None:
        first = self._fact("Deploy target is staging")
        second = self._fact("Deploy target uses blue-green")
        third = self._fact("Deploy rollback drill notes")
        self.store.add_link(first, second, relation="supports", weight=0.9)
        self.store.add_link(third, first, relation="related", weight=0.4)

        related = self.store.related_links_for_facts(
            [first, second], limit_per_fact=3
        )
        first_edges = related[first]
        self.assertEqual(len(first_edges), 2)
        self.assertEqual(first_edges[0]["direction"], "outgoing")
        self.assertEqual(first_edges[0]["relation"], "supports")
        self.assertEqual(first_edges[0]["id"], second)
        self.assertIn("blue-green", first_edges[0]["text"])
        second_edges = related[second]
        self.assertEqual(second_edges[0]["direction"], "incoming")
        self.assertEqual(second_edges[0]["id"], first)
        for edge in first_edges:
            self.assertEqual(
                set(edge), {"direction", "relation", "id", "text"}
            )

    def test_batch_helper_matches_per_fact_lookup(self) -> None:
        first = self._fact("Deploy target is staging")
        second = self._fact("Deploy target uses blue-green")
        third = self._fact("Deploy rollback drill notes")
        self.store.add_link(first, second, relation="supports", weight=0.9)
        self.store.add_link(third, first, relation="related", weight=0.4)

        batch = self.store.related_links_for_facts(
            [first, second, third], limit_per_fact=5
        )
        for fact_id in (first, second, third):
            per_fact = self.store.get_fact_links(fact_id)
            expected = {
                (
                    "outgoing"
                    if int(link["source_fact_id"]) == fact_id
                    else "incoming",
                    str(link["relation"]),
                    int(link["neighbor"]["id"]),
                )
                for link in per_fact
            }
            actual = {
                (item["direction"], item["relation"], int(item["id"]))
                for item in batch.get(fact_id, [])
            }
            self.assertEqual(actual, expected)

    def test_batch_helper_caps_and_dedupes(self) -> None:
        anchor = self._fact("Deploy target is staging")
        peers = [self._fact(f"Deploy peer fact {index}") for index in range(7)]
        for index, peer in enumerate(peers):
            self.store.add_link(
                anchor,
                peer,
                relation="related",
                weight=0.2 + index / 100.0,
            )
        related = self.store.related_links_for_facts(
            [anchor], limit_per_fact=5
        )
        edges = related[anchor]
        self.assertEqual(len(edges), 5)
        ids = [item["id"] for item in edges]
        self.assertEqual(len(ids), len(set(ids)))
        # Highest-weight links win.
        self.assertEqual(ids[0], peers[-1])

    def test_batch_helper_truncates_long_snippets(self) -> None:
        anchor = self._fact("Deploy target is staging")
        long_text = "Deploy target background " + ("detail " * 80)
        peer = self._fact(long_text)
        self.store.add_link(anchor, peer, relation="related", weight=0.8)
        edges = self.store.related_links_for_facts(
            [anchor], limit_per_fact=1
        )[anchor]
        self.assertEqual(len(edges), 1)
        self.assertLessEqual(len(edges[0]["text"]), 160)
        self.assertTrue(edges[0]["text"].endswith("..."))

    def test_batch_helper_uses_one_lookup_per_table(self) -> None:
        anchor = self._fact("Deploy target is staging")
        peers = [self._fact(f"Deploy peer fact {index}") for index in range(3)]
        for peer in peers:
            self.store.add_link(anchor, peer, relation="related", weight=0.5)
        statements: list[str] = []
        self.store._conn.set_trace_callback(statements.append)
        try:
            self.store.related_links_for_facts(
                [anchor, *peers], limit_per_fact=2
            )
        finally:
            self.store._conn.set_trace_callback(None)
        selects = [
            statement
            for statement in statements
            if statement.lstrip().upper().startswith("SELECT")
        ]
        # One query for links, one for endpoint owners, one for neighbours.
        self.assertEqual(len(selects), 3)

    def test_inactive_links_and_neighbours_are_excluded(self) -> None:
        anchor = self._fact("Deploy target is staging")
        active = self._fact("Deploy target uses blue-green")
        retired_link_peer = self._fact("Deploy target rollback drill")
        forgotten_peer = self._fact("Deploy target is confidential")
        link = self.store.add_link(
            anchor, retired_link_peer, relation="related", weight=0.6
        )
        self.store.add_link(anchor, active, relation="supports", weight=0.9)
        self.store.add_link(anchor, forgotten_peer, relation="related", weight=0.7)
        self.store.retire_link(int(link["id"]), reason="test")
        self.store.forget_fact(forgotten_peer)

        edges = self.store.related_links_for_facts(
            [anchor], limit_per_fact=5
        )[anchor]
        ids = {item["id"] for item in edges}
        self.assertIn(active, ids)
        self.assertNotIn(retired_link_peer, ids)
        self.assertNotIn(forgotten_peer, ids)

    def test_superseded_neighbour_is_excluded(self) -> None:
        anchor = self._fact("Deploy target is staging")
        superseded = self._fact("Deploy target superseded variant")
        canonical = self._fact("Deploy target canonical variant")
        self.store.add_link(
            anchor, superseded, relation="related", weight=0.8
        )
        with self.store._lock, self.store._conn:
            self.store._conn.execute(
                "UPDATE facts SET superseded_by = ? WHERE id = ?",
                (canonical, superseded),
            )
        edges = self.store.related_links_for_facts(
            [anchor], limit_per_fact=5
        ).get(anchor, [])
        self.assertNotIn(superseded, {item["id"] for item in edges})

    def test_batch_helper_respects_scope_filter(self) -> None:
        anchor = self._fact("Deploy target is staging", scope_id=SCOPE_A)
        peer = self._fact("Deploy target uses blue-green", scope_id=SCOPE_A)
        self.store.add_link(anchor, peer, relation="related", weight=0.8)

        self.assertEqual(
            self.store.related_links_for_facts(
                [anchor], scope_ids=[SCOPE_B]
            ),
            {},
        )
        self.assertTrue(
            self.store.related_links_for_facts(
                [anchor], scope_ids=[SCOPE_A]
            )
        )

    def test_batch_helper_ignores_unknown_fact_ids(self) -> None:
        self.assertEqual(
            self.store.related_links_for_facts([0, -3, 99999]), {}
        )


class RelatedLinksProviderTests(unittest.TestCase):
    def setUp(self) -> None:
        self.module = _load_provider_module()
        self.tmp = tempfile.TemporaryDirectory(prefix="lm-phase8-tool-")
        self.home = Path(self.tmp.name)
        self.store = MemoryStore(self.home / "memory.db")
        self.provider = _make_provider(self.module, self.store, self.home)
        first = self.store.add_fact(
            "Deploy target is staging", category="project"
        )
        second = self.store.add_fact(
            "Deploy target uses blue-green", category="project"
        )
        self.store.add_link(
            int(first["id"]),
            int(second["id"]),
            relation="supports",
            weight=0.9,
        )
        self.first_id = int(first["id"])
        self.second_id = int(second["id"])

    def tearDown(self) -> None:
        self.store.close()
        self.tmp.cleanup()

    def test_default_and_zero_related_limit_keep_the_same_shape(self) -> None:
        default = self.provider._tool_search({"query": "deploy target"})
        explicit = self.provider._tool_search(
            {"query": "deploy target", "related_limit": 0}
        )
        default_payload = json.loads(default)
        explicit_payload = json.loads(explicit)
        self.assertEqual(
            set(default_payload), set(explicit_payload)
        )
        for row in default_payload["results"] + explicit_payload["results"]:
            self.assertNotIn("related", row)
        self.assertEqual(
            [set(row) for row in default_payload["results"]],
            [set(row) for row in explicit_payload["results"]],
        )

    def test_related_limit_attaches_capped_entries(self) -> None:
        payload = json.loads(
            self.provider._tool_search(
                {"query": "deploy target", "related_limit": 3}
            )
        )
        hit = next(
            row for row in payload["results"] if row["id"] == self.first_id
        )
        self.assertEqual(len(hit["related"]), 1)
        edge = hit["related"][0]
        self.assertEqual(edge["direction"], "outgoing")
        self.assertEqual(edge["relation"], "supports")
        self.assertEqual(edge["id"], self.second_id)
        self.assertIn("blue-green", edge["text"])

    def test_related_limit_is_clamped_and_invalid_is_zero(self) -> None:
        clamped = json.loads(
            self.provider._tool_search(
                {"query": "deploy target", "related_limit": 99}
            )
        )
        for row in clamped["results"]:
            self.assertLessEqual(len(row.get("related") or []), 5)
        negative = json.loads(
            self.provider._tool_search(
                {"query": "deploy target", "related_limit": -4}
            )
        )
        for row in negative["results"]:
            self.assertNotIn("related", row)
        invalid = json.loads(
            self.provider._tool_search(
                {"query": "deploy target", "related_limit": "nope"}
            )
        )
        for row in invalid["results"]:
            self.assertNotIn("related", row)

    def test_related_lookup_failure_degrades_silently(self) -> None:
        with mock.patch.object(
            self.store,
            "related_links_for_facts",
            side_effect=RuntimeError("boom"),
        ):
            payload = json.loads(
                self.provider._tool_search(
                    {"query": "deploy target", "related_limit": 2}
                )
            )
        self.assertTrue(payload["ok"])
        for row in payload["results"]:
            self.assertEqual(row.get("related"), [])

    def test_prefetch_never_renders_related_links(self) -> None:
        block = self.provider.prefetch("deploy target")
        self.assertIn("Deploy target", block)
        self.assertNotIn("related", block.lower())
        self.assertNotIn("supports", block.lower())

    def test_tool_schema_declares_related_limit(self) -> None:
        schemas = {
            item["name"]: item
            for item in self.provider._all_tool_schemas()
        }
        schema = schemas["local_memory_search"]["parameters"]["properties"][
            "related_limit"
        ]
        self.assertEqual(schema["type"], "integer")
        self.assertEqual(schema["default"], 0)
        self.assertEqual(schema["minimum"], 0)
        self.assertEqual(schema["maximum"], 5)


class RelatedLinksCliTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory(prefix="lm-phase8-cli-")
        self.home = Path(self.tmp.name)
        store = MemoryStore(self.home / "local_memory.db")
        first = store.add_fact("Deploy target is staging", category="project")
        second = store.add_fact(
            "Deploy target uses blue-green", category="project"
        )
        store.add_link(
            int(first["id"]),
            int(second["id"]),
            relation="supports",
            weight=0.9,
        )
        self.first_id = int(first["id"])
        store.close()

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_cli_search_default_has_no_related_key(self) -> None:
        code, out, err = _run_cli(self.home, "search", "deploy", "--json")
        self.assertEqual(code, 0, err)
        payload = json.loads(out)
        for row in payload["results"]:
            self.assertNotIn("related", row)

    def test_cli_search_related_json_and_human(self) -> None:
        code, out, err = _run_cli(
            self.home, "search", "deploy", "--related", "3", "--json"
        )
        self.assertEqual(code, 0, err)
        payload = json.loads(out)
        hit = next(
            row for row in payload["results"] if row["id"] == self.first_id
        )
        self.assertEqual(hit["related"][0]["id"], hit["related"][0]["id"])
        self.assertEqual(hit["related"][0]["relation"], "supports")
        self.assertEqual(hit["related"][0]["direction"], "outgoing")

        code, human, err = _run_cli(
            self.home, "search", "deploy", "--related", "3"
        )
        self.assertEqual(code, 0, err)
        self.assertIn("supports", human)
        self.assertIn("[2]", human)

    def test_cli_search_related_is_clamped(self) -> None:
        code, out, err = _run_cli(
            self.home, "search", "deploy", "--related", "9", "--json"
        )
        self.assertEqual(code, 0, err)
        for row in json.loads(out)["results"]:
            self.assertLessEqual(len(row.get("related") or []), 5)

        code, out, err = _run_cli(
            self.home, "search", "deploy", "--related", "-2", "--json"
        )
        self.assertEqual(code, 0, err)
        for row in json.loads(out)["results"]:
            self.assertNotIn("related", row)


class MaintenanceTriggerUnitTests(unittest.TestCase):
    def setUp(self) -> None:
        self.module = _load_provider_module()
        self.tmp = tempfile.TemporaryDirectory(prefix="lm-phase8-unit-")
        self.home = Path(self.tmp.name)
        self.store = MemoryStore(self.home / "memory.db")
        self.provider = _make_provider(self.module, self.store, self.home)

    def tearDown(self) -> None:
        self.store.close()
        self.tmp.cleanup()

    def reason(self, **kwargs) -> str:
        values = {
            "pending": 0,
            "threshold": 25,
            "interval_hours": 24.0,
            "last_run_at": "",
        }
        values.update(kwargs)
        return self.provider._maintenance_trigger_reason(**values)

    def test_count_wins_over_a_fresh_interval(self) -> None:
        self.assertEqual(
            self.reason(
                pending=25, threshold=25, last_run_at=_old_stamp(hours=1)
            ),
            "count",
        )

    def test_interval_fires_below_threshold(self) -> None:
        self.assertEqual(
            self.reason(pending=3, threshold=25, last_run_at=_old_stamp()),
            "interval",
        )

    def test_interval_is_not_due_inside_the_window(self) -> None:
        self.assertEqual(
            self.reason(
                pending=3, threshold=25, last_run_at=_old_stamp(hours=1)
            ),
            "",
        )
        self.assertEqual(
            self.reason(
                pending=50, threshold=25, last_run_at=_old_stamp(hours=1)
            ),
            "count",
        )

    def test_idle_skip_when_nothing_new(self) -> None:
        self.assertEqual(
            self.reason(pending=0, threshold=25, last_run_at=_old_stamp()),
            "",
        )

    def test_zero_threshold_restores_interval_only(self) -> None:
        self.assertEqual(
            self.reason(pending=0, threshold=0, last_run_at=_old_stamp()),
            "interval",
        )
        self.assertEqual(
            self.reason(
                pending=0, threshold=0, last_run_at=_old_stamp(hours=1)
            ),
            "",
        )

    def test_force_interval_retries_a_failed_run(self) -> None:
        self.assertEqual(
            self.reason(
                pending=0,
                threshold=25,
                last_run_at=_old_stamp(),
                force_interval=True,
            ),
            "interval",
        )

    def test_invalid_timestamp_and_threshold_degrade_safely(self) -> None:
        self.assertEqual(
            self.reason(pending=0, threshold=25, last_run_at="not-a-date"),
            "",
        )
        self.assertEqual(
            self.reason(pending=5, threshold=25, last_run_at="not-a-date"),
            "interval",
        )
        self.assertEqual(
            self.reason(pending=25, threshold="bad", last_run_at=""),
            "interval",
        )


class MaintenanceTriggerEnqueueTests(unittest.TestCase):
    def setUp(self) -> None:
        self.module = _load_provider_module()
        self.tmp = tempfile.TemporaryDirectory(prefix="lm-phase8-enqueue-")
        self.home = Path(self.tmp.name)
        self.store = MemoryStore(self.home / "memory.db")
        self.provider = _make_provider(self.module, self.store, self.home)

    def tearDown(self) -> None:
        self.store.close()
        self.tmp.cleanup()

    def _add_facts(self, count: int) -> None:
        for index in range(count):
            self.store.add_fact(f"Burst deploy fact {index}", category="project")

    def _add_observations(self, count: int) -> None:
        for index in range(count):
            self.store.add_observation(
                "s1",
                f"Deploy observation candidate {index}",
                type="project",
            )

    def test_dream_idle_skip_when_nothing_new(self) -> None:
        _set_meta(self.store, "dream_last_run_at", _old_stamp())
        self.provider._maybe_enqueue_dream()
        self.assertEqual(_jobs(self.store, "dream"), [])

    def test_dream_count_trigger_burst_before_interval(self) -> None:
        _set_meta(self.store, "dream_last_run_at", _old_stamp(hours=1))
        self._add_facts(25)
        self.provider._maybe_enqueue_dream()
        jobs = _jobs(self.store, "dream")
        self.assertEqual(len(jobs), 1)
        self.assertEqual(jobs[0]["payload"]["trigger_reason"], "count")
        self.assertEqual(jobs[0]["payload"]["trigger_pending"], 25)

    def test_dream_interval_fallback_below_threshold(self) -> None:
        _set_meta(self.store, "dream_last_run_at", _old_stamp())
        self.provider._config["dream_trigger_pending_facts"] = 100
        self._add_facts(3)
        self.provider._maybe_enqueue_dream()
        jobs = _jobs(self.store, "dream")
        self.assertEqual(len(jobs), 1)
        self.assertEqual(jobs[0]["payload"]["trigger_reason"], "interval")
        self.assertEqual(jobs[0]["payload"]["trigger_pending"], 3)

    def test_dream_zero_threshold_is_interval_only(self) -> None:
        _set_meta(self.store, "dream_last_run_at", _old_stamp())
        self.provider._config["dream_trigger_pending_facts"] = 0
        self.provider._maybe_enqueue_dream()
        jobs = _jobs(self.store, "dream")
        self.assertEqual(len(jobs), 1)
        self.assertEqual(jobs[0]["payload"]["trigger_reason"], "interval")
        self.assertEqual(jobs[0]["payload"]["trigger_pending"], 0)

    def test_dream_pending_job_dedupe(self) -> None:
        _set_meta(self.store, "dream_last_run_at", _old_stamp(hours=1))
        self._add_facts(25)
        self.provider._maybe_enqueue_dream()
        self.provider._maybe_enqueue_dream()
        self.assertEqual(len(_jobs(self.store, "dream")), 1)

    def test_dream_fresh_interval_and_low_count_stays_idle(self) -> None:
        _set_meta(self.store, "dream_last_run_at", _old_stamp(hours=1))
        self._add_facts(2)
        self.provider._maybe_enqueue_dream()
        self.assertEqual(_jobs(self.store, "dream"), [])

    def test_consolidation_count_trigger(self) -> None:
        self._add_observations(50)
        self.provider._maybe_enqueue_consolidation()
        jobs = _jobs(self.store, "consolidate")
        self.assertEqual(len(jobs), 1)
        self.assertEqual(jobs[0]["payload"]["trigger_reason"], "count")
        self.assertEqual(jobs[0]["payload"]["trigger_pending"], 50)

    def test_consolidation_interval_fallback(self) -> None:
        run_id = self.store.record_consolidation_start(
            peer_id="local-user", workspace_id="hermes"
        )
        self.store.finish_consolidation_run(run_id, status="ok")
        _age_consolidation_run(self.store, run_id)
        self._add_observations(2)
        self.provider._maybe_enqueue_consolidation()
        jobs = _jobs(self.store, "consolidate")
        self.assertEqual(len(jobs), 1)
        self.assertEqual(jobs[0]["payload"]["trigger_reason"], "interval")

    def test_consolidation_idle_skip(self) -> None:
        run_id = self.store.record_consolidation_start(
            peer_id="local-user", workspace_id="hermes"
        )
        self.store.finish_consolidation_run(run_id, status="ok")
        _age_consolidation_run(self.store, run_id)
        self.provider._maybe_enqueue_consolidation()
        self.assertEqual(_jobs(self.store, "consolidate"), [])

    def test_consolidation_zero_threshold_is_interval_only(self) -> None:
        run_id = self.store.record_consolidation_start(
            peer_id="local-user", workspace_id="hermes"
        )
        self.store.finish_consolidation_run(run_id, status="ok")
        _age_consolidation_run(self.store, run_id)
        self.provider._config[
            "consolidation_trigger_pending_observations"
        ] = 0
        self.provider._maybe_enqueue_consolidation()
        jobs = _jobs(self.store, "consolidate")
        self.assertEqual(len(jobs), 1)
        self.assertEqual(jobs[0]["payload"]["trigger_reason"], "interval")

    def test_consolidation_failed_run_retries_on_interval(self) -> None:
        run_id = self.store.record_consolidation_start(
            peer_id="local-user", workspace_id="hermes"
        )
        self.store.finish_consolidation_run(run_id, status="failed")
        self.provider._maybe_enqueue_consolidation()
        jobs = _jobs(self.store, "consolidate")
        self.assertEqual(len(jobs), 1)
        self.assertEqual(jobs[0]["payload"]["trigger_reason"], "interval")

    def test_consolidation_pending_job_dedupe(self) -> None:
        self._add_observations(50)
        self.provider._maybe_enqueue_consolidation()
        self.provider._maybe_enqueue_consolidation()
        self.assertEqual(len(_jobs(self.store, "consolidate")), 1)


class MaintenanceTriggerReportingTests(unittest.TestCase):
    def setUp(self) -> None:
        self.module = _load_provider_module()
        self.tmp = tempfile.TemporaryDirectory(prefix="lm-phase8-report-")
        self.home = Path(self.tmp.name)
        (self.home / "local_memory.json").write_text("{}", encoding="utf-8")
        self.store = MemoryStore(self.home / "local_memory.db")
        self.provider = _make_provider(self.module, self.store, self.home)

    def tearDown(self) -> None:
        self.store.close()
        self.tmp.cleanup()

    def test_stage_report_carries_trigger_reason(self) -> None:
        report = stage_from_dream(
            {"facts_scanned": 1, "mode": "apply"},
            2.0,
            trigger_reason="count",
        )
        self.assertEqual(report.to_dict()["trigger_reason"], "count")
        record_stage(self.store, report)
        summary = self.store.pipeline_summary(limit=5)["by_kind"]["dream"]
        self.assertEqual(summary["last_trigger_reason"], "count")
        runs = self.store.recent_pipeline_runs(limit=1, kind="dream")
        self.assertEqual(runs[0]["details"]["trigger_reason"], "count")

    def test_stage_report_without_trigger_reason_stays_empty(self) -> None:
        report = stage_from_consolidation(
            {"facts_scanned": 1, "dry_run": True}, 1.0
        )
        record_stage(self.store, report)
        summary = self.store.pipeline_summary(limit=5)["by_kind"][
            "consolidate"
        ]
        self.assertEqual(summary["last_trigger_reason"], "")

    def test_handlers_record_payload_trigger_reason(self) -> None:
        self.store.add_fact("Dream handler fact", category="project")
        self.provider._handle_dream_job(
            {
                "peer_id": "local-user",
                "workspace_id": "hermes",
                "scope_id": "",
                "trigger_reason": "count",
            },
            {},
        )
        self.store.add_observation(
            "s1", "Deploy handler observation", type="project"
        )
        self.provider._handle_consolidate_job(
            {
                "peer_id": "local-user",
                "workspace_id": "hermes",
                "scope_id": "",
                "trigger_reason": "interval",
            },
            {},
        )
        by_kind = self.store.pipeline_summary(limit=10)["by_kind"]
        self.assertEqual(by_kind["dream"]["last_trigger_reason"], "count")
        self.assertEqual(
            by_kind["consolidate"]["last_trigger_reason"], "interval"
        )

    def test_status_and_health_json_expose_trigger_reason(self) -> None:
        record_stage(
            self.store,
            stage_from_dream(
                {"facts_scanned": 1, "mode": "apply"},
                1.0,
                trigger_reason="count",
            ),
        )
        code, out, err = _run_cli(self.home, "status", "--json")
        self.assertEqual(code, 0, err)
        status = json.loads(out)
        self.assertEqual(
            status["pipeline_runs"]["by_kind"]["dream"]["last_trigger_reason"],
            "count",
        )

        code, out, err = _run_cli(self.home, "health", "--json")
        self.assertEqual(code, 0, err)
        health = json.loads(out)
        self.assertEqual(
            health["pipeline_runs"]["by_kind"]["dream"]["last_trigger_reason"],
            "count",
        )


if __name__ == "__main__":
    unittest.main()
