"""Bounded multi-hop associative recall over fact_links."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TESTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(TESTS_DIR))

from test_prefetch import _load_provider_module  # noqa: E402

from core import config  # noqa: E402
from core.store import MemoryStore  # noqa: E402

plugin = _load_provider_module()

ASSOC_DEFAULTS = {
    "associative_enabled": True,
    "associative_hops": 2,
    "associative_weight": 0.12,
    "associative_hop_decay": 0.5,
    "associative_cross_session_bonus": 0.15,
    "associative_max_seeds": 5,
    "associative_max_edges": 200,
}


class AssociativeConfigTests(unittest.TestCase):
    def test_defaults_are_enabled_and_bounded(self) -> None:
        cfg = config._coerce_config({})
        self.assertTrue(cfg["associative_recall_enabled"])
        self.assertEqual(cfg["associative_hops"], 2)
        self.assertEqual(cfg["associative_weight"], 0.12)
        self.assertEqual(cfg["associative_hop_decay"], 0.5)
        self.assertEqual(cfg["associative_cross_session_bonus"], 0.15)
        self.assertEqual(cfg["associative_max_seeds"], 5)
        self.assertEqual(cfg["associative_max_edges"], 200)

    def test_coercion_clamps_and_accepts_disabled_mode(self) -> None:
        cfg = config._coerce_config(
            {
                "associative_recall_enabled": "false",
                "associative_hops": 9,
                "associative_weight": 2.0,
                "associative_hop_decay": -1.0,
                "associative_cross_session_bonus": 5.0,
                "associative_max_seeds": 999,
                "associative_max_edges": 1,
            }
        )
        self.assertFalse(cfg["associative_recall_enabled"])
        self.assertEqual(cfg["associative_hops"], 2)
        self.assertEqual(cfg["associative_weight"], 1.0)
        self.assertEqual(cfg["associative_hop_decay"], 0.0)
        self.assertEqual(cfg["associative_cross_session_bonus"], 1.0)
        self.assertEqual(cfg["associative_max_seeds"], 10)
        self.assertEqual(cfg["associative_max_edges"], 10)


class AssociativeRecallTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory(prefix="lm-assoc-")
        self.store = MemoryStore(Path(self.tmp.name) / "memory.db")

    def tearDown(self) -> None:
        self.store.close()
        self.tmp.cleanup()

    def _fact(self, text: str, **kwargs) -> dict:
        return self.store.add_fact(text, **kwargs)

    def _link(self, source: int, target: int, *, relation="supports", weight=0.8, confidence=0.8):
        return self.store.add_link(
            int(source),
            int(target),
            relation=relation,
            weight=weight,
            confidence=confidence,
            origin="dream",
        )

    def _search(self, query="deployment rollback", **overrides):
        kwargs = dict(ASSOC_DEFAULTS)
        kwargs.update(overrides)
        trace: dict = {}
        rows = self.store.search_hybrid(
            query,
            limit=10,
            include_superseded=False,
            min_trust=0.3,
            trace_out=trace,
            **kwargs,
        )
        return rows, trace

    def test_one_and_two_hop_paths_with_decay(self) -> None:
        seed = self._fact("Deployment rollback runbook for staging", source_session_id="s1")
        one = self._fact("Blue-green evidence anchor", source_session_id="s2")
        two = self._fact("Verified drill evidence anchor", source_session_id="s3")
        self._link(seed["id"], one["id"], relation="supports")
        self._link(one["id"], two["id"], relation="refines")
        rows_1, trace_1 = self._search(associative_hops=1)
        rows_2, trace_2 = self._search(associative_hops=2)
        ids_1 = {int(row["id"]) for row in rows_1}
        ids_2 = {int(row["id"]) for row in rows_2}
        self.assertIn(int(one["id"]), ids_1)
        self.assertNotIn(int(two["id"]), ids_1)
        self.assertIn(int(two["id"]), ids_2)
        row_one = next(row for row in rows_2 if int(row["id"]) == int(one["id"]))
        row_two = next(row for row in rows_2 if int(row["id"]) == int(two["id"]))
        # supports 0.8*0.8*1.0*(0.5^1) + cross-session 0.15 == 0.47
        self.assertAlmostEqual(float(row_one["graph_score"]), 0.47, places=6)
        self.assertEqual(int(row_one["associative_hop"]), 1)
        # refines 0.8*0.8*1.0*(0.5^2) + cross-session 0.15 == 0.31
        self.assertAlmostEqual(float(row_two["graph_score"]), 0.31, places=6)
        self.assertEqual(int(row_two["associative_hop"]), 2)
        self.assertIn("associative", trace_2)
        self.assertEqual(trace_2["associative_hops"], 2)
        hops = {(int(item["fact_id"]), int(item["hop"])) for item in trace_2["associative"]}
        self.assertIn((int(one["id"]), 1), hops)
        self.assertIn((int(two["id"]), 2), hops)
        relations = {int(item["fact_id"]): item["relation"] for item in trace_2["associative"]}
        self.assertEqual(relations[int(one["id"])], "supports")
        self.assertEqual(relations[int(two["id"])], "refines")

    def test_cross_session_bonus_is_applied_per_bridge(self) -> None:
        seed = self._fact("Cross session bridge seed", source_session_id="s1")
        neighbor = self._fact("Cross session bridge target", source_session_id="s2")
        same = self._fact("Same session bridge target", source_session_id="s1")
        self._link(seed["id"], neighbor["id"], relation="supports")
        self._link(seed["id"], same["id"], relation="supports")
        scores = self.store.associative_scores([int(seed["id"])])
        self.assertAlmostEqual(float(scores[int(neighbor["id"])]["graph_score"]), 0.47, places=6)
        self.assertAlmostEqual(float(scores[int(same["id"])]["graph_score"]), 0.32, places=6)
        self.assertTrue(scores[int(neighbor["id"])]["cross_session"])
        self.assertFalse(scores[int(same["id"])]["cross_session"])

    def test_disabled_mode_is_a_noop(self) -> None:
        seed = self._fact("Deployment rollback runbook for staging")
        neighbor = self._fact("Blue-green evidence anchor")
        self._link(seed["id"], neighbor["id"])
        rows, trace = self._search(associative_enabled=False)
        self.assertEqual([int(row["id"]) for row in rows], [int(seed["id"])])
        self.assertNotIn("associative", trace)

    def test_boosted_existing_candidate_ranks_higher(self) -> None:
        seed = self._fact("Deployment rollback checklist alpha")
        candidate = self._fact("Deployment rollback checklist beta")
        self._link(seed["id"], candidate["id"], relation="supports")
        baseline, _ = self._search(associative_enabled=False)
        boosted, _ = self._search(associative_max_seeds=1)
        base_score = next(
            float(row["match_score"])
            for row in baseline
            if int(row["id"]) == int(candidate["id"])
        )
        boosted_score = next(
            float(row["match_score"])
            for row in boosted
            if int(row["id"]) == int(candidate["id"])
        )
        self.assertGreater(boosted_score, base_score)
        self.assertIn("graph_score", next(
            row for row in boosted if int(row["id"]) == int(candidate["id"])
        ))

    def test_harmful_feedback_suppresses_added_neighbor(self) -> None:
        seed = self._fact("Deployment rollback runbook for staging")
        harmful = self._fact("Blue-green evidence anchor")
        self._link(seed["id"], harmful["id"])
        self.store.record_feedback(int(harmful["id"]), "harmful", query="rollback")
        rows, trace = self._search()
        self.assertNotIn(int(harmful["id"]), {int(row["id"]) for row in rows})
        self.assertNotIn(
            int(harmful["id"]),
            {int(item["fact_id"]) for item in trace.get("associative", [])},
        )

    def test_retired_quarantined_low_trust_and_cross_scope_are_excluded(self) -> None:
        seed = self._fact("Deployment rollback runbook for staging")
        retired_parent = self._fact("Retired anchor fact")
        retired = self._fact("Retired linked evidence")
        self._link(seed["id"], retired["id"])
        self.store.supersede_fact(
            int(retired["id"]), int(retired_parent["id"]), reason="test retire"
        )
        quarantined = self._fact("Quarantine linked evidence")
        with self.store._conn:
            self.store._conn.execute(
                "UPDATE facts SET quarantine_reason = 'unsafe' WHERE id = ?",
                (int(quarantined["id"]),),
            )
        self._link(seed["id"], quarantined["id"])
        low_trust = self._fact("Low trust linked evidence", trust=0.05)
        self._link(seed["id"], low_trust["id"])
        other_scope = self._fact("Other scope linked evidence", scope_id="git:other")
        with self.store._conn:
            self.store._conn.execute(
                "INSERT INTO fact_links "
                "(source_fact_id, target_fact_id, relation, weight, confidence, "
                "origin, peer_id, workspace_id, scope_id, valid_from, recorded_at, "
                "created_at, updated_at) "
                "VALUES (?, ?, 'related', 0.9, 0.9, 'dream', 'local-user', "
                "'hermes', 'git:other', ?, ?, ?, ?)",
                (
                    int(seed["id"]),
                    int(other_scope["id"]),
                    "2026-01-01T00:00:00+00:00",
                    "2026-01-01T00:00:00+00:00",
                    "2026-01-01T00:00:00+00:00",
                    "2026-01-01T00:00:00+00:00",
                ),
            )
        rows, trace = self._search()
        ids = {int(row["id"]) for row in rows}
        added = {int(item["fact_id"]) for item in trace.get("associative", [])}
        for excluded in (retired, quarantined, low_trust, other_scope):
            self.assertNotIn(int(excluded["id"]), ids)
            self.assertNotIn(int(excluded["id"]), added)

    def test_edge_budget_bounds_traversal(self) -> None:
        seed = self._fact("Deployment rollback runbook for staging")
        for index in range(30):
            neighbor = self._fact(f"Blue-green evidence anchor {index}")
            self._link(seed["id"], neighbor["id"])
        rows, trace = self._search(associative_max_edges=10, associative_max_seeds=5)
        self.assertTrue(rows)
        self.assertTrue(trace.get("associative_edges_budget") == 10)

    def test_provider_kwargs_respect_config(self) -> None:
        provider = object.__new__(plugin.LocalMemoryProvider)
        provider._config = {
            **plugin.DEFAULT_CONFIG,
            "associative_enabled": True,
            "associative_recall_enabled": False,
            "associative_hops": 9,
            "associative_weight": 2.0,
            "associative_hop_decay": -1.0,
            "associative_cross_session_bonus": 5.0,
            "associative_max_seeds": 99,
            "associative_max_edges": 1,
        }
        kwargs = provider._associative_recall_kwargs()
        self.assertFalse(kwargs["associative_enabled"])
        self.assertEqual(kwargs["associative_hops"], 2)
        self.assertEqual(kwargs["associative_weight"], 1.0)
        self.assertEqual(kwargs["associative_hop_decay"], 0.0)
        self.assertEqual(kwargs["associative_cross_session_bonus"], 1.0)
        self.assertEqual(kwargs["associative_max_seeds"], 10)
        self.assertEqual(kwargs["associative_max_edges"], 10)


if __name__ == "__main__":
    unittest.main()
