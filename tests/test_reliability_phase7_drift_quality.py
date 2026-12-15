"""Reliability release phase 7: current-mode metrics and read-only drift audit."""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
TESTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(TESTS_DIR))

from test_prefetch import _load_provider_module  # noqa: E402

import core.cli as cli  # noqa: E402
from core.store import MemoryStore, ReadOnlyStore  # noqa: E402

plugin = _load_provider_module()


def _run_cli(home: Path, *argv: str) -> tuple[int, str, str]:
    parser = argparse.ArgumentParser(prog="hermes")
    subs = parser.add_subparsers()
    local_memory = subs.add_parser("local-memory")
    cli.register_cli(local_memory)
    args = parser.parse_args(["local-memory", *argv])
    stdout, stderr = io.StringIO(), io.StringIO()
    with mock.patch.object(cli, "_home", return_value=home):
        with contextlib.redirect_stdout(stdout):
            with contextlib.redirect_stderr(stderr):
                code = args.func(args)
    return code, stdout.getvalue(), stderr.getvalue()


def _snapshot(store: MemoryStore) -> dict[str, list[tuple]]:
    return {
        "facts": store._conn.execute(
            "SELECT id, text, valid_to, superseded_by, updated_at "
            "FROM facts ORDER BY id"
        ).fetchall(),
        "observations": store._conn.execute(
            "SELECT id, status, text, updated_at FROM observations ORDER BY id"
        ).fetchall(),
        "history": store._conn.execute(
            "SELECT id, fact_id, action FROM fact_history ORDER BY id"
        ).fetchall(),
        "links": store._conn.execute(
            "SELECT id, source_fact_id, target_fact_id, valid_to "
            "FROM fact_links ORDER BY id"
        ).fetchall(),
    }


class CurrentModeQualityTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory(prefix="lm-p7-quality-")
        self.home = Path(self.tmp.name)
        (self.home / "local_memory.json").write_text("{}", encoding="utf-8")
        self.store = MemoryStore(self.home / "local_memory.db")

    def tearDown(self) -> None:
        self.store.close()
        self.tmp.cleanup()

    def _seed_metrics(self) -> None:
        for latency, mode, cold in (
            (10.0, "lexical", False),
            (100.0, "lexical", True),
            (30.0, "hybrid", False),
            (50.0, "hybrid", False),
            (300.0, "hybrid", True),
        ):
            self.store.record_recall_metric(
                "prefetch",
                f"query {latency}",
                latency_ms=latency,
                injected=1,
                mode=mode,
                cold=cold,
            )

    def test_direct_quality_current_mode_and_legacy_keys(self) -> None:
        self._seed_metrics()
        fts_only = self.store.quality_report(embedding_status="fts_only")
        self.assertEqual(fts_only["total_recalls"], 5)
        self.assertEqual(fts_only["embedding_fallback_rate"], 0.4)
        self.assertEqual(fts_only["open_conflicts"], 0)
        self.assertEqual(fts_only["pending_observation_conflicts"], 0)
        current = fts_only["current_mode"]
        self.assertEqual(current["embedding_status"], "fts_only")
        self.assertEqual(current["mode"], "fts_only")
        self.assertEqual(current["sample_mode"], "lexical")
        self.assertEqual(current["sample_count"], 2)
        self.assertEqual(current["latency_ms_p50"], 55.0)
        self.assertEqual(current["latency_ms_p95"], 95.5)
        self.assertEqual(current["cold_samples"], 1)
        self.assertEqual(current["warm_samples"], 1)
        self.assertEqual(
            current["observed_mode_counts"], {"lexical": 2, "hybrid": 3}
        )
        self.assertEqual(current["historical_fallback_rate"], 0.4)
        self.assertEqual(current["historical_fallback_rate_label"], "historical")
        self.assertIn("historical", current["historical_fallback_rate_note"])

        ready = self.store.quality_report(embedding_status="ready")
        current = ready["current_mode"]
        self.assertEqual(current["mode"], "hybrid")
        self.assertEqual(current["sample_mode"], "hybrid")
        self.assertEqual(current["sample_count"], 3)
        self.assertEqual(current["latency_ms_p50"], 50.0)
        self.assertEqual(current["latency_ms_p95"], 275.0)
        self.assertEqual(current["cold_samples"], 1)
        self.assertEqual(current["warm_samples"], 2)
        self.assertEqual(current["historical_fallback_rate"], 0.4)
        self.assertEqual(current["historical_fallback_rate_label"], "historical")

        degraded = self.store.quality_report(
            embedding_status="missing_api_key"
        )
        current = degraded["current_mode"]
        self.assertEqual(current["mode"], "lexical_fallback")
        self.assertEqual(current["sample_mode"], "lexical")
        self.assertEqual(current["sample_count"], 2)

        unknown = self.store.quality_report()
        current = unknown["current_mode"]
        self.assertEqual(current["mode"], "unknown")
        self.assertEqual(current["sample_count"], 0)
        self.assertEqual(current["latency_ms_p50"], 0.0)
        self.assertEqual(current["historical_fallback_rate"], 0.4)

    def test_empty_metrics_current_mode_is_safe(self) -> None:
        quality = self.store.quality_report(embedding_status="fts_only")
        current = quality["current_mode"]
        self.assertEqual(current["sample_count"], 0)
        self.assertEqual(current["latency_ms_p50"], 0.0)
        self.assertEqual(current["latency_ms_p95"], 0.0)
        self.assertEqual(current["cold_samples"], 0)
        self.assertEqual(current["warm_samples"], 0)
        self.assertEqual(current["historical_fallback_rate"], 0.0)
        for key in (
            "total_recalls",
            "empty_recalls",
            "empty_rate",
            "gate_drop_rate",
            "embedding_fallback_rate",
            "latency_ms_p50",
            "latency_ms_p95",
            "stale_active_facts",
            "open_conflicts",
            "pending_session_learnings",
        ):
            self.assertIn(key, quality)

    def test_quality_cli_reports_current_mode_for_fts_and_semantic(self) -> None:
        self._seed_metrics()
        code, out, err = _run_cli(self.home, "quality", "--json")
        self.assertEqual(code, 0, err)
        payload = json.loads(out)
        self.assertEqual(payload["current_mode"]["embedding_status"], "fts_only")
        self.assertEqual(payload["current_mode"]["mode"], "fts_only")
        self.assertEqual(payload["current_mode"]["sample_count"], 2)
        self.assertEqual(payload["current_mode"]["latency_ms_p50"], 55.0)
        self.assertEqual(payload["embedding_status"], "fts_only")
        self.assertEqual(payload["fallback_reason"], "fts_only")
        self.assertEqual(payload["embedding_fallback_rate"], 0.4)

        code, human, err = _run_cli(self.home, "quality")
        self.assertEqual(code, 0, err)
        self.assertIn("current_mode=fts_only", human)
        self.assertIn("samples=2", human)
        self.assertIn("historical_fallback_rate=0.4", human)

        (self.home / "local_memory.json").write_text(
            json.dumps(
                {
                    "semantic_recall": True,
                    "embedding_provider": "hash",
                    "embedding_model": "active-model",
                }
            ),
            encoding="utf-8",
        )
        code, out, err = _run_cli(self.home, "quality", "--json")
        self.assertEqual(code, 0, err)
        payload = json.loads(out)
        self.assertEqual(payload["current_mode"]["embedding_status"], "ready")
        self.assertEqual(payload["current_mode"]["mode"], "hybrid")
        self.assertEqual(payload["current_mode"]["sample_mode"], "hybrid")
        self.assertEqual(payload["current_mode"]["sample_count"], 3)
        self.assertEqual(payload["current_mode"]["latency_ms_p50"], 50.0)
        self.assertEqual(payload["current_mode"]["latency_ms_p95"], 275.0)


class SearchDescriptionTests(unittest.TestCase):
    def test_search_description_is_accurate_in_fts_only(self) -> None:
        provider = object.__new__(plugin.LocalMemoryProvider)
        schemas = {
            item["name"]: item for item in provider._all_tool_schemas()
        }
        description = schemas["local_memory_search"]["description"]
        self.assertIn(
            "FTS5 lexical search, plus semantic recall when enabled.",
            description,
        )
        self.assertNotIn("hybrid", description.lower())
        self.assertIn("ACTIVE", description)
        self.assertIn("summaries", description)


class DriftAuditTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory(prefix="lm-p7-drift-")
        self.home = Path(self.tmp.name)
        (self.home / "local_memory.json").write_text("{}", encoding="utf-8")
        self.store = MemoryStore(self.home / "local_memory.db")

    def tearDown(self) -> None:
        self.store.close()
        self.tmp.cleanup()

    def _seed(self) -> dict[str, int]:
        old = self.store.add_fact(
            "local-memory v1.1.0 uses schema v21 in production",
            category="project",
        )
        current = self.store.add_fact(
            "local-memory release is v1.2.0",
            category="decision",
        )
        schema_only = self.store.add_fact(
            "Skema database local-memory saat ini adalah v21.",
            category="tool",
        )
        unrelated = self.store.add_fact(
            "humanizer v4.0.0 rewrites prose",
            category="tool",
        )
        future = self.store.add_fact(
            "Future release note v1.0.3 stays active until expiry",
            category="general",
            valid_to="2099-01-01T00:00:00+00:00",
        )
        expired = self.store.add_fact(
            "Expired release note v1.0.4 is retired",
            category="general",
            valid_to="2020-01-01T00:00:00+00:00",
        )
        superseded_old = self.store.add_fact(
            "Superseded release note v1.1.0",
            category="general",
        )
        self.store.add_fact(
            "Replacement release note",
            category="general",
            supersedes_id=int(superseded_old["id"]),
        )
        pending = self.store.add_observation(
            "s1",
            "Pending claim: local-memory v1.0.4 with schema v21",
            type="project",
        )
        accepted = self.store.add_observation(
            "s2",
            "Accepted claim: local-memory v1.1.0",
            type="project",
        )
        self.store.resolve_observation(int(accepted["id"]), "accepted")
        return {
            "old": int(old["id"]),
            "current": int(current["id"]),
            "schema_only": int(schema_only["id"]),
            "unrelated": int(unrelated["id"]),
            "future": int(future["id"]),
            "expired": int(expired["id"]),
            "superseded": int(superseded_old["id"]),
            "pending": int(pending["id"]),
        }

    def test_drift_audit_groups_claims_and_is_read_only(self) -> None:
        ids = self._seed()
        before = _snapshot(self.store)
        audit = self.store.drift_audit(plugin_version="1.2.0")
        self.assertTrue(audit["read_only"])
        self.assertFalse(audit["applied"])
        self.assertEqual(audit["writes"], 0)
        self.assertEqual(
            audit["reference"],
            {"plugin_version": "1.2.0", "schema_version": 22},
        )
        active = audit["active_facts"]
        self.assertIn(ids["old"], active["ids"])
        self.assertIn(ids["current"], active["ids"])
        self.assertIn(ids["schema_only"], active["ids"])
        self.assertIn(ids["unrelated"], active["ids"])
        self.assertIn(ids["future"], active["ids"])
        self.assertNotIn(ids["expired"], active["ids"])
        self.assertNotIn(ids["superseded"], active["ids"])
        groups = {group["token"]: group for group in active["groups"]}
        self.assertIn("v1.1.0", groups)
        self.assertIn("schema v21", groups)
        self.assertIn("v1.2.0", groups)
        self.assertIn("schema v21", groups)
        self.assertEqual(groups["v1.1.0"]["kind"], "version")
        self.assertEqual(groups["schema v21"]["kind"], "schema")
        self.assertIn(ids["old"], groups["v1.1.0"]["ids"])
        self.assertIn("project", groups["schema v21"]["categories"])
        self.assertTrue(groups["v1.1.0"]["claims"])
        claim_by_id = {claim["id"]: claim for claim in active["claims"]}
        self.assertIn("v1.1.0", claim_by_id[ids["old"]]["tokens"])
        self.assertIn("schema v21", claim_by_id[ids["old"]]["tokens"])
        self.assertEqual(
            claim_by_id[ids["old"]]["claim"],
            "local-memory v1.1.0 uses schema v21 in production",
        )
        pending = audit["pending_observations"]
        self.assertEqual(pending["matched"], 1)
        self.assertEqual(pending["ids"], [ids["pending"]])
        self.assertEqual(pending["scanned"], 1)
        pending_groups = {group["token"]: group for group in pending["groups"]}
        self.assertIn("v1.0.4", pending_groups)
        self.assertIn("schema v21", pending_groups)
        self.assertEqual(_snapshot(self.store), before)

        readonly = ReadOnlyStore(self.store.db_path)
        try:
            readonly_audit = readonly.drift_audit(plugin_version="1.2.0")
        finally:
            readonly.close()
        self.assertEqual(
            readonly_audit["active_facts"]["matched"],
            active["matched"],
        )

    def test_drift_audit_cli_never_writes_or_opens_write_store(self) -> None:
        ids = self._seed()
        before = _snapshot(self.store)
        code, out, err = _run_cli(
            self.home, "maintain", "--drift-audit", "--json"
        )
        self.assertEqual(code, 0, err)
        payload = json.loads(out)
        self.assertTrue(payload["read_only"])
        self.assertTrue(payload["dry_run"])
        action = payload["actions"]["drift_audit"]
        self.assertTrue(action["read_only"])
        self.assertFalse(action["applied"])
        self.assertEqual(action["writes"], 0)
        self.assertIn(ids["old"], action["ids"])
        self.assertEqual(action["pending_observations"]["matched"], 1)
        self.assertEqual(_snapshot(self.store), before)

        code, out, err = _run_cli(
            self.home, "maintain", "--drift-audit", "--yes", "--json"
        )
        self.assertEqual(code, 0, err)
        payload = json.loads(out)
        self.assertTrue(payload["dry_run"])
        self.assertTrue(payload["read_only"])
        self.assertFalse(payload["actions"]["drift_audit"]["applied"])
        self.assertEqual(_snapshot(self.store), before)

        code, human, err = _run_cli(
            self.home, "maintain", "--drift-audit"
        )
        self.assertEqual(code, 0, err)
        self.assertIn("read-only drift audit", human)
        self.assertIn("active facts scanned", human)
        self.assertIn("no apply path", human)
        self.assertNotIn("re-run with --yes", human)

        # Audit-only runs must not instantiate the writable store.
        with mock.patch(
            "core.store.MemoryStore",
            side_effect=AssertionError("writable store constructed"),
        ):
            code, out, err = _run_cli(
                self.home, "maintain", "--drift-audit", "--json"
            )
        self.assertEqual(code, 0, err)
        self.assertTrue(json.loads(out)["read_only"])
        self.assertEqual(_snapshot(self.store), before)

    def test_drift_token_extraction_handles_version_variants(self) -> None:
        fact = self.store.add_fact(
            "Release notes: versi `1.0.5`, v0.3.4-beta, v1.2.0; "
            "skema database v21; no match for 127.0.0.1 or release/1.0.5",
            category="general",
        )
        audit = self.store.drift_audit(plugin_version="1.2.0")
        claim = next(
            entry
            for entry in audit["active_facts"]["claims"]
            if entry["id"] == int(fact["id"])
        )
        self.assertEqual(
            claim["tokens"],
            ["v1.0.5", "v0.3.4-beta", "v1.2.0", "schema v21"],
        )
        group_tokens = {
            group["token"] for group in audit["active_facts"]["groups"]
        }
        self.assertIn("v1.0.5", group_tokens)
        self.assertIn("schema v21", group_tokens)
        self.assertNotIn("release/1.0.5", group_tokens)


if __name__ == "__main__":
    unittest.main()
