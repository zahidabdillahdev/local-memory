"""Phase B stale lifecycle: shared predicate, maintain --stale, and restore."""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import sys
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
TESTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(TESTS_DIR))

import core.cli as cli  # noqa: E402
from core import dream as dream_module  # noqa: E402
from core import review as review_module  # noqa: E402
from core import stale as stale_module  # noqa: E402
from core.dream import Dreamer  # noqa: E402
from core.embeddings import EmbeddingIndex, HashEmbeddingProvider  # noqa: E402
from core.review import build_review_queue  # noqa: E402
from core.stale import (  # noqa: E402
    STALE_AGE_DAYS,
    STALE_MIN_IMPORTANCE,
    STALE_PROTECTED_CATEGORIES,
    age_days,
    archive_stale_facts,
    classify_stale_fact,
    scan_stale_facts,
    stale_archive_eligible,
    stale_predicate,
    stale_skip_reason,
)
from core.store import SCHEMA_VERSION, MemoryStore, ReadOnlyStore  # noqa: E402

NOW = datetime(2026, 6, 1, 12, 0, 0, tzinfo=timezone.utc)
SKIP_REASONS = (
    "pinned",
    "protected_category",
    "too_young",
    "recalled",
    "importance_too_high",
)
STALE_REPORT_KEYS = frozenset(
    {
        "ok",
        "read_only",
        "dry_run",
        "apply",
        "applied",
        "actor",
        "reason",
        "thresholds",
        "facts_scanned",
        "facts_total",
        "partial",
        "scan_limit",
        "eligible",
        "eligible_ids",
        "eligible_count",
        "skipped",
        "skipped_counts",
        "skipped_ids_by_reason",
        "archived",
        "archived_ids",
        "archived_count",
        "skipped_at_apply",
        "errors",
        "would_archive",
    }
)
ELIGIBLE_ITEM_KEYS = frozenset(
    {
        "fact_id",
        "id",
        "reason",
        "age_days",
        "importance",
        "category",
        "text",
    }
)
SKIPPED_ITEM_KEYS = frozenset(
    {"fact_id", "reason", "age_days", "importance"}
)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="hermes")
    subs = parser.add_subparsers()
    local_memory = subs.add_parser("local-memory")
    cli.register_cli(local_memory)
    return parser


def _iso_days_ago(days: float, *, reference: datetime | None = None) -> str:
    base = reference or datetime.now(timezone.utc)
    return (base - timedelta(days=days)).isoformat()


def _seed_fact(
    store: MemoryStore,
    text: str,
    *,
    days_old: float | None = 200,
    importance: float = 0.1,
    category: str = "general",
    recall_count: int = 0,
    pinned: bool = False,
) -> int:
    row = store.add_fact(
        text,
        category=category,
        importance=importance,
        pinned=pinned,
        source="test",
    )
    fact_id = int(row["id"])
    updates = ["recall_count = ?", "pinned = ?"]
    params: list[object] = [int(recall_count), int(bool(pinned))]
    if days_old is not None:
        updates.append("created_at = ?")
        params.append(_iso_days_ago(days_old))
    params.append(fact_id)
    with store._conn:
        store._conn.execute(
            f"UPDATE facts SET {', '.join(updates)} WHERE id = ?",
            tuple(params),
        )
    return fact_id


def _fact_rows(store: MemoryStore) -> dict[int, dict]:
    rows = store._conn.execute("SELECT * FROM facts ORDER BY id").fetchall()
    return {int(row["id"]): dict(row) for row in rows}


def _history_rows(store: MemoryStore, fact_id: int | None = None) -> list[dict]:
    sql = (
        "SELECT fact_id, action, old_text, new_text, metadata "
        "FROM fact_history"
    )
    params: tuple[object, ...] = ()
    if fact_id is not None:
        sql += " WHERE fact_id = ?"
        params = (int(fact_id),)
    sql += " ORDER BY id"
    rows = store._conn.execute(sql, params).fetchall()
    return [dict(row) for row in rows]


def _embedding_owner_ids(store: MemoryStore) -> list[str]:
    exists = store._conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'embeddings'"
    ).fetchone()
    if not exists:
        return []
    rows = store._conn.execute(
        "SELECT owner_id FROM embeddings WHERE owner_type = 'fact' "
        "ORDER BY owner_id"
    ).fetchall()
    return [str(row["owner_id"]) for row in rows]


def _table_rows(store: MemoryStore, table: str) -> list[dict]:
    exists = store._conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?",
        (table,),
    ).fetchone()
    if not exists:
        return []
    order = (
        "id"
        if table in {"facts", "fact_history"}
        else "owner_type, owner_id, model"
    )
    rows = store._conn.execute(
        f"SELECT * FROM {table} ORDER BY {order}"
    ).fetchall()
    return [dict(row) for row in rows]


def _snapshot(store: MemoryStore) -> dict[str, list[dict]]:
    return {
        table: _table_rows(store, table)
        for table in ("facts", "fact_history", "embeddings")
    }


def _exec(store: MemoryStore, sql: str, params: tuple[object, ...] = ()) -> None:
    with store._conn:
        store._conn.execute(sql, params)


def _mutate_fact(store: MemoryStore, fact_id: int, kind: str) -> None:
    now = datetime.now(timezone.utc)
    if kind == "pinned":
        _exec(store, "UPDATE facts SET pinned = 1 WHERE id = ?", (fact_id,))
    elif kind == "recalled":
        _exec(store, "UPDATE facts SET recall_count = 1 WHERE id = ?", (fact_id,))
    elif kind == "importance_too_high":
        _exec(store, "UPDATE facts SET importance = 0.5 WHERE id = ?", (fact_id,))
    elif kind == "too_young":
        _exec(
            store,
            "UPDATE facts SET created_at = ? WHERE id = ?",
            ((now - timedelta(days=1)).isoformat(), fact_id),
        )
    elif kind == "not_active":
        _exec(
            store,
            "UPDATE facts SET valid_to = ? WHERE id = ?",
            ((now - timedelta(days=1)).isoformat(), fact_id),
        )
    else:  # pragma: no cover - guard against test mistakes
        raise AssertionError(f"unknown mutation kind: {kind}")


def _archive_with_mutation(
    store: MemoryStore, fact_id: int, kind: str
) -> dict:
    original = store.list_active_facts

    def list_then_mutate(*args: object, **kwargs: object) -> list[dict]:
        rows = original(*args, **kwargs)
        _mutate_fact(store, fact_id, kind)
        return rows

    with mock.patch.object(store, "list_active_facts", side_effect=list_then_mutate):
        return archive_stale_facts(
            store, apply=True, actor="race-bot", reason="stale race"
        )


def _predicate_fact(**overrides: object) -> dict:
    fact: dict[str, object] = {
        "id": 7,
        "category": "general",
        "text": "Old low-value note",
        "created_at": (NOW - timedelta(days=200)).isoformat(),
        "recall_count": 0,
        "importance": 0.1,
        "pinned": False,
    }
    fact.update(overrides)
    return fact


class SharedStalePredicateTests(unittest.TestCase):
    def test_shared_constants_and_module_reexports(self) -> None:
        self.assertEqual(STALE_AGE_DAYS, 180)
        self.assertEqual(STALE_MIN_IMPORTANCE, 0.35)
        self.assertEqual(
            set(STALE_PROTECTED_CATEGORIES),
            {"user_pref", "decision", "outcome"},
        )
        self.assertEqual(dream_module.STALE_AGE_DAYS, STALE_AGE_DAYS)
        self.assertEqual(
            dream_module.STALE_MIN_IMPORTANCE, STALE_MIN_IMPORTANCE
        )
        self.assertEqual(review_module.STALE_AGE_DAYS, STALE_AGE_DAYS)
        self.assertEqual(
            review_module.STALE_MIN_IMPORTANCE, STALE_MIN_IMPORTANCE
        )
        self.assertIs(dream_module.stale_predicate, stale_module.stale_predicate)
        self.assertIs(
            review_module.stale_predicate, stale_module.stale_predicate
        )

    def test_age_days_handles_boundaries_and_invalid_values(self) -> None:
        self.assertAlmostEqual(
            age_days((NOW - timedelta(days=180)).isoformat(), now=NOW),
            180.0,
            places=6,
        )
        self.assertAlmostEqual(
            age_days((NOW - timedelta(days=200)).isoformat(), now=NOW),
            200.0,
            places=6,
        )
        self.assertEqual(age_days(NOW.isoformat(), now=NOW), 0.0)
        self.assertEqual(
            age_days("2025-12-03T12:00:00", now=NOW), 180.0
        )
        self.assertEqual(
            age_days("2025-12-03T12:00:00Z", now=NOW), 180.0
        )
        self.assertEqual(
            age_days((NOW + timedelta(days=2)).isoformat(), now=NOW), 0.0
        )
        for value in ("", None, "not-a-date", "2026-13-99"):
            with self.subTest(value=value):
                self.assertEqual(age_days(value, now=NOW), 0.0)
        self.assertAlmostEqual(
            age_days(_iso_days_ago(200)), 200.0, delta=0.1
        )

    def test_stale_predicate_eligible_and_threshold_boundaries(self) -> None:
        self.assertTrue(stale_predicate(_predicate_fact(), now=NOW))
        cases = (
            (
                "exact_age_threshold",
                {"created_at": (NOW - timedelta(days=180)).isoformat()},
                True,
            ),
            (
                "one_second_under_age_threshold",
                {
                    "created_at": (
                        NOW - timedelta(days=180) + timedelta(seconds=1)
                    ).isoformat()
                },
                False,
            ),
            (
                "one_second_over_age_threshold",
                {
                    "created_at": (
                        NOW - timedelta(days=180) - timedelta(seconds=1)
                    ).isoformat()
                },
                True,
            ),
            ("importance_just_below", {"importance": 0.349}, True),
            ("importance_at_threshold", {"importance": 0.35}, False),
            ("importance_above", {"importance": 0.351}, False),
            ("empty_category_defaults_to_general", {"category": ""}, True),
            ("missing_created_at_is_too_young", {"created_at": None}, False),
            ("malformed_created_at_is_too_young", {"created_at": "bad"}, False),
        )
        for label, overrides, expected in cases:
            with self.subTest(case=label):
                self.assertEqual(
                    stale_predicate(_predicate_fact(**overrides), now=NOW),
                    expected,
                )
        self.assertFalse(stale_predicate({}, now=NOW))

    def test_stale_predicate_rejects_each_failed_condition(self) -> None:
        for category in ("general", "tool", "project"):
            with self.subTest(category=category):
                self.assertTrue(
                    stale_predicate(_predicate_fact(category=category), now=NOW)
                )
        for category in ("user_pref", "decision", "outcome"):
            with self.subTest(protected=category):
                self.assertFalse(
                    stale_predicate(_predicate_fact(category=category), now=NOW)
                )
        for recall_count in (1, 2, 10):
            with self.subTest(recall_count=recall_count):
                self.assertFalse(
                    stale_predicate(
                        _predicate_fact(recall_count=recall_count), now=NOW
                    )
                )
        self.assertFalse(
            stale_predicate(
                _predicate_fact(created_at=(NOW - timedelta(days=10)).isoformat()),
                now=NOW,
            )
        )
        self.assertFalse(
            stale_predicate(_predicate_fact(importance=0.5), now=NOW)
        )

    def test_stale_predicate_ignores_pinned(self) -> None:
        for pinned in (True, 1):
            with self.subTest(pinned=pinned):
                fact = _predicate_fact(pinned=pinned)
                self.assertTrue(stale_predicate(fact, now=NOW))
                self.assertEqual(stale_skip_reason(fact, now=NOW), "pinned")
                self.assertFalse(stale_archive_eligible(fact, now=NOW))

    def test_stale_skip_reason_and_archive_eligibility(self) -> None:
        eligible = _predicate_fact()
        self.assertEqual(stale_skip_reason(eligible, now=NOW), "")
        self.assertTrue(stale_archive_eligible(eligible, now=NOW))

        cases = (
            ("pinned", _predicate_fact(pinned=True), "pinned"),
            (
                "pinned_precedes_all_other_failures",
                _predicate_fact(
                    pinned=True,
                    category="user_pref",
                    created_at=(NOW - timedelta(days=1)).isoformat(),
                    recall_count=3,
                    importance=0.9,
                ),
                "pinned",
            ),
            (
                "protected",
                _predicate_fact(category="user_pref"),
                "protected_category",
            ),
            (
                "protected_decision",
                _predicate_fact(category="decision"),
                "protected_category",
            ),
            (
                "protected_outcome",
                _predicate_fact(category="outcome"),
                "protected_category",
            ),
            (
                "too_young",
                _predicate_fact(
                    created_at=(NOW - timedelta(days=179)).isoformat()
                ),
                "too_young",
            ),
            ("recalled", _predicate_fact(recall_count=1), "recalled"),
            (
                "importance_at_threshold",
                _predicate_fact(importance=0.35),
                "importance_too_high",
            ),
            (
                "importance_above_threshold",
                _predicate_fact(importance=0.9),
                "importance_too_high",
            ),
        )
        for label, fact, expected in cases:
            with self.subTest(case=label):
                reason = stale_skip_reason(fact, now=NOW)
                self.assertEqual(reason, expected)
                self.assertIn(reason, SKIP_REASONS)
                self.assertFalse(stale_archive_eligible(fact, now=NOW))

    def test_classify_stale_fact_reports_eligible_and_skipped(self) -> None:
        classified = classify_stale_fact(_predicate_fact(), now=NOW)
        self.assertEqual(classified["fact_id"], 7)
        self.assertEqual(classified["id"], 7)
        self.assertTrue(classified["eligible"])
        self.assertEqual(classified["skip_reason"], "")
        self.assertAlmostEqual(classified["age_days"], 200.0, places=1)
        self.assertAlmostEqual(classified["importance"], 0.1, places=3)
        self.assertEqual(classified["category"], "general")
        self.assertFalse(classified["pinned"])
        reason = str(classified["reason"])
        self.assertIn("200", reason)
        self.assertIn("importance", reason)
        self.assertIn("0.10", reason)

        pinned = classify_stale_fact(_predicate_fact(pinned=True), now=NOW)
        self.assertFalse(pinned["eligible"])
        self.assertEqual(pinned["skip_reason"], "pinned")
        self.assertTrue(pinned["pinned"])

        young = classify_stale_fact(
            _predicate_fact(
                created_at=(NOW - timedelta(days=10)).isoformat()
            ),
            now=NOW,
        )
        self.assertFalse(young["eligible"])
        self.assertEqual(young["skip_reason"], "too_young")
        self.assertEqual(young["fact_id"], 7)


class StaleLifecycleTestBase(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="lm-stale-phase-b-")
        self.home = Path(self._tmp.name)
        (self.home / "local_memory.json").write_text("{}", encoding="utf-8")
        self.store = MemoryStore(self.home / "local_memory.db")

    def tearDown(self) -> None:
        with contextlib.suppress(Exception):
            self.store.close()
        self._tmp.cleanup()

    def _write_config(self, config: dict) -> None:
        (self.home / "local_memory.json").write_text(
            json.dumps(config), encoding="utf-8"
        )

    def _cli(self, *argv: str) -> tuple[int, str, str]:
        parser = _build_parser()
        args = parser.parse_args(["local-memory", *argv])
        stdout, stderr = io.StringIO(), io.StringIO()
        with mock.patch.object(cli, "_home", return_value=self.home):
            with contextlib.redirect_stdout(stdout):
                with contextlib.redirect_stderr(stderr):
                    code = args.func(args)
        return code, stdout.getvalue(), stderr.getvalue()

    def _seed(self, text: str, **kwargs: object) -> int:
        return _seed_fact(self.store, text, **kwargs)

    def _seed_mixed_fixture(self) -> dict[str, int]:
        return {
            "eligible": self._seed(
                "Stale low value note", days_old=200, importance=0.1
            ),
            "pinned": self._seed(
                "Pinned stale note",
                days_old=200,
                importance=0.1,
                pinned=True,
            ),
            "protected": self._seed(
                "Stale user preference",
                days_old=200,
                importance=0.1,
                category="user_pref",
            ),
            "young": self._seed(
                "Young low value note", days_old=10, importance=0.1
            ),
            "recalled": self._seed(
                "Recalled old note",
                days_old=200,
                importance=0.1,
                recall_count=2,
            ),
            "high": self._seed(
                "Important old note", days_old=200, importance=0.8
            ),
        }

    @contextlib.contextmanager
    def _extra_store(self):
        tmp = tempfile.TemporaryDirectory(prefix="lm-stale-extra-")
        store = MemoryStore(Path(tmp.name) / "local_memory.db")
        try:
            yield store
        finally:
            store.close()
            tmp.cleanup()

    def _assert_stale_report_shape(self, action: dict) -> None:
        self.assertTrue(
            STALE_REPORT_KEYS <= set(action),
            sorted(STALE_REPORT_KEYS - set(action)),
        )
        self.assertEqual(
            set(action["thresholds"]),
            {"age_days", "min_importance"},
        )
        self.assertEqual(action["thresholds"]["age_days"], 180)
        self.assertEqual(action["thresholds"]["min_importance"], 0.35)
        self.assertEqual(set(action["skipped_counts"]), set(SKIP_REASONS))
        self.assertEqual(
            set(action["skipped_ids_by_reason"]), set(SKIP_REASONS)
        )
        for item in action["eligible"]:
            self.assertTrue(ELIGIBLE_ITEM_KEYS <= set(item))
        for item in action["skipped"]:
            self.assertTrue(SKIPPED_ITEM_KEYS <= set(item))


class StaleScanAndArchiveTests(StaleLifecycleTestBase):
    def test_scan_stale_facts_classifies_every_skip_reason(self) -> None:
        empty = scan_stale_facts(self.store)
        self.assertTrue(empty["ok"])
        self.assertTrue(empty["read_only"])
        self.assertTrue(empty["dry_run"])
        self.assertEqual(empty["facts_scanned"], 0)
        self.assertEqual(empty["facts_total"], 0)
        self.assertFalse(empty["partial"])
        self.assertEqual(empty["eligible"], [])
        self.assertEqual(empty["eligible_ids"], [])
        self.assertEqual(empty["eligible_count"], 0)
        self.assertEqual(empty["skipped"], [])
        self.assertEqual(set(empty["skipped_counts"]), set(SKIP_REASONS))
        self.assertEqual(set(empty["skipped_counts"].values()), {0})
        self.assertEqual(
            empty["skipped_ids_by_reason"],
            {reason: [] for reason in SKIP_REASONS},
        )

        ids = self._seed_mixed_fixture()
        before = _snapshot(self.store)
        report = scan_stale_facts(self.store)
        self.assertEqual(_snapshot(self.store), before)

        self.assertEqual(
            report["thresholds"],
            {"age_days": 180, "min_importance": 0.35},
        )
        self.assertEqual(report["facts_scanned"], 6)
        self.assertEqual(report["facts_total"], 6)
        self.assertFalse(report["partial"])
        self.assertGreaterEqual(report["scan_limit"], report["facts_scanned"])
        self.assertEqual(report["eligible_ids"], [ids["eligible"]])
        self.assertEqual(report["eligible_count"], 1)
        self.assertEqual(len(report["eligible"]), 1)

        eligible = report["eligible"][0]
        self.assertEqual(eligible["fact_id"], ids["eligible"])
        self.assertEqual(eligible["id"], ids["eligible"])
        self.assertEqual(eligible["category"], "general")
        self.assertEqual(eligible["text"], "Stale low value note")
        self.assertAlmostEqual(eligible["age_days"], 200.0, delta=0.2)
        self.assertAlmostEqual(eligible["importance"], 0.1, places=3)
        self.assertIn("never recalled", eligible["reason"])
        self.assertIn("200d old", eligible["reason"])
        self.assertIn("importance 0.10", eligible["reason"])

        expected_reasons = {
            ids["pinned"]: "pinned",
            ids["protected"]: "protected_category",
            ids["young"]: "too_young",
            ids["recalled"]: "recalled",
            ids["high"]: "importance_too_high",
        }
        self.assertEqual(len(report["skipped"]), 5)
        skipped_by_id: dict[int, dict] = {}
        for item in report["skipped"]:
            skipped_by_id[int(item["fact_id"])] = item
        self.assertEqual(set(skipped_by_id), set(expected_reasons))
        self.assertEqual(
            {fid: item["reason"] for fid, item in skipped_by_id.items()},
            expected_reasons,
        )
        self.assertAlmostEqual(
            skipped_by_id[ids["young"]]["age_days"], 10.0, delta=0.2
        )
        self.assertAlmostEqual(
            skipped_by_id[ids["high"]]["importance"], 0.8, places=3
        )
        self.assertEqual(
            report["skipped_counts"],
            {
                "pinned": 1,
                "protected_category": 1,
                "too_young": 1,
                "recalled": 1,
                "importance_too_high": 1,
            },
        )
        self.assertEqual(
            report["skipped_ids_by_reason"],
            {
                "pinned": [ids["pinned"]],
                "protected_category": [ids["protected"]],
                "too_young": [ids["young"]],
                "recalled": [ids["recalled"]],
                "importance_too_high": [ids["high"]],
            },
        )

    def test_scan_stale_facts_limit_marks_partial_coverage(self) -> None:
        first_eligible = self._seed(
            "Old low note one", days_old=200, importance=0.1
        )
        protected = self._seed(
            "Old preference note",
            days_old=200,
            importance=0.1,
            category="user_pref",
        )
        second_eligible = self._seed(
            "Old low note two", days_old=200, importance=0.1
        )
        young = self._seed("Recent note", days_old=10, importance=0.1)

        partial = scan_stale_facts(self.store, limit=2)
        self.assertEqual(partial["facts_scanned"], 2)
        self.assertEqual(partial["facts_total"], 4)
        self.assertTrue(partial["partial"])
        self.assertEqual(partial["scan_limit"], 2)
        self.assertEqual(partial["eligible_ids"], [first_eligible])
        self.assertEqual(partial["eligible_count"], 1)
        self.assertEqual(
            [item["fact_id"] for item in partial["skipped"]], [protected]
        )
        self.assertEqual(partial["skipped_counts"]["protected_category"], 1)
        self.assertEqual(partial["skipped_counts"]["too_young"], 0)

        full = scan_stale_facts(self.store, limit=10)
        self.assertEqual(full["facts_scanned"], 4)
        self.assertEqual(full["facts_total"], 4)
        self.assertFalse(full["partial"])
        self.assertEqual(full["scan_limit"], 10)
        self.assertEqual(
            full["eligible_ids"], [first_eligible, second_eligible]
        )
        self.assertEqual(full["skipped_counts"]["protected_category"], 1)
        self.assertEqual(full["skipped_counts"]["too_young"], 1)
        self.assertIn(young, {item["fact_id"] for item in full["skipped"]})

    def test_archive_stale_facts_dry_run_is_read_only_and_defaults(self) -> None:
        ids = self._seed_mixed_fixture()
        before = _snapshot(self.store)
        report = archive_stale_facts(self.store)
        self.assertEqual(_snapshot(self.store), before)
        self._assert_stale_report_shape(report)
        self.assertTrue(report["ok"])
        self.assertTrue(report["read_only"])
        self.assertTrue(report["dry_run"])
        self.assertFalse(report["apply"])
        self.assertFalse(report["applied"])
        self.assertEqual(report["actor"], "cli-maintain")
        self.assertEqual(report["reason"], "stale archive")
        self.assertEqual(report["facts_scanned"], 6)
        self.assertEqual(report["facts_total"], 6)
        self.assertFalse(report["partial"])
        self.assertEqual(report["eligible_ids"], [ids["eligible"]])
        self.assertEqual(report["eligible_count"], 1)
        self.assertEqual(report["would_archive"], [ids["eligible"]])
        self.assertEqual(report["archived"], [])
        self.assertEqual(report["archived_ids"], [])
        self.assertEqual(report["archived_count"], 0)
        self.assertEqual(report["skipped_at_apply"], [])
        self.assertEqual(report["errors"], [])

        custom = archive_stale_facts(
            self.store, apply=False, actor="bot", reason="cleanup preview"
        )
        self.assertTrue(custom["dry_run"])
        self.assertEqual(custom["actor"], "bot")
        self.assertEqual(custom["reason"], "cleanup preview")
        self.assertEqual(custom["would_archive"], [ids["eligible"]])
        self.assertEqual(custom["archived_count"], 0)
        self.assertEqual(_snapshot(self.store), before)

    def test_archive_stale_facts_apply_soft_archives_only_eligible(self) -> None:
        ids = self._seed_mixed_fixture()
        embedder = HashEmbeddingProvider(128)
        index = EmbeddingIndex(self.store.db_path, embedder)
        try:
            index.upsert(
                "fact",
                ids["eligible"],
                embedder.embed_one("Stale low value note"),
            )
            index.upsert(
                "fact",
                ids["protected"],
                embedder.embed_one("Stale user preference"),
            )
        finally:
            index.close()
        before_facts = _fact_rows(self.store)
        self.assertEqual(
            sorted(_embedding_owner_ids(self.store)),
            sorted([str(ids["eligible"]), str(ids["protected"])]),
        )
        history_before = len(_history_rows(self.store))

        with mock.patch.object(
            self.store, "forget_fact", wraps=self.store.forget_fact
        ) as forget_spy:
            report = archive_stale_facts(
                self.store,
                apply=True,
                actor="cleanup-bot",
                reason="phase b cleanup",
            )
        forget_spy.assert_called_once_with(
            ids["eligible"],
            hard=False,
            allow_pinned_override=False,
            actor="cleanup-bot",
            reason="phase b cleanup",
            stale_only=True,
        )
        self._assert_stale_report_shape(report)
        self.assertTrue(report["ok"])
        self.assertTrue(report["apply"])
        self.assertTrue(report["applied"])
        self.assertFalse(report["read_only"])
        self.assertFalse(report["dry_run"])
        self.assertEqual(report["actor"], "cleanup-bot")
        self.assertEqual(report["reason"], "phase b cleanup")
        self.assertEqual(report["archived_ids"], [ids["eligible"]])
        self.assertEqual(report["archived_count"], 1)
        self.assertEqual(len(report["archived"]), 1)
        self.assertEqual(
            report["archived"][0]["fact_id"], ids["eligible"]
        )
        self.assertEqual(report["archived"][0]["actor"], "cleanup-bot")
        self.assertEqual(
            report["archived"][0]["reason"], "phase b cleanup"
        )
        self.assertEqual(report["would_archive"], [])
        self.assertEqual(report["skipped_at_apply"], [])
        self.assertEqual(report["errors"], [])

        facts_now = _fact_rows(self.store)
        self.assertEqual(set(facts_now), set(before_facts))
        archived_row = facts_now[ids["eligible"]]
        self.assertIsNotNone(archived_row["valid_to"])
        self.assertIsNone(archived_row["superseded_by"])
        self.assertEqual(archived_row["text"], "Stale low value note")
        self.assertIsNone(self.store.get_fact(ids["eligible"]))
        active_ids = {
            int(row["id"]) for row in self.store.list_active_facts(limit=100)
        }
        self.assertNotIn(ids["eligible"], active_ids)
        for key in ("pinned", "protected", "young", "recalled", "high"):
            fact_id = ids[key]
            self.assertEqual(facts_now[fact_id], before_facts[fact_id])
            self.assertIn(fact_id, active_ids)
            actions = [
                row["action"] for row in _history_rows(self.store, fact_id)
            ]
            self.assertNotIn("forget", actions)

        history = _history_rows(self.store, ids["eligible"])
        forget_rows = [row for row in history if row["action"] == "forget"]
        self.assertEqual(len(forget_rows), 1)
        self.assertEqual(forget_rows[0]["old_text"], "Stale low value note")
        self.assertIsNone(forget_rows[0]["new_text"])
        metadata = json.loads(forget_rows[0]["metadata"])
        self.assertEqual(metadata.get("actor"), "cleanup-bot")
        self.assertEqual(metadata.get("reason"), "phase b cleanup")
        self.assertEqual(len(_history_rows(self.store)), history_before + 1)

        self.assertEqual(_embedding_owner_ids(self.store), [str(ids["protected"])])
        check_index = EmbeddingIndex(
            self.store.db_path, HashEmbeddingProvider(128)
        )
        try:
            self.assertEqual(check_index.count("fact"), 1)
        finally:
            check_index.close()

    def test_archive_stale_facts_apply_records_default_audit(self) -> None:
        fact_id = self._seed(
            "Old low value note", days_old=200, importance=0.1
        )
        report = archive_stale_facts(self.store, apply=True)
        self.assertEqual(report["actor"], "cli-maintain")
        self.assertEqual(report["reason"], "stale archive")
        self.assertEqual(report["archived_ids"], [fact_id])
        forget_rows = [
            row
            for row in _history_rows(self.store, fact_id)
            if row["action"] == "forget"
        ]
        self.assertEqual(len(forget_rows), 1)
        metadata = json.loads(forget_rows[0]["metadata"])
        self.assertEqual(metadata.get("actor"), "cli-maintain")
        self.assertEqual(metadata.get("reason"), "stale archive")

    def test_archive_stale_facts_rechecks_changed_facts_before_archiving(
        self,
    ) -> None:
        expected = {
            "pinned": "pinned",
            "recalled": "recalled",
            "importance_too_high": "importance_too_high",
            "too_young": "too_young",
            "not_active": "not_active",
        }
        for kind, reason in expected.items():
            with self.subTest(kind=kind), self._extra_store() as store:
                fact_id = _seed_fact(
                    store,
                    "Old low value note",
                    days_old=200,
                    importance=0.1,
                )
                report = _archive_with_mutation(store, fact_id, kind)
                self.assertEqual(report["eligible_ids"], [fact_id])
                self.assertEqual(report["eligible_count"], 1)
                self.assertEqual(report["archived"], [])
                self.assertEqual(report["archived_ids"], [])
                self.assertEqual(report["archived_count"], 0)
                self.assertEqual(report["errors"], [])
                self.assertEqual(
                    report["skipped_at_apply"],
                    [{"fact_id": fact_id, "reason": reason}],
                )
                actions = [
                    row["action"] for row in _history_rows(store, fact_id)
                ]
                self.assertNotIn("forget", actions)
                row = _fact_rows(store)[fact_id]
                if kind == "not_active":
                    self.assertIsNotNone(row["valid_to"])
                    self.assertIsNone(store.get_fact(fact_id))
                else:
                    self.assertIsNone(row["valid_to"])
                    self.assertIsNotNone(store.get_fact(fact_id))

    def test_archive_stale_facts_is_idempotent(self) -> None:
        fact_id = self._seed(
            "Old low value note", days_old=200, importance=0.1
        )
        self._seed("Recent active note", days_old=5, importance=0.1)
        first = archive_stale_facts(self.store, apply=True)
        self.assertEqual(first["archived_ids"], [fact_id])
        after_first_facts = _fact_rows(self.store)
        after_first_history = _history_rows(self.store)

        second = archive_stale_facts(self.store, apply=True)
        self.assertEqual(second["eligible"], [])
        self.assertEqual(second["eligible_ids"], [])
        self.assertEqual(second["eligible_count"], 0)
        self.assertEqual(second["archived"], [])
        self.assertEqual(second["archived_ids"], [])
        self.assertEqual(second["archived_count"], 0)
        self.assertEqual(second["would_archive"], [])
        self.assertEqual(second["skipped_at_apply"], [])
        self.assertEqual(second["errors"], [])
        self.assertEqual(second["facts_scanned"], 1)
        self.assertEqual(second["facts_total"], 1)
        self.assertFalse(second["partial"])
        self.assertEqual(second["skipped_counts"]["too_young"], 1)
        self.assertEqual(_fact_rows(self.store), after_first_facts)
        self.assertEqual(_history_rows(self.store), after_first_history)

    def test_archive_stale_facts_limit_only_archives_scanned_facts(self) -> None:
        first = self._seed("Old low note one", days_old=200, importance=0.1)
        second = self._seed("Old low note two", days_old=200, importance=0.1)
        third = self._seed("Old low note three", days_old=200, importance=0.1)
        report = archive_stale_facts(self.store, apply=True, limit=2)
        self.assertEqual(report["facts_scanned"], 2)
        self.assertEqual(report["facts_total"], 3)
        self.assertTrue(report["partial"])
        self.assertEqual(report["scan_limit"], 2)
        self.assertEqual(report["eligible_ids"], [first, second])
        self.assertEqual(report["eligible_count"], 2)
        self.assertEqual(report["archived_ids"], [first, second])
        self.assertEqual(report["archived_count"], 2)
        self.assertIsNone(self.store.get_fact(first))
        self.assertIsNone(self.store.get_fact(second))
        self.assertIsNotNone(self.store.get_fact(third))
        actions = [row["action"] for row in _history_rows(self.store, third)]
        self.assertNotIn("forget", actions)

    def test_archive_stale_facts_dry_run_works_on_readonly_store(self) -> None:
        fact_id = self._seed(
            "Old low value note", days_old=200, importance=0.1
        )
        before = _snapshot(self.store)
        with ReadOnlyStore(self.store.db_path) as readonly:
            scan = scan_stale_facts(readonly)
            self.assertEqual(scan["eligible_ids"], [fact_id])
            self.assertEqual(scan["facts_total"], 1)
            dry = archive_stale_facts(
                readonly, actor="bot", reason="readonly preview"
            )
            self.assertTrue(dry["dry_run"])
            self.assertEqual(dry["would_archive"], [fact_id])
            self.assertEqual(dry["archived_count"], 0)
            with self.assertRaises(ValueError):
                archive_stale_facts(readonly, apply=True)
        self.assertEqual(_snapshot(self.store), before)


class StaleCrossSurfaceTests(StaleLifecycleTestBase):
    def test_review_displays_pinned_and_non_pinned_stale_items_without_writes(
        self,
    ) -> None:
        eligible = self._seed(
            "Stale low value note", days_old=200, importance=0.1
        )
        pinned = self._seed(
            "Pinned stale note",
            days_old=200,
            importance=0.1,
            pinned=True,
        )
        before = _snapshot(self.store)

        queue = build_review_queue(
            self.store, workspace_id="", scope_ids=[""]
        )
        self.assertEqual(queue["counts"]["stale"], 2)
        stale_items = {
            int(item["fact_id"]): item
            for item in queue["items"]
            if item["kind"] == "stale"
        }
        self.assertEqual(set(stale_items), {eligible, pinned})
        self.assertEqual(
            stale_items[eligible]["actions"], ["archive", "inspect"]
        )
        self.assertEqual(stale_items[pinned]["actions"], ["inspect"])
        for item in stale_items.values():
            self.assertIn("days old", item["reason"])
            self.assertIn("importance", item["reason"])
        self.assertEqual(_snapshot(self.store), before)

        code, out, err = self._cli("review", "--json")
        self.assertEqual(code, 0, err)
        payload = json.loads(out)
        self.assertEqual(payload["counts"]["stale"], 2)
        cli_items = {
            int(item["fact_id"]): item
            for item in payload["items"]
            if item["kind"] == "stale"
        }
        self.assertEqual(set(cli_items), {eligible, pinned})
        self.assertEqual(
            cli_items[eligible]["actions"], ["archive", "inspect"]
        )
        self.assertEqual(cli_items[pinned]["actions"], ["inspect"])
        self.assertEqual(_snapshot(self.store), before)

    def test_dream_reports_stale_candidates_but_never_archives(self) -> None:
        eligible = self._seed(
            "Cafe recommendation from 2024", days_old=200, importance=0.1
        )
        pinned = self._seed(
            "Pinned preference about tea",
            days_old=200,
            importance=0.1,
            pinned=True,
        )
        history_before = _history_rows(self.store)
        for mode in ("dry_run", "apply"):
            with self.subTest(mode=mode):
                plan = Dreamer(self.store, config={}).run(
                    scope_id="", mode=mode, full=True
                )
                self.assertEqual(plan["stale_candidates"], 1)
                stale_ids = [
                    int(item["fact_id"]) for item in plan["stale"]
                ]
                self.assertEqual(stale_ids, [eligible])
                self.assertNotIn(pinned, stale_ids)
                self.assertIn("age_days", plan["stale"][0])
                self.assertIn("text", plan["stale"][0])
                self.assertIsNotNone(self.store.get_fact(eligible))
                self.assertIsNotNone(self.store.get_fact(pinned))
        self.assertEqual(_history_rows(self.store), history_before)

    def test_maintain_without_stale_leaves_stale_fact_active(self) -> None:
        fact_id = self._seed(
            "Old low value note", days_old=200, importance=0.1
        )
        before = _fact_rows(self.store)[fact_id]
        for argv in (
            ("maintain", "--jobs", "--events", "--provenance", "--json"),
            ("maintain", "--drift-audit", "--json"),
            ("maintain", "--jobs", "--yes", "--json"),
            ("maintain", "--observations", "--yes", "--json"),
        ):
            with self.subTest(argv=argv):
                code, out, err = self._cli(*argv)
                self.assertEqual(code, 0, err)
                payload = json.loads(out)
                self.assertNotIn("stale", payload["actions"])
                self.assertIsNotNone(self.store.get_fact(fact_id))
                actions = [
                    row["action"]
                    for row in _history_rows(self.store, fact_id)
                ]
                self.assertNotIn("forget", actions)
        self.assertEqual(_fact_rows(self.store)[fact_id], before)


class MaintainStaleParserTests(unittest.TestCase):
    def _parser(self) -> argparse.ArgumentParser:
        return _build_parser()

    def test_maintain_stale_flags_and_defaults(self) -> None:
        args = self._parser().parse_args(
            ["local-memory", "maintain", "--stale"]
        )
        self.assertTrue(args.stale)
        self.assertEqual(args.by, "cli-maintain")
        self.assertEqual(args.reason, "")
        self.assertFalse(args.yes)
        self.assertFalse(args.dry_run)

        defaults = self._parser().parse_args(["local-memory", "maintain"])
        self.assertFalse(defaults.stale)
        self.assertEqual(defaults.by, "cli-maintain")
        self.assertEqual(defaults.reason, "")

        explicit = self._parser().parse_args(
            [
                "local-memory",
                "maintain",
                "--stale",
                "--by",
                "bot",
                "--reason",
                "why",
                "--yes",
                "--dry-run",
            ]
        )
        self.assertTrue(explicit.stale)
        self.assertEqual(explicit.by, "bot")
        self.assertEqual(explicit.reason, "why")
        self.assertTrue(explicit.yes)
        self.assertTrue(explicit.dry_run)

    def test_maintain_preserves_legacy_cleanup_flags(self) -> None:
        args = self._parser().parse_args(
            [
                "local-memory",
                "maintain",
                "--observations",
                "--resolve-exact-duplicates",
                "--by",
                "bot",
                "--reason",
                "why",
            ]
        )
        self.assertTrue(args.observations)
        self.assertTrue(args.resolve_exact_duplicates)
        self.assertEqual(args.by, "bot")
        self.assertEqual(args.reason, "why")


class MaintainStaleCliTests(StaleLifecycleTestBase):
    def test_maintain_stale_dry_run_json_report_is_read_only(self) -> None:
        ids = self._seed_mixed_fixture()
        before = _snapshot(self.store)
        code, out, err = self._cli("maintain", "--stale", "--json")
        self.assertEqual(code, 0, err)
        self.assertEqual(err, "")
        payload = json.loads(out)
        self.assertTrue(payload["ok"])
        self.assertTrue(payload["dry_run"])
        self.assertTrue(payload["read_only"])
        self.assertEqual(set(payload["actions"]), {"stale"})
        action = payload["actions"]["stale"]
        self._assert_stale_report_shape(action)
        self.assertTrue(action["ok"])
        self.assertTrue(action["read_only"])
        self.assertTrue(action["dry_run"])
        self.assertFalse(action["apply"])
        self.assertFalse(action["applied"])
        self.assertEqual(action["actor"], "cli-maintain")
        self.assertEqual(action["reason"], "stale archive")
        self.assertEqual(action["facts_scanned"], 6)
        self.assertEqual(action["facts_total"], 6)
        self.assertFalse(action["partial"])
        self.assertGreaterEqual(action["scan_limit"], action["facts_scanned"])
        self.assertEqual(action["eligible_ids"], [ids["eligible"]])
        self.assertEqual(action["eligible_count"], 1)
        self.assertEqual(len(action["eligible"]), 1)
        eligible_item = action["eligible"][0]
        self.assertEqual(eligible_item["fact_id"], ids["eligible"])
        self.assertEqual(eligible_item["id"], ids["eligible"])
        self.assertEqual(eligible_item["category"], "general")
        self.assertEqual(eligible_item["text"], "Stale low value note")
        self.assertAlmostEqual(eligible_item["age_days"], 200.0, delta=0.2)
        self.assertAlmostEqual(eligible_item["importance"], 0.1, places=3)
        self.assertIn("never recalled", eligible_item["reason"])
        self.assertIn("200d old", eligible_item["reason"])
        self.assertIn("importance 0.10", eligible_item["reason"])
        self.assertEqual(action["would_archive"], [ids["eligible"]])
        self.assertEqual(action["archived"], [])
        self.assertEqual(action["archived_ids"], [])
        self.assertEqual(action["archived_count"], 0)
        self.assertEqual(action["skipped_at_apply"], [])
        self.assertEqual(action["errors"], [])
        self.assertEqual(
            action["skipped_counts"],
            {
                "pinned": 1,
                "protected_category": 1,
                "too_young": 1,
                "recalled": 1,
                "importance_too_high": 1,
            },
        )
        self.assertEqual(
            {
                int(item["fact_id"]): item["reason"]
                for item in action["skipped"]
            },
            {
                ids["pinned"]: "pinned",
                ids["protected"]: "protected_category",
                ids["young"]: "too_young",
                ids["recalled"]: "recalled",
                ids["high"]: "importance_too_high",
            },
        )
        self.assertEqual(
            action["skipped_ids_by_reason"],
            {
                "pinned": [ids["pinned"]],
                "protected_category": [ids["protected"]],
                "too_young": [ids["young"]],
                "recalled": [ids["recalled"]],
                "importance_too_high": [ids["high"]],
            },
        )
        self.assertEqual(_snapshot(self.store), before)

        code, out, err = self._cli(
            "maintain",
            "--stale",
            "--by",
            "bot",
            "--reason",
            "dry run custom",
            "--json",
        )
        self.assertEqual(code, 0, err)
        custom = json.loads(out)["actions"]["stale"]
        self.assertTrue(custom["dry_run"])
        self.assertEqual(custom["actor"], "bot")
        self.assertEqual(custom["reason"], "dry run custom")
        self.assertEqual(custom["would_archive"], [ids["eligible"]])
        self.assertEqual(custom["archived_count"], 0)
        self.assertEqual(_snapshot(self.store), before)

    def test_maintain_stale_dry_run_wins_over_yes(self) -> None:
        fact_id = self._seed(
            "Old low value note", days_old=200, importance=0.1
        )
        before = _snapshot(self.store)
        for argv in (
            ("maintain", "--stale", "--json"),
            ("maintain", "--stale", "--yes", "--dry-run", "--json"),
            ("maintain", "--stale", "--dry-run", "--yes", "--json"),
        ):
            with self.subTest(argv=argv):
                code, out, err = self._cli(*argv)
                self.assertEqual(code, 0, err)
                payload = json.loads(out)
                self.assertTrue(payload["dry_run"])
                self.assertTrue(payload["read_only"])
                action = payload["actions"]["stale"]
                self.assertTrue(action["dry_run"])
                self.assertTrue(action["read_only"])
                self.assertFalse(action["apply"])
                self.assertFalse(action["applied"])
                self.assertEqual(action["archived_count"], 0)
                self.assertEqual(action["archived_ids"], [])
                self.assertEqual(action["would_archive"], [fact_id])
                self.assertEqual(_snapshot(self.store), before)

    def test_maintain_stale_apply_json_soft_archives_and_is_idempotent(
        self,
    ) -> None:
        ids = self._seed_mixed_fixture()
        embedder = HashEmbeddingProvider(128)
        index = EmbeddingIndex(self.store.db_path, embedder)
        try:
            index.upsert(
                "fact",
                ids["eligible"],
                embedder.embed_one("Stale low value note"),
            )
            index.upsert(
                "fact",
                ids["protected"],
                embedder.embed_one("Stale user preference"),
            )
        finally:
            index.close()
        before_facts = _fact_rows(self.store)

        code, out, err = self._cli(
            "maintain",
            "--stale",
            "--yes",
            "--by",
            "cleanup-bot",
            "--reason",
            "phase b cleanup",
            "--json",
        )
        self.assertEqual(code, 0, err)
        self.assertEqual(err, "")
        payload = json.loads(out)
        self.assertFalse(payload["dry_run"])
        self.assertFalse(payload["read_only"])
        action = payload["actions"]["stale"]
        self._assert_stale_report_shape(action)
        self.assertTrue(action["ok"])
        self.assertTrue(action["apply"])
        self.assertTrue(action["applied"])
        self.assertFalse(action["read_only"])
        self.assertFalse(action["dry_run"])
        self.assertEqual(action["actor"], "cleanup-bot")
        self.assertEqual(action["reason"], "phase b cleanup")
        self.assertEqual(action["archived_ids"], [ids["eligible"]])
        self.assertEqual(action["archived_count"], 1)
        self.assertEqual(len(action["archived"]), 1)
        self.assertEqual(
            action["archived"][0]["fact_id"], ids["eligible"]
        )
        self.assertEqual(action["would_archive"], [])
        self.assertEqual(action["skipped_at_apply"], [])
        self.assertEqual(action["errors"], [])

        facts_now = _fact_rows(self.store)
        self.assertEqual(set(facts_now), set(before_facts))
        archived = facts_now[ids["eligible"]]
        self.assertIsNotNone(archived["valid_to"])
        self.assertIsNone(archived["superseded_by"])
        self.assertIsNone(self.store.get_fact(ids["eligible"]))
        active_ids = {
            int(row["id"]) for row in self.store.list_active_facts(limit=100)
        }
        self.assertNotIn(ids["eligible"], active_ids)
        for key in ("pinned", "protected", "young", "recalled", "high"):
            fact_id = ids[key]
            self.assertEqual(facts_now[fact_id], before_facts[fact_id])
            self.assertIn(fact_id, active_ids)
            actions = [
                row["action"] for row in _history_rows(self.store, fact_id)
            ]
            self.assertNotIn("forget", actions)

        forget_rows = [
            row
            for row in _history_rows(self.store, ids["eligible"])
            if row["action"] == "forget"
        ]
        self.assertEqual(len(forget_rows), 1)
        self.assertEqual(forget_rows[0]["old_text"], "Stale low value note")
        self.assertIsNone(forget_rows[0]["new_text"])
        metadata = json.loads(forget_rows[0]["metadata"])
        self.assertEqual(metadata.get("actor"), "cleanup-bot")
        self.assertEqual(metadata.get("reason"), "phase b cleanup")
        self.assertEqual(
            _embedding_owner_ids(self.store), [str(ids["protected"])]
        )

        history_count = len(_history_rows(self.store))
        code, out, err = self._cli(
            "maintain", "--stale", "--yes", "--json"
        )
        self.assertEqual(code, 0, err)
        second = json.loads(out)["actions"]["stale"]
        self.assertEqual(second["eligible"], [])
        self.assertEqual(second["eligible_ids"], [])
        self.assertEqual(second["eligible_count"], 0)
        self.assertEqual(second["archived"], [])
        self.assertEqual(second["archived_ids"], [])
        self.assertEqual(second["archived_count"], 0)
        self.assertEqual(second["would_archive"], [])
        self.assertEqual(second["skipped_at_apply"], [])
        self.assertEqual(second["errors"], [])
        self.assertEqual(second["facts_scanned"], 5)
        self.assertEqual(second["facts_total"], 5)
        self.assertFalse(second["partial"])
        self.assertEqual(len(_history_rows(self.store)), history_count)
        self.assertIsNotNone(self.store.get_fact_any_state(ids["eligible"]))

    def test_maintain_stale_apply_uses_default_audit_metadata(self) -> None:
        fact_id = self._seed(
            "Old low value note", days_old=200, importance=0.1
        )
        code, out, err = self._cli(
            "maintain", "--stale", "--yes", "--json"
        )
        self.assertEqual(code, 0, err)
        action = json.loads(out)["actions"]["stale"]
        self.assertEqual(action["actor"], "cli-maintain")
        self.assertEqual(action["reason"], "stale archive")
        self.assertEqual(action["archived_ids"], [fact_id])
        forget = next(
            row
            for row in _history_rows(self.store, fact_id)
            if row["action"] == "forget"
        )
        metadata = json.loads(forget["metadata"])
        self.assertEqual(metadata.get("actor"), "cli-maintain")
        self.assertEqual(metadata.get("reason"), "stale archive")

    def test_maintain_stale_human_dry_run_output(self) -> None:
        ids = self._seed_mixed_fixture()
        before = _snapshot(self.store)
        code, out, err = self._cli("maintain", "--stale")
        self.assertEqual(code, 0, err)
        self.assertEqual(err, "")
        self.assertIn("local-memory maintain (dry-run)", out)
        self.assertIn("stale", out)
        self.assertIn("6/6 active scanned", out)
        self.assertIn("1 eligible", out)
        self.assertIn("0 archived", out)
        self.assertIn("pinned 1", out)
        self.assertIn("protected category 1", out)
        self.assertIn("too young 1", out)
        self.assertIn("recalled 1", out)
        self.assertIn("importance too high 1", out)
        self.assertIn(f"#{ids['eligible']}", out)
        self.assertIn("never recalled", out)
        self.assertIn("200d old", out)
        self.assertIn("importance 0.10", out)
        eligible_lines = [
            line
            for line in out.splitlines()
            if f"#{ids['eligible']}" in line and "never recalled" in line
        ]
        self.assertEqual(len(eligible_lines), 1)
        self.assertIn("200d old", eligible_lines[0])
        self.assertIn("importance 0.10", eligible_lines[0])
        self.assertIn("dry run", out)
        self.assertIn("no rows changed", out)
        self.assertIn("re-run with --yes", out)
        self.assertEqual(_snapshot(self.store), before)

    def test_maintain_stale_human_apply_output(self) -> None:
        ids = self._seed_mixed_fixture()
        code, out, err = self._cli(
            "maintain",
            "--stale",
            "--yes",
            "--by",
            "cleanup-bot",
            "--reason",
            "phase b cleanup",
        )
        self.assertEqual(code, 0, err)
        self.assertEqual(err, "")
        self.assertIn("local-memory maintain (applied)", out)
        self.assertIn("6/6 active scanned", out)
        self.assertIn("1 eligible", out)
        self.assertIn("1 archived", out)
        self.assertIn("pinned 1", out)
        self.assertIn("protected category 1", out)
        self.assertIn("too young 1", out)
        self.assertIn("recalled 1", out)
        self.assertIn("importance too high 1", out)
        self.assertIn(f"#{ids['eligible']}", out)
        self.assertIn("stale archived", out)
        self.assertIn("200d old", out)
        self.assertIn("importance 0.10", out)
        eligible_lines = [
            line
            for line in out.splitlines()
            if f"#{ids['eligible']}" in line and "never recalled" in line
        ]
        self.assertEqual(len(eligible_lines), 1)
        self.assertIn("200d old", eligible_lines[0])
        self.assertIn("importance 0.10", eligible_lines[0])
        self.assertIn("actor cleanup-bot", out)
        self.assertIn("reason phase b cleanup", out)
        self.assertNotIn("no rows changed", out)
        self.assertNotIn("local-memory maintain (dry-run)", out)

    def test_maintain_stale_validation_rejects_audit_flags_without_stale(
        self,
    ) -> None:
        self._seed_mixed_fixture()
        before = _snapshot(self.store)
        for argv in (
            ("maintain", "--by", "bot", "--json"),
            ("maintain", "--by", "cli-maintain", "--json"),
            ("maintain", "--reason", "why", "--json"),
            ("maintain", "--reason", "", "--json"),
            ("maintain", "--by", "bot", "--reason", "why", "--json"),
            ("maintain", "--observations", "--by", "bot", "--json"),
            ("maintain", "--observations", "--reason", "why", "--json"),
        ):
            with self.subTest(argv=argv):
                code, out, err = self._cli(*argv)
                self.assertEqual(code, 2)
                self.assertEqual(out, "")
                self.assertIn("--stale", err)
                self.assertEqual(_snapshot(self.store), before)

        code, out, err = self._cli("maintain")
        self.assertEqual(code, 2)
        self.assertEqual(out, "")
        self.assertIn("choose --jobs", err)
        self.assertIn("--stale", err)
        self.assertEqual(_snapshot(self.store), before)

    def test_maintain_legacy_cleanup_actor_reason_still_works(self) -> None:
        stale_id = self._seed(
            "Old low value note", days_old=200, importance=0.1
        )
        self.store.add_fact("The user prefers dark mode", category="general")
        self.store.add_observation(
            "s-dup", "The user prefers dark mode", type="general"
        )
        code, out, err = self._cli(
            "maintain",
            "--observations",
            "--resolve-exact-duplicates",
            "--by",
            "review-bot",
            "--reason",
            "phase-a dedupe",
            "--json",
        )
        self.assertEqual(code, 0, err)
        self.assertEqual(err, "")
        payload = json.loads(out)
        self.assertNotIn("stale", payload["actions"])
        action = payload["actions"]["observations"]
        cleanup = action["duplicate_cleanup"]
        self.assertTrue(cleanup["dry_run"])
        self.assertEqual(cleanup["actor"], "review-bot")
        self.assertEqual(cleanup["reason"], "phase-a dedupe")
        self.assertGreaterEqual(cleanup["eligible"], 1)
        self.assertIsNotNone(self.store.get_fact(stale_id))
        actions = [
            row["action"] for row in _history_rows(self.store, stale_id)
        ]
        self.assertNotIn("forget", actions)

    def test_maintain_existing_actions_and_human_output_unchanged(self) -> None:
        fact_id = self._seed(
            "Old low value note", days_old=200, importance=0.1
        )
        before = _fact_rows(self.store)[fact_id]
        code, out, err = self._cli(
            "maintain", "--jobs", "--events", "--provenance", "--json"
        )
        self.assertEqual(code, 0, err)
        payload = json.loads(out)
        self.assertEqual(
            set(payload["actions"]), {"jobs", "events", "provenance"}
        )
        self.assertNotIn("stale", payload["actions"])

        code, out, err = self._cli(
            "maintain", "--jobs", "--events", "--provenance"
        )
        self.assertEqual(code, 0, err)
        self.assertEqual(err, "")
        lines = out.splitlines()
        self.assertEqual(lines[0], "local-memory maintain (dry-run)")
        self.assertTrue(
            any(
                line.startswith("  jobs")
                and "0 eligible" in line
                and "0 deleted" in line
                and "keep newest 1000" in line
                for line in lines
            )
        )
        self.assertTrue(
            any(
                line.startswith("  events")
                and "0 eligible" in line
                and "0 deleted" in line
                and "0 summaries created" in line
                for line in lines
            )
        )
        self.assertTrue(
            any(
                line.startswith("  provenance")
                and "0 facts, 0 observations, 0 observation events dangling"
                in line
                and "0 facts cleared" in line
                and "0 observations cleared" in line
                and "0 observation events cleared" in line
                for line in lines
            )
        )
        self.assertIn(
            "  dry run       no rows changed; re-run with --yes to apply", out
        )
        self.assertNotIn("stale", out)

        code, out, err = self._cli(
            "maintain", "--jobs", "--yes", "--json"
        )
        self.assertEqual(code, 0, err)
        applied = json.loads(out)
        self.assertEqual(set(applied["actions"]), {"jobs"})
        self.assertNotIn("stale", applied["actions"])
        self.assertEqual(_fact_rows(self.store)[fact_id], before)
        actions = [
            row["action"] for row in _history_rows(self.store, fact_id)
        ]
        self.assertNotIn("forget", actions)


class RestoreRoundTripTests(StaleLifecycleTestBase):
    def test_stale_archive_then_restore_requeues_hash_embedding(self) -> None:
        self._write_config(
            {
                "semantic_recall": True,
                "embedding_provider": "hash",
                "embedding_dimensions": 128,
            }
        )
        fact_id = self._seed(
            "User keeps jasmine tea in the pantry",
            days_old=200,
            importance=0.1,
        )
        code, out, err = self._cli(
            "maintain", "--stale", "--yes", "--json"
        )
        self.assertEqual(code, 0, err)
        self.assertEqual(
            json.loads(out)["actions"]["stale"]["archived_ids"], [fact_id]
        )
        self.assertIsNone(self.store.get_fact(fact_id))

        code, out, err = self._cli("restore", str(fact_id))
        self.assertEqual(code, 0, err)
        self.assertEqual(err, "")
        payload = json.loads(out)
        self.assertEqual(payload["status"], "restored")
        self.assertEqual(payload["id"], fact_id)
        self.assertTrue(payload["embedding_queued"])

        active = self.store.get_fact(fact_id)
        self.assertIsNotNone(active)
        self.assertEqual(active["text"], "User keeps jasmine tea in the pantry")
        active_ids = {
            int(row["id"]) for row in self.store.list_active_facts(limit=100)
        }
        self.assertIn(fact_id, active_ids)
        row = self.store.get_fact_any_state(fact_id)
        self.assertIsNone(row["valid_to"])
        self.assertIsNone(row["superseded_by"])
        actions = [item["action"] for item in _history_rows(self.store, fact_id)]
        self.assertIn("forget", actions)
        self.assertIn("restore", actions)
        self.assertEqual(actions[-1], "restore")

        embedder = HashEmbeddingProvider(128)
        index = EmbeddingIndex(self.store.db_path, embedder)
        try:
            self.assertEqual(index.count("fact"), 1)
            scores = index.scores(embedder.embed_one("jasmine tea"), "fact")
            self.assertIn(str(fact_id), scores)
        finally:
            index.close()

    def test_stale_archive_then_restore_without_embedder(self) -> None:
        fact_id = self._seed(
            "Old note about a cafe", days_old=200, importance=0.1
        )
        code, out, err = self._cli(
            "maintain", "--stale", "--yes", "--json"
        )
        self.assertEqual(code, 0, err)
        self.assertEqual(
            json.loads(out)["actions"]["stale"]["archived_ids"], [fact_id]
        )
        self.assertIsNone(self.store.get_fact(fact_id))

        code, out, err = self._cli("restore", str(fact_id))
        self.assertEqual(code, 0, err)
        self.assertEqual(err, "")
        payload = json.loads(out)
        self.assertEqual(payload["status"], "restored")
        self.assertFalse(payload["embedding_queued"])
        self.assertIsNotNone(self.store.get_fact(fact_id))
        self.assertIn(
            fact_id,
            {
                int(row["id"])
                for row in self.store.list_active_facts(limit=100)
            },
        )
        actions = [item["action"] for item in _history_rows(self.store, fact_id)]
        self.assertIn("restore", actions)
        self.assertEqual(actions[-1], "restore")
        self.assertEqual(_embedding_owner_ids(self.store), [])


class StaleSchemaCompatibilityTests(StaleLifecycleTestBase):
    def test_schema_is_v24_with_provenance_columns(self) -> None:
        expected_facts_columns = [
            "id",
            "category",
            "peer_id",
            "workspace_id",
            "scope_id",
            "text",
            "keywords",
            "importance",
            "confidence",
            "trust",
            "valid_from",
            "valid_to",
            "superseded_by",
            "supersede_reason",
            "source_event_id",
            "source",
            "created_at",
            "updated_at",
            "occurred_at",
            "learned_at",
            "last_recalled_at",
            "recall_count",
            "trust_tier",
            "pinned",
            "quarantine_reason",
            "source_session_id",
            "recorded_at",
            "superseded_at",
            "memory_kind",
            "provenance_kind",
            "source_span_start",
            "source_span_end",
            "derived_from",
        ]
        expected_history_columns = [
            "id",
            "fact_id",
            "action",
            "old_text",
            "new_text",
            "created_at",
            "metadata",
        ]

        def schema() -> tuple[int, int, list[str], list[str]]:
            user_version = int(
                self.store._conn.execute("PRAGMA user_version").fetchone()[0]
            )
            meta_row = self.store._conn.execute(
                "SELECT value FROM meta WHERE key = 'schema_version'"
            ).fetchone()
            facts_columns = [
                row[1]
                for row in self.store._conn.execute("PRAGMA table_info(facts)")
            ]
            history_columns = [
                row[1]
                for row in self.store._conn.execute(
                    "PRAGMA table_info(fact_history)"
                )
            ]
            return user_version, int(meta_row["value"]), facts_columns, history_columns

        self.assertEqual(SCHEMA_VERSION, 24)
        user_version, meta_version, facts_columns, history_columns = schema()
        self.assertEqual(user_version, 24)
        self.assertEqual(meta_version, 24)
        self.assertEqual(facts_columns, expected_facts_columns)
        self.assertEqual(history_columns, expected_history_columns)
        self.assertFalse(
            [column for column in facts_columns if "stale" in column]
        )

        self._seed("Old low value note", days_old=200, importance=0.1)
        report = archive_stale_facts(self.store, apply=True)
        self.assertEqual(report["archived_count"], 1)
        self.assertEqual(
            schema(), (24, 24, expected_facts_columns, expected_history_columns)
        )


if __name__ == "__main__":
    unittest.main()
