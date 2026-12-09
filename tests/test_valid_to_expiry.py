"""Time-bound fact extraction and soft-expiry retrieval tests."""

from __future__ import annotations

import sys
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.extraction import ObservationResolver, parse_extraction_result
from core.recall import filter_profile_for_prefetch, select_facts
from core.store import SCHEMA_VERSION, MemoryStore


def _future_iso(days: int = 30) -> str:
    return (
        datetime.now(timezone.utc) + timedelta(days=days)
    ).isoformat(timespec="seconds")


def _past_iso(days: int = 2) -> str:
    return (
        datetime.now(timezone.utc) - timedelta(days=days)
    ).isoformat(timespec="seconds")


class ExtractionValidToTests(unittest.TestCase):
    def test_parser_populates_and_sanitizes_valid_to(self) -> None:
        observations = parse_extraction_result(
            {
                "observations": [
                    {
                        "text": "Meeting on January 8, 2027",
                        "type": "event",
                        "confidence": 0.9,
                        "evidence": "Meeting on January 8, 2027",
                        "valid_to": "2027-01-09",
                    },
                    {
                        "text": "User prefers tea",
                        "type": "preference",
                        "confidence": 0.9,
                        "evidence": "I prefer tea",
                        "valid_to": "not-a-date",
                    },
                    {
                        "text": "Weekly standup on Mondays",
                        "type": "event",
                        "confidence": 0.8,
                        "evidence": "weekly standup",
                    },
                ]
            }
        )
        by_text = {row["text"]: row for row in observations}
        self.assertEqual(
            by_text["Meeting on January 8, 2027"]["valid_to"],
            "2027-01-09T00:00:00+00:00",
        )
        self.assertIsNone(by_text["User prefers tea"]["valid_to"])
        self.assertIsNone(by_text["Weekly standup on Mondays"]["valid_to"])

    def test_resolver_carries_valid_to_into_fact(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-valid-to-") as tmp:
            store = MemoryStore(Path(tmp) / "tui.db")
            try:
                resolver = ObservationResolver(store)
                result = resolver.resolve(
                    {
                        "text": "Conference talk on 2027-02-03",
                        "type": "event",
                        "confidence": 0.95,
                        "valid_to": "2027-02-04",
                    }
                )
                self.assertEqual(result["status"], "created")
                row = store.get_fact(int(result["fact_id"]))
                self.assertIsNotNone(row)
                self.assertTrue(
                    str(row["valid_to"]).startswith("2027-02-04")
                )
            finally:
                store.close()


class SoftExpiryRetrievalTests(unittest.TestCase):
    def test_expired_facts_are_hidden_but_retained(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-valid-to-") as tmp:
            store = MemoryStore(Path(tmp) / "tui.db")
            try:
                future = store.add_fact(
                    "futureonly planning event",
                    category="event",
                    valid_to="2027-01-09",
                )
                expired = store.add_fact(
                    "expiredonly planning event",
                    category="event",
                    valid_to=_past_iso(),
                )

                future_hits = store.search(
                    "futureonly", limit=10, record_recall=False
                )
                expired_hits = store.search(
                    "expiredonly", limit=10, record_recall=False
                )
                self.assertEqual(
                    [row["text"] for row in future_hits],
                    ["futureonly planning event"],
                )
                self.assertEqual(expired_hits, [])

                active = store.list_facts(limit=20)
                self.assertIn(
                    "futureonly planning event",
                    [row["text"] for row in active],
                )
                self.assertNotIn(
                    "expiredonly planning event",
                    [row["text"] for row in active],
                )

                expired_rows = store.list_expired_facts(limit=20)
                self.assertEqual(
                    [row["text"] for row in expired_rows],
                    ["expiredonly planning event"],
                )
                self.assertEqual(
                    [row["text"] for row in store.list_trashed_facts(limit=20)],
                    [],
                )
                self.assertIsNone(store.get_fact(int(expired["id"])))
                self.assertIsNotNone(store.get_fact(int(future["id"])))

                with store._lock:
                    retained = store._conn.execute(
                        "SELECT COUNT(*) AS n FROM facts WHERE id = ?",
                        (int(expired["id"]),),
                    ).fetchone()["n"]
                self.assertEqual(retained, 1)
            finally:
                store.close()

    def test_select_facts_filters_expired_rows(self) -> None:
        selected = select_facts(
            [
                {
                    "id": 1,
                    "text": "expired",
                    "trust": 1.0,
                    "valid_to": _past_iso(),
                },
                {
                    "id": 2,
                    "text": "future",
                    "trust": 1.0,
                    "valid_to": _future_iso(),
                },
                {"id": 3, "text": "durable", "trust": 1.0, "valid_to": None},
            ],
            limit=10,
            min_trust=0.0,
            skip_builtin_mirrors=False,
        )
        self.assertEqual([row["text"] for row in selected], ["future", "durable"])

    def test_filter_profile_drops_expired_bullets(self) -> None:
        filtered = filter_profile_for_prefetch(
            "- expiredonly planning event\n- User prefers durable notes",
            exclude_texts=["expiredonly planning event"],
        )
        self.assertNotIn("expiredonly", filtered)
        self.assertIn("User prefers durable notes", filtered)

    def test_schema_remains_v21(self) -> None:
        self.assertEqual(SCHEMA_VERSION, 21)
        with tempfile.TemporaryDirectory(prefix="lm-valid-to-") as tmp:
            store = MemoryStore(Path(tmp) / "tui.db")
            try:
                self.assertEqual(store.schema_version(), 21)
            finally:
                store.close()


if __name__ == "__main__":
    unittest.main()
