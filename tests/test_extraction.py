"""Tests for Phase 2A extraction parsing and observation resolution."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from core.extraction import (
    ObservationResolver,
    cap_extraction_input,
    is_meta_memory_request,
    parse_extraction_result,
    should_extract_turn,
)
from core.store import MemoryStore


class ExtractionParserTests(unittest.TestCase):

    def test_trivial_turn_gate_and_input_caps(self) -> None:
        for text in ("oke", "sip", "lanjut", "makasih", "thanks", "ok", "gas", "mantap"):
            self.assertFalse(should_extract_turn(text), text)
        self.assertTrue(should_extract_turn("tolong ingat kode 42"))
        self.assertTrue(should_extract_turn("jangan pakai VSCode lagi"))
        self.assertTrue(should_extract_turn("Aku suka warna biru"))
        user, assistant = cap_extraction_input("u" * 9000, "a" * 9000)
        self.assertEqual(len(user), 6000)
        self.assertEqual(len(assistant), 3000)

    def test_parses_fenced_json_and_filters_secrets(self) -> None:
        payload = """```json
        {"observations": [
          {"text": "User prefers short answers", "type": "preference",
           "confidence": 0.9, "evidence": "prefer short answers"},
          {"text": "API_KEY=sk-test-fixture-not-a-secret", "type": "general",
           "confidence": 0.9, "evidence": "secret"}
        ]}
        ```"""
        rows = parse_extraction_result(payload)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["type"], "preference")
        self.assertEqual(rows[0]["confidence"], 0.9)

    def test_meta_memory_requests_are_dropped_but_durable_facts_survive(self) -> None:
        for text in (
            "Forget memory 42",
            "delete the fact about coffee",
            "lupakan memori proyek alpha",
            "User wants memory about coffee deleted",
            "User wants the staging fact removed",
            "User asked to delete the fact about staging",
            "User asked to forget my old address",
            "tolong hapus catatan proyek lama",
        ):
            self.assertTrue(is_meta_memory_request(text), text)
        for text in (
            "Never run destructive migrations without a backup",
            "I deleted the old migration script",
            "User wants backups retained for 30 days",
            "User prefers short answers",
        ):
            self.assertFalse(is_meta_memory_request(text), text)

        rows = parse_extraction_result(
            {
                "observations": [
                    {
                        "text": "Forget memory 42",
                        "type": "general",
                        "confidence": 0.9,
                        "evidence": "forget memory 42",
                    },
                    {
                        "text": "User prefers short answers",
                        "type": "preference",
                        "confidence": 0.9,
                        "evidence": "prefers short answers",
                    },
                ]
            }
        )
        self.assertEqual([row["text"] for row in rows], ["User prefers short answers"])

    def test_empty_and_invalid_payloads(self) -> None:
        self.assertEqual(parse_extraction_result("not json"), [])
        self.assertEqual(parse_extraction_result({"observations": []}), [])
        self.assertEqual(parse_extraction_result(None), [])

    def test_type_and_confidence_are_normalized(self) -> None:
        rows = parse_extraction_result(
            {
                "observations": [
                    {
                        "text": "Project Alpha uses a separate macOS account",
                        "type": "unknown-type",
                        "confidence": 4,
                        "evidence": "Alpha uses macOS",
                    }
                ]
            }
        )
        self.assertEqual(rows[0]["type"], "general")
        self.assertEqual(rows[0]["confidence"], 1.0)


class ObservationResolverTests(unittest.TestCase):
    def test_observation_becomes_fact_and_duplicate_is_resolved(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            store = MemoryStore(Path(temp) / "memory.db")
            try:
                resolver = ObservationResolver(store)
                first = store.add_observation(
                    "s1",
                    "User prefers short answers",
                    type="preference",
                    confidence=0.9,
                )
                result = resolver.resolve(first)
                self.assertEqual(result["status"], "created")
                fact_id = result["fact_id"]
                self.assertTrue(
                    store.find_active_by_text("User prefers short answers")
                )

                duplicate = store.add_observation(
                    "s2",
                    "User prefers short answers",
                    type="preference",
                    confidence=0.9,
                )
                duplicate_result = resolver.resolve(duplicate)
                self.assertEqual(duplicate_result["status"], "duplicate")
                self.assertEqual(duplicate_result["fact_id"], fact_id)
                self.assertEqual(
                    store.observation_stats().get("resolved"), 1
                )
            finally:
                store.close()

    def test_semantic_duplicate_hook_is_used(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            store = MemoryStore(Path(temp) / "memory.db")
            try:
                existing = store.add_fact("User prefers short answers")["id"]
                resolver = ObservationResolver(
                    store,
                    duplicate_check=lambda text, peer: existing,
                )
                observation = store.add_observation(
                    "s1",
                    "User likes concise replies",
                    type="preference",
                    confidence=0.9,
                )
                result = resolver.resolve(observation)
                self.assertEqual(result["status"], "duplicate")
                self.assertEqual(result["fact_id"], existing)
                self.assertEqual(store.stats()["facts_active"], 1)
            finally:
                store.close()

    def test_secret_observation_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            store = MemoryStore(Path(temp) / "memory.db")
            try:
                resolver = ObservationResolver(store)
                observation = {
                    "id": 0,
                    "text": "PASSWORD=hunter2hunter2",
                    "type": "general",
                    "confidence": 0.9,
                }
                result = resolver.resolve(observation)
                self.assertEqual(result["status"], "rejected")
                self.assertEqual(result["reason"], "secret")
            finally:
                store.close()


if __name__ == "__main__":
    unittest.main()
