"""Deterministic secret redaction across capture and SQLite write paths."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.capture import extract_candidates
from core.store import (
    MemoryStore,
    looks_like_secret,
    redact_for_storage,
    redact_secrets,
    redacted_text_has_content,
)


class RedactionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tempdir = tempfile.TemporaryDirectory(prefix="lm-redact-")
        self.store = MemoryStore(Path(self.tempdir.name) / "memory.db")

    def tearDown(self) -> None:
        self.store.close()
        self.tempdir.cleanup()

    def test_redaction_is_deterministic_and_marks_secrets(self) -> None:
        text = "API_KEY=sk-abcdefghijklmnop and token=abc123456789"
        first = redact_secrets(text)
        self.assertEqual(first, redact_secrets(text))
        self.assertIn("[REDACTED]", first)
        self.assertNotIn("sk-abcdefghijklmnop", first)
        self.assertNotIn("abc123456789", first)
        self.assertFalse(looks_like_secret(first))
        natural = redact_secrets("my password is hunter2")
        self.assertIn("[REDACTED]", natural)
        self.assertNotIn("hunter2", natural)

    def test_secret_only_fact_is_rejected_but_mixed_text_is_redacted(self) -> None:
        with self.assertRaises(ValueError):
            self.store.add_fact("API_KEY=sk-abcdefghijklmnop")

        result = self.store.add_fact(
            "User suka kopi dan password=hunter2", category="user_pref"
        )
        row = self.store.get_fact(int(result["id"]))
        assert row is not None
        self.assertIn("[REDACTED]", row["text"])
        self.assertNotIn("hunter2", row["text"])
        self.assertFalse(looks_like_secret(row["text"]))

    def test_observation_and_representation_writes_are_redacted(self) -> None:
        observation = self.store.add_observation(
            "s1",
            "User memakai token=abc123456789 untuk demo",
            evidence="API_KEY=sk-abcdefghijklmnop",
        )
        row = self.store.get_observation(int(observation["id"]))
        assert row is not None
        self.assertIn("[REDACTED]", row["text"])
        self.assertIn("[REDACTED]", row["evidence"])
        self.assertNotIn("abc123456789", row["text"])
        self.assertNotIn("sk-abcdefghijklmnop", row["evidence"])

        rep = self.store.save_representation(
            "local-user", "Profil: password=hunter2"
        )
        self.assertIn("[REDACTED]", rep["text"])
        self.assertNotIn("hunter2", rep["text"])

    def test_job_payload_is_redacted_before_sqlite_write(self) -> None:
        job_id = self.store.enqueue_job(
            "extract_turn",
            {
                "user": "API_KEY=sk-abcdefghijklmnop",
                "nested": {"token": "token=abc123456789"},
                "API_KEY=sk-abcdefghijklmnop": "key in metadata",
            },
        )
        job = self.store.get_job(job_id)
        assert job is not None
        payload = json.loads(job["payload"])
        self.assertIn("[REDACTED]", payload["user"])
        self.assertIn("[REDACTED]", payload["nested"]["token"])
        self.assertIn("[REDACTED]", payload)
        self.assertNotIn("sk-abcdefghijklmnop", job["payload"])
        self.assertNotIn("abc123456789", job["payload"])

    def test_capture_redacts_mixed_secret_and_drops_secret_only(self) -> None:
        self.assertEqual(
            extract_candidates("Tolong ingat: API_KEY=sk-test-fixture-not-a-secret"),
            [],
        )
        rows = extract_candidates(
            "Tolong ingat: aku suka kopi dan password=hunter2"
        )
        self.assertEqual(len(rows), 1)
        self.assertIn("[REDACTED]", rows[0].text)
        self.assertNotIn("hunter2", rows[0].text)

    def test_redaction_helper_distinguishes_marker_only_text(self) -> None:
        self.assertFalse(redacted_text_has_content("[REDACTED]"))
        self.assertTrue(redacted_text_has_content("kopi [REDACTED]"))
        self.assertEqual(
            redact_for_storage("token=abc123456789 dan kopi"),
            "[REDACTED] dan kopi",
        )


if __name__ == "__main__":
    unittest.main()