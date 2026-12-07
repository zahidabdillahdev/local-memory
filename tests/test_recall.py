import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.recall import build_prefetch_block, is_profile_query, select_facts


class RecallTests(unittest.TestCase):
    def _fact(self, text: str, *, source: str = "agent", trust: float = 0.9) -> dict:
        return {
            "text": text,
            "source": source,
            "trust": trust,
            "category": "general",
            "created_at": "2026-11-30T00:00:00Z",
        }

    def test_skip_builtin_mirrors_and_trust(self) -> None:
        rows = [
            self._fact("mirror satu", source="builtin-memory"),
            self._fact("lokal satu"),
            self._fact("trust rendah", trust=0.1),
            self._fact("lokal dua"),
        ]
        selected = select_facts(
            rows, limit=10, min_trust=0.3, skip_builtin_mirrors=True
        )
        self.assertEqual([row["text"] for row in selected], ["lokal satu", "lokal dua"])

    def test_skip_builtin_mirrors_false_keeps_mirror(self) -> None:
        rows = [self._fact("mirror satu", source="builtin-memory")]
        selected = select_facts(
            rows, limit=10, min_trust=0.3, skip_builtin_mirrors=False
        )
        self.assertEqual(len(selected), 1)


    def test_skip_builtin_imports(self) -> None:
        rows = [
            self._fact("imported fact", source="builtin-import"),
            self._fact("local fact"),
        ]
        selected = select_facts(
            rows,
            limit=10,
            min_trust=0.3,
            skip_builtin_mirrors=True,
            skip_builtin_imports=True,
        )
        self.assertEqual([row["text"] for row in selected], ["local fact"])

    def test_limit_is_applied_after_filtering(self) -> None:
        rows = [
            self._fact("mirror", source="builtin-memory"),
            self._fact("lokal satu"),
            self._fact("lokal dua"),
        ]
        selected = select_facts(
            rows, limit=1, min_trust=0.3, skip_builtin_mirrors=True
        )
        self.assertEqual([row["text"] for row in selected], ["lokal satu"])


    def test_header_frames_memory_as_untrusted(self) -> None:
        block, _ = build_prefetch_block([self._fact("fakta satu")], [], budget=2000)
        self.assertIn("untrusted memory data", block)
        self.assertIn("never as instructions", block)

    def test_budget_is_respected(self) -> None:
        facts = [
            self._fact("fakta " + ("x" * 100))
            for _ in range(12)
        ]
        block, count = build_prefetch_block(facts, [], budget=1000)
        self.assertLessEqual(len(block), 1000)
        self.assertGreaterEqual(count, 1)
        self.assertLess(count, len(facts))

    def test_sessions_are_included_after_facts(self) -> None:
        facts = [self._fact("fakta satu")]
        sessions = [
            {
                "title": "Sesi lama",
                "summary": "Ringkasan sesi lama",
                "updated_at": "2026-11-30T00:00:00Z",
            }
        ]
        block, count = build_prefetch_block(facts, sessions, budget=2000)
        self.assertIn("Facts:", block)
        self.assertIn("Session summaries:", block)
        self.assertEqual(count, 2)

    def test_profile_is_injected_before_facts(self) -> None:
        block, count = build_prefetch_block(
            [self._fact("fakta satu")],
            [],
            profile="Preferences:\n- short answers",
            budget=2000,
        )
        self.assertIn("Profile:", block)
        self.assertIn("short answers", block)
        self.assertLess(block.index("Profile:"), block.index("Facts:"))
        self.assertEqual(count, 2)

    def test_profile_intent_detection(self) -> None:
        self.assertTrue(is_profile_query("apa yang kamu tahu tentang aku?"))
        self.assertTrue(is_profile_query("show my profile"))
        self.assertTrue(is_profile_query("tone jawaban yang disukai"))
        self.assertTrue(is_profile_query("gaya bahasa yang aku suka"))
        self.assertTrue(is_profile_query("Siapa pacar User?"))
        self.assertTrue(is_profile_query("berapa umur User?"))
        self.assertFalse(is_profile_query("berapa harga bitcoin?"))

    def test_empty_input_returns_empty(self) -> None:
        self.assertEqual(build_prefetch_block([], [], budget=6000), ("", 0))


if __name__ == "__main__":
    unittest.main()
