"""LM-05: short facts use a slightly softer duplicate gate + containment."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.conflict import ConflictCandidate, ConflictDetector


def _decision(new_text: str, old_text: str, *, semantic: float, lexical: float):
    detector = ConflictDetector(None, config={})
    candidate = ConflictCandidate(
        fact={"id": 7, "text": old_text},
        semantic=semantic,
        lexical=lexical,
        entity=0.0,
        score=max(semantic, lexical),
    )
    return detector.classify(new_text, candidate, category="general")


class ShortDuplicateTests(unittest.TestCase):
    def test_short_paraphrase_uses_088_threshold(self) -> None:
        decision = _decision(
            "User uses a dark theme",
            "User uses the dark theme",
            semantic=0.90,
            lexical=0.80,
        )
        self.assertEqual(decision.action, "duplicate", decision)

    def test_short_containment_is_duplicate_when_entities_align(self) -> None:
        decision = _decision(
            "User really likes coffee",
            "User likes coffee",
            semantic=0.30,
            lexical=0.55,
        )
        self.assertEqual(decision.action, "duplicate", decision)

    def test_negation_is_never_merged(self) -> None:
        decision = _decision(
            "User does not like coffee",
            "User likes coffee",
            semantic=0.90,
            lexical=0.80,
        )
        self.assertNotEqual(decision.action, "duplicate", decision)

    def test_update_cue_is_never_merged(self) -> None:
        decision = _decision(
            "User now likes coffee",
            "User likes coffee",
            semantic=0.90,
            lexical=0.80,
        )
        self.assertNotEqual(decision.action, "duplicate", decision)

    def test_containment_with_different_entities_is_not_merged(self) -> None:
        decision = _decision(
            "User likes coffee at Blue Bottle",
            "User likes coffee at Starbucks",
            semantic=0.30,
            lexical=0.55,
        )
        self.assertNotEqual(decision.action, "duplicate", decision)

    def test_long_facts_keep_the_stricter_threshold(self) -> None:
        old_text = "User " + ("likes the old theme " * 10)
        new_text = "User " + ("likes the older theme " * 10)
        decision = _decision(
            new_text,
            old_text,
            semantic=0.90,
            lexical=0.80,
        )
        self.assertNotEqual(decision.action, "duplicate", decision)


if __name__ == "__main__":
    unittest.main()
