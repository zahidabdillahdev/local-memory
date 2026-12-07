import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.capture import extract_candidates
from core.scoping import ScopeContext, route_scope


class CaptureTests(unittest.TestCase):
    def test_explicit_preference_is_unwrapped(self) -> None:
        rows = extract_candidates("Tolong ingat: aku lebih suka kopi tanpa gula.")
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0].text, "aku lebih suka kopi tanpa gula")
        self.assertEqual(rows[0].category, "user_pref")
        self.assertGreaterEqual(rows[0].confidence, 0.9)

    def test_plain_preference_and_constraint(self) -> None:
        rows = extract_candidates("Aku suka warna biru. Jangan pakai em dash.")
        self.assertEqual([row.category for row in rows], ["user_pref", "decision"])
        self.assertEqual(rows[1].text, "Jangan pakai em dash")

    def test_personal_constraints_stay_global_preferences(self) -> None:
        rows = extract_candidates(
            "Jangan panggil aku boss. Jangan pakai emoji di jawaban."
        )
        self.assertEqual([row.category for row in rows], ["user_pref", "user_pref"])
        context = ScopeContext("git:alpha", None, "git")
        for row in rows:
            self.assertEqual(route_scope(context, row.category), "")

        technical = extract_candidates("Jangan pakai React untuk proyek ini.")
        self.assertEqual([row.category for row in technical], ["decision"])
        self.assertEqual(
            route_scope(context, technical[0].category), "git:alpha"
        )

    def test_question_conditional_and_secret_are_ignored(self) -> None:
        self.assertEqual(extract_candidates("Apa warna favorit aku?"), [])
        self.assertEqual(
            extract_candidates("Kalau aku suka biru, kita pakai biru."), []
        )
        self.assertEqual(
            extract_candidates("API_KEY=sk-test-fixture-not-a-secret"), []
        )

    def test_project_and_tool_patterns(self) -> None:
        rows = extract_candidates(
            "Proyek Alpha pakai akun Mac terpisah. Aku pakai Hermes di Mac."
        )
        self.assertEqual([row.category for row in rows], ["project", "tool"])
        self.assertGreaterEqual(rows[1].confidence, 0.75)

    def test_transient_and_short_messages_are_ignored(self) -> None:
        self.assertEqual(extract_candidates("Gas! 1 dan 3"), [])
        self.assertEqual(extract_candidates("Aku mau makan siang."), [])

    def test_meta_tool_instruction_is_ignored(self) -> None:
        self.assertEqual(
            extract_candidates(
                "Sebutkan nama semua tool local_memory yang tersedia untukmu. "
                "Jangan panggil tool apa pun, cuma daftar nama."
            ),
            [],
        )


if __name__ == "__main__":
    unittest.main()
