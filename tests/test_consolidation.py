"""Tests for Phase 2B Dream-lite consolidation."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from core.consolidation import Consolidator
from core.store import MemoryStore


class ConsolidationTests(unittest.TestCase):
    def _config(self) -> dict:
        return {
            "consolidation_merge_similarity": 0.5,
            "consolidation_contradiction_similarity": 0.5,
            "representation_enabled": True,
            "representation_llm_enabled": True,
            "representation_max_facts": 10,
            "consolidation_decay_enabled": False,
        }

    def test_merge_contradiction_and_representation(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            store = MemoryStore(Path(temp) / "memory.db")
            try:
                old = store.add_fact(
                    "User prefers short answers", category="user_pref"
                )["id"]
                duplicate = store.add_fact(
                    "User prefers short answers please", category="user_pref"
                )["id"]
                dark = store.add_fact(
                    "User prefers dark mode", category="user_pref"
                )["id"]
                light = store.add_fact(
                    "User does not prefer dark mode", category="user_pref"
                )["id"]

                result = Consolidator(store, config=self._config()).run(
                    peer_id="local-user"
                )
                self.assertGreaterEqual(result["merged"], 1)
                self.assertGreaterEqual(result["superseded"], 1)
                self.assertEqual(result["representations"], 1)

                active_ids = {fact["id"] for fact in store.list_active_facts()}
                self.assertNotIn(duplicate, active_ids)
                self.assertNotIn(dark if dark < light else light, active_ids)
                self.assertIn(old, active_ids)
                self.assertIsNotNone(store.latest_representation())
                self.assertEqual(store.stats()["consolidation_runs"], 1)
            finally:
                store.close()


    def test_refresh_representation_updates_after_forget(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            store = MemoryStore(Path(temp) / "memory.db")
            try:
                keep = store.add_fact("User likes coffee", category="user_pref")["id"]
                drop = store.add_fact("User likes tea", category="user_pref")["id"]
                consolidator = Consolidator(store, config=self._config())
                consolidator.refresh_representation(peer_id="local-user")
                first = store.latest_representation(peer_id="local-user")
                self.assertIsNotNone(first)
                store.forget_fact(drop)
                consolidator.refresh_representation(peer_id="local-user")
                second = store.latest_representation(peer_id="local-user")
                self.assertGreater(int(second["version"]), int(first["version"]))
                self.assertIn("coffee", second["text"])
                self.assertNotIn("tea", second["text"])
                self.assertIn(keep, {fact["id"] for fact in store.list_active_facts()})
            finally:
                store.close()



    def test_profile_parser_strips_duplicated_label(self) -> None:
        from core.consolidation import _parse_profile_text

        parsed = _parse_profile_text(
            "Keputusan Penting: Penting: Utamakan fitur resmi"
        )
        self.assertEqual(parsed, [("Keputusan Penting", "Utamakan fitur resmi")])

    def test_profile_sections_fit_budget(self) -> None:
        from core.consolidation import _fit_profile_sections

        text = _fit_profile_sections(
            [
                ("Identitas", "x" * 900),
                ("Proyek & Stack Aktif", "y" * 900),
                ("Preferensi", "z" * 900),
                ("Keputusan", "w" * 900),
            ]
        )
        self.assertLessEqual(len(text), 1200)
        for label in ("Identitas", "Proyek", "Preferensi", "Keputusan"):
            self.assertIn(label, text)

    def test_timeout_wrapper_preserves_contextvars(self) -> None:
        import contextvars

        marker = contextvars.ContextVar("local_memory_test_marker", default="")
        marker.set("profile-key")
        consolidator = Consolidator(None, config={})
        self.assertEqual(
            consolidator._call_with_timeout(lambda: marker.get(), 1.0),
            "profile-key",
        )

    def test_negation_token_guard_avoids_false_contradiction(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            store = MemoryStore(Path(temp) / "memory.db")
            try:
                first = store.add_fact(
                    "User prefers Hermes plugins inside ~/.hermes, not in separate folders like ~/engram.",
                    category="user_pref",
                )["id"]
                second = store.add_fact(
                    "Hermes local memory provider is active with SQLite DB at ~/.hermes/local_memory.db.",
                    category="tool",
                )["id"]
                result = Consolidator(store, config=self._config()).run(
                    peer_id="local-user"
                )
                self.assertEqual(result["superseded"], 0)
                active = {fact["id"] for fact in store.list_active_facts()}
                self.assertIn(first, active)
                self.assertIn(second, active)
            finally:
                store.close()

    def test_deterministic_representation_groups_sorts_and_caps(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            store = MemoryStore(Path(temp) / "memory.db")
            try:
                store.add_fact(
                    "low priority preference " + "x" * 10,
                    category="user_pref",
                    importance=0.1,
                )
                store.add_fact(
                    "high priority preference " + "y" * 10,
                    category="user_pref",
                    importance=0.9,
                )
                store.add_fact(
                    "project fact " + "z" * 10,
                    category="project",
                    importance=0.8,
                )
                store.add_fact(
                    "tool fact " + "t" * 10,
                    category="tool",
                    importance=0.7,
                )
                store.add_fact(
                    "decision fact " + "d" * 10,
                    category="decision",
                    importance=0.6,
                )
                store.add_fact(
                    "general fact " + "g" * 10,
                    category="general",
                    importance=0.5,
                )

                class NoLlm:
                    def complete(self, **kwargs):
                        raise AssertionError("deterministic mode must not call the LLM")

                config = dict(self._config())
                config["representation_llm_enabled"] = False
                config["representation_char_limit"] = 500
                config["representation_max_facts"] = 6
                result = Consolidator(
                    store, config=config, llm=NoLlm()
                ).run(peer_id="local-user")
                text = result["representation"]
                self.assertLessEqual(len(text), 500)
                self.assertLess(
                    text.index("Preferences:"), text.index("Projects:")
                )
                self.assertLess(text.index("Projects:"), text.index("Tools:"))
                self.assertLess(text.index("Tools:"), text.index("Decisions:"))
                self.assertLess(
                    text.index("high priority preference"),
                    text.index("low priority preference"),
                )
                saved = store.latest_representation(peer_id="local-user")
                self.assertEqual(saved["model"], "deterministic")
            finally:
                store.close()

    def test_profile_no_90_char_clipping(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            store = MemoryStore(Path(temp) / "memory.db")
            try:
                long_fact = (
                    "User memakai laptop "
                    "untuk pengembangan Hermes dan Zed editor sebagai daily driver utama "
                    "di kantor dan di rumah untuk semua project aktif"
                )
                store.add_fact(long_fact, category="user_pref", importance=0.9)
                store.add_fact("User suka kopi", category="user_pref", importance=0.8)

                config = dict(self._config())
                config["representation_llm_enabled"] = False
                config["representation_char_limit"] = 1400
                text = Consolidator(store, config=config).run(
                    peer_id="local-user"
                )["representation"]
                self.assertLessEqual(len(text), 1400)
                for needle in ("laptop", "daily driver utama"):
                    self.assertIn(needle, text)
                bullet_lengths = [
                    len(line) for line in text.splitlines() if line.startswith("- ")
                ]
                self.assertTrue(bullet_lengths)
                self.assertLessEqual(max(bullet_lengths), 163)
            finally:
                store.close()

    def test_recency_aware_profile_ranking(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            store = MemoryStore(Path(temp) / "memory.db")
            try:
                old_fact = store.add_fact(
                    "User suka kopi",
                    category="user_pref",
                    importance=0.65,
                )["id"]
                store.add_fact(
                    "User suka teh",
                    category="user_pref",
                    importance=0.65,
                )
                store._conn.execute(
                    "UPDATE facts SET recall_count = 400, updated_at = ? WHERE id = ?",
                    ("2020-01-01T00:00:00+00:00", old_fact),
                )
                store._conn.commit()

                config = dict(self._config())
                config["representation_llm_enabled"] = False
                config["representation_char_limit"] = 1400
                config["consolidation_merge_similarity"] = 0.99
                text = Consolidator(store, config=config).run(
                    peer_id="local-user"
                )["representation"]
                self.assertLessEqual(len(text), 1400)
                tea_index = text.index("User suka teh")
                coffee_index = text.index("User suka kopi")
                self.assertLess(tea_index, coffee_index)
            finally:
                store.close()

    def test_profile_keeps_identity_stack_and_preferences(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            store = MemoryStore(Path(temp) / "memory.db")
            try:
                store.add_fact(
                    "Nama saya User, 25 tahun",
                    category="user_pref",
                    importance=0.9,
                    confidence=0.9,
                )
                store.add_fact(
                    "Preferensi lama yang confidence-nya rendah",
                    category="user_pref",
                    importance=0.9,
                    confidence=0.1,
                )
                store.add_fact(
                    "laptop, macOS, Hermes, "
                    "Docker Homebrew, backup lokal terverifikasi",
                    category="general",
                    importance=0.8,
                    confidence=0.9,
                )
                store.add_fact(
                    "Project Alpha CI/CD, Client expert writer",
                    category="project",
                    importance=0.8,
                    confidence=0.9,
                )
                store.add_fact(
                    "Qwen3-Embedding-0.6B di MPS bfloat16",
                    category="tool",
                    importance=0.7,
                    confidence=0.9,
                )
                store.add_fact(
                    "Pakai Zed, bukan VSCode",
                    category="decision",
                    importance=0.7,
                    confidence=0.9,
                )

                config = dict(self._config())
                config["representation_llm_enabled"] = False
                config["representation_char_limit"] = 1200
                config["representation_max_facts"] = 12
                text = Consolidator(store, config=config).run(
                    peer_id="local-user"
                )["representation"]
                self.assertLessEqual(len(text), 1200)
                for needle in (
                    "Nama saya User",
                    "laptop",
                    "Qwen3-Embedding",
                    "Project Alpha",
                    "Pakai Zed",
                ):
                    self.assertIn(needle, text)
                self.assertLess(
                    text.index("Nama saya User"),
                    text.index("Preferensi lama"),
                )
                bullet_lengths = [
                    len(line) for line in text.splitlines() if line.startswith("- ")
                ]
                self.assertTrue(bullet_lengths)
                self.assertLessEqual(max(bullet_lengths), 163)
            finally:
                store.close()

    def test_llm_representation_and_deterministic_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            store = MemoryStore(Path(temp) / "memory.db")
            try:
                store.add_fact("User suka kopi", category="user_pref")
                store.add_fact("User memakai Zed", category="tool")

                class FakeLlm:
                    model = "fake-deepseek"

                    def complete(self, **kwargs):
                        return SimpleNamespace(
                            text=(
                                "Identitas: User\n"
                                "Proyek & Stack Aktif: Zed\n"
                                "Preferensi Kerja & Gaya Komunikasi: ringkas\n"
                                "Keputusan Penting: pakai Zed"
                            )
                        )

                result = Consolidator(
                    store, config=self._config(), llm=FakeLlm()
                ).run(peer_id="local-user")
                self.assertIn("Identitas", result["representation"])
                saved = store.latest_representation(peer_id="local-user")
                self.assertIn("Identitas", saved["text"])
                self.assertEqual(saved["model"], "fake-deepseek")

                class BrokenLlm:
                    def complete(self, **kwargs):
                        raise RuntimeError("boom")

                result = Consolidator(
                    store, config=self._config(), llm=BrokenLlm()
                ).run(peer_id="local-user")
                self.assertIn("Local memory profile", result["representation"])
            finally:
                store.close()


    def test_llm_representation_timeout_falls_back(self) -> None:
        import time

        with tempfile.TemporaryDirectory() as temp:
            store = MemoryStore(Path(temp) / "memory.db")
            try:
                store.add_fact("User suka kopi", category="user_pref")

                class SlowLlm:
                    def complete(self, **kwargs):
                        time.sleep(2)
                        return SimpleNamespace(text="Identitas: slow")

                config = dict(self._config())
                config["representation_llm_timeout"] = 0.1
                result = Consolidator(
                    store, config=config, llm=SlowLlm()
                ).run(peer_id="local-user")
                self.assertIn("Local memory profile", result["representation"])
            finally:
                store.close()

    def test_identical_representation_is_unchanged(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            store = MemoryStore(Path(temp) / "memory.db")
            try:
                first = store.save_representation("local-user", "same profile")
                second = store.save_representation("local-user", "same profile")
                self.assertEqual(first["version"], 1)
                self.assertEqual(second["status"], "unchanged")
                self.assertEqual(second["version"], 1)
                self.assertEqual(store.stats()["representations"], 1)
                third = store.save_representation("local-user", "new profile")
                self.assertEqual(third["version"], 2)
                self.assertEqual(store.stats()["representations"], 2)
            finally:
                store.close()

    def test_representation_pruning_keeps_ten_versions(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            store = MemoryStore(Path(temp) / "memory.db")
            try:
                for index in range(12):
                    store.save_representation(
                        "local-user", f"profile {index}", keep=10
                    )
                self.assertEqual(store.stats()["representations"], 10)
                latest = store.latest_representation(peer_id="local-user")
                self.assertEqual(latest["version"], 12)
                self.assertIn("profile 11", latest["text"])
            finally:
                store.close()

    def test_dry_run_does_not_change_facts(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            store = MemoryStore(Path(temp) / "memory.db")
            try:
                store.add_fact("User prefers short answers", category="user_pref")
                store.add_fact(
                    "User prefers short answers please", category="user_pref"
                )
                before = len(store.list_active_facts())
                result = Consolidator(store, config=self._config()).run(
                    peer_id="local-user", dry_run=True
                )
                self.assertGreaterEqual(result["merged"], 1)
                self.assertEqual(len(store.list_active_facts()), before)
                self.assertIsNone(store.latest_representation())
            finally:
                store.close()


if __name__ == "__main__":
    unittest.main()
