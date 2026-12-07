"""LM-07: pinned profile rows must not be silently clipped mid-sentence."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.consolidation import Consolidator
from core.store import MemoryStore


class PinnedProfileTests(unittest.TestCase):
    def test_pinned_fact_is_not_cut_at_160_chars(self) -> None:
        with self.__class__._temp_store() as store:
            consolidator = Consolidator(store)
            pinned_text = (
                "Pinned human rule: always preserve the complete sentence and "
                "never silently clip a pinned operating preference mid-sentence "
                "because the agent needs the full instruction to comply safely."
            )
            rendered = consolidator._build_representation(
                [
                    {
                        "id": 44,
                        "category": "user_pref",
                        "text": pinned_text,
                        "pinned": True,
                    }
                ],
                peer_id="local-user",
                max_facts=5,
            )
            self.assertIn(pinned_text, rendered)
            self.assertNotIn("[truncated", rendered)

    def test_forced_pinned_trim_names_fact_id(self) -> None:
        with self.__class__._temp_store() as store:
            consolidator = Consolidator(
                store, config={"representation_char_limit": 200}
            )
            long_pinned = "Pinned " + ("very important rule " * 35)
            rendered = consolidator._build_representation(
                [
                    {
                        "id": 91,
                        "category": "user_pref",
                        "text": long_pinned,
                        "pinned": True,
                    }
                ],
                peer_id="local-user",
                max_facts=5,
            )
            self.assertIn("fact_id=91", rendered)
            if "[truncated" in rendered:
                self.assertLessEqual(len(rendered), 200)

    @staticmethod
    def _temp_store():
        import tempfile

        class _StoreContext:
            def __enter__(self):
                self._tmp = tempfile.TemporaryDirectory(
                    prefix="lm-pinned-profile-"
                )
                self.store = MemoryStore(Path(self._tmp.name) / "memory.db")
                return self.store

            def __exit__(self, *args):
                self.store.close()
                self._tmp.cleanup()

        return _StoreContext()


if __name__ == "__main__":
    unittest.main()
