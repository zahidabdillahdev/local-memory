"""Checkpoint snapshots must not replay earlier turns into the event log."""

import tempfile
import unittest
from pathlib import Path

from core.store import MemoryStore


class CheckpointDedupeTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.store = MemoryStore(Path(self.tmp.name) / "events.db")

    def tearDown(self) -> None:
        self.store._conn.close()
        self.tmp.cleanup()

    def count(self) -> int:
        return int(self.store._conn.execute("SELECT COUNT(*) FROM events").fetchone()[0])

    def test_checkpoint_copy_of_normal_turn_is_skipped(self) -> None:
        messages = [
            {"role": "user", "content": "same user"},
            {"role": "assistant", "content": "same assistant"},
        ]
        self.assertEqual(self.store.archive_events("s1", messages, turn_id="t1"), 2)
        self.assertEqual(
            self.store.archive_events(
                "s1", messages, turn_id="pre-compress", source="checkpoint"
            ),
            0,
        )
        self.assertEqual(self.count(), 2)

    def test_checkpoint_replay_is_skipped_even_with_new_index(self) -> None:
        messages = [{"role": "user", "content": "only in checkpoint"}]
        self.assertEqual(
            self.store.archive_events(
                "s1", messages, turn_id="pre-compress:0", source="checkpoint"
            ),
            1,
        )
        self.assertEqual(
            self.store.archive_events(
                "s1", messages, turn_id="pre-compress:7", source="checkpoint"
            ),
            0,
        )
        self.assertEqual(self.count(), 1)

    def test_repeated_normal_user_message_is_preserved(self) -> None:
        self.store.archive_events(
            "s1", [{"role": "user", "content": "gas"}], turn_id="t1"
        )
        with self.store._lock, self.store._conn:
            self.store._conn.execute(
                "UPDATE events SET created_at = '2020-01-01T00:00:00+00:00'"
            )
        self.store.archive_events(
            "s1", [{"role": "user", "content": "gas"}], turn_id="t2"
        )
        # A legitimate repeat outside the replay window is kept; only exact
        # checkpoint copies are removed.
        self.assertEqual(self.count(), 2)


if __name__ == "__main__":
    unittest.main()
