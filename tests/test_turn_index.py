"""Tests for the schema 12 selective turn-level chunk index."""

from __future__ import annotations

import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from test_migrations import V1_SCHEMA

from core.embeddings import pack_vector
from core.store import MemoryStore
from core.turn_index import (
    HARD_CHUNK_CHARS,
    MAX_CHUNKS_PER_TURN,
    build_event_chunks,
    chunk_turn_content,
    is_indexable_turn,
)


class TurnFilterTests(unittest.TestCase):
    def base_event(self, **overrides):
        event = {
            "id": 1,
            "session_id": "s1",
            "role": "user",
            "content": "I prefer PostgreSQL 16 for the analytics project.",
            "created_at": "2024-05-01T10:00:00+00:00",
            "source": "turn",
        }
        event.update(overrides)
        return event

    def test_filter_skips_checkpoint_compressed_and_trivial(self) -> None:
        self.assertTrue(is_indexable_turn(self.base_event()))
        self.assertFalse(is_indexable_turn(self.base_event(source="checkpoint")))
        self.assertFalse(
            is_indexable_turn(self.base_event(_compressed_summary=True))
        )
        self.assertFalse(
            is_indexable_turn(
                self.base_event(metadata={"type": "compressed_summary"})
            )
        )
        for text in ("ok", "thanks", "sip", "mantap", "x" * 29):
            self.assertFalse(is_indexable_turn(self.base_event(content=text)))
        self.assertFalse(
            is_indexable_turn(
                self.base_event(
                    content='{"stdout": "' + "x" * 300 + '", "exit_code": 0}'
                )
            )
        )

    def test_long_turn_chunking_is_bounded_and_deterministic(self) -> None:
        content = "This is a substantive sentence about the project. " * 200
        first = chunk_turn_content(content)
        second = chunk_turn_content(content)
        self.assertEqual(first, second)
        self.assertGreater(len(first), 1)
        self.assertLessEqual(len(first), MAX_CHUNKS_PER_TURN)
        for chunk in first:
            self.assertLessEqual(len(chunk), HARD_CHUNK_CHARS)
            self.assertTrue(chunk.strip())

        event = self.base_event(content=content)
        chunks = build_event_chunks(event)
        self.assertEqual(len(chunks), len(first))
        self.assertEqual(
            [chunk["chunk_index"] for chunk in chunks],
            list(range(len(chunks))),
        )
        self.assertTrue(all(chunk["content_hash"] for chunk in chunks))


class TurnStoreTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tempdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tempdir.name) / "memory.db"
        self.store = MemoryStore(self.db_path)

    def tearDown(self) -> None:
        self.store.close()
        self.tempdir.cleanup()

    def test_archive_indexes_only_substantive_turns(self) -> None:
        self.store.archive_turn(
            "s1",
            "I prefer PostgreSQL 16 for the analytics project.",
            "ok",
            turn_id="t1",
        )
        rows = self.store._conn.execute(
            "SELECT event_id, role, content FROM event_chunks"
        ).fetchall()
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["role"], "user")
        self.assertIn("PostgreSQL 16", rows[0]["content"])

        self.store.archive_events(
            "s1",
            [{"role": "user", "content": "Checkpoint text that is long enough to index."}],
            turn_id="pre-compress",
            source="checkpoint",
        )
        self.assertEqual(
            self.store._conn.execute(
                "SELECT COUNT(*) FROM event_chunks"
            ).fetchone()[0],
            1,
        )

    def test_reindex_is_idempotent(self) -> None:
        self.store.archive_turn(
            "s1",
            "I prefer PostgreSQL 16 for the analytics project.",
            "We can use it for the new service.",
            turn_id="t1",
        )
        first = self.store.index_session_turns("s1")
        second = self.store.index_session_turns("s1")
        self.assertEqual(first["chunks_indexed"], 0)
        self.assertEqual(second["chunks_indexed"], 0)
        count = self.store._conn.execute(
            "SELECT COUNT(*) FROM event_chunks"
        ).fetchone()[0]
        self.assertEqual(count, 2)

    def test_purge_session_cascades_to_chunks(self) -> None:
        self.store.archive_turn(
            "s1",
            "I prefer PostgreSQL 16 for the analytics project.",
            "We can use it for the new service.",
            turn_id="t1",
        )
        self.assertGreater(
            self.store._conn.execute(
                "SELECT COUNT(*) FROM event_chunks"
            ).fetchone()[0],
            0,
        )
        self.store._conn.execute("DELETE FROM events WHERE session_id = 's1'")
        self.store._conn.commit()
        self.assertEqual(
            self.store._conn.execute(
                "SELECT COUNT(*) FROM event_chunks"
            ).fetchone()[0],
            0,
        )

    def test_search_turn_chunks_bm25_vector_and_filters(self) -> None:
        self.store.archive_turn(
            "s1",
            "User migrated PostgreSQL 16 on 2024-05-01 for analytics.",
            "Noted.",
            turn_id="t1",
        )
        chunk = self.store._conn.execute(
            "SELECT id, event_id FROM event_chunks"
        ).fetchone()
        self.assertIsNotNone(chunk)
        with self.store._lock, self.store._conn:
            self.store._conn.execute(
                "UPDATE event_chunks SET embedding = ?, embedding_model = ?, "
                "embedding_dim = ? WHERE id = ?",
                (pack_vector([1.0, 0.0]), "test-model", 2, int(chunk["id"])),
            )
        hits = self.store.search_turn_chunks(
            "PostgreSQL 16",
            query_vector=[1.0, 0.0],
            embedding_model="test-model",
            limit=5,
        )
        self.assertEqual(len(hits), 1)
        hit = hits[0]
        self.assertEqual(hit["session_id"], "s1")
        self.assertEqual(hit["event_id"], int(chunk["event_id"]))
        self.assertEqual(hit["chunk_index"], 0)
        self.assertGreater(hit["bm25_score"], 0.0)
        self.assertAlmostEqual(hit["vector_score"], 1.0)
        self.assertGreater(hit["lexical_anchor_score"], 0.0)

        lexical = self.store.search_turn_chunks("PostgreSQL", limit=5)
        self.assertEqual(len(lexical), 1)
        self.assertGreater(lexical[0]["bm25_score"], 0.0)

        self.assertEqual(
            self.store.search_turn_chunks(
                "PostgreSQL",
                query_vector=[0.0, 1.0],
                embedding_model="test-model",
                min_vector=0.5,
            ),
            [],
        )

    def test_backfill_turn_embeddings_respects_pause_and_is_idempotent(self) -> None:
        self.store.archive_turn(
            "s1",
            "I prefer PostgreSQL 16 for the analytics project.",
            "We can use it for the new service.",
            turn_id="t1",
        )

        class FakeEmbedder:
            model = "fake-model"

            def embed(self, texts, *, timeout=None):
                return [[0.6, 0.8] for _ in texts]

        first = self.store.backfill_turn_embeddings(
            FakeEmbedder(), batch_size=2, limit=10
        )
        self.assertEqual(first["status"], "ok")
        self.assertGreater(first["embedded"], 0)
        row = self.store._conn.execute(
            "SELECT embedding, embedding_model, embedding_dim FROM event_chunks"
        ).fetchone()
        self.assertIsNotNone(row["embedding"])
        self.assertEqual(row["embedding_model"], "fake-model")
        self.assertEqual(row["embedding_dim"], 2)

        second = self.store.backfill_turn_embeddings(
            FakeEmbedder(), batch_size=2, limit=10
        )
        self.assertEqual(second["embedded"], 0)

        paused = self.store.backfill_turn_embeddings(
            FakeEmbedder(), batch_size=2, limit=10, should_pause=lambda: True
        )
        self.assertEqual(paused["status"], "ok")
        self.assertEqual(paused["embedded"], 0)

    def test_embedding_update_skips_chunk_fts_but_content_update_refreshes(
        self,
    ) -> None:
        self.store.archive_turn(
            "s1",
            "I prefer PostgreSQL 16 for the analytics project.",
            "Noted.",
            turn_id="t1",
        )
        chunk = self.store._conn.execute(
            "SELECT id FROM event_chunks"
        ).fetchone()
        self.assertIsNotNone(chunk)
        chunk_id = int(chunk["id"])
        conn = self.store._conn

        before = conn.total_changes
        conn.execute(
            "UPDATE event_chunks SET embedding = ?, embedding_model = ?, "
            "embedding_dim = ? WHERE id = ?",
            (pack_vector([1.0, 0.0]), "test-model", 2, chunk_id),
        )
        # The old AFTER UPDATE trigger would have churned FTS here.
        self.assertEqual(conn.total_changes - before, 1)
        conn.commit()
        self.assertEqual(
            len(self.store.search_turn_chunks("PostgreSQL", limit=5)), 1
        )

        before = conn.total_changes
        conn.execute(
            "UPDATE event_chunks SET content = ? WHERE id = ?",
            ("User upgraded MariaDB 11 for the reporting project.", chunk_id),
        )
        self.assertGreater(conn.total_changes - before, 1)
        conn.commit()
        self.assertEqual(self.store.search_turn_chunks("PostgreSQL", limit=5), [])
        hits = self.store.search_turn_chunks("MariaDB", limit=5)
        self.assertEqual(len(hits), 1)
        self.assertEqual(int(hits[0]["id"]), chunk_id)

    def test_backfill_refreshes_stale_model_vectors(self) -> None:
        from core.embeddings import chunk_embedding_coverage

        self.store.archive_turn(
            "s1",
            "I prefer PostgreSQL 16 for the analytics project.",
            "We can use it for the new service.",
            turn_id="t1",
        )

        class OldEmbedder:
            model = "old-model"

            def embed(self, texts, *, timeout=None):
                return [[0.0, 1.0, 0.0] for _ in texts]

        class NewEmbedder:
            model = "new-model"

            def embed(self, texts, *, timeout=None):
                return [[1.0, 0.0] for _ in texts]

        first = self.store.backfill_turn_embeddings(OldEmbedder(), limit=10)
        self.assertGreater(first["embedded"], 0)
        stale_coverage = chunk_embedding_coverage(self.store._conn, "new-model")
        self.assertGreater(stale_coverage["stale_vectors"], 0)
        self.assertFalse(stale_coverage["complete"])

        refreshed = self.store.backfill_turn_embeddings(NewEmbedder(), limit=10)
        self.assertGreater(refreshed["embedded"], 0)
        self.assertGreater(refreshed["stale_vectors"], 0)
        coverage = chunk_embedding_coverage(self.store._conn, "new-model")
        self.assertEqual(coverage["stale_vectors"], 0)
        self.assertEqual(coverage["missing"], 0)
        self.assertTrue(coverage["complete"])
        row = self.store._conn.execute(
            "SELECT embedding_model, embedding_dim FROM event_chunks"
        ).fetchone()
        self.assertEqual(row["embedding_model"], "new-model")
        self.assertEqual(row["embedding_dim"], 2)

        idempotent = self.store.backfill_turn_embeddings(NewEmbedder(), limit=10)
        self.assertEqual(idempotent["embedded"], 0)


class Schema10To12MigrationTests(unittest.TestCase):
    def test_schema_10_to_12_preserves_data_and_is_idempotent(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            db_path = Path(temp) / "old.db"
            conn = sqlite3.connect(db_path)
            conn.executescript(V1_SCHEMA)
            # Shape the fixture like the real schema-10 columns that are
            # relevant to the additive 11 -> 12 steps.
            for table in ("events", "facts", "session_summaries"):
                conn.execute(
                    f"ALTER TABLE {table} ADD COLUMN peer_id TEXT NOT NULL "
                    "DEFAULT 'local-user'"
                )
                conn.execute(
                    f"ALTER TABLE {table} ADD COLUMN workspace_id TEXT NOT NULL "
                    "DEFAULT 'hermes'"
                )
                conn.execute(
                    f"ALTER TABLE {table} ADD COLUMN scope_id TEXT NOT NULL DEFAULT ''"
                )
            conn.execute(
                "ALTER TABLE events ADD COLUMN source TEXT NOT NULL DEFAULT 'turn'"
            )
            conn.execute("UPDATE meta SET value='10' WHERE key='schema_version'")
            conn.execute(
                "CREATE TABLE schema_migrations ("
                "version INTEGER PRIMARY KEY, applied_at TEXT NOT NULL)"
            )
            conn.execute(
                "INSERT INTO schema_migrations VALUES (10, '2026-01-01')"
            )
            conn.execute(
                "INSERT INTO events (session_id, turn_id, role, content, "
                "content_hash, created_at) VALUES (?, ?, ?, ?, ?, ?)",
                (
                    "s1",
                    "t1",
                    "user",
                    "I prefer PostgreSQL 16 for the analytics project.",
                    "hash",
                    "2024-05-01T10:00:00+00:00",
                ),
            )
            conn.execute(
                "INSERT INTO facts (text, valid_from, created_at, updated_at) "
                "VALUES (?, ?, ?, ?)",
                ("old fact", "2026-01-01", "2026-01-01", "2026-01-01"),
            )
            conn.execute(
                "INSERT INTO session_summaries (session_id, summary, updated_at) "
                "VALUES (?, ?, ?)",
                ("s1", "old summary", "2026-01-01"),
            )
            conn.execute("PRAGMA user_version=10")
            conn.commit()
            conn.close()

            store = MemoryStore(db_path)
            try:
                self.assertEqual(
                    store._conn.execute("PRAGMA user_version").fetchone()[0], 22
                )
                self.assertEqual(
                    store._conn.execute(
                        "SELECT COUNT(*) FROM facts WHERE text='old fact'"
                    ).fetchone()[0],
                    1,
                )
                self.assertEqual(
                    store._conn.execute(
                        "SELECT COUNT(*) FROM events WHERE session_id='s1'"
                    ).fetchone()[0],
                    1,
                )
                self.assertEqual(
                    store._conn.execute(
                        "SELECT COUNT(*) FROM session_summaries "
                        "WHERE session_id='s1'"
                    ).fetchone()[0],
                    1,
                )
                columns = {
                    row["name"]
                    for row in store._conn.execute(
                        "PRAGMA table_info(session_summaries)"
                    )
                }
                self.assertIn("card", columns)
                self.assertTrue(store._table_exists("event_chunks"))
                self.assertEqual(
                    store._conn.execute(
                        "SELECT COUNT(*) FROM schema_migrations WHERE version=11"
                    ).fetchone()[0],
                    1,
                )
                self.assertEqual(
                    store._conn.execute(
                        "SELECT COUNT(*) FROM schema_migrations WHERE version=12"
                    ).fetchone()[0],
                    1,
                )
                first = store.index_session_turns("s1")
                self.assertGreater(first["chunks_indexed"], 0)
                hits = store.search_turn_chunks("PostgreSQL", limit=5)
                self.assertTrue(hits)
            finally:
                store.close()

            reopened = MemoryStore(db_path)
            try:
                self.assertEqual(
                    reopened._conn.execute("PRAGMA user_version").fetchone()[0], 22
                )
                again = reopened.index_session_turns("s1")
                self.assertEqual(again["chunks_indexed"], 0)
            finally:
                reopened.close()


if __name__ == "__main__":
    unittest.main()