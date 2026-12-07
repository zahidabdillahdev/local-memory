"""Workspace and scope isolation tests for Phase 4."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from core.sessions import SessionRecall
from core.store import MemoryStore


class WorkspaceTests(unittest.TestCase):
    def test_facts_are_isolated_by_workspace(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            store = MemoryStore(Path(temp) / "memory.db")
            try:
                alpha = store.add_fact(
                    "shared project fact",
                    workspace_id="alpha",
                )["id"]
                beta = store.add_fact(
                    "shared project fact",
                    workspace_id="beta",
                )["id"]
                self.assertNotEqual(alpha, beta)
                rows = store.search(
                    "shared project fact", limit=10, workspace_id="alpha"
                )
                self.assertEqual([row["id"] for row in rows], [alpha])
                rows = store.search(
                    "shared project fact", limit=10, workspace_id="beta"
                )
                self.assertEqual([row["id"] for row in rows], [beta])
            finally:
                store.close()

    def test_forget_fact_respects_workspace_scope(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            store = MemoryStore(Path(temp) / "memory.db")
            try:
                fact_id = store.add_fact(
                    "alpha private fact", workspace_id="alpha"
                )["id"]
                blocked = store.forget_fact(fact_id, workspace_id="beta")
                self.assertEqual(blocked["status"], "not_found")
                self.assertIsNotNone(store.get_fact(fact_id))
                removed = store.forget_fact(fact_id, workspace_id="alpha")
                self.assertEqual(removed["status"], "forgotten")
                self.assertIsNone(store.get_fact(fact_id))
            finally:
                store.close()

    def test_summaries_and_events_are_isolated(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            store = MemoryStore(Path(temp) / "memory.db")
            recall = SessionRecall(store.db_path)
            try:
                store.archive_turn(
                    "alpha-session",
                    "alpha event",
                    "alpha reply",
                    turn_id="a",
                    workspace_id="alpha",
                )
                store.archive_turn(
                    "beta-session",
                    "beta event",
                    "beta reply",
                    turn_id="b",
                    workspace_id="beta",
                )
                recall.upsert_summary(
                    "alpha-session",
                    "alpha summary about Hermes",
                    title="alpha",
                    workspace_id="alpha",
                )
                recall.upsert_summary(
                    "beta-session",
                    "beta summary about Hermes",
                    title="beta",
                    workspace_id="beta",
                )
                alpha_events = recall.search_events(
                    "event", workspace_id="alpha"
                )
                self.assertEqual({row["session_id"] for row in alpha_events}, {"alpha-session"})
                beta_summaries = recall.search_summaries(
                    "Hermes", workspace_id="beta"
                )
                self.assertEqual([row["session_id"] for row in beta_summaries], ["beta-session"])
            finally:
                recall.close()
                store.close()

    def test_representations_are_isolated_by_workspace(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            store = MemoryStore(Path(temp) / "memory.db")
            try:
                store.save_representation(
                    "local-user", "alpha profile", workspace_id="alpha"
                )
                store.save_representation(
                    "local-user", "beta profile", workspace_id="beta"
                )
                self.assertEqual(
                    store.latest_representation(
                        peer_id="local-user", workspace_id="alpha"
                    )["text"],
                    "alpha profile",
                )
                self.assertEqual(
                    store.latest_representation(
                        peer_id="local-user", workspace_id="beta"
                    )["text"],
                    "beta profile",
                )
            finally:
                store.close()


if __name__ == "__main__":
    unittest.main()
