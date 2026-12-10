"""Tests for the Phase 1.5 job queue and observation staging."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from core.jobs import JobWorker
from core.store import MemoryStore


class JobTests(unittest.TestCase):
    def test_enqueue_claim_complete(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            store = MemoryStore(Path(temp) / "memory.db")
            try:
                job_id = store.enqueue_job("extract_turn", {"session": "s1"})
                job = store.claim_job()
                self.assertIsNotNone(job)
                self.assertEqual(job["id"], job_id)
                self.assertEqual(job["attempts"], 1)
                self.assertEqual(job["payload"], {"session": "s1"})
                store.complete_job(job_id)
                self.assertEqual(store.get_job(job_id)["status"], "done")
            finally:
                store.close()

    def test_failed_job_retries_then_fails(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            store = MemoryStore(Path(temp) / "memory.db")
            try:
                job_id = store.enqueue_job("extract_turn", max_attempts=2)
                job = store.claim_job()
                self.assertIsNotNone(job)
                store.fail_job(job_id, "first failure")
                self.assertEqual(store.get_job(job_id)["status"], "queued")
                # Make the backoff immediately claimable for the test.
                with store._conn:
                    store._conn.execute(
                        "UPDATE jobs SET run_after = ? WHERE id = ?",
                        ("2000-01-01T00:00:00+00:00", job_id),
                    )

                job = store.claim_job()
                self.assertIsNotNone(job)
                store.fail_job(job_id, "second failure")
                self.assertEqual(store.get_job(job_id)["status"], "failed")
            finally:
                store.close()

    def test_idle_polling_backs_off_and_resets(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            store = MemoryStore(Path(temp) / "memory.db")
            try:
                worker = JobWorker(
                    store, poll_interval=0.1, idle_max_interval=0.4
                )
                self.assertAlmostEqual(worker._next_idle_wait(False), 0.2)
                self.assertAlmostEqual(worker._next_idle_wait(False), 0.4)
                self.assertAlmostEqual(worker._next_idle_wait(False), 0.4)
                self.assertAlmostEqual(worker._next_idle_wait(True), 0.1)
            finally:
                store.close()

    def test_worker_dispatches_registered_handler(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            store = MemoryStore(Path(temp) / "memory.db")
            try:
                worker = JobWorker(store)
                seen: list[dict] = []
                worker.register("noop", lambda payload, job: seen.append(payload))
                job_id = store.enqueue_job("noop", {"x": 1})
                self.assertTrue(worker.run_once())
                self.assertEqual(seen, [{"x": 1}])
                self.assertEqual(store.get_job(job_id)["status"], "done")
                self.assertFalse(worker.run_once())
            finally:
                store.close()


    def test_claim_sets_lease_and_completion_requires_token(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            store = MemoryStore(Path(temp) / "memory.db")
            try:
                job_id = store.enqueue_job("noop")
                job = store.claim_job(lease_seconds=60)
                self.assertIsNotNone(job)
                token = job["lease_token"]
                self.assertTrue(token)
                self.assertTrue(job["lease_until"])
                self.assertFalse(store.complete_job(job_id, "not-the-token"))
                self.assertEqual(store.get_job(job_id)["status"], "running")
                self.assertTrue(store.complete_job(job_id, token))
                self.assertEqual(store.get_job(job_id)["status"], "done")
                self.assertIsNone(store.get_job(job_id)["lease_token"])
            finally:
                store.close()

    def test_expired_lease_is_reclaimed_and_retried(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            store = MemoryStore(Path(temp) / "memory.db")
            try:
                job_id = store.enqueue_job("noop", max_attempts=3)
                job = store.claim_job(lease_seconds=60)
                self.assertIsNotNone(job)
                with store._conn:
                    store._conn.execute(
                        "UPDATE jobs SET lease_until = ? WHERE id = ?",
                        ("2000-01-01T00:00:00+00:00", job_id),
                    )
                self.assertEqual(store.reclaim_stale_jobs(), 1)
                row = store.get_job(job_id)
                self.assertEqual(row["status"], "queued")
                self.assertIsNone(row["lease_token"])
                again = store.claim_job(lease_seconds=60)
                self.assertIsNotNone(again)
                self.assertEqual(again["attempts"], 2)
            finally:
                store.close()

    def test_legacy_running_job_without_lease_is_reclaimed(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            store = MemoryStore(Path(temp) / "memory.db")
            try:
                job_id = store.enqueue_job("noop")
                job = store.claim_job(lease_seconds=60)
                self.assertIsNotNone(job)
                with store._conn:
                    store._conn.execute(
                        "UPDATE jobs SET lease_token = NULL, lease_until = NULL, "
                        "started_at = ? WHERE id = ?",
                        ("2000-01-01T00:00:00+00:00", job_id),
                    )
                self.assertEqual(store.reclaim_stale_jobs(stale_after_seconds=60), 1)
                self.assertEqual(store.get_job(job_id)["status"], "queued")
            finally:
                store.close()

    def test_renew_job_lease_requires_matching_token(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            store = MemoryStore(Path(temp) / "memory.db")
            try:
                job_id = store.enqueue_job("noop")
                job = store.claim_job(lease_seconds=60)
                self.assertIsNotNone(job)
                token = job["lease_token"]
                before = store.get_job(job_id)["lease_until"]
                self.assertFalse(store.renew_job_lease(job_id, "wrong", lease_seconds=120))
                self.assertTrue(store.renew_job_lease(job_id, token, lease_seconds=120))
                after = store.get_job(job_id)["lease_until"]
                self.assertGreaterEqual(after, before)
            finally:
                store.close()

    def test_fail_with_wrong_token_is_ignored(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            store = MemoryStore(Path(temp) / "memory.db")
            try:
                job_id = store.enqueue_job("noop")
                job = store.claim_job(lease_seconds=60)
                self.assertIsNotNone(job)
                token = job["lease_token"]
                self.assertFalse(store.fail_job(job_id, "nope", lease_token="wrong"))
                self.assertEqual(store.get_job(job_id)["status"], "running")
                self.assertTrue(store.fail_job(job_id, "retry me", lease_token=token))
                row = store.get_job(job_id)
                self.assertEqual(row["status"], "queued")
                self.assertIsNone(row["lease_token"])
            finally:
                store.close()


    def test_future_maintenance_job_is_queued_but_not_claimable(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            store = MemoryStore(Path(temp) / "memory.db")
            try:
                job_id = store.enqueue_job(
                    "maintenance",
                    {},
                    run_after="2999-01-01T00:00:00+00:00",
                )
                self.assertTrue(store.has_queued_job("maintenance"))
                self.assertTrue(store.has_pending_job("maintenance"))
                self.assertIsNone(store.claim_job(["maintenance"]))
                with store._conn:
                    store._conn.execute(
                        "UPDATE jobs SET run_after = ? WHERE id = ?",
                        ("2000-01-01T00:00:00+00:00", job_id),
                    )
                self.assertIsNotNone(store.claim_job(["maintenance"]))
            finally:
                store.close()

    def test_singleton_jobs_do_not_duplicate(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            store = MemoryStore(Path(temp) / "memory.db")
            try:
                first = store.enqueue_job("maintenance")
                self.assertEqual(store.enqueue_job("maintenance"), first)
                self.assertEqual(
                    store._conn.execute(
                        "SELECT COUNT(*) FROM jobs WHERE kind='maintenance'"
                    ).fetchone()[0],
                    1,
                )

                consolidate = store.enqueue_job("consolidate")
                self.assertEqual(store.enqueue_job("consolidate"), consolidate)

                first_extract = store.enqueue_job("extract_turn")
                second_extract = store.enqueue_job("extract_turn")
                self.assertNotEqual(first_extract, second_extract)

                store.complete_job(first)
                self.assertGreater(store.enqueue_job("maintenance"), first)
            finally:
                store.close()

    def test_observations_are_staged_and_resolved(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            store = MemoryStore(Path(temp) / "memory.db")
            try:
                observation = store.add_observation(
                    "s1",
                    "User prefers short answers",
                    type="user_pref",
                    confidence=0.9,
                    evidence="I prefer short answers",
                )
                self.assertEqual(observation["status"], "candidate")
                rows = store.list_observations(status="candidate")
                self.assertEqual(len(rows), 1)
                self.assertEqual(rows[0]["text"], "User prefers short answers")
                store.resolve_observation(observation["id"], "accepted")
                self.assertEqual(store.list_observations(status="candidate"), [])
                self.assertEqual(store.observation_stats().get("accepted"), 1)
            finally:
                store.close()


if __name__ == "__main__":
    unittest.main()
