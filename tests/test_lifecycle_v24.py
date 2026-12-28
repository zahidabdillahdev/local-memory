"""Schema v24 memory lifecycle: context TTL and importance decay."""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import sys
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest import mock

import core.cli as cli

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from core.config import DEFAULT_CONFIG, _coerce_config
from core.extraction import ObservationResolver
from core.lifecycle import (
    CONTEXT_TTL_ACTION,
    decay_importance,
    decay_rate_for_kind,
    expire_context_facts,
    initial_importance_for_kind,
    lifecycle_status,
    run_lifecycle,
)
from core.store import EXPIRY_REASON, MemoryStore, utc_now


def _iso_days_ago(days: float) -> str:
    return (
        datetime.now(timezone.utc) - timedelta(days=days)
    ).isoformat(timespec="seconds")


def _seed(
    store: MemoryStore,
    text: str,
    *,
    memory_kind: str = "knowledge",
    days_old: float = 0.0,
    importance: float = 0.6,
    category: str = "project",
    source: str = "test",
    pinned: bool = False,
    last_recalled_at: str = "",
) -> int:
    row = store.add_fact(
        text,
        category=category,
        importance=importance,
        memory_kind=memory_kind,
        provenance_kind="turn",
        source=source,
        pinned=pinned,
    )
    fact_id = int(row["id"])
    sets = ["created_at = ?"]
    params: list[object] = [_iso_days_ago(days_old)]
    if last_recalled_at:
        sets.append("last_recalled_at = ?")
        params.append(last_recalled_at)
    params.append(fact_id)
    with store._conn:
        store._conn.execute(
            f"UPDATE facts SET {', '.join(sets)} WHERE id = ?",
            tuple(params),
        )
    return fact_id


class LifecycleConfigTests(unittest.TestCase):
    def test_defaults(self) -> None:
        self.assertEqual(DEFAULT_CONFIG["context_ttl_days"], 7)
        self.assertTrue(DEFAULT_CONFIG["lifecycle_expire_enabled"])
        self.assertEqual(DEFAULT_CONFIG["lifecycle_expire_interval_hours"], 1)
        self.assertFalse(DEFAULT_CONFIG["lifecycle_decay_enabled"])
        self.assertEqual(DEFAULT_CONFIG["lifecycle_decay_interval_hours"], 24)
        self.assertEqual(DEFAULT_CONFIG["lifecycle_decay_floor"], 0.01)
        self.assertEqual(DEFAULT_CONFIG["lifecycle_decay_skip_recalled_days"], 30)
        self.assertEqual(DEFAULT_CONFIG["lifecycle_decay_context"], 0.95)
        self.assertEqual(DEFAULT_CONFIG["lifecycle_decay_knowledge"], 0.995)
        self.assertEqual(DEFAULT_CONFIG["lifecycle_decay_identity"], 1.0)
        self.assertEqual(DEFAULT_CONFIG["lifecycle_importance_context"], 0.5)
        self.assertEqual(DEFAULT_CONFIG["lifecycle_importance_knowledge"], 0.8)
        self.assertEqual(DEFAULT_CONFIG["lifecycle_importance_identity"], 1.0)

    def test_coercion_clamps_values(self) -> None:
        coerced = _coerce_config(
            {
                "context_ttl_days": 99999,
                "lifecycle_decay_knowledge": 5,
                "lifecycle_expire_enabled": "false",
                "lifecycle_decay_skip_recalled_days": -3,
                "lifecycle_expire_interval_hours": 0,
            }
        )
        self.assertEqual(coerced["context_ttl_days"], 3650)
        self.assertEqual(coerced["lifecycle_decay_knowledge"], 1.0)
        self.assertFalse(coerced["lifecycle_expire_enabled"])
        self.assertEqual(coerced["lifecycle_decay_skip_recalled_days"], 0)
        self.assertEqual(coerced["lifecycle_expire_interval_hours"], 1)

    def test_rate_and_initial_importance_helpers(self) -> None:
        self.assertEqual(decay_rate_for_kind({}, "knowledge"), 0.995)
        self.assertEqual(
            decay_rate_for_kind({"lifecycle_decay_knowledge": 0.5}, "knowledge"),
            0.5,
        )
        self.assertEqual(decay_rate_for_kind({}, "unknown"), 1.0)
        self.assertEqual(initial_importance_for_kind({}, "identity"), 1.0)
        self.assertEqual(initial_importance_for_kind({}, "knowledge"), 0.8)
        self.assertEqual(initial_importance_for_kind({}, "context"), 0.5)
        self.assertIsNone(initial_importance_for_kind({}, ""))
        self.assertIsNone(initial_importance_for_kind({}, "uncertainty"))


class LifecycleExpireTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="lm-lifecycle-expire-")
        self.store = MemoryStore(Path(self._tmp.name) / "memory.db")

    def tearDown(self) -> None:
        self.store.close()
        self._tmp.cleanup()

    def test_dry_run_is_default_and_does_not_mutate(self) -> None:
        old = _seed(
            self.store, "Old context", memory_kind="context", days_old=10
        )
        result = expire_context_facts(self.store, config={})
        self.assertTrue(result["dry_run"])
        self.assertEqual(result["candidates"], 1)
        self.assertEqual(result["ids"], [old])
        row = self.store.get_fact(old)
        self.assertIsNotNone(row)
        self.assertIsNone(row["valid_to"])

    def test_apply_soft_expires_context_only(self) -> None:
        old = _seed(
            self.store,
            "Old context",
            memory_kind="context",
            days_old=10,
            importance=0.5,
        )
        young = _seed(
            self.store, "Young context", memory_kind="context", days_old=2
        )
        knowledge = _seed(
            self.store,
            "Old knowledge",
            memory_kind="knowledge",
            days_old=400,
        )
        identity = _seed(
            self.store, "Old identity", memory_kind="identity", days_old=400
        )
        pinned = _seed(
            self.store,
            "Pinned context",
            memory_kind="context",
            days_old=400,
            pinned=True,
        )
        with self.store._conn:
            self.store._conn.execute(
                "INSERT INTO embeddings (owner_type, owner_id, model, dim, "
                "vector, norm, created_at) VALUES ('fact', ?, 'test', 2, ?, "
                "1.0, ?)",
                (str(old), b"\x00" * 8, utc_now()),
            )

        result = expire_context_facts(self.store, config={}, apply=True)
        self.assertEqual(result["expired"], 1)
        expired_row = self.store.get_fact_any_state(old)
        self.assertIsNotNone(expired_row["valid_to"])
        self.assertEqual(expired_row["supersede_reason"], EXPIRY_REASON)
        self.assertIsNone(self.store.get_fact(old))
        self.assertIsNotNone(self.store.get_fact(young))
        self.assertIsNotNone(self.store.get_fact(knowledge))
        self.assertIsNotNone(self.store.get_fact(identity))
        self.assertIsNotNone(self.store.get_fact(pinned))
        self.assertEqual(
            self.store._conn.execute(
                "SELECT COUNT(*) FROM embeddings WHERE owner_type = 'fact' "
                "AND owner_id = ?",
                (str(old),),
            ).fetchone()[0],
            0,
        )
        history = self.store._conn.execute(
            "SELECT action, metadata FROM fact_history WHERE fact_id = ? "
            "ORDER BY id DESC LIMIT 1",
            (old,),
        ).fetchone()
        self.assertEqual(history["action"], CONTEXT_TTL_ACTION)
        metadata = json.loads(history["metadata"])
        self.assertEqual(metadata["actor"], "lifecycle")
        self.assertEqual(metadata["reason"], "context ttl")
        self.assertTrue(self.store.get_meta("lifecycle_last_expire_at"))
        run = self.store._conn.execute(
            "SELECT kind, stage, status, items_in, items_out "
            "FROM pipeline_runs WHERE kind = 'lifecycle' ORDER BY id DESC LIMIT 1"
        ).fetchone()
        self.assertIsNotNone(run)
        self.assertEqual(run["stage"], "expire")
        self.assertEqual(run["status"], "ok")
        self.assertEqual(int(run["items_in"]), 1)
        self.assertEqual(int(run["items_out"]), 1)

    def test_ttl_zero_disables_expiry(self) -> None:
        old = _seed(
            self.store, "Old context", memory_kind="context", days_old=10
        )
        result = expire_context_facts(
            self.store, config={"context_ttl_days": 0}, apply=True
        )
        self.assertEqual(result["candidates"], 0)
        self.assertIn("skipped", result)
        self.assertIsNotNone(self.store.get_fact(old))

    def test_limit_caps_one_run(self) -> None:
        for index in range(3):
            _seed(
                self.store,
                f"Old context {index}",
                memory_kind="context",
                days_old=10,
            )
        first = expire_context_facts(
            self.store, config={}, apply=True, limit=2
        )
        self.assertEqual(first["expired"], 2)
        second = expire_context_facts(self.store, config={}, apply=True)
        self.assertEqual(second["expired"], 1)


class LifecycleDecayTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="lm-lifecycle-decay-")
        self.store = MemoryStore(Path(self._tmp.name) / "memory.db")

    def tearDown(self) -> None:
        self.store.close()
        self._tmp.cleanup()

    def test_dry_run_then_apply_per_kind(self) -> None:
        knowledge = _seed(
            self.store, "Knowledge fact", memory_kind="knowledge", importance=0.8
        )
        context = _seed(
            self.store, "Context fact", memory_kind="context", importance=0.5
        )
        identity = _seed(
            self.store, "Identity fact", memory_kind="identity", importance=1.0
        )
        pinned = _seed(
            self.store,
            "Pinned knowledge",
            memory_kind="knowledge",
            importance=0.8,
            pinned=True,
        )
        dry = decay_importance(self.store, config={})
        self.assertTrue(dry["dry_run"])
        self.assertEqual(dry["candidates"]["knowledge"], 1)
        self.assertEqual(dry["candidates"]["context"], 1)
        self.assertEqual(dry["candidates"]["identity"], 0)
        self.assertEqual(self.store.get_fact(knowledge)["importance"], 0.8)

        result = decay_importance(self.store, config={}, apply=True)
        self.assertEqual(result["updated"]["knowledge"], 1)
        self.assertEqual(result["updated"]["context"], 1)
        self.assertEqual(result["updated"]["identity"], 0)
        self.assertAlmostEqual(
            self.store.get_fact(knowledge)["importance"], 0.8 * 0.995, places=6
        )
        self.assertAlmostEqual(
            self.store.get_fact(context)["importance"], 0.5 * 0.95, places=6
        )
        self.assertEqual(self.store.get_fact(identity)["importance"], 1.0)
        self.assertEqual(self.store.get_fact(pinned)["importance"], 0.8)
        self.assertTrue(self.store.get_meta("lifecycle_last_decay_at"))
        run = self.store._conn.execute(
            "SELECT stage, items_in, items_out FROM pipeline_runs "
            "WHERE kind = 'lifecycle' ORDER BY id DESC LIMIT 1"
        ).fetchone()
        self.assertEqual(run["stage"], "decay")
        self.assertEqual(int(run["items_in"]), 2)
        self.assertEqual(int(run["items_out"]), 2)

    def test_recently_recalled_facts_skip_decay(self) -> None:
        recent = _seed(
            self.store,
            "Recently recalled knowledge",
            memory_kind="knowledge",
            importance=0.8,
            last_recalled_at=_iso_days_ago(5),
        )
        stale = _seed(
            self.store,
            "Long unused knowledge",
            memory_kind="knowledge",
            importance=0.8,
            last_recalled_at=_iso_days_ago(60),
        )
        never = _seed(
            self.store,
            "Never recalled knowledge",
            memory_kind="knowledge",
            importance=0.8,
        )
        result = decay_importance(self.store, config={}, apply=True)
        self.assertEqual(result["updated"]["knowledge"], 2)
        self.assertEqual(self.store.get_fact(recent)["importance"], 0.8)
        self.assertAlmostEqual(
            self.store.get_fact(stale)["importance"], 0.8 * 0.995, places=6
        )
        self.assertAlmostEqual(
            self.store.get_fact(never)["importance"], 0.8 * 0.995, places=6
        )

    def test_floor_and_custom_rate(self) -> None:
        tiny = _seed(
            self.store,
            "Tiny importance",
            memory_kind="knowledge",
            importance=0.01001,
        )
        result = decay_importance(self.store, config={}, apply=True)
        self.assertEqual(result["updated"]["knowledge"], 1)
        self.assertEqual(self.store.get_fact(tiny)["importance"], 0.01)
        self.assertEqual(
            decay_rate_for_kind({"lifecycle_decay_knowledge": 0.5}, "knowledge"),
            0.5,
        )

    def test_run_lifecycle_keeps_decay_off_by_default(self) -> None:
        _seed(
            self.store, "Knowledge fact", memory_kind="knowledge", importance=0.8
        )
        result = run_lifecycle(self.store, config={}, apply=True)
        self.assertTrue(result["expire"]["ok"])
        self.assertEqual(result["expire"]["expired"], 0)
        self.assertEqual(
            result["decay"].get("skipped"),
            "lifecycle_decay_enabled is false",
        )


class LifecycleStatusTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="lm-lifecycle-status-")
        self.store = MemoryStore(Path(self._tmp.name) / "memory.db")

    def tearDown(self) -> None:
        self.store.close()
        self._tmp.cleanup()

    def test_status_reports_active_kinds_and_candidates(self) -> None:
        _seed(self.store, "Old context", memory_kind="context", days_old=10)
        _seed(self.store, "Young context", memory_kind="context", days_old=1)
        _seed(self.store, "Knowledge", memory_kind="knowledge")
        status = lifecycle_status(self.store, config={})
        self.assertEqual(status["active_by_kind"].get("context"), 2)
        self.assertEqual(status["active_by_kind"].get("knowledge"), 1)
        self.assertEqual(status["expire_candidates"], 1)
        self.assertFalse(status["decay_enabled"])
        self.assertEqual(status["last_expire_at"], "")
        self.assertEqual(status["last_decay_at"], "")


class ObservationImportanceTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="lm-lifecycle-obs-")
        self.store = MemoryStore(Path(self._tmp.name) / "memory.db")

    def tearDown(self) -> None:
        self.store.close()
        self._tmp.cleanup()

    def _resolve(self, kind: str, *, type_: str = "general"):
        observation = self.store.add_observation(
            "s1",
            f"Observation for {kind or 'none'} {type_}",
            type=type_,
            confidence=0.9,
            memory_kind=kind,
        )
        resolver = ObservationResolver(self.store, evolution_config=DEFAULT_CONFIG)
        result = resolver.resolve(
            observation,
            peer_id="local-user",
            workspace_id="hermes",
            scope_id="",
        )
        self.assertIn(result.get("status"), {"created", "duplicate"})
        return self.store.get_fact(int(result["fact_id"]))

    def test_memory_kind_sets_initial_importance(self) -> None:
        self.assertEqual(self._resolve("identity")["importance"], 1.0)
        self.assertEqual(self._resolve("context")["importance"], 0.5)
        self.assertEqual(self._resolve("knowledge")["importance"], 0.8)
        fallback = self._resolve("", type_="decision")
        self.assertEqual(fallback["importance"], 0.8)
        self.assertEqual(fallback["memory_kind"], "knowledge")


class LifecycleJobTests(unittest.TestCase):
    def test_maybe_enqueue_and_handle_lifecycle_job(self) -> None:
        from test_prefetch import _load_provider_module

        module = _load_provider_module()
        with tempfile.TemporaryDirectory(prefix="lm-lifecycle-job-") as tmp:
            store = MemoryStore(Path(tmp) / "memory.db")
            try:
                _seed(
                    store,
                    "Old context",
                    memory_kind="context",
                    days_old=10,
                )
                provider = object.__new__(module.LocalMemoryProvider)
                provider._store = store
                provider._config = dict(module.DEFAULT_CONFIG)
                provider._peer_id = "local-user"
                provider._workspace_id = "hermes"
                provider._maybe_enqueue_lifecycle()
                jobs = store._conn.execute(
                    "SELECT kind FROM jobs WHERE kind = 'lifecycle'"
                ).fetchall()
                self.assertEqual(len(jobs), 1)
                provider._maybe_enqueue_lifecycle()
                self.assertEqual(
                    store._conn.execute(
                        "SELECT COUNT(*) FROM jobs WHERE kind = 'lifecycle'"
                    ).fetchone()[0],
                    1,
                )
                provider._handle_lifecycle_job(
                    {"trigger_reason": "interval"}, {"id": 1}
                )
                self.assertTrue(store.get_meta("lifecycle_last_expire_at"))
                self.assertEqual(
                    store._conn.execute(
                        "SELECT COUNT(*) FROM facts WHERE memory_kind = 'context' "
                        "AND valid_to IS NULL"
                    ).fetchone()[0],
                    0,
                )
            finally:
                store.close()

    def test_maybe_enqueue_lifecycle_respects_disabled_config(self) -> None:
        from test_prefetch import _load_provider_module

        module = _load_provider_module()
        with tempfile.TemporaryDirectory(prefix="lm-lifecycle-off-") as tmp:
            store = MemoryStore(Path(tmp) / "memory.db")
            try:
                provider = object.__new__(module.LocalMemoryProvider)
                provider._store = store
                provider._config = dict(module.DEFAULT_CONFIG)
                provider._config["lifecycle_expire_enabled"] = False
                provider._config["lifecycle_decay_enabled"] = False
                provider._peer_id = "local-user"
                provider._workspace_id = "hermes"
                provider._maybe_enqueue_lifecycle()
                self.assertEqual(
                    store._conn.execute(
                        "SELECT COUNT(*) FROM jobs WHERE kind = 'lifecycle'"
                    ).fetchone()[0],
                    0,
                )
            finally:
                store.close()

    def test_expire_job_does_not_decay_before_interval(self) -> None:
        from test_prefetch import _load_provider_module

        module = _load_provider_module()
        with tempfile.TemporaryDirectory(prefix="lm-lifecycle-interval-") as tmp:
            store = MemoryStore(Path(tmp) / "memory.db")
            try:
                old_context = _seed(
                    store, "Old context", memory_kind="context", days_old=10
                )
                knowledge = _seed(
                    store,
                    "Knowledge fact",
                    memory_kind="knowledge",
                    importance=0.8,
                )
                provider = object.__new__(module.LocalMemoryProvider)
                provider._store = store
                provider._config = dict(module.DEFAULT_CONFIG)
                provider._config["lifecycle_decay_enabled"] = True
                provider._peer_id = "local-user"
                provider._workspace_id = "hermes"
                with store._conn:
                    store._conn.execute(
                        "INSERT OR REPLACE INTO meta (key, value) VALUES (?, ?)",
                        ("lifecycle_last_decay_at", utc_now()),
                    )
                provider._maybe_enqueue_lifecycle()
                job = store._conn.execute(
                    "SELECT payload FROM jobs WHERE kind = 'lifecycle'"
                ).fetchone()
                payload = json.loads(job["payload"])
                self.assertTrue(payload["expire"])
                self.assertFalse(payload["decay"])
                provider._handle_lifecycle_job(payload, {})
                self.assertIsNone(store.get_fact(old_context))
                self.assertEqual(store.get_fact(knowledge)["importance"], 0.8)
            finally:
                store.close()

    def test_decay_job_runs_only_after_its_interval(self) -> None:
        from test_prefetch import _load_provider_module

        module = _load_provider_module()
        with tempfile.TemporaryDirectory(prefix="lm-lifecycle-decay-due-") as tmp:
            store = MemoryStore(Path(tmp) / "memory.db")
            try:
                knowledge = _seed(
                    store,
                    "Knowledge fact",
                    memory_kind="knowledge",
                    importance=0.8,
                )
                provider = object.__new__(module.LocalMemoryProvider)
                provider._store = store
                provider._config = dict(module.DEFAULT_CONFIG)
                provider._config["lifecycle_decay_enabled"] = True
                provider._peer_id = "local-user"
                provider._workspace_id = "hermes"
                old_run = (
                    datetime.now(timezone.utc) - timedelta(hours=25)
                ).isoformat(timespec="seconds")
                with store._conn:
                    store._conn.execute(
                        "INSERT OR REPLACE INTO meta (key, value) VALUES (?, ?)",
                        ("lifecycle_last_expire_at", utc_now()),
                    )
                    store._conn.execute(
                        "INSERT OR REPLACE INTO meta (key, value) VALUES (?, ?)",
                        ("lifecycle_last_decay_at", old_run),
                    )
                provider._maybe_enqueue_lifecycle()
                job = store._conn.execute(
                    "SELECT payload FROM jobs WHERE kind = 'lifecycle'"
                ).fetchone()
                payload = json.loads(job["payload"])
                self.assertFalse(payload["expire"])
                self.assertTrue(payload["decay"])
                provider._handle_lifecycle_job(payload, {})
                self.assertAlmostEqual(
                    store.get_fact(knowledge)["importance"],
                    0.8 * 0.995,
                    places=6,
                )
            finally:
                store.close()

    def test_recent_expire_and_decay_enqueue_nothing(self) -> None:
        from test_prefetch import _load_provider_module

        module = _load_provider_module()
        with tempfile.TemporaryDirectory(prefix="lm-lifecycle-fresh-") as tmp:
            store = MemoryStore(Path(tmp) / "memory.db")
            try:
                provider = object.__new__(module.LocalMemoryProvider)
                provider._store = store
                provider._config = dict(module.DEFAULT_CONFIG)
                provider._config["lifecycle_decay_enabled"] = True
                provider._peer_id = "local-user"
                provider._workspace_id = "hermes"
                with store._conn:
                    store._conn.execute(
                        "INSERT OR REPLACE INTO meta (key, value) VALUES (?, ?)",
                        ("lifecycle_last_expire_at", utc_now()),
                    )
                    store._conn.execute(
                        "INSERT OR REPLACE INTO meta (key, value) VALUES (?, ?)",
                        ("lifecycle_last_decay_at", utc_now()),
                    )
                provider._maybe_enqueue_lifecycle()
                self.assertEqual(
                    store._conn.execute(
                        "SELECT COUNT(*) FROM jobs WHERE kind = 'lifecycle'"
                    ).fetchone()[0],
                    0,
                )
            finally:
                store.close()


class ForgetHistoryActionTests(unittest.TestCase):
    def test_forget_fact_records_custom_history_action(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-lifecycle-forget-") as tmp:
            store = MemoryStore(Path(tmp) / "memory.db")
            try:
                fact_id = _seed(store, "Forgettable fact")
                store.forget_fact(
                    fact_id,
                    reason="test",
                    actor="unit",
                    history_action=CONTEXT_TTL_ACTION,
                    supersede_reason=EXPIRY_REASON,
                )
                row = store._conn.execute(
                    "SELECT action FROM fact_history WHERE fact_id = ? "
                    "ORDER BY id DESC LIMIT 1",
                    (fact_id,),
                ).fetchone()
                self.assertEqual(row["action"], CONTEXT_TTL_ACTION)
                fact = store.get_fact_any_state(fact_id)
                self.assertEqual(fact["supersede_reason"], EXPIRY_REASON)
            finally:
                store.close()



def run_cli(home: Path, *argv: str) -> tuple[int, str, str]:
    parser = argparse.ArgumentParser(prog="hermes")
    subs = parser.add_subparsers()
    lm = subs.add_parser("local-memory")
    cli.register_cli(lm)
    args = parser.parse_args(["local-memory", *argv])
    stdout, stderr = io.StringIO(), io.StringIO()
    with mock.patch.object(cli, "_home", return_value=home):
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            code = args.func(args)
    return code, stdout.getvalue(), stderr.getvalue()


class LifecycleCliTests(unittest.TestCase):
    def _seed_home(self, home: Path) -> dict[str, int]:
        store = MemoryStore(home / "local_memory.db")
        try:
            old = _seed(
                store, "Old context", memory_kind="context", days_old=10
            )
            young = _seed(
                store, "Young context", memory_kind="context", days_old=1
            )
            knowledge = _seed(
                store,
                "Knowledge fact",
                memory_kind="knowledge",
                importance=0.8,
            )
            return {"old": old, "young": young, "knowledge": knowledge}
        finally:
            store.close()

    def test_status_is_read_only_and_requires_a_flag(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-lifecycle-cli-") as tmp:
            home = Path(tmp)
            ids = self._seed_home(home)
            code, out, err = run_cli(home, "lifecycle")
            self.assertEqual(code, 2)
            self.assertIn("choose --status", err)
            code, out, err = run_cli(home, "lifecycle", "--status", "--json")
            self.assertEqual(code, 0, err)
            payload = json.loads(out)
            self.assertTrue(payload["read_only"])
            status = payload["actions"]["status"]
            self.assertEqual(status["active_by_kind"]["context"], 2)
            self.assertEqual(status["active_by_kind"]["knowledge"], 1)
            self.assertEqual(status["expire_candidates"], 1)
            self.assertFalse(status["decay_enabled"])
            store = MemoryStore(home / "local_memory.db")
            try:
                self.assertIsNotNone(store.get_fact(ids["old"]))
            finally:
                store.close()

    def test_expire_defaults_to_dry_run_and_dry_run_wins_over_yes(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-lifecycle-cli-dry-") as tmp:
            home = Path(tmp)
            ids = self._seed_home(home)
            code, out, err = run_cli(home, "lifecycle", "--expire", "--json")
            self.assertEqual(code, 0, err)
            payload = json.loads(out)
            self.assertTrue(payload["dry_run"])
            self.assertEqual(payload["actions"]["expire"]["candidates"], 1)
            self.assertEqual(payload["actions"]["expire"]["expired"], 0)
            code, out, err = run_cli(
                home, "lifecycle", "--expire", "--yes", "--dry-run", "--json"
            )
            self.assertEqual(code, 0, err)
            payload = json.loads(out)
            self.assertTrue(payload["dry_run"])
            self.assertEqual(payload["actions"]["expire"]["expired"], 0)
            store = MemoryStore(home / "local_memory.db")
            try:
                self.assertIsNotNone(store.get_fact(ids["old"]))
            finally:
                store.close()

    def test_expire_yes_soft_expires_only_old_context(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-lifecycle-cli-exp-") as tmp:
            home = Path(tmp)
            ids = self._seed_home(home)
            code, out, err = run_cli(
                home, "lifecycle", "--expire", "--yes", "--json"
            )
            self.assertEqual(code, 0, err)
            payload = json.loads(out)
            self.assertFalse(payload["dry_run"])
            self.assertEqual(payload["actions"]["expire"]["expired"], 1)
            store = MemoryStore(home / "local_memory.db")
            try:
                self.assertIsNone(store.get_fact(ids["old"]))
                self.assertIsNotNone(store.get_fact(ids["young"]))
                self.assertIsNotNone(store.get_fact(ids["knowledge"]))
                row = store.get_fact_any_state(ids["old"])
                self.assertEqual(row["supersede_reason"], EXPIRY_REASON)
            finally:
                store.close()

    def test_decay_yes_uses_enabled_config(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-lifecycle-cli-dec-") as tmp:
            home = Path(tmp)
            ids = self._seed_home(home)
            (home / "local_memory.json").write_text(
                json.dumps({"lifecycle_decay_enabled": True}), encoding="utf-8"
            )
            code, out, err = run_cli(
                home, "lifecycle", "--decay", "--yes", "--json"
            )
            self.assertEqual(code, 0, err)
            payload = json.loads(out)
            decay = payload["actions"]["decay"]
            self.assertEqual(decay["updated"]["knowledge"], 1)
            self.assertEqual(decay["updated"]["context"], 2)
            store = MemoryStore(home / "local_memory.db")
            try:
                self.assertAlmostEqual(
                    store.get_fact(ids["knowledge"])["importance"],
                    0.8 * 0.995,
                    places=6,
                )
            finally:
                store.close()

    def test_human_output(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-lifecycle-cli-txt-") as tmp:
            home = Path(tmp)
            self._seed_home(home)
            code, out, err = run_cli(home, "lifecycle", "--status")
            self.assertEqual(code, 0, err)
            self.assertIn("local-memory lifecycle (read-only)", out)
            self.assertIn("context 2", out)
            code, out, err = run_cli(home, "lifecycle", "--expire")
            self.assertEqual(code, 0, err)
            self.assertIn("local-memory lifecycle (dry-run)", out)
            self.assertIn("dry run", out)



if __name__ == "__main__":
    unittest.main()
