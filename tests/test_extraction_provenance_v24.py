"""Schema v24 extraction memory kinds and verbatim evidence spans."""

from __future__ import annotations

import json
import sys
import tempfile
import threading
import types
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from core.config import DEFAULT_CONFIG
from core.extraction import (
    EXTRACTION_SCHEMA,
    ObservationResolver,
    approve_observation,
    evidence_span,
    parse_extraction_result,
)
from core.preview import _provider_class
from core.store import MemoryStore

MEMORY_KIND_ENUM = ["identity", "knowledge", "context", "instruction"]


def _make_provider(store: MemoryStore):
    module = _provider_class()
    provider = object.__new__(module)
    provider._store = store
    provider._sessions = None
    provider._home = store.db_path.parent
    provider._peer_id = "local-user"
    provider._workspace_id = "hermes"
    provider._scope_id = ""
    provider._active_scope = ""
    provider._scope_auto_resolved = False
    provider._config = dict(DEFAULT_CONFIG)
    provider._session_id = "s1"
    provider._embedding_index = None
    provider._embedder = None
    provider._embedding_lock = threading.Lock()
    provider._embedding_failures = 0
    provider._embedding_circuit_open_until = 0.0
    provider._embedding_last_error = ""
    provider._last_recall_count = 0
    provider._llm = types.SimpleNamespace(model="fake-model")
    provider._resolver = ObservationResolver(store)
    provider._stopping = threading.Event()
    provider._embedding_workers = set()
    provider._embedding_workers_lock = threading.Lock()
    provider._embedding_slots = None
    return provider


class ExtractionSchemaKindTests(unittest.TestCase):
    def test_extraction_schema_has_memory_kind_enum(self) -> None:
        item = EXTRACTION_SCHEMA["properties"]["observations"]["items"]
        prop = item["properties"]["memory_kind"]
        self.assertEqual(prop["type"], "string")
        self.assertEqual(prop["enum"], MEMORY_KIND_ENUM)
        self.assertNotIn("memory_kind", item["required"])
        self.assertEqual(
            item["required"], ["text", "type", "confidence", "evidence"]
        )

    def test_parse_extraction_result_normalises_memory_kind(self) -> None:
        parsed = parse_extraction_result(
            {
                "observations": [
                    {
                        "text": "User lives in a small town",
                        "type": "general",
                        "memory_kind": "identity",
                        "confidence": 0.9,
                        "evidence": "aku tinggal di kota kecil",
                    },
                    {
                        "text": "Temporary task: schema v24",
                        "type": "project",
                        "memory_kind": "context",
                        "confidence": 0.9,
                        "evidence": "",
                    },
                    {
                        "text": "Always answer in English",
                        "type": "preference",
                        "memory_kind": "instruction",
                        "confidence": 0.9,
                        "evidence": "",
                    },
                    {
                        "text": "Unknown kind falls back",
                        "type": "general",
                        "memory_kind": "bogus",
                        "confidence": 0.9,
                        "evidence": "",
                    },
                    {
                        "text": "Missing kind defaults",
                        "type": "general",
                        "confidence": 0.9,
                        "evidence": "",
                    },
                ]
            }
        )
        self.assertEqual(
            [item["memory_kind"] for item in parsed],
            ["identity", "context", "instruction", "knowledge", "knowledge"],
        )

    def test_evidence_span_offsets(self) -> None:
        text = "I prefer PostgreSQL for analytics."
        start, end = evidence_span(text, "PostgreSQL")
        self.assertEqual((start, end), (9, 19))
        self.assertEqual(text[start:end], "PostgreSQL")
        self.assertEqual(evidence_span(text, "not in text"), (None, None))
        self.assertEqual(evidence_span("", "PostgreSQL"), (None, None))
        self.assertEqual(evidence_span(text, ""), (None, None))
        self.assertEqual(evidence_span(text, "  PostgreSQL  "), (9, 19))


class ObservationResolverSpanTests(unittest.TestCase):
    def test_resolver_writes_memory_kind_and_span(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-span-resolver-") as tmp:
            store = MemoryStore(Path(tmp) / "memory.db")
            try:
                observation = store.add_observation(
                    "s1",
                    "User prefers PostgreSQL",
                    type="project",
                    confidence=0.95,
                    memory_kind="knowledge",
                )
                observation = {
                    **observation,
                    "source_span_start": 4,
                    "source_span_end": 14,
                }
                resolver = ObservationResolver(store)
                result = resolver.resolve(
                    observation,
                    peer_id="local-user",
                    workspace_id="hermes",
                    scope_id="",
                )
                fact = store.get_fact(int(result["fact_id"]))
                self.assertEqual(fact["memory_kind"], "knowledge")
                self.assertEqual(fact["provenance_kind"], "turn")
                self.assertEqual(fact["source_span_start"], 4)
                self.assertEqual(fact["source_span_end"], 14)
            finally:
                store.close()


class ExtractionJobSpanTests(unittest.TestCase):
    def test_extract_job_sets_span_and_kind_on_auto_accepted_fact(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-span-job-") as tmp:
            store = MemoryStore(Path(tmp) / "memory.db")
            try:
                provider = _make_provider(store)
                user_text = "Remember: I am migrating the database to PostgreSQL."
                observations = [
                    {
                        "text": "User migrates the database to PostgreSQL",
                        "type": "project",
                        "memory_kind": "context",
                        "confidence": 0.95,
                        "evidence": "migrating the database to PostgreSQL",
                        "valid_to": None,
                    }
                ]
                with mock.patch.object(
                    provider,
                    "_extract_observations",
                    return_value=observations,
                ):
                    provider._handle_extract_job(
                        {
                            "session_id": "s1",
                            "user": user_text,
                        },
                        {"attempts": 0, "max_attempts": 3},
                    )
                rows = store.list_observations(status="accepted")
                self.assertEqual(len(rows), 1)
                fact = store.get_fact(int(rows[0]["resolved_fact_id"]))
                self.assertIsNotNone(fact)
                self.assertEqual(fact["memory_kind"], "context")
                self.assertEqual(fact["provenance_kind"], "turn")
                start = int(fact["source_span_start"])
                end = int(fact["source_span_end"])
                self.assertEqual(
                    user_text[start:end], "migrating the database to PostgreSQL"
                )
            finally:
                store.close()

    def test_extract_job_leaves_span_null_when_evidence_not_verbatim(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-span-paraphrase-") as tmp:
            store = MemoryStore(Path(tmp) / "memory.db")
            try:
                provider = _make_provider(store)
                observations = [
                    {
                        "text": "User uses PostgreSQL",
                        "type": "project",
                        "memory_kind": "knowledge",
                        "confidence": 0.95,
                        "evidence": "paraphrased evidence that is not in the turn",
                        "valid_to": None,
                    }
                ]
                with mock.patch.object(
                    provider,
                    "_extract_observations",
                    return_value=observations,
                ):
                    provider._handle_extract_job(
                        {
                            "session_id": "s1",
                            "user": "Aku pakai PostgreSQL untuk database.",
                        },
                        {"attempts": 0, "max_attempts": 3},
                    )
                rows = store.list_observations(status="accepted")
                fact = store.get_fact(int(rows[0]["resolved_fact_id"]))
                self.assertIsNone(fact["source_span_start"])
                self.assertIsNone(fact["source_span_end"])
            finally:
                store.close()


class ApprovalSpanTests(unittest.TestCase):
    def test_approve_recomputes_span_from_source_event(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-span-approve-") as tmp:
            store = MemoryStore(Path(tmp) / "memory.db")
            try:
                store.archive_events(
                    "s1",
                    [
                        {
                            "role": "user",
                            "content": "Remember: I use PostgreSQL for analytics.",
                        }
                    ],
                    turn_id="t1",
                )
                event = store._conn.execute(
                    "SELECT id, content FROM events WHERE session_id = 's1' "
                    "AND role = 'user'"
                ).fetchone()
                event_text = str(event["content"])
                evidence = "PostgreSQL for analytics"
                observation = store.add_observation(
                    "s1",
                    "User uses PostgreSQL for analytics",
                    event_id=int(event["id"]),
                    type="project",
                    confidence=0.95,
                    evidence=evidence,
                    memory_kind="knowledge",
                )
                result = approve_observation(store, observation, actor="tester")
                fact = store.get_fact(int(result["fact_id"]))
                self.assertIsNotNone(fact)
                start = int(fact["source_span_start"])
                end = int(fact["source_span_end"])
                self.assertEqual(event_text[start:end], evidence)
            finally:
                store.close()


    def test_approve_uses_source_event_override_for_span(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-span-override-") as tmp:
            store = MemoryStore(Path(tmp) / "memory.db")
            try:
                store.archive_events(
                    "s1",
                    [
                        {
                            "role": "user",
                            "content": "A: I use PostgreSQL for analytics.",
                        }
                    ],
                    turn_id="t1",
                )
                store.archive_events(
                    "s1",
                    [
                        {
                            "role": "user",
                            "content": "BB: I use PostgreSQL for analytics.",
                        }
                    ],
                    turn_id="t2",
                )
                rows = store._conn.execute(
                    "SELECT id, content FROM events WHERE session_id = 's1' "
                    "ORDER BY id"
                ).fetchall()
                first, second = rows[0], rows[1]
                evidence = "PostgreSQL for analytics"
                observation = store.add_observation(
                    "s1",
                    "User uses PostgreSQL for analytics",
                    event_id=int(first["id"]),
                    type="project",
                    confidence=0.95,
                    evidence=evidence,
                    memory_kind="knowledge",
                )
                result = approve_observation(
                    store,
                    observation,
                    actor="tester",
                    source_event_id=int(second["id"]),
                )
                fact = store.get_fact(int(result["fact_id"]))
                self.assertEqual(int(fact["source_event_id"]), int(second["id"]))
                start = int(fact["source_span_start"])
                end = int(fact["source_span_end"])
                self.assertEqual(str(second["content"])[start:end], evidence)
                self.assertNotEqual(
                    str(first["content"])[start:end], evidence
                )
            finally:
                store.close()


class MemoryKindSearchTests(unittest.TestCase):
    def test_search_and_hybrid_filter_by_memory_kind(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-kind-search-") as tmp:
            store = MemoryStore(Path(tmp) / "memory.db")
            try:
                store.add_fact(
                    "Always answer in English for SQLite questions",
                    category="user_pref",
                )
                store.add_fact(
                    "User works with SQLite every day",
                    category="project",
                )
                for search in (store.search, store.search_hybrid):
                    with self.subTest(search=search.__name__):
                        instruction = search(
                            "answer English SQLite",
                            limit=10,
                            record_recall=False,
                            memory_kind="instruction",
                        )
                        self.assertEqual(len(instruction), 1)
                        self.assertEqual(
                            instruction[0]["memory_kind"], "instruction"
                        )
                        knowledge = search(
                            "answer English SQLite",
                            limit=10,
                            record_recall=False,
                            memory_kind="knowledge",
                        )
                        self.assertEqual(len(knowledge), 1)
                        self.assertEqual(
                            knowledge[0]["memory_kind"], "knowledge"
                        )
                        both = search(
                            "answer English SQLite",
                            limit=10,
                            record_recall=False,
                        )
                        self.assertEqual(len(both), 2)
            finally:
                store.close()

    def test_associative_neighbors_respect_memory_kind(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-kind-graph-") as tmp:
            store = MemoryStore(Path(tmp) / "memory.db")
            try:
                identity = store.add_fact(
                    "Alpha integration identity note",
                    category="general",
                    memory_kind="identity",
                )
                neighbor = store.add_fact(
                    "Beta integration neighbor note",
                    category="project",
                    memory_kind="knowledge",
                )
                store.add_link(
                    int(identity["id"]),
                    int(neighbor["id"]),
                    relation="related",
                    weight=0.9,
                    confidence=0.9,
                )
                rows = store.search_hybrid(
                    "Alpha integration identity note",
                    limit=5,
                    associative_enabled=True,
                    record_recall=False,
                    memory_kind="identity",
                )
                self.assertEqual(
                    [int(row["id"]) for row in rows], [int(identity["id"])]
                )
                self.assertTrue(
                    all(row["memory_kind"] == "identity" for row in rows)
                )
            finally:
                store.close()

    def test_provider_search_tool_filters_by_memory_kind(self) -> None:
        from test_prefetch import _load_provider_module

        module = _load_provider_module()
        with tempfile.TemporaryDirectory(prefix="lm-kind-tool-") as tmp:
            store = MemoryStore(Path(tmp) / "memory.db")
            try:
                provider = object.__new__(module.LocalMemoryProvider)
                provider._store = store
                provider._sessions = None
                provider._embedder = None
                provider._embedding_index = None
                provider._config = dict(module.DEFAULT_CONFIG)
                provider._config["session_prefetch_limit"] = 0
                provider._peer_id = "local-user"
                provider._workspace_id = "hermes"
                provider._scope_id = ""
                provider._active_scope = ""
                provider._scope_auto_resolved = True
                provider._turn_memory_written = False
                provider._session_id = "s1"
                provider._last_recall_count = 0
                provider._llm = None
                store.add_fact(
                    "Always answer in English about SQLite",
                    category="user_pref",
                )
                store.add_fact(
                    "User works with SQLite every day",
                    category="project",
                )
                payload = json.loads(
                    provider._tool_search(
                        {"query": "answer English SQLite", "memory_kind": "instruction"}
                    )
                )
                self.assertTrue(payload["ok"])
                self.assertEqual(payload["count"], 1)
                self.assertEqual(payload["results"][0]["memory_kind"], "instruction")
            finally:
                store.close()

    def test_add_and_update_tools_accept_memory_kind(self) -> None:
        from test_prefetch import _load_provider_module

        module = _load_provider_module()
        with tempfile.TemporaryDirectory(prefix="lm-kind-tools-") as tmp:
            store = MemoryStore(Path(tmp) / "memory.db")
            try:
                provider = object.__new__(module.LocalMemoryProvider)
                provider._store = store
                provider._sessions = None
                provider._embedder = None
                provider._embedding_index = None
                provider._config = dict(module.DEFAULT_CONFIG)
                provider._config["session_prefetch_limit"] = 0
                provider._peer_id = "local-user"
                provider._workspace_id = "hermes"
                provider._scope_id = ""
                provider._active_scope = ""
                provider._scope_auto_resolved = True
                provider._turn_memory_written = False
                provider._session_id = "s1"
                provider._last_recall_count = 0
                provider._llm = None
                added = json.loads(
                    provider._tool_add(
                        {
                            "text": "Currently migrating the schema to v24",
                            "category": "project",
                            "memory_kind": "context",
                        }
                    )
                )
                self.assertTrue(added["ok"])
                fact = store.get_fact(int(added["id"]))
                self.assertEqual(fact["memory_kind"], "context")
                updated = json.loads(
                    provider._tool_update(
                        {
                            "fact_id": int(added["id"]),
                            "text": "Currently migrating the schema to v24 and tools",
                        }
                    )
                )
                self.assertTrue(updated["ok"])
                new_fact = store.get_fact(int(updated["new_fact_id"]))
                self.assertEqual(new_fact["memory_kind"], "context")
            finally:
                store.close()

    def test_tool_schemas_expose_memory_kind_and_keep_seven_tools(self) -> None:
        from test_prefetch import _load_provider_module

        module = _load_provider_module()
        provider = object.__new__(module.LocalMemoryProvider)
        provider._config = dict(module.DEFAULT_CONFIG)
        schemas = provider.get_tool_schemas()
        names = [schema["name"] for schema in schemas]
        self.assertEqual(len(names), 7)
        by_name = {schema["name"]: schema for schema in schemas}
        for name in (
            "local_memory_add",
            "local_memory_update",
            "local_memory_search",
        ):
            properties = by_name[name]["parameters"]["properties"]
            self.assertIn("memory_kind", properties, name)
            self.assertEqual(properties["memory_kind"]["enum"], MEMORY_KIND_ENUM)


if __name__ == "__main__":
    unittest.main()
