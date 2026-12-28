"""Schema v24 profile sections: instructions, open questions, structured profile."""

from __future__ import annotations

import json
import sys
import tempfile
import threading
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from core.consolidation import Consolidator
from core.recall import (
    HEADER,
    INSTRUCTION_HEADING,
    OPEN_QUESTIONS_HEADING,
    _open_question_line,
    build_prefetch_block,
)
from core.scoping import ScopeContext
from core.store import MemoryStore

SCOPE_A = "git:alpha"


def _provider(module, store, **overrides):
    provider = object.__new__(module.LocalMemoryProvider)
    provider._store = store
    provider._sessions = None
    provider._embedder = None
    provider._embedding_index = None
    provider._config = dict(module.DEFAULT_CONFIG)
    provider._config.update(overrides)
    provider._peer_id = "local-user"
    provider._workspace_id = "hermes"
    provider._scope_id = SCOPE_A
    provider._active_scope = SCOPE_A
    provider._scope_context = ScopeContext(SCOPE_A, None, "git")
    provider._scope_auto_resolved = True
    provider._primary = True
    provider._turn_memory_written = False
    provider._session_id = "s"
    provider._last_recall_count = 0
    provider._embedding_failures = 0
    provider._embedding_circuit_open_until = 0.0
    provider._embedding_last_error = ""
    provider._embedding_lock = threading.Lock()
    provider._llm = None
    return provider


def _fact(fact_id: int, text: str, **extra):
    payload = {
        "id": fact_id,
        "text": text,
        "category": "project",
        "created_at": "2026-01-01T00:00:00+00:00",
        "importance": 0.6,
        "confidence": 0.7,
        "trust": 0.7,
        "trust_tier": "agent_extracted",
        "source": "agent",
        "memory_kind": "knowledge",
        "provenance_kind": "turn",
    }
    payload.update(extra)
    return payload


class BuildPrefetchBlockSectionTests(unittest.TestCase):
    def test_instructions_and_open_questions_are_rendered(self) -> None:
        facts = [_fact(1, "PostgreSQL migration uses alembic")]
        instructions = [
            _fact(2, "Always answer in English", memory_kind="instruction"),
            _fact(1, "PostgreSQL migration uses alembic"),
            _fact(3, "Never use em dashes", memory_kind="instruction"),
        ]
        questions = [
            {
                "id": 9,
                "text": "Project database is MySQL",
                "conflicts_with": 4,
                "conflict_reason": "cross-source conflict: document -> turn",
            }
        ]
        block, included = build_prefetch_block(
            facts,
            [],
            instructions=instructions,
            open_questions=questions,
            query="PostgreSQL migration",
        )
        self.assertTrue(block.startswith(HEADER))
        self.assertIn(INSTRUCTION_HEADING, block)
        self.assertIn("Always answer in English", block)
        self.assertIn("Never use em dashes", block)
        self.assertIn(OPEN_QUESTIONS_HEADING, block)
        self.assertIn("Project database is MySQL", block)
        self.assertIn("vs F#4", block)
        self.assertIn("cross-source conflict: document -> turn", block)
        self.assertLess(block.index(INSTRUCTION_HEADING), block.index("Facts:"))
        self.assertLess(block.index("Facts:"), block.index(OPEN_QUESTIONS_HEADING))
        self.assertEqual(block.count("PostgreSQL migration uses alembic"), 1)
        self.assertGreaterEqual(included, 2)

    def test_pinned_instructions_are_not_repeated(self) -> None:
        facts = [_fact(1, "PostgreSQL migration uses alembic")]
        instructions = [
            _fact(
                2,
                "Always answer in English",
                memory_kind="instruction",
                pinned=1,
            )
        ]
        block, _ = build_prefetch_block(
            facts, [], instructions=instructions, query="PostgreSQL migration"
        )
        self.assertNotIn(INSTRUCTION_HEADING, block)
        self.assertNotIn("Always answer in English", block)

    def test_instruction_limit_caps_lines(self) -> None:
        instructions = [
            _fact(index, f"Instruction {index}", memory_kind="instruction")
            for index in range(1, 6)
        ]
        block, _ = build_prefetch_block(
            [], [], instructions=instructions, instruction_limit=2
        )
        self.assertIn("Instruction 1", block)
        self.assertIn("Instruction 2", block)
        self.assertNotIn("Instruction 3", block)

    def test_open_question_limit_and_redaction(self) -> None:
        line = _open_question_line(
            {
                "text": "api_key=supersecret123 is configured",
                "conflicts_with": 7,
                "conflict_reason": "token=abcdef123456",
            }
        )
        self.assertIn("[REDACTED]", line)
        self.assertNotIn("supersecret123", line)
        self.assertNotIn("abcdef123456", line)
        questions = [
            {"id": index, "text": f"Question {index}", "conflicts_with": index}
            for index in range(1, 6)
        ]
        block, _ = build_prefetch_block(
            [],
            [],
            open_questions=questions,
            open_question_limit=3,
        )
        self.assertIn("Question 1", block)
        self.assertIn("Question 3", block)
        self.assertNotIn("Question 4", block)

    def test_open_questions_used_chars_uses_real_newlines(self) -> None:
        questions = [
            {"id": 1, "text": "Conflict question", "conflicts_with": 2}
        ]
        trace: dict = {}
        block, _ = build_prefetch_block(
            [], [], open_questions=questions, trace_out=trace
        )
        expected_line = "- Conflict question (vs F#2)"
        self.assertIn(expected_line, block.splitlines())
        self.assertEqual(
            trace["sections"]["open_questions"]["used_chars"],
            len(OPEN_QUESTIONS_HEADING) + len("\n" + expected_line),
        )

    def test_instructions_do_not_overshoot_budget(self) -> None:
        instructions = [
            _fact(index, f"Instruction {index} " + "x" * 200, memory_kind="instruction")
            for index in range(1, 6)
        ]
        block, _ = build_prefetch_block(
            [], [], instructions=instructions, budget=1000
        )
        self.assertLessEqual(len(block), 1000)
        self.assertTrue(block.startswith(HEADER))


class ProviderPrefetchSectionTests(unittest.TestCase):
    def test_prefetch_injects_instructions_and_open_questions(self) -> None:
        from test_prefetch import _load_provider_module

        module = _load_provider_module()
        with tempfile.TemporaryDirectory(prefix="lm-profile-prefetch-") as tmp:
            store = MemoryStore(Path(tmp) / "memory.db")
            try:
                instruction = store.add_fact(
                    "Always format answers with short bullet points",
                    category="user_pref",
                    scope_id=SCOPE_A,
                    importance=0.9,
                )
                target = store.add_fact(
                    "PostgreSQL migration uses alembic",
                    category="project",
                    scope_id=SCOPE_A,
                )
                store.add_observation(
                    "s1",
                    "Project database is MySQL",
                    type="project",
                    confidence=0.9,
                    workspace_id="hermes",
                    scope_id=SCOPE_A,
                    conflicts_with=int(target["id"]),
                    conflict_reason="cross-source conflict: document -> turn",
                )
                self.assertEqual(
                    store.get_fact(int(instruction["id"]))["memory_kind"],
                    "instruction",
                )
                provider = _provider(
                    module,
                    store,
                    prefetch_limit=5,
                    session_prefetch_limit=0,
                    representation_inject=False,
                )
                block = provider.prefetch("PostgreSQL migration alembic")
                self.assertTrue(block.startswith(HEADER))
                self.assertIn(INSTRUCTION_HEADING, block)
                self.assertIn(
                    "Always format answers with short bullet points", block
                )
                self.assertIn(OPEN_QUESTIONS_HEADING, block)
                self.assertIn("Project database is MySQL", block)
                self.assertIn(f"vs F#{int(target['id'])}", block)
            finally:
                store.close()

    def test_instruction_already_in_facts_is_not_duplicated(self) -> None:
        from test_prefetch import _load_provider_module

        module = _load_provider_module()
        with tempfile.TemporaryDirectory(prefix="lm-profile-dedupe-") as tmp:
            store = MemoryStore(Path(tmp) / "memory.db")
            try:
                text = "PostgreSQL migration instructions use alembic"
                store.add_fact(
                    text,
                    category="user_pref",
                    scope_id=SCOPE_A,
                    importance=0.9,
                )
                provider = _provider(
                    module,
                    store,
                    prefetch_limit=5,
                    session_prefetch_limit=0,
                    representation_inject=False,
                )
                block = provider.prefetch("PostgreSQL migration instructions alembic")
                self.assertEqual(block.count(text), 1)
            finally:
                store.close()


class ProfileSectionsTests(unittest.TestCase):
    def test_profile_tool_returns_sections(self) -> None:
        from test_prefetch import _load_provider_module

        module = _load_provider_module()
        with tempfile.TemporaryDirectory(prefix="lm-profile-sections-") as tmp:
            store = MemoryStore(Path(tmp) / "memory.db")
            try:
                store.add_fact(
                    "User lives in a small town",
                    category="general",
                    scope_id=SCOPE_A,
                    memory_kind="identity",
                    importance=1.0,
                )
                store.add_fact(
                    "Always answer in English",
                    category="user_pref",
                    scope_id=SCOPE_A,
                    importance=0.9,
                )
                store.add_fact(
                    "Pinned rule: never force push",
                    category="decision",
                    scope_id=SCOPE_A,
                    pinned=True,
                )
                store.add_fact(
                    "local-memory stores facts in SQLite",
                    category="project",
                    scope_id=SCOPE_A,
                )
                store.add_fact(
                    "Working on the schema v24 migration",
                    category="project",
                    scope_id=SCOPE_A,
                    memory_kind="context",
                    importance=0.5,
                )
                store.add_observation(
                    "s1",
                    "Project database is MySQL",
                    type="project",
                    confidence=0.9,
                    workspace_id="hermes",
                    scope_id=SCOPE_A,
                    conflicts_with=1,
                    conflict_reason="cross-source conflict: document -> turn",
                )
                provider = _provider(module, store)
                payload = json.loads(provider._tool_profile())
                self.assertTrue(payload["ok"])
                sections = payload["sections"]
                self.assertEqual(
                    set(sections),
                    {
                        "identity",
                        "knowledge",
                        "context",
                        "instruction",
                        "unknowns",
                    },
                )
                identity_texts = [item["text"] for item in sections["identity"]]
                self.assertIn("User lives in a small town", identity_texts)
                instruction_texts = [
                    item["text"] for item in sections["instruction"]
                ]
                self.assertIn("Always answer in English", instruction_texts)
                self.assertIn(
                    "Pinned rule: never force push", instruction_texts
                )
                context_texts = [item["text"] for item in sections["context"]]
                self.assertEqual(
                    context_texts, ["Working on the schema v24 migration"]
                )
                knowledge_texts = [item["text"] for item in sections["knowledge"]]
                self.assertIn("local-memory stores facts in SQLite", knowledge_texts)
                self.assertEqual(len(sections["unknowns"]), 1)
                unknown = sections["unknowns"][0]
                self.assertEqual(unknown["text"], "Project database is MySQL")
                self.assertEqual(unknown["conflicts_with"], 1)
                self.assertEqual(
                    unknown["reason"], "cross-source conflict: document -> turn"
                )
            finally:
                store.close()

    def test_representation_includes_open_questions(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-profile-repr-") as tmp:
            store = MemoryStore(Path(tmp) / "memory.db")
            try:
                target = store.add_fact(
                    "local-memory stores facts in SQLite",
                    category="project",
                    scope_id=SCOPE_A,
                )
                store.add_observation(
                    "s1",
                    "Project database is MySQL",
                    type="project",
                    confidence=0.9,
                    workspace_id="hermes",
                    scope_id=SCOPE_A,
                    conflicts_with=int(target["id"]),
                    conflict_reason="cross-source conflict: document -> turn",
                )
                config = dict(
                    {
                        "representation_llm_enabled": False,
                        "representation_char_limit": 1400,
                        "representation_max_facts": 8,
                    }
                )
                text = Consolidator(store, config=config).run(
                    peer_id="local-user",
                    workspace_id="hermes",
                    scope_id=SCOPE_A,
                )["representation"]
                self.assertIn("Open questions:", text)
                self.assertIn("Project database is MySQL", text)
                self.assertIn(f"vs F#{int(target['id'])}", text)
            finally:
                store.close()


if __name__ == "__main__":
    unittest.main()
