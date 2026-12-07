"""LM-10/LM-11: docs disclose optional LLM features and event retention."""

from __future__ import annotations

import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class DocsDisclosureTests(unittest.TestCase):
    def test_readme_discloses_llm_features_and_retention(self) -> None:
        english = (ROOT / "README.md").read_text(encoding="utf-8")
        chinese = (ROOT / "README.zh-CN.md").read_text(encoding="utf-8")
        self.assertIn("optional llm features", english.lower())
        self.assertIn("可选 LLM 功能", chinese)
        for relative, text in (("README.md", english), ("README.zh-CN.md", chinese)):
            self.assertIn("session_summary_llm", text, relative)
            self.assertIn("llm_extraction", text, relative)
            self.assertIn("event_retention_days", text, relative)
            self.assertIn("max_events", text, relative)
            self.assertIn("50000", text, relative)

    def test_threat_model_discloses_llm_boundary_and_retention(self) -> None:
        text = (ROOT / "docs" / "THREAT_MODEL.md").read_text(encoding="utf-8")
        self.assertIn("session_summary_llm", text)
        self.assertIn("llm_extraction", text)
        self.assertIn("event_retention_days", text)
        self.assertIn("max_events", text)
        self.assertIn("optional trust boundary", text.lower())
        self.assertIn("unbounded", text.lower())


if __name__ == "__main__":
    unittest.main()
