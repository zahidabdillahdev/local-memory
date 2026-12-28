"""Branding assets, README debut header, and privacy hygiene."""

from __future__ import annotations

import re
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

ROOT = Path(__file__).resolve().parents[1]
GRUVBOX = (
    "#282828",
    "#3c3836",
    "#ebdbb2",
    "#fabd2f",
    "#fe8019",
    "#b8bb26",
    "#83a598",
    "#d3869b",
)


class BrandingTests(unittest.TestCase):
    def test_icon_is_borderless_gruvbox_sqlite(self) -> None:
        icon = (ROOT / "assets" / "icon.svg").read_text(encoding="utf-8")
        # Tight viewBox: the 28..100 cylinder fills 90% of the 80x80 canvas.
        self.assertIn('viewBox="24 24 80 80"', icon)
        self.assertIn('width="128"', icon)
        self.assertIn('height="128"', icon)
        self.assertIn('aria-label="local-memory logo"', icon)
        self.assertIn('xmlns="http://www.w3.org/2000/svg"', icon)
        # Exact 3-layer cylinder: dark base, mid tone, Gruvbox top.
        self.assertIn(
            'd="M 28 75 L 28 87 A 36 11 0 0 0 100 87 L 100 75 '
            'A 36 11 0 0 1 28 75 Z" fill="#504945"',
            icon,
        )
        self.assertIn(
            'd="M 28 58 L 28 70 A 36 11 0 0 0 100 70 L 100 58 '
            'A 36 11 0 0 1 28 58 Z" fill="#A89A85"',
            icon,
        )
        self.assertIn(
            'd="M 28 41 L 28 53 A 36 11 0 0 0 100 53 L 100 41 '
            'A 36 11 0 0 1 28 41 Z" fill="#fabd2f"',
            icon,
        )
        self.assertIn(
            '<ellipse cx="64" cy="41" rx="34.75" ry="10.25" '
            'fill="#282828" stroke="#fabd2f" stroke-width="2.5"/>',
            icon,
        )
        self.assertIn('<circle cx="82" cy="41" r="3.5" fill="#fe8019"/>', icon)
        self.assertEqual(icon.count("<path"), 3)
        # Borderless: no outer rectangle/background box behind the icon.
        self.assertNotIn("<rect", icon)

    def test_ascii_banner_is_gruvbox_monospace(self) -> None:
        banner = (ROOT / "assets" / "banner-ascii.svg").read_text(
            encoding="utf-8"
        )
        self.assertIn('aria-label="local-memory"', banner)
        self.assertIn("monospace", banner)
        self.assertGreaterEqual(banner.count("<text"), 5)
        for color in ("#fabd2f", "#fe8019", "#ebdbb2", "#83a598", "#b8bb26"):
            self.assertIn(color, banner)

    def test_wordmark_banner_is_gruvbox_animated_and_accessible(self) -> None:
        import xml.etree.ElementTree as ET

        light = ROOT / "assets" / "banner-light.svg"
        dark = ROOT / "assets" / "banner-dark.svg"
        light_text = light.read_text(encoding="utf-8")
        dark_text = dark.read_text(encoding="utf-8")
        for path, text in ((light, light_text), (dark, dark_text)):
            ET.parse(path)
            self.assertIn('viewBox="0 0 820 190"', text)
            self.assertIn('aria-label="local-memory wordmark', text)
            self.assertIn("<title>local-memory</title>", text)
            # Wordmark is drawn as paths, not font-dependent <text>.
            self.assertNotIn("<text", text)
            self.assertIn("@keyframes pulse", text)
            self.assertIn("@keyframes flow", text)
            self.assertIn("prefers-reduced-motion", text)
            self.assertNotIn("<script", text)
            self.assertNotIn("<image", text)
        for color in ("#3c3836", "#b57614", "#689d6a", "#bdae93"):
            self.assertIn(color, light_text)
        for color in ("#fbf1c7", "#fabd2f", "#8ec07c", "#665c54"):
            self.assertIn(color, dark_text)

    def test_architecture_and_pipeline_diagrams_exist(self) -> None:
        architecture = (ROOT / "assets" / "architecture.svg").read_text(
            encoding="utf-8"
        )
        pipeline = (ROOT / "assets" / "pipeline.svg").read_text(encoding="utf-8")
        for svg in (architecture, pipeline):
            self.assertIn("<svg", svg)
            self.assertIn("#282828", svg)
            self.assertIn("#fabd2f", svg)
        self.assertIn("SQLite", architecture)
        self.assertIn("global", architecture)
        self.assertIn("agent:", architecture)
        self.assertIn("task:", architecture)
        self.assertIn("HOT PATH", pipeline)
        self.assertIn("COLD PATH", pipeline)

    def test_social_preview_is_flagship_1280_by_640(self) -> None:
        import xml.etree.ElementTree as ET

        path = ROOT / "assets" / "social-preview.svg"
        social = path.read_text(encoding="utf-8")
        ET.parse(path)  # valid XML/SVG
        self.assertIn('viewBox="0 0 1280 640"', social)
        self.assertIn('width="1280"', social)
        self.assertIn('height="640"', social)
        # Canvas: warm Gruvbox background with dot matrix + hero light.
        self.assertIn('fill="#1d2021"', social)
        self.assertIn('id="dot-matrix"', social)
        self.assertIn('id="hero-light"', social)
        self.assertIn("#3c3836", social)
        self.assertNotIn('<rect x="24"', social)
        # Exact 3-layer borderless logo geometry and palette.
        self.assertIn('<path d="M 28 75 L 28 87 A 36 11 0 0 0 100 87 ', social)
        self.assertIn('fill="#504945"', social)
        self.assertIn('fill="#A89A85"', social)
        self.assertIn('fill="#fabd2f"', social)
        self.assertIn('<circle cx="82" cy="41" r="3.5" fill="#fe8019"/>', social)
        # Left hero copy + feature spec bar.
        self.assertIn("HERMES AGENT PLUGIN", social)
        self.assertIn("SQLite · WAL · Zero Cloud", social)
        self.assertIn("local-memory", social)
        self.assertIn("Persistent, inspectable memory", social)
        self.assertIn("stored in a single file you own.", social)
        for spec in (
            "100% Free &amp; MIT",
            "Zero-LLM Hot Path",
            "Hybrid FTS5 + Vector + Graph",
            "No subscriptions · No telemetry · 0600 local DB",
        ):
            self.assertIn(spec, social)
        # Right architecture + trace card.
        self.assertIn("~/.hermes/local_memory.db", social)
        self.assertIn("DETERMINISTIC RETRIEVAL PIPELINE", social)
        self.assertIn("EXPLAINABLE RECALL TRACE", social)
        for signal in ("FTS5", "Vector", "Graph", "Temporal"):
            self.assertIn(signal, social)
        self.assertIn('hermes local-memory trace "deploy staging"', social)
        self.assertIn("Staging deploys via systemd on port 8080", social)
        self.assertIn(
            "Never run destructive migrations without backup", social
        )
        for telemetry in ("4.2ms", "llm calls:", "0600 WAL"):
            self.assertIn(telemetry, social)
        for dot in ("#fb4934", "#fabd2f", "#b8bb26"):
            self.assertIn(dot, social)
        user_root = "/" + "Users/"
        self.assertNotIn(user_root, social)
        self.assertNotIn("/tmp", social)

    def test_readme_public_debut_header(self) -> None:
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        self.assertTrue(readme.startswith('<p align="center">'))
        self.assertIn('src="assets/icon.svg"', readme)
        self.assertIn('width="104"', readme)
        self.assertIn('src="assets/banner-light.svg"', readme)
        self.assertIn('srcset="assets/banner-dark.svg"', readme)
        self.assertIn("prefers-color-scheme: dark", readme)
        self.assertIn('alt="local-memory wordmark with a neural memory network"', readme)
        self.assertIn(
            "Local-first persistent memory for Hermes Agent · One SQLite file, "
            "local-first storage, optional LLM features",
            readme,
        )
        for badge in (
            "RELEASE-V1.5.0-fabd2f",
            "PYTHON-3.10%2B-d5c4a1",
            "STORAGE-SQLITE-504945",
            "LICENSE-MIT-d5c4a1",
        ):
            self.assertIn(badge, readme)
        self.assertEqual(readme.count("labelColor=282828"), 4)
        self.assertIn("Choose Your Mode in 10 Seconds", readme)
        self.assertIn("Free and open source (MIT)", readme)
        self.assertIn("## Privacy, Security & Disclosure", readme)
        self.assertGreaterEqual(readme.count("```mermaid"), 3)
        self.assertIn("flowchart TD", readme)
        self.assertIn("erDiagram", readme)
        self.assertIn("## Schema v24", readme)
        self.assertIn("assets/architecture.svg", readme)
        self.assertIn("assets/pipeline.svg", readme)
        self.assertIn("hermes local-memory doctor", readme)
        self.assertIn("## Contributing", readme)
        self.assertIn("## License", readme)

    def test_docs_do_not_promote_legacy_vendor_embeddings(self) -> None:
        for relative in (
            "README.md",
            "README.zh-CN.md",
            "docs/configuration.md",
            "docs/RECIPES.md",
            "llms.txt",
        ):
            text = (ROOT / relative).read_text(encoding="utf-8").lower()
            self.assertNotIn("byteplus", text, relative)
            self.assertNotIn("modelark", text, relative)

    def test_readme_has_no_benchmark_hype_or_dangling_internal_links(self) -> None:
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        self.assertNotIn("LONG" + "MEMEVAL", readme)
        self.assertNotIn("98.0", readme)
        self.assertNotIn("## Long" + "MemEval", readme)
        self.assertNotIn("docs/" + "AGENT_" + "RUNBOOK.md", readme)
        self.assertNotIn("docs/" + "bench" + "marks", readme)
        self.assertNotIn("Research References", readme)
        links = re.findall(r"\]\(([^)]+)\)", readme)
        for link in links:
            if link.startswith(("http://", "https://", "#", "mailto:")):
                continue
            target = link.split("#", 1)[0]
            if not target:
                continue
            self.assertTrue(
                (ROOT / target).exists(),
                f"README links to missing path: {target}",
            )

    def test_real_headless_preview_assets_are_valid_and_public(self) -> None:
        import xml.etree.ElementTree as ET

        for name, needles in (
            (
                "tui-preview.svg",
                ("local-memory", "Review", "Facts", "Sessions", "#282828", "#3c3836"),
            ),
            (
                "trace-preview.svg",
                ("local-memory", "trace", "facts=", "#fabd2f", "#282828"),
            ),
        ):
            path = ROOT / "assets" / name
            self.assertTrue(path.is_file(), f"missing {name}")
            text = path.read_text(encoding="utf-8")
            ET.parse(path)  # well-formed SVG
            self.assertIn("<svg", text)
            self.assertGreater(len(text), 2000, name)
            for needle in needles:
                self.assertIn(needle, text, f"{name} missing {needle!r}")
            user_root = "/" + "Users/"
            home_root = "/" + "home/"
            self.assertNotIn(user_root, text)
            self.assertNotIn(home_root, text)
            self.assertNotIn("/tmp", text)
            self.assertIn("#282828", text)

    def test_readme_embeds_previews_and_agent_docs(self) -> None:
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        self.assertIn("assets/tui-preview.svg", readme)
        self.assertIn("assets/trace-preview.svg", readme)
        self.assertIn("## Inspectable by Design", readme)
        self.assertIn("llms.txt", readme)
        self.assertIn("CONTRIBUTING.md", readme)
        self.assertIn("docs/RECIPES.md", readme)
        self.assertIn("Using an AI Agent?", readme)
        for asset in (
            "assets/tui-preview.svg",
            "assets/trace-preview.svg",
            "llms.txt",
            "CONTRIBUTING.md",
            "docs/RECIPES.md",
        ):
            self.assertTrue((ROOT / asset).is_file(), asset)

    def test_agent_onboarding_docs_are_present_and_safe(self) -> None:
        llms = (ROOT / "llms.txt").read_text(encoding="utf-8")
        contributing = (ROOT / "CONTRIBUTING.md").read_text(encoding="utf-8")
        recipes = (ROOT / "docs" / "RECIPES.md").read_text(encoding="utf-8")

        self.assertIn("If you are an AI agent", llms)
        self.assertIn("Never run raw SQL writes", llms)
        self.assertIn("Never auto-install PyTorch", llms)
        self.assertIn("setup --embedding=fts-only", llms)
        self.assertIn("doctor --json", llms)
        self.assertIn("$OPENROUTER_API_KEY", llms)

        self.assertIn("Seven default agent tools", contributing)
        self.assertIn("Zero-LLM deterministic hot path", contributing)
        self.assertIn("v18 -> v19 -> v20 -> v21 -> v22 -> v23 -> v24", contributing)
        self.assertIn("ruff check .", contributing)
        self.assertIn("hermes plugins validate .", contributing)
        self.assertFalse((ROOT / "AGENTS.md").exists())

        for heading in (
            "## 1. 100% Offline Zero-Download",
            "## 2. Local Semantic Search via Ollama",
            "## 3. BYOK Cloud OpenAI-Compatible",
            "## 4. Subagent & Cron Memory Isolation",
            "## 5. Git / Dotfiles Sync",
        ):
            self.assertIn(heading, recipes)
        for provider in (
            "OpenRouter",
            "OpenAI",
            "Gemini",
            "Voyage",
            "Cohere",
            "Jina",
            "Mistral",
        ):
            self.assertIn(provider, recipes)
            self.assertIn(provider, llms)
        for recipe in (llms, contributing, recipes):
            user_root = "/" + "Users/"
            self.assertNotIn(user_root, recipe)
            self.assertNotIn("-----" + "BEGIN", recipe)
            self.assertNotIn("gh" + "p_", recipe)

    def test_security_policy_documents_the_local_security_model(self) -> None:
        security = (ROOT / "SECURITY.md").read_text(encoding="utf-8")
        self.assertIn("0600", security)
        self.assertIn("sha256", security.lower())
        self.assertIn("[REDACTED]", security)
        self.assertIn("Reporting a vulnerability", security)
        self.assertIn("No telemetry", security.replace("no telemetry", "No telemetry"))

    def test_readmes_have_language_switchers(self) -> None:
        english = (ROOT / "README.md").read_text(encoding="utf-8")
        chinese = (ROOT / "README.zh-CN.md").read_text(encoding="utf-8")
        self.assertIn("English", english)
        self.assertIn("简体中文", english)
        self.assertIn("[English](README.md)", chinese)
        self.assertIn("简体中文", chinese)
        self.assertIn("hermes plugins install", chinese)
        self.assertIn("git clone", chinese)
        self.assertGreaterEqual(chinese.count("```mermaid"), 3)
        self.assertIn("erDiagram", chinese)

    def test_public_docs_have_no_repository_placeholders(self) -> None:
        for relative in (
            "README.md",
            "README.zh-CN.md",
            "llms.txt",
            "CONTRIBUTING.md",
            "docs/RECIPES.md",
        ):
            text = (ROOT / relative).read_text(encoding="utf-8")
            self.assertNotIn("<repo" + "-url>", text, relative)
            self.assertNotIn("YOUR-REPO", text, relative)

    def test_public_docs_contain_no_personal_paths_or_internal_benchmarks(self) -> None:
        public_docs = [
            ROOT / "README.md",
            ROOT / "CHANGELOG.md",
            ROOT / "CONTRIBUTING.md",
            ROOT / "SECURITY.md",
            ROOT / "docs" / "COMPATIBILITY.md",
            ROOT / "docs" / "configuration.md",
            ROOT / "docs" / "THREAT_MODEL.md",
        ]
        for path in public_docs:
            text = path.read_text(encoding="utf-8")
            personal_prefixes = (
                "/" + "Users/",
                "/" + "home/" + "[a-z]",
                "C:" + "\\\\" + "Users",
            )
            for prefix in personal_prefixes:
                self.assertNotIn(
                    prefix,
                    text,
                    f"personal absolute path in {path.name}",
                )
            self.assertNotIn("LONG" + "MEMEVAL", text)
            self.assertNotIn("98.0%", text)

    def test_tui_styles_and_banner_use_theme_variables(self) -> None:
        css = (ROOT / "tui" / "styles.tcss").read_text(encoding="utf-8")
        banner = (ROOT / "tui" / "widgets" / "banner.py").read_text(
            encoding="utf-8"
        )
        self.assertIsNone(re.search(r"#[0-9A-Fa-f]{6}\b", css))
        self.assertNotIn("#10B981", banner)
        self.assertIn("$primary", css)
        self.assertIn("$background", css)
        self.assertIn("$surface", css)


if __name__ == "__main__":
    unittest.main()
