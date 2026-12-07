"""TUI theme persistence, splash, and config-save regression tests."""

from __future__ import annotations

import asyncio
import json
import stat
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import core.config as config
from tui.cli import build_parser, resolve_runtime

try:
    from textual.widgets import Static

    from tui.app import MemoryTUIApp
    from tui.screens import HelpScreen, SplashScreen
    from tui.screens.splash import LOADING_FRAMES
    from tui.widgets import BrandBanner

    TEXTUAL_AVAILABLE = True
except ImportError:
    TEXTUAL_AVAILABLE = False


class TUIConfigTests(unittest.TestCase):
    def test_tui_config_defaults_and_coercion(self) -> None:
        coerced = config._coerce_config(
            {"tui_theme": "  gruvbox  ", "tui_splash": "false"}
        )
        self.assertEqual(coerced["tui_theme"], "gruvbox")
        self.assertFalse(coerced["tui_splash"])
        self.assertEqual(
            config._coerce_config({"tui_theme": "   "})["tui_theme"],
            "local-memory",
        )
        self.assertEqual(
            config.DEFAULT_CONFIG["tui_theme"], "local-memory"
        )
        self.assertTrue(config.DEFAULT_CONFIG["tui_splash"])

    def test_atomic_config_save_preserves_unrelated_keys_and_mode(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-tui-config-") as tmp:
            path = Path(tmp) / "local_memory.json"
            path.write_text(
                json.dumps({"prefetch_limit": 7, "workspace_id": "work"}),
                encoding="utf-8",
            )
            path.chmod(0o640)
            config.save_user_config_keys(path, {"tui_theme": "gruvbox"})
            data = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(data["prefetch_limit"], 7)
            self.assertEqual(data["workspace_id"], "work")
            self.assertEqual(data["tui_theme"], "gruvbox")
            self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o600)
            self.assertEqual(
                list(Path(tmp).glob(".local_memory.json.*.tmp")), []
            )
            fresh = Path(tmp) / "fresh.json"
            config.save_user_config_keys(fresh, {"tui_splash": False})
            self.assertEqual(stat.S_IMODE(fresh.stat().st_mode), 0o600)
            self.assertFalse(
                json.loads(fresh.read_text(encoding="utf-8"))["tui_splash"]
            )

    def test_corrupt_config_is_not_clobbered(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-tui-corrupt-") as tmp:
            path = Path(tmp) / "local_memory.json"
            path.write_text("{not json", encoding="utf-8")
            with self.assertRaises(ValueError):
                config.save_user_config_keys(path, {"tui_theme": "gruvbox"})
            self.assertEqual(path.read_text(encoding="utf-8"), "{not json")

    def test_runtime_exposes_config_path_and_tui_values(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-tui-runtime-") as tmp:
            home = Path(tmp)
            (home / "local_memory.json").write_text(
                json.dumps({"tui_theme": "gruvbox", "tui_splash": False}),
                encoding="utf-8",
            )
            parser = build_parser()
            args = parser.parse_args(["--home", str(home)])
            runtime = resolve_runtime(args)
            self.assertEqual(
                runtime["config_path"], home / "local_memory.json"
            )
            self.assertEqual(runtime["config"]["tui_theme"], "gruvbox")
            self.assertFalse(runtime["config"]["tui_splash"])


def _static_text(widget: Static) -> str:
    """Return Static text across Textual 0.86 and 8.x internals."""

    for attribute in ("renderable", "content"):
        value = getattr(widget, attribute, None)
        if value is not None:
            return str(value)
    return ""


@unittest.skipUnless(TEXTUAL_AVAILABLE, "textual is not installed")
class TUIThemeSplashTests(unittest.IsolatedAsyncioTestCase):
    def _app(self, db_path: Path, tmp: Path, **kwargs):
        return MemoryTUIApp(
            db_path,
            home=tmp,
            config_path=tmp / "local_memory.json",
            **kwargs,
        )

    def test_startup_theme_load_and_invalid_fallback(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-tui-theme-") as tmp:
            db = Path(tmp) / "memory.db"
            path = Path(tmp) / "local_memory.json"
            path.write_text(
                json.dumps({"tui_theme": "gruvbox"}), encoding="utf-8"
            )
            app = self._app(db, Path(tmp), theme="gruvbox")
            try:
                self.assertEqual(app.theme, "gruvbox")
                self.assertEqual(
                    json.loads(path.read_text(encoding="utf-8"))["tui_theme"],
                    "gruvbox",
                )
            finally:
                app.model.close()

            app = self._app(db, Path(tmp), theme="missing-theme")
            try:
                self.assertEqual(app.theme, "local-memory")
                self.assertEqual(
                    json.loads(path.read_text(encoding="utf-8"))["tui_theme"],
                    "gruvbox",
                )
                self.assertEqual(app._theme_fallback, "missing-theme")
            finally:
                app.model.close()

    def test_watch_theme_persists_and_initial_assignment_does_not(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-tui-save-theme-") as tmp:
            db = Path(tmp) / "memory.db"
            path = Path(tmp) / "local_memory.json"
            path.write_text(
                json.dumps({"tui_theme": "gruvbox", "workspace_id": "work"}),
                encoding="utf-8",
            )
            app = self._app(db, Path(tmp), theme="gruvbox")
            try:
                app.theme = "dracula"
                data = json.loads(path.read_text(encoding="utf-8"))
                self.assertEqual(data["tui_theme"], "dracula")
                self.assertEqual(data["workspace_id"], "work")
                app._on_theme_picked("tokyo-night")
                self.assertEqual(
                    json.loads(path.read_text(encoding="utf-8"))["tui_theme"],
                    "tokyo-night",
                )
            finally:
                app.model.close()

    def test_theme_save_failure_is_non_fatal(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-tui-save-fail-") as tmp:
            db = Path(tmp) / "memory.db"
            path = Path(tmp) / "local_memory.json"
            path.write_text("{not json", encoding="utf-8")
            app = self._app(db, Path(tmp), theme="local-memory")
            try:
                app.theme = "dracula"
                self.assertTrue(app._theme_save_error)
                self.assertEqual(path.read_text(encoding="utf-8"), "{not json")
            finally:
                app.model.close()

    async def test_theme_picker_preview_does_not_save_until_apply(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-tui-picker-") as tmp:
            db = Path(tmp) / "memory.db"
            path = Path(tmp) / "local_memory.json"
            path.write_text(
                json.dumps({"tui_theme": "local-memory"}), encoding="utf-8"
            )
            app = self._app(db, Path(tmp), theme="local-memory")
            async with app.run_test(size=(100, 32)) as pilot:
                app.action_change_theme()
                await pilot.pause()
                self.assertEqual(app.screen.__class__.__name__, "ThemePickerScreen")
                await pilot.press("down")
                await pilot.pause()
                previewed = app.theme
                self.assertNotEqual(previewed, "local-memory")
                self.assertEqual(
                    json.loads(path.read_text(encoding="utf-8"))["tui_theme"],
                    "local-memory",
                )
                await pilot.press("enter")
                await pilot.pause()
                self.assertEqual(
                    json.loads(path.read_text(encoding="utf-8"))["tui_theme"],
                    previewed,
                )
                await pilot.press("ctrl+c")

    async def test_splash_shows_and_skips(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-tui-splash-") as tmp:
            db = Path(tmp) / "memory.db"
            app = self._app(db, Path(tmp), theme="local-memory", show_splash=True)
            # Keep the splash mounted deterministically: the real 0.9 s
            # auto-dismiss can expire during slow CI startup before the first
            # assertion. test_splash_auto_dismisses covers the timer itself.
            with mock.patch.object(SplashScreen, "_auto_dismiss", lambda self: None):
                async with app.run_test(size=(100, 32)) as pilot:
                    await pilot.pause()
                    self.assertIsInstance(app.screen, SplashScreen)
                    await pilot.press("enter")
                    await pilot.pause()
                    self.assertNotIsInstance(app.screen, SplashScreen)
                    await pilot.press("ctrl+c")

    async def test_splash_content_animation_and_question_mark(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-tui-splash-content-") as tmp:
            db = Path(tmp) / "memory.db"
            app = self._app(
                db, Path(tmp), theme="local-memory", show_splash=True
            )
            # Keep the splash mounted deterministically: the real 0.9 s
            # auto-dismiss can expire during slow CI startup before assertions.
            # test_splash_auto_dismisses covers the timer itself.
            with mock.patch.object(SplashScreen, "_auto_dismiss", lambda self: None):
                async with app.run_test(size=(100, 32)) as pilot:
                    await pilot.pause()
                    splash = app.screen
                    self.assertIsInstance(splash, SplashScreen)
                    self.assertEqual(len(list(splash.query(BrandBanner))), 1)
                    lines = [
                        _static_text(widget)
                        for widget in splash.query(".banner-ascii")
                    ]
                    self.assertEqual(len(lines), 3)
                    self.assertIn(
                        "Local-first memory for AI agents · One SQLite file, zero cloud",
                        lines[-1],
                    )
                    loading = splash.query_one("#splash-loading", Static)
                    # The 250 ms animation may already have advanced during
                    # app startup on slower CI runners; any frame is valid.
                    self.assertIn(_static_text(loading), LOADING_FRAMES)
                    splash._tick()
                    await pilot.pause()
                    self.assertIn(_static_text(loading), LOADING_FRAMES)
                    splash._tick()
                    await pilot.pause()
                    self.assertIn(_static_text(loading), LOADING_FRAMES)
                    await pilot.press("?")
                    await pilot.pause()
                    self.assertNotIsInstance(app.screen, SplashScreen)
                    self.assertNotIsInstance(app.screen, HelpScreen)
                    await pilot.press("ctrl+c")

    async def test_splash_auto_dismisses(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-tui-splash-auto-") as tmp:
            db = Path(tmp) / "memory.db"
            app = self._app(db, Path(tmp), theme="gruvbox", show_splash=True)
            async with app.run_test(size=(100, 32)) as pilot:
                # A slow runner may already have reached the 0.9 s auto-dismiss
                # by the time run_test returns; either way the splash must not
                # block the workspace afterwards.
                await asyncio.sleep(1.2)
                await pilot.pause()
                self.assertNotIsInstance(app.screen, SplashScreen)
                await pilot.press("ctrl+c")

    async def test_splash_disabled_by_default(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-tui-no-splash-") as tmp:
            db = Path(tmp) / "memory.db"
            app = self._app(db, Path(tmp), theme="local-memory")
            async with app.run_test(size=(100, 32)) as pilot:
                await pilot.pause()
                self.assertNotIsInstance(app.screen, SplashScreen)
                await pilot.press("ctrl+c")


if __name__ == "__main__":
    unittest.main()
