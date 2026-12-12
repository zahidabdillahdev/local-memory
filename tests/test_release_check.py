"""Release-notice tests for doctor and the unified status summary.

The real GitHub endpoint is never contacted: every test injects a fake
``_fetch_latest_release`` or uses the explicit opt-out. Cache files go to a
temporary directory.
"""

from __future__ import annotations

import io
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import core.doctor as doctor  # noqa: E402
import core.release_check as release_check  # noqa: E402
import core.render as render  # noqa: E402

UPDATE_COMMAND = "hermes plugins update local-memory"
EXPECTED_NOTICE = (
    "Update available: local-memory v1.3.0 is out (you're on v1.2.0) — "
    "includes proactive memory evolution and associative recall. Update via "
    f"Hermes Market/plugin manager or run {UPDATE_COMMAND}."
)


def _release(version: str = "1.3.0") -> dict[str, str]:
    return {
        "version": version,
        "tag": f"v{version}",
        "url": f"https://github.com/zahidabdillahdev/local-memory/releases/tag/v{version}",
    }


class ReleaseCheckTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tempdir = tempfile.TemporaryDirectory(prefix="lm-release-")
        self.cache_path = Path(self.tempdir.name) / "release-cache.json"

    def tearDown(self) -> None:
        self.tempdir.cleanup()

    def _env(self):
        return mock.patch.dict(
            os.environ,
            {
                "LOCAL_MEMORY_UPDATE_CHECK": "1",
                "LOCAL_MEMORY_UPDATE_CACHE": str(self.cache_path),
            },
            clear=False,
        )

    def test_newer_release_produces_exact_notice_and_command(self) -> None:
        with self._env(), mock.patch.object(
            release_check, "_fetch_latest_release", return_value=_release()
        ):
            info = release_check.check_for_update("1.2.0")
        self.assertIsNotNone(info)
        assert info is not None
        self.assertEqual(info.latest, "1.3.0")
        self.assertEqual(info.current, "1.2.0")
        self.assertEqual(info.notice(), EXPECTED_NOTICE)
        self.assertIn(UPDATE_COMMAND, info.notice())

    def test_up_to_date_is_clean(self) -> None:
        with self._env(), mock.patch.object(
            release_check, "_fetch_latest_release", return_value=_release("1.2.0")
        ):
            self.assertIsNone(release_check.check_for_update("1.2.0"))

    def test_offline_failure_is_silent(self) -> None:
        with self._env(), mock.patch.object(
            release_check, "_fetch_latest_release", side_effect=TimeoutError("offline")
        ):
            self.assertIsNone(release_check.check_for_update("1.2.0", timeout=0.01))

    def test_timeout_inside_fetch_is_silent(self) -> None:
        with self._env(), mock.patch(
            "urllib.request.urlopen", side_effect=TimeoutError("timed out")
        ):
            self.assertIsNone(release_check.check_for_update("1.2.0", timeout=0.01))

    def test_opt_out_skips_network(self) -> None:
        with mock.patch.dict(
            os.environ,
            {
                "LOCAL_MEMORY_UPDATE_CHECK": "0",
                "LOCAL_MEMORY_UPDATE_CACHE": str(self.cache_path),
            },
            clear=False,
        ), mock.patch.object(release_check, "_fetch_latest_release") as fetch:
            self.assertIsNone(release_check.check_for_update("1.2.0"))
        fetch.assert_not_called()

    def test_successful_check_is_cached(self) -> None:
        calls: list[int] = []

        def fake_fetch(timeout: float = 1.5) -> dict[str, str]:
            calls.append(1)
            return _release()

        with self._env(), mock.patch.object(
            release_check, "_fetch_latest_release", side_effect=fake_fetch
        ):
            first = release_check.check_for_update("1.2.0")
            second = release_check.check_for_update("1.2.0")
        self.assertIsNotNone(first)
        self.assertIsNotNone(second)
        self.assertEqual(len(calls), 1)


class ReleaseNoticeRenderTests(unittest.TestCase):
    def test_plain_doctor_renders_update_line(self) -> None:
        report = doctor.DoctorReport(checks=[])
        update = release_check.UpdateInfo(
            current="1.2.0",
            latest="1.3.0",
            tag="v1.3.0",
            url="https://example.invalid/v1.3.0",
        )
        output = io.StringIO()
        with mock.patch.object(render, "RICH_AVAILABLE", False):
            render.print_doctor(report, file=output, update=update)
        self.assertIn(EXPECTED_NOTICE, output.getvalue())

    def test_rich_doctor_renders_orange_banner(self) -> None:
        report = doctor.DoctorReport(checks=[])
        update = release_check.UpdateInfo(
            current="1.2.0",
            latest="1.3.0",
            tag="v1.3.0",
            url="https://example.invalid/v1.3.0",
        )
        output = io.StringIO()
        render._load_rich()
        with mock.patch.dict(os.environ, {"NO_COLOR": ""}, clear=False):
            console = render.Console(
                file=output,
                force_terminal=True,
                color_system="truecolor",
                width=120,
            )
            with mock.patch.object(
                render, "_console", lambda file=None, **kwargs: console
            ):
                render.print_doctor(report, file=output, update=update)
        rendered = output.getvalue()
        self.assertIn("Update available:", rendered)
        self.assertIn("255;140;0", rendered)  # #ff8c00 orange, truecolor
        self.assertEqual(render.UPDATE_ORANGE, "#ff8c00")

    def test_doctor_without_update_stays_clean(self) -> None:
        report = doctor.DoctorReport(checks=[])
        output = io.StringIO()
        with mock.patch.object(render, "RICH_AVAILABLE", False):
            render.print_doctor(report, file=output)
        self.assertNotIn("Update available:", output.getvalue())

    def test_status_uses_unified_summary(self) -> None:
        output = io.StringIO()
        with mock.patch.object(render, "RICH_AVAILABLE", False):
            render.print_status({}, file=output)
        self.assertIn(render.STATUS_SUMMARY, output.getvalue())
        self.assertIn("fast keyword search (FTS5)", output.getvalue())


if __name__ == "__main__":
    unittest.main()
