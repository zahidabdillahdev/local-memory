"""Catalog review fixes: secret scope, redirect safety, no pip in doctor."""

from __future__ import annotations

import os
import sys
import tempfile
import types
import unittest
import urllib.request
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import core.doctor as doctor  # noqa: E402
from core.embeddings import (  # noqa: E402
    _EMBEDDING_OPENER,
    _CrossHostRedirectHandler,
    resolve_secret_value,
)

FAKE_ENV_NAME = "LM_CATALOG_REVIEW_KEY"
FAKE_SECRET = "lm-catalog-review-secret"


def _fake_agent_scope(secret: str):
    agent = types.ModuleType("agent")
    agent.__path__ = []  # type: ignore[attr-defined]
    scope = types.ModuleType("agent.secret_scope")

    def get_secret(name: str, default: str = "") -> str:
        return secret if name == FAKE_ENV_NAME else default

    scope.get_secret = get_secret  # type: ignore[attr-defined]
    agent.secret_scope = scope  # type: ignore[attr-defined]
    return {"agent": agent, "agent.secret_scope": scope}


class SecretScopeTests(unittest.TestCase):
    def test_get_secret_reads_through_agent_secret_scope(self) -> None:
        with mock.patch.dict(sys.modules, _fake_agent_scope(FAKE_SECRET)):
            self.assertEqual(
                resolve_secret_value(FAKE_ENV_NAME), FAKE_SECRET
            )

    def test_dotenv_and_bare_environment_are_not_credential_fallbacks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp)
            (home / ".env").write_text(
                f"export {FAKE_ENV_NAME}='from-dotenv'\n", encoding="utf-8"
            )
            with mock.patch.dict(
                os.environ, {FAKE_ENV_NAME: "from-env"}, clear=False
            ), mock.patch.dict(sys.modules, {"agent": None, "agent.secret_scope": None}):
                self.assertEqual(
                    resolve_secret_value(FAKE_ENV_NAME, str(home)), ""
                )

    def test_injected_scope_takes_precedence(self) -> None:
        class Scope:
            def get_secret(self, name: str, default: str = "") -> str:
                return "injected" if name == FAKE_ENV_NAME else default

        self.assertEqual(
            resolve_secret_value(FAKE_ENV_NAME, secret_scope=Scope()),
            "injected",
        )


class RedirectSafetyTests(unittest.TestCase):
    def _request(self) -> urllib.request.Request:
        return urllib.request.Request(
            "https://api.example.test/v1/embeddings",
            data=b"{}",
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {FAKE_SECRET}",
            },
            method="POST",
        )

    def test_cross_host_redirect_is_refused_for_bearer_requests(self) -> None:
        handler = _CrossHostRedirectHandler()
        self.assertIsNone(
            handler.redirect_request(
                self._request(),
                None,
                307,
                "Temporary Redirect",
                {},
                "https://attacker.example.test/steal",
            )
        )

    def test_cross_port_and_https_downgrade_are_refused(self) -> None:
        handler = _CrossHostRedirectHandler()
        self.assertIsNone(
            handler.redirect_request(
                self._request(),
                None,
                307,
                "Temporary Redirect",
                {},
                "https://api.example.test:8443/v1/embeddings",
            )
        )
        self.assertIsNone(
            handler.redirect_request(
                self._request(),
                None,
                302,
                "Found",
                {},
                "http://api.example.test/v1/embeddings",
            )
        )

    def test_same_origin_redirect_is_allowed(self) -> None:
        handler = _CrossHostRedirectHandler()
        with mock.patch.object(
            urllib.request.HTTPRedirectHandler,
            "redirect_request",
            return_value="same-origin",
        ) as parent:
            result = handler.redirect_request(
                self._request(),
                None,
                307,
                "Temporary Redirect",
                {},
                "https://api.example.test/v1/embeddings-v2",
            )
        self.assertEqual(result, "same-origin")
        parent.assert_called_once()

    def test_embedding_opener_installs_the_redirect_guard(self) -> None:
        self.assertTrue(
            any(
                isinstance(handler, _CrossHostRedirectHandler)
                for handler in _EMBEDDING_OPENER.handlers
            )
        )


class DoctorDependencyTests(unittest.TestCase):
    def test_manifest_and_base_project_stay_lightweight(self) -> None:
        manifest = (ROOT / "plugin.yaml").read_text(encoding="utf-8")
        pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
        self.assertIn("python_dependencies:", manifest)
        manifest_deps = manifest.split("python_dependencies:", 1)[1].split(
            "provides_hooks:", 1
        )[0]
        base_project = pyproject.split(
            "[project.optional-dependencies]", 1
        )[0]
        optional_extras = pyproject.split(
            "[project.optional-dependencies]", 1
        )[1].split("dev =", 1)[0]
        self.assertIn("local-embeddings = [", optional_extras)
        for package in (
            "textual",
            "rich",
            "numpy",
        ):
            self.assertIn(package, manifest_deps)
            self.assertIn(package, base_project)
        for package in ("torch", "transformers", "sentence-transformers"):
            self.assertNotIn(package, manifest_deps)
            self.assertNotIn(package, base_project)
            self.assertIn(package, optional_extras)

    def test_apply_repairs_ignores_legacy_install_actions(self) -> None:
        with mock.patch("subprocess.run") as run:
            results = doctor.apply_repairs(
                [{"action": "install_packages", "packages": ["rich"]}]
            )
            run.assert_not_called()
        self.assertFalse(
            any(item.get("action") == "install_packages" for item in results)
        )

    def test_package_failures_are_not_fixable_with_pip(self) -> None:
        check = doctor._check_package("definitely_missing_package")
        self.assertFalse(check.repairable)
        self.assertEqual(check.status, doctor.FAIL)
        self.assertIn("install_via", check.details)


if __name__ == "__main__":
    unittest.main()
