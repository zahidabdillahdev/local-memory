"""Test-only fake for Hermes's profile-aware secret scope.

The plugin must resolve embedding credentials through
``agent.secret_scope.get_secret`` and never through ``.env`` files or bare
``os.environ`` reads.  Standalone tests inject a deterministic scope with this
helper instead of mutating the process environment.
"""

from __future__ import annotations

from contextlib import contextmanager
from unittest import mock


@contextmanager
def fake_secret_scope(values: dict[str, str]):
    def get_secret(name: str, default: str = "") -> str:
        return values.get(name, default)

    with mock.patch(
        "core.embeddings._hermes_get_secret", side_effect=get_secret
    ):
        yield
