"""Confirmation modal for permanently purging one session."""

from __future__ import annotations

from typing import Any

from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical
from textual.screen import ModalScreen
from textual.widgets import Button, Checkbox, Static


class SessionPurgeScreen(ModalScreen[dict[str, Any] | None]):
    """Ask for explicit confirmation before deleting a session."""

    BINDINGS = [
        Binding("escape", "cancel", "Cancel", show=False, priority=True),
        Binding("enter", "confirm", "Purge session", show=False, priority=True),
    ]

    def __init__(
        self,
        *,
        session_id: str,
        title: str,
        counts: dict[str, Any],
    ) -> None:
        super().__init__()
        self._session_id = str(session_id)
        self._title = str(title or self._session_id)
        self._counts = dict(counts)

    def compose(self) -> ComposeResult:
        events = int(self._counts.get("events_deleted") or 0)
        summaries = int(self._counts.get("summaries_deleted") or 0)
        chunks = int(self._counts.get("turn_chunks_deleted") or 0)
        observations = int(self._counts.get("observations_deleted") or 0)
        learnings = int(self._counts.get("learnings_deleted") or 0)
        jobs = int(self._counts.get("jobs_deleted") or 0)
        linked_facts = int(self._counts.get("linked_facts") or 0)
        message = (
            f"Session: {self._session_id}\n"
            f"Title: {self._title}\n\n"
            f"Events: {events}\n"
            f"Summaries: {summaries}\n"
            f"Chunks: {chunks}\n"
            f"Observations: {observations}\n"
            f"Learnings: {learnings}\n"
            f"Jobs: {jobs}\n"
            f"Linked facts: {linked_facts}\n\n"
            "This permanently deletes the session archive. Facts are kept "
            "unless Include facts is enabled."
        )
        yield Vertical(
            Static(f"Purge session {self._session_id}", id="confirm-title"),
            Static(message, id="confirm-message", markup=False),
            Checkbox(
                "Include facts",
                value=False,
                id="purge-include-facts",
            ),
            Horizontal(
                Button("Cancel", id="cancel"),
                Button("Purge session", id="confirm", variant="error"),
                id="confirm-buttons",
            ),
            id="confirm-dialog",
        )

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "confirm":
            self.action_confirm()
        elif event.button.id == "cancel":
            self.dismiss(None)

    def action_confirm(self) -> None:
        include_facts = bool(
            self.query_one("#purge-include-facts", Checkbox).value
        )
        self.dismiss({"include_facts": include_facts})

    def action_cancel(self) -> None:
        self.dismiss(None)


__all__ = ["SessionPurgeScreen"]
