"""Read-only query trace inspector modal."""

from __future__ import annotations

import json
from typing import Any, Callable

from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Vertical
from textual.screen import ModalScreen
from textual.widgets import Input, Static

FeedbackCallback = Callable[[int, str], Any]


class TraceScreen(ModalScreen[None]):
    BINDINGS = [
        Binding("escape", "close", "Close", priority=True),
        Binding("q", "close", "Close", priority=True),
        Binding("slash", "focus_query", "Edit query", show=False),
        Binding("/", "focus_query", "Edit query", show=False),
        Binding("h", "feedback_helpful", "Helpful"),
        Binding("H", "feedback_harmful", "Harmful", show=False),
        Binding("J", "feedback_unhelpful", "Unhelpful", show=False),
        Binding("S", "feedback_stale", "Stale", show=False),
    ]

    def __init__(
        self,
        query: str,
        trace: dict[str, Any],
        *,
        on_feedback: FeedbackCallback | None = None,
    ) -> None:
        super().__init__()
        self._query = query
        self._trace = trace
        self._on_feedback = on_feedback
        self._feedback_status = ""
        self._feedback_fact_id = self._first_fact_id()

    def compose(self) -> ComposeResult:
        with Vertical(id="trace-panel"):
            yield Input(value=self._query, id="trace-query")
            yield Static(self._trace_text(), id="trace-body")
            yield Static(
                "Enter a query · h helpful · H harmful · J unhelpful · "
                "S stale · Esc closes",
                id="trace-help",
            )

    def on_mount(self) -> None:
        # Keep the modal itself keyboard-focused so h/H/J/S always work;
        # "/" (or clicking) re-enables the query input for editing.
        query = self.query_one("#trace-query", Input)
        query.can_focus = False
        self.set_focus(None)

    def action_focus_query(self) -> None:
        query = self.query_one("#trace-query", Input)
        query.can_focus = True
        query.focus()

    def _first_fact_id(self) -> int:
        trace = self._trace or {}
        explicit = trace.get("fact_id")
        if explicit not in (None, ""):
            try:
                return int(explicit)
            except (TypeError, ValueError):
                pass
        fusion = trace.get("fusion") or {}
        for fact_id in fusion.get("selected_fact_ids") or []:
            try:
                return int(fact_id)
            except (TypeError, ValueError):
                continue
        for candidate in fusion.get("facts") or []:
            try:
                return int(candidate.get("fact_id") or 0)
            except (TypeError, ValueError):
                continue
        return 0

    def _submit_feedback(self, signal: str) -> None:
        fact_id = self._feedback_fact_id or self._first_fact_id()
        if not fact_id:
            self._feedback_status = "No fact in trace to label"
            self.query_one("#trace-help", Static).update(
                f"{self._feedback_status} · Esc closes"
            )
            return
        record = None
        if self._on_feedback is not None:
            try:
                record = self._on_feedback(int(fact_id), signal)
            except Exception as exc:
                self._feedback_status = f"Feedback failed: {exc}"
                self.query_one("#trace-help", Static).update(
                    f"{self._feedback_status} · Esc closes"
                )
                return
        self._feedback_fact_id = int(fact_id)
        prefix = "recorded" if record is not None else "selected"
        self._feedback_status = f"{prefix} {signal} for F#{int(fact_id)}"
        self.query_one("#trace-help", Static).update(
            f"{self._feedback_status} · h helpful · H harmful · J unhelpful "
            "· S stale · Esc closes"
        )

    def action_feedback_helpful(self) -> None:
        self._submit_feedback("helpful")

    def action_feedback_harmful(self) -> None:
        self._submit_feedback("harmful")

    def action_feedback_unhelpful(self) -> None:
        self._submit_feedback("unhelpful")

    def action_feedback_stale(self) -> None:
        self._submit_feedback("stale")

    def _trace_text(self) -> str:
        gates = self._trace.get("gates") or {}
        packing = self._trace.get("packing") or {}
        lines = [
            f"Query: {self._query or '-'}",
            f"Facts: {gates.get('fact_passed', 0)}/{gates.get('fact_candidate_count', 0)}",
            f"Sessions: {gates.get('session_passed', 0)}/{gates.get('session_candidate_count', 0)}",
            f"Packed: {packing.get('recalled', 0)} · chars={packing.get('block_chars', 0)}",
            f"Warming: {self._trace.get('warming') or '-'}",
        ]
        feedback = self._trace.get("feedback") or {}
        if feedback:
            bounds = feedback.get("modifier_bounds") or []
            totals = feedback.get("totals") or {}
            lines.extend(
                [
                    f"Feedback: modifier bounds {bounds} "
                    f"harmful_suppressed={feedback.get('harmful_suppressed')} "
                    f"signals={totals.get('total_signals', 0)}",
                    f"Target fact: F#{self._feedback_fact_id or '-'}",
                ]
            )
        if self._feedback_status:
            lines.append(f"Last: {self._feedback_status}")
        lines.append("")
        for candidate in (self._trace.get("fusion") or {}).get("facts", []):
            modifier = candidate.get("feedback_modifier")
            lines.append(
                f"F#{candidate.get('fact_id')}: {candidate.get('status')} "
                f"{candidate.get('reason') or ''} "
                f"score={candidate.get('match_score') or '-'}"
                + (
                    f" feedback={float(modifier):+.3f}"
                    if modifier not in (None, "")
                    else ""
                )
            )
        lines.append("")
        lines.append(json.dumps(self._trace, indent=2, ensure_ascii=False)[:4000])
        return "\n".join(lines)

    def on_input_submitted(self, event: Input.Submitted) -> None:
        self._query = str(event.value or "")
        self.query_one("#trace-query", Input).can_focus = False
        self.set_focus(None)
        try:
            self._trace = self.app.model.trace_snapshot(self._query)
        except Exception as exc:
            self._trace = {"error": str(exc)}
        self._feedback_fact_id = self._first_fact_id()
        self._feedback_status = ""
        self.query_one("#trace-body", Static).update(self._trace_text())

    def action_close(self) -> None:
        self.dismiss(None)
