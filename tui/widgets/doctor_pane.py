"""Doctor diagnostics panel for the Health tab."""

from __future__ import annotations

from typing import Any

from textual.containers import Vertical
from textual.widgets import Static


class DoctorPane(Vertical):
    """Theme-aware, read-only rendering of doctor checks."""

    def __init__(self, *, id: str | None = "doctor-panel") -> None:
        super().__init__(id=id)

    def show_loading(self) -> None:
        if not self.is_mounted:
            return
        self.remove_children()
        self.mount(
            Static(
                "Environment & Dependencies (Doctor)",
                classes="doctor-title",
                markup=False,
            ),
            Static("Running diagnostics…", classes="doctor-line", markup=False),
        )

    def show_report(self, report: Any) -> None:
        if not self.is_mounted:
            return
        self.remove_children()
        self.mount(
            Static(
                "Environment & Dependencies (Doctor)",
                classes="doctor-title",
                markup=False,
            )
        )
        for check in getattr(report, "checks", []):
            status = str(getattr(check, "status", "ok"))
            label = str(getattr(check, "name", ""))
            message = str(getattr(check, "message", ""))
            self.mount(
                Static(
                    f"[{status.upper()}] {label}: {message}",
                    classes=f"doctor-line doctor-{status}",
                    markup=False,
                )
            )
        if getattr(report, "repairable", False):
            self.mount(
                Static(
                    "Run in terminal: hermes local-memory doctor --fix",
                    classes="doctor-hint",
                    markup=False,
                )
            )

    def show_error(self, message: str) -> None:
        if not self.is_mounted:
            return
        self.remove_children()
        self.mount(
            Static(
                "Environment & Dependencies (Doctor)",
                classes="doctor-title",
                markup=False,
            ),
            Static(
                f"[FAIL] Doctor check failed: {message}",
                classes="doctor-line doctor-fail",
                markup=False,
            ),
        )


__all__ = ["DoctorPane"]