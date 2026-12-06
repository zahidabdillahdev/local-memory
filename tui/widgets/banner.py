"""Compact branded banner for the local-memory TUI.

Colors come from the active Textual theme so the banner follows the same
live theme preview as the rest of the interface.
"""

from __future__ import annotations

from textual.containers import Horizontal, Vertical
from textual.widgets import Static

ICON_LINES = ("╭───•╮", "╰────╯", "╰────╯")
ASCII_LINES = (
    "█░░ █▀█ █▀▀ ▄▀█ █░░   █▀▄▀█ █▀▀ █▀▄▀█ █▀█ █▀█ █▄█",
    "█▄▄ █▄█ █▄▄ █▀█ █▄▄   █░▀░█ ██▄ █░▀░█ █▄█ █▀▄ ░█░",
    "Local-first memory for AI agents · One SQLite file, zero cloud",
)
BANNER_TEXT = "\n".join(
    f"{icon}  {line}" for icon, line in zip(ICON_LINES, ASCII_LINES, strict=True)
)


class BrandBanner(Vertical):
    """Three-line logo, ASCII wordmark, and tagline."""

    def __init__(self) -> None:
        rows: list[Horizontal] = []
        for index, (icon, line) in enumerate(
            zip(ICON_LINES, ASCII_LINES, strict=True), start=1
        ):
            rows.append(
                Horizontal(
                    Static(icon, classes=f"banner-icon banner-tier-{index}"),
                    Static(line, classes=f"banner-ascii banner-line-{index}"),
                    classes="banner-row",
                )
            )
        super().__init__(*rows, id="brand-banner")


__all__ = ["ASCII_LINES", "BANNER_TEXT", "BrandBanner", "ICON_LINES"]