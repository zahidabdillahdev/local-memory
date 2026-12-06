"""The local-memory signature Textual theme."""

from __future__ import annotations

from textual.theme import Theme

THEME_NAME = "local-memory"

LOCAL_MEMORY_THEME = Theme(
    name=THEME_NAME,
    primary="#10B981",
    secondary="#94A3B8",
    accent="#34D399",
    warning="#F59E0B",
    error="#EF4444",
    success="#10B981",
    foreground="#E2E8F0",
    background="#0B1220",
    surface="#0F172A",
    panel="#111C33",
    boost="#1E293B",
    dark=True,
    variables={
        "text": "#E2E8F0",
        "text-muted": "#94A3B8",
        "text-disabled": "#64748B",
        "border": "#334155",
        "border-blurred": "#1E293B",
        "block-cursor-background": "#10B981",
        "block-cursor-foreground": "#0F172A",
        "block-cursor-blurred-background": "#334155",
        "block-cursor-blurred-foreground": "#E2E8F0",
        "block-cursor-text-style": "bold",
        "block-hover-background": "#134E4A",
        "footer-key-foreground": "#0F172A",
        "footer-key-background": "#10B981",
        "footer-description-foreground": "#A7F3D0",
        "footer-description-background": "#0F172A",
        "input-cursor-background": "#10B981",
        "input-cursor-foreground": "#0F172A",
    },
)

__all__ = ["LOCAL_MEMORY_THEME", "THEME_NAME"]