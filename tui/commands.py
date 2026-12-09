"""Command-palette provider for TUI navigation and actions."""

from __future__ import annotations

from typing import Any, Callable

from textual.command import DiscoveryHit, Hit, Hits, Provider


class MemoryCommandProvider(Provider):
    """Expose the TUI's main actions through ``Ctrl+P``."""

    @staticmethod
    def _action_name(callback: Callable[[], Any]) -> str:
        name = str(getattr(callback, "__name__", "") or "")
        return name[len("action_") :] if name.startswith("action_") else name

    def _allowed(self, callback: Callable[[], Any]) -> bool:
        checker = getattr(self.app, "palette_action_allowed", None)
        if not callable(checker):
            return True
        return bool(checker(self._action_name(callback)))

    def _commands(self) -> list[tuple[str, str, Callable[[], Any]]]:
        app = self.app
        commands: list[tuple[str, str, Callable[[], Any]]] = [
            (
                f"Go to {label}",
                f"Switch to the {label} tab",
                lambda tab=tab: app.action_show_tab(tab),
            )
            for tab, label in (
                ("review", "Review"),
                ("facts", "Facts"),
                ("sessions", "Sessions"),
                ("pending", "Pending"),
                ("health", "Health"),
                ("trash", "Trash"),
                ("context", "Context"),
            )
        ]
        commands.extend(
            [
                ("Search facts", "Focus the live search input", app.action_focus_search),
                ("Add fact", "Open the new-fact editor", app.action_add_fact),
                ("Edit fact", "Edit the selected fact", app.action_edit_fact),
                (
                    "Un-supersede fact",
                    "Restore the stale fact replaced by the selected fact",
                    app.action_unsupersede_fact,
                ),
                (
                    "Pin / unpin fact",
                    "Toggle a human-owned pinned rule",
                    app.action_toggle_pin,
                ),
                (
                    "Move to Trash",
                    "Move the selected fact or session to Trash",
                    app.action_delete_selected,
                ),
                ("Undo delete", "Restore the last trashed item", app.action_undo_selected),
                (
                    "Go to / from Trash",
                    "Jump to the Trash tab, or back to Facts",
                    app.action_toggle_trash,
                ),
                (
                    "Restore from Trash",
                    "Restore the selected Trash item",
                    app.action_restore_trash,
                ),
                (
                    "Delete Forever",
                    "Permanently delete the selected Trash item",
                    app.action_delete_forever,
                ),
                (
                    "Empty Trash",
                    "Permanently delete all trashed facts and sessions",
                    app.action_empty_trash,
                ),
                ("Approve observation", "Approve the selected pending observation", app.action_approve_pending),
                ("Reject observation", "Reject the selected pending observation", app.action_reject_pending),
                (
                    "Keep left fact",
                    "Resolve the selected conflict in favour of the left fact",
                    app.action_review_keep_left,
                ),
                (
                    "Keep right fact",
                    "Resolve the selected conflict in favour of the right fact",
                    app.action_review_keep_right,
                ),
                (
                    "Keep both facts",
                    "Mark both sides of the selected conflict as valid",
                    app.action_review_coexist,
                ),
                (
                    "Archive review item",
                    "Archive the selected stale or harmful fact",
                    app.action_review_archive,
                ),
                (
                    "Inspect session",
                    "Show the selected session in the detail pane",
                    app.action_inspect_session,
                ),
                (
                    "Purge session",
                    "Confirm and permanently delete the selected session",
                    app.action_purge_session,
                ),
                (
                    "Compact database",
                    "Reclaim space safely in Health",
                    app.action_compact_database,
                ),
                (
                    "Preview context",
                    "Preview the exact next-turn prefetch block",
                    app.action_preview_context,
                ),
                (
                    "Mark fact helpful",
                    "Record helpful retrieval feedback",
                    app.action_feedback_helpful,
                ),
                ("Run Doctor Check", "Refresh environment diagnostics in Health", app.action_doctor_check),
                ("Refresh", "Reload facts, sessions, and health", app.action_refresh),
                ("Keyboard help", "Show all key bindings", app.action_help),
            ]
        )
        return commands

    async def discover(self) -> Hits:
        for title, help_text, callback in self._commands():
            if not self._allowed(callback):
                continue
            yield DiscoveryHit(
                display=title,
                command=callback,
                text=title,
                help=help_text,
            )

    async def search(self, query: str) -> Hits:
        matcher = self.matcher(query)
        for title, help_text, callback in self._commands():
            if not self._allowed(callback):
                continue
            score = matcher.match(title)
            if score <= 0:
                continue
            yield Hit(
                score=score,
                match_display=matcher.highlight(title),
                command=callback,
                text=title,
                help=help_text,
            )