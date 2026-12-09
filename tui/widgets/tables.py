"""Data-table widgets used by the TUI tabs."""

from __future__ import annotations

from typing import Any

from textual.widgets import DataTable


def _clip(value: Any, width: int = 90) -> str:
    text = " ".join(str(value or "").split())
    return text if len(text) <= width else text[: width - 1].rstrip() + "…"


class FactTable(DataTable):
    def __init__(self, *, id: str = "facts-table") -> None:
        super().__init__(
            id=id,
            cursor_type="row",
            zebra_stripes=True,
            show_row_labels=False,
        )

    def on_mount(self) -> None:
        self.add_columns("ID", "PIN", "Category", "Scope", "Fact", "Imp.", "FB")

    @staticmethod
    def _feedback_marker(row: dict[str, Any]) -> str:
        summary = row.get("feedback") or {}
        if not summary:
            return ""
        markers: list[str] = []
        if int(summary.get("harmful", 0) or 0) > 0:
            markers.append("harm")
        if int(summary.get("stale", 0) or 0) > 0:
            markers.append("stale")
        if int(summary.get("helpful", 0) or 0) > 0:
            markers.append(f"+{summary['helpful']}")
        if int(summary.get("unhelpful", 0) or 0) > 0:
            markers.append(f"-{summary['unhelpful']}")
        return ",".join(markers)

    def show_facts(self, rows: list[dict[str, Any]]) -> None:
        self.clear()
        for row in rows:
            scope = str(row.get("scope_id") or "") or "Global"
            self.add_row(
                str(row.get("id", "")),
                "[PIN]" if bool(row.get("pinned")) else "",
                str(row.get("category", "general")),
                _clip(scope, 20),
                _clip(row.get("text", "")),
                f"{float(row.get('importance') or 0):.2f}",
                self._feedback_marker(row),
                key=str(row.get("id", "")),
            )


class SessionTable(DataTable):
    def __init__(self, *, id: str = "sessions-table") -> None:
        super().__init__(
            id=id,
            cursor_type="row",
            zebra_stripes=True,
            show_row_labels=False,
        )

    def on_mount(self) -> None:
        self.add_columns("Session", "Updated", "Messages")

    def show_sessions(self, rows: list[dict[str, Any]]) -> None:
        self.clear()
        for row in rows:
            title = row.get("title") or row.get("session_id") or "session"
            self.add_row(
                _clip(title, 56),
                str(row.get("updated_at", ""))[:19],
                str(row.get("message_count", "")),
                key=str(row.get("session_id", "")),
            )


class TrashTable(DataTable):
    def __init__(self, *, id: str = "trash-table") -> None:
        super().__init__(
            id=id,
            cursor_type="row",
            zebra_stripes=True,
            show_row_labels=False,
        )

    def on_mount(self) -> None:
        self.add_columns("Type", "ID", "Content / Title", "Scope", "Deleted At")

    def show_trash(self, rows: list[dict[str, Any]]) -> None:
        self.clear()
        for row in rows:
            scope = (
                f"{row.get('workspace_id', '')}/"
                f"{row.get('scope_id') or '-'}"
            )
            self.add_row(
                str(row.get("kind", "")),
                str(row.get("id", "")),
                _clip(row.get("content", ""), 56),
                scope,
                str(row.get("deleted_at", ""))[:16].replace("T", " "),
                key=f"{row.get('kind', '')}:{row.get('id', '')}",
            )


class ReviewTable(DataTable):
    def __init__(self, *, id: str = "review-table") -> None:
        super().__init__(
            id=id,
            cursor_type="row",
            zebra_stripes=True,
            show_row_labels=False,
        )

    def on_mount(self) -> None:
        self.add_column("Signal", width=15)
        self.add_column("Ref", width=8)
        self.add_column("Item", width=38)

    def show_review(self, rows: list[dict[str, Any]]) -> None:
        self.clear()
        for row in rows:
            signal = str(row.get("kind") or "")
            subkind = str(row.get("subkind") or "")
            if subkind and subkind != signal:
                short = "obs" if subkind == "observation" else subkind
                signal = f"{signal} {short}"
            ref = (
                f"#{row.get('fact_id')}"
                if row.get("fact_id") not in (None, "")
                else "-"
            )
            self.add_row(
                signal,
                ref,
                _clip(row.get("title", ""), 38),
                key=str(row.get("key") or ""),
            )


class PendingTable(DataTable):
    def __init__(self, *, id: str = "pending-table") -> None:
        super().__init__(
            id=id,
            cursor_type="row",
            zebra_stripes=True,
            show_row_labels=False,
        )

    def on_mount(self) -> None:
        self.add_columns(
            "Kind", "ID", "Type", "Conf.", "Conflict", "Quarantine", "Text"
        )

    def show_pending(self, rows: list[dict[str, Any]]) -> None:
        self.clear()
        for row in rows:
            conflict = row.get("conflicts_with")
            quarantine = str(row.get("quarantine_reason") or "")
            kind = str(row.get("_kind") or "observation")
            self.add_row(
                kind,
                str(row.get("id", "")),
                str(row.get("type", "general")),
                f"{float(row.get('confidence') or 0):.2f}",
                f"#{conflict}" if conflict not in (None, "") else "-",
                _clip(quarantine, 24),
                _clip(row.get("text", "")),
                key=f"{kind}:{row.get('id', '')}",
            )