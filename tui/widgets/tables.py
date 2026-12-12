"""Data-table widgets used by the TUI tabs."""

from __future__ import annotations

from typing import Any

from textual.widgets import DataTable


def _clip(value: Any, width: int = 90) -> str:
    text = " ".join(str(value or "").split())
    return text if len(text) <= width else text[: width - 1].rstrip() + "…"


class _SyncDataTable(DataTable):
    """DataTable that updates keyed rows instead of always rebuilding.

    Active-tab refreshes are frequent; rebuilding every cell is expensive once
    a table holds hundreds of rows. Rows are keyed by their stable domain id,
    and cells are diffed in place when the key order is unchanged.
    """

    _rendered_keys: list[str]
    _rendered_cells: list[tuple[Any, ...]]
    _column_keys: list[Any]

    def _sync_rows(self, entries: list[tuple[str, tuple[Any, ...]]]) -> None:
        keys = [key for key, _cells in entries]
        cells = [tuple(values) for _key, values in entries]
        if keys == self._rendered_keys:
            if cells == self._rendered_cells:
                return
            try:
                for row_index, (old, new) in enumerate(
                    zip(self._rendered_cells, cells, strict=False)
                ):
                    if old == new:
                        continue
                    for column_index, (old_value, new_value) in enumerate(
                        zip(old, new, strict=False)
                    ):
                        if old_value == new_value:
                            continue
                        self.update_cell(
                            keys[row_index],
                            self._column_keys[column_index],
                            new_value,
                        )
                self._rendered_cells = cells
                return
            except Exception:
                # A terminal resized/cleared state can invalidate coordinates;
                # fall through to the safe full rebuild.
                pass
        self.clear()
        self._rendered_keys = []
        self._rendered_cells = []
        for key, values in entries:
            self.add_row(*values, key=key)
            self._rendered_keys.append(key)
            self._rendered_cells.append(tuple(values))


class FactTable(_SyncDataTable):
    def __init__(self, *, id: str = "facts-table") -> None:
        super().__init__(
            id=id,
            cursor_type="row",
            zebra_stripes=True,
            show_row_labels=False,
        )
        self._rendered_keys = []
        self._rendered_cells = []

    def on_mount(self) -> None:
        self._column_keys = list(
            self.add_columns("ID", "PIN", "Category", "Scope", "Fact", "Imp.", "FB")
        )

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
        entries: list[tuple[str, tuple[Any, ...]]] = []
        for row in rows:
            scope = str(row.get("scope_id") or "") or "Global"
            entries.append(
                (
                    str(row.get("id", "")),
                    (
                        str(row.get("id", "")),
                        "[PIN]" if bool(row.get("pinned")) else "",
                        str(row.get("category", "general")),
                        _clip(scope, 20),
                        _clip(row.get("text", "")),
                        f"{float(row.get('importance') or 0):.2f}",
                        self._feedback_marker(row),
                    ),
                )
            )
        self._sync_rows(entries)


class SessionTable(_SyncDataTable):
    def __init__(self, *, id: str = "sessions-table") -> None:
        super().__init__(
            id=id,
            cursor_type="row",
            zebra_stripes=True,
            show_row_labels=False,
        )
        self._rendered_keys = []
        self._rendered_cells = []

    def on_mount(self) -> None:
        self._column_keys = list(self.add_columns("Session", "Updated", "Messages"))

    def show_sessions(self, rows: list[dict[str, Any]]) -> None:
        entries: list[tuple[str, tuple[Any, ...]]] = []
        for row in rows:
            title = row.get("title") or row.get("session_id") or "session"
            entries.append(
                (
                    str(row.get("session_id", "")),
                    (
                        _clip(title, 56),
                        str(row.get("updated_at", ""))[:19],
                        str(row.get("message_count", "")),
                    ),
                )
            )
        self._sync_rows(entries)


class TrashTable(_SyncDataTable):
    def __init__(self, *, id: str = "trash-table") -> None:
        super().__init__(
            id=id,
            cursor_type="row",
            zebra_stripes=True,
            show_row_labels=False,
        )
        self._rendered_keys = []
        self._rendered_cells = []

    def on_mount(self) -> None:
        self._column_keys = list(
            self.add_columns("Type", "ID", "Content / Title", "Scope", "Deleted At")
        )

    def show_trash(self, rows: list[dict[str, Any]]) -> None:
        entries: list[tuple[str, tuple[Any, ...]]] = []
        for row in rows:
            scope = (
                f"{row.get('workspace_id', '')}/"
                f"{row.get('scope_id') or '-'}"
            )
            entries.append(
                (
                    f"{row.get('kind', '')}:{row.get('id', '')}",
                    (
                        str(row.get("kind", "")),
                        str(row.get("id", "")),
                        _clip(row.get("content", ""), 56),
                        scope,
                        str(row.get("deleted_at", ""))[:16].replace("T", " "),
                    ),
                )
            )
        self._sync_rows(entries)


class ReviewTable(_SyncDataTable):
    def __init__(self, *, id: str = "review-table") -> None:
        super().__init__(
            id=id,
            cursor_type="row",
            zebra_stripes=True,
            show_row_labels=False,
        )
        self._rendered_keys = []
        self._rendered_cells = []

    def on_mount(self) -> None:
        self._column_keys = [
            self.add_column("Signal", width=15),
            self.add_column("Ref", width=8),
            self.add_column("Item", width=38),
        ]

    def show_review(self, rows: list[dict[str, Any]]) -> None:
        entries: list[tuple[str, tuple[Any, ...]]] = []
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
            entries.append(
                (
                    str(row.get("key") or ""),
                    (signal, ref, _clip(row.get("title", ""), 38)),
                )
            )
        self._sync_rows(entries)


class PendingTable(_SyncDataTable):
    def __init__(self, *, id: str = "pending-table") -> None:
        super().__init__(
            id=id,
            cursor_type="row",
            zebra_stripes=True,
            show_row_labels=False,
        )
        self._rendered_keys = []
        self._rendered_cells = []

    def on_mount(self) -> None:
        self._column_keys = list(
            self.add_columns(
                "Kind", "ID", "Type", "Conf.", "Conflict", "Quarantine", "Text"
            )
        )

    def show_pending(self, rows: list[dict[str, Any]]) -> None:
        entries: list[tuple[str, tuple[Any, ...]]] = []
        for row in rows:
            conflict = row.get("conflicts_with")
            quarantine = str(row.get("quarantine_reason") or "")
            kind = str(row.get("_kind") or "observation")
            entries.append(
                (
                    f"{kind}:{row.get('id', '')}",
                    (
                        kind,
                        str(row.get("id", "")),
                        str(row.get("type", "general")),
                        f"{float(row.get('confidence') or 0):.2f}",
                        f"#{conflict}" if conflict not in (None, "") else "-",
                        _clip(quarantine, 24),
                        _clip(row.get("text", "")),
                    ),
                )
            )
        self._sync_rows(entries)
