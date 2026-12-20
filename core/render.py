"""Human-readable CLI output for local-memory.

Rich is used when available.  A small plain-text fallback keeps the Hermes
plugin usable in environments where its optional UI dependencies have not been
installed yet; ``--json`` never depends on Rich.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from typing import Any, Iterable, Sequence, TextIO

STATUS_SUMMARY = (
    "Local memory is active on SQLite — fast keyword search (FTS5), optional "
    "semantic/vector recall, and session context."
)
UPDATE_ORANGE = "#ff8c00"

RICH_AVAILABLE = importlib.util.find_spec("rich") is not None
box: Any = None
Console: Any = None
Panel: Any = None
Table: Any = None
Text: Any = None


def _load_rich() -> bool:
    """Import Rich on first use so plugin/CLI startup stays lightweight."""

    global RICH_AVAILABLE, box, Console, Panel, Table, Text
    if not RICH_AVAILABLE:
        return False
    if Console is not None:
        return True
    try:
        from rich import box as _box
        from rich.console import Console as _Console
        from rich.panel import Panel as _Panel
        from rich.table import Table as _Table
        from rich.text import Text as _Text
    except ImportError:  # pragma: no cover - partially installed Rich
        RICH_AVAILABLE = False
        return False
    box, Console, Panel, Table, Text = _box, _Console, _Panel, _Table, _Text
    return True


def _console(file: TextIO | None = None, *, soft_wrap: bool = True) -> Any:
    _load_rich()
    return Console(file=file, highlight=False, soft_wrap=soft_wrap)


def _clip(value: Any, limit: int = 120) -> str:
    text = " ".join(str(value or "").split())
    if len(text) <= limit:
        return text
    return text[: max(0, limit - 1)].rstrip() + "…"


def _bytes(value: Any) -> str:
    size = float(value or 0)
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024 or unit == "GB":
            return f"{size:.0f} {unit}" if unit == "B" else f"{size:.1f} {unit}"
        size /= 1024
    return f"{size:.1f} GB"


def _score(row: dict[str, Any]) -> str:
    if row.get("match_score") is not None:
        return f"{float(row.get('match_score') or 0):.3f}"
    if row.get("rank") is not None:
        return f"{float(row.get('rank') or 0):.3f}"
    return "-"


def _outcome_badge(row: dict[str, Any]) -> str:
    status = str(row.get("outcome_status") or "").strip()
    return f"[outcome:{status}] " if status else ""


def _plain(lines: Iterable[str], file: TextIO | None = None) -> None:
    stream = file or sys.stdout
    for line in lines:
        print(line, file=stream)


def print_json(payload: Any, file: TextIO | None = None) -> None:
    print(
        json.dumps(payload, indent=2, ensure_ascii=False),
        file=file or sys.stdout,
    )


def print_status(
    stats: dict[str, Any],
    *,
    verbose: bool = False,
    file: TextIO | None = None,
) -> None:
    _load_rich()
    facts = f"{stats.get('facts_active', 0)} active / {stats.get('facts_total', 0)} total"
    sessions = (
        f"{stats.get('sessions_with_events', 0)} with events / "
        f"{stats.get('session_summaries', 0)} summaries"
    )
    if not RICH_AVAILABLE:
        lines = [
            "local-memory status",
            STATUS_SUMMARY,
            f"  facts:         {facts}",
            f"  sessions:      {sessions}",
            f"  events:        {stats.get('events', 0)}",
            f"  pending:       {stats.get('observations_candidate', 0)}",
            f"  jobs queued:   {stats.get('jobs_queued', 0)}",
            f"  embeddings:    {stats.get('embeddings', 0)}",
            f"  database:      {_bytes(stats.get('db_bytes'))}",
        ]
        if verbose:
            lines.extend(
                [
                    f"  db_path:       {stats.get('db_path', '')}",
                    f"  categories:    {stats.get('categories', [])}",
                    f"  consolidation: {stats.get('latest_consolidation') or '-'}",
                    f"  oldest fact:   {stats.get('oldest_active') or '-'}",
                    f"  newest fact:   {stats.get('newest_active') or '-'}",
                ]
            )
        _plain(lines, file)
        return

    summary = Table.grid(padding=(0, 2))
    summary.add_column(style="bold cyan", no_wrap=True)
    summary.add_column()
    summary.add_row("Facts", facts)
    summary.add_row("Sessions", sessions)
    summary.add_row("Events", str(stats.get("events", 0)))
    summary.add_row("Pending", str(stats.get("observations_candidate", 0)))
    summary.add_row("Jobs queued", str(stats.get("jobs_queued", 0)))
    summary.add_row("Embeddings", str(stats.get("embeddings", 0)))
    summary.add_row("Database", _bytes(stats.get("db_bytes")))
    console = _console(file)
    console.print(Text(STATUS_SUMMARY, style="cyan"))
    console.print(
        Panel(summary, title="local-memory status", border_style="cyan", expand=False)
    )
    if verbose:
        details = Table(title="Diagnostics", box=box.SIMPLE, expand=True)
        details.add_column("Field", style="bold")
        details.add_column("Value", overflow="fold")
        for key in (
            "db_path",
            "schema_version",
            "categories",
            "latest_consolidation",
            "oldest_active",
            "newest_active",
            "facts_retired",
            "facts_dynamic",
            "facts_builtin_mirrors",
            "representations",
            "recall_metrics",
        ):
            if key in stats:
                details.add_row(key, str(stats.get(key)))
        console.print(details)


def health_state(stats: dict[str, Any]) -> str:
    """Return the health label used by both rendering and CLI exit codes."""

    quick = str(stats.get("quick_check") or "unknown")
    jobs = stats.get("job_health") or {}
    backup = stats.get("backup") or {}
    stale = int(jobs.get("stale_running", 0) or 0)
    backup_status = str(backup.get("checksum_status") or "")
    backup_ok = not backup.get("count") or backup_status in {"", "ok"}
    return "OK" if quick == "ok" and stale == 0 and backup_ok else "ATTENTION"


def print_health(
    stats: dict[str, Any],
    *,
    verbose: bool = False,
    file: TextIO | None = None,
) -> None:
    _load_rich()
    quick = str(stats.get("quick_check") or "unknown")
    jobs = stats.get("job_health") or {}
    backup = stats.get("backup") or {}
    stale = int(jobs.get("stale_running", 0) or 0)
    backup_status = str(backup.get("checksum_status") or "")
    healthy = health_state(stats) == "OK"
    state = "OK" if healthy else "ATTENTION"

    if not RICH_AVAILABLE:
        lines = [
            f"local-memory health: {state}",
            f"  quick_check:  {quick}",
            f"  schema:       {stats.get('schema_version', '?')}",
            f"  jobs:         {jobs.get('queued', 0)} queued, "
            f"{jobs.get('running', 0)} running, {stale} stale",
            f"  backups:      {backup.get('count', 0)} "
            f"(checksum {backup_status or 'unknown'})",
            f"  embeddings:   {(stats.get('embedding') or {}).get('provider', 'none')}",
        ]
        if verbose:
            lines.extend(
                [
                    f"  db path:      {stats.get('db_path', '')}",
                    f"  backup path:  {backup.get('latest') or '-'}",
                    f"  recall:       {stats.get('recall_metrics') or {}}",
                ]
            )
        _plain(lines, file)
        return

    summary = Table.grid(padding=(0, 2))
    summary.add_column(style="bold", no_wrap=True)
    summary.add_column()
    summary.add_row("Status", state)
    summary.add_row("quick_check", quick)
    summary.add_row("Schema", str(stats.get("schema_version", "?")))
    summary.add_row(
        "Jobs",
        f"{jobs.get('queued', 0)} queued, {jobs.get('running', 0)} running, "
        f"{stale} stale",
    )
    summary.add_row(
        "Backups",
        f"{backup.get('count', 0)} (checksum {backup_status or 'unknown'})",
    )
    summary.add_row(
        "Embeddings", str((stats.get("embedding") or {}).get("provider", "none"))
    )
    console = _console(file)
    console.print(
        Panel(
            summary,
            title="local-memory health",
            border_style="green" if healthy else "yellow",
            expand=False,
        )
    )
    if verbose:
        details = Table(title="Health details", box=box.SIMPLE, expand=True)
        details.add_column("Field", style="bold")
        details.add_column("Value", overflow="fold")
        for key in (
            "db_path",
            "db_bytes",
            "facts_active",
            "events",
            "observations_candidate",
            "session_summaries",
            "backup",
            "embedding",
            "recall_metrics",
        ):
            if key in stats:
                details.add_row(key, str(stats.get(key)))
        console.print(details)


def print_facts(
    rows: Sequence[dict[str, Any]],
    *,
    verbose: bool = False,
    file: TextIO | None = None,
) -> None:
    _load_rich()
    if not rows:
        _plain(["No active local-memory facts."], file)
        return
    if not RICH_AVAILABLE:
        lines = [f"Active facts ({len(rows)})"]
        for row in rows:
            badge = "[PIN] " if row.get("pinned") else ""
            outcome = _outcome_badge(row)
            lines.append(
                f"  [{row.get('id')}] {badge}{outcome}"
                f"{row.get('category', 'general')}: {row.get('text', '')}"
            )
            if verbose:
                lines.append(
                    f"      trust_tier={row.get('trust_tier', 'agent_extracted')} "
                    f"pinned={bool(row.get('pinned'))} "
                    f"importance={row.get('importance')} "
                    f"trust={row.get('trust')} source={row.get('source')} "
                    f"workspace={row.get('workspace_id')} "
                    f"scope={row.get('scope_id') or 'Global'} "
                    f"valid_from={row.get('valid_from')} "
                    f"recorded_at={row.get('recorded_at')} "
                    f"created={row.get('created_at')}"
                )
        _plain(lines, file)
        return

    table = Table(
        title=f"Active facts ({len(rows)})",
        box=box.SIMPLE_HEAVY,
        expand=True,
    )
    table.add_column("ID", justify="right", style="cyan", no_wrap=True)
    table.add_column("PIN", no_wrap=True)
    table.add_column("Category", style="magenta", no_wrap=True)
    table.add_column("Scope", style="green", no_wrap=True)
    table.add_column("Fact", overflow="fold", ratio=1)
    table.add_column("Importance", justify="right", no_wrap=True)
    for row in rows:
        table.add_row(
            str(row.get("id", "")),
            "[PIN]" if row.get("pinned") else "",
            str(row.get("category", "general")),
            str(row.get("scope_id") or "Global"),
            Text(_temporal_badge(row) + _outcome_badge(row) + str(row.get("text", ""))),
            f"{float(row.get('importance') or 0):.2f}",
        )
    console = _console(file)
    console.print(table)
    if verbose:
        details = Table(title="Fact metadata", box=box.SIMPLE, expand=True)
        details.add_column("ID", style="cyan", no_wrap=True)
        details.add_column("Trust", justify="right")
        details.add_column("Tier", overflow="fold")
        details.add_column("Source", overflow="fold")
        details.add_column("Workspace", overflow="fold")
        details.add_column("Temporal", overflow="fold")
        for row in rows:
            details.add_row(
                str(row.get("id", "")),
                f"{float(row.get('trust') or 0):.2f}",
                str(row.get("trust_tier", "agent_extracted")),
                str(row.get("source", "")),
                f"{row.get('workspace_id', '')}/{row.get('scope_id') or '-'}",
                f"{row.get('valid_from', '')} -> {row.get('valid_to') or 'open'} "
                f"recorded={row.get('recorded_at', '')}",
            )
        console.print(details)


def _temporal_badge(row: dict[str, Any]) -> str:
    retired = str(row.get("valid_to") or "")[:10]
    if retired:
        return f"[superseded; valid_to {retired}] "
    status = str(row.get("conflict_status") or "").strip().lower()
    if status in {"conflicting", "conflict"}:
        return "[conflicting] "
    if status in {"current", "accepted"}:
        return "[current] "
    return ""


def print_search(
    query: str,
    mode: str,
    rows: Sequence[dict[str, Any]],
    *,
    verbose: bool = False,
    file: TextIO | None = None,
) -> None:
    _load_rich()
    title = f'Search: "{query}" ({mode}, {len(rows)} result(s))'
    if not rows:
        _plain([title, "No matching local-memory facts."], file)
        return
    if not RICH_AVAILABLE:
        lines = [title]
        for row in rows:
            lines.append(
                f"  [{row.get('id')}] {_temporal_badge(row)}{_outcome_badge(row)}"
                f"{row.get('category', 'general')} "
                f"score={_score(row)}: {row.get('text', '')}"
            )
            for link in row.get("related") or []:
                arrow = (
                    "->"
                    if str(link.get("direction") or "") == "outgoing"
                    else "<-"
                )
                lines.append(
                    f"      {arrow} [{link.get('id')}] "
                    f"{link.get('relation')}: {link.get('text', '')}"
                )
            if verbose:
                lines.append(
                    f"      source={row.get('source')} "
                    f"workspace={row.get('workspace_id')} "
                    f"scope={row.get('scope_id') or 'Global'} "
                    f"created={row.get('created_at')}"
                )
            if row.get("signals") or row.get("evidence"):
                lines.append(
                    "      diagnostics="
                    + json.dumps(
                        {
                            "signals": row.get("signals"),
                            "evidence": row.get("evidence"),
                        },
                        ensure_ascii=False,
                        sort_keys=True,
                    )
                )
        _plain(lines, file)
        return

    table = Table(title=title, box=box.SIMPLE_HEAVY, expand=True)
    table.add_column("ID", justify="right", style="cyan", no_wrap=True)
    table.add_column("Category", style="magenta", no_wrap=True)
    table.add_column("Scope", style="green", no_wrap=True)
    table.add_column("Fact", overflow="fold", ratio=1)
    table.add_column("Score", justify="right", no_wrap=True)
    for row in rows:
        fact_text = (
            _temporal_badge(row)
            + _outcome_badge(row)
            + str(row.get("text", ""))
        )
        for link in row.get("related") or []:
            arrow = (
                "↳"
                if str(link.get("direction") or "") == "outgoing"
                else "↰"
            )
            fact_text += (
                f"\n{arrow} [{link.get('id')}] {link.get('relation')}: "
                f"{link.get('text', '')}"
            )
        if row.get("signals") or row.get("evidence"):
            fact_text += (
                "\n  diagnostics="
                + json.dumps(
                    {
                        "signals": row.get("signals"),
                        "evidence": row.get("evidence"),
                    },
                    ensure_ascii=False,
                    sort_keys=True,
                )
            )
        table.add_row(
            str(row.get("id", "")),
            str(row.get("category", "general")),
            str(row.get("scope_id") or "Global"),
            Text(fact_text),
            _score(row),
        )
    console = _console(file)
    console.print(table)
    if verbose:
        details = Table(title="Search metadata", box=box.SIMPLE, expand=True)
        details.add_column("ID", style="cyan", no_wrap=True)
        details.add_column("Source", overflow="fold")
        details.add_column("Workspace", overflow="fold")
        details.add_column("Created", overflow="fold")
        for row in rows:
            details.add_row(
                str(row.get("id", "")),
                str(row.get("source", "")),
                f"{row.get('workspace_id', '')}/{row.get('scope_id') or '-'}",
                str(row.get("created_at", "")),
            )
        console.print(details)


def _doctor_status_style(status: str) -> str:
    return {
        "ok": "bold green",
        "warn": "bold yellow",
        "degraded": "bold yellow",
        "fail": "bold red",
    }.get(status, "bold")


def doctor_summary_line(payload: dict[str, Any]) -> str:
    """Return the friendly one-line doctor outcome."""

    status = str(payload.get("status") or "").lower()
    if status == "ok":
        return "Your local-memory is healthy — all checks passed."
    return (
        "Your local-memory needs attention: review the checks above, run "
        "'hermes local-memory doctor --fix-orphans' for orphan chunks, or run "
        "'hermes local-memory setup' to configure embeddings."
    )


def print_doctor(
    report: Any,
    *,
    verbose: bool = False,
    file: TextIO | None = None,
    update: Any = None,
) -> None:
    _load_rich()
    payload = report.to_dict()
    counts = payload.get("summary", {})
    if not RICH_AVAILABLE:
        lines = [
            f"local-memory doctor: {str(payload.get('status', 'unknown')).upper()} "
            f"({counts.get('ok', 0)} ok, {counts.get('warn', 0)} warn, "
            f"{counts.get('degraded', 0)} degraded, "
            f"{counts.get('fail', 0)} fail)",
            doctor_summary_line(payload),
        ]
        if update is not None:
            lines.append(update.notice())
        for check in payload.get("checks", []):
            lines.append(
                f"  [{str(check.get('status', '')).upper()}] "
                f"{check.get('category')} / {check.get('name')}: "
                f"{check.get('message')}"
            )
            if verbose and check.get("details"):
                lines.append(
                    "      "
                    + json.dumps(
                        check.get("details"),
                        ensure_ascii=False,
                        sort_keys=True,
                    )
                )
        repairs = payload.get("repairs", [])
        if repairs:
            dry_run = any(bool(item.get("dry_run")) for item in repairs)
            lines.append(
                "Repair plan (dry run):" if dry_run else "Repair results:"
            )
            for repair in repairs:
                lines.append(f"  repair: {repair}")
        for hint in payload.get("next_steps", []):
            lines.append(f"Next step: {hint}")
        _plain(lines, file)
        return

    console = _console(file)
    summary = Table.grid(padding=(0, 2))
    summary.add_column(style="bold", no_wrap=True)
    summary.add_column()
    summary.add_row("Status", str(payload.get("status", "unknown")).upper())
    summary.add_row("OK", str(counts.get("ok", 0)))
    summary.add_row("Warnings", str(counts.get("warn", 0)))
    summary.add_row("Degraded", str(counts.get("degraded", 0)))
    summary.add_row("Failures", str(counts.get("fail", 0)))
    console.print(
        Panel(
            summary,
            title="local-memory doctor",
            border_style=(
                "green"
                if payload.get("status") == "ok"
                else "yellow"
                if payload.get("status") in {"warn", "degraded"}
                else "red"
            ),
            expand=False,
        )
    )
    console.print(
        Text(
            doctor_summary_line(payload),
            style=_doctor_status_style(str(payload.get("status") or "")),
        )
    )
    if update is not None:
        notice_console = _console(file, soft_wrap=False)
        notice_console.print(
            Panel(
                Text(update.notice(), style=f"bold {UPDATE_ORANGE}"),
                title="local-memory update",
                border_style=UPDATE_ORANGE,
                expand=False,
            )
        )
    categories: list[str] = []
    for check in payload.get("checks", []):
        category = str(check.get("category") or "Other")
        if category not in categories:
            categories.append(category)
    for category in categories:
        table = Table(title=category, box=box.SIMPLE, expand=True)
        table.add_column("Status", no_wrap=True)
        table.add_column("Check", no_wrap=True)
        table.add_column("Message", overflow="fold", ratio=1)
        if verbose:
            table.add_column("Details", overflow="fold", ratio=1)
        for check in payload.get("checks", []):
            if str(check.get("category") or "Other") != category:
                continue
            status = str(check.get("status") or "")
            values = [
                Text(status.upper(), style=_doctor_status_style(status)),
                str(check.get("name") or ""),
                str(check.get("message") or ""),
            ]
            if verbose:
                values.append(
                    json.dumps(
                        check.get("details") or {},
                        ensure_ascii=False,
                        sort_keys=True,
                    )
                )
            table.add_row(*values)
        console.print(table)
    repairs = payload.get("repairs", [])
    if repairs:
        dry_run = any(bool(item.get("dry_run")) for item in repairs)
        table = Table(
            title="Repair plan (dry run)" if dry_run else "Repair results",
            box=box.SIMPLE,
            expand=True,
        )
        table.add_column("Action", no_wrap=True)
        table.add_column("Status", no_wrap=True)
        table.add_column("Target", overflow="fold", ratio=1)
        for item in repairs:
            action = str(item.get("action") or "")
            status = "plan" if dry_run else str(item.get("status") or "")
            target = (
                item.get("path")
                or item.get("checksum_path")
                or ", ".join(item.get("packages") or [])
                or ""
            )
            table.add_row(action, status, str(target))
        console.print(table)
    for hint in payload.get("next_steps", []):
        console.print(f"[bold yellow]Next step:[/] {hint}")


def print_dream(
    plan: dict[str, Any],
    *,
    verbose: bool = False,
    file: TextIO | None = None,
) -> None:
    """Render a deterministic dream dry-run/apply plan for humans."""

    _load_rich()
    mode = str(plan.get("mode") or "dry_run").replace("_", " ")
    links = list(plan.get("links") or [])
    conflicts = list(plan.get("conflicts") or [])
    duplicates = list(plan.get("duplicates") or [])
    stale = list(plan.get("stale") or [])
    summary = [
        ("scope", str(plan.get("scope_id") or "Global")),
        (
            "peer",
            f"{plan.get('peer_id') or 'local-user'} / "
            f"{plan.get('workspace_id') or 'hermes'}",
        ),
        (
            "cursor",
            f"{plan.get('cursor_before', 0)} -> {plan.get('cursor_after', 0)}",
        ),
        ("facts_scanned", str(int(plan.get("facts_scanned") or 0))),
        (
            "candidates_scanned",
            str(int(plan.get("candidates_scanned") or 0)),
        ),
        (
            "full_scan",
            "true" if bool(plan.get("full_scan")) else "false",
        ),
        (
            "links",
            f"{int(plan.get('links_created') or 0)} created, "
            f"{int(plan.get('links_reinforced') or 0)} reinforced, "
            f"{int(plan.get('links_pruned') or 0)} pruned",
        ),
        (
            "conflicts",
            f"{int(plan.get('conflicts_queued') or 0)} queued",
        ),
        ("duplicates", f"{len(duplicates)} reported"),
        ("stale", str(int(plan.get("stale_candidates") or 0))),
    ]
    limit = 100 if verbose else 10
    details: list[str] = []
    for link in links[:limit]:
        details.append(
            f"  link #{link.get('source')} -> #{link.get('target')} "
            f"{link.get('relation')} "
            f"score={float(link.get('score') or 0):.4f} "
            f"({link.get('action')})"
        )
    if len(links) > limit:
        details.append(f"  ... {len(links) - limit} more links")
    for item in conflicts[:limit]:
        details.append(
            f"  conflict #{item.get('fact_id')} vs "
            f"#{item.get('conflicts_with')} "
            f"score={float(item.get('score') or 0):.4f}"
        )
    if len(conflicts) > limit:
        details.append(f"  ... {len(conflicts) - limit} more conflicts")
    for item in duplicates[:limit]:
        details.append(
            f"  duplicate #{item.get('fact_id')} of "
            f"#{item.get('duplicate_of')} "
            f"score={float(item.get('score') or 0):.4f} "
            f"({item.get('action')})"
        )
    if len(duplicates) > limit:
        details.append(f"  ... {len(duplicates) - limit} more duplicates")
    if verbose:
        for item in stale[:limit]:
            details.append(
                f"  stale #{item.get('fact_id')} "
                f"age={float(item.get('age_days') or 0):.1f}d "
                f"{item.get('text', '')}"
            )
        if len(stale) > limit:
            details.append(f"  ... {len(stale) - limit} more stale candidates")

    title = f"local-memory dream ({mode})"
    if not RICH_AVAILABLE:
        lines = [title]
        lines.extend(f"  {key:<20}{value}" for key, value in summary)
        lines.extend(details)
        _plain(lines, file)
        return

    table = Table.grid(padding=(0, 2))
    table.add_column(style="bold cyan", no_wrap=True)
    table.add_column()
    for key, value in summary:
        table.add_row(key, value)
    console = _console(file)
    console.print(
        Panel(table, title=title, border_style="cyan", expand=False)
    )
    for line in details:
        console.print(Text(line))


def print_pending(
    rows: Sequence[dict[str, Any]],
    *,
    verbose: bool = False,
    file: TextIO | None = None,
) -> None:
    _load_rich()
    if not rows:
        _plain(["No pending local-memory observations."], file)
        return
    if not RICH_AVAILABLE:
        lines = [f"Pending observations ({len(rows)})"]
        for row in rows:
            conflict = row.get("conflicts_with")
            suffix = f" conflicts_with: #{conflict}" if conflict not in (None, "") else ""
            quarantine = str(row.get("quarantine_reason") or "")
            if quarantine:
                suffix += f" QUARANTINED: {quarantine}"
            lines.append(
                f"  [{row.get('id')}] {row.get('type', 'general')} "
                f"({float(row.get('confidence') or 0):.2f}) {row.get('text', '')}"
                f"{suffix}"
            )
            if verbose:
                lines.append(
                    f"      evidence={row.get('evidence') or '-'} "
                    f"workspace={row.get('workspace_id')} "
                    f"scope={row.get('scope_id') or 'Global'} "
                    f"created={row.get('created_at')}"
                )
        _plain(lines, file)
        return

    table = Table(
        title=f"Pending observations ({len(rows)})",
        box=box.SIMPLE_HEAVY,
        expand=True,
    )
    table.add_column("ID", justify="right", style="cyan", no_wrap=True)
    table.add_column("Type", style="magenta", no_wrap=True)
    table.add_column("Confidence", justify="right", no_wrap=True)
    table.add_column("Conflict", no_wrap=True)
    table.add_column("Observation", overflow="fold", ratio=1)
    for row in rows:
        conflict = row.get("conflicts_with")
        table.add_row(
            str(row.get("id", "")),
            str(row.get("type", "general")),
            f"{float(row.get('confidence') or 0):.2f}",
            f"#{conflict}" if conflict not in (None, "") else "-",
            str(row.get("text", "")),
        )
    console = _console(file)
    console.print(table)
    for row in rows:
        reason = str(row.get("quarantine_reason") or "")
        if reason:
            console.print(
                f"[yellow]Quarantined #{row.get('id')}:[/] {reason}"
            )
    if verbose:
        details = Table(
            title="Observation metadata", box=box.SIMPLE, expand=True
        )
        details.add_column("ID", style="cyan", no_wrap=True)
        details.add_column("Evidence", overflow="fold")
        details.add_column("Workspace", overflow="fold")
        details.add_column("Conflict", overflow="fold")
        details.add_column("Quarantine", overflow="fold")
        details.add_column("Created", overflow="fold")
        for row in rows:
            details.add_row(
                str(row.get("id", "")),
                str(row.get("evidence") or "-"),
                f"{row.get('workspace_id', '')}/{row.get('scope_id') or '-'}",
                (
                    f"#{row.get('conflicts_with')} "
                    f"{row.get('conflict_reason') or ''}"
                    if row.get("conflicts_with") not in (None, "")
                    else "-"
                ),
                str(row.get("quarantine_reason") or "-"),
                str(row.get("created_at", "")),
            )
        console.print(details)
