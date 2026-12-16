"""Read-only detail panes for facts, sessions, observations, and health."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from textual.widgets import Static

try:
    from ...core.review import format_review_coverage
except ImportError:  # direct import from the plugin checkout
    from core.review import format_review_coverage


def _value(row: dict[str, Any], key: str, default: str = "-") -> str:
    value = row.get(key)
    return str(value) if value not in (None, "") else default


def _feedback_line(row: dict[str, Any]) -> str:
    summary = row.get("feedback") or {}
    if not summary:
        return "feedback:   -"
    return (
        f"feedback:   helpful={summary.get('helpful', 0)} "
        f"unhelpful={summary.get('unhelpful', 0)} "
        f"harmful={summary.get('harmful', 0)} "
        f"stale={summary.get('stale', 0)}"
    )


def _timestamp(value: Any) -> str:
    """Format ISO timestamps as a compact ``YYYY-MM-DD HH:MM`` label."""

    text = str(value or "").strip()
    if not text:
        return "-"
    try:
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return text[:16].replace("T", " ") if "T" in text else text
    return parsed.strftime("%Y-%m-%d %H:%M")


class DetailPane(Static):
    def __init__(self, *, id: str | None = None, classes: str | None = None) -> None:
        super().__init__("", id=id, classes=classes, markup=False)

    def show_fact(
        self,
        row: dict[str, Any] | None,
        *,
        show_links: bool = True,
        show_outcomes: bool = True,
    ) -> None:
        if not row:
            self.update("No fact selected.")
            return
        lineage = row.get("_lineage") or {}
        predecessors = lineage.get("supersedes") or []
        successor = lineage.get("superseded_by") or None
        lines = [
            f"Fact {_value(row, 'id')}",
            "",
            _value(row, "text", ""),
            "",
            f"category:   {_value(row, 'category')}",
            (
                f"outcome:    [outcome:{row.get('outcome_status')}] "
                f"exit={_value(row, 'evidence_exit_code')} "
                f"verified_by={_value(row, 'verified_by')}"
                if row.get("outcome_status")
                else "outcome:    -"
            ),
            (
                f"evidence:   {_value(row, 'evidence_summary')}"
                if row.get("evidence_summary")
                else "evidence:   -"
            ),
            f"pinned:     {'[PIN] human rule' if row.get('pinned') else 'no'}",
            f"trust_tier: {_value(row, 'trust_tier', 'agent_extracted')}",
            f"importance: {_value(row, 'importance')}",
            f"trust:      {_value(row, 'trust')}",
            f"source:     {_value(row, 'source')}",
            f"workspace:  {_value(row, 'workspace_id')}",
            f"scope:      {_value(row, 'scope_id') or 'Global'}",
            _feedback_line(row),
            f"valid_from: {_timestamp(row.get('valid_from'))}",
            f"valid_to:   {_timestamp(row.get('valid_to'))}",
            f"recorded:   {_timestamp(row.get('recorded_at'))}",
            f"superseded_at: {_timestamp(row.get('superseded_at'))}",
            f"source_event: #{_value(row, 'source_event_id')}",
            f"source_session: {_value(row, 'source_session_id')}",
            f"created:    {_timestamp(row.get('created_at'))}",
            f"updated:    {_timestamp(row.get('updated_at'))}",
        ]
        if not show_outcomes:
            lines = [
                line
                for line in lines
                if not line.startswith(("outcome:", "evidence:"))
            ]
        lineage = row.get("_lineage") or {}
        event = lineage.get("source_event") or {}
        session = lineage.get("source_session") or {}
        if event:
            lines.append(
                f"event:      {event.get('role') or '-'} "
                f"{_timestamp(event.get('created_at'))} "
                f"{_value(event, 'snippet', '')}"
            )
        if session:
            lines.append(
                f"session:    {_value(session, 'title', session.get('session_id', '-'))}"
            )
        if row.get("quarantine_reason"):
            lines.append(f"quarantine: {row.get('quarantine_reason')}")
        if row.get("supersede_reason"):
            lines.append(f"supersede:  {row.get('supersede_reason')}")
        if row.get("superseded_by") not in (None, ""):
            lines.append(f"superseded_by: #{row.get('superseded_by')}")
        if predecessors:
            ids = ", ".join(f"#{item.get('id')}" for item in predecessors)
            lines.append(f"supersedes: {ids}")
            reasons = [
                str(item.get("supersede_reason") or "")
                for item in predecessors
                if item.get("supersede_reason")
            ]
            if reasons:
                lines.append(f"reason:     {reasons[0]}")
        if successor:
            lines.append(f"successor:  #{successor.get('id')}")
        conflicts = lineage.get("conflicts") or []
        if conflicts:
            lines.append("conflicts:")
            for conflict in conflicts:
                lines.append(
                    f"  {conflict.get('resolution')} "
                    f"#{conflict.get('fact_id')} ↔ #{conflict.get('conflicting_fact_id')} "
                    f"{conflict.get('resolved_at') or ''} "
                    f"{conflict.get('resolution_reason') or ''}"
                )
        links = lineage.get("links") or []
        if links and show_links:
            lines.append("links:")
            for link in links:
                neighbor = link.get("neighbor") or {}
                lines.append(
                    f"  {link.get('relation')} #{neighbor.get('id')} "
                    f"w={float(link.get('weight') or 0):.2f} "
                    f"c={float(link.get('confidence') or 0):.2f} "
                    f"{neighbor.get('text') or ''}"
                )
        self.update("\n".join(lines))

    def show_session(self, row: dict[str, Any] | None) -> None:
        if not row:
            self.update("No session selected.")
            return
        self.update(
            "\n".join(
                [
                    _value(row, "title", "Session"),
                    "",
                    f"id:       {_value(row, 'session_id')}",
                    f"updated:  {_timestamp(row.get('updated_at'))}",
                    f"messages: {_value(row, 'message_count')}",
                    "",
                    _value(row, "summary", ""),
                    "",
                    _value(row, "card", ""),
                ]
            )
        )

    def show_pending(self, row: dict[str, Any] | None) -> None:
        if not row:
            self.update("No pending observation selected.")
            return
        lines = [
            f"Observation {_value(row, 'id')}",
            "",
            _value(row, "text", ""),
            "",
            f"type:       {_value(row, 'type')}",
            f"confidence: {_value(row, 'confidence')}",
            f"trust:      {_value(row, 'trust')}",
            f"evidence:   {_value(row, 'evidence')}",
            f"workspace:  {_value(row, 'workspace_id')}",
            f"scope:      {_value(row, 'scope_id') or 'Global'}",
            f"created:    {_timestamp(row.get('created_at'))}",
        ]
        if row.get("quarantine_reason"):
            lines.extend(
                [
                    f"quarantine: {_value(row, 'quarantine_reason')}",
                    "",
                    "a: approve as human rule · x: reject",
                ]
            )
        if row.get("_kind") == "lesson":
            lines.extend(
                [
                    f"session:    {_value(row, 'session_id')}",
                    f"turn_ids:   {', '.join(str(x) for x in row.get('turn_ids') or []) or '-'}",
                    f"watermark:  {_value(row, 'watermark')}",
                    f"evidence:   {_value(row, 'evidence_summary')}",
                    f"helpfulness:{_value(row, 'helpfulness')}",
                    "",
                    "a: accept as durable fact · x: reject",
                ]
            )
        if row.get("conflicts_with") not in (None, ""):
            lines.extend(
                [
                    f"conflicts_with: #{row.get('conflicts_with')}",
                    f"conflict:   {_value(row, 'conflict_reason')}",
                    "",
                    "a: approve and supersede · x: reject",
                ]
            )
        self.update("\n".join(lines))

    def show_review(
        self,
        item: dict[str, Any] | None,
        *,
        coverage: dict[str, Any] | None = None,
    ) -> None:
        if not item:
            if coverage and coverage.get("partial"):
                self.update(
                    "Review queue is clear for the scanned subset.\n"
                    f"scan: {format_review_coverage(coverage)}"
                )
            else:
                self.update("Review queue is clear.")
            return
        kind = str(item.get("kind") or "")
        subkind = str(item.get("subkind") or "")
        heading = kind if subkind in ("", kind) else f"{kind} / {subkind}"
        lines = [
            f"Review: {heading}",
            "",
            str(item.get("title") or ""),
            "",
            f"reason:   {_value(item, 'reason')}",
        ]
        triage_group = str(item.get("triage_group") or "").strip()
        classification = str(item.get("classification") or "").strip()
        duplicate_fact_id = item.get("duplicate_fact_id")
        if triage_group:
            lines.append(f"triage_group: {triage_group}")
        if classification:
            lines.append(f"classification: {classification}")
        if duplicate_fact_id not in (None, "", 0, "0"):
            lines.append(
                f"duplicate: exact duplicate of fact #{duplicate_fact_id}"
            )
        lines.append(
            f"actions:  "
            f"{', '.join(str(a) for a in item.get('actions') or []) or '-'}"
        )
        if kind == "conflict":
            left = item.get("left") or {}
            right = item.get("right") or {}
            left_meta = [
                f"category: {_value(left, 'category')}",
                f"scope: {_value(left, 'scope_id') or 'Global'}",
            ]
            right_meta = [
                f"category: {_value(right, 'category')}",
                f"scope: {_value(right, 'scope_id') or 'Global'}",
            ]
            left_extra: list[str] = []
            right_extra: list[str] = []
            if left.get("pinned"):
                left_extra.append("pinned")
            if right.get("pinned"):
                right_extra.append("pinned")
            if left.get("importance") is not None:
                left_extra.append(f"importance: {_value(left, 'importance')}")
            if right.get("importance") is not None:
                right_extra.append(f"importance: {_value(right, 'importance')}")
            lines.extend(
                [
                    "",
                    f"left #{_value(left, 'id')}",
                    _value(left, "text", ""),
                    f"  {' | '.join(left_meta)}",
                    *([f"  {' | '.join(left_extra)}"] if left_extra else []),
                    "",
                    f"right #{_value(right, 'id')}",
                    _value(right, "text", ""),
                    f"  {' | '.join(right_meta)}",
                    *([f"  {' | '.join(right_extra)}"] if right_extra else []),
                ]
            )
            evidence = item.get("evidence") or {}
            if evidence:
                lines.extend(
                    [
                        "",
                        f"lexical: {evidence.get('lexical', '-')} | "
                        f"entity: {evidence.get('entity', '-')} | "
                        f"score: {evidence.get('score', '-')}",
                    ]
                )
        elif kind == "pending":
            pending = item.get("pending") or {}
            lines.extend(
                [
                    "",
                    f"type:       {_value(pending, 'type', 'general')}",
                    f"confidence: {_value(pending, 'confidence')}",
                    f"trust:      {_value(pending, 'trust')}",
                    f"workspace:  {_value(pending, 'workspace_id')}",
                    f"scope:      {_value(pending, 'scope_id') or 'Global'}",
                    f"created:    {_timestamp(pending.get('created_at'))}",
                ]
            )
            if pending.get("conflicts_with") not in (None, ""):
                lines.append(
                    f"conflicts:  #{pending.get('conflicts_with')} "
                    f"{_value(pending, 'conflict_reason', '')}"
                )
        else:
            fact = item.get("fact") or {}
            lines.extend(
                [
                    "",
                    f"fact:       #{_value(fact, 'id')}",
                    f"category:   {_value(fact, 'category')}",
                    f"scope:      {_value(fact, 'scope_id') or 'Global'}",
                    f"pinned:     {bool(fact.get('pinned'))}",
                    f"importance: {_value(fact, 'importance')}",
                    f"confidence: {_value(fact, 'confidence')}",
                    f"recalls:    {_value(fact, 'recall_count')}",
                    f"created:    {_timestamp(fact.get('created_at'))}",
                ]
            )
            summary = item.get("feedback") or {}
            if summary:
                lines.append(
                    f"feedback:   helpful={summary.get('helpful', 0)} "
                    f"unhelpful={summary.get('unhelpful', 0)} "
                    f"harmful={summary.get('harmful', 0)} "
                    f"stale={summary.get('stale', 0)}"
                )
        self.update("\n".join(lines))

    def show_trash_item(self, row: dict[str, Any] | None) -> None:
        if not row:
            self.update("Trash is empty.")
            return
        self.update(
            "\n".join(
                [
                    f"{str(row.get('kind', '')).title()} {row.get('id')}",
                    "",
                    _value(row, "content", ""),
                    "",
                    f"type:      {_value(row, 'kind')}",
                    f"workspace: {_value(row, 'workspace_id')}",
                    f"scope:     {_value(row, 'scope_id')}",
                    f"deleted:   {_timestamp(row.get('deleted_at'))}",
                ]
            )
        )

    def show_health(self, stats: dict[str, Any]) -> None:
        jobs = stats.get("job_health") or {}
        backup = stats.get("backup") or {}
        evolution = stats.get("evolution") or {}
        evolve_jobs = evolution.get("jobs") or jobs.get("evolve_fact") or {}
        links_by_relation = evolution.get("links_by_relation")
        link_total: Any = "-"
        relation_parts: list[str] = []
        if isinstance(links_by_relation, dict):
            link_total = 0
            for relation, count in links_by_relation.items():
                try:
                    value = int(count or 0)
                except (TypeError, ValueError):
                    value = 0
                link_total += value
                relation_parts.append(f"{relation} {value}")
        links_line = f"  links:              {_value({'v': link_total}, 'v')}"
        if link_total != "-":
            links_line += " total"
        if relation_parts:
            links_line += f" ({' · '.join(relation_parts)})"
        self.update(
            "\n".join(
                [
                    "Local-memory health",
                    "",
                    f"quick_check:  {_value(stats, 'quick_check')}",
                    f"schema:       {_value(stats, 'schema_version')}",
                    f"facts:        {_value(stats, 'facts_active')} active / "
                    f"{_value(stats, 'facts_total')} total",
                    f"events:       {_value(stats, 'events')}",
                    f"sessions:     {_value(stats, 'session_summaries')}",
                    f"pending:      {_value(stats, 'observations_candidate')}",
                    f"lessons:      {_value((stats.get('session_learnings') or {}), 'candidate')} candidate",
                    "",
                    "Stage runs",
                    *[
                        f"  {kind}: {details.get('last_status') or '-'} "
                        f"{details.get('last_reason') or ''}"
                        for kind, details in (
                            (stats.get("pipeline_runs") or {}).get("by_kind") or {}
                        ).items()
                    ],
                    "",
                    "Quality",
                    f"  recalls:    {_value((stats.get('quality') or {}), 'total_recalls')}",
                    f"  empty:      {_value((stats.get('quality') or {}), 'empty_rate')}",
                    f"  gate drop:  {_value((stats.get('quality') or {}), 'gate_drop_rate')}",
                    f"  p95:        {_value((stats.get('quality') or {}), 'latency_ms_p95')} ms",
                    f"  conflicts:  {_value((stats.get('quality') or {}), 'open_conflicts')}",
                    "",
                    "Jobs",
                    f"  queued:     {_value(jobs, 'queued')}",
                    f"  running:    {_value(jobs, 'running')}",
                    f"  failed:     {_value(jobs, 'failed')}",
                    f"  stale:      {_value(jobs, 'stale_running')}",
                    "",
                    "Evolution",
                    f"  jobs:               "
                    f"queued {_value(evolve_jobs, 'queued')} · "
                    f"running {_value(evolve_jobs, 'running')} · "
                    f"done {_value(evolve_jobs, 'done')} · "
                    f"failed {_value(evolve_jobs, 'failed')}",
                    links_line,
                    f"  facts_with_history: "
                    f"{_value(evolution, 'facts_with_history')}",
                    f"  latest:             "
                    f"{_timestamp(evolution.get('latest_at'))}",
                    "",
                    "Backups",
                    f"  count:      {_value(backup, 'count')}",
                    f"  latest:     {_value(backup, 'latest')}",
                    f"  checksum:   {_value(backup, 'checksum_status')}",
                    f"  sha256:     {_value(backup, 'sha256')}",
                ]
            )
        )
