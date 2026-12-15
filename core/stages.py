"""Uniform stage reports for improve, consolidate, and dream pipelines."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

VALID_STATUSES = (
    "completed",
    "skipped",
    "already_completed",
    "dry_run",
    "errored",
)


@dataclass
class StageReport:
    stage: str
    status: str
    reason: str = ""
    trigger_reason: str = ""
    items_in: int = 0
    items_out: int = 0
    llm_calls: int = 0
    duration_ms: float = 0.0
    watermark: str = ""
    kind: str = "improve"
    run_id: int | None = None
    session_id: str = ""
    scope_id: str = ""
    workspace_id: str = "hermes"
    peer_id: str = "local-user"
    details: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.status not in VALID_STATUSES:
            raise ValueError(f"invalid stage status: {self.status}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "stage": self.stage,
            "status": self.status,
            "reason": self.reason,
            "trigger_reason": self.trigger_reason,
            "items_in": int(self.items_in),
            "items_out": int(self.items_out),
            "llm_calls": int(self.llm_calls),
            "duration_ms": round(float(self.duration_ms), 3),
            "watermark": self.watermark,
            "kind": self.kind,
            "run_id": self.run_id,
            "session_id": self.session_id,
            "scope_id": self.scope_id,
            "workspace_id": self.workspace_id,
            "peer_id": self.peer_id,
            "details": self.details,
        }


def record_stage(store: Any, report: StageReport) -> StageReport:
    """Persist one report and return it with the new pipeline-run id."""

    details = dict(report.details or {})
    if report.trigger_reason:
        details.setdefault("trigger_reason", report.trigger_reason)
    report.run_id = store.record_pipeline_run(
        kind=report.kind,
        stage=report.stage,
        status=report.status,
        reason=report.reason,
        items_in=report.items_in,
        items_out=report.items_out,
        llm_calls=report.llm_calls,
        duration_ms=report.duration_ms,
        watermark=report.watermark,
        run_id=report.run_id,
        session_id=report.session_id,
        scope_id=report.scope_id,
        workspace_id=report.workspace_id,
        peer_id=report.peer_id,
        details=details,
    )
    return report


def stage_from_consolidation(
    result: dict[str, Any],
    duration_ms: float,
    *,
    trigger_reason: str = "",
) -> StageReport:
    status = "dry_run" if result.get("dry_run") else "completed"
    return StageReport(
        kind="consolidate",
        stage="consolidate",
        status=status,
        reason="",
        trigger_reason=str(trigger_reason or ""),
        items_in=int(result.get("facts_scanned") or 0),
        items_out=(
            int(result.get("merged") or 0)
            + int(result.get("superseded") or 0)
            + int(result.get("decayed") or 0)
            + int(result.get("representations") or 0)
        ),
        llm_calls=int(result.get("llm_calls") or 0),
        duration_ms=duration_ms,
        session_id="",
        scope_id=str(result.get("scope_id") or ""),
        workspace_id=str(result.get("workspace_id") or "hermes"),
        peer_id=str(result.get("peer_id") or "local-user"),
        details={
            "clusters": int(result.get("clusters") or 0),
            "merged": int(result.get("merged") or 0),
            "superseded": int(result.get("superseded") or 0),
            "decayed": int(result.get("decayed") or 0),
            "representations": int(result.get("representations") or 0),
        },
    )


def stage_from_dream(
    result: dict[str, Any],
    duration_ms: float,
    *,
    trigger_reason: str = "",
) -> StageReport:
    status = "dry_run" if result.get("mode") == "dry_run" else "completed"
    return StageReport(
        kind="dream",
        stage="dream",
        status=status,
        reason="",
        trigger_reason=str(trigger_reason or ""),
        items_in=int(result.get("facts_scanned") or 0),
        items_out=(
            int(result.get("links_created") or 0)
            + int(result.get("links_reinforced") or 0)
            + int(result.get("conflicts_queued") or 0)
        ),
        llm_calls=0,
        duration_ms=duration_ms,
        watermark=str(result.get("cursor_after") or ""),
        session_id="",
        scope_id=str(result.get("scope_id") or ""),
        workspace_id=str(result.get("workspace_id") or "hermes"),
        peer_id=str(result.get("peer_id") or "local-user"),
        details={
            "candidates_scanned": int(
                result.get("candidates_scanned") or 0
            ),
            "full_scan": bool(result.get("full_scan")),
            "links_created": int(result.get("links_created") or 0),
            "links_reinforced": int(result.get("links_reinforced") or 0),
            "links_pruned": int(result.get("links_pruned") or 0),
            "conflicts_queued": int(result.get("conflicts_queued") or 0),
            "stale_candidates": int(result.get("stale_candidates") or 0),
        },
    )


__all__ = [
    "StageReport",
    "VALID_STATUSES",
    "record_stage",
    "stage_from_consolidation",
    "stage_from_dream",
]
