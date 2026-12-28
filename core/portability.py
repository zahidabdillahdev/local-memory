"""Portable, lossless export/import for local-memory.

JSONL is the canonical interchange format: one metadata header plus typed
records (``fact``, ``link``, ``outcome``, ``session_learning``).  Markdown is a
readable archive view for Obsidian/git.  Import is idempotent: exact
content duplicates are skipped and conflicting active facts follow an explicit
``skip`` / ``stage`` / ``overwrite`` policy instead of being clobbered.
"""

from __future__ import annotations

import json
import os
import stat
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

try:  # pragma: no cover - exercised through the CLI too
    from .choices import CONFLICT_POLICIES, OUTPUT_MODES
    from .privacy import redact_pii
    from .store import MemoryStore, utc_now
except ImportError:  # direct import from the plugin directory
    from core.choices import CONFLICT_POLICIES, OUTPUT_MODES
    from core.privacy import redact_pii
    from core.store import MemoryStore, utc_now

FORMAT_VERSION = 1
FORMAT_NAME = "hermes-local-memory"
_METADATA_KEY = "type"
# Hard limits keep import/export memory bounded even for hostile or corrupt
# files. They are far above normal memory sizes but small enough to fail fast.
MAX_SOURCE_BYTES = 256 * 1024 * 1024
MAX_LINE_BYTES = 4 * 1024 * 1024
MAX_RECORDS = 500_000
MAX_MARKDOWN_RECORDS = 20_000


def plugin_version() -> str:
    """Read the plugin version from plugin.yaml without importing the plugin."""

    try:
        module_dir = Path(__file__).resolve().parent
        plugin_root = module_dir.parent if module_dir.name == "core" else module_dir
        text = (plugin_root / "plugin.yaml").read_text(encoding="utf-8")
        for line in text.splitlines():
            stripped = line.strip()
            if stripped.startswith("version:"):
                return stripped.split(":", 1)[1].strip().strip('"').strip("'")
    except (OSError, IndexError):
        pass
    return "unknown"


def build_metadata(
    store: MemoryStore,
    *,
    scope_filter: Sequence[str] | None,
    include_deleted: bool,
    include_learnings: bool,
    counts: Mapping[str, int] | None = None,
) -> dict[str, Any]:
    """Return the structured JSONL header (always the first line)."""

    if scope_filter is None:
        scope_display: Any = "all"
    else:
        scope_display = list(scope_filter)
    return {
        _METADATA_KEY: "meta",
        "format": FORMAT_NAME,
        "format_version": FORMAT_VERSION,
        "plugin_version": plugin_version(),
        "schema_version": store.schema_version(),
        "exported_at": utc_now(),
        "scope_filter": scope_display,
        "include_deleted": bool(include_deleted),
        "include_learnings": bool(include_learnings),
        "record_counts": dict(counts or {}),
    }


def _clean_text(value: Any, *, redact: bool, redact_personal: bool = False) -> str:
    text = str(value or "").replace("\r\n", "\n").replace("\r", "\n")
    if redact:
        try:
            from .store import redact_secrets
        except ImportError:  # direct import from the plugin directory
            from core.store import redact_secrets

        text = redact_secrets(text)
    if redact_personal:
        text = redact_pii(text)
    return text


def _record(
    kind: str,
    row: Mapping[str, Any],
    *,
    id_key: str,
    redact: bool,
    fields: Sequence[str],
    redact_personal: bool = False,
) -> dict[str, Any]:
    item: dict[str, Any] = {_METADATA_KEY: kind, "export_id": row.get(id_key)}
    for field in fields:
        value = row.get(field)
        if isinstance(value, str) and field in {
            "text",
            "keywords",
            "reason",
            "supersede_reason",
            "quarantine_reason",
            "evidence_summary",
            "resolution_reason",
            "verified_by",
        }:
            value = _clean_text(
                value, redact=redact, redact_personal=redact_personal
            )
        item[field] = value
    return item


_FACT_FIELDS = (
    "category",
    "peer_id",
    "workspace_id",
    "scope_id",
    "text",
    "keywords",
    "importance",
    "confidence",
    "trust",
    "valid_from",
    "valid_to",
    "superseded_by",
    "supersede_reason",
    "source",
    "created_at",
    "updated_at",
    "occurred_at",
    "learned_at",
    "trust_tier",
    "pinned",
    "quarantine_reason",
    "source_session_id",
    "recorded_at",
    "superseded_at",
    "last_recalled_at",
    "recall_count",
    "memory_kind",
    "provenance_kind",
    "source_span_start",
    "source_span_end",
    "derived_from",
)
_LINK_FIELDS = (
    "source_fact_id",
    "target_fact_id",
    "relation",
    "weight",
    "confidence",
    "origin",
    "peer_id",
    "workspace_id",
    "scope_id",
    "valid_from",
    "valid_to",
    "recorded_at",
    "superseded_at",
    "created_at",
    "updated_at",
    "last_reinforced_at",
    "reinforcement_count",
    "reason",
)
_OUTCOME_FIELDS = (
    "fact_id",
    "outcome_status",
    "evidence_exit_code",
    "evidence_summary",
    "verified_by",
    "created_at",
    "updated_at",
)
_LEARNING_FIELDS = (
    "session_id",
    "peer_id",
    "workspace_id",
    "scope_id",
    "text",
    "content_hash",
    "turn_ids",
    "evidence_summary",
    "helpfulness",
    "watermark",
    "status",
    "fact_id",
    "resolved_at",
    "resolved_by",
    "resolution_reason",
    "created_at",
    "updated_at",
)


def build_records(
    store: MemoryStore,
    *,
    scope_ids: Sequence[str] | None = None,
    include_deleted: bool = False,
    include_learnings: bool = True,
    redact: bool = False,
    redact_personal: bool = False,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Return ``(metadata, typed_records)`` for one export."""

    bundle = store.export_bundle(
        scope_ids=scope_ids,
        all_scopes=scope_ids is None,
        include_deleted=include_deleted,
        include_learnings=include_learnings,
    )
    counts = {key: len(rows) for key, rows in bundle.items()}
    metadata = build_metadata(
        store,
        scope_filter=None if scope_ids is None else scope_ids,
        include_deleted=include_deleted,
        include_learnings=include_learnings,
        counts=counts,
    )
    records: list[dict[str, Any]] = []
    for row in bundle["facts"]:
        records.append(
            _record(
                "fact",
                row,
                id_key="id",
                redact=redact,
                redact_personal=redact_personal,
                fields=_FACT_FIELDS,
            )
        )
    for row in bundle["links"]:
        records.append(
            _record(
                "link",
                row,
                id_key="id",
                redact=redact,
                redact_personal=redact_personal,
                fields=_LINK_FIELDS,
            )
        )
    for row in bundle["outcomes"]:
        records.append(
            _record(
                "outcome",
                row,
                id_key="fact_id",
                redact=redact,
                redact_personal=redact_personal,
                fields=_OUTCOME_FIELDS,
            )
        )
    for row in bundle["session_learnings"]:
        records.append(
            _record(
                "session_learning",
                row,
                id_key="id",
                redact=redact,
                redact_personal=redact_personal,
                fields=_LEARNING_FIELDS,
            )
        )
    return metadata, records


@contextmanager
def _open_secure_stream(path: Path):
    """Yield a 0600 text stream without following symlinks."""

    try:
        existing = path.lstat()
    except FileNotFoundError:
        existing = None
    if existing is not None:
        if stat.S_ISLNK(existing.st_mode):
            raise ValueError(
                f"refusing to write export through a symlink: {path}"
            )
        if not stat.S_ISREG(existing.st_mode):
            raise ValueError(f"export path is not a regular file: {path}")
    flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC
    flags |= getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(str(path), flags, 0o600)
    try:
        try:
            os.fchmod(fd, 0o600)
        except OSError:
            pass
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            yield handle
    finally:
        try:
            os.chmod(path, 0o600)
        except OSError:
            pass


def _open_secure(path: Path, text: str) -> None:
    """Compatibility helper for callers that already have the full text."""

    with _open_secure_stream(path) as handle:
        handle.write(text)


def render_jsonl(metadata: Mapping[str, Any], records: Iterable[Mapping[str, Any]]) -> str:
    lines = [json.dumps(dict(metadata), ensure_ascii=False, sort_keys=True)]
    for record in records:
        lines.append(json.dumps(dict(record), ensure_ascii=False, sort_keys=True))
    return "\n".join(lines) + "\n"


def _markdown_quote(text: Any) -> str:
    return " ".join(str(text or "").split())


def _markdown_tag(row: Mapping[str, Any]) -> str:
    valid_to = str(row.get("valid_to") or "").strip()
    if valid_to:
        return f"[superseded; valid_to {valid_to}]"
    return "[current]"


def render_markdown(
    metadata: Mapping[str, Any],
    records: Sequence[Mapping[str, Any]],
) -> str:
    """Render a readable, scope/category-grouped Markdown archive."""

    facts = [r for r in records if r.get("type") == "fact"]
    links = [r for r in records if r.get("type") == "link"]
    outcomes = [r for r in records if r.get("type") == "outcome"]
    learnings = [r for r in records if r.get("type") == "session_learning"]
    lines: list[str] = ["---"]
    for key in (
        "format",
        "format_version",
        "plugin_version",
        "schema_version",
        "exported_at",
    ):
        lines.append(f"{key}: {metadata.get(key)}")
    scope_filter = metadata.get("scope_filter")
    if isinstance(scope_filter, list):
        lines.append("scope_filter:")
        for scope in scope_filter:
            lines.append(f"  - {json.dumps(scope)}")
    else:
        lines.append(f"scope_filter: {scope_filter}")
    counts = metadata.get("record_counts") or {}
    lines.append("record_counts:")
    for key in sorted(counts):
        lines.append(f"  {key}: {counts[key]}")
    lines.extend(["---", "", "# Local Memory Export", ""])

    by_scope: dict[str, list[Mapping[str, Any]]] = {}
    for row in facts:
        by_scope.setdefault(str(row.get("scope_id") or ""), []).append(row)

    def scope_heading(scope: str) -> str:
        if not scope:
            return "Global"
        if scope.startswith("agent:"):
            return f"Agent: {scope[len('agent:'):]}"
        if scope.startswith("task:"):
            return f"Task: {scope[len('task:'):]}"
        return scope

    for scope in sorted(by_scope, key=lambda value: (value != "", value.lower())):
        lines.append(f"## Scope: {scope_heading(scope)}")
        lines.append("")
        by_category: dict[str, list[Mapping[str, Any]]] = {}
        for row in by_scope[scope]:
            by_category.setdefault(str(row.get("category") or "general"), []).append(row)
        for category in sorted(by_category):
            lines.append(f"### {category}")
            lines.append("")
            for row in sorted(
                by_category[category],
                key=lambda item: (str(item.get("created_at") or ""), item.get("export_id") or 0),
            ):
                tag = _markdown_tag(row)
                text = _markdown_quote(row.get("text"))
                lines.append(
                    f"- {text} {tag} "
                    f"<!-- fact_id={row.get('export_id')} "
                    f"importance={row.get('importance')} "
                    f"trust={row.get('trust')} -->"
                )
                if row.get("valid_from"):
                    lines.append(f"  - valid_from: {row.get('valid_from')}")
                if row.get("source"):
                    lines.append(f"  - source: {row.get('source')}")
            lines.append("")

    if links:
        lines.extend(["## Fact Links", ""])
        for row in links:
            lines.append(
                f"- `{row.get('source_fact_id')}` -> `{row.get('target_fact_id')}` "
                f"({row.get('relation')}, weight {row.get('weight')})"
            )
        lines.append("")
    if outcomes:
        lines.extend(["## Outcomes", ""])
        for row in outcomes:
            lines.append(
                f"- fact `{row.get('fact_id')}`: {row.get('outcome_status')} "
                f"(exit {row.get('evidence_exit_code')})"
            )
        lines.append("")
    if learnings:
        lines.extend(["## Session Learnings", ""])
        for row in learnings:
            lines.append(
                f"- [{row.get('status')}] {_markdown_quote(row.get('text'))} "
                f"<!-- learning_id={row.get('export_id')} -->"
            )
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def write_export(
    store: MemoryStore,
    output: str | Path,
    *,
    output_format: str = "jsonl",
    scope_ids: Sequence[str] | None = None,
    include_deleted: bool = False,
    include_learnings: bool = True,
    redact: bool = False,
    redact_personal: bool = False,
) -> dict[str, Any]:
    """Export to a 0600 file (or stdout when ``output`` is ``-``)."""

    mode = str(output_format or "jsonl").strip().lower()
    if mode not in OUTPUT_MODES:
        raise ValueError(f"unknown export format {output_format!r}")
    counts = store.export_counts(
        scope_ids=scope_ids,
        include_deleted=include_deleted,
        include_learnings=include_learnings,
    )
    scope_filter = None if scope_ids is None else scope_ids
    if mode == "markdown":
        if sum(counts.values()) > MAX_MARKDOWN_RECORDS:
            raise ValueError(
                "markdown export is too large "
                f"({sum(counts.values())} records; limit {MAX_MARKDOWN_RECORDS}); "
                "use --format jsonl for a streaming export"
            )
        metadata, records = build_records(
            store,
            scope_ids=scope_ids,
            include_deleted=include_deleted,
            include_learnings=include_learnings,
            redact=redact,
            redact_personal=redact_personal,
        )
        text = render_markdown(metadata, records)
        if str(output) == "-":
            sys.stdout.write(text)
            destination = "-"
        else:
            path = Path(output).expanduser()
            path.parent.mkdir(parents=True, exist_ok=True)
            with _open_secure_stream(path) as handle:
                handle.write(text)
            destination = str(path)
    else:
        metadata = build_metadata(
            store,
            scope_filter=scope_filter,
            include_deleted=include_deleted,
            include_learnings=include_learnings,
            counts=counts,
        )
        record_types = {
            "facts": "fact",
            "links": "link",
            "outcomes": "outcome",
            "session_learnings": "session_learning",
        }
        id_keys = {
            "facts": "id",
            "links": "id",
            "outcomes": "fact_id",
            "session_learnings": "id",
        }
        field_map = {
            "facts": _FACT_FIELDS,
            "links": _LINK_FIELDS,
            "outcomes": _OUTCOME_FIELDS,
            "session_learnings": _LEARNING_FIELDS,
        }

        def _write_rows(handle) -> None:
            handle.write(json.dumps(dict(metadata), ensure_ascii=False, sort_keys=True))
            handle.write("\n")
            for kind, row in store.iter_export_bundle(
                scope_ids=scope_ids,
                include_deleted=include_deleted,
                include_learnings=include_learnings,
            ):
                record = _record(
                    record_types[kind],
                    row,
                    id_key=id_keys[kind],
                    redact=redact,
                    redact_personal=redact_personal,
                    fields=field_map[kind],
                )
                handle.write(
                    json.dumps(record, ensure_ascii=False, sort_keys=True)
                )
                handle.write("\n")

        if str(output) == "-":
            _write_rows(sys.stdout)
            destination = "-"
        else:
            path = Path(output).expanduser()
            path.parent.mkdir(parents=True, exist_ok=True)
            with _open_secure_stream(path) as handle:
                _write_rows(handle)
            destination = str(path)
    return {
        "ok": True,
        "format": mode,
        "output": destination,
        "plugin_version": metadata["plugin_version"],
        "schema_version": metadata["schema_version"],
        "record_counts": dict(metadata["record_counts"]),
    }


def read_export(
    path: str | Path,
) -> tuple[dict[str, Any], dict[str, list[dict[str, Any]]], list[str]]:
    """Parse a JSONL export into a header and typed record groups.

    The file is streamed with explicit size/line/record caps so a malformed or
    oversized input fails cleanly (or records recoverable line errors) instead
    of exhausting memory or blocking on a non-regular file.
    """

    source = Path(path).expanduser()
    try:
        info = source.stat()
    except OSError as exc:
        raise ValueError(f"export file not found: {source}") from exc
    if not stat.S_ISREG(info.st_mode):
        raise ValueError(f"export path is not a regular file: {source}")
    if info.st_size > MAX_SOURCE_BYTES:
        raise ValueError(
            f"export file is too large ({info.st_size} bytes; limit "
            f"{MAX_SOURCE_BYTES})"
        )
    errors: list[str] = []
    header: dict[str, Any] | None = None
    groups: dict[str, list[dict[str, Any]]] = {
        "facts": [],
        "links": [],
        "outcomes": [],
        "session_learnings": [],
    }
    mapping = {
        "fact": "facts",
        "link": "links",
        "outcome": "outcomes",
        "session_learning": "session_learnings",
    }
    records_seen = 0
    try:
        with source.open("rb") as handle:
            for line_number, raw_line in enumerate(handle, start=1):
                if len(raw_line) > MAX_LINE_BYTES:
                    errors.append(
                        f"line {line_number}: line exceeds {MAX_LINE_BYTES} bytes"
                    )
                    continue
                try:
                    line = raw_line.decode("utf-8")
                except UnicodeDecodeError as exc:
                    errors.append(
                        f"line {line_number}: invalid UTF-8 ({exc.reason})"
                    )
                    continue
                if not line.strip():
                    continue
                if header is None:
                    try:
                        parsed = json.loads(line)
                    except json.JSONDecodeError as exc:
                        raise ValueError(
                            f"invalid JSONL metadata header: {exc}"
                        ) from exc
                    if not isinstance(parsed, dict) or parsed.get("type") != "meta":
                        raise ValueError(
                            "first JSONL line must be the metadata header"
                        )
                    version = parsed.get("format_version")
                    if (
                        not isinstance(version, int)
                        or version < 1
                        or version > FORMAT_VERSION
                    ):
                        raise ValueError(
                            f"unsupported export format_version {version!r}; "
                            f"this build supports 1..{FORMAT_VERSION}"
                        )
                    header = parsed
                    continue
                records_seen += 1
                if records_seen > MAX_RECORDS:
                    raise ValueError(
                        f"export file contains more than {MAX_RECORDS} records"
                    )
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as exc:
                    errors.append(f"line {line_number}: invalid JSON ({exc.msg})")
                    continue
                if not isinstance(record, dict):
                    errors.append(f"line {line_number}: record is not an object")
                    continue
                kind = str(record.get("type") or "")
                group = mapping.get(kind)
                if group is None:
                    errors.append(f"line {line_number}: unknown record type {kind!r}")
                    continue
                groups[group].append(record)
    except OSError as exc:
        raise ValueError(f"cannot read export file: {exc}") from exc
    if header is None:
        raise ValueError("export file is empty")
    return header, groups, errors


def import_export(
    store: MemoryStore,
    path: str | Path,
    *,
    conflict_policy: str = "stage",
    scope_override: str = "",
    dry_run: bool = False,
    source: str = "portable-import",
    peer_id: str = "",
    workspace_id: str = "",
    evolution_config: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Import a JSONL export through the store's transactional path."""

    header, groups, parse_errors = read_export(path)
    summary = store.import_bundle(
        groups,
        conflict_policy=conflict_policy,
        scope_override=scope_override,
        dry_run=dry_run,
        source=source,
        peer_id=peer_id,
        workspace_id=workspace_id,
        evolution_config=evolution_config,
    )
    summary["file"] = str(Path(path).expanduser())
    summary["format_version"] = header.get("format_version")
    summary["source_plugin_version"] = header.get("plugin_version")
    summary["source_schema_version"] = header.get("schema_version")
    if parse_errors:
        summary.setdefault("errors", []).extend(
            {"record": "parse", "export_id": None, "error": error}
            for error in parse_errors
        )
    summary["ok"] = not summary.get("errors")
    return summary


__all__ = [
    "CONFLICT_POLICIES",
    "FORMAT_NAME",
    "FORMAT_VERSION",
    "OUTPUT_MODES",
    "build_metadata",
    "build_records",
    "import_export",
    "plugin_version",
    "read_export",
    "render_jsonl",
    "render_markdown",
    "write_export",
]
