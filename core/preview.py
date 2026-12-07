"""Read-only live context preview shared by the CLI and TUI.

The preview deliberately runs the real ``prefetch()`` implementation with trace
collection, using a no-worker provider instance. It does not write recall
metrics, enqueue jobs, start background workers, or mutate the database.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any


def _provider_class() -> type:
    try:
        from .. import LocalMemoryProvider  # type: ignore[attr-defined]
    except ImportError:
        root = Path(__file__).resolve().parents[1]
        name = "_local_memory_preview_provider"
        module = sys.modules.get(name)
        if module is not None and hasattr(module, "LocalMemoryProvider"):
            return module.LocalMemoryProvider  # type: ignore[no-any-return]
        spec = importlib.util.spec_from_file_location(
            name,
            root / "__init__.py",
            submodule_search_locations=[str(root)],
        )
        if spec is None or spec.loader is None:
            raise ImportError("cannot load LocalMemoryProvider for preview") from None
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
        return module.LocalMemoryProvider  # type: ignore[no-any-return]
    return LocalMemoryProvider


def preview_local_memory(
    *,
    home: str | Path,
    db_path: str | Path,
    config: dict[str, Any],
    query: str = "",
    session_id: str = "",
    scope_id: str | None = None,
    scope_ids: Any = None,
    all_scopes: bool | None = None,
    budget: int | None = None,
    historical: bool | None = None,
) -> dict[str, Any]:
    """Build a preview using the same prefetch pipeline as the live agent."""

    provider = _provider_class().for_preview(
        home=home,
        db_path=db_path,
        config=config,
        session_id=session_id,
        scope_id=scope_id,
    )
    try:
        return provider.preview_context(
            query,
            session_id=session_id,
            scope_id=scope_id,
            scope_ids=scope_ids,
            all_scopes=all_scopes,
            budget=budget,
            historical=historical,
        )
    finally:
        provider.shutdown()


def _bar(used: int, cap: int, width: int = 10) -> str:
    used = max(0, int(used))
    cap = max(1, int(cap))
    filled = min(width, max(0, round(width * used / cap)))
    return "█" * filled + "░" * (width - filled)


def _wrap_words(text: str, width: int, *, initial: str, subsequent: str) -> list[str]:
    import textwrap

    width = max(20, int(width))
    wrapped = textwrap.wrap(
        " ".join(str(text or "").split()),
        width=width,
        initial_indent=initial,
        subsequent_indent=subsequent,
        break_long_words=False,
        break_on_hyphens=False,
    )
    return wrapped or [initial.rstrip()]


def _suppress_empty_profile_headings(lines: list[str]) -> list[str]:
    """Drop category headings with no bullet beneath them."""

    kept: list[str] = []
    index = 0
    while index < len(lines):
        line = str(lines[index]).strip()
        if line and not line.startswith("- ") and line.endswith(":"):
            lookahead = index + 1
            has_bullet = False
            while lookahead < len(lines):
                candidate = str(lines[lookahead]).strip()
                if not candidate:
                    lookahead += 1
                    continue
                if candidate.startswith("- "):
                    has_bullet = True
                break
            if not has_bullet:
                index += 1
                continue
        kept.append(str(lines[index]))
        index += 1
    return kept


def format_preview(
    payload: dict[str, Any],
    *,
    width: int = 100,
    color: bool = False,
) -> str:
    """Render a human terminal preview from the structured preview payload."""

    width = max(40, int(width))
    dim = "\x1b[2m" if color else ""
    bold = "\x1b[1m" if color else ""
    heading = "\x1b[1;33m" if color else ""
    accent = "\x1b[36m" if color else ""
    reset = "\x1b[0m" if color else ""
    block = str(payload.get("block") or "")
    budget = payload.get("budget") or {}
    diag = payload.get("diagnostics") or {}
    lines = list(block.splitlines())
    safety = lines[0] if lines else ""
    body = lines[1:] if lines else []

    sections: list[tuple[str, list[str]]] = []
    current_name = ""
    current_lines: list[str] = []
    headings = {
        "Profile:": "profile",
        "Pinned User Rules:": "pinned",
        "Facts:": "facts",
        "Historical session summaries (may be outdated):": "sessions",
    }
    for line in body:
        clean = str(line).rstrip()
        if clean in headings:
            if current_name or current_lines:
                sections.append((current_name, current_lines))
            current_name = headings[clean]
            current_lines = []
        else:
            current_lines.append(clean)
    if current_name or current_lines:
        sections.append((current_name, current_lines))

    query = str(payload.get("query") or "").strip() or "(baseline profile)"
    scope_override = diag.get("scope_override")
    scope = "active/default" if scope_override is None else (str(scope_override) or "Global")
    session = str(diag.get("session_id") or "current")
    used = int(budget.get("used_chars", 0) or 0)
    cap = int(budget.get("cap_chars", 0) or 0)
    pct = (100.0 * used / cap) if cap else 0.0
    out: list[str] = []
    out.append(
        f"{bold}Local Memory preview{reset}  "
        f"{accent}{used:,} / {cap:,} chars{reset}  {pct:.1f}%"
    )
    out.append(
        f"{dim}Query:{reset} {query}   {dim}Scope:{reset} {scope}   "
        f"{dim}Session:{reset} {session}"
    )
    if safety:
        out.append(
            f"{dim}ℹ Safety preamble active ({len(safety)} chars) — "
            f"pass --raw for verbatim prompt{reset}"
        )
    else:
        out.append(f"{dim}ℹ No prefetched context (empty block){reset}")

    section_labels = {
        "profile": "PROFILE",
        "pinned": "PINNED",
        "facts": "FACTS",
        "sessions": "HISTORICAL SESSIONS",
        "evidence": "HISTORICAL EVIDENCE",
        "other": "OTHER",
    }
    for name, raw_lines in sections:
        cleaned = list(raw_lines)
        if name == "profile":
            cleaned = _suppress_empty_profile_headings(cleaned)
        cleaned = [line for line in cleaned if str(line).strip()]
        if not cleaned:
            continue
        item_count = sum(1 for line in cleaned if str(line).strip().startswith("- "))
        char_count = sum(len(str(line).rstrip()) + 1 for line in cleaned)
        label = section_labels.get(name, name.upper())
        out.append("")
        out.append(
            f"{heading}{label}{reset}  {dim}{item_count} items · "
            f"{char_count:,} chars{reset}"
        )
        for raw in cleaned:
            line = str(raw).strip()
            if not line:
                continue
            if line.startswith("- "):
                text = line[2:].strip()
                anchors = ""
                if " | Anchors: " in text:
                    text, anchors = text.split(" | Anchors: ", 1)
                out.extend(
                    _wrap_words(
                        text,
                        width,
                        initial="- ",
                        subsequent="  ",
                    )
                )
                if anchors:
                    out.extend(
                        _wrap_words(
                            "↳ anchors: " + anchors,
                            width,
                            initial="    ",
                            subsequent="      ",
                        )
                    )
            else:
                out.extend(
                    _wrap_words(
                        line,
                        width,
                        initial="  ",
                        subsequent="  ",
                    )
                )

    out.append("")
    out.append(f"{heading}Budget & diagnostics{reset}")
    section_items = sum(
        int(((payload.get("sections") or {}).get(name) or {}).get("selected_lines", 0) or 0)
        for name in ("profile", "facts", "sessions", "evidence")
    )
    section_rows = [("total", used, cap, section_items)]
    for name in ("profile", "facts", "sessions", "evidence"):
        section = (payload.get("sections") or {}).get(name) or {}
        if section:
            section_rows.append(
                (
                    name,
                    int(section.get("used_chars", 0) or 0),
                    int(section.get("cap_chars", 0) or 0),
                    int(section.get("selected_lines", 0) or 0),
                )
            )
    for name, row_used, row_cap, items in section_rows:
        badge = _bar(row_used, row_cap)
        out.append(
            f"  {name:<10} {badge}  {row_used:>6,} / {row_cap:>6,} chars"
            f"  {items:>3} items"
        )
    gate = diag.get("historical_gate") or {}
    gate_status = str(gate.get("status") or "OFF")
    out.append(
        f"  historical {gate_status:<4} {dim}{gate.get('reason', '-')}{reset}"
    )
    pool = diag.get("fact_candidates") or {}
    out.append(
        f"  fact pool  active={pool.get('active', 0)} "
        f"retired={pool.get('retired', 0)} total={pool.get('total', 0)}"
    )
    excluded = diag.get("excluded_session_ids") or []
    out.append(
        "  excluded   "
        + (", ".join(str(value) for value in excluded) if excluded else "none")
    )
    omitted = payload.get("omitted") or diag.get("omitted") or []
    if omitted:
        for item in omitted:
            out.append(
                f"  omitted    {item.get('section', '?')}: {item.get('count', 0)} "
                f"({item.get('reason', '')})"
            )
    if payload.get("empty"):
        out.append(
            f"  empty      {payload.get('empty_reason') or 'no matching context'}"
        )
    return "\n".join(out)
