"""Import approved built-in MEMORY.md / USER.md entries into local-memory."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Iterable

try:
    from .store import redact_for_storage
except ImportError:
    from core.store import redact_for_storage

logger = logging.getLogger(__name__)

SOURCE = "builtin-import"


def _split_file(path: Path) -> list[str]:
    try:
        raw = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return []
    return [part.strip() for part in raw.split("\n§\n") if part.strip()]


def load_builtin_entries() -> dict[str, list[str]]:
    """Read the live built-in store; fall back to the two files."""
    try:
        from tools.memory_tool import load_on_disk_store

        store = load_on_disk_store()
        return {
            "memory": [str(item).strip() for item in store.memory_entries if str(item).strip()],
            "user": [str(item).strip() for item in store.user_entries if str(item).strip()],
        }
    except Exception as exc:
        logger.debug("local-memory: built-in store unavailable, reading files: %s", exc)
    try:
        from hermes_constants import get_hermes_home

        memories = Path(get_hermes_home()) / "memories"
    except Exception as exc:
        logger.debug("local-memory: Hermes home unavailable for built-ins: %s", exc)
        return {"memory": [], "user": []}
    return {
        "memory": _split_file(memories / "MEMORY.md"),
        "user": _split_file(memories / "USER.md"),
    }


def import_builtin_memories(
    store: Any,
    *,
    peer_id: str = "local-user",
    workspace_id: str = "hermes",
    scope_id: str = "",
    entries: dict[str, Iterable[str]] | None = None,
    dry_run: bool = False,
    embed_fact: Any = None,
    duplicate_check: Any = None,
) -> dict[str, Any]:
    """Import approved built-in entries, skipping duplicates and blocked text."""
    source = entries if entries is not None else load_builtin_entries()
    imported = 0
    skipped = 0
    rejected = 0
    details: list[dict[str, Any]] = []

    for target, target_entries in source.items():
        category = "user_pref" if target == "user" else "general"
        importance = 0.8 if target == "user" else 0.7
        for raw in target_entries:
            if str(raw or "").strip().startswith("[BLOCKED:"):
                rejected += 1
                continue
            try:
                text = redact_for_storage(raw, field="fact text")
            except ValueError:
                rejected += 1
                continue
            if not text:
                rejected += 1
                continue
            duplicate_id = (
                duplicate_check(text, peer_id)
                if duplicate_check is not None
                else None
            )
            if duplicate_id is not None or store.find_similar_fact(
                text,
                threshold=0.8,
                peer_id=peer_id,
                workspace_id=workspace_id,
                scope_id=scope_id,
            ):
                skipped += 1
                details.append({"target": target, "status": "duplicate", "text": text[:160]})
                continue
            if dry_run:
                imported += 1
                details.append({"target": target, "status": "would_import", "text": text[:160]})
                continue
            try:
                result = store.add_fact(
                    text,
                    category=category,
                    importance=importance,
                    confidence=0.9,
                    trust=0.9,
                    source=SOURCE,
                    peer_id=peer_id,
                    workspace_id=workspace_id,
                    scope_id=scope_id,
                    trust_tier="external_tool",
                )
            except ValueError as exc:
                rejected += 1
                details.append(
                    {"target": target, "status": "rejected", "error": str(exc), "text": text[:160]}
                )
                continue
            if str(result.get("status") or "") == "quarantined":
                rejected += 1
                details.append(
                    {
                        "target": target,
                        "status": "quarantined",
                        "observation_id": result.get("observation_id"),
                        "quarantine_reason": result.get("quarantine_reason"),
                        "text": text[:160],
                    }
                )
                continue
            imported += 1
            details.append(
                {
                    "target": target,
                    "status": result.get("status", "created"),
                    "fact_id": result.get("id"),
                    "trust_tier": result.get("trust_tier"),
                    "text": text[:160],
                }
            )
            if embed_fact is not None and result.get("id") is not None:
                embed_fact(int(result["id"]), result.get("text") or text)

    return {
        "status": "dry_run" if dry_run else "ok",
        "imported": imported,
        "skipped": skipped,
        "rejected": rejected,
        "details": details,
    }
