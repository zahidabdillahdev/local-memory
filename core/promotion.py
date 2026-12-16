"""Promote an approved local-memory fact into built-in MEMORY.md / USER.md.

Hermes's public plugin API does not expose a writer for the built-in memory
store.  The one private core seam in this plugin is therefore isolated here:
``tools.memory_tool`` is loaded lazily and used only to preserve the built-in
write-approval and character-limit gates.  Keep this adapter minimal and
replace it with the public write seam as soon as Hermes publishes one.
"""

from __future__ import annotations

import importlib
import json
import logging
from typing import Any

logger = logging.getLogger(__name__)


def _memory_tool_module() -> Any:
    """Load the built-in memory tool lazily.

    Keeping this dynamic avoids a hard import at plugin load time, so
    local-memory still starts when built-in memory is disabled or the Hermes
    core moves the module.  This is the documented private-seam bridge; no
    other module may import ``tools.memory_tool``.
    """

    return importlib.import_module("tools.memory_tool")


def promotion_available() -> bool:
    try:
        module = _memory_tool_module()
        return hasattr(module, "load_on_disk_store") and hasattr(module, "memory_tool")
    except Exception:
        return False


def target_for_fact(fact: dict[str, Any], requested: str = "auto") -> str:
    target = str(requested or "auto").lower()
    if target in {"memory", "user"}:
        return target
    if str(fact.get("category") or "") == "user_pref":
        return "user"
    return "memory"


def promote_fact_to_builtin(
    fact: dict[str, Any], *, target: str = "auto"
) -> dict[str, Any]:
    """Use Hermes's built-in memory tool so write_approval and char limits apply."""
    text = str(fact.get("text") or "").strip()
    if not text:
        return {"success": False, "error": "fact text is empty"}
    if str(fact.get("source") or "") == "builtin-memory":
        return {
            "success": False,
            "error": "fact is already mirrored from built-in memory",
        }
    chosen = target_for_fact(fact, target)
    try:
        module = _memory_tool_module()
        load_on_disk_store = module.load_on_disk_store
        memory_tool = module.memory_tool

        store = load_on_disk_store()
        raw = memory_tool(
            action="add",
            target=chosen,
            content=text,
            store=store,
        )
        try:
            result = json.loads(raw)
        except (TypeError, ValueError):
            result = {"success": False, "error": str(raw)[:500]}
        result.setdefault("target", chosen)
        return result
    except Exception as exc:
        logger.warning("local-memory: promote to built-in failed: %s", exc)
        return {"success": False, "error": str(exc)}
