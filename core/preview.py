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
