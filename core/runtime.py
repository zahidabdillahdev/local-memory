"""Small runtime adapters for Hermes and standalone execution."""

from __future__ import annotations

import threading
from typing import Any, Callable


def _load_hermes_spawner() -> Callable[..., threading.Thread] | None:
    try:
        from agent.memory_provider import spawn_context_thread
    except ImportError:
        return None
    return spawn_context_thread if callable(spawn_context_thread) else None


def spawn_context_thread(
    target: Callable[..., Any],
    *,
    name: str | None = None,
    args: tuple[Any, ...] = (),
    kwargs: dict[str, Any] | None = None,
    daemon: bool = True,
) -> threading.Thread:
    """Spawn through Hermes's context-propagating helper when available.

    Standalone tests and non-Hermes hosts fall back to a plain daemon thread.
    The fallback keeps the same call shape so callers never need to branch.
    """
    call_kwargs = dict(kwargs or {})
    spawner = _load_hermes_spawner()
    if spawner is not None:
        try:
            return spawner(
                target,
                name=name,
                args=tuple(args),
                kwargs=call_kwargs,
                daemon=daemon,
            )
        except TypeError:
            # Older Hermes builds may not accept kwargs/daemon.
            try:
                return spawner(target, name=name, args=tuple(args))
            except TypeError:
                pass
    return threading.Thread(
        target=target,
        name=name,
        args=tuple(args),
        kwargs=call_kwargs,
        daemon=daemon,
    )


__all__ = ["spawn_context_thread"]