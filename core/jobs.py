"""Tiny SQLite-backed job worker for local-memory.

Phase 1.5 only provides the queue and worker skeleton.  Phase 2 registers the
LLM extraction handler here instead of spawning one thread per fact.
"""

from __future__ import annotations

import logging
import sqlite3
import threading
import time
from typing import Any, Callable

try:  # package import from the provider
    from .runtime import spawn_context_thread
except ImportError:  # direct import from the plugin directory
    from core.runtime import spawn_context_thread

logger = logging.getLogger(__name__)

JobHandler = Callable[[dict[str, Any], dict[str, Any]], Any]


class JobWorker:
    """Claim one queued job at a time and dispatch it to a registered handler."""

    def __init__(
        self,
        store: Any,
        *,
        poll_interval: float = 1.0,
        kinds: list[str] | None = None,
        lease_seconds: float = 300.0,
        stale_after_seconds: float = 900.0,
        heartbeat_interval: float | None = None,
        idle_max_interval: float | None = None,
    ) -> None:
        self._store = store
        self._poll_interval = max(0.05, float(poll_interval))
        self._idle_max_interval = max(
            self._poll_interval,
            float(
                idle_max_interval
                if idle_max_interval is not None
                else max(self._poll_interval * 15.0, 15.0)
            ),
        )
        self._idle_wait = self._poll_interval
        self._kinds = kinds
        self._lease_seconds = max(5.0, float(lease_seconds))
        self._stale_after_seconds = max(1.0, float(stale_after_seconds))
        configured_heartbeat = float(
            heartbeat_interval
            if heartbeat_interval is not None
            else self._lease_seconds / 3.0
        )
        safe_heartbeat = max(1.0, self._lease_seconds / 3.0)
        self._heartbeat_interval = max(
            1.0, min(configured_heartbeat, safe_heartbeat)
        )
        self._handlers: dict[str, JobHandler] = {}
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._last_reclaim = 0.0

    def register(self, kind: str, handler: JobHandler) -> None:
        self._handlers[str(kind)] = handler

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def _reclaim_if_due(self) -> None:
        now = time.monotonic()
        if now - self._last_reclaim < 60.0:
            return
        self._last_reclaim = now
        reclaim = getattr(self._store, "reclaim_stale_jobs", None)
        if reclaim is None:
            return
        try:
            reclaimed = reclaim(stale_after_seconds=self._stale_after_seconds)
            if reclaimed:
                logger.warning(
                    "local-memory: reclaimed %s stale running job(s)", reclaimed
                )
        except Exception:
            logger.warning("local-memory: stale job reclaim failed", exc_info=True)

    def _safe_update(self, method: Any, *args: Any, **kwargs: Any) -> None:
        """Finish a job without crashing when shutdown closed the store."""

        try:
            method(*args, **kwargs)
        except sqlite3.ProgrammingError:
            logger.debug(
                "local-memory: store closed while finishing job %s",
                args[0] if args else "?",
            )
        except Exception:
            logger.warning(
                "local-memory: failed to update job %s",
                args[0] if args else "?",
                exc_info=True,
            )

    def run_once(self) -> bool:
        self._reclaim_if_due()
        kinds = list(self._handlers) if self._handlers else self._kinds
        job = self._store.claim_job(kinds, lease_seconds=self._lease_seconds)
        if job is None:
            return False
        kind = str(job.get("kind") or "")
        token = str(job.get("lease_token") or "")
        handler = self._handlers.get(kind)
        if handler is None:
            self._safe_update(
                self._store.fail_job,
                job["id"],
                f"no handler registered for {kind!r}",
                lease_token=token or None,
            )
            return True

        stop_heartbeat = threading.Event()

        def heartbeat() -> None:
            while not stop_heartbeat.wait(self._heartbeat_interval):
                renew = getattr(self._store, "renew_job_lease", None)
                if renew is None:
                    return
                try:
                    if not renew(job["id"], token, lease_seconds=self._lease_seconds):
                        logger.warning(
                            "local-memory: job %s lost its lease", job["id"]
                        )
                        return
                except Exception:
                    logger.debug(
                        "local-memory: job %s lease renewal failed",
                        job["id"],
                        exc_info=True,
                    )

        heartbeat_thread = None
        if token:
            heartbeat_thread = spawn_context_thread(
                heartbeat,
                name=f"local-memory-job-{job['id']}-lease",
                daemon=True,
            )
            heartbeat_thread.start()
        try:
            handler(job.get("payload") or {}, job)
        except Exception as exc:
            logger.warning("local-memory: job %s (%s) failed: %s", job["id"], kind, exc)
            self._safe_update(
                self._store.fail_job,
                job["id"],
                str(exc),
                lease_token=token or None,
            )
        else:
            self._safe_update(
                self._store.complete_job,
                job["id"],
                lease_token=token or None,
            )
        finally:
            stop_heartbeat.set()
            if heartbeat_thread is not None:
                heartbeat_thread.join(timeout=1.0)
        return True

    def _next_idle_wait(self, worked: bool) -> float:
        """Exponential idle backoff; a claimed job resets the base poll."""

        if worked:
            self._idle_wait = self._poll_interval
        else:
            self._idle_wait = min(
                self._idle_max_interval,
                max(self._poll_interval, self._idle_wait * 2.0),
            )
        return self._idle_wait

    def run_forever(self) -> None:
        while not self._stop.is_set():
            did_work = False
            try:
                did_work = self.run_once()
            except Exception:
                logger.warning("local-memory: job worker loop failed", exc_info=True)
            wait = self._next_idle_wait(bool(did_work))
            if not did_work:
                self._stop.wait(wait)

    def start(self) -> None:
        if self.running:
            return
        self._last_reclaim = 0.0
        self._reclaim_if_due()
        self._stop.clear()
        target = self.run_forever
        self._thread = spawn_context_thread(target, name="local-memory-jobs")
        self._thread.start()

    def stop(self, timeout: float = 2.0) -> bool:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=timeout)
            if self._thread.is_alive():
                logger.warning(
                    "local-memory: job worker still running after %.1fs shutdown",
                    timeout,
                )
                return False
            self._thread = None
        return True

    def join(self, timeout: float = 2.0) -> None:
        if self._thread is not None:
            self._thread.join(timeout=timeout)
