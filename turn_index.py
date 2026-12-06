"""Deterministic selective turn chunking for the schema 12 turn index.

Only substantive raw turns are indexed. Checkpoint snapshots, compressed
summaries, trivial acknowledgements, and obvious tool/log dumps are skipped.
Chunking is bounded so a single long turn can never create unbounded storage
or embedding work.
"""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any, Mapping

MIN_TURN_CHARS = 30
TARGET_CHUNK_CHARS = 700
HARD_CHUNK_CHARS = 900
CHUNK_OVERLAP_CHARS = 100
MAX_CHUNKS_PER_TURN = 3

_TRIVIAL = frozenset(
    """
    ok okay okey okays okay thanks thank you thx ty sip siap mantap baik iya ya
    yes yeah yep no nope nope sure got it noted cool nice great done next lgtm
    k makasih terima kasih sama-sama sama2 welcome halo hai hello hi hey
    """.split()
)
_GREETING_RE = re.compile(
    r"^(?:halo|hai|hello|hi|hey|ok|okay|sip|siap|mantap|baik|thanks|"
    r"thank you|terima kasih|makasih|yes|no|ya|tidak|gak|nggak)[\s!.,?]*$",
    re.IGNORECASE,
)
_LOG_LINE_RE = re.compile(
    r"^\s*(?:DEBUG|INFO|WARN(?:ING)?|ERROR|TRACE|FATAL)\b"
    r"|^\s*File \"[^\"]+\", line \d+"
    r"|^\s*at [\w.$]+\([^)]*\)"
)
_JSON_NOISE_KEYS = (
    '"stdout"',
    '"stderr"',
    '"exit_code"',
    '"traceback"',
    '"tool_calls"',
    '"diagnostics"',
)


def _content_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _is_compressed_summary(message: Mapping[str, Any]) -> bool:
    for key in (
        "_compressed_summary",
        "compressed_summary",
        "is_compressed_summary",
    ):
        if message.get(key):
            return True
    if str(message.get("type") or "").lower() in {
        "compressed_summary",
        "compression_summary",
    }:
        return True
    metadata = message.get("metadata")
    if isinstance(metadata, str):
        try:
            metadata = json.loads(metadata)
        except (TypeError, ValueError):
            metadata = None
    if isinstance(metadata, dict):
        for key in (
            "_compressed_summary",
            "compressed_summary",
            "is_compressed_summary",
        ):
            if metadata.get(key):
                return True
        if str(metadata.get("type") or "").lower() in {
            "compressed_summary",
            "compression_summary",
        }:
            return True
    return False


def _looks_like_tool_dump(text: str) -> bool:
    stripped = text.lstrip()
    lowered = text.lower()
    if (
        len(text) >= 200
        and stripped[:1] in {"{", "["}
        and any(key in lowered[:2000] for key in _JSON_NOISE_KEYS)
    ):
        return True
    if "traceback (most recent call last)" in lowered:
        return True
    lines = text.splitlines()
    if len(lines) >= 12:
        log_lines = sum(1 for line in lines if _LOG_LINE_RE.match(line))
        if log_lines / max(1, len(lines)) > 0.60:
            return True
    return False


def is_indexable_turn(event: Mapping[str, Any]) -> bool:
    """Return True only for substantive, raw turn events."""
    if not isinstance(event, Mapping):
        return False
    if str(event.get("source", "turn") or "turn") != "turn":
        return False
    if _is_compressed_summary(event):
        return False
    role = str(event.get("role") or "").lower()
    if role not in {"user", "assistant"}:
        return False
    content = event.get("content")
    if content is None:
        content = event.get("text")
    text = str(content or "").strip()
    if len(text) < MIN_TURN_CHARS:
        return False
    normalized = re.sub(r"[^\w\s]", "", text.lower()).strip()
    if normalized in _TRIVIAL or _GREETING_RE.match(text):
        return False
    if _looks_like_tool_dump(text):
        return False
    return True


def _boundary_end(text: str, start: int, target_end: int, hard_end: int) -> int:
    """Find a sentence/paragraph boundary inside the allowed window."""
    minimum = start + max(1, int((target_end - start) * 0.55))
    best = -1
    for marker in ("\n\n", "\n", ". ", "! ", "? ", "; ", ", ", " "):
        position = text.rfind(marker, minimum, hard_end)
        if position > best:
            best = position + len(marker)
    if best <= start:
        return target_end
    return min(best, hard_end)


def chunk_turn_content(
    content: str,
    *,
    target: int = TARGET_CHUNK_CHARS,
    hard_cap: int = HARD_CHUNK_CHARS,
    overlap: int = CHUNK_OVERLAP_CHARS,
    max_chunks: int = MAX_CHUNKS_PER_TURN,
) -> list[str]:
    """Split one turn into bounded, slightly overlapping chunks."""
    text = str(content or "").strip()
    if not text:
        return []
    target = max(200, int(target))
    hard_cap = max(target, int(hard_cap))
    overlap = max(0, min(int(overlap), target // 2))
    max_chunks = max(1, int(max_chunks))
    if len(text) <= hard_cap:
        return [text]
    chunks: list[str] = []
    start = 0
    while start < len(text) and len(chunks) < max_chunks:
        remaining = len(text) - start
        if remaining <= hard_cap:
            chunk = text[start:].strip()
            if chunk:
                chunks.append(chunk)
            break
        target_end = min(len(text), start + target)
        hard_end = min(len(text), start + hard_cap)
        end = _boundary_end(text, start, target_end, hard_end)
        if end <= start:
            end = target_end
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        next_start = max(start + 1, end - overlap)
        if next_start < len(text) and not text[next_start].isspace():
            space = text.rfind(" ", start, next_start)
            if space > start:
                next_start = space + 1
        start = next_start
    return [chunk[:hard_cap] for chunk in chunks if chunk.strip()]


def build_event_chunks(event: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Build chunk rows for one event, or return [] when it is not indexable."""
    if not is_indexable_turn(event):
        return []
    try:
        event_id = int(event.get("id") or event.get("event_id") or 0)
    except (TypeError, ValueError):
        return []
    if event_id <= 0:
        return []
    content = event.get("content")
    if content is None:
        content = event.get("text")
    chunks = chunk_turn_content(str(content or ""))
    session_id = str(event.get("session_id") or "")
    role = str(event.get("role") or "").lower()
    created_at = str(event.get("created_at") or "")
    return [
        {
            "event_id": event_id,
            "session_id": session_id,
            "chunk_index": index,
            "role": role,
            "content": chunk,
            "created_at": created_at,
            "content_hash": _content_hash(chunk),
        }
        for index, chunk in enumerate(chunks)
    ]


__all__ = [
    "CHUNK_OVERLAP_CHARS",
    "HARD_CHUNK_CHARS",
    "MAX_CHUNKS_PER_TURN",
    "MIN_TURN_CHARS",
    "TARGET_CHUNK_CHARS",
    "build_event_chunks",
    "chunk_turn_content",
    "is_indexable_turn",
]