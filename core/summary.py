"""Session summary helpers for local-memory.

The heuristic path is deterministic and works offline. The optional LLM path
uses Hermes's auxiliary client when the provider is running inside Hermes; if it
fails, the provider records a heuristic summary instead.
"""

from __future__ import annotations

import re
from collections import Counter
from typing import Any, Sequence

try:  # package import from the provider
    from .store import _message_text, normalize_text, query_terms, redact_secrets
except ImportError:  # direct import from the plugin directory
    from core.store import _message_text, normalize_text, query_terms, redact_secrets

_MAX_SUMMARY_CHARS = 1400
_MAX_LINE_CHARS = 220
_MAX_TOPICS = 8
_MAX_TRANSCRIPT_CHARS = 12000

_GREETING_RE = re.compile(
    r"^(halo|hai|hey|hi|hello|pagi|siang|malam|selamat|thanks|terima kasih|ok|oke|mantap)[\s!.,?]*$",
    re.IGNORECASE,
)
_CONTEXT_NOISE_RE = re.compile(
    r"^\[(CONTEXT COMPACTION|STILL IN PROGRESS)",
    re.IGNORECASE,
)
_DECISION_RE = re.compile(
    r"\b(pakai|pindah|ganti|hapus|simpan|install|setup|aktif|matikan|buat|"
    r"fix|commit|deploy|backfill|ingat|jangan|set|konfigurasi|restart)\b",
    re.IGNORECASE,
)


def _clip(text: str, limit: int) -> str:
    text = " ".join(str(text or "").replace("\n", " ").split())
    if len(text) <= limit:
        return text
    return text[: max(0, limit - 3)].rstrip() + "..."


def clean_messages(messages: Sequence[dict[str, Any]]) -> list[dict[str, str]]:
    """Return redacted user/assistant text messages in order."""
    clean: list[dict[str, str]] = []
    for message in messages or []:
        if not isinstance(message, dict):
            continue
        role = str(message.get("role") or "").strip().lower()
        if role not in {"user", "assistant"}:
            continue
        text = redact_secrets(normalize_text(_message_text(message.get("content"))))
        if not text.strip() or _CONTEXT_NOISE_RE.match(text):
            continue
        clean.append({"role": role, "content": text})
    return clean


def title_from_messages(messages: Sequence[dict[str, Any]], limit: int = 80) -> str:
    clean = clean_messages(messages)
    for message in clean:
        if message["role"] != "user":
            continue
        text = message["content"]
        if len(text) >= 8 and not _GREETING_RE.match(text):
            return _clip(text, limit)
    return ""


def build_summary(
    messages: Sequence[dict[str, Any]],
    *,
    title: str = "",
    max_chars: int = _MAX_SUMMARY_CHARS,
) -> tuple[str, str]:
    """Build a compact extractive summary and topic list.

    Returns ``(summary, topics)``. This deliberately does not invent decisions;
    it only quotes the first and last meaningful user messages and messages that
    contain explicit action words.
    """
    clean = clean_messages(messages)
    user_texts = [m["content"] for m in clean if m["role"] == "user"]
    meaningful = [
        text
        for text in user_texts
        if len(text) >= 12 and not _GREETING_RE.match(text)
    ]

    counts: Counter[str] = Counter()
    for text in user_texts or [m["content"] for m in clean]:
        for term in query_terms(text, limit=40):
            counts[term] += 1
    topics = [term for term, _ in counts.most_common(_MAX_TOPICS)]

    first = meaningful[0] if meaningful else (user_texts[0] if user_texts else "")
    last = meaningful[-1] if meaningful else (user_texts[-1] if user_texts else "")

    decisions: list[str] = []
    for text in reversed(meaningful):
        if _DECISION_RE.search(text):
            decisions.append(text)
        if len(decisions) >= 2:
            break
    decisions.reverse()

    lines: list[str] = []
    if title:
        lines.append(f"Sesi: {_clip(title, 120)}")
    if topics:
        lines.append(f"Topik: {', '.join(topics)}")
    if first:
        lines.append(f"Awal: {_clip(first, _MAX_LINE_CHARS)}")
    if decisions:
        lines.append(
            "Keputusan: "
            + " | ".join(_clip(item, 150) for item in decisions)
        )
    if last and last != first:
        lines.append(f"Terakhir: {_clip(last, _MAX_LINE_CHARS)}")
    if not lines:
        return "", " ".join(topics)

    summary = "\n".join(lines)[:max_chars]
    return summary, " ".join(topics)


def transcript_for_llm(
    messages: Sequence[dict[str, Any]],
    *,
    max_chars: int = _MAX_TRANSCRIPT_CHARS,
) -> str:
    """Keep the opening context and the most recent turns for a bounded prompt."""
    clean = clean_messages(messages)
    if not clean:
        return ""
    if len(clean) <= 24:
        selected = clean
    else:
        head_count = min(2, len(clean) - 24)
        selected = clean[:head_count] + clean[-24:]
    rendered = [f"{m['role'].upper()}: {m['content']}" for m in selected]
    text = "\n\n".join(rendered)
    if len(text) <= max_chars:
        return text
    return text[-max_chars:]


def summarize_with_llm(
    messages: Sequence[dict[str, Any]],
    *,
    llm: Any,
    timeout: float = 20.0,
    task: str = "local_memory_summary",
) -> str:
    """Ask the plugin LLM surface for a short Indonesian summary.

    ``llm`` is the official ``ctx.llm`` object. Raises on config/provider
    failure so the caller can log it and use the deterministic summary instead
    of silently losing the session.
    """
    if llm is None:
        raise RuntimeError("session summary LLM is not available")
    transcript = transcript_for_llm(messages)
    if not transcript:
        return ""

    prompt = (
        "Ringkas sesi Hermes berikut dalam bahasa Indonesia, 3-5 baris, "
        "fokus pada topik utama, keputusan, preferensi atau fakta durable, "
        "dan pekerjaan yang belum selesai. Jangan mengarang. Jangan menyimpan "
        "rahasia. Gunakan tanda hubung biasa, bukan em dash. Balas hanya "
        "ringkasan, tanpa pembuka.\n\n"
        "TRANSCRIPT:\n"
        f"{transcript}"
    )
    response = llm.complete(
        messages=[{"role": "user", "content": prompt}],
        max_tokens=350,
        temperature=0,
        timeout=timeout,
        task=task,
        purpose="local-memory.session-summary",
    )
    content = response.text
    if isinstance(content, list):
        content = " ".join(
            str(part.get("text") if isinstance(part, dict) else part)
            for part in content
        )
    text = redact_secrets(normalize_text(content))
    if not text:
        raise ValueError("summary model returned an empty response")
    return text[:_MAX_SUMMARY_CHARS]
