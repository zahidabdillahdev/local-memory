"""Deterministic session cards and embedding text for local-memory.

Session cards are a compact, high-signal L1 representation inspired by
OpenViking's layered context idea. They are built without an LLM from the
session title, summary, topics, and raw events, and preserve the anchors that
generic narrative summaries tend to dilute: dates, entities, product names,
numbers, versions, preferences, decisions, and key user questions.
"""

from __future__ import annotations

import re
from typing import Any, Iterable, Sequence

MAX_CARD_CHARS = 450
MAX_INDEX_SUMMARY_CHARS = 700

_MONTH = (
    r"Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
    r"Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|"
    r"Dec(?:ember)?"
)
_DATE_MASTER_RE = re.compile(
    rf"\b(?:\d{{4}}[-/]\d{{1,2}}[-/]\d{{1,2}}"
    rf"(?:[ T]\d{{1,2}}:\d{{2}}(?::\d{{2}})?)?"
    rf"|\d{{1,2}}[-/]\d{{1,2}}[-/]\d{{2,4}}"
    rf"|(?:{_MONTH})\s+\d{{1,2}}(?:,\s*\d{{4}})?"
    rf"|\d{{1,2}}\s+(?:{_MONTH})(?:\s+\d{{4}})?"
    rf"|(?:19|20)\d{{2}}"
    rf"|(?<![\d+\-])\d{{1,2}}:\d{{2}}(?::\d{{2}})?(?!\d))\b",
    re.IGNORECASE,
)
_VERSION_RE = re.compile(r"\bv?\d+\.\d+(?:\.\d+)*\b", re.IGNORECASE)
_MONEY_RE = re.compile(r"(?:\$|\u20ac|\u00a3|\u00a5)\s?\d+(?:[.,]\d+)*")
_UNIT_NUMBER_RE = re.compile(
    r"\b\d+(?:[.,]\d+)*\s?(?:%|percent|kg|mg|km|cm|mm|gb|mb|tb|kb|"
    r"usd|eur|idr|dollars?|years?|months?|weeks?|days?|hours?|minutes?|"
    r"seconds?)\b",
    re.IGNORECASE,
)
_NUMBER_RE = re.compile(r"\b\d+(?:[.,]\d+)*\b")
_CAPITALIZED_RE = re.compile(r"\b[A-Z][A-Za-z0-9+#._-]{1,}\b")
_ACRONYM_RE = re.compile(r"\b[A-Z][A-Z0-9+#._-]{1,7}\b")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")
_PREFERENCE_RE = re.compile(
    r"\b(?:prefer|prefers|preferred|like|likes|love|hate|want|wants|need|"
    r"needs|decide|decided|choose|chose|switch|switched|use|uses|using|"
    r"must|always|never|only|plan to|going to|will use|don't|do not|stop|"
    r"avoid|suka|tidak suka|pakai|pindah|ganti|pilih|mau|harus|jangan|"
    r"selalu|hanya|hindari|putuskan)\b",
    re.IGNORECASE,
)
_COMMON_STARTS = frozenset(
    """
    a an the i you he she we they my your his her our their this that these
    those what when where who whom whose which why how whether do does did is
    are was were be been being can could should would will shall may might must
    if in on at for from to of and or but with without about after before
    between during under over again also so then there here please thanks
    hello hi hey yes no not yes no okay ok just very really much many more
    most some any all both each every either neither one two first last next
    good great new old database budget project session user assistant question
    answer today tomorrow yesterday monday tuesday wednesday thursday friday
    saturday sunday january february march april may june july august
    september october november december
    """.split()
)
_PRODUCT_HINTS = frozenset(
    """
    ai api aws azure claude css cuda deepseek docker firebase gemini gcp git
    github gitlab graphql hermes homebrew html huggingface javascript json
    kubernetes linux llama llm macos mps mongodb mysql netlify nextjs nosql
    openai openviking postgresql postgres python pytorch qwen qwen3 rag react
    redis rest sdk sql sqlite supabase tensorflow toml typescript ubuntu vercel
    vim vscode vue yaml zed
    """.split()
)


def _clip(text: Any, limit: int) -> str:
    value = " ".join(str(text or "").replace("\n", " ").split())
    if len(value) <= limit:
        return value
    return value[: max(0, limit - 3)].rstrip() + "..."


def _add_unique(target: list[str], seen: set[str], value: str, limit: int) -> None:
    value = _clip(value, 120)
    key = value.lower()
    if not value or key in seen:
        return
    seen.add(key)
    target.append(value)
    if len(target) > limit:
        del target[limit:]


def _event_parts(events: Iterable[Any] | None) -> tuple[list[str], list[str], list[str]]:
    user_texts: list[str] = []
    all_texts: list[str] = []
    timestamps: list[str] = []
    for event in events or []:
        if isinstance(event, dict):
            role = str(event.get("role") or "").lower()
            content = event.get("content")
            if content is None:
                content = event.get("text")
            created = event.get("created_at") or event.get("timestamp") or ""
        else:
            role = ""
            content = event
            created = ""
        text = str(content or "").strip()
        if text:
            all_texts.append(text)
            if role == "user":
                user_texts.append(text)
        if created:
            timestamps.append(str(created))
    return user_texts, all_texts, timestamps


def _extract_dates(texts: Sequence[str], timestamps: Sequence[str]) -> list[str]:
    found: list[str] = []
    seen: set[str] = set()
    for text in list(timestamps) + list(texts):
        for match in _DATE_MASTER_RE.finditer(text):
            _add_unique(found, seen, match.group(0), 8)
    return found[:6]


def _extract_entities(texts: Sequence[str]) -> list[str]:
    found: list[str] = []
    seen: set[str] = set()
    for text in texts:
        for match in _CAPITALIZED_RE.finditer(text):
            token = match.group(0)
            if token.lower() in _COMMON_STARTS:
                continue
            _add_unique(found, seen, token, 14)
        for match in _ACRONYM_RE.finditer(text):
            token = match.group(0)
            if token.lower() in _COMMON_STARTS:
                continue
            _add_unique(found, seen, token, 14)
        lowered = text.lower()
        for word in re.findall(r"[a-z0-9+#._-]+", lowered):
            if word in _PRODUCT_HINTS:
                _add_unique(found, seen, word, 14)
    return found[:12]


def _extract_numbers(texts: Sequence[str]) -> list[str]:
    found: list[str] = []
    seen: set[str] = set()
    for text in texts:
        occupied: list[tuple[int, int]] = [
            match.span() for match in _DATE_MASTER_RE.finditer(text)
        ]
        for pattern in (_MONEY_RE, _VERSION_RE, _UNIT_NUMBER_RE):
            for match in pattern.finditer(text):
                occupied.append(match.span())
                _add_unique(found, seen, match.group(0), 10)
        for match in _NUMBER_RE.finditer(text):
            start, end = match.span()
            if any(start >= left and end <= right for left, right in occupied):
                continue
            value = match.group(0)
            if len(value) < 2 and not value.isdigit():
                continue
            _add_unique(found, seen, value, 10)
    return found[:8]


def _extract_preferences(user_texts: Sequence[str]) -> list[str]:
    found: list[str] = []
    seen: set[str] = set()
    for text in user_texts:
        for sentence in _SENTENCE_SPLIT_RE.split(text):
            sentence = sentence.strip()
            if len(sentence) < 8 or "?" in sentence:
                continue
            if _PREFERENCE_RE.search(sentence):
                _add_unique(found, seen, _clip(sentence, 90), 4)
    return found[:2]


def _extract_questions(user_texts: Sequence[str]) -> list[str]:
    found: list[str] = []
    seen: set[str] = set()
    for text in user_texts:
        for sentence in _SENTENCE_SPLIT_RE.split(text):
            sentence = sentence.strip()
            if "?" in sentence and len(sentence) >= 8:
                _add_unique(found, seen, _clip(sentence, 90), 4)
    if not found:
        for text in user_texts:
            if len(text.strip()) >= 12:
                _add_unique(found, seen, _clip(text, 90), 2)
                break
    return found[:2]


def _segment(label: str, items: Sequence[str], limit: int) -> str:
    if not items:
        return ""
    return _clip(f"{label}: " + ", ".join(items), limit)


def build_session_card(
    *,
    title: str = "",
    summary: str = "",
    topics: str = "",
    events: Iterable[Any] | None = None,
    max_chars: int = MAX_CARD_CHARS,
) -> str:
    """Build a deterministic, high-density session card (no LLM calls)."""
    user_texts, all_texts, timestamps = _event_parts(events)
    source_texts = [str(title or ""), str(summary or ""), str(topics or "")]
    source_texts += all_texts
    dates = _extract_dates(source_texts, timestamps)
    entities = _extract_entities(source_texts)
    numbers = _extract_numbers(source_texts)
    preferences = _extract_preferences(user_texts)
    questions = _extract_questions(user_texts)

    # Priority order keeps concrete anchors even when the card is clipped.
    segments = [
        _segment("Dates", dates, 120),
        _segment("Entities", entities, 150),
        _segment("Numbers", numbers, 100),
        _segment("Prefs", preferences, 110),
        _segment("Q", questions, 110),
    ]
    card = " | ".join(segment for segment in segments if segment)
    if len(card) <= max_chars:
        return card
    # Drop lower-priority segments before truncating concrete anchors.
    kept = [segment for segment in segments[:3] if segment]
    card = " | ".join(kept)
    for segment in segments[3:]:
        if not segment:
            continue
        candidate = f"{card} | {segment}" if card else segment
        if len(candidate) <= max_chars:
            card = candidate
        else:
            break
    if len(card) <= max_chars:
        return card
    return card[: max_chars - 3].rstrip() + "..."


def build_session_index_text(
    title: str = "", card: str = "", summary: str = ""
) -> str:
    """Return the exact text embedded for a session summary.

    Title and card come first so the local Qwen3 embedding window sees dense
    entities/dates/facts before the more generic narrative summary.
    """
    parts = [
        str(title or "").strip(),
        str(card or "").strip(),
        _clip(summary, MAX_INDEX_SUMMARY_CHARS),
    ]
    return "\n".join(part for part in parts if part)


__all__ = [
    "MAX_CARD_CHARS",
    "MAX_INDEX_SUMMARY_CHARS",
    "build_session_card",
    "build_session_index_text",
]