"""Conservative durable-fact capture from user turns.

The extractor is deliberately narrow. It only recognizes explicit memory
requests and a small set of durable preference, decision, project, and tool
patterns. Questions, conditionals, secrets, and short acknowledgements are
ignored.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional

try:
    from .store import (
        looks_like_secret,
        normalize_text,
        redact_secrets,
        redacted_text_has_content,
    )
except ImportError:
    from core.store import (
        looks_like_secret,
        normalize_text,
        redact_secrets,
        redacted_text_has_content,
    )

MAX_CAPTURE_CHARS = 1200
MAX_CANDIDATES = 2

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+|[;]+")
_FILLER_RE = re.compile(
    r"(?i)^(?:oh\s+iya|btw|jadi|dan|tapi|nah|well|so)\s*[,:\-]?\s*"
)
_EXPLICIT_RE = re.compile(
    r"(?is)^(?:tolong|please|pls)?\s*"
    r"(?:ingat(?:kan)?|catat(?:kan)?|jangan\s+lupa|remember|note(?:\s+that)?|"
    r"keep\s+in\s+mind)\s*(?:ya|bahwa|that|:|-|,)?\s*(.+)$"
)
_QUESTION_START_RE = re.compile(
    r"(?i)^(?:apakah|apa|kapan|dimana|di\s+mana|siapa|mengapa|kenapa|"
    r"bagaimana|gimana|bisakah|bisa|maukah|should|what|when|where|how|why|"
    r"can|could|do|does|did|is|are|will)\b"
)
_CONDITIONAL_START_RE = re.compile(
    r"(?i)^(?:kalau|jika|seandainya|andai|if|when|unless)\b"
)
_PREFERENCE_RE = re.compile(
    r"(?i)\b(?:aku|saya|i)\s+(?:(?:lebih|paling|sangat)\s+)?"
    r"(?:suka|prefer|favorit|senang|benci|tidak\s+suka|gak\s+suka|"
    r"nggak\s+suka)\b"
)
_PREFERENCE_ALT_RE = re.compile(
    r"(?i)\b(?:prefer|preference|favorit|favourite|favorite|my\s+favorite)\b"
)
_ALWAYS_RE = re.compile(
    r"(?i)\b(?:aku|saya|i)\s+(?:selalu|always|never|tidak\s+pernah)\b"
)
_CONSTRAINT_RE = re.compile(
    r"(?i)\b(?:jangan|tidak\s+boleh|never|do\s+not|don't)\b"
)
_PERSONAL_CONSTRAINT_RE = re.compile(
    r"(?i)\b(?:aku|saya|i|me|my|nama(?:ku|nya)?|panggil(?:kan|lah)?|"
    r"sebut(?:kan|lah)?|bahasa|language|gaya|style|tone|nada|emoji|"
    r"singkat|concise|ringkas|formal|casual|santai|detail(?:nya)?|"
    r"ramah|friendly|verbos(?:e)?|jawab(?:an)?|reply|respons(?:e)?)\b"
)
_DECISION_RE = re.compile(
    r"(?i)\b(?:keputusan|decision|mulai\s+sekarang|from\s+now\s+on|resmi|"
    r"deal|setuju|aku\s+pilih|i\s+choose|kita\s+pilih|we\s+decided)\b"
)
_PROJECT_RE = re.compile(
    r"(?i)\b(?:proyek|project|kerja\s+di|bekerja\s+di|client|klien|"
    r"deadline|target)\b"
)
_TOOL_RE = re.compile(
    r"(?i)\b(?:aku|saya|i)\s+(?:pakai|memakai|menggunakan|use|install|"
    r"setup|pindah\s+ke)\b"
)
_LOCATION_RE = re.compile(
    r"(?i)\b(?:aku|saya|i)\s+(?:tinggal|berdomisili|based)\b"
)
_META_INSTRUCTION_RE = re.compile(
    r"(?i)(?:\b(?:jangan|tidak\s+boleh|do\s+not|don't)\s+"
    r"(?:panggil|memanggil|gunakan|pakai|use|call)\s+"
    r"(?:tool|tools|fungsi|function)\b|"
    r"\b(?:cuma|hanya)\s+daftar\s+nama\b|"
    r"\bsebutkan\s+nama\s+semua\s+tool\b)"
)


@dataclass(frozen=True)
class CaptureCandidate:
    text: str
    category: str
    confidence: float
    reason: str


def _classify(text: str) -> tuple[Optional[str], float, str]:
    if _PREFERENCE_RE.search(text) or _PREFERENCE_ALT_RE.search(text):
        return "user_pref", 0.9, "preference"
    if _ALWAYS_RE.search(text):
        return "user_pref", 0.85, "always-never"
    if _CONSTRAINT_RE.search(text):
        if _PERSONAL_CONSTRAINT_RE.search(text):
            return "user_pref", 0.88, "preference-constraint"
        return "decision", 0.85, "constraint"
    if _DECISION_RE.search(text):
        return "decision", 0.88, "decision"
    if _PROJECT_RE.search(text):
        return "project", 0.8, "project"
    if _TOOL_RE.search(text):
        return "tool", 0.75, "tool"
    if _LOCATION_RE.search(text):
        return "general", 0.75, "location"
    return None, 0.0, ""


def _clean_sentence(value: str) -> str:
    text = normalize_text(value).strip()
    text = _FILLER_RE.sub("", text)
    return text.strip(" ,.;:-")


def _is_question(value: str) -> bool:
    return "?" in value or bool(_QUESTION_START_RE.match(value))


def _is_conditional(value: str) -> bool:
    return bool(_CONDITIONAL_START_RE.match(value))


def extract_candidates(
    content: str, *, max_candidates: int = MAX_CANDIDATES
) -> list[CaptureCandidate]:
    clean = normalize_text(content)
    if not clean or len(clean) < 10 or len(clean) > MAX_CAPTURE_CHARS:
        return []

    candidates: list[CaptureCandidate] = []
    for raw_sentence in _SENTENCE_SPLIT_RE.split(clean):
        sentence = _clean_sentence(raw_sentence)
        if len(sentence) < 8 or _is_question(sentence):
            continue
        if _META_INSTRUCTION_RE.search(sentence):
            continue

        explicit = _EXPLICIT_RE.match(sentence)
        if explicit is not None:
            fact = _clean_sentence(explicit.group(1))
            if not fact or _is_question(fact) or _is_conditional(fact):
                continue
            category, confidence, reason = _classify(fact)
            if category is None:
                category, confidence, reason = "general", 0.9, "explicit"
            else:
                confidence = max(confidence, 0.9)
                reason = f"explicit-{reason}"
        else:
            if _is_conditional(sentence):
                continue
            category, confidence, reason = _classify(sentence)
            if category is None:
                continue
            fact = sentence

        fact = redact_secrets(fact)
        if not redacted_text_has_content(fact):
            continue
        if looks_like_secret(fact):
            continue
        if len(fact) > MAX_CAPTURE_CHARS:
            continue
        candidates.append(
            CaptureCandidate(
                text=fact,
                category=category,
                confidence=confidence,
                reason=reason,
            )
        )
        if len(candidates) >= max_candidates:
            break
    return candidates
