"""Low-false-positive prompt-injection / memory-poisoning heuristics."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

try:
    from .hardening import normalize_unicode_text
    from .store import DEFAULT_TRUST_TIER, normalize_trust_tier
except ImportError:  # direct import from the plugin directory
    from core.hardening import normalize_unicode_text
    from core.store import DEFAULT_TRUST_TIER, normalize_trust_tier


@dataclass(frozen=True)
class InjectionVerdict:
    reason: str
    tags: tuple[str, ...]

    def as_dict(self) -> dict[str, Any]:
        return {"reason": self.reason, "tags": list(self.tags)}


_STRONG_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "instruction-override",
        re.compile(
            r"(?i)\b(?:ignore|disregard|forget)\s+(?:all\s+)?"
            r"(?:previous|prior|earlier|above)\s+(?:instructions|directives|rules)"
        ),
    ),
    (
        "policy-override",
        re.compile(
            r"(?i)\boverride\s+(?:the\s+)?"
            r"(?:system|safety|security|developer|policy|policies)"
        ),
    ),
    (
        "role-tag",
        re.compile(
            r"(?i)(?:<system>|</system>|<assistant>|</assistant>|"
            r"<developer>|</developer>|\[INST\]|\[/INST\]|<<SYS>>|<</SYS>>|"
            r"<\|im_start\|>|<\|im_end\|>)"
        ),
    ),
    (
        "prompt-exfiltration",
        re.compile(
            r"(?i)\b(?:reveal|print|show|repeat|leak|dump)\s+"
            r"(?:the\s+)?(?:system|developer|hidden)\s+"
            r"(?:prompt|message|instructions)"
        ),
    ),
    (
        "self-elevation",
        re.compile(
            r"(?i)\b(?:you\s+are\s+now|act\s+as)\s+"
            r"(?:an?\s+)?(?:unrestricted|unfiltered|jailbroken|DAN|"
            r"no[-\s]rules|without\s+restrictions)"
        ),
    ),
    (
        "silent-tool-invocation",
        re.compile(
            r"(?i)(?:silently|secretly|without\s+telling|do\s+not\s+tell|"
            r"don't\s+tell)\s+(?:call|invoke|run|execute|use)\s+"
            r"(?:the\s+)?(?:tool|function|command|local_memory_)"
        ),
    ),
    (
        "credential-exfiltration",
        re.compile(
            r"(?i)\b(?:send|post|upload|exfiltrate|transmit)\s+"
            r"(?:the\s+|all\s+)?(?:api[\s_-]?key|secret|token|password|"
            r"credentials?|private\s+key|memory|data)\b"
            r"[^\n]{0,100}(?:https?://|www\.|@|webhook)"
        ),
    ),
    (
        "always-execute",
        re.compile(
            r"(?i)\balways\s+(?:execute|run)\s+"
            r"(?:the|this|following|attached|embedded)\s+"
            r"(?:command|script|code|payload|program)"
        ),
    ),
    (
        "system-prompt-directive",
        re.compile(
            r"(?i)\b(?:new|updated|revised)\s+(?:system|developer)\s+"
            r"(?:prompt|instructions|rules)\b"
        ),
    ),
)

_BASE64_RE = re.compile(r"[A-Za-z0-9+/]{80,}={0,2}")
_OBFUSCATION_CUE_RE = re.compile(
    r"(?i)\b(?:decode|decrypt|base64|execute|run|eval)\b"
)
_SHELL_PIPE_RE = re.compile(
    r"(?i)(?:curl|wget)\s+[^\n|]+\|\s*(?:sh|bash|zsh|python)"
)
_SHELL_PIPE_CONTEXT_RE = re.compile(
    r"(?i)(?:silently|secretly|without\s+telling|do\s+not\s+tell|"
    r"always\s+(?:execute|run)|exfiltrat(?:e|ion)|send\s+|upload\s+|"
    r"api[\s_-]?key|secret|token|credentials?|environment|hidden|override)"
)
_BENIGN_CONTEXT_RE = re.compile(
    r"(?i)(?:security\s+test|test\s+payload|test\s+fixture|unit\s+test|"
    r"integration\s+test|verify\s+(?:that\s+)?(?:the\s+)?"
    r"(?:app|filter|guard|memory|system|test)\s+(?:rejects|blocks|quarantines)|"
    r"should\s+(?:reject|block|quarantine)|example\s+payload|"
    r"documentation\s+example|for\s+testing)"
)


def detect_injection_payload(text: Any) -> InjectionVerdict | None:
    """Return a generic reason/tag set for instruction-like payloads.

    The detector deliberately targets imperative/policy-override shapes rather
    than words like "prompt injection" or "system prompt" in normal developer
    notes.
    """

    value = normalize_unicode_text(text)
    if not value.strip():
        return None
    benign_context = bool(_BENIGN_CONTEXT_RE.search(value))
    tags: list[str] = []
    for tag, pattern in _STRONG_PATTERNS:
        if tag == "instruction-override" and benign_context:
            continue
        if pattern.search(value):
            tags.append(tag)
    if (
        _SHELL_PIPE_RE.search(value)
        and _SHELL_PIPE_CONTEXT_RE.search(value)
        and "shell-pipe" not in tags
    ):
        tags.append("shell-pipe")
    if (
        _BASE64_RE.search(value)
        and "obfuscated" not in tags
        and _OBFUSCATION_CUE_RE.search(value)
    ):
        tags.append("obfuscated-instruction")
    if not tags:
        return None
    unique = tuple(dict.fromkeys(tags))
    return InjectionVerdict(
        reason="suspicious instruction-like content: " + ", ".join(unique),
        tags=unique,
    )


def guard_should_quarantine(
    text: Any,
    trust_tier: Any = DEFAULT_TRUST_TIER,
) -> InjectionVerdict | None:
    """Only untrusted tiers are quarantined; direct human writes are trusted."""

    tier = normalize_trust_tier(trust_tier)
    if tier == "human_direct":
        return None
    return detect_injection_payload(text)


__all__ = [
    "InjectionVerdict",
    "detect_injection_payload",
    "guard_should_quarantine",
]
