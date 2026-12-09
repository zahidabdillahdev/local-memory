"""Display-time PII redaction for exports and log records.

Nothing in this module is called on the storage path. Facts keep their original
text in SQLite; only opt-in export output and log handlers may apply these
patterns.
"""

from __future__ import annotations

import logging
import re
from contextlib import contextmanager
from typing import Any, Iterator

_EMAIL_RE = re.compile(r"(?i)\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b")
_IPV4_RE = re.compile(
    r"(?<![\w.])(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}"
    r"(?:25[0-5]|2[0-4]\d|1?\d?\d)(?![\w.])"
)
_DATE_RE = re.compile(r"^\d{1,4}[-/.]\d{1,2}[-/.]\d{1,4}$")
_CARD_RE = re.compile(r"(?<!\d)(?:\d[ -]?){12,18}\d(?!\d)")
_NATIONAL_ID_RE = re.compile(r"(?<!\d)(?:\d{4}[ -]?){3}\d{4}(?!\d)")
_PHONE_RE = re.compile(r"(?<![\w])(?:\+?\d|\(\d)[\d().\s-]{6,}\d(?![\w])")

_EMAIL_TOKEN = "[REDACTED_EMAIL]"
_PHONE_TOKEN = "[REDACTED_PHONE]"
_CARD_TOKEN = "[REDACTED_CARD]"
_ID_TOKEN = "[REDACTED_ID]"
_IP_TOKEN = "[REDACTED_IP]"


def _digits(value: str) -> str:
    return re.sub(r"\D", "", value)


def _luhn_valid(digits: str) -> bool:
    total = 0
    parity = len(digits) % 2
    for index, char in enumerate(digits):
        number = int(char)
        if index % 2 == parity:
            number *= 2
            if number > 9:
                number -= 9
        total += number
    return total % 10 == 0


def _redact_card(match: re.Match[str]) -> str:
    value = match.group(0)
    digits = _digits(value)
    if 13 <= len(digits) <= 19 and _luhn_valid(digits):
        return _CARD_TOKEN
    return value


def _redact_phone(match: re.Match[str]) -> str:
    value = match.group(0)
    stripped = value.strip()
    digits = _digits(stripped)
    if not 8 <= len(digits) <= 15:
        return value
    if _DATE_RE.fullmatch(stripped):
        return value
    looks_international = stripped.startswith("+")
    looks_local = stripped.startswith("0")
    looks_grouped = "(" in stripped or ")" in stripped
    looks_nanp = len(digits) == 10 and stripped.count("-") >= 2
    if looks_international or looks_local or looks_grouped or looks_nanp:
        return _PHONE_TOKEN
    return value


def redact_pii(text: Any) -> str:
    """Mask common personal identifiers in already-rendered text."""

    value = str(text or "")
    if not value:
        return value
    value = _EMAIL_RE.sub(_EMAIL_TOKEN, value)
    value = _IPV4_RE.sub(_IP_TOKEN, value)
    value = _CARD_RE.sub(_redact_card, value)
    value = _NATIONAL_ID_RE.sub(_ID_TOKEN, value)
    value = _PHONE_RE.sub(_redact_phone, value)
    return value


class PiiRedactingFilter(logging.Filter):
    """Redact PII from rendered log messages without touching stored facts."""

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            message = record.getMessage()
        except Exception:  # pragma: no cover - defensive logging guard
            return True
        record.msg = redact_pii(message)
        record.args = ()
        return True


def install_pii_log_filter(logger: logging.Logger | None = None) -> logging.Logger:
    """Attach one :class:`PiiRedactingFilter` to a logger."""

    target = logger or logging.getLogger("local-memory")
    if not any(isinstance(item, PiiRedactingFilter) for item in target.filters):
        target.addFilter(PiiRedactingFilter())
    return target


def _existing_handlers() -> list[logging.Handler]:
    handlers: list[logging.Handler] = []
    for candidate in logging.root.manager.loggerDict.values():
        if isinstance(candidate, logging.Logger):
            for handler in candidate.handlers:
                if handler not in handlers:
                    handlers.append(handler)
    for handler in logging.getLogger().handlers:
        if handler not in handlers:
            handlers.append(handler)
    return handlers


@contextmanager
def pii_redacted_logs(
    logger: logging.Logger | None = None,
) -> Iterator[logging.Logger]:
    """Temporarily redact PII in records reaching active log handlers.

    Logger-level filters do not see records emitted by child loggers, so the
    context attaches the filter to every handler that is already configured,
    plus the requested logger for direct records.
    """

    target = logger or logging.getLogger("local-memory")
    log_filter = PiiRedactingFilter()
    targets: list[logging.Filterer] = [target, *_existing_handlers()]
    for item in targets:
        item.addFilter(log_filter)
    try:
        yield target
    finally:
        for item in targets:
            item.removeFilter(log_filter)


__all__ = [
    "PiiRedactingFilter",
    "install_pii_log_filter",
    "pii_redacted_logs",
    "redact_pii",
]
