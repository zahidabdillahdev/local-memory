"""Lightweight bilingual (English/Indonesian) temporal query parsing.

The parser is intentionally dependency-free. It resolves the common calendar
expressions used in memory queries into a UTC window, which the retrieval layer
can use as a temporal candidate arm. It does not attempt full natural-language
understanding; when no confident window is found it returns ``None`` so the
rest of retrieval is unaffected.
"""

from __future__ import annotations

import calendar
import re
from dataclasses import dataclass
from datetime import datetime, time, timedelta, timezone
from typing import Any, Callable, Sequence


@dataclass(frozen=True)
class TemporalWindow:
    start: datetime
    end: datetime
    label: str

    def contains(self, value: datetime) -> bool:
        moment = _as_utc(value)
        return self.start <= moment <= self.end

    def proximity(self, value: datetime) -> float:
        """Return a [0, 1] score peaking at the window center."""
        moment = _as_utc(value)
        if moment < self.start or moment > self.end:
            return 0.0
        span = (self.end - self.start).total_seconds()
        if span <= 0:
            return 1.0
        center = self.start + (self.end - self.start) / 2
        distance = abs((moment - center).total_seconds())
        return max(0.0, 1.0 - min(distance / (span / 2), 1.0))


_MONTHS = {
    "januari": 1,
    "january": 1,
    "jan": 1,
    "februari": 2,
    "february": 2,
    "feb": 2,
    "maret": 3,
    "march": 3,
    "mar": 3,
    "april": 4,
    "apr": 4,
    "mei": 5,
    "may": 5,
    "juni": 6,
    "june": 6,
    "jun": 6,
    "juli": 7,
    "july": 7,
    "jul": 7,
    "agustus": 8,
    "august": 8,
    "aug": 8,
    "september": 9,
    "sep": 9,
    "sept": 9,
    "oktober": 10,
    "october": 10,
    "oct": 10,
    "november": 11,
    "nov": 11,
    "desember": 12,
    "december": 12,
    "dec": 12,
}

_WEEKDAYS = {
    "monday": 0,
    "senin": 0,
    "tuesday": 1,
    "selasa": 1,
    "wednesday": 2,
    "rabu": 2,
    "thursday": 3,
    "kamis": 3,
    "friday": 4,
    "jumat": 4,
    "jum'at": 4,
    "saturday": 5,
    "sabtu": 5,
    "sunday": 6,
    "minggu": 6,
    "ahad": 6,
}

_MONTH_RE = "|".join(sorted(_MONTHS, key=len, reverse=True))
_WEEKDAY_RE = "|".join(sorted(_WEEKDAYS, key=len, reverse=True))


def _as_utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def _day_bounds(value: datetime) -> tuple[datetime, datetime]:
    moment = _as_utc(value)
    start = datetime.combine(moment.date(), time.min, tzinfo=timezone.utc)
    end = datetime.combine(moment.date(), time.max, tzinfo=timezone.utc)
    return start, end


def _month_bounds(year: int, month: int) -> tuple[datetime, datetime]:
    last = calendar.monthrange(year, month)[1]
    return (
        datetime(year, month, 1, tzinfo=timezone.utc),
        datetime(year, month, last, 23, 59, 59, 999999, tzinfo=timezone.utc),
    )


def _year_bounds(year: int) -> tuple[datetime, datetime]:
    return (
        datetime(year, 1, 1, tzinfo=timezone.utc),
        datetime(year, 12, 31, 23, 59, 59, 999999, tzinfo=timezone.utc),
    )


def _window_for_day(value: datetime, label: str) -> TemporalWindow:
    start, end = _day_bounds(value)
    return TemporalWindow(start, end, label)


def _window_for_month(year: int, month: int, label: str) -> TemporalWindow:
    start, end = _month_bounds(year, month)
    return TemporalWindow(start, end, label)


def _most_recent_weekday(ref: datetime, weekday: int) -> datetime:
    delta = (ref.weekday() - weekday) % 7
    return ref - timedelta(days=delta)


def _season_window(ref: datetime, season: str, *, last: bool) -> TemporalWindow:
    year = ref.year - (1 if last else 0)
    ranges = {
        "spring": (3, 5),
        "summer": (6, 8),
        "fall": (9, 11),
        "autumn": (9, 11),
        "winter": (12, 2),
    }
    start_month, end_month = ranges[season]
    if season == "winter":
        start = datetime(year, 12, 1, tzinfo=timezone.utc)
        end = datetime(year + 1, 2, 28, 23, 59, 59, 999999, tzinfo=timezone.utc)
    else:
        start = datetime(year, start_month, 1, tzinfo=timezone.utc)
        end = datetime(
            year,
            end_month,
            calendar.monthrange(year, end_month)[1],
            23,
            59,
            59,
            999999,
            tzinfo=timezone.utc,
        )
    return TemporalWindow(start, end, f"{season} {year}")


def parse_temporal_window(
    query: str,
    reference_date: datetime | None = None,
) -> TemporalWindow | None:
    """Parse a query into a UTC temporal window, or return ``None``.

    The parser covers explicit dates, month/year references, weekdays, and
    common relative expressions in English and Indonesian. It intentionally
    ignores question forms such as "how many days ago" because those ask for a
    duration rather than constraining the retrieval window.
    """
    text = " ".join(str(query or "").lower().split())
    if not text:
        return None
    ref = _as_utc(reference_date or datetime.now(timezone.utc))
    ref = datetime.combine(ref.date(), time(12), tzinfo=timezone.utc)

    # Explicit ISO-like date.
    match = re.search(r"\b(\d{4})[-/](\d{1,2})[-/](\d{1,2})\b", text)
    if match:
        year, month, day = (int(part) for part in match.groups())
        try:
            return _window_for_day(datetime(year, month, day, tzinfo=timezone.utc), match.group(0))
        except ValueError:
            pass

    # Day month year, e.g. "8 May, 2023" or "8 Mei 2023".
    match = re.search(
        rf"\b(\d{{1,2}})\s+({_MONTH_RE})(?:\s*,?\s*(\d{{4}}))?\b", text
    )
    if match:
        day = int(match.group(1))
        month = _MONTHS[match.group(2)]
        year = int(match.group(3) or ref.year)
        try:
            return _window_for_day(datetime(year, month, day, tzinfo=timezone.utc), match.group(0))
        except ValueError:
            pass

    # Month name with a temporal cue: "March 2023", "in March", "Maret lalu".
    match = re.search(
        rf"\b(?:(in|on|during|pada|bulan|last|this)\s+)?"
        rf"({_MONTH_RE})(?:\s+(\d{{4}}))?(?:\s+(lalu))?\b",
        text,
    )
    if match and (match.group(1) or match.group(3) or match.group(4)):
        month = _MONTHS[match.group(2)]
        year = int(match.group(3) or ref.year)
        if not match.group(3) and month > ref.month:
            year -= 1
        return _window_for_month(year, month, match.group(0))

    # Relative expressions, longest first.
    if re.search(r"\b(day before yesterday|kemarin dulu)\b", text):
        return _window_for_day(ref - timedelta(days=2), "day before yesterday")
    if re.search(r"\b(yesterday|kemarin)\b", text):
        return _window_for_day(ref - timedelta(days=1), "yesterday")
    if re.search(r"\b(today|hari ini)\b", text):
        return _window_for_day(ref, "today")
    if re.search(r"\b(last night|semalam|tadi malam)\b", text):
        return _window_for_day(ref - timedelta(days=1), "last night")
    if re.search(r"\b(this morning|pagi ini|tadi pagi)\b", text):
        return _window_for_day(ref, "this morning")
    if re.search(r"\b(last week|minggu lalu)\b", text):
        return TemporalWindow(ref - timedelta(days=7), ref, "last week")
    if re.search(r"\b(this week|minggu ini)\b", text):
        return TemporalWindow(ref - timedelta(days=7), ref, "this week")
    if re.search(r"\b(last month|bulan lalu)\b", text):
        year, month = (ref.year - 1, 12) if ref.month == 1 else (ref.year, ref.month - 1)
        return _window_for_month(year, month, "last month")
    if re.search(r"\b(this month|bulan ini)\b", text):
        return _window_for_month(ref.year, ref.month, "this month")
    if re.search(r"\b(last year|tahun lalu)\b", text):
        return TemporalWindow(*_year_bounds(ref.year - 1), "last year")
    if re.search(r"\b(this year|tahun ini)\b", text):
        return TemporalWindow(*_year_bounds(ref.year), "this year")
    if re.search(
        r"\b(last few months|past few months|beberapa bulan terakhir|akhir-akhir ini|baru-baru ini|recently)\b",
        text,
    ):
        return TemporalWindow(ref - timedelta(days=180), ref, "recent months")
    if re.search(r"\b(a few months ago|beberapa bulan lalu)\b", text):
        return TemporalWindow(
            ref - timedelta(days=240),
            ref - timedelta(days=60),
            "a few months ago",
        )

    # Numeric relative expressions: "3 days ago", "2 minggu lalu".
    match = re.search(
        r"\b(\d+|a|an|one|two|three|four|five|six|seven|eight|nine|ten)\s+"
        r"(day|days|hari|week|weeks|minggu|month|months|bulan|year|years|tahun)"
        r"\s+(?:ago|yang lalu|lalu)\b",
        text,
    )
    if match:
        raw_number, unit = match.groups()
        words = {
            "a": 1,
            "an": 1,
            "one": 1,
            "two": 2,
            "three": 3,
            "four": 4,
            "five": 5,
            "six": 6,
            "seven": 7,
            "eight": 8,
            "nine": 9,
            "ten": 10,
        }
        try:
            amount = int(raw_number) if raw_number.isdigit() else words[raw_number]
            if unit in {"day", "days", "hari"}:
                target = ref - timedelta(days=amount)
            elif unit in {"week", "weeks", "minggu"}:
                target = ref - timedelta(weeks=amount)
            elif unit in {"month", "months", "bulan"}:
                target = ref - timedelta(days=30 * amount)
            else:
                target = ref - timedelta(days=365 * amount)
            return _window_for_day(target, match.group(0))
        except (OverflowError, ValueError):
            return None

    # Seasons.
    match = re.search(r"\b(last\s+)?(spring|summer|fall|autumn|winter)\b", text)
    if match:
        return _season_window(ref, match.group(2), last=bool(match.group(1)))

    # Weekdays, optionally with "last" / "hari".
    match = re.search(rf"\b(last\s+|hari\s+)?({_WEEKDAY_RE})\b", text)
    if match:
        target = _most_recent_weekday(ref, _WEEKDAYS[match.group(2)])
        if match.group(1) and "last" in match.group(1):
            target -= timedelta(days=7)
        return _window_for_day(target, match.group(0))

    # Bare year.
    match = re.search(r"\b((?:19|20)\d{2})\b", text)
    if match:
        return TemporalWindow(*_year_bounds(int(match.group(1))), match.group(1))

    return None


_HISTORICAL_QUERY_RE = re.compile(
    r"(?i)\b(?:"
    r"before|previously|prior|earlier|used\s+to|formerly|in\s+the\s+past|"
    r"last\s+time|history\s+of|historical\s+(?:state|value|version|setting)|"
    r"old\s+(?:value|version|setting)|"
    r"dulu|sebelumnya|sebelum|tadinya|semula|DAHULUAN|"
    r"riwayat\s+(?:perubahan|versi)|versi\s+lama|dulu\s+pakai|pernah"
    r")\b"
)


def is_historical_query(text: Any) -> bool:
    """Return True when a query explicitly asks about a past state."""

    return bool(_HISTORICAL_QUERY_RE.search(str(text or "")))


@dataclass(frozen=True)
class TemporalIntent:
    """Deterministic temporal query classification for retrieval routing."""

    kind: str = "general"
    historical: bool = False
    label: str = ""
    window: TemporalWindow | None = None
    reason: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "historical": self.historical,
            "label": self.label,
            "window_start": (
                self.window.start.isoformat() if self.window is not None else None
            ),
            "window_end": (
                self.window.end.isoformat() if self.window is not None else None
            ),
            "reason": self.reason,
        }


_CHANGE_QUERY_RE = re.compile(
    r"(?i)\b(?:"
    r"changed?|change|switch(?:ed|ing)?|migrat(?:e|ed|ion|ing)?|"
    r"moved\s+to|replaced?|replacement|transition|"
    r"ganti|diganti|mengganti|berubah|perubahan|migrasi|pindah\s+ke|"
    r"sebelum\s+dan\s+sesudah"
    r")\b"
)
_CURRENT_QUERY_RE = re.compile(
    r"(?i)\b(?:now|currently|current|as\s+of\s+now|"
    r"sekarang|saat\s+ini|terkini|terbaru|latest)\b"
)


def classify_temporal_intent(
    query: Any,
    reference_date: datetime | None = None,
) -> TemporalIntent:
    """Classify a query into current, historical, change, date-range, or general.

    The classifier is intentionally conservative and deterministic.  Ambiguous
    queries remain ``general`` so temporal signals never hard-filter results.
    """

    text = str(query or "").strip()
    if not text:
        return TemporalIntent()
    ref = _as_utc(reference_date or datetime.now(timezone.utc))
    try:
        window = parse_temporal_window(text, ref)
    except (OverflowError, ValueError, TypeError):
        window = None
    explicit_historical = is_historical_query(text)
    if _CHANGE_QUERY_RE.search(text):
        return TemporalIntent(
            kind="change",
            historical=True,
            label=window.label if window is not None else "change",
            window=window,
            reason="change cue",
        )
    if window is not None:
        historical = (
            explicit_historical or window.start.date() < ref.date()
        )
        return TemporalIntent(
            kind="date_range",
            historical=historical,
            label=window.label,
            window=window,
            reason="temporal window",
        )
    if explicit_historical:
        return TemporalIntent(
            kind="historical",
            historical=True,
            label="historical",
            reason="historical cue",
        )
    if _CURRENT_QUERY_RE.search(text):
        return TemporalIntent(
            kind="current",
            historical=False,
            label="current",
            reason="current cue",
        )
    return TemporalIntent()


def _parse_row_timestamp(value: Any) -> datetime | None:
    text = str(value or "").strip()
    if not text:
        return None
    try:
        return _as_utc(datetime.fromisoformat(text.replace("Z", "+00:00")))
    except ValueError:
        try:
            return _as_utc(datetime.strptime(text[:10], "%Y-%m-%d"))
        except ValueError:
            return None


def _row_is_historical(row: dict[str, Any]) -> bool:
    supersede_reason = str(row.get("supersede_reason") or "").strip()
    if (
        row.get("superseded_at")
        or row.get("superseded_by")
        or (supersede_reason and supersede_reason != "valid_to_expiry")
    ):
        return True
    valid_to = _parse_row_timestamp(row.get("valid_to"))
    return bool(
        valid_to is not None
        and valid_to <= datetime.now(timezone.utc)
    )


def fact_temporal_score(
    row: dict[str, Any],
    intent: TemporalIntent | None,
    reference_date: datetime | None = None,
) -> float:
    """Score how well a fact's timestamps match a classified temporal intent."""

    if intent is None or intent.kind == "general":
        return 0.0
    if intent.window is not None:
        for key in (
            "occurred_at",
            "recorded_at",
            "created_at",
            "valid_from",
            "learned_at",
        ):
            moment = _parse_row_timestamp(row.get(key))
            if moment is not None and intent.window.contains(moment):
                return 1.0
        return 0.0
    historical = _row_is_historical(row)
    if intent.kind == "historical":
        return 1.0 if historical else 0.25
    if intent.kind == "change":
        return 1.0 if historical else 0.75
    if intent.kind == "current":
        return 0.0 if historical else 1.0
    return 0.0


def select_with_temporal_coverage(
    rows: Sequence[Any],
    start: datetime,
    end: datetime,
    limit: int,
    *,
    buckets: int = 8,
    date_getter: Callable[[Any], datetime | None],
    relevance_getter: Callable[[Any], float],
) -> list[Any]:
    """Pick relevant rows while covering the whole temporal window.

    Rows are ranked by relevance first, then dealt round-robin from populated
    time buckets. This mirrors Hindsight's temporal arm: a dense period cannot
    crowd out the rest of the window.
    """
    if limit <= 0 or not rows:
        return []
    ranked = sorted(rows, key=relevance_getter, reverse=True)
    if len(ranked) <= limit:
        return list(ranked)
    span = (end - start).total_seconds()

    def bucket_for(row: Any) -> int:
        value = date_getter(row)
        if value is None or span <= 0:
            return 0
        fraction = (_as_utc(value) - start).total_seconds() / span
        return max(0, min(int(fraction * buckets), buckets - 1))

    grouped: dict[int, list[Any]] = {}
    for row in ranked:
        grouped.setdefault(bucket_for(row), []).append(row)
    selected: list[Any] = []
    tier = 0
    while len(selected) < limit and any(
        len(items) > tier for items in grouped.values()
    ):
        tier_rows = [
            items[tier] for items in grouped.values() if len(items) > tier
        ]
        tier_rows.sort(key=relevance_getter, reverse=True)
        for row in tier_rows:
            if len(selected) < limit:
                selected.append(row)
        tier += 1
    return selected


__all__ = [
    "TemporalIntent",
    "TemporalWindow",
    "classify_temporal_intent",
    "fact_temporal_score",
    "is_historical_query",
    "parse_temporal_window",
    "select_with_temporal_coverage",
]