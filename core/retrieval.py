"""General-purpose two-stage hybrid retrieval primitives.

Stage 1 builds separate FTS5 and vector candidate pools so a strong semantic
hit is never lost just because its lexical score is weak. Stage 2 fuses ranks
with Reciprocal Rank Fusion (RRF), calibrates them with cosine/BM25/recency
features, and adds a bounded exact lexical anchor boost for entities, dates,
numbers, versions, quoted phrases, and rare content terms.

The signal-aware gate then decides whether a fused candidate is specific enough
to inject. It replaces a brittle linear cutoff with semantic confidence,
lexical anchor evidence, and a relative score margin.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from difflib import SequenceMatcher
from typing import Any, Sequence

RRF_K = 60
CANDIDATE_POOL = 30
STRONG_SEMANTIC_FLOOR = 0.50
RELATIVE_SCORE_MARGIN = 0.30

# Bounded associative traversal weights for fact_links relations.  These are
# deterministic ranking priors, not learned weights: typed evidence outranks a
# generic "related" edge.
ASSOCIATIVE_RELATION_WEIGHTS = {
    "supports": 1.0,
    "refines": 1.0,
    "derived_from": 0.9,
    "mitigates": 0.9,
    "outcome_of": 0.85,
    "related": 0.6,
}

_WORD_RE = re.compile(r"[^\W_]+", re.UNICODE)
_PHRASE_RE = re.compile(
    r'"([^"]{2,80})"|`([^`]{2,80})`'
    r"|(?<!\w)'([^']{2,80})'(?!\w)"
)
_DATE_RE = re.compile(
    r"\b(?:\d{4}[-/]\d{1,2}(?:[-/]\d{1,2})?|"
    r"\d{1,2}[-/]\d{1,2}[-/]\d{2,4}|"
    r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|"
    r"jul(?:y)?|aug(?:ust)?|sep(?:tember)?|oct(?:ober)?|nov(?:ember)?|"
    r"dec(?:ember)?)\s+\d{1,2}(?:,\s*\d{4})?|"
    r"\d{1,2}\s+(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|"
    r"may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:tember)?|oct(?:ober)?|"
    r"nov(?:ember)?|dec(?:ember)?)(?:\s+\d{4})?|"
    r"(?:19|20)\d{2})\b",
    re.IGNORECASE,
)
_VERSION_RE = re.compile(r"\bv?\d+\.\d+(?:\.\d+)*\b", re.IGNORECASE)
_NUMBER_RE = re.compile(
    r"(?<![\w.])(?:(?:\$|\u20ac|\u00a3|\u00a5)\s?)?\d+(?:[.,]\d+)*"
    r"(?:\s?(?:%|percent|kg|mg|km|cm|mm|gb|mb|tb|kb|usd|eur|idr|"
    r"dollars?|years?|months?|weeks?|days?|hours?|minutes?|seconds?))?"
    r"(?![\w.])",
    re.IGNORECASE,
)
_TOKEN_RE = re.compile(r"\b[A-Za-z0-9][A-Za-z0-9+#._-]*\b")
_EXPANSION_INTENT_RE = re.compile(
    r"\b(?:how many|how much|count|number of|total|all|both|compare|"
    r"comparison|before|after|between|timeline|over time|history|previous|"
    r"prior|earlier|later|when|what date|which came first|in order|"
    r"chronolog\w*|across|multiple|several|berapa|kapan|sebelum|sesudah|"
    r"setelah|bandingkan|semua|jumlah|urut|kronologi|riwayat)\b",
    re.IGNORECASE,
)
_COMMON_STARTS = frozenset(
    """
    a an the i you he she we they my your his her our their this that these
    those what when where who whom whose which why how whether do does did is
    are was were be been being can could should would will shall may might must
    if in on at for from to of and or but with without about after before
    between during under over again also so then there here please thanks
    hello hi hey yes no not okay ok just very really much many more most some
    any all both each every either neither one two first last next
    """.split()
)
_STOPWORDS = frozenset(
    """
    yang dan di ke dari untuk dengan pada ini itu adalah ada tidak bukan aku
    kamu saya anda kita kami dia mereka atau juga sudah belum akan bisa harus
    karena jadi jika kalau tapi namun saja lebih paling sangat gimana bagaimana
    apa siapa kapan dimana mana mengapa kenapa tolong coba halo hai ya ok okay
    the a an and or of to in on for with at by from is are was were be been
    being this that these those it its i you he she we they my your his her our
    their not no yes do does did have has had can could should would will shall
    may might must
    """.split()
)
_INDONESIAN_MARKERS = frozenset(
    """
    yang dan di ke dari untuk dengan pada ini itu adalah ada tidak bukan aku
    kamu saya anda kita kami dia mereka atau juga sudah belum akan bisa harus
    karena jadi jika kalau tapi namun saja lebih paling sangat gimana bagaimana
    apa siapa kapan dimana mana mengapa kenapa tolong coba berapa kemarin
    besok minggu bulan tahun hari lalu setelah sebelum saat ketika tentang
    oleh sebagai dalam luar atas bawah sini situ sana sedang ingin baru lama
    resep rekomendasi bisakah bolehkah mohon seberapa sering bertemu pernah
    masih telah mau ingin perlu banyak sedikit semua setiap sama sendiri
    bersama mengenai kepada selama sejak sampai hingga antara agar supaya
    walaupun meskipun tetapi serta maupun yaitu yakni ialah merupakan menjadi
    secara tanpa bagi demi depan belakang samping sebelah sekitar dekat jauh
    daripada
    """.split()
)
_INDONESIAN_STRONG = frozenset(
    """
    yang saya aku kamu anda kita kami mereka bagaimana gimana berapa kapan
    dimana mengapa kenapa siapa tidak bukan sudah belum karena kalau tapi namun
    sangat untuk dengan dari pada adalah akan bisa harus atau juga ini itu
    kemarin besok minggu bulan tahun hari lalu setelah sebelum bisakah bolehkah
    """.split()
)


def is_indonesian_query(query: str) -> bool:
    """Return True for Indonesian or Indonesian-dominant mixed queries.

    The detector is intentionally small and deterministic. It is used only to
    relax English-calibrated lexical gates when the query is Indonesian; the
    English path is left untouched.
    """
    tokens = [token.lower() for token in _WORD_RE.findall(str(query or ""))]
    if not tokens:
        return False
    hits = {token for token in tokens if token in _INDONESIAN_MARKERS}
    if len(hits) >= 2:
        return True
    return len(tokens) <= 3 and bool(hits.intersection(_INDONESIAN_STRONG))


def semantic_fallback_admits(
    max_vector: float,
    max_match: float,
    *,
    min_vector: float = 0.36,
    min_match: float = 0.37,
    high_vector: float = 0.40,
    high_vector_match: float = 0.30,
) -> bool:
    """Return whether cross-lingual semantic evidence is strong enough.

    Two bands are accepted: a balanced vector/match band, and a higher-vector
    band for queries whose lexical match score is naturally depressed by the
    language mismatch.
    """
    vector = max(0.0, float(max_vector))
    match = max(0.0, float(max_match))
    return (vector >= min_vector and match >= min_match) or (
        vector >= high_vector and match >= high_vector_match
    )


@dataclass(frozen=True)
class QueryAnchor:
    text: str
    kind: str
    weight: float


def _add_anchor(
    anchors: dict[str, QueryAnchor], text: str, kind: str, weight: float
) -> None:
    value = " ".join(str(text or "").split()).strip()
    if len(value) < 2:
        return
    key = value.lower()
    existing = anchors.get(key)
    if existing is None or weight > existing.weight:
        anchors[key] = QueryAnchor(value, kind, float(weight))


def extract_query_anchors(
    query: str,
    candidate_texts: Sequence[str] | None = None,
) -> list[QueryAnchor]:
    """Extract distinctive query anchors, optionally adding corpus-rare terms."""
    text = str(query or "")
    anchors: dict[str, QueryAnchor] = {}
    for match in _PHRASE_RE.finditer(text):
        phrase = next(
            (group for group in match.groups() if group is not None), ""
        )
        _add_anchor(anchors, phrase, "phrase", 1.0)
    for match in _DATE_RE.finditer(text):
        _add_anchor(anchors, match.group(0), "date", 1.0)
    for match in _VERSION_RE.finditer(text):
        _add_anchor(anchors, match.group(0), "version", 0.95)
    for match in _NUMBER_RE.finditer(text):
        value = match.group(0).strip()
        if not any(char.isdigit() for char in value):
            continue
        _add_anchor(anchors, value, "number", 0.75)
    for match in _TOKEN_RE.finditer(text):
        token = match.group(0)
        lowered = token.lower()
        if lowered in _COMMON_STARTS:
            continue
        is_proper = token[:1].isupper() and not token.isupper()
        is_acronym = token.isupper() and len(token) >= 2
        if is_proper or is_acronym:
            _add_anchor(anchors, token, "entity", 1.0)
    if candidate_texts:
        docs = [str(item or "").lower() for item in candidate_texts]
        doc_count = max(1, len(docs))
        rare_cutoff = max(1, int(doc_count * 0.10))
        for term in _WORD_RE.findall(text.lower()):
            if len(term) < 4 or term in _STOPWORDS or term.isdigit():
                continue
            if term in anchors:
                continue
            df = sum(1 for doc in docs if term in doc)
            if 0 < df <= rare_cutoff:
                _add_anchor(anchors, term, "term", 0.35)
    return sorted(anchors.values(), key=lambda item: (-item.weight, item.text.lower()))


def anchor_match_score(text: str, anchors: Sequence[QueryAnchor]) -> float:
    """Return a bounded [0, 1] exact lexical anchor match score."""
    if not anchors:
        return 0.0
    haystack = str(text or "").lower()
    if not haystack:
        return 0.0
    matched = 0.0
    total = 0.0
    for anchor in anchors:
        total += anchor.weight
        needle = anchor.text.lower()
        if not needle:
            continue
        if anchor.kind == "phrase" or " " in needle:
            if needle in haystack:
                matched += anchor.weight
            continue
        if re.search(rf"(?<![\w]){re.escape(needle)}(?![\w])", haystack):
            matched += anchor.weight
    if matched <= 0.0:
        return 0.0
    normalizer = max(1.0, min(3.0, total))
    return max(0.0, min(1.0, matched / normalizer))


def rrf_component(rank: int | None, *, k: int = RRF_K) -> float:
    if rank is None or rank <= 0:
        return 0.0
    return 1.0 / (float(k) + float(rank))


def fused_rrf(
    vector_rank: int | None,
    bm25_rank: int | None,
    *,
    vector_weight: float,
    bm25_weight: float,
    k: int = RRF_K,
) -> float:
    """Normalize weighted RRF so a rank-1 hit in one list is meaningful."""
    total_weight = max(0.0001, float(vector_weight) + float(bm25_weight))
    raw = (
        float(vector_weight) * rrf_component(vector_rank, k=k)
        + float(bm25_weight) * rrf_component(bm25_rank, k=k)
    ) / total_weight
    return max(0.0, min(1.0, raw * (float(k) + 1.0)))


def has_specific_anchor(anchors: Sequence[QueryAnchor]) -> bool:
    return any(
        anchor.kind in {"entity", "date", "version", "number", "phrase"}
        for anchor in anchors
    )


def passes_signal_gate(
    *,
    match_score: float,
    vector_score: float,
    anchor_score: float,
    anchors: Sequence[QueryAnchor],
    min_match_score: float,
    min_vector: float,
    profile_intent: bool = False,
    profile_min_match_score: float = 0.20,
) -> bool:
    """Signal-aware relevance gate.

    A candidate passes with strong semantic confidence, or with a calibrated
    semantic + lexical combination. Specific queries additionally need either
    anchor overlap or high vector confidence, which rejects topical-only
    abstention matches. Profile queries keep their historical lower floor.
    """
    match_score = max(0.0, float(match_score))
    vector_score = max(0.0, float(vector_score))
    anchor_score = max(0.0, float(anchor_score))
    min_match_score = max(0.0, float(min_match_score))
    min_vector = max(0.0, float(min_vector))
    if profile_intent:
        floor = min(min_match_score, max(0.0, float(profile_min_match_score)))
        return match_score >= floor
    if min_match_score <= 0.0 and min_vector <= 0.0:
        return True
    if vector_score < min_vector:
        lexical_rescue = (
            anchor_score >= 0.75
            and vector_score >= min_vector * 0.8
            and match_score >= min_match_score
        )
        if not lexical_rescue:
            return False
    specific = has_specific_anchor(anchors)
    if specific:
        # Specific queries need either an exact anchor or high semantic
        # confidence; topical overlap alone is not enough.
        if anchor_score <= 0.0 and vector_score < STRONG_SEMANTIC_FLOOR:
            return False
        if match_score >= min_match_score:
            return True
        if vector_score >= STRONG_SEMANTIC_FLOOR:
            return True
        return (
            vector_score >= min_vector
            and anchor_score >= 0.5
            and match_score >= min_match_score * 0.8
        )
    # Generic queries: a calibrated semantic hit should survive even when
    # BM25 is zero, instead of being killed by a linear weighted cutoff.
    if match_score >= min_match_score:
        return True
    if vector_score >= STRONG_SEMANTIC_FLOOR:
        return True
    return (
        vector_score >= min_vector
        and match_score >= min_match_score * 0.75
    )


EVIDENCE_SUPPORTED_SIGNAL = 0.50


def derive_evidence_metadata(
    *,
    query_has_terms: bool,
    vector_scores_present: bool,
    candidate_count: int,
    gate_dropped: int,
    passed: int,
    rows: Sequence[dict[str, Any]],
    margin_dropped: int = 0,
) -> dict[str, Any]:
    """Derive heuristic evidence/abstention metadata from retrieval stats.

    ``top_signal`` is local-memory's own fused ranking score, not a calibrated
    probability and not comparable across stores. The tier is deliberately
    conservative: ``supported`` needs a comparatively strong top signal;
    weaker results are surfaced as ``related``; no results are explained so a
    caller can distinguish "nothing matched" from "everything was filtered".
    """

    candidate_count = max(0, int(candidate_count or 0))
    gate_dropped = max(0, int(gate_dropped or 0))
    passed = max(0, int(passed or 0))
    if not query_has_terms and not vector_scores_present:
        return {
            "evidence_tier": "unjudged",
            "abstention_reason": None,
            "candidate_count": 0,
            "top_signal": None,
        }
    top_signal = None
    scored_rows = [row for row in rows if row.get("match_score") is not None]
    if scored_rows:
        top_signal = round(
            max(float(row.get("match_score") or 0.0) for row in scored_rows), 6
        )
    if top_signal is not None and top_signal >= EVIDENCE_SUPPORTED_SIGNAL:
        return {
            "evidence_tier": "supported",
            "abstention_reason": None,
            "candidate_count": candidate_count,
            "top_signal": top_signal,
        }
    if rows:
        return {
            "evidence_tier": "related",
            "abstention_reason": None,
            "candidate_count": candidate_count,
            "top_signal": top_signal,
        }
    if candidate_count <= 0:
        reason = "no_candidates"
    elif margin_dropped > 0 and passed > 0:
        reason = "relative_margin"
    elif gate_dropped > 0 or passed <= 0:
        reason = "gate_dropped"
    else:
        reason = "evidence_floor"
    return {
        "evidence_tier": "none",
        "abstention_reason": reason,
        "candidate_count": candidate_count,
        "top_signal": None,
    }


_RELATIONSHIP_QUERY_RE = re.compile(
    r"(?i)\b(?:"
    r"related|relation|relationship|connected|linked|depends?|derived|"
    r"caused?|supports?|why|hubungan|terkait|berkaitan|kenapa|mengapa|"
    r"bergantung|berasal|disebabkan|mendukung|bagian\s+dari"
    r")\b"
)
_TEMPORAL_PROFILE_RE = re.compile(
    r"(?i)\b(?:"
    r"before|previously|prior|earlier|used\s+to|formerly|last\s+week|"
    r"last\s+month|last\s+year|yesterday|history|"
    r"sebelum|sebelumnya|dulu|pernah|kemarin|minggu\s+lalu|bulan\s+lalu|"
    r"tahun\s+lalu|riwayat|migrasi|berubah"
    r")\b"
)


def classify_query_profile(query: Any) -> str:
    """Classify a query for deterministic retrieval-weight experiments."""

    text = str(query or "").strip()
    if not text:
        return "balanced"
    if _RELATIONSHIP_QUERY_RE.search(text):
        return "relationship"
    if _TEMPORAL_PROFILE_RE.search(text):
        return "temporal"
    if re.search(
        r"\b(?:[0-9a-f]{7,40}|v?\d+(?:\.\d+)+|schema\s+v?\d+|#\d+)\b",
        text,
        flags=re.IGNORECASE,
    ):
        return "identifier"
    anchors = extract_query_anchors(text)
    if any(
        anchor.kind in {"entity", "version", "number", "date", "phrase"}
        for anchor in anchors
    ):
        return "identifier"
    return "conceptual"


def suggest_rrf_weights(
    query: Any,
    base_weights: dict[str, float] | None = None,
) -> dict[str, float]:
    """Return query-profile weights for a controlled weighted-RRF experiment.

    These are optional experiment weights, not the default production formula.
    Callers opt in explicitly and compare against the baseline evaluation.
    """

    weights = {
        "vector": 0.45,
        "bm25": 0.30,
        "importance": 0.10,
        "recency": 0.10,
        "trust": 0.05,
    }
    if base_weights:
        weights.update(
            {str(key): float(value) for key, value in base_weights.items()}
        )
    profile = classify_query_profile(query)
    if profile == "identifier":
        weights["vector"] = 0.30
        weights["bm25"] = 0.45
    elif profile == "conceptual":
        weights["vector"] = 0.55
        weights["bm25"] = 0.20
    elif profile == "temporal":
        weights["vector"] = 0.40
        weights["bm25"] = 0.30
        weights["recency"] = 0.15
    return weights


def evidence_source_kind(source: Any) -> str:
    """Classify provenance as direct user input, agent-derived, or other."""

    normalized = str(source or "").strip().lower()
    if not normalized:
        return "other"
    tokens = {token for token in re.findall(r"[a-z0-9]+", normalized) if token}
    if normalized in {
        "user",
        "human",
        "tui",
        "cli",
        "manual",
        "direct_user",
        "user_direct",
    }:
        return "user"
    if "user" in tokens and "agent" not in tokens:
        return "user"
    if tokens & {
        "agent",
        "llm",
        "auto",
        "session",
        "checkpoint",
        "backfill",
        "builtin",
        "extraction",
        "outcome",
    }:
        return "agent"
    return "other"


def _timestamp_expired(value: Any) -> bool:
    text = str(value or "").strip()
    if not text:
        return False
    try:
        moment = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        try:
            moment = datetime.strptime(text[:10], "%Y-%m-%d").replace(
                tzinfo=timezone.utc
            )
        except ValueError:
            return False
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    return moment <= datetime.now(timezone.utc)


def fact_evidence_metadata(row: dict[str, Any]) -> dict[str, Any]:
    """Return deterministic provenance and validity fields for a fact row."""

    supersede_reason = str(row.get("supersede_reason") or "").strip()
    replaced = bool(
        row.get("superseded_at")
        or row.get("superseded_by")
        or (supersede_reason and supersede_reason != "valid_to_expiry")
    )
    expired = _timestamp_expired(row.get("valid_to"))
    flagged_stale = bool(row.get("flagged_stale"))
    quarantined = bool(row.get("quarantine_reason"))
    return {
        "source": str(row.get("source") or ""),
        "source_kind": evidence_source_kind(row.get("source")),
        "valid": not (replaced or expired or flagged_stale or quarantined),
        "superseded": replaced,
        "expired": expired,
        "flagged_stale": flagged_stale,
        "quarantined": quarantined,
        "pinned": bool(row.get("pinned")),
        "valid_from": row.get("valid_from"),
        "valid_to": row.get("valid_to"),
        "source_event_id": row.get("source_event_id"),
        "source_session_id": row.get("source_session_id"),
        "memory_kind": str(row.get("memory_kind") or ""),
        "provenance_kind": str(row.get("provenance_kind") or ""),
        "source_span_start": row.get("source_span_start"),
        "source_span_end": row.get("source_span_end"),
    }


def fact_signal_metadata(
    row: dict[str, Any],
    *,
    keyword_rank: int | None = None,
    semantic_rank: int | None = None,
    graph_rank: int | None = None,
    temporal_match: bool | None = None,
) -> dict[str, Any]:
    """Return per-result ranking signals without changing ranking itself."""

    return {
        "semantic_rank": semantic_rank,
        "keyword_rank": keyword_rank,
        "graph_rank": graph_rank,
        "temporal_match": temporal_match,
        "vector_score": row.get("vector_score"),
        "bm25_score": row.get("bm25_score"),
        "rrf_score": row.get("rrf_score"),
        "anchor_score": row.get("anchor_score"),
        "graph_score": row.get("graph_score"),
        "temporal_score": row.get("temporal_score"),
        "match_score": row.get("match_score"),
    }


def estimate_context_tokens(text: Any) -> int:
    """Small dependency-free token estimate for context budgeting."""

    return len(re.findall(r"\w+", str(text or ""), flags=re.UNICODE))


def estimate_row_tokens(row: dict[str, Any]) -> int:
    """Estimate the context cost of one search result row."""

    return estimate_context_tokens(
        " ".join(
            str(row.get(key) or "")
            for key in ("text", "title", "summary", "content")
        )
    )


def apply_token_budget(
    rows: Sequence[dict[str, Any]],
    token_budget: int | None,
) -> list[dict[str, Any]]:
    """Keep rows in order while staying within a final token budget."""

    if token_budget is None:
        return list(rows)
    budget = max(1, int(token_budget))
    selected: list[dict[str, Any]] = []
    used = 0
    for row in rows:
        cost = estimate_row_tokens(row)
        if used + cost > budget:
            continue
        selected.append(row)
        used += cost
    return selected


_NEGATION_TOKENS = frozenset(
    {
        "not",
        "no",
        "never",
        "none",
        "tidak",
        "bukan",
        "jangan",
        "nggak",
        "gak",
        "tanpa",
        "without",
        "cannot",
        "can't",
        "cant",
        "don't",
        "dont",
        "isn't",
        "aren't",
        "wasn't",
        "weren't",
        "won't",
        "wouldn't",
        "shouldn't",
        "couldn't",
    }
)


def _fact_tokens(row: dict[str, Any]) -> list[str]:
    return re.findall(
        r"\w+", str(row.get("text") or "").lower(), flags=re.UNICODE
    )


def _negation_signature(tokens: Sequence[str]) -> tuple[str, ...]:
    return tuple(
        sorted(
            token
            for token in tokens
            if token in _NEGATION_TOKENS or token.endswith("n't")
        )
    )


def _is_near_duplicate(
    normalized: str,
    tokens: Sequence[str],
    negations: tuple[str, ...],
    existing_norm: str,
    existing_tokens: Sequence[str],
    existing_negations: tuple[str, ...],
) -> bool:
    if normalized and normalized == existing_norm:
        return True
    if len(tokens) < 4 or len(existing_tokens) < 4:
        return False
    if len(tokens) != len(existing_tokens):
        return False
    if negations != existing_negations:
        return False
    if Counter(tokens) != Counter(existing_tokens):
        return False
    return SequenceMatcher(None, list(tokens), list(existing_tokens)).ratio() >= 0.98


def select_evidence_rows(
    rows: Sequence[dict[str, Any]],
    *,
    limit: int,
    token_budget: int | None = None,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Deduplicate near-identical facts and optionally enforce a token budget.

    The input order is preserved, so scores and ranking are untouched.  Exact
    normalized duplicates and ordered, same-negation near duplicates are
    skipped; pinned human rules are never dropped in favor of an unpinned
    duplicate.  Scanning continues after ``limit`` is filled so a later valid
    duplicate can replace an earlier invalid one.
    """

    max_rows = max(1, int(limit))
    budget = max(1, int(token_budget)) if token_budget is not None else None
    selected: list[dict[str, Any]] = []
    selected_norms: list[str] = []
    selected_tokens: list[list[str]] = []
    selected_negations: list[tuple[str, ...]] = []
    selected_costs: list[int] = []
    tokens_used = 0
    duplicates_dropped = 0
    budget_dropped = 0

    for row in rows:
        tokens = _fact_tokens(row)
        normalized = " ".join(tokens)
        negations = _negation_signature(tokens)
        duplicate_index: int | None = None
        for index, existing_norm in enumerate(selected_norms):
            if _is_near_duplicate(
                normalized,
                tokens,
                negations,
                existing_norm,
                selected_tokens[index],
                selected_negations[index],
            ):
                duplicate_index = index
                break
        if duplicate_index is not None:
            duplicates_dropped += 1
            existing = selected[duplicate_index]
            existing_pinned = bool(existing.get("pinned"))
            candidate_pinned = bool(row.get("pinned"))
            if existing_pinned:
                continue
            existing_meta = fact_evidence_metadata(existing)
            candidate_meta = fact_evidence_metadata(row)
            if candidate_pinned:
                replace = True
            else:
                replace = (
                    not existing_meta["valid"] and candidate_meta["valid"]
                )
            if not replace:
                continue
            cost = estimate_row_tokens(row)
            if (
                budget is not None
                and tokens_used - selected_costs[duplicate_index] + cost
                > budget
            ):
                if not candidate_pinned:
                    continue
                if cost > budget:
                    continue
                while (
                    len(selected) > 1
                    and tokens_used - selected_costs[duplicate_index] + cost
                    > budget
                ):
                    evict_index = len(selected) - 1
                    if evict_index == duplicate_index:
                        evict_index -= 1
                    if evict_index < 0:
                        break
                    tokens_used -= selected_costs[evict_index]
                    del selected[evict_index]
                    del selected_norms[evict_index]
                    del selected_tokens[evict_index]
                    del selected_negations[evict_index]
                    del selected_costs[evict_index]
                    if evict_index < duplicate_index:
                        duplicate_index -= 1
                if (
                    tokens_used - selected_costs[duplicate_index] + cost
                    > budget
                ):
                    continue
            tokens_used = (
                tokens_used - selected_costs[duplicate_index] + cost
            )
            selected[duplicate_index] = row
            selected_norms[duplicate_index] = normalized
            selected_tokens[duplicate_index] = tokens
            selected_negations[duplicate_index] = negations
            selected_costs[duplicate_index] = cost
            continue
        if len(selected) >= max_rows:
            continue
        cost = estimate_row_tokens(row)
        if budget is not None and tokens_used + cost > budget:
            budget_dropped += 1
            continue
        selected.append(row)
        selected_norms.append(normalized)
        selected_tokens.append(tokens)
        selected_negations.append(negations)
        selected_costs.append(cost)
        tokens_used += cost

    return selected, {
        "duplicates_dropped": duplicates_dropped,
        "budget_dropped": budget_dropped,
        "tokens": tokens_used,
    }


def apply_relative_margin(
    rows: list[dict[str, Any]], *, margin: float = RELATIVE_SCORE_MARGIN
) -> list[dict[str, Any]]:
    """Drop weak tail rows far below the best candidate."""
    if len(rows) <= 1:
        return rows
    top = max(float(row.get("match_score", 0.0)) for row in rows)
    if top <= 0.0:
        return rows
    return [
        row
        for row in rows
        if float(row.get("match_score", 0.0)) >= top - max(0.0, float(margin))
    ]


def has_expansion_intent(query: str) -> bool:
    return bool(_EXPANSION_INTENT_RE.search(str(query or "")))


_ADVICE_QUERY_RE = re.compile(
    r"\b(?:recommend(?:ation|ations)?|suggest(?:ion|ions)?|tips?|"
    r"advice|ideas?|what should i|what do you think|do you think|"
    r"any thoughts|help me (?:choose|decide|find|plan)|looking for)\b",
    re.IGNORECASE,
)


def is_advice_query(query: str) -> bool:
    """Return True for open-ended advice/recommendation requests.

    These prompts can always receive a useful answer, so an evidence-
    sufficiency gate should not suppress them merely because the user's exact
    situation is absent from memory.
    """
    return bool(_ADVICE_QUERY_RE.search(str(query or "")))

_ANSWER_TYPE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "frequency",
        re.compile(
            r"\b(?:how often|how frequently|how many times|seberapa sering|"
            r"berapa kali)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "duration",
        re.compile(r"\b(?:how long|duration|berapa lama)\b", re.IGNORECASE),
    ),
    (
        "quantity",
        re.compile(
            r"\b(?:how many|how much|number of|count|total|berapa|jumlah)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "datetime",
        re.compile(
            r"\b(?:when|what date|what time|which day|what month|what year|"
            r"kapan|tanggal)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "ordering",
        re.compile(
            r"\b(?:first|last|before|after|earlier|later|in order|"
            r"sebelum|sesudah|setelah)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "person",
        re.compile(r"\b(?:who|whom|whose|siapa)\b", re.IGNORECASE),
    ),
    (
        "name",
        re.compile(
            r"\b(?:what is the name|what's the name|named|called)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "preference",
        re.compile(
            r"\b(?:prefer|favorite|favourite|like|love|suka|favorit)\b",
            re.IGNORECASE,
        ),
    ),
)

_ANSWER_EVIDENCE_PATTERNS: dict[str, re.Pattern[str]] = {
    "frequency": re.compile(
        r"\b(?:daily|weekly|monthly|yearly|annually|every\s+\w+|"
        r"\d+\s*times?|once|twice|thrice|rarely|often|sometimes|always|"
        r"never|per\s+(?:day|week|month|year)|setiap|kali)\b",
        re.IGNORECASE,
    ),
    "duration": re.compile(
        r"\b(?:\d+(?:[.,]\d+)*\s*(?:seconds?|minutes?|hours?|days?|"
        r"weeks?|months?|years?)|for\s+\d+|selama\s+\d+)\b",
        re.IGNORECASE,
    ),
    "quantity": re.compile(
        r"\b(?:\d+(?:[.,]\d+)*|one|two|three|four|five|six|seven|eight|"
        r"nine|ten|eleven|twelve|dozen|hundred|thousand|million|billion)\b",
        re.IGNORECASE,
    ),
    "datetime": re.compile(
        r"\b(?:\d{4}[-/]\d{1,2}(?:[-/]\d{1,2})?|"
        r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|"
        r"jul(?:y)?|aug(?:ust)?|sep(?:tember)?|oct(?:ober)?|nov(?:ember)?|"
        r"dec(?:ember)?)\s+\d{1,2}(?:,\s*\d{4})?|"
        r"\d{1,2}:\d{2}(?::\d{2})?|(?:19|20)\d{2})\b",
        re.IGNORECASE,
    ),
    "ordering": re.compile(
        r"\b(?:first|second|third|before|after|earlier|later|then|next|"
        r"previously|finally|kemudian|sebelum|sesudah|setelah)\b",
        re.IGNORECASE,
    ),
    "person": re.compile(r"\b[A-Z][a-z]{1,}\b"),
    "name": re.compile(r"\b[A-Z][a-z]{1,}\b"),
    "preference": re.compile(
        r"\b(?:prefer|like|love|favorite|favourite|enjoy|suka|favorit|"
        r"rather|instead)\b",
        re.IGNORECASE,
    ),
}


def answer_type_requirements(query: str) -> list[str]:
    """Return answer-type cues that the query explicitly asks for."""
    text = str(query or "")
    return [
        name
        for name, pattern in _ANSWER_TYPE_PATTERNS
        if pattern.search(text)
    ]


def answer_type_satisfied(query: str, evidence_text: str) -> bool:
    """Cheap evidence-sufficiency check for the requested answer type.

    This is intentionally conservative: unknown query types impose no extra
    requirement. It is used to keep turn-level matches from lifting purely
    topical context when the query asks for a number, date, duration, ordering,
    person, name, or preference that the evidence does not contain.
    """
    requirements = answer_type_requirements(query)
    if not requirements:
        return True
    text = str(evidence_text or "")
    for requirement in requirements:
        pattern = _ANSWER_EVIDENCE_PATTERNS.get(requirement)
        if pattern is None:
            continue
        if not pattern.search(text):
            return False
    return True

_COVERAGE_STOPWORDS = _STOPWORDS.union(
    {
        "what", "when", "where", "which", "who", "whom", "whose", "why",
        "how", "did", "does", "do", "is", "are", "was", "were", "have",
        "has", "had", "you", "your", "my", "me", "we", "our", "they",
        "them", "their", "it", "this", "that", "these", "those", "there",
        "here", "just", "new", "current", "currently", "really", "actually",
        "get", "got", "getting", "make", "made", "making", "know", "think",
        "want", "need", "like", "help", "tell", "give", "take", "took",
        "go", "going", "went", "come", "came", "see", "saw", "look",
        "looking", "use", "used", "using", "work", "working", "worked",
        "thing", "things", "stuff", "way", "ways", "lot", "lots", "bit",
        "some", "any", "many", "much", "more", "most", "very", "also",
        "about", "with", "from", "for", "and", "the",
    }
)


def _stem(word: str) -> str:
    value = word.lower()
    if len(value) > 4 and value.endswith("ies"):
        return value[:-3] + "y"
    if len(value) > 4 and value.endswith("es"):
        return value[:-2]
    if len(value) > 3 and value.endswith("s"):
        return value[:-1]
    return value


def query_coverage(query: str, evidence_text: str) -> float:
    """Fraction of query content terms/anchors present in the evidence.

    This is a lightweight lexical answerability check. It is deliberately
    separate from the semantic score so a topical-but-wrong entity or missing
    answer constraint can be rejected without an LLM call.
    """
    query_text = str(query or "")
    evidence = str(evidence_text or "")
    if not query_text.strip() or not evidence.strip():
        return 0.0
    query_terms = [
        _stem(token)
        for token in re.findall(r"[A-Za-z0-9]+", query_text.lower())
        if len(token) >= 3 and token not in _COVERAGE_STOPWORDS
    ]
    evidence_terms = {
        _stem(token)
        for token in re.findall(r"[A-Za-z0-9]+", evidence.lower())
        if len(token) >= 3
    }
    content_coverage = 0.0
    if query_terms:
        matched = sum(1 for term in query_terms if term in evidence_terms)
        content_coverage = matched / len(query_terms)
    anchors = [
        anchor
        for anchor in extract_query_anchors(query_text)
        if anchor.kind in {"entity", "date", "version", "number", "phrase"}
    ]
    anchor_coverage = 0.0
    if anchors:
        matched = 0.0
        total = 0.0
        for anchor in anchors:
            total += anchor.weight
            needle = anchor.text.lower()
            if anchor.kind == "phrase" or " " in needle:
                if needle in evidence.lower():
                    matched += anchor.weight
            elif re.search(
                rf"(?<![\w]){re.escape(needle)}(?![\w])", evidence.lower()
            ):
                matched += anchor.weight
        if total > 0.0:
            anchor_coverage = matched / total
    return max(0.0, min(1.0, max(content_coverage, anchor_coverage)))


def anchor_coverage_for_anchors(
    anchors: Sequence[QueryAnchor], evidence_text: str
) -> float:
    """Weighted fraction of the supplied anchors present in evidence."""
    if not anchors:
        return 1.0
    evidence = str(evidence_text or "").lower()
    matched = 0.0
    total = 0.0
    for anchor in anchors:
        total += anchor.weight
        needle = anchor.text.lower()
        if anchor.kind == "phrase" or " " in needle:
            if needle in evidence:
                matched += anchor.weight
        elif re.search(rf"(?<![\w]){re.escape(needle)}(?![\w])", evidence):
            matched += anchor.weight
    if total <= 0.0:
        return 1.0
    return max(0.0, min(1.0, matched / total))


def anchor_coverage(query: str, evidence_text: str) -> float:
    """Fraction of query entity/date/number anchors present in evidence.

    Returns 1.0 when the query has no such anchors, so the check is inert for
    generic queries instead of penalizing them.
    """
    anchors = [
        anchor
        for anchor in extract_query_anchors(query)
        if anchor.kind in {"entity", "date", "version", "number", "phrase"}
    ]
    return anchor_coverage_for_anchors(anchors, evidence_text)


def evidence_coverage(query: str, evidence_text: str) -> float:
    """Anchor coverage when the query has anchors, else content coverage."""
    anchors = [
        anchor
        for anchor in extract_query_anchors(query)
        if anchor.kind in {"entity", "date", "version", "number", "phrase"}
    ]
    if anchors:
        return anchor_coverage(query, evidence_text)
    return query_coverage(query, evidence_text)


__all__ = [
    "CANDIDATE_POOL",
    "RELATIVE_SCORE_MARGIN",
    "RRF_K",
    "STRONG_SEMANTIC_FLOOR",
    "QueryAnchor",
    "anchor_coverage",
    "anchor_coverage_for_anchors",
    "evidence_coverage",
    "is_advice_query",
    "anchor_match_score",
    "answer_type_requirements",
    "answer_type_satisfied",
    "apply_relative_margin",
    "apply_token_budget",
    "classify_query_profile",
    "estimate_context_tokens",
    "estimate_row_tokens",
    "evidence_source_kind",
    "extract_query_anchors",
    "fact_evidence_metadata",
    "fact_signal_metadata",
    "derive_evidence_metadata",
    "fused_rrf",
    "has_expansion_intent",
    "has_specific_anchor",
    "is_indonesian_query",
    "passes_signal_gate",
    "select_evidence_rows",
    "suggest_rrf_weights",
    "semantic_fallback_admits",
    "query_coverage",
    "rrf_component",
]
