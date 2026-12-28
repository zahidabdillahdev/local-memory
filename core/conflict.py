"""Conservative conflict detection for durable fact writes.

The detector is intentionally abstention-first.  Semantic similarity narrows
candidate facts, while deterministic lexical/entity and contradiction signals
decide whether to refresh a duplicate, supersede a stale fact, stage an
ambiguous observation for review, or simply coexist.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Sequence, cast

try:
    from .store import normalize_text, query_terms
except ImportError:  # direct import from the plugin directory
    from core.store import normalize_text, query_terms

_NEGATION_RE = re.compile(r"(?i)\b(?:never|not|no|without)\b")
_UPDATE_CUE_RE = re.compile(
    r"(?i)\b(?:"
    r"now|currently|instead|rather|actually|correction|corrected|switch(?:ed)?|"
    r"moved?|migrated?|replaced?|no\s+longer|from\s+now\s+on"
    r")\b"
)

_ENTITY_RE = re.compile(r"\b[A-Za-z][A-Za-z0-9_.+#-]*\b")
_WORD_SEQUENCE_RE = re.compile(r"[^\W_]+(?:[._+#@/-][^\W_]+)*", re.UNICODE)


@dataclass(frozen=True)
class ConflictCandidate:
    fact: dict[str, Any]
    semantic: float
    lexical: float
    entity: float
    score: float

    @property
    def fact_id(self) -> int:
        return int(self.fact.get("id") or 0)


@dataclass(frozen=True)
class ConflictDecision:
    action: str
    reason: str
    fact_id: int | None = None
    score: float = 0.0
    semantic: float = 0.0
    lexical: float = 0.0
    entity: float = 0.0
    candidate_text: str = ""
    boundary: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {
            "action": self.action,
            "reason": self.reason,
            "fact_id": self.fact_id,
            "score": round(self.score, 4),
            "semantic": round(self.semantic, 4),
            "lexical": round(self.lexical, 4),
            "entity": round(self.entity, 4),
            "candidate_text": self.candidate_text,
            "boundary": self.boundary,
        }


def _tokens(text: Any) -> set[str]:
    tokens = set(query_terms(str(text or ""), limit=50))
    lowered = str(text or "").lower()
    for raw in re.findall(r"[a-z0-9_]+", lowered):
        if raw in {"never", "not", "no"}:
            tokens.add(f"neg:{raw}")
    return tokens


def _jaccard(left: set[str], right: set[str]) -> float:
    if not left or not right:
        return 0.0
    union = left | right
    return len(left & right) / len(union) if union else 0.0


_SHORT_FACT_CHARS = 120
_SHORT_DUPLICATE_THRESHOLD = 0.88
_CONTAINMENT_LEXICAL_FLOOR = 0.45

# Default audit coverage: with lexical features computed once per fact a full
# O(n^2) scan is cheap, so audit every pair up to this bound.  Larger sets keep
# a finite cap and report coverage.partial instead of silently hiding findings.
_AUTO_ALL_PAIRS_LIMIT = 150_000
_AUTO_CAPPED_PAIRS = 30_000


@dataclass(frozen=True)
class _FactFeatures:
    """Lexical features computed once per fact and reused for every pair."""

    text: str
    normalized: str
    tokens: frozenset[str]
    entities: frozenset[str]
    word_tokens: frozenset[str]
    sequence: tuple[str, ...]
    negation: bool
    update_cue: bool

    @classmethod
    def build(cls, text: Any) -> "_FactFeatures":
        value = str(text or "")
        normalized = normalize_text(value)
        casefolded = normalized.casefold()
        return cls(
            text=value,
            normalized=casefolded,
            tokens=frozenset(_tokens(value)),
            entities=frozenset(_entities(value)),
            word_tokens=frozenset(re.findall(r"[a-z0-9_]+", casefolded)),
            sequence=tuple(_WORD_SEQUENCE_RE.findall(normalized)),
            negation=has_negation(value),
            update_cue=has_update_cue(value),
        )


def _word_tokens(text: Any) -> set[str]:
    """Lowercase word tokens for conservative containment checks."""

    return set(re.findall(r"[a-z0-9_]+", normalize_text(text).casefold()))


def _tokens_contained_sets(
    left_tokens: frozenset[str], right_tokens: frozenset[str]
) -> bool:
    """True when the shorter fact's words are a subset of the longer one's."""

    if not left_tokens or not right_tokens:
        return False
    shorter, longer = (
        (left_tokens, right_tokens)
        if len(left_tokens) <= len(right_tokens)
        else (right_tokens, left_tokens)
    )
    if len(shorter) < 2:
        return False
    return shorter <= longer


def _tokens_contained(left: Any, right: Any) -> bool:
    """True when the shorter fact's words are a subset of the longer one's."""

    return _tokens_contained_sets(_word_tokens(left), _word_tokens(right))


def _entity_context_aligned(left: Any, right: Any) -> bool:
    """Require the same entity set (including both-empty) for containment."""

    return _entities(left) == _entities(right)


def _entities(text: Any) -> set[str]:
    result: set[str] = set()
    for raw in _ENTITY_RE.findall(str(text or "")):
        has_upper = any(char.isupper() for char in raw[1:])
        has_digit = any(char.isdigit() for char in raw)
        if has_upper or has_digit or raw.startswith(("#", "@")):
            result.add(raw.lower())
    return result


def _entity_overlap(left: set[str], right: set[str]) -> float:
    if not left or not right:
        return 0.0
    return len(left & right) / max(1, min(len(left), len(right)))


def has_negation(text: Any) -> bool:
    return bool(_NEGATION_RE.search(str(text or "")))


def has_update_cue(text: Any) -> bool:
    return bool(_UPDATE_CUE_RE.search(str(text or "")))


def _sequence_tokens(text: Any) -> list[str]:
    """Return language-neutral word tokens while preserving case and digits."""

    return _WORD_SEQUENCE_RE.findall(normalize_text(text))


def _is_value_token(token: str) -> bool:
    """Signal a concrete value without a natural-language slot lexicon.

    Uppercase letters after the first character, digits, and connector
    punctuation identify identifiers, versions, paths, and handles. Plain
    lowercase words remain prose and cannot by themselves turn a shared
    sentence frame into a slot replacement.
    """

    return (
        any(char.isupper() for char in token[1:])
        or any(char.isdigit() for char in token)
        or any(char in "._+#@/-" for char in token)
    )


def _single_value_update_sequences(
    old_tokens: Sequence[str], new_tokens: Sequence[str]
) -> bool:
    """Detect one replaced value-like span in precomputed token sequences."""

    if len(old_tokens) < 3 or len(new_tokens) < 3:
        return False
    prefix = 0
    limit = min(len(old_tokens), len(new_tokens))
    while (
        prefix < limit
        and old_tokens[prefix].casefold() == new_tokens[prefix].casefold()
    ):
        prefix += 1
    if prefix < 2:
        return False
    suffix = 0
    while (
        suffix < limit - prefix
        and old_tokens[-1 - suffix].casefold() == new_tokens[-1 - suffix].casefold()
    ):
        suffix += 1
    if prefix == 2 and suffix == 0:
        # A bare two-token frame such as "project uses X" can describe
        # complementary tools, so require a longer frame or an anchored tail.
        return False
    old_middle = old_tokens[prefix : len(old_tokens) - suffix]
    new_middle = new_tokens[prefix : len(new_tokens) - suffix]
    if not old_middle or not new_middle:
        return False
    old_value = all(_is_value_token(token) for token in old_middle)
    new_value = all(_is_value_token(token) for token in new_middle)
    return old_value or new_value


def _single_value_update(old_text: Any, new_text: Any) -> bool:
    """Detect one value-like span replaced inside a stable sentence frame.

    The check is structural: both statements must share at least two leading
    tokens, differ in exactly one contiguous middle span, and at least one side
    of that span must be composed only of value-like tokens. Subject changes,
    purpose changes, and wordy rewrites stay ambiguous instead of being
    promoted to updates.
    """

    return _single_value_update_sequences(
        _sequence_tokens(old_text), _sequence_tokens(new_text)
    )


def _scope_relation(left: dict[str, Any], right: dict[str, Any]) -> str:
    return (
        "same_scope"
        if str(left.get("scope_id") or "") == str(right.get("scope_id") or "")
        else "cross_scope"
    )


def _category_relation(left: dict[str, Any], right: dict[str, Any]) -> str:
    return (
        "same_category"
        if str(left.get("category") or "") == str(right.get("category") or "")
        else "cross_category"
    )


def _audit_fact_ref(fact: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": int(fact.get("id") or 0),
        "text": str(fact.get("text") or ""),
        "category": str(fact.get("category") or "general"),
        "scope_id": str(fact.get("scope_id") or ""),
        "pinned": bool(fact.get("pinned")),
    }


def audit_fact_conflicts(
    facts: Sequence[dict[str, Any]],
    *,
    max_pairs: int | None = None,
    near_duplicate_threshold: float = 0.82,
) -> dict[str, Any]:
    """Return a read-only duplicate/conflict audit grouped by boundary.

    The audit intentionally uses deterministic lexical and entity evidence.
    It never writes, never auto-supersedes, and never loads embeddings.
    Lexical features are computed once per fact, so the pair loop only compares
    precomputed sets and token sequences.  ``max_pairs=None`` audits every pair
    when the fact set is at or below ``_AUTO_ALL_PAIRS_LIMIT`` and otherwise
    falls back to a finite cap so coverage is reported honestly.
    """

    active = [
        dict(fact)
        for fact in facts
        if int(fact.get("id") or 0)
    ]
    total_pairs = len(active) * (len(active) - 1) // 2
    if max_pairs is None:
        effective_max_pairs = (
            total_pairs
            if total_pairs <= _AUTO_ALL_PAIRS_LIMIT
            else _AUTO_CAPPED_PAIRS
        )
    else:
        effective_max_pairs = max(1, int(max_pairs))
    features = [_FactFeatures.build(fact.get("text")) for fact in active]
    scopes = [str(fact.get("scope_id") or "") for fact in active]
    categories = [str(fact.get("category") or "general") for fact in active]
    groups: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    evaluated = 0
    truncated = False
    for index in range(len(active)):
        if truncated:
            break
        left = active[index]
        left_features = features[index]
        left_scope = scopes[index]
        left_category = categories[index]
        for right_index in range(index + 1, len(active)):
            if evaluated >= effective_max_pairs:
                truncated = True
                break
            evaluated += 1
            right = active[right_index]
            right_features = features[right_index]
            lexical = _jaccard(left_features.tokens, right_features.tokens)
            entity = _entity_overlap(
                left_features.entities, right_features.entities
            )
            score = max(lexical, 0.70 * lexical + 0.30 * entity)
            exact = left_features.normalized == right_features.normalized
            slot_update = (
                _single_value_update_sequences(
                    left_features.sequence, right_features.sequence
                )
                or _single_value_update_sequences(
                    right_features.sequence, left_features.sequence
                )
            )
            negation_flip = (
                left_features.negation != right_features.negation
            )
            update_cue = (
                left_features.update_cue or right_features.update_cue
            )
            contained = (
                lexical >= _CONTAINMENT_LEXICAL_FLOOR
                and _tokens_contained_sets(
                    left_features.word_tokens,
                    right_features.word_tokens,
                )
                and left_features.entities == right_features.entities
            )
            right_scope = scopes[right_index]
            right_category = categories[right_index]
            scope_relation = (
                "same_scope" if left_scope == right_scope else "cross_scope"
            )
            category_relation = (
                "same_category"
                if left_category == right_category
                else "cross_category"
            )
            same_boundary = (
                scope_relation == "same_scope"
                and category_relation == "same_category"
            )
            kind = ""
            reason = ""
            if exact:
                kind = "duplicate"
                reason = "exact duplicate text"
            elif (
                (lexical >= near_duplicate_threshold or contained)
                and not negation_flip
                and not slot_update
                and not update_cue
            ):
                kind = "duplicate"
                reason = "near-duplicate text"
            elif (slot_update and lexical >= 0.30) or (
                negation_flip and lexical >= 0.45
            ) or (update_cue and lexical >= 0.55):
                kind = "conflict"
                if slot_update:
                    reason = "single-valued slot differs"
                elif negation_flip:
                    reason = "negation reverses the fact"
                else:
                    reason = "explicit update cue changes the fact"
            elif not same_boundary and (
                lexical >= 0.55 or (entity >= 0.50 and lexical >= 0.30)
            ):
                kind = "review"
                reason = (
                    f"{scope_relation.replace('_', '-')} and "
                    f"{category_relation.replace('_', '-')} similarity needs review"
                )
            if not kind:
                continue
            left_ref = _audit_fact_ref(left)
            right_ref = _audit_fact_ref(right)
            pair = {
                "left": left_ref,
                "right": right_ref,
                "reason": reason,
                "scope_relation": scope_relation,
                "category_relation": category_relation,
                "review_required": (
                    kind != "conflict" or not same_boundary
                ),
                "evidence": {
                    "lexical": round(lexical, 4),
                    "entity": round(entity, 4),
                    "score": round(score, 4),
                    "shared_entities": sorted(
                        left_features.entities & right_features.entities
                    ),
                    "negation_flip": negation_flip,
                    "update_cue": update_cue,
                    "single_value_update": slot_update,
                    "contained": contained,
                },
            }
            groups.setdefault(
                (kind, scope_relation, category_relation), []
            ).append(pair)
    kind_order = {"duplicate": 0, "conflict": 1, "review": 2}
    grouped = [
        {
            "kind": key[0],
            "scope_relation": key[1],
            "category_relation": key[2],
            "count": len(pairs),
            "pairs": pairs,
        }
        for key, pairs in groups.items()
    ]
    grouped.sort(
        key=lambda item: (
            kind_order.get(item["kind"], 9),
            item["scope_relation"],
            item["category_relation"],
        )
    )
    totals = {"duplicate": 0, "conflict": 0, "review": 0}
    for group in grouped:
        totals[group["kind"]] += int(group["count"])
    return {
        "read_only": True,
        "facts_scanned": len(active),
        "pairs_scanned": evaluated,
        "pairs_total": total_pairs,
        "max_pairs": effective_max_pairs,
        "truncated": truncated,
        "totals": totals,
        "groups": grouped,
    }


class ConflictDetector:
    """Narrow active-fact candidates and classify a proposed fact."""

    def __init__(
        self,
        store: Any,
        *,
        embedder: Any = None,
        embeddings: Any = None,
        config: dict[str, Any] | None = None,
    ) -> None:
        self._store = store
        self._embedder = embedder
        self._embeddings = embeddings
        self._config = config or {}

    def _number(self, key: str, default: float) -> float:
        try:
            return float(self._config.get(key, default))
        except (TypeError, ValueError):
            return default

    def _cross_source_policy(self) -> str:
        value = str(
            self._config.get("reconciliation_cross_source_policy", "uncertainty")
            or "uncertainty"
        ).strip().lower()
        return value if value in {"uncertainty", "supersede"} else "uncertainty"

    def _authority_block(
        self,
        candidate: ConflictCandidate,
        *,
        provenance_kind: str = "",
        confidence: float | None = None,
    ) -> str:
        """Return a review reason when a supersede must not happen.

        A supersede never replaces a human-owned fact, never crosses a
        provenance boundary by default, and never lowers confidence below the
        configured floor or the target's own confidence.
        """

        fact = candidate.fact
        if bool(fact.get("pinned")) or str(
            fact.get("trust_tier") or ""
        ).strip().lower() == "human_direct":
            return "human-owned fact requires review before replacement"
        old_provenance = str(fact.get("provenance_kind") or "").strip().lower()
        new_provenance = str(provenance_kind or "").strip().lower()
        if (
            old_provenance
            and new_provenance
            and old_provenance != new_provenance
            and self._cross_source_policy() == "uncertainty"
        ):
            return (
                f"cross-source conflict: {old_provenance} -> {new_provenance}; "
                "authoritative record preserved"
            )
        if confidence is not None:
            try:
                score = float(confidence)
            except (TypeError, ValueError):
                score = None
            if score is not None:
                floor = self._number("reconcile_confidence_floor", 0.7)
                if score < floor:
                    return (
                        f"confidence {score:.2f} is below the reconciliation "
                        f"floor {floor:.2f}"
                    )
                target_confidence = fact.get("confidence")
                try:
                    target_score = (
                        float(target_confidence)
                        if target_confidence is not None
                        else None
                    )
                except (TypeError, ValueError):
                    target_score = None
                # Preserve the pre-v24 tolerance: a slightly lower confidence
                # still updates, but a clearly lower one waits for review.
                if target_score is not None and score + 0.15 < target_score:
                    return "lower-confidence update needs review"
        return ""

    @staticmethod
    def compatible_category(left: str, right: str) -> bool:
        # Deliberately strict: cross-category updates are staged as ambiguous
        # rather than risking a false retirement.
        return str(left or "general") == str(right or "general")

    def _semantic_scores(
        self,
        text: str,
        candidate_ids: Sequence[int],
    ) -> dict[int, float]:
        if self._embedder is None or self._embeddings is None or not candidate_ids:
            return {}
        try:
            embed_one = getattr(self._embedder, "embed_one", None)
            if callable(embed_one):
                vector = embed_one(text)
            else:
                vector = self._embedder.embed_query(text)
            if not vector:
                return {}
            raw = self._embeddings.scores(
                vector,
                "fact",
                candidate_ids=[str(item) for item in candidate_ids],
                limit=max(20, len(candidate_ids)),
            )
        except Exception:
            return {}
        result: dict[int, float] = {}
        for key, value in raw.items():
            try:
                result[int(key)] = max(0.0, min(1.0, float(value)))
            except (TypeError, ValueError):
                continue
        return result

    def candidates(
        self,
        text: str,
        *,
        category: str = "general",
        peer_id: str = "local-user",
        workspace_id: str = "hermes",
        scope_id: str = "",
        limit: int = 8,
    ) -> list[ConflictCandidate]:
        clean = normalize_text(text)
        if not clean:
            return []
        narrow = getattr(self._store, "conflict_candidate_rows", None)
        if callable(narrow):
            rows = narrow(
                clean,
                category=category,
                peer_id=peer_id,
                workspace_id=workspace_id,
                scope_id=scope_id,
                lexical_limit=200,
                recent_limit=200,
            )
        else:
            rows = self._store.list_active_facts(
                peer_id=peer_id,
                workspace_id=workspace_id,
                scope_ids=[str(scope_id or "")],
                limit=1000,
            )
        rows = [
            row
            for row in rows
            if self.compatible_category(category, str(row.get("category") or "general"))
        ]

        # Add semantically nearest facts beyond the lexical/recent window.
        # ``scores`` without candidate_ids searches the whole index, so newer
        # or older valid targets are not hidden behind the old 1,000-row scan.
        semantic_global: dict[str, float] = {}
        if self._embedder is not None and self._embeddings is not None:
            try:
                embed_one = getattr(self._embedder, "embed_one", None)
                vector = (
                    embed_one(clean)
                    if callable(embed_one)
                    else self._embedder.embed_query(clean)
                )
                if vector:
                    semantic_global = self._embeddings.scores(
                        vector, "fact", limit=max(50, int(limit) * 10)
                    )
                    seen_ids = {int(row["id"]) for row in rows}
                    for key in semantic_global:
                        try:
                            fact_id = int(key)
                        except (TypeError, ValueError):
                            continue
                        if fact_id in seen_ids:
                            continue
                        fact = self._store.get_fact(
                            fact_id,
                            workspace_id=workspace_id,
                            scope_ids=[str(scope_id or "")],
                        )
                        if fact is None:
                            continue
                        if str(fact.get("peer_id") or "") != str(peer_id):
                            continue
                        if not self.compatible_category(
                            category, str(fact.get("category") or "general")
                        ):
                            continue
                        seen_ids.add(fact_id)
                        rows.append(fact)
            except Exception:
                semantic_global = {}
        if not rows:
            return []
        ids = [int(row["id"]) for row in rows]
        semantic = {
            **self._semantic_scores(clean, ids),
        }
        for key, value in semantic_global.items():
            try:
                semantic[int(key)] = max(
                    float(value), semantic.get(int(key), 0.0)
                )
            except (TypeError, ValueError):
                continue
        new_tokens = _tokens(clean)
        new_entities = _entities(clean)
        candidates: list[ConflictCandidate] = []
        for row in rows:
            fact_id = int(row["id"])
            old_text = str(row.get("text") or "")
            lexical = _jaccard(new_tokens, _tokens(old_text))
            entity = _entity_overlap(new_entities, _entities(old_text))
            semantic_score = semantic.get(fact_id, 0.0)
            score = max(
                semantic_score,
                lexical,
                0.70 * lexical + 0.30 * entity,
            )
            if (
                semantic_score >= self._number("conflict_candidate_vector", 0.55)
                or lexical >= self._number("conflict_candidate_lexical", 0.30)
                or entity >= self._number("conflict_candidate_entity", 0.50)
            ):
                candidates.append(
                    ConflictCandidate(
                        fact=row,
                        semantic=semantic_score,
                        lexical=lexical,
                        entity=entity,
                        score=score,
                    )
                )
        candidates.sort(
            key=lambda item: (
                item.score,
                item.semantic,
                item.lexical,
                int(item.fact.get("id") or 0),
            ),
            reverse=True,
        )
        return candidates[: max(1, int(limit))]

    def classify(
        self,
        text: str,
        candidate: ConflictCandidate | None,
        *,
        category: str = "general",
        provenance_kind: str = "",
        confidence: float | None = None,
    ) -> ConflictDecision:
        del category
        if candidate is None:
            return ConflictDecision("coexist", "no conflict candidate")
        old_text = str(candidate.fact.get("text") or "")
        clean = normalize_text(text)
        exact = clean.casefold() == normalize_text(old_text).casefold()
        duplicate_threshold = self._number("conflict_duplicate_threshold", 0.94)
        auto_threshold = self._number("auto_supersede_threshold", 0.72)
        review_threshold = self._number("conflict_review_threshold", 0.72)
        negation_flip = has_negation(clean) != has_negation(old_text)
        update_cue = has_update_cue(clean)
        slot_update = _single_value_update(old_text, clean)

        short_pair = (
            len(clean) < _SHORT_FACT_CHARS
            and len(normalize_text(old_text)) < _SHORT_FACT_CHARS
        )
        threshold = _SHORT_DUPLICATE_THRESHOLD if short_pair else duplicate_threshold
        contained = (
            short_pair
            and _entity_context_aligned(clean, old_text)
            and _tokens_contained(clean, old_text)
        )
        similar = (
            candidate.lexical >= 0.78
            and max(candidate.semantic, candidate.lexical) >= threshold
        ) or (
            contained
            and candidate.lexical >= _CONTAINMENT_LEXICAL_FLOOR
            and candidate.semantic >= 0.0
        )

        if exact or (
            similar
            and not negation_flip
            and not update_cue
            and not slot_update
        ):
            return ConflictDecision(
                "duplicate",
                "duplicate mention; refresh trust/recency",
                fact_id=candidate.fact_id,
                score=candidate.score,
                semantic=candidate.semantic,
                lexical=candidate.lexical,
                entity=candidate.entity,
                candidate_text=old_text,
            )

        high_confidence = candidate.score >= auto_threshold
        if high_confidence and negation_flip and candidate.lexical >= 0.30:
            reason = "high-confidence negation reversal"
        elif high_confidence and update_cue and (
            candidate.semantic >= auto_threshold or candidate.lexical >= 0.25
        ):
            reason = "high-confidence explicit update"
        elif high_confidence and slot_update:
            reason = "high-confidence single-valued update"
        else:
            reason = ""

        if reason:
            blocked_reason = self._authority_block(
                candidate,
                provenance_kind=provenance_kind,
                confidence=confidence,
            )
            if blocked_reason:
                return ConflictDecision(
                    "ambiguous",
                    blocked_reason,
                    fact_id=candidate.fact_id,
                    score=candidate.score,
                    semantic=candidate.semantic,
                    lexical=candidate.lexical,
                    entity=candidate.entity,
                    candidate_text=old_text,
                )
            return ConflictDecision(
                "supersede",
                reason,
                fact_id=candidate.fact_id,
                score=candidate.score,
                semantic=candidate.semantic,
                lexical=candidate.lexical,
                entity=candidate.entity,
                candidate_text=old_text,
            )

        if candidate.score >= review_threshold or candidate.semantic >= auto_threshold:
            return ConflictDecision(
                "ambiguous",
                "similar active fact needs review before replacement",
                fact_id=candidate.fact_id,
                score=candidate.score,
                semantic=candidate.semantic,
                lexical=candidate.lexical,
                entity=candidate.entity,
                candidate_text=old_text,
            )
        return ConflictDecision(
            "coexist",
            "related facts can coexist",
            fact_id=candidate.fact_id,
            score=candidate.score,
            semantic=candidate.semantic,
            lexical=candidate.lexical,
            entity=candidate.entity,
            candidate_text=old_text,
        )

    def detect(
        self,
        text: str,
        *,
        category: str = "general",
        peer_id: str = "local-user",
        workspace_id: str = "hermes",
        scope_id: str = "",
        provenance_kind: str = "",
        confidence: float | None = None,
    ) -> ConflictDecision:
        candidates = self.candidates(
            text,
            category=category,
            peer_id=peer_id,
            workspace_id=workspace_id,
            scope_id=scope_id,
        )
        return self.classify(
            text,
            candidates[0] if candidates else None,
            category=category,
            provenance_kind=provenance_kind,
            confidence=confidence,
        )

    def detect_boundary(
        self,
        text: str,
        *,
        category: str = "general",
        peer_id: str = "local-user",
        workspace_id: str = "hermes",
        scope_id: str = "",
    ) -> ConflictDecision | None:
        """Find a conflict candidate outside the exact scope/category slot.

        Cross-boundary matches are review-only.  They are never auto-promoted
        to a supersede decision, because the same text can be valid in another
        project scope or category.
        """

        if self._store is None or category == "outcome":
            return None
        clean = normalize_text(text)
        if not clean:
            return None
        narrow = getattr(self._store, "conflict_boundary_rows", None)
        rows: list[dict[str, Any]]
        if callable(narrow):
            rows = cast(
                list[dict[str, Any]],
                narrow(
                    clean,
                    category=category,
                    peer_id=peer_id,
                    workspace_id=workspace_id,
                    scope_id=scope_id,
                    lexical_limit=200,
                    recent_limit=200,
                ),
            )
        else:
            rows = cast(
                list[dict[str, Any]],
                self._store.list_active_facts(
                    peer_id=peer_id,
                    workspace_id=workspace_id,
                    all_scopes=True,
                    limit=500,
                ),
            )
        candidates: list[ConflictCandidate] = []
        for row in rows:
            row_category = str(row.get("category") or "general")
            row_scope = str(row.get("scope_id") or "")
            if row_category == "outcome":
                continue
            if row_category == str(category) and row_scope == str(scope_id or ""):
                continue
            old_text = str(row.get("text") or "")
            lexical = _jaccard(_tokens(clean), _tokens(old_text))
            entity = _entity_overlap(_entities(clean), _entities(old_text))
            score = max(lexical, 0.70 * lexical + 0.30 * entity)
            if lexical < 0.30 and entity < 0.50:
                continue
            candidates.append(
                ConflictCandidate(
                    fact=row,
                    semantic=0.0,
                    lexical=lexical,
                    entity=entity,
                    score=score,
                )
            )
        candidates.sort(
            key=lambda item: (
                item.score,
                item.lexical,
                int(item.fact.get("id") or 0),
            ),
            reverse=True,
        )
        for candidate in candidates[:5]:
            old_text = str(candidate.fact.get("text") or "")
            slot_update = _single_value_update(old_text, clean)
            negation_flip = has_negation(clean) != has_negation(old_text)
            decided = self.classify(clean, candidate, category=category)
            if not (
                (slot_update and candidate.lexical >= 0.30)
                or (negation_flip and candidate.lexical >= 0.45)
                or decided.action in {"supersede", "ambiguous"}
            ):
                continue
            row_category = str(candidate.fact.get("category") or "general")
            row_scope = str(candidate.fact.get("scope_id") or "")
            cross_scope = row_scope != str(scope_id or "")
            cross_category = row_category != str(category)
            boundary = (
                "cross_scope_and_category"
                if cross_scope and cross_category
                else "cross_scope"
                if cross_scope
                else "cross_category"
            )
            if slot_update:
                reason = f"{boundary.replace('_', '-')} single-valued update needs review"
            elif negation_flip:
                reason = f"{boundary.replace('_', '-')} negation reversal needs review"
            else:
                reason = f"{boundary.replace('_', '-')} similar fact needs review"
            return ConflictDecision(
                "ambiguous",
                reason,
                fact_id=candidate.fact_id,
                score=candidate.score,
                semantic=candidate.semantic,
                lexical=candidate.lexical,
                entity=candidate.entity,
                candidate_text=old_text,
                boundary=boundary,
            )
        return None


__all__ = [
    "ConflictCandidate",
    "ConflictDecision",
    "ConflictDetector",
    "audit_fact_conflicts",
    "has_negation",
    "has_update_cue",
]