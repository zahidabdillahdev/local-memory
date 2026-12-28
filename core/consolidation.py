"""Dream-lite: deterministic consolidation and first peer representation.

Phase 2B merges near-duplicate facts, resolves conservative negation
contradictions, optionally decays stale low-value facts, and writes a compact
representation. The deterministic builder is the default and makes no LLM
call; an optional daily LLM profile can be enabled explicitly. Every change is
auditable and reversible through ``fact_history``.
"""

from __future__ import annotations

import contextvars
import logging
import re
import threading
from datetime import datetime, timezone
from typing import Any, Iterable

try:
    from .embeddings import cosine
    from .runtime import spawn_context_thread
    from .store import normalize_text, query_terms, redact_secrets, utc_now
except ImportError:  # direct import from the plugin directory
    from core.embeddings import cosine
    from core.runtime import spawn_context_thread
    from core.store import normalize_text, query_terms, redact_secrets, utc_now

logger = logging.getLogger(__name__)

_NEGATION_RE = re.compile(
    r"(?i)\b(?:tidak|bukan|jangan|nggak|gak|never|not|no)\b"
)


def _tokens(text: str) -> set[str]:
    return set(query_terms(text, limit=40))


def _token_similarity(left: str, right: str) -> float:
    a, b = _tokens(left), _tokens(right)
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def _has_negation(text: str) -> bool:
    return bool(_NEGATION_RE.search(text or ""))


def _age_days(created_at: str) -> float:
    try:
        value = datetime.fromisoformat(str(created_at).replace("Z", "+00:00"))
        if value.tzinfo is None:
            value = value.replace(tzinfo=timezone.utc)
        return max(0.0, (datetime.now(timezone.utc) - value).total_seconds() / 86400.0)
    except (TypeError, ValueError, OverflowError):
        return 0.0


def _fact_score(fact: dict[str, Any]) -> float:
    """Score a fact for consolidation merge/cluster ordering.

    Uses the same recency-aware logic as _representation_priority so the
    deterministic profile and the merge pipeline agree on what is fresh.
    """
    recency_days = _age_days(
        str(fact.get("updated_at") or fact.get("created_at") or "")
    )
    recency_bonus = max(0.0, 1.0 - recency_days / 90.0)
    return (
        0.35 * float(fact.get("confidence") or 0.0)
        + 0.25 * float(fact.get("trust") or 0.0)
        + 0.25 * float(fact.get("importance") or 0.0)
        + 0.10 * min(1.0, float(fact.get("recall_count") or 0) / 10.0)
        + 0.05 * recency_bonus
    )


def _representation_priority(
    fact: dict[str, Any],
) -> tuple[float, float, int, str]:
    """Rank facts for deterministic profile selection.

    Importance is the primary signal, followed by a bounded recency bonus so
    recently created or updated facts compete fairly against stale high-use
    facts.  recall_count is capped logarithmically so legacy high counts do
    not permanently lock out newer entries.
    """
    recency_days = _age_days(
        str(fact.get("updated_at") or fact.get("created_at") or "")
    )
    recency_bonus = max(0.0, 1.0 - recency_days / 90.0)
    recall_capped = min(int(fact.get("recall_count") or 0), 10)
    return (
        float(fact.get("importance") or 0.0),
        recency_bonus,
        float(fact.get("confidence") or 0.0),
        recall_capped,
        str(fact.get("updated_at") or fact.get("created_at") or ""),
    )


def _clean_cut(value: str, room: int) -> str:
    """Cut at a sentence or word boundary when one is close enough."""

    if room <= 0:
        return ""
    cut = value[:room]
    sentence_ends = [
        match.end()
        for match in re.finditer(r"[.!?](?=\s|$)", cut)
    ]
    if sentence_ends and sentence_ends[-1] >= max(16, room // 4):
        return cut[: sentence_ends[-1]].rstrip()
    if " " in cut:
        cut = cut.rsplit(" ", 1)[0]
    return cut.rstrip(" ,.;:-")


def _shorten_profile_item(
    text: str,
    limit: int = 160,
    *,
    pinned: bool = False,
    fact_id: int | None = None,
) -> str:
    value = normalize_text(text)
    if len(value) <= limit:
        return value
    if pinned:
        suffix = f" [truncated; fact_id={fact_id}]" if fact_id else " [truncated]"
        room = max(0, int(limit) - len(suffix) - 3)
        if room < 8:
            return suffix.strip()
        cut = _clean_cut(value, room) or value[:room].rstrip()
        marker = " ..." if cut.endswith((".", "!", "?")) else "..."
        return cut + marker + suffix
    room = max(1, int(limit) - 3)
    cut = _clean_cut(value, room) or value[:room].rstrip()
    marker = " ..." if cut.endswith((".", "!", "?")) else "..."
    return cut + marker


_PROFILE_HEADING_RE = re.compile(
    r"^\s*(?:#{1,4}\s*)?(?:\*\*)?"
    r"(Identitas|Proyek[^:\n]*|Preferensi[^:\n]*|Keputusan[^:\n]*?)"
    r"(?:\*\*)?\s*:?\s*(.*)$",
    re.IGNORECASE,
)


def _canonical_profile_label(heading: str) -> str:
    lowered = heading.lower()
    if lowered.startswith("identitas"):
        return "Identitas"
    if lowered.startswith("proyek"):
        return "Proyek & Stack Aktif"
    if lowered.startswith("preferensi"):
        return "Preferensi Kerja & Gaya Komunikasi"
    return "Keputusan Penting"


def _parse_profile_text(text: str) -> list[tuple[str, str]]:
    sections: dict[str, list[str]] = {}
    current = ""
    for line in (text or "").splitlines():
        match = _PROFILE_HEADING_RE.match(line)
        if match and len(match.group(1).strip()) <= 48:
            current = _canonical_profile_label(match.group(1))
            sections.setdefault(current, [])
            remainder = match.group(2).strip()
            if remainder:
                sections[current].append(remainder)
            continue
        if current:
            cleaned = line.strip().lstrip("-*").strip()
            if cleaned:
                sections[current].append(cleaned)
    ordered = (
        "Identitas",
        "Proyek & Stack Aktif",
        "Preferensi Kerja & Gaya Komunikasi",
        "Keputusan Penting",
    )
    result: list[tuple[str, str]] = []
    for label in ordered:
        value = " ".join(sections.get(label) or []).strip()
        for prefix in (f"{label}:", f"{label.split()[-1]}:"):
            while value.lower().startswith(prefix.lower()):
                value = value[len(prefix) :].strip()
        if value:
            result.append((label, value))
    return result


def _fit_profile_sections(
    sections: list[tuple[str, str]], max_chars: int = 1200
) -> str:
    """Keep every section visible while fitting the profile budget."""
    cleaned = [
        (label, normalize_text(value))
        for label, value in sections
        if normalize_text(value)
    ]
    if not cleaned:
        return ""
    overhead = sum(len(label) + 2 for label, _ in cleaned) + len(cleaned) - 1
    budget = max(1, int(max_chars) - overhead)
    values = [value for _, value in cleaned]
    total = sum(len(value) for value in values)
    if total > budget:
        per_section = max(40, budget // len(values))
        trimmed: list[str] = []
        for value in values:
            if len(value) <= per_section:
                trimmed.append(value)
            else:
                cut = value[: max(1, per_section - 3)].rstrip()
                trimmed.append(cut + "...")
        values = trimmed
        # Give leftover room back to sections that were cut, evenly.
        leftover = budget - sum(len(value) for value in values)
        index = 0
        while leftover > 0 and index < len(values) * 8:
            cursor = index % len(values)
            if values[cursor].endswith("..."):
                original = cleaned[cursor][1]
                current = len(values[cursor]) - 3
                target = min(len(original), current + 1)
                values[cursor] = original[:target].rstrip() + "..."
                leftover = budget - sum(len(value) for value in values)
            index += 1
    lines = [
        f"{label}: {value}"
        for (label, _), value in zip(cleaned, values, strict=False)
    ]
    text = "\n".join(lines)
    while len(text) > max_chars:
        text = text[: max_chars - 3].rstrip() + "..."
    return text


class Consolidator:
    """Run one deterministic Dream-lite pass for a peer."""

    def __init__(
        self,
        store: Any,
        *,
        embeddings: Any = None,
        config: dict[str, Any] | None = None,
        llm: Any = None,
    ) -> None:
        self._store = store
        self._embeddings = embeddings
        self._config = config or {}
        self._llm = llm

    def _call_with_timeout(self, fn: Any, timeout: float) -> Any:
        box: dict[str, Any] = {}
        done = threading.Event()

        def work() -> None:
            try:
                box["value"] = fn()
            except Exception as exc:
                box["error"] = exc
            finally:
                done.set()

        # Preserve profile/auth scope across the timeout thread.
        context = contextvars.copy_context()
        thread = spawn_context_thread(
            lambda: context.run(work),
            name="local-memory-representation-timeout",
            daemon=True,
        )
        thread.start()
        if not done.wait(max(0.1, float(timeout))):
            raise TimeoutError(
                f"LLM representation exceeded {float(timeout):.1f}s"
            )
        if "error" in box:
            raise box["error"]
        return box.get("value")

    def _number(self, key: str, default: float) -> float:
        try:
            return float(self._config.get(key, default))
        except (TypeError, ValueError):
            return default

    def _vectors(self) -> dict[int, list[float]]:
        if self._embeddings is None:
            return {}
        try:
            raw = self._embeddings.vectors("fact")
        except Exception as exc:
            logger.debug("local-memory: consolidation vector export failed: %s", exc)
            return {}
        result: dict[int, list[float]] = {}
        for key, vector in raw.items():
            try:
                result[int(key)] = vector
            except (TypeError, ValueError):
                continue
        return result

    def _similarity(
        self,
        left: dict[str, Any],
        right: dict[str, Any],
        vectors: dict[int, list[float]],
    ) -> float:
        left_vector = vectors.get(int(left["id"]))
        right_vector = vectors.get(int(right["id"]))
        if left_vector and right_vector:
            return cosine(left_vector, right_vector)
        return _token_similarity(str(left.get("text") or ""), str(right.get("text") or ""))

    def _cluster(
        self,
        facts: list[dict[str, Any]],
        vectors: dict[int, list[float]],
        threshold: float,
    ) -> list[list[dict[str, Any]]]:
        clusters: list[list[dict[str, Any]]] = []
        for fact in sorted(facts, key=_fact_score, reverse=True):
            placed = False
            for cluster in clusters:
                if _has_negation(str(cluster[0].get("text") or "")) != _has_negation(
                    str(fact.get("text") or "")
                ):
                    continue
                if self._similarity(cluster[0], fact, vectors) >= threshold:
                    cluster.append(fact)
                    placed = True
                    break
            if not placed:
                clusters.append([fact])
        return clusters

    def _contradictions(
        self,
        facts: list[dict[str, Any]],
        vectors: dict[int, list[float]],
        *,
        threshold: float,
        dry_run: bool,
    ) -> list[dict[str, Any]]:
        changes: list[dict[str, Any]] = []
        active = [fact for fact in facts]
        for index, left in enumerate(active):
            for right in active[index + 1:]:
                if bool(left.get("pinned")) or bool(right.get("pinned")):
                    continue
                if str(left.get("category") or "") == "outcome" or str(
                    right.get("category") or ""
                ) == "outcome":
                    continue
                if _has_negation(str(left.get("text") or "")) == _has_negation(
                    str(right.get("text") or "")
                ):
                    continue
                score = self._similarity(left, right, vectors)
                if score < threshold:
                    continue
                overlap = _token_similarity(
                    str(left.get("text") or ""), str(right.get("text") or "")
                )
                if overlap < self._number(
                    "consolidation_contradiction_min_token_overlap", 0.5
                ):
                    continue
                left_key = (
                    str(left.get("created_at") or ""),
                    int(left.get("id") or 0),
                )
                right_key = (
                    str(right.get("created_at") or ""),
                    int(right.get("id") or 0),
                )
                newer, older = (
                    (left, right) if left_key >= right_key else (right, left)
                )
                if float(newer.get("confidence") or 0.0) + 0.15 < float(
                    older.get("confidence") or 0.0
                ):
                    continue
                changes.append(
                    {
                        "older": int(older["id"]),
                        "newer": int(newer["id"]),
                        "similarity": round(score, 4),
                        "older_text": older.get("text"),
                        "newer_text": newer.get("text"),
                    }
                )
                if not dry_run:
                    result = self._store.supersede_fact(
                        int(older["id"]),
                        int(newer["id"]),
                        reason="contradiction",
                    )
                    if result.get("status") == "superseded":
                        active = [
                            fact
                            for fact in active
                            if int(fact["id"]) != int(older["id"])
                        ]
                break
        return changes

    def _render_profile_group(
        self, items: list[dict[str, Any]], label: str, budget: int
    ) -> tuple[list[str], int]:
        header = f"{label}:"
        used = len(header) + 1
        group = [header]
        for fact in items:
            pinned = bool(fact.get("pinned"))
            fact_id = fact.get("id")
            prefix = "[pinned] " if pinned else ""
            if pinned:
                # Keep the full pinned rule when it fits. If the group budget
                # forces a trim, make the loss explicit and expose the fact id
                # so the agent can fetch the complete text.
                line_limit = max(30, max(1, int(budget)) - used - 3 - len(prefix))
                text = _shorten_profile_item(
                    fact.get("text"),
                    limit=line_limit,
                    pinned=True,
                    fact_id=int(fact_id) if fact_id is not None else None,
                )
            else:
                text = _shorten_profile_item(fact.get("text"))
            if not text:
                continue
            line = f"- {prefix}{text}"
            cost = len(line) + 1
            if used + cost > max(1, int(budget)):
                break
            group.append(line)
            used += cost
        if len(group) == 1:
            return [], 0
        return group, used

    def _filter_representation_facts(
        self, facts: Iterable[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        """Keep built-in mirrors out of Profile when Facts already skip them."""

        rows = list(facts)
        if not bool(self._config.get("skip_builtin_mirrors", True)):
            return rows
        return [
            row for row in rows if str(row.get("source") or "") != "builtin-memory"
        ]

    def _build_representation(
        self,
        facts: Iterable[dict[str, Any]],
        *,
        peer_id: str,
        max_facts: int,
        workspace_id: str = "hermes",
        scope_id: str = "",
    ) -> str:
        facts = self._filter_representation_facts(facts)
        layout = (
            ("user_pref", "Preferences"),
            ("project", "Projects"),
            ("tool", "Tools"),
            ("decision", "Decisions"),
            ("general", "Other"),
        )
        max_items = max(1, int(max_facts))
        max_chars = max(
            200,
            min(1400, int(self._number("representation_char_limit", 1400))),
        )
        header = f"Local memory profile for {peer_id} (generated {utc_now()[:10]})"
        content_budget = max(120, max_chars - len(header) - 2)
        weights = {
            "user_pref": 380,
            "project": 260,
            "tool": 260,
            "misc": 300,
        }
        weight_total = sum(weights.values())
        budgets = {
            key: max(
                1,
                min(
                    content_budget,
                    max(160, int(content_budget * weight / weight_total)),
                ),
            )
            for key, weight in weights.items()
        }

        grouped: dict[str, list[dict[str, Any]]] = {
            key: [] for key, _ in layout
        }
        for fact in facts:
            category = str(fact.get("category") or "general")
            if category not in grouped:
                category = "general"
            grouped[category].append(fact)
        for items in grouped.values():
            items.sort(key=_representation_priority, reverse=True)

        selected: dict[str, list[dict[str, Any]]] = {
            key: [] for key, _ in layout
        }
        cursor = 0
        total = 0
        while total < max_items:
            progressed = False
            for key, _ in layout:
                items = grouped[key]
                if cursor >= len(items):
                    continue
                selected[key].append(items[cursor])
                total += 1
                progressed = True
                if total >= max_items:
                    break
            if not progressed:
                break
            cursor += 1

        lines: list[str] = []
        used_total = 0
        for key, label in layout[:3]:
            rendered, used = self._render_profile_group(
                selected[key], label, budgets[key]
            )
            if rendered:
                lines.extend(rendered)
                used_total += used

        misc_budget = max(0, content_budget - used_total)
        decision_budget = misc_budget
        if selected["general"]:
            decision_budget = min(160, max(0, misc_budget - 160))
        rendered, used = self._render_profile_group(
            selected["decision"], "Decisions", decision_budget
        )
        if rendered:
            lines.extend(rendered)
            misc_budget -= used
        rendered, used = self._render_profile_group(
            selected["general"], "Other", misc_budget
        )
        if rendered:
            lines.extend(rendered)

        open_questions = self._open_question_items(
            peer_id=peer_id, workspace_id=workspace_id, scope_id=scope_id
        )
        if open_questions:
            used_chars = sum(1 + len(line) for line in lines)
            remaining = max(0, content_budget - used_chars)
            if remaining > 40:
                rendered, _ = self._render_profile_group(
                    open_questions,
                    "Open questions",
                    min(240, remaining),
                )
                if rendered:
                    lines.extend(rendered)

        if not lines:
            return ""
        text = "\n".join([header, *lines])
        if len(text) > max_chars:
            # Drop whole trailing lines rather than slicing a pinned
            # truncation marker (which includes its fact_id) in half.
            while len(lines) > 0 and len("\n".join([header, *lines])) > max_chars:
                lines.pop()
            text = "\n".join([header, *lines])
            if len(text) > max_chars:
                text = text[:max_chars].rstrip()
        return text

    def _build_llm_representation(
        self,
        facts: Iterable[dict[str, Any]],
        *,
        max_facts: int,
    ) -> str:
        if self._llm is None:
            return ""
        facts = self._filter_representation_facts(facts)
        selected = sorted(facts, key=_fact_score, reverse=True)[
            : max(1, min(30, int(max_facts)))
        ]
        if not selected:
            return ""
        context = "\n".join(
            f"- [{fact.get('category') or 'general'}] {fact.get('text') or ''}"
            for fact in selected
        )
        system_prompt = (
            "Buat profil memori pengguna yang ringkas dalam bahasa Indonesia. "
            "Balas HANYA dengan empat bagian berikut, tanpa markdown:\n"
            "Identitas: ...\n"
            "Proyek & Stack Aktif: ...\n"
            "Preferensi Kerja & Gaya Komunikasi: ...\n"
            "Keputusan Penting: ...\n"
            "Hanya gunakan fakta yang diberikan, jangan mengarang, jangan "
            "menyimpan rahasia. Setiap bagian maksimal 250 karakter dan total "
            "maksimal 1200 karakter."
        )
        request = {
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": "FAKTA:\n" + context},
            ],
            "temperature": 0,
            "max_tokens": 450,
            "timeout": 230,
            "purpose": "local-memory.representation",
        }
        try:
            result = self._llm.complete(
                **request, task="local_memory_representation"
            )
        except TypeError as exc:
            message = str(exc).lower()
            if "task" not in message and "unexpected keyword" not in message:
                raise
            result = self._llm.complete(**request)
        text = getattr(result, "text", "")
        if not text:
            try:
                text = result.choices[0].message.content
            except (AttributeError, IndexError, TypeError):
                text = ""
        raw = redact_secrets(normalize_text(text))
        if not raw:
            raise ValueError("representation model returned an empty profile")
        parsed = _parse_profile_text(raw)
        if parsed:
            return _fit_profile_sections(parsed)
        return raw[:1200]

    @staticmethod
    def _representation_scope_ids(scope_id: str) -> list[str]:
        value = str(scope_id or "").strip()
        return [""] if not value else ["", value]

    def _open_question_items(
        self, *, peer_id: str, workspace_id: str, scope_id: str
    ) -> list[dict[str, Any]]:
        """Unresolved conflict observations rendered under Open questions."""

        try:
            rows = self._store.list_conflicting_observations(
                status="candidate",
                peer_id=peer_id,
                workspace_id=workspace_id,
                scope_ids=self._representation_scope_ids(scope_id),
                limit=3,
                order="desc",
            )
        except Exception:
            return []
        items: list[dict[str, Any]] = []
        for row in rows:
            text = " ".join(str(row.get("text") or "").split())
            if not text:
                continue
            target = row.get("conflicts_with")
            if target:
                text = f"{text} (vs F#{int(target)})"
            items.append({"id": row.get("id"), "text": text, "pinned": False})
        return items

    def refresh_representation(
        self,
        *,
        peer_id: str = "local-user",
        workspace_id: str = "hermes",
        scope_id: str = "",
        max_facts: int | None = None,
    ) -> str:
        """Rebuild and persist the compact profile without a full Dream pass."""

        scope = str(scope_id or "").strip()
        facts = self._store.list_active_facts(
            peer_id=peer_id,
            workspace_id=workspace_id,
            scope_ids=self._representation_scope_ids(scope),
            limit=5000,
        )
        text = self._build_representation(
            facts,
            peer_id=peer_id,
            max_facts=int(
                max_facts
                if max_facts is not None
                else self._number("representation_max_facts", 12)
            ),
            workspace_id=workspace_id,
            scope_id=scope,
        )
        if text:
            self._store.save_representation(
                peer_id,
                text,
                workspace_id=workspace_id,
                scope_id=scope,
            )
        return text

    def run(
        self,
        *,
        peer_id: str = "local-user",
        workspace_id: str = "hermes",
        scope_id: str = "",
        dry_run: bool = False,
        build_representation: bool = True,
    ) -> dict[str, Any]:
        scope = str(scope_id or "").strip()
        run_id = (
            None
            if dry_run
            else self._store.record_consolidation_start(
                peer_id=peer_id, workspace_id=workspace_id
            )
        )
        facts = self._store.list_active_facts(
            peer_id=peer_id, workspace_id=workspace_id
        )
        representation_facts = self._store.list_active_facts(
            peer_id=peer_id,
            workspace_id=workspace_id,
            scope_ids=self._representation_scope_ids(scope),
            limit=5000,
        )
        vectors = self._vectors()
        merge_threshold = self._number("consolidation_merge_similarity", 0.84)
        contradiction_threshold = self._number(
            "consolidation_contradiction_similarity", 0.72
        )
        clusters: list[list[dict[str, Any]]] = []
        for fact_scope in {str(fact.get("scope_id") or "") for fact in facts}:
            scoped = [
                fact
                for fact in facts
                if str(fact.get("scope_id") or "") == fact_scope
                and not bool(fact.get("pinned"))
                and str(fact.get("category") or "") != "outcome"
            ]
            clusters.extend(self._cluster(scoped, vectors, merge_threshold))
        merged = 0
        cluster_details: list[dict[str, Any]] = []
        active_facts = list(facts)
        try:
            for cluster in clusters:
                if len(cluster) < 2:
                    continue
                canonical = max(cluster, key=_fact_score)
                removed = [
                    int(fact["id"])
                    for fact in cluster
                    if int(fact["id"]) != int(canonical["id"])
                ]
                if removed and not dry_run:
                    result = self._store.retire_duplicate_facts(
                        removed,
                        int(canonical["id"]),
                        reason="merge",
                    )
                    removed = [
                        int(item) for item in result.get("retired", [])
                    ]
                merged += len(removed)
                if removed:
                    active_facts = [
                        fact
                        for fact in active_facts
                        if int(fact["id"]) not in removed
                    ]
                    cluster_details.append(
                        {
                            "canonical": int(canonical["id"]),
                            "removed": removed,
                            "text": canonical.get("text"),
                        }
                    )

            contradictions: list[dict[str, Any]] = []
            for fact_scope in {str(fact.get("scope_id") or "") for fact in active_facts}:
                scoped = [
                    fact
                    for fact in active_facts
                    if str(fact.get("scope_id") or "") == fact_scope
                ]
                contradictions.extend(
                    self._contradictions(
                        scoped,
                        vectors,
                        threshold=contradiction_threshold,
                        dry_run=dry_run,
                    )
                )
            superseded = len(contradictions)
            if contradictions:
                removed = {item["older"] for item in contradictions}
                active_facts = [
                    fact for fact in active_facts if int(fact["id"]) not in removed
                ]

            decayed = 0
            if bool(self._config.get("consolidation_decay_enabled", False)):
                decay_days = self._number("consolidation_decay_days", 120)
                min_importance = self._number("consolidation_decay_min_importance", 0.35)
                for fact in list(active_facts):
                    if bool(fact.get("pinned")):
                        continue
                    if str(fact.get("category")) in {
                        "user_pref",
                        "decision",
                        "outcome",
                    }:
                        continue
                    if float(fact.get("recall_count") or 0) > 0:
                        continue
                    if float(fact.get("importance") or 0.0) >= min_importance:
                        continue
                    if _age_days(str(fact.get("created_at") or "")) < decay_days:
                        continue
                    if not dry_run:
                        self._store.forget_fact(
                            int(fact["id"]), reason="consolidation-decay"
                        )
                    active_facts = [
                        item for item in active_facts if int(item["id"]) != int(fact["id"])
                    ]
                    decayed += 1

            representation = ""
            representation_count = 0
            llm_calls = 0
            if build_representation and bool(
                self._config.get("representation_enabled", True)
            ):
                representation_model = "deterministic"
                if self._llm is not None and bool(
                    self._config.get("representation_llm_enabled", False)
                ):
                    try:
                        representation = self._call_with_timeout(
                            lambda: self._build_llm_representation(
                                representation_facts,
                                max_facts=max(
                                    20,
                                    int(
                                        self._number(
                                            "representation_max_facts", 12
                                        )
                                    ),
                                ),
                            ),
                            timeout=self._number("representation_llm_timeout", 240),
                        )
                        representation_model = (
                            str(getattr(self._llm, "model", "") or "llm")
                        )
                        llm_calls += 1
                    except Exception as exc:
                        logger.warning(
                            "local-memory: LLM representation failed, using deterministic: %s",
                            exc,
                        )
                        representation = ""
                if not representation:
                    representation = self._build_representation(
                        representation_facts,
                        peer_id=peer_id,
                        max_facts=int(
                            self._number("representation_max_facts", 12)
                        ),
                        workspace_id=workspace_id,
                        scope_id=scope,
                    )
                    representation_model = "deterministic"
                if representation and not dry_run:
                    self._store.save_representation(
                        peer_id,
                        representation,
                        model=representation_model,
                        source_run_id=run_id,
                        workspace_id=workspace_id,
                        scope_id=scope,
                        keep=int(self._number("representation_keep", 10)),
                    )
                    representation_count = 1

            result = {
                "run_id": run_id,
                "dry_run": dry_run,
                "peer_id": peer_id,
                "workspace_id": workspace_id,
                "scope_id": scope_id,
                "llm_calls": llm_calls,
                "facts_scanned": len(facts),
                "clusters": len(clusters),
                "merged": merged,
                "superseded": superseded,
                "decayed": decayed,
                "representations": representation_count,
                "cluster_details": cluster_details,
                "contradictions": contradictions,
                "representation": representation,
            }
            if run_id is not None:
                self._store.finish_consolidation_run(
                    run_id,
                    status="ok",
                    facts_scanned=len(facts),
                    clusters=len(clusters),
                    merged=merged,
                    superseded=superseded,
                    decayed=decayed,
                    representations=representation_count,
                    details={
                        "clusters": cluster_details,
                        "contradictions": contradictions,
                    },
                )
            return result
        except Exception as exc:
            if run_id is not None:
                self._store.finish_consolidation_run(
                    run_id,
                    status="failed",
                    facts_scanned=len(facts),
                    clusters=len(clusters),
                    merged=merged,
                    superseded=0,
                    decayed=0,
                    representations=0,
                    error=str(exc),
                )
            raise
