"""Lightweight SQLite entity-co-occurrence graph for session recall.

This is the local-first analogue of Hindsight's graph arm. It indexes entities
from session cards/titles/summaries into the same SQLite database, then expands
from seed sessions through shared entities. No external graph database or LLM
calls are required.
"""

from __future__ import annotations

import math
import re
import sqlite3
import threading
from typing import Any, Sequence

try:  # package import from the provider
    from .retrieval import _COMMON_STARTS, _STOPWORDS, extract_query_anchors
    from .store import query_terms
except ImportError:  # direct import from the plugin directory
    from core.retrieval import _COMMON_STARTS, _STOPWORDS, extract_query_anchors
    from core.store import query_terms


GRAPH_SCHEMA = """
CREATE TABLE IF NOT EXISTS session_entities (
    session_id TEXT NOT NULL,
    entity     TEXT NOT NULL,
    weight     REAL NOT NULL DEFAULT 1.0,
    PRIMARY KEY (session_id, entity)
);

CREATE INDEX IF NOT EXISTS idx_session_entities_entity
    ON session_entities (entity, session_id);

CREATE TABLE IF NOT EXISTS graph_meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
"""

_ENTITY_STOPWORDS = frozenset(_COMMON_STARTS) | frozenset(_STOPWORDS) | frozenset(
    {
        "user",
        "users",
        "assistant",
        "human",
        "system",
        "date",
        "dates",
        "entity",
        "entities",
        "number",
        "numbers",
        "pref",
        "prefs",
        "q",
        "monday",
        "tuesday",
        "wednesday",
        "thursday",
        "friday",
        "saturday",
        "sunday",
        "senin",
        "selasa",
        "rabu",
        "kamis",
        "jumat",
        "sabtu",
        "minggu",
        "january",
        "february",
        "march",
        "april",
        "may",
        "june",
        "july",
        "august",
        "september",
        "october",
        "november",
        "december",
        "januari",
        "februari",
        "maret",
        "mei",
        "juni",
        "juli",
        "agustus",
        "oktober",
        "desember",
        "make",
        "made",
        "however",
        "sure",
        "wow",
        "congratulations",
        "congrats",
        "based",
        "given",
        "new",
        "overall",
        "great",
        "good",
        "best",
        "let",
        "like",
        "just",
        "really",
        "actually",
        "also",
        "get",
        "got",
        "use",
        "used",
        "using",
        "know",
        "think",
        "want",
        "need",
        "see",
        "look",
        "work",
        "working",
        "thing",
        "things",
        "way",
        "ways",
        "lot",
        "lots",
        "bit",
        "some",
        "any",
        "many",
        "much",
        "more",
        "most",
        "very",
        "there",
        "here",
        "now",
        "then",
        "once",
        "since",
        "yeah",
        "yes",
        "no",
        "not",
        "don",
        "doesn",
        "didn",
        "can",
        "could",
        "should",
        "would",
        "will",
        "shall",
        "might",
        "must",
    }
)


def _valid_entity(entity: str) -> bool:
    if not entity or entity in _ENTITY_STOPWORDS:
        return False
    if len(entity) < 2:
        return False
    if re.fullmatch(r"[\d:./-]+", entity):
        return False
    if re.match(r"^\d{4}-\d{2}", entity):
        return False
    return True


def _normalize_entity(value: Any) -> str:
    text = " ".join(str(value or "").strip().lower().split())
    text = re.sub(r"^[^\w]+", "", text)
    text = re.sub(r"[^\w]+$", "", text)
    if text.endswith("'s"):
        text = text[:-2]
    return text


def _card_entities(card: str) -> list[str]:
    match = re.search(r"Entities:\s*([^|]+)", str(card or ""))
    if not match:
        return []
    return [
        _normalize_entity(part)
        for part in match.group(1).split(",")
        if _normalize_entity(part)
    ]


def _mid_sentence_entities(text: str) -> list[str]:
    """Capitalized tokens that are not merely sentence starters."""
    found: list[str] = []
    for match in re.finditer(r"(?<=[a-z0-9,;:]\s)([A-Z][\w+#.-]*)", text):
        entity = _normalize_entity(match.group(1))
        if _valid_entity(entity):
            found.append(entity)
    for match in re.finditer(r"\b([A-Z][A-Z0-9+#.-]{1,})\b", text):
        entity = _normalize_entity(match.group(1))
        if _valid_entity(entity):
            found.append(entity)
    return found


def _text_entities(text: str) -> list[str]:
    return _mid_sentence_entities(text)


def extract_entities(
    title: str = "",
    summary: str = "",
    card: str = "",
    *,
    allowed: set[str] | None = None,
) -> dict[str, float]:
    """Return entity -> weight for one session.

    Card entities are trusted only when they also look like a proper name in
    running text. This removes sentence-start noise such as "However" or
    "Make" that a naive capitalizer would treat as an entity.
    """
    weighted: dict[str, float] = {}
    for entity in _card_entities(card):
        if _valid_entity(entity) and (allowed is None or entity in allowed):
            weighted[entity] = max(weighted.get(entity, 0.0), 1.0)
    for entity in _text_entities(" ".join((title, summary, card))):
        if _valid_entity(entity):
            weighted[entity] = max(weighted.get(entity, 0.0), 0.6)
    return weighted


class SessionGraph:
    """SQLite-backed entity co-occurrence graph for one memory database."""

    def __init__(self, conn: sqlite3.Connection, lock: threading.RLock) -> None:
        self._conn = conn
        self._lock = lock
        with self._lock, self._conn:
            self._conn.executescript(GRAPH_SCHEMA)

    @staticmethod
    def signature(summaries: Sequence[dict[str, Any]]) -> str:
        return (
            f"v4:{len(summaries)}:"
            f"{max((str(r.get('updated_at') or '') for r in summaries), default='')}"
        )

    def is_stale(self, count: int, max_updated: str) -> bool:
        signature = f"v4:{int(count)}:{max_updated or ''}"
        with self._lock:
            row = self._conn.execute(
                "SELECT value FROM graph_meta WHERE key = 'index_signature'"
            ).fetchone()
        return row is None or str(row["value"]) != signature

    def ensure_index(self, summaries: Sequence[dict[str, Any]]) -> None:
        signature = self.signature(summaries)
        with self._lock:
            row = self._conn.execute(
                "SELECT value FROM graph_meta WHERE key = 'index_signature'"
            ).fetchone()
            if row is not None and str(row["value"]) == signature:
                return

        # First pass: entities that occur mid-sentence somewhere in the corpus.
        allowed: set[str] = set()
        for summary in summaries:
            text = " ".join(
                (
                    str(summary.get("title") or ""),
                    str(summary.get("summary") or ""),
                    str(summary.get("card") or ""),
                )
            )
            allowed.update(_mid_sentence_entities(text))

        per_session: list[tuple[str, dict[str, float]]] = []
        document_frequency: dict[str, int] = {}
        for summary in summaries:
            session_id = str(summary.get("session_id") or "")
            if not session_id:
                continue
            entities = extract_entities(
                str(summary.get("title") or ""),
                str(summary.get("summary") or ""),
                str(summary.get("card") or ""),
                allowed=allowed,
            )
            per_session.append((session_id, entities))
            for entity in entities:
                document_frequency[entity] = document_frequency.get(entity, 0) + 1

        total = max(1, len(per_session))
        rows: list[tuple[str, str, float]] = []
        for session_id, entities in per_session:
            for entity, base_weight in entities.items():
                df = max(1, document_frequency.get(entity, 1))
                idf = 1.0 + math.log((total + 1) / (df + 1))
                rows.append((session_id, entity, float(base_weight * idf)))
        with self._lock, self._conn:
            self._conn.execute("DELETE FROM session_entities")
            self._conn.executemany(
                "INSERT OR REPLACE INTO session_entities "
                "(session_id, entity, weight) VALUES (?, ?, ?)",
                rows,
            )
            self._conn.execute(
                "INSERT OR REPLACE INTO graph_meta (key, value) VALUES "
                "('index_signature', ?)",
                (signature,),
            )

    def _query_entities(self, query: str) -> set[str]:
        entities = {
            _normalize_entity(anchor.text)
            for anchor in extract_query_anchors(query)
            if anchor.kind == "entity"
        }
        terms = {
            _normalize_entity(term)
            for term in query_terms(query, limit=24)
            if len(_normalize_entity(term)) >= 3
        }
        if terms:
            placeholders = ",".join("?" for _ in terms)
            with self._lock:
                rows = self._conn.execute(
                    f"SELECT DISTINCT entity FROM session_entities "
                    f"WHERE entity IN ({placeholders})",
                    tuple(sorted(terms)),
                ).fetchall()
            entities.update(str(row["entity"]) for row in rows)
        entities.discard("")
        return entities

    @staticmethod
    def _scope_clause(
        alias: str,
        peer_id: str,
        workspace_id: str,
        scope_id: str = "",
        scope_ids: Sequence[str] | None = None,
        all_scopes: bool = False,
    ):
        clauses: list[str] = []
        params: list[Any] = []
        if peer_id:
            clauses.append(f"{alias}.peer_id = ?")
            params.append(peer_id)
        if workspace_id:
            clauses.append(f"{alias}.workspace_id = ?")
            params.append(workspace_id)
        if not all_scopes:
            if scope_ids is not None:
                values = list(dict.fromkeys(str(item or "") for item in scope_ids))
                if not values:
                    clauses.append("0")
                else:
                    placeholders = ",".join("?" for _ in values)
                    clauses.append(f"{alias}.scope_id IN ({placeholders})")
                    params.extend(values)
            elif scope_id:
                clauses.append(f"{alias}.scope_id = ?")
                params.append(scope_id)
        return (" AND " + " AND ".join(clauses)) if clauses else "", params

    def search(
        self,
        query: str,
        seed_session_ids: Sequence[str],
        *,
        limit: int = 10,
        hops: int = 2,
        peer_id: str = "",
        workspace_id: str = "",
        scope_id: str = "",
        scope_ids: Sequence[str] | None = None,
        all_scopes: bool = False,
    ) -> dict[str, float]:
        """Return session_id -> graph score for sessions connected to seeds."""
        seed_ids = {str(sid) for sid in seed_session_ids if sid}
        query_entities = self._query_entities(query)
        scope_sql, scope_params = self._scope_clause(
            "ss",
            peer_id,
            workspace_id,
            scope_id,
            scope_ids=scope_ids,
            all_scopes=all_scopes,
        )
        if query_entities:
            placeholders = ",".join("?" for _ in query_entities)
            with self._lock:
                rows = self._conn.execute(
                    f"SELECT DISTINCT se.session_id FROM session_entities se "
                    f"JOIN session_summaries ss ON ss.session_id = se.session_id "
                    f"WHERE se.entity IN ({placeholders}){scope_sql}",
                    tuple(sorted(query_entities)) + tuple(scope_params),
                ).fetchall()
            query_seed_ids = {
                str(row["session_id"]) for row in rows
            }.difference(seed_ids)
            # Keep SQLite bind counts bounded on large memory databases. The
            # retrieval seeds above always win; only query-derived seeds are
            # capped.
            remaining = max(0, 256 - len(seed_ids))
            seed_ids.update(sorted(query_seed_ids)[:remaining])
        if not seed_ids:
            return {}

        scores: dict[str, float] = {}
        frontier = set(seed_ids)
        visited = set(seed_ids)
        decay = 1.0
        for _hop in range(max(1, int(hops))):
            if not frontier:
                break
            frontier_list = sorted(frontier)
            placeholders = ",".join("?" for _ in frontier_list)
            seed_scope_sql, seed_scope_params = self._scope_clause(
                "seed_ss",
                peer_id,
                workspace_id,
                scope_id,
                scope_ids=scope_ids,
                all_scopes=all_scopes,
            )
            with self._lock:
                rows = self._conn.execute(
                    f"""
                    SELECT se.session_id AS session_id,
                           COUNT(DISTINCT se.entity) AS shared,
                           SUM(se.weight) AS weight_sum
                    FROM session_entities se
                    JOIN session_entities seed
                      ON seed.entity = se.entity
                    JOIN session_summaries ss
                      ON ss.session_id = se.session_id
                    JOIN session_summaries seed_ss
                      ON seed_ss.session_id = seed.session_id
                    WHERE seed.session_id IN ({placeholders})
                      AND se.session_id NOT IN ({placeholders})
                      {scope_sql}
                      {seed_scope_sql}
                    GROUP BY se.session_id
                    """,
                    tuple(frontier_list + frontier_list)
                    + tuple(scope_params)
                    + tuple(seed_scope_params),
                ).fetchall()
            if not rows:
                break
            candidate_ids = [str(row["session_id"]) for row in rows]
            entity_rows: list[sqlite3.Row] = []
            if query_entities and candidate_ids:
                cand_placeholders = ",".join("?" for _ in candidate_ids)
                with self._lock:
                    entity_rows = self._conn.execute(
                        f"SELECT se.session_id, se.entity FROM session_entities se "
                        f"JOIN session_summaries ss ON ss.session_id = se.session_id "
                        f"WHERE se.session_id IN ({cand_placeholders}){scope_sql}",
                        tuple(candidate_ids) + tuple(scope_params),
                    ).fetchall()
            candidate_entities: dict[str, set[str]] = {}
            for row in entity_rows:
                candidate_entities.setdefault(str(row["session_id"]), set()).add(
                    str(row["entity"])
                )
            next_frontier: set[str] = set()
            for row in rows:
                session_id = str(row["session_id"])
                if session_id in visited:
                    continue
                weight_sum = float(row["weight_sum"] or 0.0)
                overlap = len(
                    query_entities.intersection(
                        candidate_entities.get(session_id, set())
                    )
                )
                score = math.tanh(weight_sum * 0.30) * decay
                score += 0.15 * min(overlap, 3) * decay
                score = max(0.0, min(1.0, score))
                if score <= 0.0:
                    continue
                scores[session_id] = max(scores.get(session_id, 0.0), score)
                next_frontier.add(session_id)
            visited.update(next_frontier)
            frontier = set(
                sorted(next_frontier, key=lambda sid: scores.get(sid, 0.0), reverse=True)[
                    : max(1, int(limit))
                ]
            )
            decay *= 0.5
        return dict(
            sorted(scores.items(), key=lambda pair: pair[1], reverse=True)[:limit]
        )


__all__ = [
    "GRAPH_SCHEMA",
    "SessionGraph",
    "extract_entities",
]