"""MemoryStore mixin: Fact graph links and structured outcomes."""

from __future__ import annotations

try:
    from .store_common import (
        _RELATED_SNIPPET_CHARS,
        DEFAULT_TRUST_TIER,
        Any,
        Iterable,
        Mapping,
        Sequence,
        _clamp,
        _fact_visibility_predicate,
        _link_temporal_predicate,
        _related_snippet,
        _scope_predicate,
        fact_is_active,
        normalize_link_origin,
        normalize_link_relation,
        normalize_temporal_time,
        redact_secrets,
        utc_now,
    )
except ImportError:  # direct import from the plugin directory
    from core.store_common import (
        _RELATED_SNIPPET_CHARS,
        DEFAULT_TRUST_TIER,
        Any,
        Iterable,
        Mapping,
        Sequence,
        _clamp,
        _fact_visibility_predicate,
        _link_temporal_predicate,
        _related_snippet,
        _scope_predicate,
        fact_is_active,
        normalize_link_origin,
        normalize_link_relation,
        normalize_temporal_time,
        redact_secrets,
        utc_now,
    )


class StoreGraphMixin:
    """Fact graph links and structured outcomes."""


    def record_outcome(
        self,
        text: Any,
        *,
        outcome_status: str,
        related_to: int | None = None,
        relation: str = "",
        category: str = "outcome",
        keywords: Iterable[str] | str | None = None,
        importance: Any = 0.7,
        confidence: Any = 0.8,
        trust: Any = 0.8,
        source: str = "agent",
        source_event_id: int | None = None,
        peer_id: str = "local-user",
        workspace_id: str = "hermes",
        scope_id: str = "",
        source_session_id: str = "",
        trust_tier: str = DEFAULT_TRUST_TIER,
        evidence_exit_code: Any = None,
        evidence_summary: Any = "",
        verified_by: Any = "user",
        evolution_config: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        result = self.add_fact(
            text,
            category=category,
            keywords=keywords,
            importance=importance,
            confidence=confidence,
            trust=trust,
            source=source,
            source_event_id=source_event_id,
            peer_id=peer_id,
            workspace_id=workspace_id,
            scope_id=scope_id,
            source_session_id=source_session_id,
            trust_tier=trust_tier,
            outcome_status=outcome_status,
            evidence_exit_code=evidence_exit_code,
            evidence_summary=evidence_summary,
            verified_by=verified_by,
            evolution_config=(
                evolution_config if evolution_config is not None else {}
            ),
        )
        if (
            related_to is not None
            and result.get("status") in {"created", "duplicate", "superseded"}
            and result.get("id") is not None
        ):
            relation = relation or (
                "mitigates"
                if str(outcome_status).strip().lower() == "workaround"
                else "outcome_of"
            )
            try:
                link = self.add_link(
                    int(result["id"]),
                    int(related_to),
                    relation=relation,
                    weight=0.85,
                    confidence=0.85,
                    origin="outcome",
                    reason="outcome evidence",
                    peer_id=peer_id,
                    workspace_id=workspace_id,
                    scope_id=scope_id,
                )
                result["link"] = link
            except ValueError as exc:
                result["link_error"] = str(exc)
        return result

    def _decorate_outcomes(
        self, rows: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        ids = [int(row["id"]) for row in rows if row.get("id") is not None]
        if not ids:
            return rows
        placeholders = ",".join("?" for _ in ids)
        with self._lock:
            outcomes = self._conn.execute(
                f"SELECT * FROM fact_outcomes WHERE fact_id IN ({placeholders})",
                tuple(ids),
            ).fetchall()
        by_id = {int(row["fact_id"]): dict(row) for row in outcomes}
        for row in rows:
            outcome = by_id.get(int(row.get("id") or 0))
            if outcome:
                row["outcome_status"] = outcome.get("outcome_status")
                row["evidence_exit_code"] = outcome.get("evidence_exit_code")
                row["evidence_summary"] = outcome.get("evidence_summary")
                row["verified_by"] = outcome.get("verified_by")
                row["outcome"] = outcome
        return rows

    def get_fact_outcome(self, fact_id: int) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM fact_outcomes WHERE fact_id = ?", (int(fact_id),)
            ).fetchone()
        return dict(row) if row is not None else None

    @staticmethod
    def _coerce_exit_code(value: Any) -> int | None:
        if value in (None, ""):
            return None
        try:
            return int(value)
        except (TypeError, ValueError) as exc:
            raise ValueError("evidence_exit_code must be an integer") from exc

    def _upsert_fact_outcome_locked(
        self,
        fact_id: int,
        *,
        outcome_status: str,
        evidence_exit_code: int | None,
        evidence_summary: str,
        verified_by: str,
        now: str,
    ) -> None:
        self._conn.execute(
            """
            INSERT INTO fact_outcomes (
                fact_id, outcome_status, evidence_exit_code, evidence_summary,
                verified_by, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(fact_id) DO UPDATE SET
                outcome_status = excluded.outcome_status,
                evidence_exit_code = excluded.evidence_exit_code,
                evidence_summary = excluded.evidence_summary,
                verified_by = excluded.verified_by,
                updated_at = excluded.updated_at
            """,
            (
                int(fact_id),
                outcome_status,
                evidence_exit_code,
                evidence_summary,
                verified_by,
                now,
                now,
            ),
        )

    def find_link(
        self,
        source_fact_id: int,
        target_fact_id: int,
        *,
        relation: str = "related",
    ) -> dict[str, Any] | None:
        relation = normalize_link_relation(relation)
        source, target = int(source_fact_id), int(target_fact_id)
        if relation == "related" and source > target:
            source, target = target, source
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM fact_links WHERE source_fact_id = ? "
                "AND target_fact_id = ? AND relation = ? AND valid_to IS NULL",
                (source, target, relation),
            ).fetchone()
        return dict(row) if row is not None else None

    def find_link_between(
        self, left_fact_id: int, right_fact_id: int
    ) -> dict[str, Any] | None:
        """Return any active link between two facts, in either direction."""

        left, right = int(left_fact_id), int(right_fact_id)
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM fact_links WHERE valid_to IS NULL AND ("
                "(source_fact_id = ? AND target_fact_id = ?) OR "
                "(source_fact_id = ? AND target_fact_id = ?)) "
                "ORDER BY id LIMIT 1",
                (left, right, right, left),
            ).fetchone()
        return dict(row) if row is not None else None

    def add_link(
        self,
        source_fact_id: int,
        target_fact_id: int,
        *,
        relation: str = "related",
        weight: Any = 0.5,
        confidence: Any = 0.5,
        origin: str = "manual",
        reason: Any = "",
        peer_id: str = "",
        workspace_id: str = "",
        scope_id: str = "",
        valid_from: Any = "",
    ) -> dict[str, Any]:
        relation = normalize_link_relation(relation)
        origin = normalize_link_origin(origin)
        weight_f = _clamp(weight, 0.0, 1.0, 0.5)
        confidence_f = _clamp(confidence, 0.0, 1.0, 0.5)
        source, target = int(source_fact_id), int(target_fact_id)
        if source == target:
            raise ValueError("self-links are not allowed")
        if relation == "related" and source > target:
            source, target = target, source
        now = utc_now()
        valid = normalize_temporal_time(valid_from) or now
        clean_reason = redact_secrets(str(reason or ""))[:500]
        with self._lock, self._conn:
            source_row = self._conn.execute(
                "SELECT id, peer_id, workspace_id, scope_id, valid_to, "
                "superseded_by "
                "FROM facts WHERE id = ?",
                (source,),
            ).fetchone()
            target_row = self._conn.execute(
                "SELECT id, peer_id, workspace_id, scope_id, valid_to, "
                "superseded_by "
                "FROM facts WHERE id = ?",
                (target,),
            ).fetchone()
            if source_row is None or target_row is None:
                raise ValueError("both link endpoints must exist")
            if not fact_is_active(
                dict(source_row), now=now
            ) or not fact_is_active(dict(target_row), now=now):
                raise ValueError("both link endpoints must be active")
            owner = (
                str(source_row["peer_id"] or "local-user"),
                str(source_row["workspace_id"] or "hermes"),
                str(source_row["scope_id"] or ""),
            )
            target_owner = (
                str(target_row["peer_id"] or "local-user"),
                str(target_row["workspace_id"] or "hermes"),
                str(target_row["scope_id"] or ""),
            )
            if owner != target_owner:
                raise ValueError("links must connect facts in the exact same scope")
            if (
                (peer_id and str(peer_id) != owner[0])
                or (workspace_id and str(workspace_id) != owner[1])
                or (scope_id and str(scope_id) != owner[2])
            ):
                raise ValueError("link owner does not match both endpoint facts")
            existing = self._conn.execute(
                "SELECT * FROM fact_links WHERE source_fact_id = ? "
                "AND target_fact_id = ? AND relation = ?",
                (source, target, relation),
            ).fetchone()
            if existing is not None and existing["valid_to"] is None:
                self._conn.execute(
                    "UPDATE fact_links SET weight = MIN(1.0, weight + 0.05), "
                    "confidence = MAX(confidence, ?), "
                    "reinforcement_count = reinforcement_count + 1, "
                    "last_reinforced_at = ?, updated_at = ? WHERE id = ?",
                    (confidence_f, now, now, int(existing["id"])),
                )
                return {
                    "status": "reinforced",
                    "id": int(existing["id"]),
                    "source_fact_id": source,
                    "target_fact_id": target,
                    "relation": relation,
                }
            cursor = self._conn.execute(
                """
                INSERT INTO fact_links (
                    source_fact_id, target_fact_id, relation, weight, confidence,
                    origin, peer_id, workspace_id, scope_id, valid_from,
                    recorded_at, created_at, updated_at, last_reinforced_at,
                    reinforcement_count, reason
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?)
                """,
                (
                    source,
                    target,
                    relation,
                    weight_f,
                    confidence_f,
                    origin,
                    owner[0],
                    owner[1],
                    owner[2],
                    valid,
                    now,
                    now,
                    now,
                    now,
                    clean_reason,
                ),
            )
        return {
            "status": "created",
            "id": int(cursor.lastrowid),
            "source_fact_id": source,
            "target_fact_id": target,
            "relation": relation,
        }

    def _retire_link_locked(
        self,
        link_id: int,
        *,
        reason: str,
        now: str,
        retire_at: str | None = None,
    ) -> bool:
        row = self._conn.execute(
            "SELECT valid_from FROM fact_links WHERE id = ? AND valid_to IS NULL",
            (int(link_id),),
        ).fetchone()
        if row is None:
            return False
        valid_from = str(row["valid_from"] or now)
        cutoff = str(retire_at or now)
        if cutoff < valid_from:
            cutoff = valid_from
        if cutoff > now:
            cutoff = now
        self._conn.execute(
            "UPDATE fact_links SET valid_to = ?, superseded_at = ?, "
            "updated_at = ?, reason = ? WHERE id = ? AND valid_to IS NULL",
            (cutoff, now, now, redact_secrets(str(reason or ""))[:500], int(link_id)),
        )
        return True

    def retire_link(
        self,
        link_id: int,
        *,
        reason: str = "manual unlink",
        allow_manual: bool = True,
    ) -> dict[str, Any]:
        with self._lock, self._conn:
            row = self._conn.execute(
                "SELECT id, origin FROM fact_links WHERE id = ? AND valid_to IS NULL",
                (int(link_id),),
            ).fetchone()
            if row is None:
                return {"status": "not_found", "id": int(link_id)}
            if str(row["origin"] or "") == "manual" and not allow_manual:
                return {
                    "status": "manual",
                    "id": int(link_id),
                    "reason": "manual links are not retired automatically",
                }
            self._retire_link_locked(
                int(link_id), reason=reason, now=utc_now()
            )
        return {"status": "retired", "id": int(link_id)}

    def reinforce_link(
        self,
        link_id: int,
        *,
        weight_bump: float = 0.05,
        confidence_bump: float = 0.02,
    ) -> dict[str, Any]:
        now = utc_now()
        with self._lock, self._conn:
            row = self._conn.execute(
                "SELECT * FROM fact_links WHERE id = ? AND valid_to IS NULL",
                (int(link_id),),
            ).fetchone()
            if row is None:
                return {"status": "not_found", "id": int(link_id)}
            weight = min(
                1.0, max(0.0, float(row["weight"] or 0.0) + float(weight_bump))
            )
            confidence = min(
                1.0,
                max(0.0, float(row["confidence"] or 0.0) + float(confidence_bump)),
            )
            self._conn.execute(
                "UPDATE fact_links SET weight = ?, confidence = ?, "
                "reinforcement_count = reinforcement_count + 1, "
                "last_reinforced_at = ?, updated_at = ? WHERE id = ?",
                (weight, confidence, now, now, int(link_id)),
            )
        return {
            "status": "reinforced",
            "id": int(link_id),
            "weight": weight,
            "confidence": confidence,
        }

    def get_fact_links(
        self,
        fact_id: int,
        *,
        direction: str = "both",
        include_inactive: bool = False,
        as_of: str = "",
        belief_as_of: str = "",
        peer_id: str = "",
        workspace_id: str = "",
        scope_id: str = "",
        scope_ids: Sequence[str] | None = None,
        all_scopes: bool = False,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        fact_id = int(fact_id)
        as_of = normalize_temporal_time(as_of, date_end=True) if as_of else ""
        belief_as_of = (
            normalize_temporal_time(belief_as_of, date_end=True)
            if belief_as_of
            else ""
        )
        if direction not in {"both", "out", "in"}:
            raise ValueError("direction must be both, out, or in")
        sql = (
            "SELECT l.*, CASE WHEN l.source_fact_id = ? "
            "THEN l.target_fact_id ELSE l.source_fact_id END AS neighbor_id "
            "FROM fact_links l WHERE "
        )
        params: list[Any] = [fact_id]
        if direction == "out":
            sql += "l.source_fact_id = ?"
            params.append(fact_id)
        elif direction == "in":
            sql += "l.target_fact_id = ?"
            params.append(fact_id)
        else:
            sql += "(l.source_fact_id = ? OR l.target_fact_id = ?)"
            params.extend([fact_id, fact_id])
        link_sql, link_params = _link_temporal_predicate(
            "l",
            include_inactive=include_inactive,
            as_of=as_of,
            belief_as_of=belief_as_of,
        )
        sql += link_sql
        params.extend(link_params)
        if peer_id:
            sql += " AND l.peer_id = ?"
            params.append(str(peer_id))
        if workspace_id:
            sql += " AND l.workspace_id = ?"
            params.append(str(workspace_id))
        scope_sql, scope_params = _scope_predicate(
            "l.scope_id",
            scope_id=scope_id,
            scope_ids=scope_ids,
            all_scopes=all_scopes,
        )
        sql += scope_sql
        params.extend(scope_params)
        sql += " ORDER BY l.weight DESC, l.id DESC LIMIT ?"
        params.append(max(1, min(500, int(limit))))
        with self._lock:
            links = self._conn.execute(sql, tuple(params)).fetchall()
            neighbor_ids = {int(row["neighbor_id"]) for row in links}
            neighbors: dict[int, dict[str, Any]] = {}
            endpoint_rows: dict[int, dict[str, Any]] = {}
            if neighbor_ids:
                placeholders = ",".join("?" for _ in neighbor_ids)
                neighbor_sql = (
                    f"SELECT * FROM facts WHERE id IN ({placeholders})"
                )
                visibility_sql, visibility_params = _fact_visibility_predicate(
                    "facts", as_of=as_of, belief_as_of=belief_as_of
                )
                neighbor_sql += visibility_sql
                neighbor_rows = self._conn.execute(
                    neighbor_sql, tuple(neighbor_ids) + tuple(visibility_params)
                ).fetchall()
                neighbors = {
                    int(row["id"]): dict(row) for row in neighbor_rows
                }
                endpoint_ids = {
                    int(row["source_fact_id"]) for row in links
                } | {
                    int(row["target_fact_id"]) for row in links
                }
                endpoint_placeholders = ",".join("?" for _ in endpoint_ids)
                endpoint_rows = {
                    int(row["id"]): dict(row)
                    for row in self._conn.execute(
                        f"SELECT id, peer_id, workspace_id, scope_id "
                        f"FROM facts WHERE id IN ({endpoint_placeholders})",
                        tuple(endpoint_ids),
                    ).fetchall()
                }
        self._decorate_outcomes(list(neighbors.values()))
        result: list[dict[str, Any]] = []
        for row in links:
            item = dict(row)
            source_row = endpoint_rows.get(int(item["source_fact_id"]))
            target_row = endpoint_rows.get(int(item["target_fact_id"]))
            if source_row is None or target_row is None:
                continue
            link_owner = (
                str(item["peer_id"] or "local-user"),
                str(item["workspace_id"] or "hermes"),
                str(item["scope_id"] or ""),
            )
            source_owner = (
                str(source_row["peer_id"] or "local-user"),
                str(source_row["workspace_id"] or "hermes"),
                str(source_row["scope_id"] or ""),
            )
            target_owner = (
                str(target_row["peer_id"] or "local-user"),
                str(target_row["workspace_id"] or "hermes"),
                str(target_row["scope_id"] or ""),
            )
            if link_owner != source_owner or link_owner != target_owner:
                continue
            neighbor = neighbors.get(int(item.pop("neighbor_id")))
            if neighbor is None:
                continue
            item["direction"] = (
                "out" if int(item["source_fact_id"]) == fact_id else "in"
            )
            item["neighbor"] = neighbor
            result.append(item)
        return result

    def related_links_for_facts(
        self,
        fact_ids: Sequence[int],
        *,
        limit_per_fact: int = 3,
        include_inactive: bool = False,
        as_of: str = "",
        belief_as_of: str = "",
        peer_id: str = "",
        workspace_id: str = "",
        scope_id: str = "",
        scope_ids: Sequence[str] | None = None,
        all_scopes: bool = False,
        snippet_chars: int = _RELATED_SNIPPET_CHARS,
    ) -> dict[int, list[dict[str, Any]]]:
        """Return compact active-link neighbours for several facts in one pass.

        Batched counterpart of :meth:`get_fact_links` used to render ``related``
        entries on search hits without one query per hit. It applies the same
        active-link temporal semantics, owner equality, scope filter, and fact
        visibility rules, and returns at most ``limit_per_fact`` links per fact
        (max 5), de-duplicated by neighbour id and ordered by link weight. Each
        entry carries ``direction`` (``outgoing``/``incoming`` from the hit's
        perspective), ``relation``, the neighbour ``id``, and a short ``text``
        snippet.
        """

        ids: list[int] = []
        seen_ids: set[int] = set()
        for raw in fact_ids:
            try:
                value = int(raw)
            except (TypeError, ValueError):
                continue
            if value <= 0 or value in seen_ids:
                continue
            seen_ids.add(value)
            ids.append(value)
        if not ids:
            return {}
        try:
            cap = max(1, min(5, int(limit_per_fact)))
        except (TypeError, ValueError):
            cap = 3
        as_of = normalize_temporal_time(as_of, date_end=True) if as_of else ""
        belief_as_of = (
            normalize_temporal_time(belief_as_of, date_end=True)
            if belief_as_of
            else ""
        )
        placeholders = ",".join("?" for _ in ids)
        sql = (
            "SELECT l.* FROM fact_links l "
            f"WHERE (l.source_fact_id IN ({placeholders}) "
            f"OR l.target_fact_id IN ({placeholders}))"
        )
        params: list[Any] = [*ids, *ids]
        link_sql, link_params = _link_temporal_predicate(
            "l",
            include_inactive=include_inactive,
            as_of=as_of,
            belief_as_of=belief_as_of,
        )
        sql += link_sql
        params.extend(link_params)
        if peer_id:
            sql += " AND l.peer_id = ?"
            params.append(str(peer_id))
        if workspace_id:
            sql += " AND l.workspace_id = ?"
            params.append(str(workspace_id))
        scope_sql, scope_params = _scope_predicate(
            "l.scope_id",
            scope_id=scope_id,
            scope_ids=scope_ids,
            all_scopes=all_scopes,
        )
        sql += scope_sql
        params.extend(scope_params)
        sql += " ORDER BY l.weight DESC, l.id DESC LIMIT ?"
        row_limit = max(100, min(2000, len(ids) * (cap * 4 + 4)))
        params.append(row_limit)
        with self._lock:
            links = self._conn.execute(sql, tuple(params)).fetchall()
            if not links:
                return {}
            endpoint_ids = {
                int(row["source_fact_id"]) for row in links
            } | {int(row["target_fact_id"]) for row in links}
            endpoint_placeholders = ",".join("?" for _ in endpoint_ids)
            endpoint_rows = {
                int(row["id"]): dict(row)
                for row in self._conn.execute(
                    f"SELECT id, peer_id, workspace_id, scope_id FROM facts "
                    f"WHERE id IN ({endpoint_placeholders})",
                    tuple(endpoint_ids),
                ).fetchall()
            }
            visibility_sql, visibility_params = _fact_visibility_predicate(
                "facts",
                as_of=as_of,
                belief_as_of=belief_as_of,
            )
            neighbor_rows = self._conn.execute(
                f"SELECT facts.id, facts.text FROM facts WHERE "
                f"facts.id IN ({endpoint_placeholders}){visibility_sql} "
                f"AND facts.superseded_by IS NULL",
                tuple(endpoint_ids) + tuple(visibility_params),
            ).fetchall()
            neighbors = {
                int(row["id"]): str(row["text"] or "")
                for row in neighbor_rows
            }
        owners: dict[int, tuple[str, str, str]] = {
            int(fid): (
                str(row["peer_id"] or "local-user"),
                str(row["workspace_id"] or "hermes"),
                str(row["scope_id"] or ""),
            )
            for fid, row in endpoint_rows.items()
        }
        result: dict[int, list[dict[str, Any]]] = {}
        for row in links:
            source = int(row["source_fact_id"])
            target = int(row["target_fact_id"])
            if source == target:
                continue
            source_owner = owners.get(source)
            target_owner = owners.get(target)
            if source_owner is None or target_owner is None:
                continue
            link_owner = (
                str(row["peer_id"] or "local-user"),
                str(row["workspace_id"] or "hermes"),
                str(row["scope_id"] or ""),
            )
            if link_owner != source_owner or link_owner != target_owner:
                continue
            for owner_id, neighbor_id in ((source, target), (target, source)):
                if owner_id not in seen_ids or neighbor_id not in neighbors:
                    continue
                bucket = result.setdefault(owner_id, [])
                if len(bucket) >= cap:
                    continue
                if any(item["id"] == neighbor_id for item in bucket):
                    continue
                bucket.append(
                    {
                        "direction": (
                            "outgoing" if owner_id == source else "incoming"
                        ),
                        "relation": str(row["relation"] or ""),
                        "id": neighbor_id,
                        "text": _related_snippet(
                            neighbors.get(neighbor_id),
                            limit=snippet_chars,
                        ),
                    }
                )
        return result

    def active_link_degree(self, fact_id: int) -> int:
        with self._lock:
            return int(
                self._conn.execute(
                    "SELECT COUNT(*) FROM fact_links WHERE valid_to IS NULL "
                    "AND (source_fact_id = ? OR target_fact_id = ?)",
                    (int(fact_id), int(fact_id)),
                ).fetchone()[0]
            )

    def enforce_link_degree(
        self,
        fact_id: int,
        *,
        max_degree: int = 8,
        min_weight: float = 0.0,
        reason: str = "degree-cap",
    ) -> dict[str, Any]:
        cap = max(1, int(max_degree))
        floor = _clamp(min_weight, 0.0, 1.0, 0.0)
        retired: list[int] = []
        with self._lock, self._conn:
            rows = self._conn.execute(
                "SELECT id, weight, confidence, reinforcement_count, origin "
                "FROM fact_links WHERE valid_to IS NULL "
                "AND (source_fact_id = ? OR target_fact_id = ?) "
                "ORDER BY weight ASC, confidence ASC, id ASC",
                (int(fact_id), int(fact_id)),
            ).fetchall()
            active = len(rows)
            automatic = [
                row for row in rows if str(row["origin"] or "") != "manual"
            ]
            for row in automatic:
                if active <= cap and float(row["weight"] or 0.0) >= floor:
                    continue
                if self._retire_link_locked(
                    int(row["id"]), reason=reason, now=utc_now()
                ):
                    retired.append(int(row["id"]))
                    active -= 1
        return {
            "status": "ok",
            "degree": active,
            "retired": retired,
            "max_degree": cap,
        }

    def _reactivate_or_insert_link_locked(
        self,
        *,
        source: int,
        target: int,
        relation: str,
        weight: float,
        confidence: float,
        origin: str,
        owner: tuple[str, str, str],
        valid_from: str,
        now: str,
        reason: str,
        last_reinforced_at: str | None,
        reinforcement_count: int,
    ) -> tuple[int, str]:
        existing = self._conn.execute(
            "SELECT id, valid_to FROM fact_links WHERE source_fact_id = ? "
            "AND target_fact_id = ? AND relation = ?",
            (source, target, relation),
        ).fetchone()
        if existing is not None and existing["valid_to"] is None:
            self._conn.execute(
                "UPDATE fact_links SET weight = MAX(weight, ?), "
                "confidence = MAX(confidence, ?), origin = ?, reason = ?, "
                "valid_from = ?, valid_to = NULL, recorded_at = ?, "
                "superseded_at = NULL, updated_at = ?, "
                "last_reinforced_at = ?, "
                "reinforcement_count = MAX(reinforcement_count, ?) WHERE id = ?",
                (
                    weight,
                    confidence,
                    origin,
                    reason,
                    valid_from,
                    now,
                    now,
                    last_reinforced_at or now,
                    int(reinforcement_count),
                    int(existing["id"]),
                ),
            )
            return int(existing["id"]), "reactivated"
        cursor = self._conn.execute(
            """
            INSERT INTO fact_links (
                source_fact_id, target_fact_id, relation, weight, confidence,
                origin, peer_id, workspace_id, scope_id, valid_from,
                recorded_at, created_at, updated_at, last_reinforced_at,
                reinforcement_count, reason
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                source,
                target,
                relation,
                weight,
                confidence,
                origin,
                owner[0],
                owner[1],
                owner[2],
                valid_from,
                now,
                now,
                now,
                last_reinforced_at,
                int(reinforcement_count),
                reason,
            ),
        )
        return int(cursor.lastrowid), "created"

    def _repoint_links_locked(
        self,
        old_id: int,
        new_id: int,
        *,
        retire_at: str,
        now: str,
    ) -> None:
        new_row = self._conn.execute(
            "SELECT peer_id, workspace_id, scope_id FROM facts WHERE id = ?",
            (int(new_id),),
        ).fetchone()
        if new_row is None:
            return
        new_owner = (
            str(new_row["peer_id"] or "local-user"),
            str(new_row["workspace_id"] or "hermes"),
            str(new_row["scope_id"] or ""),
        )
        rows = self._conn.execute(
            "SELECT * FROM fact_links WHERE valid_to IS NULL "
            "AND (source_fact_id = ? OR target_fact_id = ?)",
            (int(old_id), int(old_id)),
        ).fetchall()
        for row in rows:
            link_owner = (
                str(row["peer_id"] or "local-user"),
                str(row["workspace_id"] or "hermes"),
                str(row["scope_id"] or ""),
            )
            if link_owner != new_owner:
                self._retire_link_locked(
                    int(row["id"]),
                    reason="supersede-scope-move",
                    now=now,
                    retire_at=retire_at,
                )
                continue
            other = (
                int(row["target_fact_id"])
                if int(row["source_fact_id"]) == int(old_id)
                else int(row["source_fact_id"])
            )
            if other == int(new_id):
                self._retire_link_locked(
                    int(row["id"]),
                    reason="supersede-self-link",
                    now=now,
                    retire_at=retire_at,
                )
                continue
            source = int(new_id) if int(row["source_fact_id"]) == int(old_id) else other
            target = int(new_id) if int(row["target_fact_id"]) == int(old_id) else other
            relation = normalize_link_relation(row["relation"])
            if relation == "related" and source > target:
                source, target = target, source
            if source == target:
                self._retire_link_locked(
                    int(row["id"]),
                    reason="supersede-self-link",
                    now=now,
                    retire_at=retire_at,
                )
                continue
            active_duplicate = self._conn.execute(
                "SELECT id FROM fact_links WHERE source_fact_id = ? "
                "AND target_fact_id = ? AND relation = ? AND valid_to IS NULL "
                "AND id != ?",
                (source, target, relation, int(row["id"])),
            ).fetchone()
            if active_duplicate is not None:
                self._conn.execute(
                    "UPDATE fact_links SET weight = MAX(weight, ?), "
                    "confidence = MAX(confidence, ?), "
                    "reinforcement_count = reinforcement_count + 1, "
                    "last_reinforced_at = ?, updated_at = ? WHERE id = ?",
                    (
                        float(row["weight"] or 0.0),
                        float(row["confidence"] or 0.0),
                        now,
                        now,
                        int(active_duplicate["id"]),
                    ),
                )
                self._retire_link_locked(
                    int(row["id"]),
                    reason="supersede-duplicate",
                    now=now,
                    retire_at=retire_at,
                )
                continue
            owner = (
                str(row["peer_id"] or "local-user"),
                str(row["workspace_id"] or "hermes"),
                str(row["scope_id"] or ""),
            )
            link_id, _status = self._reactivate_or_insert_link_locked(
                source=source,
                target=target,
                relation=relation,
                weight=float(row["weight"] or 0.0),
                confidence=float(row["confidence"] or 0.0),
                origin=str(row["origin"] or "manual"),
                owner=owner,
                valid_from=max(str(row["valid_from"] or retire_at), retire_at),
                now=now,
                reason=f"repointed from #{int(old_id)}",
                last_reinforced_at=str(row["last_reinforced_at"] or ""),
                reinforcement_count=int(row["reinforcement_count"] or 0),
            )
            self._retire_link_locked(
                int(row["id"]),
                reason=f"repointed to #{int(new_id)}",
                now=now,
                retire_at=retire_at,
            )
            if link_id <= 0:
                continue
