"""Baseline evaluation for local-memory recall.

Usage:
    python3 -m core.eval_recall --db /path/to/local_memory.db --cases cases.json

The case file is a JSON list of objects with ``query`` and ``expected``. Optional
fields: ``kind`` (``fact``, ``session``, ``prefetch``, ``block``, or
``negative``), ``category`` (fact category filter), ``group`` (scenario label
for reporting), and ``forbidden`` (string or list of strings that must not
appear in the top results). Negative cases may omit ``expected`` and are
checked against ``forbidden`` and, when embeddings are enabled, the negative
score threshold. ``prefetch`` cases run the hybrid search, the relative score
floor, and the prefetch selection limit; optional fields ``prefetch_limit`` and
``prefetch_relative_floor`` override the defaults. ``block`` cases run the
full no-worker preview prefetch and match against the rendered block, so they
cover the instructions and open questions sections.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import resource
import sys
import time
import tracemalloc
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

try:  # package import when run as a plugin module
    from .config import DEFAULT_CONFIG
    from .embeddings import EmbeddingIndex, build_embedder
    from .preview import preview_local_memory
    from .recall import apply_relative_score_floor, is_profile_query, select_facts
    from .sessions import SessionRecall
    from .store import MemoryStore
except ImportError:  # direct script run
    from core.config import DEFAULT_CONFIG
    from core.embeddings import EmbeddingIndex, build_embedder
    from core.preview import preview_local_memory
    from core.recall import apply_relative_score_floor, is_profile_query, select_facts
    from core.sessions import SessionRecall
    from core.store import MemoryStore


@dataclass(frozen=True)
class Case:
    query: str
    expected: str
    kind: str = "fact"  # fact | session | prefetch | negative
    category: str | None = None
    group: str = "general"
    forbidden: tuple[str, ...] = ()
    scope_id: str = ""
    scope_ids: tuple[str, ...] | None = None
    include_superseded: bool = False
    associative_enabled: bool = False
    min_match_score: float | None = None
    min_vector: float | None = None
    as_of: str = ""
    belief_as_of: str = ""
    prefetch_limit: int = 5
    prefetch_relative_floor: float | None = None


def _haystack(row: dict[str, Any]) -> str:
    return " ".join(
        str(row.get(key) or "")
        for key in ("text", "title", "summary", "topics", "snippet", "content")
    ).lower()


def _match(row: dict[str, Any], expected: str) -> bool:
    return expected.lower() in _haystack(row)


def _forbidden_hits(results: list[dict[str, Any]], forbidden: tuple[str, ...]) -> list[str]:
    if not forbidden:
        return []
    haystack = "\n".join(_haystack(row) for row in results)
    return [term for term in forbidden if term.lower() in haystack]


def _estimate_tokens(text: str) -> int:
    return len(re.findall(r"\w+", text or "", flags=re.UNICODE))


def _duplicate_counts(results: list[dict[str, Any]]) -> tuple[int, int]:
    seen: set[str] = set()
    duplicates = 0
    total = 0
    for row in results:
        text = " ".join(_haystack(row).split())
        if not text:
            continue
        total += 1
        if text in seen:
            duplicates += 1
        else:
            seen.add(text)
    return duplicates, total


def _has_provenance(row: dict[str, Any]) -> bool:
    return bool(
        row.get("source_event_id")
        or row.get("source_session_id")
        or row.get("session_id")
    )


def _has_source_label(row: dict[str, Any]) -> bool:
    return bool(row.get("source"))


def _process_peak_rss_bytes() -> int | None:
    try:
        usage = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    except (AttributeError, OSError, ValueError):
        return None
    return usage if sys.platform == "darwin" else usage * 1024


def _percentile(values: list[float], percentile: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = max(
        0,
        min(
            len(ordered) - 1,
            math.ceil(percentile / 100.0 * len(ordered)) - 1,
        ),
    )
    return round(ordered[index], 3)


def _db_bytes(db_path: str | Path) -> int:
    path = Path(db_path)
    total = 0
    for candidate in (
        path,
        Path(str(path) + "-wal"),
        Path(str(path) + "-shm"),
    ):
        try:
            if candidate.exists():
                total += candidate.stat().st_size
        except OSError:
            continue
    return total


def _ndcg_at_k(rank: int | None, k: int = 10) -> float:
    if not rank or rank > k:
        return 0.0
    return 1.0 / math.log2(rank + 1)


def run_cases(
    db_path: str | Path,
    cases: Iterable[Case],
    *,
    k: int = 5,
    embedder: Any = None,
    negative_threshold: float = 0.35,
    min_match_score: float = 0.45,
    min_vector: float = 0.30,
    user_pref_min_vector: float = 0.45,
    warm_latency: bool = False,
) -> dict[str, Any]:
    case_list = list(cases)
    fetch_k = max(k, 10)
    started_trace = False
    if not tracemalloc.is_tracing():
        tracemalloc.start()
        started_trace = True

    store = MemoryStore(db_path)
    sessions = SessionRecall(store.db_path)
    index = EmbeddingIndex(store.db_path, embedder) if embedder is not None else None
    rows: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []
    peak_ram_bytes: int | None = None

    def retrieve(case: Case) -> tuple[list[dict[str, Any]], list[float], dict[str, str] | None]:
        if case.kind == "block":
            payload = preview_local_memory(
                home=Path(db_path).expanduser().parent,
                db_path=db_path,
                config=dict(DEFAULT_CONFIG),
                query=case.query,
                scope_id=case.scope_id or None,
            )
            return [{"text": str(payload.get("block") or "")}], [], None
        case_fetch_k = fetch_k
        if case.kind == "prefetch":
            case_fetch_k = max(
                fetch_k, min(50, max(1, int(case.prefetch_limit)) * 3)
            )
        query_vector: list[float] = []
        embed_error: dict[str, str] | None = None
        if index is not None:
            try:
                embed_query = getattr(embedder, "embed_query", None)
                query_vector = (
                    embed_query(case.query)
                    if embed_query is not None
                    else embedder.embed_one(case.query)
                )
            except Exception as exc:
                embed_error = {"query": case.query, "error": str(exc)[:300]}
                query_vector = []
        if case.kind == "session":
            if index is not None and query_vector:
                scores = index.scores(query_vector, "summary", limit=50)
                results = sessions.search_summaries_hybrid(
                    case.query,
                    vector_scores=scores,
                    limit=case_fetch_k,
                    scope_id=case.scope_id,
                    scope_ids=case.scope_ids,
                    min_match_score=min_match_score,
                    min_vector=min_vector,
                )
            else:
                results = sessions.search_summaries(
                    case.query,
                    limit=case_fetch_k,
                    scope_id=case.scope_id,
                    scope_ids=case.scope_ids,
                )
        else:
            effective_min_match = (
                min_match_score
                if case.min_match_score is None
                else float(case.min_match_score)
            )
            effective_min_vector = (
                min_vector
                if case.min_vector is None
                else float(case.min_vector)
            )
            if index is not None and query_vector:
                scores = index.scores(query_vector, "fact", limit=50)
                results = store.search_hybrid(
                    case.query,
                    vector_scores=scores,
                    limit=case_fetch_k,
                    category=case.category,
                    scope_id=case.scope_id,
                    scope_ids=case.scope_ids,
                    include_superseded=case.include_superseded,
                    associative_enabled=case.associative_enabled,
                    profile_intent=is_profile_query(case.query),
                    min_match_score=effective_min_match,
                    min_vector=effective_min_vector,
                    user_pref_min_vector=user_pref_min_vector,
                    as_of=case.as_of,
                    belief_as_of=case.belief_as_of,
                )
            elif case.associative_enabled:
                results = store.search_hybrid(
                    case.query,
                    vector_scores=None,
                    limit=case_fetch_k,
                    category=case.category,
                    scope_id=case.scope_id,
                    scope_ids=case.scope_ids,
                    include_superseded=case.include_superseded,
                    associative_enabled=True,
                    profile_intent=is_profile_query(case.query),
                    min_match_score=effective_min_match,
                    min_vector=effective_min_vector,
                    user_pref_min_vector=user_pref_min_vector,
                    as_of=case.as_of,
                    belief_as_of=case.belief_as_of,
                )
            else:
                results = store.search(
                    case.query,
                    limit=case_fetch_k,
                    category=case.category,
                    scope_id=case.scope_id,
                    scope_ids=case.scope_ids,
                    include_superseded=case.include_superseded,
                    as_of=case.as_of,
                    belief_as_of=case.belief_as_of,
                )
        if case.kind == "prefetch":
            ratio = (
                0.6
                if case.prefetch_relative_floor is None
                else float(case.prefetch_relative_floor)
            )
            results = apply_relative_score_floor(results, ratio=ratio)
            results = select_facts(
                results,
                limit=max(1, int(case.prefetch_limit)),
                min_trust=0.3,
                skip_builtin_mirrors=True,
                skip_builtin_imports=True,
            )
        return results, query_vector, embed_error

    try:
        for case in case_list:
            started = time.perf_counter()
            results, query_vector, embed_error = retrieve(case)
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            if embed_error is not None:
                errors.append(embed_error)
            forbidden_hits = _forbidden_hits(results, case.forbidden)
            duplicate_count, duplicate_total = _duplicate_counts(results)
            token_count = sum(_estimate_tokens(_haystack(row)) for row in results)
            provenance_count = sum(1 for row in results if _has_provenance(row))
            source_label_count = sum(
                1 for row in results if _has_source_label(row)
            )
            if case.kind == "negative":
                checks: list[bool] = []
                if case.forbidden:
                    checks.append(not forbidden_hits)
                if index is not None and query_vector:
                    top_score = max(
                        (float(row.get("match_score") or 0.0) for row in results),
                        default=0.0,
                    )
                    checks.append(top_score < float(negative_threshold))
                negative_pass = all(checks) if checks else None
                rank = None
            else:
                rank = next(
                    (
                        index + 1
                        for index, row in enumerate(results)
                        if case.expected and _match(row, case.expected)
                    ),
                    None,
                )
                negative_pass = None
            rows.append(
                {
                    "query": case.query,
                    "expected": case.expected,
                    "kind": case.kind,
                    "category": case.category,
                    "group": case.group,
                    "rank": rank,
                    "negative_pass": negative_pass,
                    "forbidden_checked": bool(case.forbidden),
                    "forbidden_hit": bool(forbidden_hits),
                    "forbidden_matches": forbidden_hits,
                    "count": len(results),
                    "duplicate_count": duplicate_count,
                    "duplicate_total": duplicate_total,
                    "provenance_count": provenance_count,
                    "source_label_count": source_label_count,
                    "token_count": token_count,
                    "latency_ms": round(elapsed_ms, 3),
                    "top": (results[0].get("text") or results[0].get("title") or "")[:120]
                    if results
                    else "",
                }
            )
        warm_latencies: list[float] = []
        if warm_latency:
            for case in case_list:
                started = time.perf_counter()
                retrieve(case)
                warm_latencies.append((time.perf_counter() - started) * 1000.0)
    finally:
        if index is not None:
            index.close()
        sessions.close()
        store.close()
        peak_ram_bytes = int(tracemalloc.get_traced_memory()[1])
        if started_trace:
            tracemalloc.stop()

    positive = [row for row in rows if row["kind"] != "negative"]
    negatives = [row for row in rows if row["kind"] == "negative"]
    total = len(positive) or 1

    def recall_at(limit: int) -> float:
        return sum(
            1 for row in positive if row["rank"] and row["rank"] <= limit
        ) / total

    mrr = sum(1.0 / row["rank"] for row in positive if row["rank"]) / total
    ndcg_at_10 = sum(_ndcg_at_k(row["rank"], 10) for row in positive) / total
    evaluated_negatives = [
        row for row in negatives if row["negative_pass"] is not None
    ]
    negative_pass_rate = (
        sum(1 for row in evaluated_negatives if row["negative_pass"])
        / len(evaluated_negatives)
        if evaluated_negatives
        else None
    )
    forbidden_rows = [row for row in rows if row["forbidden_checked"]]
    stale_hit_rate = (
        sum(1 for row in forbidden_rows if row["forbidden_hit"])
        / len(forbidden_rows)
        if forbidden_rows
        else None
    )
    total_results = sum(row["count"] for row in rows)
    duplicate_results = sum(row["duplicate_count"] for row in rows)
    duplicate_rate = (
        duplicate_results / total_results if total_results else None
    )
    provenance_total = sum(row["provenance_count"] for row in rows)
    evidence_coverage = (
        provenance_total / total_results if total_results else None
    )
    source_label_total = sum(row["source_label_count"] for row in rows)
    source_label_coverage = (
        source_label_total / total_results if total_results else None
    )
    token_total = sum(row["token_count"] for row in rows)
    tokens_per_recall = token_total / len(rows) if rows else 0.0
    latencies = [row["latency_ms"] for row in rows]
    warm_latencies = warm_latencies if warm_latency else []

    groups: dict[str, dict[str, Any]] = {}
    for name in sorted({row["group"] for row in rows}):
        subset = [row for row in rows if row["group"] == name]
        group_positive = [row for row in subset if row["kind"] != "negative"]
        group_total = len(group_positive) or 1
        group_results = sum(row["count"] for row in subset)
        group_duplicates = sum(row["duplicate_count"] for row in subset)
        group_forbidden = [row for row in subset if row["forbidden_checked"]]
        groups[name] = {
            "cases": len(subset),
            "positive_cases": len(group_positive),
            "negative_cases": len(subset) - len(group_positive),
            "recall@5": round(
                sum(
                    1
                    for row in group_positive
                    if row["rank"] and row["rank"] <= 5
                )
                / group_total,
                3,
            )
            if group_positive
            else None,
            "recall@10": round(
                sum(
                    1
                    for row in group_positive
                    if row["rank"] and row["rank"] <= 10
                )
                / group_total,
                3,
            )
            if group_positive
            else None,
            "mrr": round(
                sum(1.0 / row["rank"] for row in group_positive if row["rank"])
                / group_total,
                3,
            )
            if group_positive
            else None,
            "ndcg@10": round(
                sum(_ndcg_at_k(row["rank"], 10) for row in group_positive)
                / group_total,
                3,
            )
            if group_positive
            else None,
            "stale_hit_rate": round(
                sum(1 for row in group_forbidden if row["forbidden_hit"])
                / len(group_forbidden),
                3,
            )
            if group_forbidden
            else None,
            "duplicate_rate": round(
                group_duplicates / group_results if group_results else 0.0, 3
            ),
            "latency_p50_ms": _percentile(
                [row["latency_ms"] for row in subset], 50
            ),
        }

    return {
        "db": str(db_path),
        "k": k,
        "mode": "semantic" if embedder is not None else "lexical",
        "cases": rows,
        "positive_cases": len(positive),
        "negative_cases": len(negatives),
        "recall@1": round(recall_at(1), 3),
        "recall@3": round(recall_at(3), 3),
        "recall@5": round(recall_at(5), 3),
        "recall@10": round(recall_at(10), 3),
        f"recall@{k}": round(recall_at(k), 3),
        "mrr": round(mrr, 3),
        "ndcg@10": round(ndcg_at_10, 3),
        "negative_pass_rate": (
            round(negative_pass_rate, 3) if negative_pass_rate is not None else None
        ),
        "stale_hit_rate": (
            round(stale_hit_rate, 3) if stale_hit_rate is not None else None
        ),
        "duplicate_rate": (
            round(duplicate_rate, 3) if duplicate_rate is not None else None
        ),
        "evidence_coverage": (
            round(evidence_coverage, 3) if evidence_coverage is not None else None
        ),
        "source_label_coverage": (
            round(source_label_coverage, 3)
            if source_label_coverage is not None
            else None
        ),
        "tokens_per_recall": round(tokens_per_recall, 1),
        "latency_p50_ms": _percentile(latencies, 50),
        "latency_p95_ms": _percentile(latencies, 95),
        "warm_latency_p50_ms": _percentile(warm_latencies, 50),
        "warm_latency_p95_ms": _percentile(warm_latencies, 95),
        "db_bytes": _db_bytes(db_path),
        "python_peak_bytes": peak_ram_bytes,
        "process_peak_rss_bytes": _process_peak_rss_bytes(),
        "groups": groups,
        "embedding_errors": errors,
    }


def _load_cases(path: str | Path) -> list[Case]:
    raw = json.loads(Path(path).expanduser().read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError("cases file must be a JSON list")
    cases: list[Case] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        query = str(item.get("query") or "").strip()
        kind = str(item.get("kind") or "fact").strip() or "fact"
        expected = str(item.get("expected") or "").strip()
        if not query or (not expected and kind != "negative"):
            continue
        raw_forbidden = item.get("forbidden", ())
        if isinstance(raw_forbidden, str):
            forbidden = (raw_forbidden.strip(),) if raw_forbidden.strip() else ()
        elif isinstance(raw_forbidden, (list, tuple)):
            forbidden = tuple(
                str(value).strip()
                for value in raw_forbidden
                if str(value).strip()
            )
        else:
            forbidden = ()
        group = str(item.get("group") or item.get("scenario") or "general").strip()
        raw_scope_ids = item.get("scope_ids")
        if isinstance(raw_scope_ids, (list, tuple)):
            scope_ids = tuple(str(value) for value in raw_scope_ids)
        else:
            scope_ids = None
        cases.append(
            Case(
                query=query,
                expected=expected,
                kind=kind,
                category=item.get("category"),
                group=group or "general",
                forbidden=forbidden,
                scope_id=str(item.get("scope_id") or ""),
                scope_ids=scope_ids,
                include_superseded=bool(item.get("include_superseded", False)),
                associative_enabled=bool(item.get("associative_enabled", False)),
                min_match_score=(
                    float(item["min_match_score"])
                    if item.get("min_match_score") is not None
                    else None
                ),
                min_vector=(
                    float(item["min_vector"])
                    if item.get("min_vector") is not None
                    else None
                ),
                as_of=str(item.get("as_of") or ""),
                belief_as_of=str(item.get("belief_as_of") or ""),
                prefetch_limit=int(item.get("prefetch_limit") or 5),
                prefetch_relative_floor=(
                    float(item["prefetch_relative_floor"])
                    if item.get("prefetch_relative_floor") is not None
                    else None
                ),
            )
        )
    return cases


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", default="~/.hermes/local_memory.db")
    parser.add_argument(
        "--cases",
        required=True,
        help="JSON case file (list of query/expected objects)",
    )
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--semantic", action="store_true", help="use configured embeddings")
    parser.add_argument(
        "--config",
        default="~/.hermes/local_memory.json",
        help="provider config for --semantic",
    )
    parser.add_argument(
        "--negative-threshold",
        type=float,
        default=0.35,
        help="semantic top-score below this passes a negative case",
    )
    parser.add_argument(
        "--min-match-score",
        type=float,
        default=0.45,
        help="hybrid relevance floor for evidence",
    )
    parser.add_argument(
        "--min-vector",
        type=float,
        default=0.30,
        help="cosine floor for embedded facts (production default: 0.30)",
    )
    parser.add_argument(
        "--user-pref-min-vector",
        type=float,
        default=0.45,
        help="cosine floor for user_pref facts (production default: 0.45)",
    )
    parser.add_argument(
        "--warm-latency",
        action="store_true",
        help="run a second warm pass to measure warm-query latency",
    )
    parser.add_argument("--json", action="store_true", help="machine-readable output")
    args = parser.parse_args(argv)

    db_path = Path(args.db).expanduser()
    if not db_path.exists():
        print(f"database not found: {db_path}", file=sys.stderr)
        return 2
    cases = _load_cases(args.cases)
    embedder = None
    if args.semantic:
        config_path = Path(args.config).expanduser()
        if not config_path.exists():
            print(f"config not found: {config_path}", file=sys.stderr)
            return 2
        config = json.loads(config_path.read_text(encoding="utf-8"))
        embedder = build_embedder(config)
        if embedder is None or not embedder.is_available():
            print("semantic embeddings are not configured/available", file=sys.stderr)
            return 2
    result = run_cases(
        db_path,
        cases,
        k=max(1, args.k),
        embedder=embedder,
        negative_threshold=max(0.0, min(1.0, args.negative_threshold)),
        min_match_score=max(0.0, min(1.0, args.min_match_score)),
        min_vector=max(0.0, min(1.0, args.min_vector)),
        user_pref_min_vector=max(
            0.0, min(1.0, args.user_pref_min_vector)
        ),
        warm_latency=args.warm_latency,
    )
    if args.json:
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return 0

    print(f"DB:   {result['db']}")
    print(f"mode: {result['mode']}")
    print(f"k:    {result['k']}")
    print("")
    for row in result["cases"]:
        if row["kind"] == "negative":
            status = (
                "PASS" if row["negative_pass"] else "FAIL"
                if row["negative_pass"] is not None
                else "n/a"
            )
            print(f"[{status:>4}] {row['query']} (negative)")
        else:
            rank = row["rank"] if row["rank"] is not None else "-"
            print(f"[{rank:>2}] {row['query']}")
        print(
            f"     expected={row['expected']!r} top={row['top']!r} "
            f"group={row['group']} latency={row['latency_ms']}ms"
        )
    print("")
    recall_k_value = result[f"recall@{result['k']}"]
    recall_k_text = (
        ""
        if result["k"] in (1, 3, 5, 10)
        else f"  recall@{result['k']}={recall_k_value}"
    )
    print(
        f"recall@1={result['recall@1']}  recall@3={result['recall@3']}  "
        f"recall@5={result['recall@5']}  recall@10={result['recall@10']}"
        f"{recall_k_text}  mrr={result['mrr']}  ndcg@10={result['ndcg@10']}"
    )
    if result["negative_pass_rate"] is not None:
        print(f"negative_pass_rate={result['negative_pass_rate']}")
    if result["stale_hit_rate"] is not None:
        print(f"stale_hit_rate={result['stale_hit_rate']}")
    if result["duplicate_rate"] is not None:
        print(f"duplicate_rate={result['duplicate_rate']}")
    if result["evidence_coverage"] is not None:
        print(f"evidence_coverage={result['evidence_coverage']}")
    if result["source_label_coverage"] is not None:
        print(f"source_label_coverage={result['source_label_coverage']}")
    print(
        f"tokens_per_recall={result['tokens_per_recall']}  "
        f"latency_p50_ms={result['latency_p50_ms']}  "
        f"latency_p95_ms={result['latency_p95_ms']}"
    )
    if result["warm_latency_p50_ms"] is not None:
        print(
            f"warm_latency_p50_ms={result['warm_latency_p50_ms']}  "
            f"warm_latency_p95_ms={result['warm_latency_p95_ms']}"
        )
    print(
        f"db_bytes={result['db_bytes']}  "
        f"python_peak_bytes={result['python_peak_bytes']}  "
        f"process_peak_rss_bytes={result['process_peak_rss_bytes']}"
    )
    if result.get("embedding_errors"):
        print(f"embedding_errors={len(result['embedding_errors'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
