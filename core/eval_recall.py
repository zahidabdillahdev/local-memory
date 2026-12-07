"""Small baseline evaluation for local-memory recall.

Usage:
    python3 eval_recall.py --db /path/to/local_memory.db --cases cases.json

The case file is a JSON list of ``{"query", "expected", "kind", "category"}``
objects. Add the questions you actually ask; a memory system that only passes
synthetic keyword queries is not being measured.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

try:  # package import when run as a plugin module
    from .embeddings import EmbeddingIndex, build_embedder
    from .recall import is_profile_query
    from .sessions import SessionRecall
    from .store import MemoryStore
except ImportError:  # direct script run
    from core.embeddings import EmbeddingIndex, build_embedder
    from core.recall import is_profile_query
    from core.sessions import SessionRecall
    from core.store import MemoryStore


@dataclass(frozen=True)
class Case:
    query: str
    expected: str
    kind: str = "fact"  # fact | session | negative
    category: str | None = None


def _match(row: dict[str, Any], expected: str) -> bool:
    haystack = " ".join(
        str(row.get(key) or "")
        for key in ("text", "title", "summary", "topics", "snippet", "content")
    ).lower()
    return expected.lower() in haystack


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
) -> dict[str, Any]:
    store = MemoryStore(db_path)
    sessions = SessionRecall(store.db_path)
    index = EmbeddingIndex(store.db_path, embedder) if embedder is not None else None
    rows: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []
    try:
        for case in cases:
            query_vector: list[float] = []
            if index is not None:
                try:
                    embed_query = getattr(embedder, "embed_query", None)
                    query_vector = (
                        embed_query(case.query)
                        if embed_query is not None
                        else embedder.embed_one(case.query)
                    )
                except Exception as exc:
                    errors.append({"query": case.query, "error": str(exc)[:300]})
                    query_vector = []
            if case.kind == "session":
                if index is not None and query_vector:
                    scores = index.scores(query_vector, "summary", limit=50)
                    results = sessions.search_summaries_hybrid(
                        case.query,
                        vector_scores=scores,
                        limit=k,
                        min_match_score=min_match_score,
                        min_vector=min_vector,
                    )
                else:
                    results = sessions.search_summaries(case.query, limit=k)
            else:
                if index is not None and query_vector:
                    scores = index.scores(query_vector, "fact", limit=50)
                    results = store.search_hybrid(
                        case.query,
                        vector_scores=scores,
                        limit=k,
                        category=case.category,
                        profile_intent=is_profile_query(case.query),
                        min_match_score=min_match_score,
                        min_vector=min_vector,
                        user_pref_min_vector=user_pref_min_vector,
                    )
                else:
                    results = store.search(
                        case.query, limit=k, category=case.category
                    )
            if case.kind == "negative":
                negative_pass = None
                if index is not None:
                    top_score = max(
                        (float(row.get("match_score") or 0.0) for row in results),
                        default=0.0,
                    )
                    negative_pass = top_score < float(negative_threshold)
                rank = None
            else:
                rank = next(
                    (index + 1 for index, row in enumerate(results) if _match(row, case.expected)),
                    None,
                )
                negative_pass = None
            rows.append(
                {
                    "query": case.query,
                    "expected": case.expected,
                    "kind": case.kind,
                    "rank": rank,
                    "negative_pass": negative_pass,
                    "count": len(results),
                    "top": (results[0].get("text") or results[0].get("title") or "")[:120]
                    if results
                    else "",
                }
            )
    finally:
        if index is not None:
            index.close()
        sessions.close()
        store.close()

    positive = [row for row in rows if row["kind"] != "negative"]
    negatives = [row for row in rows if row["kind"] == "negative"]
    total = len(positive) or 1
    recall_at_1 = sum(1 for row in positive if row["rank"] == 1) / total
    recall_at_3 = sum(1 for row in positive if row["rank"] and row["rank"] <= 3) / total
    recall_at_k = sum(1 for row in positive if row["rank"] and row["rank"] <= k) / total
    mrr = sum(1.0 / row["rank"] for row in positive if row["rank"]) / total
    evaluated_negatives = [row for row in negatives if row["negative_pass"] is not None]
    negative_pass_rate = (
        sum(1 for row in evaluated_negatives if row["negative_pass"])
        / len(evaluated_negatives)
        if evaluated_negatives
        else None
    )
    return {
        "db": str(db_path),
        "k": k,
        "mode": "semantic" if embedder is not None else "lexical",
        "cases": rows,
        "positive_cases": len(positive),
        "negative_cases": len(negatives),
        "recall@1": round(recall_at_1, 3),
        "recall@3": round(recall_at_3, 3),
        f"recall@{k}": round(recall_at_k, 3),
        "mrr": round(mrr, 3),
        "negative_pass_rate": (
            round(negative_pass_rate, 3) if negative_pass_rate is not None else None
        ),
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
        expected = str(item.get("expected") or "").strip()
        if not query or not expected:
            continue
        cases.append(
            Case(
                query=query,
                expected=expected,
                kind=str(item.get("kind") or "fact"),
                category=item.get("category"),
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
        print(f"     expected={row['expected']!r} top={row['top']!r}")
    print("")
    recall_k = result[f"recall@{result['k']}"]
    print(
        f"recall@1={result['recall@1']}  recall@3={result['recall@3']}  "
        f"recall@{result['k']}={recall_k}  mrr={result['mrr']}"
    )
    if result["negative_pass_rate"] is not None:
        print(f"negative_pass_rate={result['negative_pass_rate']}")
    if result.get("embedding_errors"):
        print(f"embedding_errors={len(result['embedding_errors'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
