"""Deterministic synthetic fixture for the recall evaluation baseline.

Usage:
    python3 evals/recall_fixture.py --db /tmp/local-memory-eval.db
    python3 -m core.eval_recall --db /tmp/local-memory-eval.db \
        --cases evals/recall_cases.json --warm-latency
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.sessions import SessionRecall  # noqa: E402
from core.store import MemoryStore  # noqa: E402


def build_fixture(db_path: str | Path) -> Path:
    path = Path(db_path).expanduser()
    if path.exists():
        raise FileExistsError(f"refusing to overwrite existing database: {path}")
    store = MemoryStore(path)
    sessions = SessionRecall(path)
    try:
        store.add_fact(
            "Commit vector search terakhir adalah 768dd12",
            category="project",
            source="user",
        )
        store.add_fact(
            "Arsitektur local-first memprioritaskan dependensi minimal",
            category="project",
            source="user",
        )
        store.add_fact(
            "Database sebelum migrasi memakai MySQL",
            category="project",
            source="user",
            reference_time="2024-01-01T00:00:00+00:00",
            occurred_at="2024-06-10T10:00:00+00:00",
        )
        store.add_fact(
            "Database sekarang memakai SQLite",
            category="project",
            source="user",
        )
        old = store.add_fact(
            "Pengguna memakai PostgreSQL untuk database utama", source="user"
        )
        new = store.add_fact(
            "Pengguna memakai SQLite untuk database utama", source="user"
        )
        store.supersede_fact(old["id"], new["id"])
        hop_seed = store.add_fact(
            "Vector search memakai NumPy",
            category="project",
            source="user",
        )
        hop_neighbor = store.add_fact(
            "Operasi matriks mempercepat pencarian vektor",
            category="project",
            source="user",
        )
        store.add_link(
            hop_seed["id"],
            hop_neighbor["id"],
            relation="supports",
            weight=0.9,
            confidence=0.9,
        )
        store.add_fact(
            "Keputusan arsitektur yang masih berlaku adalah SQLite",
            category="decision",
            source="user",
        )
        secret = store.add_fact(
            "Kode rahasia proyek adalah BIRU-42",
            category="general",
            source="user",
        )
        store.forget_fact(secret["id"], hard=True, reason="eval fixture")
        store.add_fact(
            "Proyek rahasia memakai Redis",
            scope_id="git:proyek-rahasia",
            source="user",
        )
        # Weak lexical distractors for prefetch precision checks.
        store.add_fact(
            "Arsitektur jaringan kantor memakai kabel Cat6 dan switch lama",
            category="project",
            source="user",
        )
        store.add_fact(
            "Laporan bulanan mencatat efisiensi biaya listrik naik tipis",
            category="general",
            source="user",
        )
        store.add_fact(
            "Preferensi warna tema editor adalah hijau gelap",
            category="user_pref",
            source="user",
        )
        sessions.upsert_summary(
            "eval-session-1",
            "Keputusan dari beberapa sesi lalu memilih arsitektur local-first",
            title="Keputusan local-first",
            topics="arsitektur",
        )
        sessions.upsert_summary(
            "eval-session-2",
            "Sesi awal membahas rencana proyek dan jadwal kerja",
            title="Rencana proyek",
            topics="proyek",
        )
    finally:
        sessions.close()
        store.close()
    return path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", required=True)
    args = parser.parse_args(argv)
    path = build_fixture(args.db)
    print(f"fixture ready: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
