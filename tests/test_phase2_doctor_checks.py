"""Phase 2 doctor checks: FK orphans, embedding backend, release metadata."""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import core.cli as cli  # noqa: E402
import core.doctor as doctor  # noqa: E402
from core.store import MemoryStore  # noqa: E402


class DoctorPhase2Tests(unittest.TestCase):
    def setUp(self) -> None:
        self.tempdir = tempfile.TemporaryDirectory(prefix="lm-doctor-phase2-")
        self.home = Path(self.tempdir.name)
        self.db_path = self.home / "local_memory.db"
        self.backup_dir = self.home / "backups"
        self.cache_dir = self.home / "hf-cache"
        self.cache_dir.mkdir()
        self.config = {
            "db_path": str(self.db_path),
            "backup_dir": str(self.backup_dir),
        }
        (self.home / "local_memory.json").write_text(
            json.dumps(self.config), encoding="utf-8"
        )

    def tearDown(self) -> None:
        self.tempdir.cleanup()

    def _insert_orphan_chunk(self) -> int:
        MemoryStore(self.db_path).close()
        connection = sqlite3.connect(self.db_path)
        try:
            connection.execute("PRAGMA foreign_keys=OFF")
            cursor = connection.execute(
                "INSERT INTO event_chunks ("
                "event_id, session_id, chunk_index, role, content, "
                "created_at, content_hash) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    999999,
                    "orphan-session",
                    0,
                    "user",
                    "orphan chunk for doctor test",
                    "2026-01-01T00:00:00+00:00",
                    "orphan-doctor-hash",
                ),
            )
            connection.commit()
            return int(cursor.lastrowid)
        finally:
            connection.close()

    def _count_orphan_chunks(self) -> int:
        connection = sqlite3.connect(self.db_path)
        try:
            return int(
                connection.execute(
                    "SELECT COUNT(*) FROM event_chunks c "
                    "WHERE NOT EXISTS (SELECT 1 FROM events e "
                    "WHERE e.id = c.event_id)"
                ).fetchone()[0]
            )
        finally:
            connection.close()

    def _run_cli(self, *argv: str) -> tuple[int, str, str]:
        parser = argparse.ArgumentParser(prog="hermes")
        subs = parser.add_subparsers()
        local_memory = subs.add_parser("local-memory")
        cli.register_cli(local_memory)
        args = parser.parse_args(["local-memory", *argv])
        stdout, stderr = io.StringIO(), io.StringIO()
        with mock.patch.object(cli, "_home", return_value=self.home):
            with contextlib.redirect_stdout(stdout):
                with contextlib.redirect_stderr(stderr):
                    code = args.func(args)
        return code, stdout.getvalue(), stderr.getvalue()

    def test_foreign_key_check_detects_orphan_and_reports_details(self) -> None:
        orphan_id = self._insert_orphan_chunk()
        report = doctor.collect_checks(
            self.home,
            self.config,
            db_path=self.db_path,
            backup_dir=self.backup_dir,
            cache_dir=self.cache_dir,
            check_network=False,
        )
        check = next(
            c for c in report.checks if c.id == "database:foreign-keys"
        )
        self.assertEqual(check.status, doctor.FAIL)
        self.assertEqual(check.details["orphan_chunks_count"], 1)
        self.assertEqual(
            check.details["foreign_key_violations"][0]["table"],
            "event_chunks",
        )
        self.assertEqual(
            check.details["foreign_key_violations"][0]["parent"], "events"
        )
        self.assertIn(
            "rowid", check.details["foreign_key_violations"][0]
        )
        self.assertIn(
            "fk_index", check.details["foreign_key_violations"][0]
        )
        self.assertEqual(check.details["orphan_chunks"][0]["id"], orphan_id)

    def test_read_only_doctor_does_not_repair_orphans(self) -> None:
        self._insert_orphan_chunk()
        code, stdout, stderr = self._run_cli("doctor", "--json")
        self.assertEqual(code, 1, stderr)
        payload = json.loads(stdout)
        fk_check = next(
            item
            for item in payload["checks"]
            if item["id"] == "database:foreign-keys"
        )
        self.assertEqual(fk_check["status"], doctor.FAIL)
        self.assertEqual(self._count_orphan_chunks(), 1)

    def test_generic_fix_does_not_remove_orphans(self) -> None:
        self._insert_orphan_chunk()
        _code, _stdout, _stderr = self._run_cli("doctor", "--fix", "--json")
        self.assertEqual(self._count_orphan_chunks(), 1)

    def test_fix_orphans_repairs_and_rechecks(self) -> None:
        self._insert_orphan_chunk()
        results = doctor.fix_orphan_rows(self.db_path)
        self.assertEqual(self._count_orphan_chunks(), 0)
        self.assertTrue(
            any(
                item.get("action") == "cleanup_orphan_chunks"
                and item.get("status") == "ok"
                for item in results
            ),
            results,
        )
        report = doctor.collect_checks(
            self.home,
            self.config,
            db_path=self.db_path,
            backup_dir=self.backup_dir,
            cache_dir=self.cache_dir,
            check_network=False,
        )
        check = next(
            c for c in report.checks if c.id == "database:foreign-keys"
        )
        self.assertEqual(check.status, doctor.OK)
        self.assertEqual(check.details["orphan_chunks_count"], 0)

    def test_cli_fix_orphans_flag_is_explicit(self) -> None:
        self._insert_orphan_chunk()
        code, stdout, stderr = self._run_cli(
            "doctor", "--fix-orphans", "--json"
        )
        self.assertEqual(code, 0, stderr)
        payload = json.loads(stdout)
        self.assertEqual(self._count_orphan_chunks(), 0)
        self.assertTrue(
            any(
                item.get("action") == "cleanup_orphan_chunks"
                for item in payload.get("repairs", [])
            ),
            payload.get("repairs"),
        )

    def test_cli_fix_orphans_dry_run_writes_nothing(self) -> None:
        self._insert_orphan_chunk()
        code, stdout, stderr = self._run_cli(
            "doctor", "--fix-orphans", "--dry-run", "--json"
        )
        self.assertEqual(code, 1, stderr)
        self.assertEqual(self._count_orphan_chunks(), 1)
        payload = json.loads(stdout)
        self.assertTrue(
            any(
                item.get("status") == "planned"
                for item in payload.get("repairs", [])
            ),
            payload.get("repairs"),
        )

    def test_embedding_backend_is_degraded_when_cache_exists_without_imports(
        self,
    ) -> None:
        config = {
            **self.config,
            "semantic_recall": True,
            "embedding_provider": "huggingface",
            "embedding_model": "Qwen/Qwen3-Embedding-0.6B",
            "embedding_local_files_only": True,
        }
        with mock.patch.object(
            doctor,
            "_model_cache_exists",
            return_value=(True, self.cache_dir / "models--qwen"),
        ), mock.patch.object(
            doctor,
            "_import_embedding_backend_module",
            side_effect=ImportError("torch is not installed"),
        ):
            report = doctor.collect_checks(
                self.home,
                config,
                db_path=self.db_path,
                backup_dir=self.backup_dir,
                cache_dir=self.cache_dir,
                check_network=False,
            )
        check = next(
            c for c in report.checks if c.id == "runtime:embedding-backend"
        )
        self.assertEqual(check.status, doctor.DEGRADED)
        self.assertIn("degraded", check.message)
        hint = check.details["hint"]
        self.assertIn("local-embeddings", hint)
        self.assertIn("never installs packages", hint)
        self.assertNotIn("pip install", hint)

    def test_embedding_backend_is_ok_when_not_required(self) -> None:
        report = doctor.collect_checks(
            self.home,
            self.config,
            db_path=self.db_path,
            backup_dir=self.backup_dir,
            cache_dir=self.cache_dir,
            check_network=False,
        )
        check = next(
            c for c in report.checks if c.id == "runtime:embedding-backend"
        )
        self.assertEqual(check.status, doctor.OK)

    def test_release_metadata_aligns_on_1_0_4(self) -> None:
        check = doctor._release_metadata_check()
        self.assertEqual(check.status, doctor.OK)
        self.assertEqual(check.details["mismatches"], [])
        self.assertEqual(
            set(check.details["versions"]),
            {"plugin.yaml", "pyproject.toml", "__init__.py", "CHANGELOG.md"},
        )
        self.assertTrue(
            all(
                version == "1.3.0"
                for version in check.details["versions"].values()
            )
        )

    def test_release_metadata_detects_version_drift(self) -> None:
        with mock.patch.object(doctor, "_init_version", return_value="1.0.3"):
            check = doctor._release_metadata_check()
        self.assertEqual(check.status, doctor.FAIL)
        self.assertIn("__init__.py", check.details["mismatches"])
        self.assertIn("version drift", check.message)


if __name__ == "__main__":
    unittest.main()
