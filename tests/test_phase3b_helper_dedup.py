"""Phase 3b regressions for shared helper deduplication."""

from __future__ import annotations

import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import core.cli as cli  # noqa: E402
import core.doctor as doctor  # noqa: E402
import core.paths as paths  # noqa: E402
import tui.app as tui_app  # noqa: E402
import tui.data as tui_data  # noqa: E402
from core.config import _coerce_bool, load_config_file  # noqa: E402
from core.embeddings import EmbeddingConfig  # noqa: E402

TRUE_FLAG_TEXT = {"1", "true", "yes", "on"}
FLAG_VALUES = (
    True,
    False,
    None,
    "",
    "true",
    "false",
    "1",
    "0",
    "yes",
    "no",
    "on",
    "off",
    "disabled",
    "maybe",
    0,
    1,
    2,
    1.0,
)


def _legacy_flag(value) -> bool:
    return str(value).strip().lower() in TRUE_FLAG_TEXT


def _load_provider_module():
    spec = importlib.util.spec_from_file_location(
        "local_memory_phase3b_test",
        ROOT / "__init__.py",
        submodule_search_locations=[str(ROOT)],
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules["local_memory_phase3b_test"] = module
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


class DisplayPathTests(unittest.TestCase):
    def test_shared_display_path_preserves_edge_cases(self) -> None:
        home = Path.home()
        cases = (
            (home / ".hermes" / "local_memory.db", "~/.hermes/local_memory.db"),
            (home, "~/."),
            (home / "missing" / "not-there.db", "~/missing/not-there.db"),
            (Path("/tmp/local-memory-outside.db"), "/tmp/local-memory-outside.db"),
            (Path("relative.db"), "relative.db"),
            ("~/.hermes/local_memory.db", "~/.hermes/local_memory.db"),
        )
        for raw, expected in cases:
            self.assertEqual(paths.display_path(raw), expected, raw)
        self.assertEqual(
            paths.display_path(str(home / "x.db")),
            paths.display_path(home / "x.db"),
        )

    def test_cli_provider_and_tui_use_the_shared_helper(self) -> None:
        self.assertIs(cli._display_path, paths.display_path)
        self.assertIs(tui_app._short_path, paths.display_path)
        provider_module = _load_provider_module()
        self.assertTrue(
            provider_module._display_path.__module__.endswith("core.paths")
        )
        probe = Path.home() / ".hermes" / "local_memory.db"
        self.assertEqual(
            provider_module._display_path(probe),
            paths.display_path(probe),
        )

    def test_tui_custom_config_path_uses_shared_loader(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-phase3b-") as tmp:
            config_path = Path(tmp) / "custom.json"
            config_path.write_text('{"prefetch_limit": 11}', encoding="utf-8")
            self.assertEqual(
                tui_data._load_config_path(config_path),
                load_config_file(config_path),
            )


class CoercionParityTests(unittest.TestCase):
    def test_flag_coercion_matches_legacy_true_set(self) -> None:
        for value in FLAG_VALUES:
            expected = _legacy_flag(value)
            self.assertEqual(
                _coerce_bool(str(value), False), expected, repr(value)
            )
            for key, attribute in (
                ("embedding_local_files_only", "local_files_only"),
                ("embedding_trust_remote_code", "local_trust_remote_code"),
            ):
                parsed = EmbeddingConfig.from_config(
                    {"embedding_provider": "none", key: value}
                )
                self.assertEqual(
                    getattr(parsed, attribute), expected, (key, repr(value))
                )

    def test_embedding_config_missing_flag_defaults(self) -> None:
        parsed = EmbeddingConfig.from_config({"embedding_provider": "none"})
        self.assertTrue(parsed.local_files_only)
        self.assertFalse(parsed.local_trust_remote_code)

    def test_doctor_local_only_flag_matches_legacy_true_set(self) -> None:
        stub = doctor.Check(
            id="package:stub",
            category="Embedding Provider",
            name="stub",
            status=doctor.OK,
            message="ok",
        )
        with tempfile.TemporaryDirectory(prefix="lm-phase3b-") as tmp:
            for value in FLAG_VALUES:
                expected = _legacy_flag(value)
                with mock.patch.object(
                    doctor, "_check_package", return_value=stub
                ):
                    checks = doctor._embedding_detail_checks(
                        {
                            "semantic_recall": True,
                            "embedding_provider": "huggingface",
                            "embedding_model": "BAAI/bge-small-en-v1.5",
                            "embedding_local_files_only": value,
                        },
                        cache_dir=tmp,
                        check_network=False,
                    )
                cache_check = next(
                    check
                    for check in checks
                    if check.id == "embedding:model-cache"
                )
                self.assertEqual(
                    cache_check.details["local_files_only"],
                    expected,
                    repr(value),
                )
                self.assertEqual(
                    cache_check.status,
                    doctor.FAIL if expected else doctor.WARN,
                    repr(value),
                )


if __name__ == "__main__":
    unittest.main()
