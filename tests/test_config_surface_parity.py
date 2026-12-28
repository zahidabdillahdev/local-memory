"""Config surface parity: CONFIG_SCHEMA, DEFAULT_CONFIG, read/write, TUI loader."""

from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import core.config as config  # noqa: E402
import tui.data as tui_data  # noqa: E402
from core.config_schema import CONFIG_SCHEMA  # noqa: E402

ZERO_NUMERIC_KEYS = {
    "embedding_dimensions",
    "prefetch_relative_floor",
    "consolidation_trigger_pending_observations",
    "dream_trigger_pending_facts",
    "dream_candidate_limit",
    "proactive_evolution_max_links",
    "proactive_evolution_min_similarity",
    "proactive_evolution_lexical_min_similarity",
    "associative_weight",
    "associative_hop_decay",
    "associative_cross_session_bonus",
}

NONZERO_NUMERIC_VALUES = {
    "embedding_prefetch_timeout": 1.5,
    "prefetch_limit": 7,
    "associative_hops": 1,
    "associative_max_seeds": 3,
    "associative_max_edges": 250,
    "backup_keep": 9,
    "reconcile_confidence_floor": 0.55,
    "context_ttl_days": 14,
    "lifecycle_decay_floor": 0.05,
}

TEXT_VALUES = {
    "embedding_provider": "openai_compatible",
    "embedding_preset": "ollama",
    "embedding_model": "custom-embedding-model",
    "embedding_base_url": "http://127.0.0.1:11434/v1",
    "embedding_api_key_env": "CUSTOM_EMBEDDING_KEY",
    "embedding_dtype": "float32",
    "reconciliation_cross_source_policy": "supersede",
}


def _load_provider_module():
    spec = importlib.util.spec_from_file_location(
        "local_memory_config_parity_test",
        ROOT / "__init__.py",
        submodule_search_locations=[str(ROOT)],
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules["local_memory_config_parity_test"] = module
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _schema_values() -> dict:
    values: dict = {}
    for field in CONFIG_SCHEMA.fields:
        if field.kind == "bool":
            values[field.key] = False
        elif field.kind == "number":
            if field.key in ZERO_NUMERIC_KEYS:
                values[field.key] = 0
            else:
                values[field.key] = NONZERO_NUMERIC_VALUES[field.key]
        else:
            values[field.key] = TEXT_VALUES[field.key]
    return values


class ConfigSurfaceParityTests(unittest.TestCase):
    def setUp(self) -> None:
        self.provider = _load_provider_module().LocalMemoryProvider()
        self.schema_keys = [field.key for field in CONFIG_SCHEMA.fields]
        self.schema_values = _schema_values()

    def test_every_declared_key_is_readable(self) -> None:
        self.assertEqual(len(self.schema_keys), len(set(self.schema_keys)))
        for key in self.schema_keys:
            self.assertIn(key, config.DEFAULT_CONFIG)
        with tempfile.TemporaryDirectory(prefix="lm-config-read-") as tmp:
            values = self.provider.read_config_fields(tmp)["values"]
        for key in self.schema_keys:
            self.assertIn(key, values, key)
        self.assertEqual(set(values), set(config.DEFAULT_CONFIG))
        self.assertEqual(set(self.schema_values), set(self.schema_keys))

    def test_every_declared_key_writes_and_reads_back(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-config-write-") as tmp:
            home = Path(tmp)
            self.provider.write_config_fields(self.schema_values, str(home))
            values = self.provider.read_config_fields(str(home))["values"]
            loaded = config._load_config(home)
            for key in self.schema_keys:
                self.assertEqual(values[key], self.schema_values[key], key)
                self.assertEqual(loaded[key], self.schema_values[key], key)

    def test_every_declared_key_round_trips_individually(self) -> None:
        for key, expected in self.schema_values.items():
            with tempfile.TemporaryDirectory(
                prefix="lm-config-key-"
            ) as tmp:
                home = Path(tmp)
                self.provider.write_config_fields({key: expected}, str(home))
                values = self.provider.read_config_fields(str(home))["values"]
                self.assertEqual(values[key], expected, key)

    def test_boolean_declared_keys_round_trip_true_and_false(self) -> None:
        bool_keys = [
            field.key for field in CONFIG_SCHEMA.fields if field.kind == "bool"
        ]
        self.assertTrue(bool_keys)
        with tempfile.TemporaryDirectory(prefix="lm-config-bool-") as tmp:
            home = Path(tmp)
            self.provider.write_config_fields(
                {key: True for key in bool_keys}, str(home)
            )
            values = self.provider.read_config_fields(str(home))["values"]
            for key in bool_keys:
                self.assertIs(values[key], True, key)
            self.provider.write_config_fields(
                {key: False for key in bool_keys}, str(home)
            )
            values = self.provider.read_config_fields(str(home))["values"]
            for key in bool_keys:
                self.assertIs(values[key], False, key)

    def test_zero_capable_number_keys_round_trip_zero(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-config-zero-") as tmp:
            home = Path(tmp)
            self.provider.write_config_fields(
                {key: 1 for key in ZERO_NUMERIC_KEYS}, str(home)
            )
            values = self.provider.read_config_fields(str(home))["values"]
            for key in ZERO_NUMERIC_KEYS:
                self.assertEqual(values[key], 1, key)
            self.provider.write_config_fields(
                {key: 0 for key in ZERO_NUMERIC_KEYS}, str(home)
            )
            values = self.provider.read_config_fields(str(home))["values"]
            for key in ZERO_NUMERIC_KEYS:
                self.assertEqual(values[key], 0, key)

    def test_saving_one_declared_key_preserves_the_others(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-config-preserve-") as tmp:
            home = Path(tmp)
            self.provider.write_config_fields(self.schema_values, str(home))
            self.provider.write_config_fields({"prefetch_limit": 9}, str(home))
            values = self.provider.read_config_fields(str(home))["values"]
            self.assertEqual(values["prefetch_limit"], 9)
            for key, expected in self.schema_values.items():
                if key == "prefetch_limit":
                    continue
                self.assertEqual(values[key], expected, key)

    def test_legacy_config_schema_covers_default_config(self) -> None:
        schema = self.provider.get_config_schema()
        keys = [str(item.get("key") or "") for item in schema]
        self.assertEqual(len(keys), len(set(keys)))
        self.assertEqual(set(keys), set(config.DEFAULT_CONFIG))
        by_key = {str(item["key"]): item for item in schema}
        for key, default in config.DEFAULT_CONFIG.items():
            item = by_key[key]
            self.assertIn(item.get("type"), {"text", "integer", "number", "boolean"})
            if isinstance(default, bool):
                self.assertEqual(item["default"], default, key)
            elif isinstance(default, int):
                self.assertEqual(item["default"], default, key)
            elif isinstance(default, float):
                self.assertEqual(item["default"], default, key)
            elif isinstance(default, list):
                self.assertEqual(item["default"], ",".join(default), key)
            else:
                self.assertEqual(item["default"], default, key)
        self.assertEqual(by_key["embedding_query_prompt"]["default"], "")
        for key in (
            "db_path",
            "prefetch_relative_floor",
            "embedding_provider",
            "isolate_subagent_writes",
            "associative_max_edges",
        ):
            self.assertIn(key, by_key)

    def test_tui_config_path_uses_shared_loader(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-tui-loader-") as tmp:
            root = Path(tmp)
            custom = root / "custom.json"
            custom.write_text(
                json.dumps(
                    {
                        "prefetch_limit": 12,
                        "proactive_evolution_enabled": False,
                        "associative_hops": 1,
                        "auto_scope": "false",
                    }
                ),
                encoding="utf-8",
            )
            expected = config.load_config_file(custom)
            self.assertEqual(tui_data._load_config_path(custom), expected)
            self.assertEqual(expected["prefetch_limit"], 12)
            self.assertFalse(expected["proactive_evolution_enabled"])
            self.assertEqual(expected["associative_hops"], 1)
            self.assertFalse(expected["auto_scope"])
            self.assertEqual(
                tui_data._load_config_path(root / "missing.json"),
                config._load_config(root),
            )
            with mock.patch.object(
                tui_data, "load_config_file", return_value={"sentinel": True}
            ) as loader:
                self.assertEqual(
                    tui_data._load_config_path(custom), {"sentinel": True}
                )
            loader.assert_called_once_with(custom)


if __name__ == "__main__":
    unittest.main()
