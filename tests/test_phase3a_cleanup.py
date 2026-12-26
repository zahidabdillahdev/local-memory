"""Phase 3a regressions for removed dead parameters."""

from __future__ import annotations

import inspect
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.consolidation import Consolidator  # noqa: E402
from core.store import MemoryStore  # noqa: E402
from core.temporal import fact_temporal_score  # noqa: E402


class DeadParameterCleanupTests(unittest.TestCase):
    def test_removed_parameters_are_absent_from_signatures(self) -> None:
        self.assertNotIn(
            "stale_after_seconds",
            inspect.signature(MemoryStore.job_health).parameters,
        )
        self.assertNotIn(
            "reference_date", inspect.signature(fact_temporal_score).parameters
        )
        self.assertNotIn(
            "peer_id",
            inspect.signature(
                Consolidator._build_llm_representation
            ).parameters,
        )

    def test_job_health_rejects_removed_parameter(self) -> None:
        with tempfile.TemporaryDirectory(prefix="lm-phase3a-") as tmp:
            store = MemoryStore(Path(tmp) / "memory.db")
            try:
                self.assertIn("evolve_fact", store.job_health())
                with self.assertRaises(TypeError):
                    store.job_health(stale_after_seconds=1.0)
            finally:
                store.close()

    def test_fact_temporal_score_rejects_removed_parameter(self) -> None:
        with self.assertRaises(TypeError):
            fact_temporal_score({}, None, reference_date=None)


if __name__ == "__main__":
    unittest.main()
