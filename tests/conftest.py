"""Make the repository root importable when pytest runs from ``tests/``.

CI runs ``python -m pytest -c pytest.ini`` with ``working-directory: tests``.
The package installs as ``hermes_local_memory``; repository tests intentionally
import the source tree via ``core.*``, so add the checkout root to ``sys.path``
before collection.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
