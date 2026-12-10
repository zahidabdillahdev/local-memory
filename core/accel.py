"""Optional native-accelerator helpers (NumPy only, never required).

The plugin stays importable with the standard library alone.  NumPy, when the
host environment already provides it, accelerates vector scans; every caller
must keep a pure-Python fallback for hosts without it.
"""

from __future__ import annotations

from typing import Any

_NUMPY: Any = None
_NUMPY_TRIED = False


def optional_numpy() -> Any:
    """Return the NumPy module when available, else None (result cached)."""

    global _NUMPY, _NUMPY_TRIED
    if not _NUMPY_TRIED:
        try:
            import numpy as numpy_module
        except ImportError:
            numpy_module = None
        _NUMPY = numpy_module
        _NUMPY_TRIED = True
    return _NUMPY
