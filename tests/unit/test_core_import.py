"""Importing neuroclamp fails clearly when the compiled core is missing."""

from __future__ import annotations

import subprocess
import sys


def test_import_fails_without_the_compiled_core() -> None:
    """A missing ``neuroclamp._core`` stops the import with install guidance."""
    # A None entry in sys.modules makes the import raise ImportError.
    code = "import sys; sys.modules['neuroclamp._core'] = None; import neuroclamp"
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=False
    )
    assert result.returncode != 0
    assert "neuroclamp._core" in result.stderr
    assert "Rust" in result.stderr
