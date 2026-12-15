"""Tests that keep neuroclamp_agent separate from the library and the UI."""

import ast
import subprocess
import sys
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize(
    "imported, absent",
    [
        ("neuroclamp_agent", ("reflex", "neuroclamp_ui")),
        ("neuroclamp", ("neuroclamp_agent",)),
    ],
)
def test_import_does_not_pull_in_other_layers(
    imported: str, absent: tuple[str, ...]
) -> None:
    """Importing one layer does not import the layers it must not depend on.

    Args:
        imported: Package to import in a fresh interpreter.
        absent: Top-level modules that the import must not load.
    """
    code = (
        f"import sys, {imported}\n"
        f"loaded = [m for m in {absent!r} if m in sys.modules]\n"
        "assert not loaded, loaded\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True, cwd=_ROOT)


@pytest.mark.parametrize("package", ["neuroclamp", "neuroclamp_ui"])
def test_package_never_imports_the_agent(package: str) -> None:
    """No module of the library or the UI imports neuroclamp_agent.

    Args:
        package: Directory of the package whose sources are scanned.
    """
    offenders = []
    for path in (_ROOT / package).rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                names = [node.module or ""]
            else:
                continue
            if any(name.split(".")[0] == "neuroclamp_agent" for name in names):
                offenders.append(str(path.relative_to(_ROOT)))

    assert offenders == []
