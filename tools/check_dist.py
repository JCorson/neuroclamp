"""Verify the contents of the built wheel and sdist before publishing.

Usage::

    uv build
    uv run --no-project python tools/check_dist.py dist

The directory holds one sdist and one or more wheels (the release workflow
collects a wheel per platform); every wheel is checked.

The checks guard what an installed ``neuroclamp`` needs at runtime (the
compiled Rust core, help pages, JS templates, screenshots), the Rust sources
the sdist needs to rebuild that core, and what must stay out of both (a top-level
``rxconfig`` module, tests, build caches). The script uses only the standard
library, so it runs without the project environment. It exits non-zero and
lists every failure if any check fails.
"""

import argparse
import sys
import tarfile
import zipfile
from email.parser import Parser
from pathlib import Path

#: Files that must be present in the wheel, as glob patterns with the minimum
#: number of matches each.
WHEEL_REQUIRED: dict[str, int] = {
    "neuroclamp/__init__.py": 1,
    "neuroclamp/py.typed": 1,
    "neuroclamp/presets/*.py": 1,
    "neuroclamp_agent/__init__.py": 1,
    "neuroclamp_agent/mcp_server.py": 1,
    "neuroclamp_agent/py.typed": 1,
    "neuroclamp_agent/targets/*.toml": 2,
    "neuroclamp_agent/tools/*.py": 4,
    "neuroclamp_cli/__init__.py": 1,
    "neuroclamp_cli/__main__.py": 1,
    "neuroclamp_cli/cli.py": 1,
    "neuroclamp_ui/__init__.py": 1,
    "neuroclamp_ui/help_content/*.md": 5,
    "neuroclamp_ui/js/*.js": 4,
    "neuroclamp_ui/help_content/screenshots/*.png": 7,
}

#: The compiled Rust core: ``_core.abi3.so`` on Linux and macOS, ``_core.pyd``
#: on Windows. The ``_core.pyi`` stub ships alongside it and does not count.
CORE_EXTENSION_PATTERNS: tuple[str, ...] = (
    "neuroclamp/_core*.so",
    "neuroclamp/_core*.pyd",
)

#: Rust sources the sdist needs so the extension can be built from it.
SDIST_RUST_SOURCES: tuple[str, ...] = (
    "rust/Cargo.toml",
    "rust/Cargo.lock",
    "rust/src/lib.rs",
)

#: Top-level names that must not appear in either artifact.
FORBIDDEN_TOP_LEVEL: tuple[str, ...] = (
    "rxconfig.py",
    "tests",
    "scratch",
    "tools",
    "docs",
    ".web",
    "assets",
)

#: Extras the wheel must provide, each with the distributions that may only be
#: required under it.
EXTRA_ONLY_REQUIREMENTS: dict[str, tuple[str, ...]] = {
    "ui": ("reflex", "plotly", "platformdirs"),
    "agent": ("mcp",),
}


def _single(dist_dir: Path, pattern: str) -> Path:
    """Return the single file in ``dist_dir`` matching ``pattern``.

    Args:
        dist_dir: Directory produced by ``uv build``.
        pattern: Glob pattern for the artifact.

    Returns:
        The path of the one matching artifact.

    Raises:
        SystemExit: If there is not exactly one match.
    """
    matches = sorted(dist_dir.glob(pattern))
    if len(matches) != 1:
        raise SystemExit(f"expected one {pattern} in {dist_dir}, found {matches}")
    return matches[0]


def _requirement_name(requirement: str) -> str:
    """Return the normalized distribution name of a ``Requires-Dist`` value.

    Args:
        requirement: A ``Requires-Dist`` header value, such as
            ``reflex[pydantic]>=0.11.0; extra == "ui"``.

    Returns:
        The lower-cased distribution name.
    """
    name = requirement
    for separator in ("[", ";", "<", ">", "=", "!", "~", " "):
        name = name.split(separator, 1)[0]
    return name.strip().lower().replace("_", "-")


def check_wheel(wheel: Path) -> list[str]:
    """Check the wheel's file list and dependency metadata.

    Args:
        wheel: Path to the built ``.whl`` file.

    Returns:
        A list of failure messages; empty when the wheel is valid.
    """
    failures: list[str] = []
    with zipfile.ZipFile(wheel) as archive:
        names = archive.namelist()
        metadata_name = next(n for n in names if n.endswith(".dist-info/METADATA"))
        metadata = Parser().parsestr(archive.read(metadata_name).decode())

    paths = [Path(name) for name in names]
    for pattern, minimum in WHEEL_REQUIRED.items():
        count = sum(path.match(pattern) for path in paths)
        if count < minimum:
            failures.append(f"wheel: {pattern} matched {count}, expected {minimum}+")
    if not any(path.match(p) for path in paths for p in CORE_EXTENSION_PATTERNS):
        failures.append("wheel: missing the compiled core neuroclamp/_core (.so/.pyd)")

    top_level = {path.parts[0] for path in paths}
    for name in FORBIDDEN_TOP_LEVEL:
        if name in top_level:
            failures.append(f"wheel: forbidden top-level entry {name}")
    if any("__pycache__" in path.parts for path in paths):
        failures.append("wheel: contains __pycache__")

    for requirement in metadata.get_all("Requires-Dist") or []:
        name = _requirement_name(requirement)
        marker = requirement.partition(";")[2].replace("'", '"').replace(" ", "")
        for extra, only in EXTRA_ONLY_REQUIREMENTS.items():
            if name in only and marker != f'extra=="{extra}"':
                failures.append(f"wheel: {name} is required outside the {extra} extra")
    provided = metadata.get_all("Provides-Extra") or []
    for extra in EXTRA_ONLY_REQUIREMENTS:
        if extra not in provided:
            failures.append(f"wheel: missing the {extra} extra")
    return failures


def check_sdist(sdist: Path) -> list[str]:
    """Check that the sdist carries the sources and leaves out development files.

    Args:
        sdist: Path to the built ``.tar.gz`` file.

    Returns:
        A list of failure messages; empty when the sdist is valid.
    """
    failures: list[str] = []
    with tarfile.open(sdist) as archive:
        members = [Path(name) for name in archive.getnames()]
    # Entries are prefixed with "<name>-<version>/".
    relative = [Path(*m.parts[1:]) for m in members if len(m.parts) > 1]
    top_level = {path.parts[0] for path in relative}
    for name in FORBIDDEN_TOP_LEVEL:
        if name in top_level:
            failures.append(f"sdist: forbidden top-level entry {name}")
    if not any(
        path.match("neuroclamp_ui/help_content/screenshots/*.png") for path in relative
    ):
        failures.append("sdist: missing the help-page screenshots")
    for package in ("neuroclamp_agent", "neuroclamp_cli"):
        if Path(package, "__init__.py") not in relative:
            failures.append(f"sdist: missing the {package} package")
    for required in SDIST_RUST_SOURCES:
        if Path(required) not in relative:
            failures.append(f"sdist: missing the Rust source {required}")
    return failures


def main(argv: list[str] | None = None) -> int:
    """Run all distribution checks and report failures.

    Args:
        argv: Command-line arguments; defaults to ``sys.argv[1:]``.

    Returns:
        Process exit code: 0 when every check passes, 1 otherwise.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "dist_dir",
        type=Path,
        help="directory holding the sdist and one or more platform wheels",
    )
    args = parser.parse_args(argv)

    wheels = sorted(args.dist_dir.glob("*.whl"))
    if not wheels:
        raise SystemExit(f"expected at least one wheel in {args.dist_dir}")
    sdist = _single(args.dist_dir, "*.tar.gz")
    failures = check_sdist(sdist)
    for wheel in wheels:
        failures += [f"{wheel.name}: {failure}" for failure in check_wheel(wheel)]
    for failure in failures:
        print(f"FAIL {failure}", file=sys.stderr)
    if failures:
        return 1
    for wheel in wheels:
        print(f"OK {wheel.name}")
    print(f"OK {sdist.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
