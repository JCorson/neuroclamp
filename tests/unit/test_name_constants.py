"""Tests that presets and clamp modes are referred to by their constants.

``neuroclamp/constants.py`` names every neuron preset, protocol preset and clamp
mode.  These tests scan the project's sources for code that repeats one of the
strings, or that gives its constant a second name.
"""

import ast
from collections import Counter
from pathlib import Path

import pytest

from neuroclamp import NEURON_PRESETS, PROTOCOL_PRESETS, constants
from neuroclamp.constants import CURRENT_CLAMP, STN, VOLTAGE_CLAMP

_ROOT = Path(__file__).resolve().parents[2]
_SCANNED = (
    "neuroclamp",
    "neuroclamp_agent",
    "neuroclamp_cli",
    "neuroclamp_ui",
    "tests",
    "tools",
)
_DEFINITIONS = "neuroclamp/constants.py"

# These drive a running app from outside and look for the labels a user sees.
_EXEMPT = ("tools/capture_screenshots.py", "tools/smoke_test.py")

# These name the role a preset plays, which another preset could take over.
_ROLES = {"DEFAULT_NEURON_PRESET", "DEFAULT_PROTOCOL_PRESET"}

_NAMES = {*NEURON_PRESETS, *PROTOCOL_PRESETS, CURRENT_CLAMP, VOLTAGE_CLAMP}
_CONSTANTS = {
    value: name
    for name, value in vars(constants).items()
    if isinstance(value, str) and value in _NAMES
}


def _constant_named_by(node: ast.expr | None) -> str | None:
    """Return the preset or clamp-mode constant that an expression refers to.

    Args:
        node: Expression to look at, such as ``STN`` or ``constants.STN``.

    Returns:
        The constant's name, or None if the expression is anything else.
    """
    if isinstance(node, ast.Name):
        name = node.id
    elif isinstance(node, ast.Attribute):
        name = node.attr
    else:
        return None
    return name if name in _CONSTANTS.values() else None


def _own_nodes(
    scope: ast.Module | ast.FunctionDef | ast.AsyncFunctionDef,
) -> list[ast.AST]:
    """Collect the nodes of a scope, without those of the scopes inside it.

    Args:
        scope: Module or function to walk.

    Returns:
        The scope's nodes, including those nested in blocks such as ``if``.
    """
    nodes: list[ast.AST] = []
    pending: list[ast.AST] = [scope.args] if not isinstance(scope, ast.Module) else []
    pending += scope.body
    while pending:
        node = pending.pop()
        nodes.append(node)
        if not isinstance(
            node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef | ast.Lambda
        ):
            pending += ast.iter_child_nodes(node)
    return nodes


def _aliases(tree: ast.Module) -> list[tuple[int, str]]:
    """Find the variables that are only a second name for a constant.

    A variable that its scope also sets elsewhere holds a value that changes, so
    it is not an alias.  Neither is a class field, which gives the constant a
    role.

    Args:
        tree: Syntax tree of the module.

    Returns:
        The line and message of each alias.
    """
    found = []
    functions = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef)
    ]
    for scope in (tree, *functions):
        nodes = _own_nodes(scope)
        times_set = Counter(
            node.id
            for node in nodes
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store)
        )
        times_set.update(node.arg for node in nodes if isinstance(node, ast.arg))
        for node in nodes:
            if isinstance(node, ast.Assign):
                targets = node.targets
            elif isinstance(node, ast.AnnAssign):
                targets = [node.target]
            else:
                continue
            for target in targets:
                pairs = [(target, node.value)]
                if isinstance(target, ast.Tuple) and isinstance(node.value, ast.Tuple):
                    pairs = list(zip(target.elts, node.value.elts, strict=False))
                for variable, value in pairs:
                    constant = _constant_named_by(value)
                    if (
                        constant
                        and isinstance(variable, ast.Name)
                        and variable.id not in _ROLES
                        and times_set[variable.id] == 1
                    ):
                        message = f"{variable.id} is an alias; use {constant}"
                        found.append((node.lineno, message))
    return found


def _violations(source: str) -> list[str]:
    """Find the repeated names and the aliases in a module.

    A string counts only if it is exactly a name, and not if it is a statement
    of its own, as docstrings are.

    Args:
        source: Source code of the module.

    Returns:
        One ``line: message`` entry per violation, in line order.
    """
    tree = ast.parse(source)
    found = _aliases(tree)
    documentation = {
        id(node.value) for node in ast.walk(tree) if isinstance(node, ast.Expr)
    }
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            found.extend(
                (node.lineno, f"{alias.asname} is an alias; use {alias.name}")
                for alias in node.names
                if alias.name in _CONSTANTS.values()
                and alias.asname not in (None, alias.name)
            )
        elif (
            isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and node.value in _CONSTANTS
            and id(node) not in documentation
        ):
            found.append((node.lineno, f"use {_CONSTANTS[node.value]}"))
    return [f"{line}: {message}" for line, message in sorted(found)]


def test_every_name_has_a_constant() -> None:
    """Each preset and clamp mode is defined in ``constants.py``."""
    assert set(_CONSTANTS) == _NAMES


def test_names_are_not_repeated() -> None:
    """No source file repeats a name or defines an alias for its constant."""
    skipped = {_DEFINITIONS, *_EXEMPT}
    offenders = []
    for directory in _SCANNED:
        paths = sorted((_ROOT / directory).rglob("*.py"))
        assert paths, f"nothing to scan in {directory}"
        for path in paths:
            relative = path.relative_to(_ROOT).as_posix()
            if relative not in skipped:
                offenders += [
                    f"{relative}:{violation}"
                    for violation in _violations(path.read_text(encoding="utf-8"))
                ]
    assert not offenders, "import these from neuroclamp.constants:\n" + "\n".join(
        offenders
    )


@pytest.mark.parametrize("path", _EXEMPT)
def test_exempt_files_need_their_exemption(path: str) -> None:
    """Each exempt file still repeats a name.

    Args:
        path: Path of the exempt file, relative to the repository root.
    """
    assert _violations((_ROOT / path).read_text(encoding="utf-8"))


@pytest.mark.parametrize(
    "source",
    [
        f"run({STN!r})",
        f"def run(name={STN!r}): ...",
        f"rates = {{{STN!r}: 1.0}}",
        f"same = name == {STN!r}",
        f"match name:\n    case {STN!r}: ...",
        f"_NEURON = {STN!r}",
        "_NEURON = STN",
        "_NEURON: str = constants.STN",
        "_NEURON, count = STN, 1",
        "if True:\n    _NEURON = STN",
        "def run():\n    neuron = STN",
        "from neuroclamp.constants import STN as _NEURON",
    ],
)
def test_repeats_and_aliases_are_found(source: str) -> None:
    """A repeated string or an alias is reported with the constant to use.

    Args:
        source: Module with one violation.
    """
    (violation,) = _violations(source)
    assert violation.endswith("use STN")


@pytest.mark.parametrize(
    "source",
    [
        "run(STN)",
        "from neuroclamp.constants import STN",
        "NEURONS = [STN]",
        "DEFAULT_NEURON_PRESET = STN",
        "class State:\n    neuron: str = STN",
        "def run(neuron=None):\n    if neuron is None:\n        neuron = STN",
        "def run():\n    neuron = STN\n    neuron = other",
        "def run(state):\n    state.neuron = STN",
        f"def run():\n    {STN!r}",
        f"x = 1  # {STN}",
        f"message = {f'{STN} fires spontaneously'!r}",
    ],
)
def test_other_uses_are_allowed(source: str) -> None:
    """Using a constant, or mentioning a name in prose, is not reported.

    Args:
        source: Module without violations.
    """
    assert _violations(source) == []
