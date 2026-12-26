"""Options and report output of the agent evals."""

from __future__ import annotations

import argparse
from pathlib import Path

import pytest

_DIRECTORY = Path(__file__).resolve().parent

#: Name of the test property that carries the Markdown report from an xdist
#: worker to the terminal.
REPORT_PROPERTY = "agent_eval_report"


def _positive_int(text: str) -> int:
    """Read an option that must be at least 1.

    Args:
        text: The option's value.

    Returns:
        The number.

    Raises:
        argparse.ArgumentTypeError: If it is less than 1.
    """
    number = int(text)
    if number < 1:
        raise argparse.ArgumentTypeError(f"{text} is not at least 1")
    return number


def _fraction(text: str) -> float:
    """Read an option that must be from 0 to 1.

    Args:
        text: The option's value.

    Returns:
        The number.

    Raises:
        argparse.ArgumentTypeError: If it is not from 0 to 1.
    """
    number = float(text)
    if not 0 <= number <= 1:
        raise argparse.ArgumentTypeError(f"{text} is not from 0 to 1")
    return number


def pytest_addoption(parser: pytest.Parser) -> None:
    """Add the options of the evals.

    pytest reads them only when it is started for this directory, which is also
    the only case in which the evals run.

    Args:
        parser: The option parser.
    """
    group = parser.getgroup("agent evals")
    group.addoption(
        "--eval-model",
        default="claude-sonnet-5-6",
        help="full ID of the model to test (default: %(default)s)",
    )
    group.addoption(
        "--eval-target",
        default="claude-code",
        help="agent to test (default: %(default)s)",
    )
    group.addoption(
        "--eval-questions",
        default="",
        help="comma-separated question IDs (default: all)",
    )
    group.addoption(
        "--eval-repeats",
        type=_positive_int,
        default=1,
        help="times to ask each question (default: %(default)s)",
    )
    group.addoption(
        "--eval-jobs",
        type=_positive_int,
        default=4,
        help="questions to ask at the same time (default: %(default)s)",
    )
    group.addoption(
        "--eval-min-accuracy",
        type=_fraction,
        default=None,
        help="fail below this accuracy, from 0 to 1 (default: no limit)",
    )
    group.addoption(
        "--eval-output",
        type=Path,
        default=_DIRECTORY / "results",
        help="directory for the JSON report (default: tests/agent_evals/results)",
    )


def _is_eval_path(argument: str, invocation_dir: Path) -> bool:
    """Return whether a command-line argument names this directory.

    Args:
        argument: A path or node ID.
        invocation_dir: The directory it is relative to.

    Returns:
        Whether it is this directory or something in it.
    """
    path = (invocation_dir / argument.split("::")[0]).resolve()
    return path.is_relative_to(_DIRECTORY)


def _evals_are_named(config: pytest.Config) -> bool:
    """Return whether pytest was started for this directory.

    Args:
        config: The pytest configuration.

    Returns:
        Whether an argument names this directory or something in it. Without
        arguments in this directory, pytest uses the directory itself.
    """
    directory = config.invocation_params.dir
    return any(_is_eval_path(argument, directory) for argument in config.args)


@pytest.hookimpl(optionalhook=True)
def pytest_xdist_auto_num_workers(config: pytest.Config) -> int | None:
    """Start one worker when only the evals run, since they are one test.

    Args:
        config: The pytest configuration.

    Returns:
        1, or ``None`` for the default when other tests run too.
    """
    directory = config.invocation_params.dir
    alone = all(_is_eval_path(argument, directory) for argument in config.args)
    return 1 if alone else None


@pytest.fixture
def named_on_command_line(pytestconfig: pytest.Config) -> bool:
    """Whether the evals were asked for by path, not collected with ``tests``."""
    return _evals_are_named(pytestconfig)


def pytest_terminal_summary(terminalreporter: pytest.TerminalReporter) -> None:
    """Print the eval report, or why there is none.

    xdist would otherwise swallow the report, and pytest does not show the
    reason for a skipped test by default.

    Args:
        terminalreporter: The terminal reporter.
    """
    for outcome in ("passed", "failed"):
        for report in terminalreporter.getreports(outcome):
            for name, value in report.user_properties:
                if name == REPORT_PROPERTY:
                    terminalreporter.section("agent evals")
                    terminalreporter.write_line(str(value))
    if _evals_are_named(terminalreporter.config):
        for report in terminalreporter.getreports("skipped"):
            if "test_agent_evals" in report.nodeid:
                reason = report.longrepr[-1]
                terminalreporter.section("agent evals did not run")
                terminalreporter.write_line(str(reason))
