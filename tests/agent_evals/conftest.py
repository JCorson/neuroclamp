"""Options and report output of the agent evals."""

from __future__ import annotations

from pathlib import Path

import pytest

_DIRECTORY = Path(__file__).parent

#: Name of the test property that carries the Markdown report from an xdist
#: worker to the terminal.
REPORT_PROPERTY = "agent_eval_report"


def pytest_addoption(parser: pytest.Parser) -> None:
    """Add the options of the evals.

    pytest reads them only when this directory is named on the command line,
    which is also the only case in which the evals run.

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
        type=int,
        default=1,
        help="times to ask each question (default: %(default)s)",
    )
    group.addoption(
        "--eval-jobs",
        type=int,
        default=4,
        help="questions to ask at the same time (default: %(default)s)",
    )
    group.addoption(
        "--eval-min-accuracy",
        type=float,
        default=None,
        help="fail below this accuracy, from 0 to 1 (default: no limit)",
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
    directory = pytestconfig.invocation_params.dir
    return any(_is_eval_path(argument, directory) for argument in pytestconfig.args)


def pytest_terminal_summary(terminalreporter: pytest.TerminalReporter) -> None:
    """Print the eval report, which xdist would otherwise swallow.

    Args:
        terminalreporter: The terminal reporter.
    """
    for outcome in ("passed", "failed"):
        for report in terminalreporter.getreports(outcome):
            for name, value in report.user_properties:
                if name == REPORT_PROPERTY:
                    terminalreporter.section("agent evals")
                    terminalreporter.write_line(str(value))
