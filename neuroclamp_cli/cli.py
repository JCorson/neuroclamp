"""The ``neuroclamp`` command-line interface.

``neuroclamp ui`` starts the web UI from any directory, ``neuroclamp mcp`` serves
the agent tools over the Model Context Protocol, and ``neuroclamp audit`` compares
the neuron presets with published recordings. Each front end is a subcommand.

This module uses only the standard library at import time and loads a front end
only when its subcommand runs, so ``neuroclamp --help`` works, and the "install
the extra" messages print cleanly, when only the core library is installed.

Progress and errors are reported through :mod:`logging` on the loggers of this
package and of ``neuroclamp_ui``, which :func:`main` sends to stderr: plain messages at
INFO, ``Warning:`` and ``Error:`` prefixes above it, and DEBUG detail with
``--verbose``.
"""

import argparse
import importlib.metadata
import importlib.util
import io
import json
import logging
import os
import signal
import sys
from collections.abc import Sequence
from pathlib import Path

#: Printed when ``neuroclamp ui`` runs without the ``ui`` extra installed.
UI_EXTRA_MESSAGE = 'The web UI requires the ui extra: pip install "neuroclamp[ui]"'

#: Printed when ``neuroclamp mcp`` runs without the ``agent`` extra installed.
AGENT_EXTRA_MESSAGE = (
    'The MCP server requires the agent extra: pip install "neuroclamp[agent]"'
)

#: Environment variable that overrides the default working directory.
WORKDIR_ENV_VAR = "NEUROCLAMP_WORKDIR"

#: Modules the ``ui`` extra provides.
_UI_MODULES: tuple[str, ...] = ("reflex", "plotly", "platformdirs")

#: Packages whose log messages are shown on the console.
_CONSOLE_LOGGERS: tuple[str, ...] = ("neuroclamp_cli", "neuroclamp_ui")

logger = logging.getLogger(__name__)


class _ConsoleFormatter(logging.Formatter):
    """Format log records as console messages.

    INFO and DEBUG records print as the bare message; warnings and errors are
    prefixed with their level, as in ``Error: Port 3000 is already in use``.
    """

    def format(self, record: logging.LogRecord) -> str:
        """Format one record.

        Args:
            record: The log record.

        Returns:
            The message, prefixed with ``Warning:`` or ``Error:`` at those
            levels.
        """
        message = super().format(record)
        if record.levelno >= logging.ERROR:
            return f"Error: {message}"
        if record.levelno >= logging.WARNING:
            return f"Warning: {message}"
        return message


class _ConsoleHandler(logging.StreamHandler):
    """Stream handler that :func:`configure_logging` installs and replaces."""


def configure_logging(verbose: bool = False) -> None:
    """Send the command's and the web UI's log messages to stderr.

    Calling it again replaces the previous console handler, so running
    :func:`main` more than once in a process does not duplicate output.

    Args:
        verbose: Include DEBUG messages.
    """
    console = _ConsoleHandler(sys.stderr)
    console.setFormatter(_ConsoleFormatter("%(message)s"))
    for name in _CONSOLE_LOGGERS:
        package_logger = logging.getLogger(name)
        for handler in list(package_logger.handlers):
            if isinstance(handler, _ConsoleHandler):
                package_logger.removeHandler(handler)
        package_logger.addHandler(console)
        package_logger.setLevel(logging.DEBUG if verbose else logging.INFO)


def _package_version() -> str:
    """Return the installed ``neuroclamp`` version.

    Returns:
        The distribution version, or ``"0+unknown"`` if the package metadata
        is unavailable (for example, when running from an uninstalled
        checkout).
    """
    try:
        return importlib.metadata.version("neuroclamp")
    except importlib.metadata.PackageNotFoundError:
        return "0+unknown"


def _ui_extra_installed() -> bool:
    """Report whether the ``ui`` extra's modules are importable.

    The modules are located without being imported, which keeps the check
    fast.

    Returns:
        ``True`` if every module the web UI needs is installed.
    """
    return all(importlib.util.find_spec(name) is not None for name in _UI_MODULES)


def _port(value: str) -> int:
    """Parse a TCP port number for argparse.

    Args:
        value: The command-line value.

    Returns:
        The port number.

    Raises:
        argparse.ArgumentTypeError: If the value is not an integer from 1 to
            65535.
    """
    message = f"{value!r} is not a port number (1-65535)"
    try:
        port = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError(message) from None
    if not 1 <= port <= 65535:
        raise argparse.ArgumentTypeError(message)
    return port


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser for the ``neuroclamp`` command.

    Returns:
        The configured parser, with one subcommand per front end.
    """
    parser = argparse.ArgumentParser(
        prog="neuroclamp",
        description="Patch clamp experiment simulator.",
    )
    parser.add_argument(
        "--version", action="version", version=f"%(prog)s {_package_version()}"
    )
    subparsers = parser.add_subparsers(dest="command", metavar="COMMAND")

    ui = subparsers.add_parser(
        "ui",
        help="start the web UI",
        description=(
            "Start the neuroclamp web UI. The first launch builds the web "
            "frontend, which takes a few minutes and needs internet access."
        ),
    )
    ui.add_argument(
        "--port", type=_port, default=3000, help="port to serve on (default: 3000)"
    )
    ui.add_argument(
        "--host",
        default="127.0.0.1",
        help="interface to bind to (default: 127.0.0.1, this computer only)",
    )
    ui.add_argument(
        "--no-browser",
        action="store_true",
        help="do not open a browser once the server is ready",
    )
    ui.add_argument(
        "--workdir",
        type=Path,
        default=None,
        help=(
            "directory for the generated config and frontend build (default: "
            f"${WORKDIR_ENV_VAR}, else a per-user cache directory)"
        ),
    )
    ui.add_argument(
        "--reset",
        action="store_true",
        help="delete the working directory first and rebuild the frontend",
    )
    ui.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="show detailed progress, including the command that runs the server",
    )

    subparsers.add_parser(
        "mcp",
        help="start the MCP server for AI agents",
        description=(
            "Serve the neuroclamp agent tools over the Model Context Protocol, "
            "on standard input and output. An MCP client such as Claude Code "
            "starts this command itself."
        ),
    )

    audit = subparsers.add_parser(
        "audit",
        help="compare the neuron presets with published recordings",
        description=(
            "Measure the neuron presets and compare them with published recordings "
            "of the same cell types. Prints a Markdown report. The exit code is 0 "
            "if every checked preset passes, 1 if a value fails or cannot be "
            "measured, and 2 for a mistake in the command. Known deviations pass."
        ),
    )
    audit.add_argument(
        "presets",
        nargs="*",
        metavar="PRESET",
        help="neuron preset to check, in quotes (default: all)",
    )
    audit.add_argument(
        "--json", action="store_true", help="print the report as JSON instead"
    )
    audit.add_argument(
        "--issues",
        type=Path,
        metavar="DIR",
        help=(
            "write a draft issue for each preset that fails to this directory, "
            "replacing its earlier draft; drafts of presets that now pass are "
            "left there, and nothing is filed"
        ),
    )
    return parser


def _run_ui(args: argparse.Namespace) -> int:
    """Run the ``ui`` subcommand.

    Args:
        args: Parsed ``ui`` arguments.

    Returns:
        The process exit code.
    """
    if not _ui_extra_installed():
        logger.error(UI_EXTRA_MESSAGE)
        return 1

    from neuroclamp_ui import launcher

    workdir = args.workdir
    if workdir is None and os.environ.get(WORKDIR_ENV_VAR):
        workdir = Path(os.environ[WORKDIR_ENV_VAR])
    if workdir is None:
        workdir = launcher.default_workdir(_package_version())

    try:
        return launcher.run_ui(
            workdir=workdir.expanduser().resolve(),
            host=args.host,
            port=args.port,
            open_browser=not args.no_browser,
            reset=args.reset,
        )
    except launcher.LauncherError as exc:
        logger.error("%s", exc)
        return 1
    except KeyboardInterrupt:
        # Ctrl+C while preparing the working directory, before the server
        # starts; once it runs, the launcher handles Ctrl+C itself.
        return 130


def _run_mcp() -> int:
    """Run the ``mcp`` subcommand until the client disconnects.

    Returns:
        The process exit code.
    """
    # The server reads stdin in a thread that Python cannot interrupt, so a
    # KeyboardInterrupt would wait for the next line of input. The default
    # action ends the process at once; the server has nothing to clean up.
    signal.signal(signal.SIGINT, signal.SIG_DFL)

    try:
        from neuroclamp_agent.mcp_server import create_server
    except ModuleNotFoundError as exc:
        # An mcp release that does not match the extra lacks the submodules.
        if (exc.name or "").split(".")[0] != "mcp":
            raise
        logger.error(AGENT_EXTRA_MESSAGE)
        return 1

    create_server().run()
    return 0


def _run_audit(args: argparse.Namespace) -> int:
    """Run the ``audit`` subcommand.

    Args:
        args: Parsed ``audit`` arguments.

    Returns:
        The process exit code: 0 if every preset passes, 1 if one does not, and
        2 if a preset is unknown or the drafts cannot be written.
    """
    from neuroclamp_agent import to_jsonable
    from neuroclamp_agent.audit import (
        UnknownPresetError,
        audit_presets,
        draft_issue,
        draft_name,
        format_audit,
    )

    # Redirected output uses the locale's encoding on Windows, which can lack Ω.
    if isinstance(sys.stdout, io.TextIOWrapper):
        sys.stdout.reconfigure(encoding="utf-8")

    try:
        audit = audit_presets(args.presets or None)
    except UnknownPresetError as exc:
        logger.error("%s", exc)
        return 2
    if args.json:
        print(json.dumps(to_jsonable(audit), ensure_ascii=False, indent=2))
    else:
        print(format_audit(audit))

    if args.issues is not None:
        try:
            args.issues.mkdir(parents=True, exist_ok=True)
            for report in audit.reports:
                draft = draft_issue(report)
                if draft is not None:
                    path = args.issues / draft_name(report)
                    path.write_text(draft, encoding="utf-8")
                    logger.info("Wrote a draft issue to %s", path)
        except OSError as exc:
            logger.error("Cannot write the draft issues: %s", exc)
            return 2
    return 0 if audit.passed else 1


def main(argv: Sequence[str] | None = None) -> int:
    """Run the ``neuroclamp`` command.

    Args:
        argv: Command-line arguments; defaults to ``sys.argv[1:]``.

    Returns:
        The process exit code.
    """
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "ui":
        configure_logging(verbose=args.verbose)
        return _run_ui(args)
    if args.command == "mcp":
        configure_logging()
        return _run_mcp()
    if args.command == "audit":
        configure_logging()
        return _run_audit(args)
    parser.print_help(sys.stderr)
    return 2
