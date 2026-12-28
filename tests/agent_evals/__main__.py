"""Run the agent evals and write a report.

This calls a language model with the account that ``claude`` is logged in to::

    uv run --frozen python -m tests.agent_evals
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from ._claude_code import ClaudeCodeTarget
from ._questions import QUESTIONS
from ._report import format_markdown, write_report
from ._runner import run_evals
from ._scoring import Verdict


def main() -> int:
    """Ask the questions, print the report and write it as JSON.

    Returns:
        The exit code: 1 if a question could not be asked or the accuracy is
        below ``--min-accuracy``, otherwise 0. Wrong answers alone do not fail
        the run, because a model's answers vary.
    """
    parser = argparse.ArgumentParser(
        prog="python -m tests.agent_evals",
        description="Put the eval questions to an agent and score its answers.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--model", default="claude-sonnet-5-6", help="full model ID")
    parser.add_argument(
        "--questions",
        nargs="+",
        metavar="ID",
        choices=[question.id for question in QUESTIONS],
        help="questions to ask instead of all of them",
    )
    parser.add_argument("--repeats", type=int, default=1, help="times to ask each")
    parser.add_argument("--jobs", type=int, default=4, help="questions asked at once")
    parser.add_argument(
        "--min-accuracy", type=float, default=0.0, help="fail below this, from 0 to 1"
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).parent / "results",
        help="directory for the JSON report",
    )
    options = parser.parse_args()

    target = ClaudeCodeTarget(model=options.model)
    if reason := target.unavailable_reason():
        parser.error(reason)
    questions = [q for q in QUESTIONS if q.id in (options.questions or [q.id])]
    report = run_evals(target, questions, options.repeats, options.jobs)
    path = write_report(report, options.output)
    print(f"{format_markdown(report)}\nWritten to {path}")

    for item in report.items:
        if item.verdict is Verdict.NOT_SCORED:
            print(f"Not asked: {item.question_id}: {item.reply.detail}")
    accuracy = report.overall.accuracy or 0.0
    return int(not report.complete or accuracy < options.min_accuracy)


if __name__ == "__main__":
    sys.exit(main())
