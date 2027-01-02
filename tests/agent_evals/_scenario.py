"""Presets and targets changed for one question, and the MCP server that offers them.

A question on tuning needs a preset whose right parameters the agent cannot look up,
or targets that no paper reports. A :class:`Scenario` describes such a change. The
agent sees it as the preset itself, because its MCP server runs in a process where the
change is already made::

    python -m tests.agent_evals._scenario '<JSON of the scenario>'

Scoring measures the same scenario without changing the presets of its own process.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field, replace
from typing import cast

from neuroclamp import NEURON_PRESETS, Neuron
from neuroclamp_agent._battery import measure
from neuroclamp_agent._overrides import apply_overrides
from neuroclamp_agent._targets import Target, TargetSet, target_sets
from neuroclamp_agent.results import Citation, ToolError

#: Cell count given to targets that replace the published ones. It is only reported.
_CELL_COUNT = 10


@dataclass(frozen=True)
class Scenario:
    """A neuron preset changed for one question.

    Attributes:
        preset: Key in ``NEURON_PRESETS``. It must have published targets, whose
            measurement conditions apply.
        conductance_factors: Factor on the preset's own value of each changed
            conductance, keyed as in the tools' ``parameter_overrides``.
        targets: Mean and standard deviation of each metric to reach, in the
            metric's unit. They replace all published targets; if empty, those
            apply.
    """

    preset: str
    conductance_factors: Mapping[str, float] = field(default_factory=dict)
    targets: Mapping[str, tuple[float, float]] = field(default_factory=dict)

    def to_json(self) -> str:
        """Return the scenario as JSON, for the server's command line."""
        return json.dumps(asdict(self))

    @classmethod
    def from_json(cls, text: str) -> Scenario:
        """Read a scenario written by :meth:`to_json`.

        Args:
            text: The JSON.

        Returns:
            The scenario.
        """
        data = json.loads(text)
        data["targets"] = {k: (mean, sd) for k, (mean, sd) in data["targets"].items()}
        return cls(**data)

    def neuron(self) -> Neuron:
        """Build the changed neuron.

        Returns:
            The neuron the agent starts from.

        Raises:
            ValueError: If a conductance is unknown or out of range.
        """
        neuron = NEURON_PRESETS[self.preset]()
        own = {f"g_{channel.name}": channel.g_max for channel in neuron.channels}
        if unknown := self.conductance_factors.keys() - own.keys():
            raise ValueError(f"{self.preset} has no conductance {sorted(unknown)}")
        changed = apply_overrides(
            neuron,
            {k: own[k] * factor for k, factor in self.conductance_factors.items()},
        )
        if isinstance(changed, ToolError):
            raise ValueError(changed.message)
        return changed

    def target_set(self) -> TargetSet:
        """Return the targets the agent has to reach.

        Returns:
            The preset's published targets, or those of the scenario under the same
            measurement conditions. Known deviations are left out, because their
            reasons describe the unchanged preset.
        """
        published = target_sets()[self.preset]
        if not self.targets:
            judged = tuple(replace(t, known_deviation=None) for t in published.targets)
            return replace(published, targets=judged)
        # The paper must not be cited for values it does not report.
        source = Citation(
            citation="Target ranges set for this task",
            doi="",
            preparation="None: these are not published recordings",
            temperature=published.source.temperature,
        )
        targets = tuple(
            Target(metric, mean, sd, _CELL_COUNT)
            for metric, (mean, sd) in self.targets.items()
        )
        return replace(published, source=source, targets=targets)

    def reached_by(self, conductances: Mapping[str, float]) -> bool:
        """Measure whether conductances bring every judged metric into its range.

        Args:
            conductances: New values in mS/cm², keyed as in the tools'
                ``parameter_overrides``. The others keep the scenario's values.

        Returns:
            Whether they do. Parameters that are not conductances, unknown names and
            values the tools would refuse do not count as a solution.
        """
        neuron = self.neuron()
        if not conductances.keys() <= {f"g_{c.name}" for c in neuron.channels}:
            return False
        proposed = apply_overrides(neuron, conductances)
        if isinstance(proposed, ToolError):
            return False
        target_set = self.target_set()
        judged = [t for t in target_set.targets if not t.informational]
        measured = measure(
            proposed, target_set.conditions, [t.metric for t in judged]
        ).measurements
        return all(
            (value := measured[t.metric].value) is not None and t.low <= value <= t.high
            for t in judged
        )

    def install(self) -> None:
        """Make the change in this process, for every agent tool."""
        neuron, targets = self.neuron(), self.target_set()

        def preset() -> Neuron:
            """Return the changed neuron."""
            return neuron

        # The tools show the first line of the preset's docstring.
        preset.__doc__ = NEURON_PRESETS[self.preset].__doc__
        NEURON_PRESETS[self.preset] = preset
        # Every caller of target_sets() gets this same cached dictionary.
        cast("dict[str, TargetSet]", target_sets())[self.preset] = targets


def main() -> None:
    """Serve the agent tools with the scenario given on the command line."""
    # Only the server needs the package of the agent extra.
    from neuroclamp_agent.mcp_server import create_server

    Scenario.from_json(sys.argv[1]).install()
    create_server().run()


if __name__ == "__main__":
    main()
