"""Published measurements that the neuron presets are compared with.

``targets/`` holds one TOML file per preset. A file takes all its values from one
paper, so that together they describe cells of a single preparation: ranges
merged from several papers can allow combinations that no recorded cell shows.
It gives the mean and the spread as printed, and the accepted range is worked
out here.
"""

import functools
import math
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from neuroclamp.presets import NEURON_PRESETS

from ._battery import METRIC_UNITS, Conditions
from .results import Citation, KnownDeviation

_TARGET_DIR = Path(__file__).parent / "targets"

#: Half-width of the accepted range in standard deviations between cells. About
#: 95% of the recorded cells lie inside it if they are normally distributed.
_RANGE_SDS = 2.0


@dataclass(frozen=True)
class Target:
    """One published measurement.

    Attributes:
        metric: Key in :data:`~neuroclamp_agent._battery.METRIC_UNITS`.
        mean: Published mean.
        sd: Standard deviation between cells.
        n: Number of cells.
        informational: Whether the value is reported without being judged,
            because it depends on the size of the cell.
        note: What to know when comparing, or ``None``.
        known_deviation: Why the preset is known to miss it, or ``None``.
    """

    metric: str
    mean: float
    sd: float
    n: int
    informational: bool = False
    note: str | None = None
    known_deviation: KnownDeviation | None = None

    @property
    def low(self) -> float:
        """Lower end of the accepted range."""
        return self.mean - _RANGE_SDS * self.sd

    @property
    def high(self) -> float:
        """Upper end of the accepted range."""
        return self.mean + _RANGE_SDS * self.sd


@dataclass(frozen=True)
class TargetSet:
    """The published measurements of one preset.

    Attributes:
        preset: Key in ``NEURON_PRESETS``.
        source: The paper the values come from.
        conditions: How the paper measured them.
        targets: One entry per metric.
    """

    preset: str
    source: Citation
    conditions: Conditions
    targets: tuple[Target, ...]


def _parse_target(entry: Mapping[str, Any]) -> Target:
    """Build a target from its table.

    Args:
        entry: A ``[[target]]`` table.

    Returns:
        The target.

    Raises:
        ValueError: If the metric, unit, spread or number of cells is wrong.
        TypeError: If a key is missing or unknown.
    """
    values = dict(entry)
    metric, unit = values.get("metric"), values.pop("unit", None)
    if metric not in METRIC_UNITS:
        raise ValueError(f"unknown metric {metric!r}; use {', '.join(METRIC_UNITS)}")
    if unit != METRIC_UNITS[metric]:
        raise ValueError(f"{metric} is in {METRIC_UNITS[metric]!r}, not {unit!r}")
    if ("sd" in values) == ("sem" in values):
        raise ValueError(f"{metric} needs either sd or sem")
    if values.get("n", 0) < 2:
        raise ValueError(f"{metric} needs the number of cells, at least 2")
    if "sem" in values:
        values["sd"] = values.pop("sem") * math.sqrt(values["n"])
    if not (math.isfinite(values.get("mean", 0.0)) and 0 < values["sd"] < math.inf):
        raise ValueError(f"{metric} needs a finite mean and a positive spread")
    if "known_deviation" in values:
        values["known_deviation"] = KnownDeviation(**values["known_deviation"])
    target = Target(**values)
    known = target.known_deviation
    if known is not None and target.low <= known.limit <= target.high:
        raise ValueError(f"{metric}: the known deviation's limit is within the range")
    return target


def parse_target_set(data: Mapping[str, Any]) -> TargetSet:
    """Build a target set from the contents of a target file.

    Args:
        data: The parsed TOML.

    Returns:
        The target set.

    Raises:
        ValueError: If the preset or a metric is unknown, a metric is repeated,
            the citation has no DOI, or a target is not valid.
        TypeError: If a key is missing or unknown.
    """
    if data.get("preset") not in NEURON_PRESETS:
        raise ValueError(f"unknown preset {data.get('preset')!r}")
    source = Citation(**data.get("source", {}))
    if not source.doi.startswith("10."):
        raise ValueError(f"the source needs a DOI, got {source.doi!r}")
    conditions = Conditions(**data.get("conditions", {}))
    targets = tuple(_parse_target(entry) for entry in data.get("target", ()))
    metrics = [target.metric for target in targets]
    if not metrics or len(set(metrics)) < len(metrics):
        raise ValueError("a target file needs at least one target and no repeats")
    return TargetSet(data["preset"], source, conditions, targets)


@functools.cache
def target_sets() -> Mapping[str, TargetSet]:
    """Read every target file.

    Returns:
        The target sets, keyed by preset name.

    Raises:
        ValueError: If a file is not valid, or two are for the same preset.
    """
    sets: dict[str, TargetSet] = {}
    for path in sorted(_TARGET_DIR.glob("*.toml")):
        try:
            parsed = parse_target_set(tomllib.loads(path.read_text(encoding="utf-8")))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{path.name}: {exc}") from exc
        if parsed.preset in sets:
            raise ValueError(f"{path.name}: {parsed.preset} already has targets")
        sets[parsed.preset] = parsed
    return sets
