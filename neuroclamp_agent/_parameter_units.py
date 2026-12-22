"""Units of protocol builder values and neuron parameters, by parameter name.

The records that hold these values are dicts keyed by parameter name, so no
single unit describes the field that holds them.
"""

from collections.abc import Iterable

from neuroclamp import NEURON_PARAMETER_RANGES

# The agent package ships in the same distribution as the library, so it reads
# the library's private unit constants rather than redeclaring them.
from neuroclamp.analysis import _units as u
from neuroclamp.constants import CURRENT_CLAMP

_TIMES = frozenset(
    {
        "pre_stimulus_duration",
        "stimulus_duration",
        "post_stimulus_duration",
        "pulse_width",
        "pulse_interval",
    }
)
_FREQUENCIES = frozenset({"frequency", "start_frequency", "end_frequency"})
_LEVELS = frozenset(
    {
        "min_stimulus",
        "max_stimulus",
        "stimulus_step",
        "start_current",
        "end_current",
        "start_voltage",
        "end_voltage",
        "holding_voltage",
        "test_pulse_voltage",
        "pulse_amplitude",
        "dc_offset",
        "amplitude",
        "mean_current",
        "std_current",
    }
)


def stimulus_unit(clamp_mode: str) -> str:
    """Return the unit of a stimulus level.

    Args:
        clamp_mode: ``"Current Clamp"`` or ``"Voltage Clamp"``.

    Returns:
        The unit of injected current or of command voltage.
    """
    return (u.UA_PER_CM2 if clamp_mode == CURRENT_CLAMP else u.MV)["unit"]


def protocol_units(clamp_mode: str, names: Iterable[str]) -> dict[str, str]:
    """Return the unit of each protocol builder value.

    Args:
        clamp_mode: ``"Current Clamp"`` or ``"Voltage Clamp"``.
        names: Builder argument names.

    Returns:
        Unit symbols keyed by name, without names that are not builder values.
    """
    known = (
        dict.fromkeys(_TIMES, u.MS["unit"])
        | dict.fromkeys(_FREQUENCIES, u.HZ["unit"])
        | dict.fromkeys(_LEVELS, stimulus_unit(clamp_mode))
    )
    return {name: known[name] for name in names if name in known}


def override_units(names: Iterable[str]) -> dict[str, str]:
    """Return the unit of each neuron parameter a run overrides.

    Args:
        names: Parameter names: a scalar neuron parameter, or
            ``g_<channel name>`` for a maximal conductance.

    Returns:
        Unit symbols keyed by name.
    """
    return {
        name: NEURON_PARAMETER_RANGES[name][2]
        if name in NEURON_PARAMETER_RANGES
        else u.MS_PER_CM2["unit"]
        for name in names
    }
