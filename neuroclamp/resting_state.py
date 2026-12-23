"""Where a current-clamp run starts: the cell's resting potential.

The resting potential is not a parameter of the cell. It is the voltage at
which the total membrane current is zero, fixed by the reversal potentials and
the conductances. A run started there, computed from the neuron as configured,
is flat from its first sample when there is no stimulus, even after a change to
a concentration or a conductance. When the currents cancel at more than one
voltage, the stable one nearest the preset's voltage is used.

A pacemaking cell (Purkinje, SNc dopaminergic, subthalamic, thalamic
reticular) also has a zero-current point, but it is unstable: the cell fires
away from it. Started there, with its Na⁺ channels inactivated at the
depolarized voltage, such a cell can go into depolarization block and no
longer fire. These cells start from their preset's ``v_rest`` instead, as does
any neuron for which no zero-current point is found.

A steady hyperpolarizing current can give a pacemaking cell a stable resting
state. A run whose protocol holds the cell with such a current starts from that
state, so it is settled from its first sample.
"""

import dataclasses
import functools
import logging
import math
from dataclasses import dataclass

import numpy as np

from .equilibrium import find_resting_equilibrium
from .neuron import Neuron

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class StartingPoint:
    """The state a current-clamp run starts from, and how it was chosen.

    Attributes:
        v: Starting membrane voltage in mV.
        ca_i: Starting intracellular Ca²⁺ in mM for a neuron with Ca²⁺
            dynamics, or ``None`` to keep the neuron's own ``ca_init``.
        zero_current_v: The zero-current potential in mV, or ``None`` when
            none was found in the search range. With a holding current, the
            voltage at which the ionic current balances it.
        stable: Whether that voltage is a stable resting
            potential, so that the run starts from it.
    """

    v: float
    ca_i: float | None
    zero_current_v: float | None
    stable: bool


@functools.lru_cache(maxsize=64)
def find_starting_point(neuron: Neuron, holding_current: float = 0.0) -> StartingPoint:
    """Find where a current-clamp run of *neuron* starts.

    Lists the zero-current equilibria of the coupled (V, Ca²⁺) system over
    -100 to -20 mV and picks one with
    :func:`neuroclamp.find_resting_equilibrium`: the stable one nearest
    ``neuron.v_rest``, or, when none is stable, the unstable one nearest it.
    A cell with several zero-current points therefore starts at its resting
    potential, wherever the others lie. When the chosen point is stable, the
    run starts there; when there is none, or it is unstable, the run starts
    from ``neuron.v_rest``, with a DEBUG log record saying why. It is DEBUG
    because the fallback is expected (every pacemaker takes it) and because
    an interactive caller may evaluate this on every parameter change.

    The result is cached per neuron and holding current: :class:`~neuroclamp.Neuron` is
    frozen and compares by value, so a change to any parameter is a new key, and a
    caller that rebuilds an identical neuron pays only for a lookup. The cache also
    makes the log record appear once per neuron.

    Args:
        neuron: The configured neuron.
        holding_current: Steady current in µA/cm² that the run injects, such as
            :attr:`CurrentStepProtocol.holding_current
            <neuroclamp.CurrentStepProtocol>`. The starting point is then the
            resting state under that current.

    Returns:
        The starting point for a run of *neuron*.
    """
    fallback = f"current-clamp runs start from the preset voltage {neuron.v_rest:g} mV"
    try:
        eq = find_resting_equilibrium(neuron, holding_current=holding_current)
    except ValueError:
        logger.debug("No zero-current potential in -100 to -20 mV; %s.", fallback)
        return StartingPoint(neuron.v_rest, None, None, False)
    except (RuntimeError, np.linalg.LinAlgError) as exc:
        logger.debug("The zero-current search failed (%s); %s.", exc, fallback)
        return StartingPoint(neuron.v_rest, None, None, False)

    if not (math.isfinite(eq.v) and math.isfinite(eq.ca_i)):
        logger.debug("The zero-current potential is not finite; %s.", fallback)
        return StartingPoint(neuron.v_rest, None, None, False)

    if not eq.stable:
        logger.debug(
            "The zero-current potential %.2f mV is unstable, so the cell fires "
            "spontaneously; %s.",
            eq.v,
            fallback,
        )
        return StartingPoint(neuron.v_rest, None, eq.v, False)

    ca_i = eq.ca_i if neuron.calcium_dynamics is not None else None
    return StartingPoint(eq.v, ca_i, eq.v, True)


def start_at_rest(neuron: Neuron, holding_current: float = 0.0) -> Neuron:
    """Return *neuron* set to start a current-clamp run at its resting state.

    Replaces ``v_rest`` (and, with Ca²⁺ dynamics, ``ca_init``) with the
    starting point from :func:`find_starting_point`. Voltage-clamp runs are
    unaffected: they start from the first command voltage.

    Args:
        neuron: The configured neuron.
        holding_current: Steady current in µA/cm² that the run injects; see
            :func:`find_starting_point`.

    Returns:
        A copy of *neuron* with the starting voltage and Ca²⁺ set.
    """
    point = find_starting_point(neuron, holding_current)
    cd = neuron.calcium_dynamics
    if cd is not None and point.ca_i is not None:
        cd = dataclasses.replace(cd, ca_init=point.ca_i)
    return dataclasses.replace(neuron, v_rest=point.v, calcium_dynamics=cd)
