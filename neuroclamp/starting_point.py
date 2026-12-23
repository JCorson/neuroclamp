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
state, so it is settled from its first sample. A steady depolarizing current can
do the reverse: the only stable voltage left may be a depolarization block that
a resting cell does not reach, because it fires instead. The run starts from a
depolarized state only if the cell gets there from rest without firing.
"""

import functools
import logging
import math
from dataclasses import dataclass

import numpy as np

from .clamp_simulations import (
    ClampState,
    _default_initial_ca_i,
    _initialize_gating_variables,
)
from .equilibrium import (
    _equilibrium_ca_i,
    find_resting_equilibrium,
    is_stable_equilibrium,
)
from .neuron import Neuron

logger = logging.getLogger(__name__)

# Voltage range in mV searched for the resting state. A hyperpolarizing holding
# current can move it well below the K⁺ reversal potential, where only the leak
# and Ih oppose the current, so the range then reaches lower.
_V_MIN_MV = -100.0
_V_MIN_HYPERPOLARIZED_MV = -150.0
_V_MAX_MV = -20.0

# Spacing in mV of the voltages checked between rest and a depolarized state.
_PATH_STEP_MV = 1.0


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
        stable: Whether that voltage is a stable resting potential that the
            cell reaches without firing, so that the run starts from it.
    """

    v: float
    ca_i: float | None
    zero_current_v: float | None
    stable: bool


def _settles_without_firing(neuron: Neuron, rest_v: float, held_v: float) -> bool:
    """Return whether a slowly rising current takes a cell from rest to a voltage.

    Every voltage is the equilibrium of some steady current, the one that
    balances the ionic current there, and its stability does not depend on that
    current. If all the voltages between the two are stable, the cell follows
    them as the current rises. If any is unstable, the cell leaves it, usually
    by firing.

    Args:
        neuron: The configured neuron.
        rest_v: Resting potential without a holding current, in mV.
        held_v: Equilibrium voltage under the holding current, in mV.

    Returns:
        Whether every voltage checked from *rest_v* to *held_v* is stable.
    """
    count = max(2, math.ceil(abs(held_v - rest_v) / _PATH_STEP_MV) + 1)
    return all(
        is_stable_equilibrium(neuron, float(v), _equilibrium_ca_i(neuron, float(v)))
        for v in np.linspace(rest_v, held_v, count)
    )


@functools.lru_cache(maxsize=64)
def find_starting_point(neuron: Neuron, holding_current: float = 0.0) -> StartingPoint:
    """Find where a current-clamp run of *neuron* starts.

    Lists the zero-current equilibria of the coupled (V, Ca²⁺) system over
    -100 to -20 mV (from -150 mV with a hyperpolarizing holding current) and
    picks one with
    :func:`neuroclamp.find_resting_equilibrium`: the stable one nearest
    ``neuron.v_rest``, or, when none is stable, the unstable one nearest it.
    A cell with several zero-current points therefore starts at its resting
    potential, wherever the others lie. When the chosen point is stable, the
    run starts there; when there is none, or it is unstable, the run starts
    from ``neuron.v_rest``, with a DEBUG log record saying why. It is DEBUG
    because the fallback is expected (every pacemaker takes it) and because
    an interactive caller may evaluate this on every parameter change.

    With a depolarizing holding current, the stable point is used only if the
    cell gets there from its unheld rest without firing. Otherwise the run starts
    from ``neuron.v_rest``, so that a cell that would fire under the current is
    not started silent in depolarization block.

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

    Raises:
        ValueError: If *holding_current* is not finite.
    """
    if not math.isfinite(holding_current):
        raise ValueError(f"holding_current ({holding_current}) must be finite.")
    v_min = _V_MIN_HYPERPOLARIZED_MV if holding_current < 0.0 else _V_MIN_MV
    fallback = f"current-clamp runs start from the preset voltage {neuron.v_rest:g} mV"
    try:
        eq = find_resting_equilibrium(
            neuron, v_min, _V_MAX_MV, holding_current=holding_current
        )
    except ValueError:
        logger.debug(
            "No zero-current potential in %g to %g mV; %s.", v_min, _V_MAX_MV, fallback
        )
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

    if holding_current > 0.0:
        rest = find_starting_point(neuron)
        if not (rest.stable and _settles_without_firing(neuron, rest.v, eq.v)):
            logger.debug(
                "The cell does not reach the stable potential %.2f mV from rest "
                "without firing; %s.",
                eq.v,
                fallback,
            )
            return StartingPoint(neuron.v_rest, None, eq.v, False)

    ca_i = eq.ca_i if neuron.calcium_dynamics is not None else None
    return StartingPoint(eq.v, ca_i, eq.v, True)


def starting_state(neuron: Neuron, holding_current: float = 0.0) -> ClampState:
    """Return the state a current-clamp run of *neuron* starts from.

    Pass it as ``initial_state`` to :func:`~neuroclamp.simulate_current_clamp`. It
    is the starting point from :func:`find_starting_point`, with every gate at
    its steady state there: the resting state, or, for a cell with none, the
    neuron's own ``v_rest`` and starting Ca²⁺.

    Args:
        neuron: The configured neuron.
        holding_current: Steady current in µA/cm² that the run injects; see
            :func:`find_starting_point`.

    Returns:
        The starting voltage, gating variables and Ca²⁺.

    Raises:
        ValueError: If *holding_current* is not finite.
    """
    point = find_starting_point(neuron, holding_current)
    ca_i = (
        _default_initial_ca_i(neuron, use_ca_init=True)
        if point.ca_i is None
        else point.ca_i
    )
    return ClampState(
        V=point.v,
        gating=_initialize_gating_variables(neuron, point.v, ca_i),
        ca_i=ca_i,
    )
