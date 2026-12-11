"""Where the app starts a current-clamp run: the cell's resting potential.

The resting potential is not a parameter of the cell. It is the voltage at
which the total membrane current is zero, fixed by the reversal potentials and
the conductances. The app therefore starts each run there, computed from the
neuron the user has configured, so a run with no stimulus is flat from its
first sample, even after a change to a concentration or a conductance.

A pacemaking cell (Purkinje, subthalamic, thalamic reticular) also has a
zero-current point, but it is unstable: the cell fires away from it. Started
there, with its Na⁺ channels inactivated at the depolarized voltage, such a
cell goes into depolarization block and no longer fires. The app starts these
cells from their preset's ``v_rest`` instead, as it does whenever no
zero-current point is found.

This module has no Reflex dependency so that it can be tested directly.
"""

import dataclasses
import functools
import logging
import math
import warnings
from dataclasses import dataclass

from neuroclamp import find_coupled_equilibrium, is_stable_equilibrium
from neuroclamp.neuron import Neuron

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class StartingPoint:
    """The state a current-clamp run starts from, and how it was chosen.

    Attributes:
        v: Starting membrane voltage in mV.
        ca_i: Starting intracellular Ca²⁺ in mM for a neuron with Ca²⁺
            dynamics, or ``None`` to keep the neuron's own ``ca_init``.
        zero_current_v: The zero-current potential in mV, or ``None`` when
            none was found in the search range or the search did not converge.
        stable: Whether the zero-current potential is a stable resting
            potential, so that the run starts from it.
    """

    v: float
    ca_i: float | None
    zero_current_v: float | None
    stable: bool


@functools.lru_cache(maxsize=64)
def find_starting_point(neuron: Neuron) -> StartingPoint:
    """Find where a current-clamp run of *neuron* starts.

    Searches for the coupled (V, Ca²⁺) zero-current equilibrium with
    :func:`neuroclamp.find_coupled_equilibrium` and its default search range,
    and starts there when the equilibrium is stable. When there is more than
    one zero-current point in the range, as in a bistable cell, Brent's method
    returns one of them, not necessarily the stable one; for the quiescent
    built-in presets it is their resting potential. When the equilibrium is
    missing, does not converge or is unstable, the run starts from
    ``neuron.v_rest``, with an INFO log record saying why.

    The result is cached per neuron: :class:`~neuroclamp.Neuron` is frozen and
    compares by value, so a change to any parameter is a new key, and
    continuous mode, which rebuilds the neuron every iteration, pays only for
    a lookup. The cache also makes the log record appear once per neuron.

    It must be called from one thread at a time, such as the event loop:
    the warnings filter it installs is process-wide.

    Args:
        neuron: The neuron as configured in the app.

    Returns:
        The starting point for a run of *neuron*.
    """
    fallback = f"runs start from the preset voltage {neuron.v_rest:g} mV"
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            v_ss, ca_ss = find_coupled_equilibrium(neuron)
            stable = is_stable_equilibrium(neuron, v_ss, ca_ss)
    except ValueError:
        logger.info("No zero-current potential in -100 to -20 mV; %s.", fallback)
        return StartingPoint(neuron.v_rest, None, None, False)

    if any(issubclass(w.category, RuntimeWarning) for w in caught) or not (
        math.isfinite(v_ss) and math.isfinite(ca_ss)
    ):
        logger.info("The zero-current potential did not converge; %s.", fallback)
        return StartingPoint(neuron.v_rest, None, None, False)

    if not stable:
        logger.info(
            "The zero-current potential %.2f mV is unstable, so the cell fires "
            "spontaneously; %s.",
            v_ss,
            fallback,
        )
        return StartingPoint(neuron.v_rest, None, v_ss, False)

    ca_i = ca_ss if neuron.calcium_dynamics is not None else None
    return StartingPoint(v_ss, ca_i, v_ss, True)


def start_at_rest(neuron: Neuron) -> Neuron:
    """Return *neuron* set to start a current-clamp run at its resting state.

    Replaces ``v_rest`` (and, with Ca²⁺ dynamics, ``ca_init``) with the
    starting point from :func:`find_starting_point`. Voltage-clamp runs are
    unaffected: they start from the first command voltage.

    Args:
        neuron: The neuron as configured in the app.

    Returns:
        A copy of *neuron* with the starting voltage and Ca²⁺ set.
    """
    point = find_starting_point(neuron)
    cd = neuron.calcium_dynamics
    if cd is not None and point.ca_i is not None:
        cd = dataclasses.replace(cd, ca_init=point.ca_i)
    return dataclasses.replace(neuron, v_rest=point.v, calcium_dynamics=cd)
