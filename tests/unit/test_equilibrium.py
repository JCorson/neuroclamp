"""Tests for the equilibrium module."""

import math
import warnings
from collections.abc import Callable
from dataclasses import replace

import pytest

from neuroclamp import (
    Equilibrium,
    equilibrium,
    find_coupled_equilibrium,
    find_equilibria,
    find_resting_equilibrium,
    find_zero_current_voltage,
    is_stable_equilibrium,
)
from neuroclamp.channels import GatingVariable, IonChannel, IonSpecies, NernstSpec
from neuroclamp.constants import (
    CA1_PYRAMIDAL,
    CORTICAL_PYRAMIDAL,
    DOPAMINERGIC,
    FAST_SPIKING_INTERNEURON,
    PURKINJE,
    SQUID_GIANT_AXON,
    STN,
    THALAMIC_RELAY,
    TRN,
)
from neuroclamp.equilibrium import _total_ionic_current
from neuroclamp.neuron import Neuron
from neuroclamp.presets import NEURON_PRESET_NAMES, NEURON_PRESETS
from neuroclamp.rates import Sigmoid


def test_total_ionic_current_type(hh_model: Neuron) -> None:
    """_total_ionic_current returns a float."""
    result = _total_ionic_current(hh_model, -65.0, 0.0)
    assert isinstance(result, float)


def test_find_zero_current_voltage_default_neuron(hh_model: Neuron) -> None:
    """Default Neuron() has a zero-current equilibrium within the search range."""
    v_eq = find_zero_current_voltage(hh_model)
    assert -100.0 < v_eq < -20.0


def test_find_zero_current_voltage_near_zero_current(hh_model: Neuron) -> None:
    """Total ionic current is near zero at the computed equilibrium voltage."""
    v_eq = find_zero_current_voltage(hh_model)
    ca_i = 0.0
    i_total = _total_ionic_current(hh_model, v_eq, ca_i)
    assert abs(i_total) < 1e-4


def test_find_zero_current_voltage_invalid_range() -> None:
    """ValueError is raised when v_min >= v_max."""
    neuron = Neuron()
    with pytest.raises(ValueError, match="v_min"):
        find_zero_current_voltage(neuron, v_min=-50.0, v_max=-80.0)


def test_find_zero_current_voltage_no_bracket() -> None:
    """ValueError is raised when the range does not bracket a root."""
    from neuroclamp.presets import make_squid_giant_axon

    # Squid HH52 rest is near −65 mV; [−100, −95] is well below any root.
    neuron = make_squid_giant_axon()
    with pytest.raises(ValueError, match="do not bracket a root"):
        find_zero_current_voltage(neuron, v_min=-100.0, v_max=-95.0)


# TRN is excluded: Huguenard & Prince kinetics (VT=−67 mV) + ICaT window
# current bring I_total(V) close to zero near −80 mV without crossing it (the
# closest approach is about −0.15 µA/cm² near −75 mV).  The only zero-current
# point in [−100, −20] is the Na/K balance at −34.8 mV, which is unstable: the
# cell is a pacemaker.  See test_all_presets_stable_at_rest in
# test_current_clamp.py for the 50 ms stability verification.
#
# PURKINJE is excluded: with Ih added the cell is an autonomous oscillator.
# Ih (half-activation ≈ −82 mV) provides a large inward current at all
# subthreshold voltages, so the only zero-current point in [−100, −20] is an
# unstable one near −40.6 mV.  v_rest = −65 mV is the simulation starting
# point (near the INaP threshold), not an equilibrium.  See
# test_fires_spontaneously in tests/integration/test_purkinje.py.
#
# DOPAMINERGIC is excluded: it is a pacemaker, so its v_rest of −67.5 mV sits at
# an unstable zero-current point rather than a resting equilibrium.  That
# point is covered by test_dopaminergic_zero_current_point below.
#
# CORTICAL_PYRAMIDAL is excluded: it has three zero-current points in
# [−100, −20] (−73.20 mV stable, −44.06 and −29.64 mV unstable), and which one
# find_coupled_equilibrium returns depends on the search range.  Its stable
# rest is covered by test_find_resting_equilibrium_quiescent_presets.
#
# STN is excluded: it is an autonomous pacemaker, with INaP and Ih
# destabilizing rest.  Its three zero-current points in [−100, −20] (−65.93,
# −60.38 and −37.06 mV) are all unstable, and the cell fires spontaneously
# from v_rest = −60 mV.  See test_stn_spontaneous_pacemaking in
# tests/integration/test_stn.py.
_EQUILIBRIUM_PRESET_NAMES = [
    p
    for p in NEURON_PRESET_NAMES
    if p not in (TRN, PURKINJE, DOPAMINERGIC, CORTICAL_PYRAMIDAL, STN)
]


@pytest.mark.parametrize("preset_name", _EQUILIBRIUM_PRESET_NAMES)
def test_find_zero_current_voltage_all_presets(preset_name: str) -> None:
    """Every non-TRN, non-Purkinje preset has a coupled equilibrium near v_rest.

    Uses :func:`find_coupled_equilibrium` so that Ca²⁺-carrying presets with
    window currents at rest are tested against the dynamically-coupled (V, ca_i)
    equilibrium, which is what ``v_rest`` is calibrated to.  For non-Ca presets
    the coupled and static equilibria are identical.

    The declared v_rest should equal the computed equilibrium within 0.5 mV.
    """
    neuron = NEURON_PRESETS[preset_name]()
    v_eq, _ = find_coupled_equilibrium(neuron)
    assert abs(v_eq - neuron.v_rest) < 0.5, (
        f"{preset_name}: computed equilibrium {v_eq:.4f} mV differs from "
        f"v_rest={neuron.v_rest:.4f} mV by {abs(v_eq - neuron.v_rest):.4f} mV"
    )


def test_find_coupled_equilibrium_warns_on_non_convergence() -> None:
    """RuntimeWarning is emitted when max_iter elapses without convergence.

    One root-search iteration cannot reach the default voltage tolerance.
    """
    neuron = NEURON_PRESETS[THALAMIC_RELAY]()
    with pytest.warns(RuntimeWarning, match="did not converge"):
        v_eq, ca_i_eq = find_coupled_equilibrium(neuron, max_iter=1)
    assert isinstance(v_eq, float)
    assert ca_i_eq > 0.0


def test_find_coupled_equilibrium_no_warning_on_convergence() -> None:
    """No warning is emitted when iteration converges within max_iter."""
    neuron = NEURON_PRESETS[THALAMIC_RELAY]()
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        find_coupled_equilibrium(neuron)


def _calcium_channel_neuron_without_dynamics() -> Neuron:
    """Build a neuron whose resting potential depends strongly on E_Ca.

    A low-threshold Ca²⁺ conductance against a K⁺ leak, with no Ca²⁺
    dynamics, so Ca²⁺ is held at ``Ca_in``.

    Returns:
        The neuron.
    """
    gate = GatingVariable(
        name="d",
        power=2,
        alpha=Sigmoid(1.0, -80.0, 5.0),
        beta=Sigmoid(1.0, -80.0, -5.0),
    )
    return Neuron(
        channels=(
            IonChannel(
                name="CaT",
                g_max=0.2,
                gating_variables=(gate,),
                reversal_spec=NernstSpec(IonSpecies.CALCIUM),
                carries_calcium=True,
            ),
            IonChannel(
                name="L",
                g_max=1.0,
                gating_variables=(),
                reversal_spec=NernstSpec(IonSpecies.POTASSIUM),
            ),
        )
    )


def test_find_zero_current_voltage_defaults_to_ca_in_without_dynamics() -> None:
    """Without Ca²⁺ dynamics the default Ca²⁺ is ``Ca_in``, as in simulations."""
    neuron = _calcium_channel_neuron_without_dynamics()
    assert find_zero_current_voltage(neuron) == pytest.approx(
        find_zero_current_voltage(neuron, ca_i=neuron.Ca_in), abs=1e-9
    )


def test_find_coupled_equilibrium_holds_ca_in_without_dynamics() -> None:
    """Without Ca²⁺ dynamics the equilibrium Ca²⁺ is ``Ca_in``."""
    neuron = _calcium_channel_neuron_without_dynamics()
    v_eq, ca_i_eq = find_coupled_equilibrium(neuron)
    assert ca_i_eq == neuron.Ca_in
    assert v_eq == pytest.approx(
        find_zero_current_voltage(neuron, ca_i=neuron.Ca_in), abs=1e-9
    )


_RESTING_PRESET_NAMES = [
    SQUID_GIANT_AXON,
    FAST_SPIKING_INTERNEURON,
    CORTICAL_PYRAMIDAL,
    THALAMIC_RELAY,
    CA1_PYRAMIDAL,
]
_PACEMAKER_PRESET_NAMES = [PURKINJE, STN, TRN, DOPAMINERGIC]


@pytest.mark.parametrize("preset_name", _RESTING_PRESET_NAMES)
def test_is_stable_equilibrium_true_for_quiescent_presets(preset_name: str) -> None:
    """A preset that rests quietly has a stable coupled equilibrium.

    Args:
        preset_name: Name of a quiescent neuron preset.
    """
    neuron = NEURON_PRESETS[preset_name]()
    v_eq, ca_eq = find_coupled_equilibrium(neuron)
    assert is_stable_equilibrium(neuron, v_eq, ca_eq)


@pytest.mark.parametrize("preset_name", _PACEMAKER_PRESET_NAMES)
def test_is_stable_equilibrium_false_for_pacemakers(preset_name: str) -> None:
    """A spontaneously firing preset's zero-current point is unstable.

    Args:
        preset_name: Name of a pacemaking neuron preset.
    """
    neuron = NEURON_PRESETS[preset_name]()
    v_eq, ca_eq = find_coupled_equilibrium(neuron)
    assert not is_stable_equilibrium(neuron, v_eq, ca_eq)


_CALCIUM_PRESET_NAMES = [
    p for p in NEURON_PRESET_NAMES if NEURON_PRESETS[p]().calcium_dynamics is not None
]


@pytest.mark.parametrize("preset_name", _CALCIUM_PRESET_NAMES)
def test_coupled_equilibrium_satisfies_both_conditions(preset_name: str) -> None:
    """At the returned point, the current is zero and Ca²⁺ is at rest.

    Args:
        preset_name: Name of a neuron preset with Ca²⁺ dynamics.
    """
    neuron = NEURON_PRESETS[preset_name]()
    cd = neuron.calcium_dynamics
    assert cd is not None
    v_eq, ca_eq = find_coupled_equilibrium(neuron)
    gates = {
        gv.name: gv.alpha(v_eq, ca_eq) / (gv.alpha(v_eq, ca_eq) + gv.beta(v_eq, ca_eq))
        for gv in neuron.all_gating_variables
    }
    i_ca = sum(
        ch.compute_current(v_eq, gates, neuron, ca_i=ca_eq)
        for ch in neuron.channels
        if ch.carries_calcium
    )
    assert abs(_total_ionic_current(neuron, v_eq, ca_eq)) < 1e-4
    assert ca_eq == pytest.approx(
        cd.ca_rest - cd.alpha_ca * i_ca * cd.tau_ca, abs=1e-12
    )


def test_coupled_equilibrium_finds_rest_of_a_bistable_cell() -> None:
    """A stable rest is found where Ca²⁺ and voltage depend strongly on each other.

    With little persistent Na⁺ current the SNc cell has a stable rest, held by
    SK current that turns on steeply as the voltage, and with it Ca²⁺, rises.
    """
    base = NEURON_PRESETS[DOPAMINERGIC]()
    channels = tuple(
        replace(ch, g_max=0.012) if ch.name == "NaP_SNc" else ch for ch in base.channels
    )
    neuron = replace(base, channels=channels)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        v_eq, ca_eq = find_coupled_equilibrium(neuron)
    assert v_eq == pytest.approx(-68.93, abs=0.01)
    assert ca_eq == pytest.approx(2.160e-4, abs=1e-7)
    assert is_stable_equilibrium(neuron, v_eq, ca_eq)


def test_dopaminergic_zero_current_point() -> None:
    """The SNc preset's zero-current point sits in its subthreshold range."""
    v_eq, _ = find_coupled_equilibrium(NEURON_PRESETS[DOPAMINERGIC]())
    assert v_eq == pytest.approx(-67.45, abs=0.05)


def test_is_stable_equilibrium_follows_leak_conductance() -> None:
    """Enough K⁺ leak turns a pacemaker's zero-current point into a stable rest.

    The extra outward leak pulls the zero-current point down to where the
    Na⁺ and pacemaker currents can no longer drive the cell away from it.
    """
    base = NEURON_PRESETS[STN]()
    channels = tuple(
        replace(ch, g_max=ch.g_max * 10.0) if ch.name == "KL" else ch
        for ch in base.channels
    )
    neuron = replace(base, channels=channels)
    v_eq, ca_eq = find_coupled_equilibrium(neuron)
    assert is_stable_equilibrium(neuron, v_eq, ca_eq)


def test_is_stable_equilibrium_accepts_zero_calcium() -> None:
    """A Ca²⁺ concentration of zero still gives a finite Jacobian and a verdict."""
    neuron = NEURON_PRESETS[CA1_PYRAMIDAL]()
    assert neuron.calcium_dynamics is not None
    assert isinstance(is_stable_equilibrium(neuron, -65.0, 0.0), bool)


_MULTI_ROOT_CASES = [
    (CORTICAL_PYRAMIDAL, [(-73.196, True), (-44.055, False), (-29.639, False)]),
    (THALAMIC_RELAY, [(-69.255, True), (-39.719, False), (-23.436, False)]),
    (STN, [(-65.928, False), (-60.376, False), (-37.056, False)]),
]


@pytest.mark.parametrize(("preset_name", "expected"), _MULTI_ROOT_CASES)
def test_find_equilibria_lists_every_zero_current_point(
    preset_name: str, expected: list[tuple[float, bool]]
) -> None:
    """Every zero-current point in the range is found, in voltage order.

    Args:
        preset_name: Name of a preset with several zero-current points.
        expected: Voltage in mV and stability of each point.
    """
    equilibria = find_equilibria(NEURON_PRESETS[preset_name]())
    assert [eq.v for eq in equilibria] == pytest.approx(
        [v for v, _ in expected], abs=0.01
    )
    assert [eq.stable for eq in equilibria] == [stable for _, stable in expected]


@pytest.mark.parametrize("preset_name", NEURON_PRESET_NAMES)
def test_find_equilibria_points_have_zero_current(preset_name: str) -> None:
    """The current vanishes at every point found, with Ca²⁺ at the point's value.

    Args:
        preset_name: Name of a neuron preset.
    """
    neuron = NEURON_PRESETS[preset_name]()
    equilibria = find_equilibria(neuron)
    assert equilibria
    for eq in equilibria:
        assert abs(_total_ionic_current(neuron, eq.v, eq.ca_i)) < 1e-4


_SINGLE_ROOT_PRESET_NAMES = [
    SQUID_GIANT_AXON,
    FAST_SPIKING_INTERNEURON,
    CA1_PYRAMIDAL,
    PURKINJE,
    DOPAMINERGIC,
    TRN,
]


@pytest.mark.parametrize("preset_name", _SINGLE_ROOT_PRESET_NAMES)
def test_find_equilibria_agrees_with_coupled_equilibrium_on_a_single_root(
    preset_name: str,
) -> None:
    """With one zero-current point, both searches find the same point.

    Args:
        preset_name: Name of a preset with one zero-current point in range.
    """
    neuron = NEURON_PRESETS[preset_name]()
    v_eq, ca_eq = find_coupled_equilibrium(neuron)
    (eq,) = find_equilibria(neuron)
    assert eq.v == pytest.approx(v_eq, abs=1e-6)
    assert eq.ca_i == pytest.approx(ca_eq, rel=1e-6)
    assert eq.stable == is_stable_equilibrium(neuron, v_eq, ca_eq)


def test_find_equilibria_does_not_depend_on_the_range() -> None:
    """Every range finds the same points, where Brent's method lands elsewhere.

    Over −80 to 0 mV, Brent's method returns the cortical pyramidal cell's
    unstable point near −30 mV instead of its rest near −73 mV.
    """
    neuron = NEURON_PRESETS[CORTICAL_PYRAMIDAL]()
    assert find_zero_current_voltage(neuron, -80.0, 0.0) == pytest.approx(
        -29.64, abs=0.01
    )
    default = [eq.v for eq in find_equilibria(neuron)]
    for v_min, v_max in ((-80.0, 0.0), (-120.0, 40.0)):
        points = find_equilibria(neuron, v_min, v_max)
        assert [eq.v for eq in points] == pytest.approx(default, abs=1e-6)
        rest = find_resting_equilibrium(neuron, v_min, v_max)
        assert rest.v == pytest.approx(-73.20, abs=0.01)


def test_find_equilibria_empty_without_a_zero_current_point() -> None:
    """A cell whose current never changes sign in the range has no equilibria."""
    neuron = replace(NEURON_PRESETS[CORTICAL_PYRAMIDAL](), K_out=50.0)
    assert find_equilibria(neuron) == ()


def test_find_equilibria_invalid_range() -> None:
    """ValueError is raised when v_min >= v_max."""
    with pytest.raises(ValueError, match="v_min"):
        find_equilibria(Neuron(), v_min=-50.0, v_max=-80.0)


@pytest.mark.parametrize("step", [0.0, -1.0, float("nan")])
def test_find_equilibria_invalid_step(step: float) -> None:
    """ValueError is raised when the grid step is not positive.

    Args:
        step: An invalid grid spacing in mV.
    """
    with pytest.raises(ValueError, match="step"):
        find_equilibria(Neuron(), step=step)


def test_find_equilibria_step_wider_than_the_range() -> None:
    """A step wider than the range scans the range as a single interval."""
    neuron = NEURON_PRESETS[SQUID_GIANT_AXON]()
    (eq,) = find_equilibria(neuron, step=1000.0)
    assert eq.v == pytest.approx(find_equilibria(neuron)[0].v, abs=1e-6)


@pytest.mark.parametrize("preset_name", _RESTING_PRESET_NAMES)
def test_find_resting_equilibrium_quiescent_presets(preset_name: str) -> None:
    """A quiescent preset's resting equilibrium is stable and at its v_rest.

    Args:
        preset_name: Name of a quiescent neuron preset.
    """
    neuron = NEURON_PRESETS[preset_name]()
    eq = find_resting_equilibrium(neuron)
    assert eq.stable
    assert eq.v == pytest.approx(neuron.v_rest, abs=0.5)


def test_find_resting_equilibrium_prefers_a_stable_point() -> None:
    """A stable point is chosen over an unstable one nearer the search's end.

    At K_out = 4 mM, Brent's method over −80 to 0 mV lands on the cortical
    pyramidal cell's unstable point near −29.2 mV, while the cell rests near
    −70.5 mV.
    """
    neuron = replace(NEURON_PRESETS[CORTICAL_PYRAMIDAL](), K_out=4.0)
    v_brent, _ = find_coupled_equilibrium(neuron, -80.0, 0.0)
    assert v_brent == pytest.approx(-29.24, abs=0.01)
    eq = find_resting_equilibrium(neuron, -80.0, 0.0)
    assert eq.stable
    assert eq.v == pytest.approx(-70.45, abs=0.01)


def test_find_resting_equilibrium_without_a_stable_point() -> None:
    """With no stable point, the unstable point nearest v_rest is chosen."""
    eq = find_resting_equilibrium(NEURON_PRESETS[STN]())
    assert not eq.stable
    assert eq.v == pytest.approx(-60.38, abs=0.01)


def test_find_resting_equilibrium_raises_without_a_point() -> None:
    """ValueError is raised when the range holds no zero-current point."""
    neuron = replace(NEURON_PRESETS[CORTICAL_PYRAMIDAL](), K_out=50.0)
    with pytest.raises(ValueError, match="no equilibrium"):
        find_resting_equilibrium(neuron)


def _use_current(
    monkeypatch: pytest.MonkeyPatch, current: Callable[[float], float]
) -> None:
    """Make the equilibrium scan see *current* in place of the neuron's.

    Args:
        monkeypatch: Pytest monkeypatch fixture.
        current: Total ionic current in µA/cm² as a function of voltage in mV.
    """
    monkeypatch.setattr(equilibrium, "_coupled_current", lambda *_: current)


def test_find_equilibria_reports_a_zero_on_a_grid_point_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A zero that falls exactly on grid points, the ends included, is found once.

    Args:
        monkeypatch: Pytest monkeypatch fixture.
    """
    _use_current(monkeypatch, lambda v: (v + 100.0) * (v + 60.0) * (v + 20.0))
    equilibria = find_equilibria(Neuron())
    assert [eq.v for eq in equilibria] == [-100.0, -60.0, -20.0]


def test_find_equilibria_skips_an_infinite_current(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A jump through infinity is not a zero of the current.

    Args:
        monkeypatch: Pytest monkeypatch fixture.
    """
    _use_current(monkeypatch, lambda v: math.inf if v < -50.0 else -math.inf)
    assert find_equilibria(Neuron()) == ()


def test_find_equilibria_finds_a_zero_of_a_tiny_current(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A sign change is found even where the product of the ends underflows.

    Args:
        monkeypatch: Pytest monkeypatch fixture.
    """
    _use_current(monkeypatch, lambda v: 1e-200 * (v + 50.5))
    (eq,) = find_equilibria(Neuron())
    assert eq.v == pytest.approx(-50.5, abs=1e-6)


def test_find_resting_equilibrium_breaks_a_tie_toward_hyperpolarized(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Of two stable points equally near v_rest, the lower voltage is chosen.

    Args:
        monkeypatch: Pytest monkeypatch fixture.
    """
    lower = Equilibrium(-70.0, 1e-4, True)
    upper = Equilibrium(-50.0, 1e-4, True)
    monkeypatch.setattr(
        equilibrium, "find_equilibria", lambda *args, **kwargs: (lower, upper)
    )
    neuron = replace(Neuron(), v_rest=-60.0)
    assert find_resting_equilibrium(neuron) == lower


@pytest.mark.parametrize("bounds", [(math.nan, -20.0), (-100.0, math.inf)])
def test_find_equilibria_rejects_a_non_finite_range(
    bounds: tuple[float, float],
) -> None:
    """ValueError is raised when a bound of the range is not finite.

    Args:
        bounds: The (v_min, v_max) range to search.
    """
    with pytest.raises(ValueError, match="finite"):
        find_equilibria(Neuron(), *bounds)


def test_find_equilibria_with_a_hold_balances_it(hh_model: Neuron) -> None:
    """The ionic current at a held equilibrium equals the holding current.

    Args:
        hh_model: The squid axon model.
    """
    (eq,) = find_equilibria(hh_model, holding_current=-2.0)
    assert _total_ionic_current(hh_model, eq.v, eq.ca_i) == pytest.approx(-2.0)


@pytest.mark.parametrize("holding_current", [math.nan, math.inf])
def test_find_equilibria_rejects_a_non_finite_hold(
    holding_current: float, hh_model: Neuron
) -> None:
    """A hold that is not finite raises instead of giving no equilibrium.

    Args:
        holding_current: The invalid current.
        hh_model: The squid axon model.
    """
    with pytest.raises(ValueError, match="holding_current"):
        find_equilibria(hh_model, holding_current=holding_current)
