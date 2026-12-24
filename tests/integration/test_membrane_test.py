"""Tests for the dedicated membrane test protocol.

Covers the run_membrane_test() function in neuroclamp.analysis.membrane_test
and verifies the module-level protocol constants.
"""

from __future__ import annotations

import dataclasses

import pytest

import neuroclamp
from neuroclamp.analysis.membrane_test import (
    MEMBRANE_TEST_CURRENT,
    MEMBRANE_TEST_POST_MS,
    MEMBRANE_TEST_PRE_MS,
    MEMBRANE_TEST_STEP_MS,
    run_membrane_test,
)
from neuroclamp.calcium import CalciumDynamics
from neuroclamp.channels import make_k_leak_channel, make_na_leak_channel
from neuroclamp.channels.base import IonChannel, IonSpecies, NernstSpec
from neuroclamp.constants import STN
from neuroclamp.neuron import Neuron


def _with_passive(neuron: Neuron, leak_scale: float, c_m: float) -> Neuron:
    """Copy a neuron with scaled leak conductances and another capacitance.

    Args:
        neuron: The neuron to copy.
        leak_scale: Factor applied to ``g_max`` of every ungated channel.
        c_m: Membrane capacitance of the copy in µF/cm².

    Returns:
        The copy.
    """
    channels = tuple(
        ch
        if ch.gating_variables
        else dataclasses.replace(ch, g_max=ch.g_max * leak_scale)
        for ch in neuron.channels
    )
    return dataclasses.replace(neuron, channels=channels, C_m=c_m)


@pytest.mark.parametrize("c_m", [0.5, 1.0, 5.0])
@pytest.mark.parametrize("leak_scale", [1.0, 0.3, 0.05, 0.001])
@pytest.mark.parametrize("preset", list(neuroclamp.NEURON_PRESETS))
def test_membrane_test_recovers_the_passive_parameters(
    preset: str, leak_scale: float, c_m: float
) -> None:
    """R_in, τ_m and C_m match the neuron's own leak and capacitance.

    For a passive membrane R_in = 1 / Σ g_max and τ_m = C_m / Σ g_max. A weak
    leak makes τ_m far longer than the step, and the values must still hold.

    Args:
        preset: Key in ``NEURON_PRESETS``.
        leak_scale: Factor applied to the preset's leak conductances.
        c_m: Membrane capacitance in µF/cm².
    """
    neuron = _with_passive(neuroclamp.NEURON_PRESETS[preset](), leak_scale, c_m)
    g_leak = sum(ch.g_max for ch in neuron.channels if not ch.gating_variables)

    props = run_membrane_test(neuron)

    assert props.input_resistance == pytest.approx(1.0 / g_leak, rel=1e-5)
    assert props.time_constant == pytest.approx(c_m / g_leak, rel=1e-5)
    assert props.membrane_capacitance == pytest.approx(c_m, rel=1e-5)


def test_membrane_test_refuses_a_neuron_without_leak(hh_model: Neuron) -> None:
    """With no leak the input resistance is unbounded, so nothing is reported."""
    with pytest.raises(ValueError, match="no leak conductance"):
        run_membrane_test(_with_passive(hh_model, 0.0, 1.0))


def test_membrane_test_refuses_a_leak_too_weak_to_measure(hh_model: Neuron) -> None:
    """A response with no visible curvature is refused, not given a time constant."""
    with pytest.raises(ValueError, match="too weak"):
        run_membrane_test(_with_passive(hh_model, 1e-9, 1.0))


def test_membrane_test_refuses_a_time_constant_below_the_sample_interval(
    hh_model: Neuron,
) -> None:
    """A membrane faster than the simulation's time step is refused."""
    with pytest.raises(ValueError, match="sample interval"):
        run_membrane_test(_with_passive(hh_model, 100.0, 0.1))


def test_membrane_test_measures_a_fast_membrane(hh_model: Neuron) -> None:
    """A time constant of two sample intervals is still measured closely."""
    props = run_membrane_test(_with_passive(hh_model, 2.0 / 0.3, 0.1))
    assert props.time_constant == pytest.approx(0.05, rel=5e-3)
    assert props.input_resistance == pytest.approx(0.5, rel=1e-5)


@pytest.mark.parametrize(("k_in", "g_kl"), [(270.0, 0.002), (300.0, 0.04)])
def test_membrane_test_refuses_a_leak_potential_at_the_voltage_limit(
    k_in: float, g_kl: float
) -> None:
    """A voltage held by the simulator's limit is refused, not fitted.

    STN has only a K⁺ leak, so an extreme K⁺ gradient puts E_L just above
    -150 mV, where the step reaches the limit, or below it.

    Args:
        k_in: Intracellular K⁺ concentration in mM.
        g_kl: K⁺ leak conductance in mS/cm².
    """
    neuron = neuroclamp.NEURON_PRESETS[STN]()
    channels = tuple(
        ch if ch.gating_variables else dataclasses.replace(ch, g_max=g_kl)
        for ch in neuron.channels
    )
    neuron = dataclasses.replace(neuron, channels=channels, K_in=k_in, K_out=1.0)
    with pytest.raises(ValueError, match="voltage limits"):
        run_membrane_test(neuron)


def test_membrane_test_holds_calcium_still_for_an_ungated_calcium_channel() -> None:
    """Calcium dynamics do not shift the leak potential during the test."""
    neuron = Neuron(
        channels=(
            make_k_leak_channel(g_max=0.1),
            IonChannel(
                name="Ca leak",
                g_max=0.01,
                gating_variables=(),
                reversal_spec=NernstSpec(IonSpecies.CALCIUM),
                carries_calcium=True,
            ),
        ),
        calcium_dynamics=CalciumDynamics(),
    )
    props = run_membrane_test(neuron)
    assert props.input_resistance == pytest.approx(1.0 / 0.11, rel=1e-5)
    assert props.membrane_capacitance == pytest.approx(1.0, rel=1e-5)


def test_membrane_test_sensitive_to_g_leak() -> None:
    """Changing total leak conductance produces the expected change in R_in.

    The membrane test runs in passive mode (channels blocked internally), so
    R_in = 1/(g_NaL+g_KL) exactly.  This test verifies the relationship holds
    and that R_in matches the analytical expectation.
    """
    neuron_low_gl = Neuron(
        channels=(
            make_na_leak_channel(g_max=0.027),
            make_k_leak_channel(g_max=0.123),
        )
    )  # total = 0.15
    neuron_high_gl = Neuron(
        channels=(
            make_na_leak_channel(g_max=0.108),
            make_k_leak_channel(g_max=0.492),
        )
    )  # total = 0.6

    props_low = run_membrane_test(neuron_low_gl)
    props_high = run_membrane_test(neuron_high_gl)

    # R_in = 1/g_total: 0.15 → 6.67 kΩ·cm², 0.6 → 1.67 kΩ·cm²
    assert props_low.input_resistance == pytest.approx(1.0 / 0.15, abs=0.1)
    assert props_high.input_resistance == pytest.approx(1.0 / 0.6, abs=0.1)
    assert props_low.input_resistance > props_high.input_resistance


def test_membrane_test_protocol_constants() -> None:
    """Protocol constants are positive and define a sensible stimulus window.

    The step must be long enough (> 2 ms) for the exponential fit to converge,
    and all durations must be strictly positive.
    """
    assert MEMBRANE_TEST_CURRENT < 0, "Step must be hyperpolarizing (< 0)"
    assert MEMBRANE_TEST_PRE_MS > 0, "Pre-stimulus duration must be positive"
    assert MEMBRANE_TEST_STEP_MS > 2.0, "Step must be > 2 ms for reliable fitting"
    assert MEMBRANE_TEST_POST_MS > 0, "Post-stimulus duration must be positive"


def test_run_membrane_test_default_no_area_returns_density_only(
    hh_model: Neuron,
) -> None:
    """Default call (no area_cm2) leaves absolute MΩ / pF fields ``None``."""
    props = run_membrane_test(hh_model)
    assert props.input_resistance_mohm is None
    assert props.membrane_capacitance_pf is None
    assert props.area_cm2 is None


def test_run_membrane_test_with_area_returns_absolute(hh_model: Neuron) -> None:
    """A neuron carrying ``area_cm2`` produces absolute MΩ / pF outputs.

    For the default HH model (g_NaL+g_KL = 0.3 mS/cm², C_m = 1.0 µF/cm²) and
    area = 10×10⁻⁶ cm²: R_n ≈ 1/0.3 / 10e-6 / 1000 ≈ 333 MΩ and
    C ≈ 1.0 × 10e-6 × 1e6 ≈ 10 pF.  Surface area is read off the Neuron
    itself rather than passed as a separate argument.
    """
    area = 10e-6
    neuron_with_area = dataclasses.replace(hh_model, area_cm2=area)
    props = run_membrane_test(neuron_with_area)
    assert props.area_cm2 == pytest.approx(area)
    assert props.input_resistance_mohm == pytest.approx(
        1.0 / 0.3 / area / 1000.0, abs=10.0
    )
    assert props.membrane_capacitance_pf == pytest.approx(1.0 * area * 1e6, abs=0.1)
