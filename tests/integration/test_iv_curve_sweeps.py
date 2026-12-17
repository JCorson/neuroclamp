"""Tests for I-V curve multi-sweep simulation logic.

Verifies that running each voltage step as an independent simulation
(fresh initial conditions per step) produces the correct number of sweeps
and that each sweep has the expected single-step protocol shape.
"""

import dataclasses

import numpy as np
import pytest

import neuroclamp
import neuroclamp.channels
from neuroclamp.channels import IonChannel
from neuroclamp.clamp_simulations import (
    simulate_voltage_clamp,
)
from neuroclamp.constants import SIM_SAMPLING_FREQ
from neuroclamp.neuron import Neuron
from neuroclamp.presets import make_squid_giant_axon


def _hh_with(*extras: IonChannel, **overrides: object) -> Neuron:
    """HH52 squid neuron with the given extra channels appended."""
    base = make_squid_giant_axon()
    return dataclasses.replace(base, channels=base.channels + extras, **overrides)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_FS = SIM_SAMPLING_FREQ


def _make_iv_protocols(
    voltage_min: float = -100.0,
    voltage_max: float = 60.0,
    voltage_step: float = 10.0,
    step_duration: float = 20.0,
    pre_pulse_duration: float = 5.0,
    post_pulse_duration: float = 5.0,
    holding_voltage: float = -70.0,
) -> tuple[np.ndarray, list[np.ndarray]]:
    """Build I-V curve protocol arrays without running simulations.

    Args:
        voltage_min: Minimum test voltage in mV.
        voltage_max: Maximum test voltage in mV.
        voltage_step: Voltage increment between steps in mV.
        step_duration: Duration of the test pulse in milliseconds.
        pre_pulse_duration: Duration of the pre-pulse holding period in ms.
        post_pulse_duration: Duration of the post-pulse holding period in ms.
        holding_voltage: Holding voltage in mV.

    Returns:
        Tuple of (voltages array, list of protocol arrays), one protocol per voltage.
    """
    sweep_duration = pre_pulse_duration + step_duration + post_pulse_duration
    n_steps = round((voltage_max - voltage_min) / voltage_step) + 1
    voltages = np.linspace(voltage_min, voltage_max, n_steps)
    protocols = [
        neuroclamp.step_voltage(
            duration=sweep_duration,
            voltage_amplitude=float(v),
            step_start=pre_pulse_duration,
            step_duration=step_duration,
            holding_voltage=holding_voltage,
            sampling_frequency=_FS,
        )
        for v in voltages
    ]
    return voltages, protocols


def _make_iv_sweeps(
    voltage_min: float = -100.0,
    voltage_max: float = 60.0,
    voltage_step: float = 10.0,
    step_duration: float = 20.0,
    pre_pulse_duration: float = 5.0,
    post_pulse_duration: float = 5.0,
    holding_voltage: float = -70.0,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Run an I-V curve as independent sweeps and return (protocol, result) pairs.

    Args:
        voltage_min: Minimum test voltage in mV.
        voltage_max: Maximum test voltage in mV.
        voltage_step: Voltage increment between steps in mV.
        step_duration: Duration of the test pulse in milliseconds.
        pre_pulse_duration: Duration of the pre-pulse holding period in ms.
        post_pulse_duration: Duration of the post-pulse holding period in ms.
        holding_voltage: Holding voltage in mV.

    Returns:
        List of (protocol_array, result_array) tuples, one per voltage.
    """
    neuron = make_squid_giant_axon()
    sweep_duration = pre_pulse_duration + step_duration + post_pulse_duration
    n_steps = round((voltage_max - voltage_min) / voltage_step) + 1
    voltages = np.linspace(voltage_min, voltage_max, n_steps)
    results: list[tuple[np.ndarray, np.ndarray]] = []
    for voltage in voltages:
        protocol = neuroclamp.step_voltage(
            duration=sweep_duration,
            voltage_amplitude=float(voltage),
            step_start=pre_pulse_duration,
            step_duration=step_duration,
            holding_voltage=holding_voltage,
            sampling_frequency=_FS,
        )
        df = neuroclamp.simulate_voltage_clamp(neuron, protocol)
        results.append((protocol, df))
    return results


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_iv_curve_produces_correct_sweep_count() -> None:
    """I-V curve sweeps match the number of voltage steps."""
    voltage_min = -100.0
    voltage_max = 60.0
    voltage_step = 10.0
    expected_count = round((voltage_max - voltage_min) / voltage_step) + 1
    sweeps = _make_iv_sweeps(
        voltage_min=voltage_min,
        voltage_max=voltage_max,
        voltage_step=voltage_step,
    )
    assert len(sweeps) == expected_count


def test_iv_curve_each_sweep_has_single_step_protocol() -> None:
    """Each I-V sweep's protocol contains exactly one voltage step."""
    holding_voltage = -70.0
    step_duration = 20.0
    pre_pulse_duration = 5.0
    sweeps = _make_iv_sweeps(
        voltage_step=20.0,  # fewer sweeps for speed
        step_duration=step_duration,
        pre_pulse_duration=pre_pulse_duration,
        holding_voltage=holding_voltage,
    )
    for protocol, _df in sweeps:
        unique_voltages = np.unique(np.round(protocol, decimals=6))
        # Each protocol should contain at most two distinct voltage levels:
        # the holding voltage and the step voltage (or just one if they match).
        assert unique_voltages.size <= 2, (
            f"Expected at most 2 distinct voltages in a single-step protocol, "
            f"got {unique_voltages.size}: {unique_voltages}"
        )


def test_iv_curve_sweeps_are_independent() -> None:
    """Each I-V sweep starts from the same initial conditions.

    Confirmed by checking that the first time-point total current is the
    same across all sweeps (all start at holding voltage, not carried over
    from a previous step).
    """
    sweeps = _make_iv_sweeps(voltage_step=20.0)  # fewer sweeps for speed
    first_currents = [df["Itotal"][0] for _proto, df in sweeps]
    # All sweeps start at holding voltage → first current values should be
    # nearly identical (same initial state).
    assert max(first_currents) - min(first_currents) == pytest.approx(0.0, abs=1e-6)


def test_iv_curve_protocol_peak_voltage_matches_step_voltage() -> None:
    """The peak voltage in each sweep's protocol equals the commanded step voltage."""
    voltage_min = -80.0
    voltage_max = 40.0
    voltage_step = 20.0
    holding_voltage = -70.0
    n_steps = round((voltage_max - voltage_min) / voltage_step) + 1
    expected_voltages = np.linspace(voltage_min, voltage_max, n_steps)
    sweeps = _make_iv_sweeps(
        voltage_min=voltage_min,
        voltage_max=voltage_max,
        voltage_step=voltage_step,
        holding_voltage=holding_voltage,
    )
    for (protocol, _df), expected_v in zip(sweeps, expected_voltages):
        if expected_v >= holding_voltage:
            peak = float(np.max(protocol))
        else:
            peak = float(np.min(protocol))
        assert peak == pytest.approx(float(expected_v), abs=1e-6)


# ---------------------------------------------------------------------------
# Protocol family tests
# ---------------------------------------------------------------------------


def test_family_preserves_order() -> None:
    """Rows come back in voltage order (same order as input protocols)."""
    neuron = make_squid_giant_axon()
    voltages, protocols = _make_iv_protocols(
        voltage_min=-80.0,
        voltage_max=40.0,
        voltage_step=20.0,
    )
    results = simulate_voltage_clamp(neuron, np.stack(protocols), max_threads=2)
    assert len(results) == len(voltages)
    for df, voltage in zip(results, voltages):
        # Each protocol steps to its commanded voltage — check the peak matches.
        holding = -70.0
        if voltage >= holding:
            peak = float(np.max(df["voltage"]))
        else:
            peak = float(np.min(df["voltage"]))
        assert peak == pytest.approx(float(voltage), abs=1e-6)


def test_family_with_calcium_channels() -> None:
    """A family works with channels using boltzmann_cosh_rates.

    ICaL uses rate expressions produced by boltzmann_cosh_rates. This test runs
    an IV curve simulation with ICaL on the core's thread pool.
    """
    ical = neuroclamp.channels.make_ical_channel()
    cd = neuroclamp.CalciumDynamics()
    neuron = _hh_with(ical, calcium_dynamics=cd)
    voltages = [-40.0, 0.0, 40.0]
    protocols = [
        neuroclamp.step_voltage(
            duration=30.0,
            voltage_amplitude=float(v),
            step_start=5.0,
            step_duration=20.0,
            holding_voltage=-70.0,
            sampling_frequency=_FS,
        )
        for v in voltages
    ]

    results = simulate_voltage_clamp(neuron, np.stack(protocols), max_threads=2)

    assert len(results) == len(voltages)
    for df in results:
        assert df.dtype.names is not None
        assert "ICaL" in df.dtype.names
        assert "ca_i" in df.dtype.names
        assert "d" in df.dtype.names
        assert "f" in df.dtype.names
    # Calcium should accumulate above resting level during the depolarizing
    # step (ICaL activates with depolarization).
    ca_rest = cd.ca_rest
    assert any(float(df["ca_i"].max()) > ca_rest for df in results)
