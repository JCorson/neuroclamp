"""Unit tests for analyze_impedance on hand-built runs.

The runs carry synthetic traces, so no simulation runs.  The FFT and resonance
logic is covered with synthetic signals in tests/unit/test_impedance.py, and
real chirp simulations in tests/integration/test_impedance_simulation.py.
"""

from typing import Any, cast

import numpy as np
import pytest

from neuroclamp import (
    ClampProtocol,
    ClampRun,
    SimulationResult,
    analyze_impedance,
    build_current_protocol,
    build_voltage_protocol,
)
from neuroclamp.analysis.impedance import _impedance_profile
from neuroclamp.constants import CHIRP_PROTOCOL, STEP_PROTOCOL
from neuroclamp.presets import make_ca1_pyramidal
from tests._cc_runs import make_cc_run, make_cc_step_protocol

_RESISTANCE = 10.0  # kΩ·cm²


def _chirp(**overrides: float) -> ClampProtocol:
    """Build a 1 s chirp from 1 to 100 Hz with no baseline.

    Args:
        **overrides: Chirp parameters to change.

    Returns:
        The protocol.
    """
    params: dict[str, Any] = {
        "pre_stimulus_duration": 0.0,
        "stimulus_duration": 1000.0,
        "post_stimulus_duration": 0.0,
        "amplitude": 0.5,
        "start_frequency": 1.0,
        "end_frequency": 100.0,
    }
    params.update(overrides)
    return build_current_protocol(CHIRP_PROTOCOL, **params)


def _resistor_run(protocol: ClampProtocol) -> ClampRun:
    """Wrap a chirp in a CA1 run whose membrane responds as a pure resistor.

    Args:
        protocol: The chirp.

    Returns:
        A run whose voltage is ``-65 + R·I`` with R = 10 kΩ·cm².
    """
    time = protocol.time_ms
    results = np.zeros((1, len(time)), dtype=[("time", "f8"), ("voltage", "f8")])
    results["time"] = time
    results["voltage"] = -65.0 + _RESISTANCE * protocol.stimulus
    return ClampRun(
        neuron=make_ca1_pyramidal(),
        protocol=protocol,
        results=cast("SimulationResult", results),
    )


def test_profile_of_a_resistor_run_is_flat_and_absolute() -> None:
    """A resistor run gives a flat profile, with MΩ values from the neuron's area."""
    run = _resistor_run(_chirp())

    area_cm2 = run.neuron.area_cm2
    assert area_cm2 is not None

    profile = analyze_impedance(run)

    assert profile.magnitude == pytest.approx([_RESISTANCE] * len(profile.magnitude))
    assert profile.resonance_frequency is None
    assert profile.area_cm2 == area_cm2
    assert profile.max_impedance_mohm == pytest.approx(_RESISTANCE / area_cm2 / 1000.0)
    assert (profile.f_start, profile.f_end) == (1.0, 100.0)


def test_run_profile_reads_the_chirp_window_band_and_area() -> None:
    """The run's profile equals the array computation on the run's own values.

    The chirp has a baseline before it and a duration of 0 ms, so it fills the
    rest of the sweep; the analysis takes that window from the protocol.
    """
    protocol = _chirp(
        pre_stimulus_duration=100.0,
        stimulus_duration=0.0,
        post_stimulus_duration=1500.0,
        start_frequency=2.0,
        end_frequency=40.0,
    )
    run = _resistor_run(protocol)
    start_ms, end_ms = protocol.stimulus_window_ms

    expected = _impedance_profile(
        run.results[0]["time"],
        run.results[0]["voltage"],
        protocol.stimulus[0],
        start_ms,
        end_ms,
        2.0,
        40.0,
        run.neuron.area_cm2,
    )

    assert analyze_impedance(run) == expected


def test_current_clamp_step_run_raises() -> None:
    """A current-clamp run of another protocol has no impedance profile."""
    run = make_cc_run(make_cc_step_protocol(2.0, 2.0, 0.0), [[]])

    with pytest.raises(
        ValueError,
        match="needs a Current Clamp Chirp run, not a Current Clamp Step run",
    ):
        analyze_impedance(run)


def test_voltage_clamp_run_raises() -> None:
    """A voltage-clamp run has no impedance profile."""
    protocol = build_voltage_protocol(
        STEP_PROTOCOL,
        pre_stimulus_duration=5.0,
        stimulus_duration=20.0,
        post_stimulus_duration=5.0,
        min_stimulus=-40.0,
        max_stimulus=40.0,
        stimulus_step=40.0,
    )
    run = make_cc_run(protocol, [[]] * protocol.n_sweeps)

    with pytest.raises(ValueError, match="not a Voltage Clamp Step run"):
        analyze_impedance(run)


def test_run_that_fires_throughout_the_chirp_raises() -> None:
    """Spikes every 20 ms from the chirp's start leave no spike-free segment."""
    run = make_cc_run(_chirp(), [list(np.arange(2.0, 1000.0, 20.0))])

    with pytest.raises(ValueError, match="The cell fires throughout the chirp"):
        analyze_impedance(run)


def test_run_with_only_short_spike_free_segments_raises() -> None:
    """Spikes every 30 ms leave spike-free segments shorter than the minimum."""
    run = make_cc_run(_chirp(), [list(np.arange(2.0, 1000.0, 30.0))])

    with pytest.raises(
        ValueError, match=r"The longest spike-free segment of the chirp lasts 7\.0 ms"
    ):
        analyze_impedance(run)


def test_short_chirp_raises() -> None:
    """A chirp shorter than 50 ms has too coarse a spectrum to analyze."""
    run = _resistor_run(_chirp(stimulus_duration=30.0))

    with pytest.raises(ValueError, match="The chirp lasts 30 ms"):
        analyze_impedance(run)


def test_chirp_without_amplitude_raises() -> None:
    """A chirp of zero amplitude injects no varying current."""
    run = _resistor_run(_chirp(amplitude=0.0))

    with pytest.raises(ValueError, match="injects no varying current"):
        analyze_impedance(run)


def test_chirp_with_too_few_band_bins_raises() -> None:
    """A 60 ms chirp resolves only a few FFT bins between 1 and 100 Hz."""
    run = _resistor_run(_chirp(stimulus_duration=60.0))

    with pytest.raises(ValueError, match="The chirp gives only 6 FFT bins"):
        analyze_impedance(run)


def test_chirp_whose_band_does_not_rise_raises() -> None:
    """A chirp that starts and ends at the same frequency sweeps no band."""
    run = _resistor_run(_chirp(start_frequency=50.0, end_frequency=50.0))

    with pytest.raises(ValueError, match="sweeps from 50 Hz to 50 Hz"):
        analyze_impedance(run)
