"""Integration tests for neuroclamp.analysis.impedance against real simulations.

Runs a chirp current-clamp protocol through the full simulation pipeline and
verifies that the resulting impedance profile is structurally sound,
physiologically scaled, and refused when the chirp drives the cell to fire
throughout.
Unit tests with synthetic signals live in tests/unit/test_impedance.py.
"""

import numpy as np
import pytest

import neuroclamp
from neuroclamp.constants import FREQUENCY_RESPONSE, SIM_SAMPLING_FREQ
from neuroclamp.presets import (
    NEURON_PRESETS,
    make_ca1_pyramidal,
)
from neuroclamp.presets.protocols import build_protocol_from_preset

# 1000 ms matches the tuned FREQUENCY_RESPONSE preset and gives 1 Hz frequency
# resolution — fine enough to bracket the −3 dB width of CA1's few-Hz Ih
# resonance (a 500 ms / 2 Hz-resolution chirp puts that peak too close to the
# 1 Hz band edge to bracket its low-side half-power crossing).
_DURATION_MS = 1000.0
_F_START = 1.0
_F_END = 100.0


def _chirp_run(
    neuron: neuroclamp.Neuron, amplitude: float, dc_offset: float = 0.0
) -> neuroclamp.ClampRun:
    """Simulate a 1 s chirp from 1 to 100 Hz and wrap it in a run.

    Args:
        neuron: Neuron instance to simulate.
        amplitude: Chirp amplitude in µA/cm².
        dc_offset: Holding current in µA/cm².

    Returns:
        The chirp run.
    """
    protocol = neuroclamp.ChirpProtocol(
        sampling_frequency=SIM_SAMPLING_FREQ,
        pre_stimulus_duration=0.0,
        stimulus_duration=_DURATION_MS,
        post_stimulus_duration=0.0,
        dc_offset=dc_offset,
        amplitude=amplitude,
        start_frequency=_F_START,
        end_frequency=_F_END,
    )
    results = neuroclamp.simulate_current_clamp(neuron, protocol.stimulus)
    return neuroclamp.ClampRun(neuron=neuron, protocol=protocol, results=results)


def _run_chirp_profile(
    neuron: neuroclamp.Neuron, amplitude: float
) -> tuple[neuroclamp.ImpedanceProfile, np.ndarray]:
    """Run a chirp current-clamp sweep and return its impedance profile + voltage.

    Args:
        neuron: Neuron instance to simulate.
        amplitude: Chirp amplitude in µA/cm².

    Returns:
        Tuple of (ImpedanceProfile, voltage trace array in mV).
    """
    run = _chirp_run(neuron, amplitude)
    return neuroclamp.analyze_impedance(run), np.asarray(run.results[0]["voltage"])


def test_chirp_pipeline_produces_sane_impedance_profile(hh_model) -> None:
    """A subthreshold chirp on the squid axon yields a well-formed impedance profile.

    Checks the structural invariants of the returned profile: ascending
    in-band frequency axis, finite positive magnitudes, bounded phase, and
    consistent array lengths.
    """
    profile, voltage = _run_chirp_profile(hh_model, amplitude=1.0)

    assert voltage.max() < -20.0  # stayed subthreshold
    freqs = np.asarray(profile.frequencies)
    mag = np.asarray(profile.magnitude)
    phase = np.asarray(profile.phase)
    assert len(freqs) == len(mag) == len(phase)
    assert len(freqs) >= 8
    assert np.all(np.diff(freqs) > 0.0)
    assert freqs.min() >= _F_START
    assert freqs.max() <= _F_END
    assert np.all(np.isfinite(mag)) and np.all(mag > 0.0)
    assert np.all(np.abs(phase) <= 180.0)


def test_ca1_chirp_shows_resonance_and_high_impedance(hh_model) -> None:
    """A hippocampal CA1 cell (with Ih) shows a genuine low-frequency |Z| resonance.

    The CA1 pyramidal preset has an Ih (HCN) conductance, so a subthreshold
    chirp produces an interior peak in |Z(f)| in the few-Hz range that is both
    prominent and sharp enough to bracket a −3 dB width — so ``resonance_frequency``,
    ``peak_impedance`` *and* ``quality_factor`` are all populated.  Its
    low-frequency impedance is also much larger than the low-resistance squid axon.
    """
    ca1_profile, ca1_voltage = _run_chirp_profile(make_ca1_pyramidal(), amplitude=1.0)
    squid_profile, _ = _run_chirp_profile(hh_model, amplitude=1.0)

    assert ca1_voltage.max() < -20.0  # stayed subthreshold
    assert ca1_profile.resonance_frequency is not None
    assert 1.0 < ca1_profile.resonance_frequency < 30.0
    assert ca1_profile.peak_impedance is not None
    assert ca1_profile.quality_factor is not None
    assert ca1_profile.quality_factor > 0.0
    mag = np.asarray(ca1_profile.magnitude)
    assert ca1_profile.peak_impedance > mag[0]
    assert ca1_profile.peak_impedance > mag[-1]
    assert ca1_profile.magnitude[0] > 5.0 * squid_profile.magnitude[0]


def test_chirp_that_drives_firing_raises(hh_model) -> None:
    """A large depolarized chirp makes the squid axon fire, so it has no profile.

    The holding current and amplitude are those of the web app's oversized
    chirp test; the axon fires too often to leave a 50 ms spike-free segment.
    """
    run = _chirp_run(hh_model, amplitude=10.0, dc_offset=30.0)

    with pytest.raises(ValueError, match="spike-free segment"):
        neuroclamp.analyze_impedance(run)


@pytest.mark.parametrize("name", list(NEURON_PRESETS.keys()))
def test_frequency_response_preset_yields_profile_for_every_neuron(name: str) -> None:
    """``FREQUENCY_RESPONSE`` + per-neuron overrides recover a profile for every preset.

    Regression guard for the tuned global default plus the per-pacemaker
    holding-current overrides: building the chirp via
    ``build_protocol_from_preset`` (same code path the UI uses) and running it
    through ``analyze_impedance`` must yield a profile with finite,
    positive magnitudes for every preset.
    """
    neuron = NEURON_PRESETS[name]()
    protocol = build_protocol_from_preset(
        FREQUENCY_RESPONSE,
        neuron_preset=name,
        sampling_frequency=SIM_SAMPLING_FREQ,
    )
    results = neuroclamp.simulate_current_clamp(neuron, protocol.stimulus)
    run = neuroclamp.ClampRun(neuron=neuron, protocol=protocol, results=results)

    profile = neuroclamp.analyze_impedance(run)

    mag = np.asarray(profile.magnitude)
    assert mag.size >= 8
    assert np.all(np.isfinite(mag)) and np.all(mag > 0.0)
