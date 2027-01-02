"""Behavioral tests for the Fast-Spiking Interneuron preset.

Pins the fast-spiking phenotype: narrow APs shaped by Kv3.1, high firing rate
and minimal spike-frequency adaptation. Bands cite Goldberg et al. (2008),
Erisir et al. (1999), Kawaguchi (1995), and Wang & Buzsáki (1996).
"""

import numpy as np
import pytest

from neuroclamp.analysis import analyze_fi
from neuroclamp.analysis.ap_metrics import analyze_aps, analyze_aps_from_result
from neuroclamp.clamp_simulations import simulate_current_clamp
from neuroclamp.constants import (
    FAST_SPIKING_INTERNEURON,
    FI_CURVE,
    SIM_SAMPLING_FREQ,
)
from neuroclamp.neuron import Neuron
from neuroclamp.presets import (
    build_protocol_from_preset,
    make_fast_spiking_interneuron,
)
from neuroclamp.protocols import CurrentStepProtocol
from neuroclamp.runs import ClampRun
from neuroclamp.starting_point import starting_state
from tests._crossings import upward_crossings
from tests._stimuli import current_step
from tests.agent_evals import _ground_truth as gt
from tests.integration._ap_shape import assert_ap_shape

# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------

# Standard suprathreshold step: 15 µA/cm² is ~1.5× the model's rheobase
# (~10 µA/cm²).  500 ms gives more than enough spikes for a stable mean shape.
_FS_STEP_DURATION_MS = 500.0
_FS_STEP_CURRENT = 15.0
_FS_REFERENCE = (
    "Goldberg et al. 2008 / Erisir et al. 1999 / Kawaguchi 1995 / Wang & Buzsáki 1996"
)


@pytest.fixture
def fs_neuron() -> Neuron:
    """Fast-spiking interneuron instance for all tests in this module."""
    return make_fast_spiking_interneuron()


@pytest.fixture
def fs_ap_shape_result(fs_neuron: Neuron):
    """AP analysis under the standard suprathreshold step.

    Used by every shape-band test in this module so each test does not
    re-run the simulation.
    """
    protocol = current_step(_FS_STEP_CURRENT, stimulus_ms=_FS_STEP_DURATION_MS)
    result = simulate_current_clamp(fs_neuron, current_external=protocol)
    return analyze_aps_from_result(result)


def _ms_to_samples(ms: float) -> int:
    """Convert a duration in milliseconds to a simulation sample count."""
    return int(ms * SIM_SAMPLING_FREQ / 1000.0)


# ---------------------------------------------------------------------------
# Resting stability and basic firing
# ---------------------------------------------------------------------------


def test_fs_no_spontaneous_firing(fs_neuron: Neuron) -> None:
    """FS interneuron must not fire spontaneously with zero injected current.

    The leak balance puts the resting potential near −73 mV; a non-zero
    spontaneous rate would indicate that g_NaL/g_KL or Pospischil channel
    steady-state currents have drifted.
    """
    protocol = np.zeros(_ms_to_samples(500) + 1)
    result = simulate_current_clamp(fs_neuron, current_external=protocol)
    ap = analyze_aps_from_result(result)
    assert ap.spike_count == 0, (
        f"Expected no spontaneous APs at rest, but detected {ap.spike_count}."
    )


def test_fs_suprathreshold_step_drives_high_frequency_firing(
    fs_ap_shape_result,
) -> None:
    """Suprathreshold step drives sustained high-frequency firing.

    The defining feature of fast-spiking cells (Erisir et al. 1999): firing
    rates remain >100 Hz throughout a sustained step, with no rate collapse
    from depolarization block.  ≥50 spikes establishes that the cell sustains
    repetitive firing rather than firing once and silencing.
    """
    assert_ap_shape(
        fs_ap_shape_result,
        reference=_FS_REFERENCE,
        firing_rate_hz=(100.0, 500.0),
        min_spike_count=50,
    )


# ---------------------------------------------------------------------------
# AP shape — fast-spiking phenotype, Goldberg et al. (2008); Erisir et al.
# (1999); Kawaguchi (1995).
# ---------------------------------------------------------------------------


def test_fs_ap_half_width_in_fs_range(fs_ap_shape_result) -> None:
    """Mean AP half-width matches the narrow fast-spiking phenotype.

    Goldberg et al. (2008) report 0.34 ± 0.07 ms (SD) at 30-32 °C; the band is
    the mean ± 2 SD. The preset runs at 37 °C, where spikes are narrower.
    """
    assert_ap_shape(
        fs_ap_shape_result,
        reference=_FS_REFERENCE,
        half_width_ms=(0.20, 0.48),
    )


def test_fs_ap_threshold_in_fs_range(fs_ap_shape_result) -> None:
    """Mean AP threshold falls in the FS-interneuron range (−55 to −40 mV)."""
    assert_ap_shape(
        fs_ap_shape_result,
        reference=_FS_REFERENCE,
        threshold_mv=(-55.0, -40.0),
    )


def test_fs_ap_peak_voltage_in_fs_range(fs_ap_shape_result) -> None:
    """Mean AP peak voltage falls within the FS range (+10 to +40 mV)."""
    assert_ap_shape(
        fs_ap_shape_result,
        reference=_FS_REFERENCE,
        peak_mv=(10.0, 40.0),
    )


def test_fs_ap_ahp_depth_in_fs_range(fs_ap_shape_result) -> None:
    """Mean AHP is no deeper than the model's known limitation (−85 mV).

    Goldberg et al. (2008) report a trough 18.7 ± 8.7 mV (SD) below threshold,
    or about −58 mV. A single compartment with enough K⁺ conductance for a
    narrow AP goes deeper, as in the model of Golomb et al. (2007); see the
    preset's docstring and
    https://github.com/JCorson/neuroclamp/issues/50.
    """
    assert_ap_shape(
        fs_ap_shape_result,
        reference=_FS_REFERENCE,
        ahp_mv=(-85.0, -60.0),
    )


def test_fs_single_ap_repolarizes_cleanly(fs_neuron: Neuron) -> None:
    """A single evoked AP repolarizes within 2 ms; no post-spike plateau.

    Drives a single AP with the UI ACTION_POTENTIAL protocol (15 µA/cm² ×
    5 ms) and asserts that within 2 ms after the peak the voltage has
    dropped below −58 mV.  Cortical fast-spiking (PV⁺) interneuron APs are
    ~0.4 ms half-width with a deep, fast Kv3-driven AHP reaching −60 to
    −75 mV within ~1 ms of the peak (Erisir et al. 1999, J. Neurophysiol.
    82:2476; Wang & Buzsáki 1996, J. Neurosci. 16:6402); the >100 Hz
    sustained firing this preset supports requires each AP to clear
    threshold within ~1–2 ms.  A long plateau hanging at ~−30 mV after the
    spike would mean a window current is dominating repolarization — a
    pathology the mean half-width and AHP-depth metrics do not catch
    (half-width is measured at the spike midpoint, which the trace can
    cross cleanly even when V parks at −30 mV afterward; cf. SNc DA,
    PR #318).
    """
    pre_ms, stim_ms, post_ms = 10.0, 5.0, 50.0
    total_samples = _ms_to_samples(pre_ms + stim_ms + post_ms) + 1
    current = np.zeros(total_samples)
    pre_n = _ms_to_samples(pre_ms)
    stim_n = _ms_to_samples(stim_ms)
    current[pre_n : pre_n + stim_n] = 15.0
    result = simulate_current_clamp(fs_neuron, current_external=current)
    t = np.asarray(result["time"])
    v = np.asarray(result["voltage"])

    peak_idx = int(np.argmax(v))
    peak_t = float(t[peak_idx])
    after_mask = (t > peak_t) & (t <= peak_t + 2.0)
    v_after = v[after_mask]
    assert v_after.size > 0, "post-peak window is empty"
    min_v = float(np.min(v_after))
    assert min_v < -58.0, (
        f"AP plateau detected: V never falls below −58 mV in 2 ms after the "
        f"peak (min V = {min_v:.2f} mV at peak={peak_t:.2f} ms).  "
        f"Reference: {_FS_REFERENCE}."
    )


# ---------------------------------------------------------------------------
# Firing pattern — non-adapting (Erisir et al. 1999).
# ---------------------------------------------------------------------------


def test_fs_low_spike_frequency_adaptation(fs_ap_shape_result) -> None:
    """Inter-spike intervals stay roughly constant — non-adapting FS phenotype.

    The defining characteristic of fast-spiking cells (Erisir et al. 1999):
    repetitive firing without significant frequency adaptation, supported by
    Kv3.1's fast deactivation.  We assert that the mean of the last 10 ISIs
    is no more than 30 % larger than the mean of the first 10, comfortably
    above noise but well below the 2–5× ratio seen in adapting RS cells.
    """
    isis = fs_ap_shape_result.isis
    assert len(isis) >= 30, (
        f"Need ≥30 ISIs to compare early vs late firing, got {len(isis)}"
    )
    mean_early = float(np.mean(isis[:10]))
    mean_late = float(np.mean(isis[-10:]))
    ratio = mean_late / mean_early
    assert ratio < 1.3, (
        f"FS interneurons should be non-adapting (mean late / early ISI < 1.3); "
        f"got mean_early={mean_early:.2f} ms, mean_late={mean_late:.2f} ms, "
        f"ratio={ratio:.2f}.  Reference: Erisir et al. (1999)."
    )


@pytest.mark.parametrize("multiple", [1.1, 5.0])
def test_fs_long_step_fires_to_the_end_without_adapting(
    fs_neuron: Neuron, multiple: float
) -> None:
    """A 1 s step near and far above rheobase keeps a steady rate throughout.

    Args:
        fs_neuron: The preset.
        multiple: Step amplitude as a multiple of the rheobase.
    """
    current = multiple * gt.rheobase(fs_neuron, 60.0)
    run = gt.run_step(fs_neuron, current, duration=1000.0, post=0.0)

    times = gt.spike_times(run)
    isis = np.diff(times)
    assert len(isis) >= 100
    assert run.results["time"][0, -1] - times[-1] < 2.0 * isis.max()
    assert np.mean(isis[-10:]) < 1.1 * np.mean(isis[:10])


def test_fs_kv31_block_broadens_the_spike(fs_neuron: Neuron) -> None:
    """Without Kv3.1 the spike is at least 15% wider.

    Blocking Kv3 channels impairs spike repolarization in fast-spiking cells
    (Erisir et al. 1999).
    """
    blocked = gt.preset_neuron(FAST_SPIKING_INTERNEURON, g_Kv31=0.0)

    control_width = gt.half_width(fs_neuron, _FS_STEP_CURRENT)
    assert gt.half_width(blocked, _FS_STEP_CURRENT) > 1.15 * control_width


def test_fs_nav11_slow_inactivation_does_not_dominate_firing(
    fs_neuron: Neuron,
) -> None:
    """The Nav1.1 sNa11 slow gate must barely engage at FSI firing rates.

    The whole point of giving FSI a *weak* Nav1.1-flavoured slow gate
    (V½ = −45 mV, τ_floor = 5000 ms — see make_nav11_channel; Patel et
    al. 2015 PLOS ONE 10:e0133485 for the underlying biology) instead of
    no slow inactivation at all is that the gate captures the biological
    fact that Nav1.1 slow-inactivates while not suppressing the
    100–500 Hz fast-spiking phenotype (Hu & Jonas 2014, Nat. Neurosci.
    17:686).

    This test asserts the gate barely moves over a 500 ms suprathreshold
    step: sNa11 at the end of the step must remain ≥ 0.85 of its rest
    availability.  If it falls below that, FSI biology is being
    suppressed by the gate kinetics and the τ_floor needs further
    slowing or the FSI g_Na needs an upward retune.
    """
    n_pre = _ms_to_samples(50.0)
    n_step = _ms_to_samples(500.0)
    n_post = _ms_to_samples(50.0)
    current = np.concatenate(
        [
            np.zeros(n_pre),
            np.full(n_step, _FS_STEP_CURRENT),
            np.zeros(n_post + 1),
        ]
    )
    result = simulate_current_clamp(fs_neuron, current_external=current)
    assert result.dtype.names is not None and "sNa11" in result.dtype.names, (
        f"FSI Na channel must expose sNa11 column (got {result.dtype.names})"
    )
    sNa11_at_rest = float(result["sNa11"][n_pre - 1])
    sNa11_at_step_end = float(result["sNa11"][n_pre + n_step - 1])
    fraction_remaining = sNa11_at_step_end / sNa11_at_rest
    assert fraction_remaining >= 0.85, (
        f"Nav1.1 slow gate accumulated too much inactivation at FSI firing "
        f"rates: rest={sNa11_at_rest:.3f}, step end={sNa11_at_step_end:.3f}, "
        f"fraction remaining={fraction_remaining:.3f} (expected ≥ 0.85). "
        "Either τ_scale on _nav11_alpha_sNa needs further slowing, or g_Na "
        "needs an upward retune to compensate."
    )


# ---------------------------------------------------------------------------
# F-I Curve protocol
# ---------------------------------------------------------------------------


def test_fs_fi_curve_rises_within_the_recorded_range(fs_neuron: Neuron) -> None:
    """The F-I curve counts every spike and rises within 100-500 Hz.

    Spikes are counted independently as upward crossings of 0 mV.
    """
    protocol = build_protocol_from_preset(FI_CURVE, FAST_SPIKING_INTERNEURON)
    results = simulate_current_clamp(
        fs_neuron, protocol.stimulus, initial_state=starting_state(fs_neuron)
    )

    fi = analyze_fi(ClampRun(neuron=fs_neuron, protocol=protocol, results=results))

    crossings = [upward_crossings(voltage) for voltage in results["voltage"]]
    assert [point.spike_count for point in fi.points] == crossings
    rates = [rate for rate in fi.mean_firing_rates if rate is not None]
    assert len(rates) >= 5
    assert all(low < high for low, high in zip(rates, rates[1:]))
    assert 100.0 <= rates[0] and rates[-1] <= 500.0


# ---------------------------------------------------------------------------
# Spike detection at very high firing rates
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("current", [40.0, 50.0, 60.0, 80.0, 100.0, 120.0])
def test_fs_every_spike_is_detected_at_very_high_rates(
    fs_neuron: Neuron, current: float
) -> None:
    """Every spike counts when the next upstroke starts within 1 ms of a peak.

    Spikes are counted independently as upward crossings of 0 mV.
    """
    stimulus = current_step(current, pre_ms=10.0, stimulus_ms=50.0, post_ms=20.0)
    result = simulate_current_clamp(
        fs_neuron, stimulus, initial_state=starting_state(fs_neuron)
    )

    crossings = upward_crossings(result["voltage"])
    assert crossings > 20
    assert analyze_aps_from_result(result).spike_count == crossings


@pytest.mark.parametrize(
    "current", [15.0, 20.0, 30.0, 40.0, 60.0, 80.0, 100.0, 105.0, 120.0]
)
def test_fs_threshold_is_not_taken_from_the_ahp_rebound(
    fs_neuron: Neuron, current: float
) -> None:
    """Each spike after the first has its threshold at the upstroke.

    The injected current speeds the rebound from the AHP (about -80 mV) past
    the dV/dt threshold before the upstroke begins near -42 mV. From about
    27 uA/cm2 dV/dt stays above it from the rebound to the peak, and from about
    105 uA/cm2 it no longer dips before the upstroke but only levels off.
    """
    stimulus = current_step(current, pre_ms=10.0, stimulus_ms=50.0, post_ms=20.0)
    result = simulate_current_clamp(
        fs_neuron, stimulus, initial_state=starting_state(fs_neuron)
    )

    later = analyze_aps_from_result(result).spikes[1:]
    assert len(later) > 5
    assert all(-46.0 < spike.threshold_voltage < -36.0 for spike in later)
    assert all(spike.rise_time < 0.6 for spike in later)


def test_fs_threshold_changes_smoothly_with_current(fs_neuron: Neuron) -> None:
    """First- and last-spike threshold and rise time have no jumps with current.

    The range spans the current at which charging alone exceeds the dV/dt
    threshold (20 uA/cm2). One sample of the first upstroke covers about 3 mV at
    the top. A threshold taken from the AHP rebound would lengthen the rise time
    by about 0.5 ms.
    """
    protocol = CurrentStepProtocol(
        sampling_frequency=SIM_SAMPLING_FREQ,
        pre_stimulus_duration=10.0,
        stimulus_duration=50.0,
        post_stimulus_duration=20.0,
        min_stimulus=15.0,
        max_stimulus=120.0,
        stimulus_step=2.5,
    )
    results = simulate_current_clamp(
        fs_neuron, protocol.stimulus, initial_state=starting_state(fs_neuron)
    )

    trains = [
        [s for s in analyze_aps_from_result(sweep).spikes if s.peak_time < 60.0]
        for sweep in results
    ]

    for position in (0, -1):
        thresholds = [train[position].threshold_voltage for train in trains]
        rise_times = [train[position].rise_time for train in trains]
        assert all(-46.0 < threshold < -36.0 for threshold in thresholds)
        assert np.abs(np.diff(thresholds)).max() < 4.0
        assert np.abs(np.diff(rise_times)).max() < 0.1


@pytest.mark.parametrize("current", [20.0, 30.0, 50.0, 80.0])
def test_fs_threshold_tolerates_slight_recording_noise(
    fs_neuron: Neuron, current: float
) -> None:
    """Noise of 0.05 mV moves the median threshold by less than 1 mV.

    No single threshold moves into the rebound from the AHP either.
    """
    stimulus = current_step(current, pre_ms=10.0, stimulus_ms=50.0, post_ms=20.0)
    result = simulate_current_clamp(
        fs_neuron, stimulus, initial_state=starting_state(fs_neuron)
    )
    clean = analyze_aps_from_result(result)
    clean_median = np.median([s.threshold_voltage for s in clean.spikes])

    for seed in range(10):
        noise = np.random.default_rng(seed).normal(0.0, 0.05, len(result["voltage"]))
        noisy = analyze_aps(result["time"], result["voltage"] + noise)
        thresholds = [s.threshold_voltage for s in noisy.spikes]

        assert noisy.spike_count == clean.spike_count
        assert np.median(thresholds) == pytest.approx(clean_median, abs=1.0)
        assert min(thresholds) > -55.0


def test_fs_threshold_is_not_taken_from_the_step_edge(fs_neuron: Neuron) -> None:
    """The first spike of a strong step has a physiological threshold.

    The current charges the membrane at 30 mV/ms, so the step edge alone exceeds
    the dV/dt threshold of 20 mV/ms at the resting potential (-73 mV), well
    before the upstroke.
    """
    stimulus = current_step(30.0, pre_ms=10.0, stimulus_ms=5.0, post_ms=20.0)
    result = simulate_current_clamp(
        fs_neuron, stimulus, initial_state=starting_state(fs_neuron)
    )

    spike = analyze_aps_from_result(result).spikes[0]
    assert -55.0 < spike.threshold_voltage < -40.0
    assert spike.rise_time < 1.0
