"""Behavior-focused unit tests for the analysis-formatting helpers.

These tests cover edge cases and documented invariants that the e2e suite
(``tests/e2e/``) and integration tests (``tests/integration/``) cannot catch:
em-dash and asterisk display conventions, branch selection between F-I and
hyperpolarization analysis, the empty data of a run an analysis rejects, and
the duty-cycle invariant that silent CC sweeps still count toward the
denominator.

Tests that would only re-state implementation details (exact dict key sets,
pure pass-through serializers) live in the e2e suite by virtue of the UI
consuming the same dicts.
"""

import dataclasses
import os
from typing import cast

import numpy as np
import pytest

from neuroclamp import (
    ClampRun,
    SimulationResult,
    analyze_impedance,
    build_current_protocol,
    build_voltage_protocol,
)
from neuroclamp.analysis.ap_metrics import APAnalysisResult, SpikeMetrics
from neuroclamp.analysis.burst_metrics import BurstAnalysisResult
from neuroclamp.analysis.calcium_transients import CalciumTransient
from neuroclamp.constants import (
    CHIRP_PROTOCOL,
    CURRENT_CLAMP,
    INACTIVATION_PROTOCOL,
    RAMP_PROTOCOL,
    STEP_PROTOCOL,
    VOLTAGE_CLAMP,
)
from neuroclamp.presets import make_squid_giant_axon
from tests._cc_runs import make_cc_run, make_cc_step_protocol
from tests._vc_runs import make_vc_run

# Reflex's metaclass and instance guards both require a testing environment.
os.environ.setdefault("PYTEST_CURRENT_TEST", "test_simulation_helpers.py::setup")
pytest.importorskip("reflex")

from neuroclamp_ui.state._analysis_format import (  # noqa: E402
    _build_phase_plane_data,
    _compute_burst_data,
    _compute_cc_multi_sweep_analysis,
    _compute_cc_single_sweep_analysis,
    _compute_gv_data,
    _compute_impedance_data,
    _compute_inactivation_data,
    _compute_iv_data,
    _compute_multi_sweep_burst_data,
    _compute_multi_sweep_ca_transient_data,
    _compute_tau_v_data,
    _fmt_optional,
    _format_ca_transient_dict,
    _serialize_burst_summary,
    _single_sweep_rheobase,
)
from neuroclamp_ui.sweep import Sweep  # noqa: E402

# ---------------------------------------------------------------------------
# Fixture helpers
# ---------------------------------------------------------------------------


def _make_spike(index: int = 0) -> SpikeMetrics:
    """Return a :class:`SpikeMetrics` with plausible defaults.

    Args:
        index: Spike index (also used as the spike's peak time in ms).

    Returns:
        A :class:`SpikeMetrics` populated with values valid for AP analysis.
    """
    return SpikeMetrics(
        index=index,
        threshold_voltage=-50.0,
        threshold_time=0.0,
        upstroke_start_time=0.0,
        peak_voltage=30.0,
        peak_time=float(index),
        rise_time=0.5,
        half_width=1.0,
        ahp_depth=-70.0,
    )


def _make_ap_result(spikes: list[SpikeMetrics]) -> APAnalysisResult:
    """Return an :class:`APAnalysisResult` derived from *spikes*.

    Args:
        spikes: Per-spike metrics in chronological order.

    Returns:
        A populated :class:`APAnalysisResult` whose ``isis`` are computed
        from consecutive ``peak_time`` values.
    """
    isis = [
        spikes[i + 1].peak_time - spikes[i].peak_time for i in range(len(spikes) - 1)
    ]
    return APAnalysisResult(
        spike_count=len(spikes),
        spikes=spikes,
        isis=isis,
        mean_threshold_voltage=-50.0 if spikes else None,
        mean_peak_voltage=30.0 if spikes else None,
        mean_rise_time=0.5 if spikes else None,
        mean_half_width=1.0 if spikes else None,
        mean_ahp_depth=-70.0 if spikes else None,
        mean_isi=float(np.mean(isis)) if isis else None,
        firing_rate=(1000.0 / float(np.mean(isis))) if isis else None,
    )


def _make_transient(
    *,
    decay_tau: float | None = 30.0,
    decay_fit_converged: bool = True,
) -> CalciumTransient:
    """Return a :class:`CalciumTransient` with plausible defaults.

    Args:
        decay_tau: Decay time constant in ms, or None when both fit and
            fallback failed.
        decay_fit_converged: Whether ``curve_fit`` converged.

    Returns:
        A :class:`CalciumTransient`.
    """
    return CalciumTransient(
        index=0,
        onset_time=100.0,
        peak_time=110.0,
        peak_concentration=0.5,
        baseline_concentration=0.05,
        amplitude=0.45,
        time_to_peak=10.0,
        decay_tau=decay_tau,
        decay_fit_converged=decay_fit_converged,
    )


def _make_cc_sweep(
    *,
    label: str = "0.0 µA/cm²",
    n_points: int = 4000,
    duration_ms: float = 200.0,
    spikes_at: list[float] | None = None,
) -> Sweep:
    """Return a synthetic CC sweep, optionally with triangular spikes.

    Args:
        label: Sweep label.
        n_points: Number of samples (default 4000 → dt=0.05 ms, fine enough
            for :func:`analyze_aps` to resolve the synthetic spikes).
        duration_ms: Total recording duration in ms.
        spikes_at: Spike peak times in ms; each spike is a 2 ms-wide triangle
            rising from -70 to +30 mV so :func:`analyze_aps` detects it.

    Returns:
        A populated :class:`Sweep` in ``CURRENT_CLAMP`` mode.
    """
    time = np.linspace(0.0, duration_ms, n_points)
    voltage = np.full(n_points, -65.0)
    if spikes_at:
        for t_peak in spikes_at:
            mask = np.abs(time - t_peak) < 1.0
            voltage[mask] = -70.0 + (1.0 - np.abs(time[mask] - t_peak)) * 100.0
    dvdt = np.gradient(voltage, time)
    return Sweep(
        label=label,
        color="#000000",
        time=time.tolist(),
        voltage=voltage.tolist(),
        dvdt=dvdt.tolist(),
        total_current=[0.0] * n_points,
        stimulus=[0.0] * n_points,
        clamp_mode=CURRENT_CLAMP,
    )


def _make_vc_sweep(label: str = "0 mV") -> Sweep:
    """Return a synthetic VC sweep with a small inward peak then steady state.

    Args:
        label: Sweep label.

    Returns:
        A populated :class:`Sweep` in ``VOLTAGE_CLAMP`` mode, with zero
        current before 10 ms, a peak inward current from 10 to 25 ms and a
        steady state from 25 to 60 ms.
    """
    n = 200
    time = np.linspace(0.0, 100.0, n)
    total = np.zeros(n)
    total[(time >= 10.0) & (time < 25.0)] = -10.0
    total[(time >= 25.0) & (time < 60.0)] = 1.0
    return Sweep(
        label=label,
        color="#000000",
        time=time.tolist(),
        voltage=[0.0] * n,
        dvdt=[],
        total_current=total.tolist(),
        stimulus=[0.0] * n,
        clamp_mode=VOLTAGE_CLAMP,
    )


# ---------------------------------------------------------------------------
# _fmt_optional — UI display convention
# ---------------------------------------------------------------------------


def test_fmt_optional_none_returns_em_dash() -> None:
    """Missing values render as a literal em-dash for the UI."""
    assert _fmt_optional(None, ".1f") == "—"


def test_fmt_optional_float_uses_format_spec() -> None:
    """A finite value is rendered using the supplied format spec."""
    assert _fmt_optional(1.2345, ".2f") == "1.23"


# ---------------------------------------------------------------------------
# Calcium-transient decay-fit display marker
# ---------------------------------------------------------------------------


def test_format_ca_transient_dict_converged_decay_has_no_marker() -> None:
    """A converged decay-fit renders the τ value without any suffix."""
    out = _format_ca_transient_dict(0, _make_transient(decay_fit_converged=True))
    assert out["decay_tau"] == "30.0"


def test_format_ca_transient_dict_non_converged_marks_with_asterisk() -> None:
    """Non-converged decay-fits are flagged with a trailing ``*`` for the user."""
    out = _format_ca_transient_dict(0, _make_transient(decay_fit_converged=False))
    assert out["decay_tau"] == "30.0*"


def test_format_ca_transient_dict_none_tau_is_em_dash() -> None:
    """A transient whose decay-fit failed entirely renders as an em-dash."""
    out = _format_ca_transient_dict(0, _make_transient(decay_tau=None))
    assert out["decay_tau"] == "—"


# ---------------------------------------------------------------------------
# Burst summary always-on invariant
# ---------------------------------------------------------------------------


def test_serialize_burst_summary_always_emits_threshold_and_method() -> None:
    """The summary surfaces the threshold + method even when no bursts exist.

    The UI relies on this so it can show *which* threshold the analyzer
    applied and how it was chosen, even on traces where zero bursts were
    detected.
    """
    result = BurstAnalysisResult(
        burst_count=0,
        bursts=[],
        unburst_spike_count=0,
        mean_spikes_per_burst=None,
        mean_intra_burst_frequency=None,
        mean_inter_burst_interval=None,
        duty_cycle=None,
        isi_threshold=12.0,
        threshold_method="default-fixed",
    )
    out = _serialize_burst_summary(result)
    assert out["isi_threshold_ms"] == "12.0"
    assert out["threshold_method"] == "default-fixed"


# ---------------------------------------------------------------------------
# _compute_burst_data — guards and always-emit-summary invariant
# ---------------------------------------------------------------------------


def test_compute_burst_data_returns_empty_for_short_train() -> None:
    """Fewer than 2 spikes yields ``([], {})`` so the UI can hide the panel."""
    run = make_cc_run(make_cc_step_protocol(2.0, 2.0, 0.0), [[50.0]])
    metrics, summary = _compute_burst_data(run)
    assert metrics == []
    assert summary == {}


def test_compute_burst_data_emits_summary_even_without_bursts() -> None:
    """≥2 spikes always emits a summary so the UI can show the threshold.

    Spikes are spaced 80 ms apart — well outside the tight-cluster
    intra-burst cap — so the grouper assigns no bursts.  The summary still
    has to surface the threshold and method that were applied.
    """
    run = make_cc_run(make_cc_step_protocol(2.0, 2.0, 0.0), [[20.0, 100.0, 180.0]])
    metrics, summary = _compute_burst_data(run)
    assert metrics == []
    assert summary["burst_count"] == "0"
    assert summary["threshold_method"]
    assert summary["isi_threshold_ms"]


# ---------------------------------------------------------------------------
# _compute_multi_sweep_burst_data — pooling and duty-cycle denominator
# ---------------------------------------------------------------------------

_BURST = [20.0, 22.0, 24.0, 26.0, 28.0]


def test_compute_multi_sweep_burst_data_numbers_sweeps_from_one() -> None:
    """Pooled bursts carry the 1-based index of the sweep they came from."""
    run = make_cc_run(make_cc_step_protocol(0.0, 1.0, 1.0), [[], _BURST])
    metrics, summary = _compute_multi_sweep_burst_data(run)
    assert [m["sweep_index"] for m in metrics] == [2]
    assert summary["burst_count"] == "1"


def test_compute_multi_sweep_burst_data_without_spikes_is_empty() -> None:
    """A family in which no sweep fires twice gives no burst data."""
    run = make_cc_run(make_cc_step_protocol(0.0, 1.0, 1.0), [[], [50.0]])
    assert _compute_multi_sweep_burst_data(run) == ([], {})


def test_compute_multi_sweep_burst_data_labels_mixed_threshold_methods() -> None:
    """Sweeps that set their ISI threshold differently get a "mixed" label.

    Seven 3-spike bursts every 25 ms give an ISI histogram the threshold is
    estimated from, while one short burst falls back to the fixed threshold.
    The shown threshold is the median of the two, and the inter-burst
    intervals are measured within the first sweep only.
    """
    train = [5.0 + 25.0 * k + 3.0 * j for k in range(7) for j in range(3)]
    run = make_cc_run(make_cc_step_protocol(0.0, 1.0, 1.0), [train, [20.0, 22.0, 24.0]])
    _, summary = _compute_multi_sweep_burst_data(run)
    assert summary["threshold_method"] == (
        "mixed: auto-histogram 1/2, default-fixed 1/2"
    )
    assert summary["burst_count"] == "8"
    assert summary["mean_inter_burst_interval"] == "19.0"


def test_compute_multi_sweep_burst_data_duty_cycle_includes_silent_sweeps() -> None:
    """Sweeps with <2 spikes still count toward the duty-cycle denominator.

    A silent sweep contributes zero burst time but its full window length
    must enlarge the denominator — otherwise a 10-sweep run where 2 fire
    would report duty cycle as a fraction of those 2 sweeps' duration,
    overstating the active-burst time.
    """
    pair = make_cc_run(make_cc_step_protocol(0.0, 1.0, 1.0), [_BURST, []])
    both = make_cc_run(make_cc_step_protocol(0.0, 1.0, 1.0), [_BURST, _BURST])
    _, pair_summary = _compute_multi_sweep_burst_data(pair)
    _, both_summary = _compute_multi_sweep_burst_data(both)
    assert float(pair_summary["duty_cycle"]) > 0.0
    assert float(pair_summary["duty_cycle"]) == pytest.approx(
        float(both_summary["duty_cycle"]) / 2, abs=1e-3
    )


# ---------------------------------------------------------------------------
# _build_phase_plane_data — VC filter + empty-dict contract
# ---------------------------------------------------------------------------


def test_build_phase_plane_data_filters_vc_and_empty_dvdt() -> None:
    """VC sweeps and CC sweeps with empty dV/dt are dropped from the output."""
    cc_with_dvdt = _make_cc_sweep(spikes_at=[40.0, 50.0])
    cc_empty_dvdt = _make_cc_sweep().model_copy(update={"dvdt": np.empty(0)})
    out = _build_phase_plane_data([_make_vc_sweep(), cc_with_dvdt, cc_empty_dvdt])
    assert len(out["sweeps"]) == 1
    assert out["sweeps"][0]["label"] == cc_with_dvdt.label


def test_build_phase_plane_data_carries_sweep_traces() -> None:
    """Each phase-plane entry carries its sweep's voltage and dV/dt."""
    sweep = _make_cc_sweep(spikes_at=[40.0])
    out = _build_phase_plane_data([sweep])
    entry = out["sweeps"][0]
    np.testing.assert_array_equal(entry["voltage"], sweep.voltage)
    np.testing.assert_array_equal(entry["dvdt"], sweep.dvdt)


# ---------------------------------------------------------------------------
# _compute_multi_sweep_ca_transient_data — sweeps without calcium
# ---------------------------------------------------------------------------


def test_compute_multi_sweep_ca_transient_data_skips_sweeps_without_ca() -> None:
    """Sweeps with no ``ca_i`` trace, or an empty one, yield no metrics."""
    no_ca = _make_cc_sweep()
    empty_ca = _make_cc_sweep().model_copy(
        update={"channel_gating": {"ca_i": np.empty(0)}}
    )
    assert _compute_multi_sweep_ca_transient_data([no_ca, empty_ca]) == ([], {})


def test_build_phase_plane_data_returns_empty_when_no_eligible() -> None:
    """Only-VC sweeps return ``{}`` rather than ``{"sweeps": []}``.

    The consumer in ``AnalysisState`` distinguishes "no data" from "data
    with zero sweeps" via this contract — emitting an empty list would
    cause the panel to render an empty plot instead of being hidden.
    """
    assert _build_phase_plane_data([_make_vc_sweep()]) == {}


def test_compute_impedance_data_of_a_chirp_filling_the_sweep() -> None:
    """A 0 ms chirp is analyzed from its start to the end of the sweep.

    The membrane is a pure 10 kΩ·cm² resistor, so the profile is flat at
    that value with no resonance.
    """
    chirp = build_current_protocol(
        CHIRP_PROTOCOL,
        pre_stimulus_duration=100.0,
        stimulus_duration=0.0,
        post_stimulus_duration=2000.0,
        amplitude=0.5,
        start_frequency=1.0,
        end_frequency=20.0,
    )
    time = chirp.time_ms
    results = np.zeros((1, len(time)), dtype=[("time", "f8"), ("voltage", "f8")])
    results["time"] = time
    results["voltage"] = -65.0 + 10.0 * chirp.stimulus
    run = ClampRun(
        neuron=make_squid_giant_axon(),
        protocol=chirp,
        results=cast("SimulationResult", results),
    )
    data = _compute_impedance_data(run)
    assert "unavailable_reason" not in data
    assert data["units"] == "kΩ·cm²"
    assert data["magnitude"] == pytest.approx([10.0] * len(data["magnitude"]), rel=0.05)
    assert data["resonance_frequency"] == "—"


def test_compute_impedance_data_reports_why_a_chirp_has_no_profile() -> None:
    """A chirp run the analysis refuses gives the analysis's reason as it is."""
    chirp = build_current_protocol(
        CHIRP_PROTOCOL,
        pre_stimulus_duration=0.0,
        stimulus_duration=1000.0,
        post_stimulus_duration=0.0,
        amplitude=0.5,
        start_frequency=1.0,
        end_frequency=100.0,
    )
    run = make_cc_run(chirp, [list(np.arange(2.0, 1000.0, 20.0))])

    data = _compute_impedance_data(run)

    with pytest.raises(ValueError) as excinfo:
        analyze_impedance(run)
    assert data == {"unavailable_reason": str(excinfo.value)}
    assert data["unavailable_reason"].startswith("The cell fires throughout the chirp")


def test_compute_impedance_data_reports_a_chirp_without_amplitude() -> None:
    """A chirp of zero amplitude gets its own reason, not a generic message."""
    chirp = build_current_protocol(
        CHIRP_PROTOCOL,
        pre_stimulus_duration=0.0,
        stimulus_duration=1000.0,
        post_stimulus_duration=0.0,
        amplitude=0.0,
        start_frequency=1.0,
        end_frequency=100.0,
    )
    run = make_cc_run(chirp, [[]])

    data = _compute_impedance_data(run)

    assert list(data) == ["unavailable_reason"]
    assert "injects no varying current" in data["unavailable_reason"]


def test_compute_impedance_data_is_empty_for_a_run_without_a_chirp() -> None:
    """Only a chirp run has an impedance profile; other runs give no data."""
    run = make_cc_run(make_cc_step_protocol(2.0, 2.0, 0.0), [[]])
    assert _compute_impedance_data(run) == {}


# ---------------------------------------------------------------------------
# _compute_cc_multi_sweep_analysis — branch selection and rejected runs
# ---------------------------------------------------------------------------


def test_compute_cc_multi_sweep_hyperpolarizing_returns_hyp_data() -> None:
    """All-negative current steps trigger the sag/rebound branch, not F-I."""
    run = make_cc_run(make_cc_step_protocol(-0.4, -0.2, 0.1), [[], [], []])
    data = _compute_cc_multi_sweep_analysis(run)
    assert data.fi_data == {}
    assert data.hyperpolarization_data["current_steps"] == pytest.approx(
        [-0.4, -0.3, -0.2]
    )
    assert "sag_amplitudes" in data.hyperpolarization_data
    # The traces are flat, so no step has a deflection to take a ratio of.
    assert data.hyperpolarization_data["sag_ratios"] == [None, None, None]


def test_compute_cc_multi_sweep_hyperpolarizing_rebound_has_no_rheobase() -> None:
    """Rebound spikes after negative steps show an em-dash for the rheobase."""
    run = make_cc_run(make_cc_step_protocol(-0.4, -0.2, 0.1), [[120.0], [], []])
    data = _compute_cc_multi_sweep_analysis(run)
    assert data.ap_summary["spike_count"] == "1"
    assert data.ap_summary["rheobase"] == "—"
    assert data.ap_summary["fi_slope"] == "—"


def test_compute_cc_multi_sweep_rejected_hyperpolarizing_has_no_rheobase() -> None:
    """A rejected sag analysis with spikes still shows an em-dash rheobase."""
    protocol = make_cc_step_protocol(-0.4, -0.2, 0.1, stimulus_duration=0.0)
    data = _compute_cc_multi_sweep_analysis(make_cc_run(protocol, [[120.0], [], []]))
    assert data.hyperpolarization_data == {}
    assert data.ap_summary["rheobase"] == "—"


def test_compute_cc_multi_sweep_step_without_duration_has_no_fi_data() -> None:
    """A family whose step has no duration has no F-I curve and no rheobase."""
    protocol = make_cc_step_protocol(0.0, 2.0, 1.0, stimulus_duration=0.0)
    run = make_cc_run(protocol, [[40.0], [40.0, 60.0], [30.0, 60.0]])
    data = _compute_cc_multi_sweep_analysis(run)
    assert data.fi_data == {}
    assert data.hyperpolarization_data == {}
    assert data.ap_summary["rheobase"] == "—"
    assert data.ap_summary["fi_slope"] == "—"


def test_compute_cc_multi_sweep_hyperpolarizing_step_without_duration() -> None:
    """An all-negative family whose step has no duration has no sag data."""
    protocol = make_cc_step_protocol(-0.4, -0.2, 0.1, stimulus_duration=0.0)
    data = _compute_cc_multi_sweep_analysis(make_cc_run(protocol, [[], [], []]))
    assert data.hyperpolarization_data == {}
    assert data.fi_data == {}


def test_compute_cc_multi_sweep_shows_rheobase_of_first_firing_step() -> None:
    """The rheobase is the weakest step that fires during the stimulus."""
    run = make_cc_run(make_cc_step_protocol(0.0, 2.0, 1.0), [[], [40.0], [30.0, 60.0]])
    data = _compute_cc_multi_sweep_analysis(run)
    assert data.ap_summary["rheobase"] == "1.00"
    assert data.fi_data["current_steps"] == pytest.approx([0.0, 1.0, 2.0])


def test_compute_cc_multi_sweep_spontaneous_firing_has_no_rheobase() -> None:
    """A neuron that fires before the stimulus shows an em-dash for rheobase."""
    run = make_cc_run(
        make_cc_step_protocol(0.0, 2.0, 1.0),
        [[5.0], [5.0, 40.0], [5.0, 30.0, 60.0]],
    )
    data = _compute_cc_multi_sweep_analysis(run)
    assert data.ap_summary["rheobase"] == "—"


def test_compute_cc_multi_sweep_shows_the_fi_slope() -> None:
    """Firing at 50 and 100 Hz one µA/cm² apart gives 50 Hz/(µA/cm²)."""
    run = make_cc_run(
        make_cc_step_protocol(0.0, 2.0, 1.0),
        [[], list(np.arange(15.0, 110.0, 20.0)), list(np.arange(15.0, 110.0, 10.0))],
    )
    data = _compute_cc_multi_sweep_analysis(run)
    assert data.ap_summary["fi_slope"] == "50.0"
    fit = data.fi_data["slope_fit"]
    assert fit["currents"] == pytest.approx([1.0, 2.0])
    assert fit["rates"] == pytest.approx([50.0, 100.0], rel=1e-3)


def test_compute_cc_multi_sweep_with_one_firing_step_has_no_fi_slope() -> None:
    """One step with a rate gives an em-dash and no line, but still an F-I curve."""
    run = make_cc_run(make_cc_step_protocol(0.0, 2.0, 1.0), [[], [40.0], [30.0, 60.0]])
    data = _compute_cc_multi_sweep_analysis(run)
    assert data.ap_summary["fi_slope"] == "—"
    assert data.fi_data["slope_fit"] == {}


def test_compute_cc_multi_sweep_labels_sfa_curves_with_step_levels() -> None:
    """Each sweep with two or more spikes gives an SFA curve named by its step."""
    run = make_cc_run(
        make_cc_step_protocol(0.0, 2.0, 1.0), [[40.0], [30.0, 60.0], [20.0, 30.0, 50.0]]
    )
    curves = _compute_cc_multi_sweep_analysis(run).sfa_data["curves"]
    assert [c["label"] for c in curves] == ["1.0 µA/cm²", "2.0 µA/cm²"]
    assert curves[1]["spike_indices"] == [0, 1]
    assert curves[1]["instantaneous_frequencies"] == pytest.approx([100.0, 50.0])
    assert curves[1]["adaptation_index"] == pytest.approx(0.5)


def test_compute_cc_multi_sweep_without_spikes_has_empty_summary() -> None:
    """A silent family shows no spike rows, summary or SFA, but an F-I curve."""
    run = make_cc_run(make_cc_step_protocol(0.0, 2.0, 1.0), [[], [], []])
    data = _compute_cc_multi_sweep_analysis(run)
    assert data.ap_metrics == []
    assert data.ap_summary == {}
    assert data.sfa_data == {}
    assert data.fi_data["mean_firing_rates"] == [None, None, None]


def _spikes_at(threshold_times: list[float]) -> APAnalysisResult:
    """Build a spike analysis with spikes crossing threshold at chosen times.

    Args:
        threshold_times: Threshold time of each spike (ms).

    Returns:
        The spike analysis.
    """
    return _make_ap_result(
        [
            dataclasses.replace(
                _make_spike(i),
                threshold_time=t,
                upstroke_start_time=t,
                peak_time=t + 0.5,
            )
            for i, t in enumerate(threshold_times)
        ]
    )


def _single_step_run() -> ClampRun:
    """Build a one-sweep run of a 2 µA/cm² step from 10 to 90 ms.

    Returns:
        The run, whose sweep has no spikes.
    """
    return make_cc_run(make_cc_step_protocol(2.0, 2.0, 0.0), [[]])


def test_single_sweep_rheobase_bounds_the_step_from_above() -> None:
    """A sweep that fires during its step puts the rheobase at or below the step."""
    assert _single_sweep_rheobase(_single_step_run(), _spikes_at([30.0])) == "≤ 2.00"


def test_single_sweep_rheobase_is_a_dash_without_spikes() -> None:
    """A silent sweep gives no rheobase."""
    assert _single_sweep_rheobase(_single_step_run(), _spikes_at([])) == "—"


def test_single_sweep_rheobase_is_a_dash_for_spontaneous_firing() -> None:
    """A sweep that fires before its step shows a neuron with no rheobase."""
    assert _single_sweep_rheobase(_single_step_run(), _spikes_at([5.0, 30.0])) == "—"


def test_single_sweep_rheobase_is_a_dash_without_a_step() -> None:
    """A ramp that fires bounds no rheobase, since it has no step level."""
    ramp = build_current_protocol(
        RAMP_PROTOCOL, pre_stimulus_duration=10.0, stimulus_duration=80.0
    )
    run = make_cc_run(ramp, [[]])
    assert _single_sweep_rheobase(run, _spikes_at([30.0])) == "—"


def test_compute_cc_single_sweep_gives_a_full_summary() -> None:
    """A single sweep reports every summary key, its SFA curve and rheobase."""
    run = make_cc_run(make_cc_step_protocol(2.0, 2.0, 0.0), [[20.0, 30.0, 50.0]])
    data = _compute_cc_single_sweep_analysis(run)
    assert data.ap_summary["spike_count"] == "3"
    assert data.ap_summary["mean_isi"] == "15.0"
    assert data.ap_summary["adaptation_index"] == "0.50"
    assert data.ap_summary["rheobase"] == "≤ 2.00"
    assert [c["label"] for c in data.sfa_data["curves"]] == [""]
    assert data.fi_data == {}


# ---------------------------------------------------------------------------
# Voltage-clamp analysis data — runs the analyses reject
# ---------------------------------------------------------------------------


def _flat_inward(time: np.ndarray, level: float) -> np.ndarray:
    """Give every sweep a constant inward current.

    Args:
        time: Time axis in ms.
        level: The sweep's level; unused.

    Returns:
        Current of -1 µA/cm² throughout.
    """
    return np.full_like(time, -1.0)


def test_inactivation_run_gives_only_inactivation_data() -> None:
    """An Inactivation run gives h∞ data and no I-V, G-V or τ-V data."""
    protocol = build_voltage_protocol(
        INACTIVATION_PROTOCOL,
        min_stimulus=-100.0,
        max_stimulus=-40.0,
        stimulus_step=20.0,
    )
    run = make_vc_run(protocol, _flat_inward)

    assert _compute_iv_data(run) == {}
    assert _compute_gv_data(run) == {}
    assert _compute_tau_v_data(run) == {}
    assert _compute_inactivation_data(run) != {}


def test_step_shorter_than_one_millisecond_gives_no_iv_data() -> None:
    """A step too short to reach a steady state gives no I-V data."""
    protocol = build_voltage_protocol(
        STEP_PROTOCOL,
        stimulus_duration=0.5,
        min_stimulus=-40.0,
        max_stimulus=0.0,
        stimulus_step=20.0,
    )
    run = make_vc_run(protocol, _flat_inward)

    assert _compute_iv_data(run) == {}
    assert _compute_gv_data(run) == {}
    assert _compute_tau_v_data(run) == {}


def test_single_sweep_rheobase_ignores_rebound_spikes() -> None:
    """Spikes after the step ends do not bound the rheobase."""
    assert _single_sweep_rheobase(_single_step_run(), _spikes_at([95.0])) == "—"
