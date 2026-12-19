"""Tests of the agent analysis tools on synthetic runs (no simulation runs)."""

from collections.abc import Callable, Iterator
from typing import Any

import numpy as np
import pytest

from neuroclamp import analyze_aps_from_result
from neuroclamp.constants import INACTIVATION_PROTOCOL, VOLTAGE_CLAMP
from neuroclamp_agent import (
    ToolError,
    ap_metrics,
    burst_metrics,
    default_registry,
    fi_curve,
    gv_curve,
    hyperpolarization,
    impedance,
    inactivation,
    iv_curve,
    membrane_test,
    passive_properties,
    sfa,
    to_jsonable,
    trace_summary,
)
from tests._agent_runs import DT_MS, store_run

#: Samples in a synthetic 130 ms sweep.
_SAMPLES = int(130 / DT_MS)

_SPIKING_TOOLS: list[Callable[..., Any]] = [ap_metrics, sfa, burst_metrics]


@pytest.fixture(autouse=True)
def _empty_registry() -> Iterator[None]:
    """Give each test an empty run registry.

    Yields:
        Nothing.
    """
    default_registry().clear()
    yield
    default_registry().clear()


def _spike_train(peak_times_ms: list[float]) -> np.ndarray:
    """Build a voltage trace at -65 mV with a 1 ms spike at each given time.

    Args:
        peak_times_ms: Times of the spike peaks in ms.

    Returns:
        The voltage in mV.
    """
    time = np.arange(_SAMPLES) * DT_MS
    voltage = np.full(_SAMPLES, -65.0)
    for peak in peak_times_ms:
        rising = (time >= peak - 0.5) & (time < peak)
        voltage[rising] = -65.0 + 95.0 * (time[rising] - (peak - 0.5)) / 0.5
        falling = (time >= peak) & (time < peak + 0.5)
        voltage[falling] = 30.0 - 105.0 * (time[falling] - peak) / 0.5
        trough = (time >= peak + 0.5) & (time < peak + 3.0)
        voltage[trough] = -70.0 + 2.0 * (time[trough] - (peak + 0.5))
    return voltage


#: Spike peaks whose intervals lengthen from 5 to 25 ms.
_ADAPTING = [20.0, 25.0, 35.0, 50.0, 70.0, 95.0]


@pytest.mark.parametrize("tool", _SPIKING_TOOLS)
def test_spiking_tools_reject_a_voltage_clamp_run(tool: Callable[..., Any]) -> None:
    """A voltage-clamp run is incompatible and the error names a preset to run.

    Args:
        tool: The analysis tool.
    """
    run_id = store_run([np.zeros(_SAMPLES)], clamp_mode=VOLTAGE_CLAMP)

    error = tool(run_id)

    assert isinstance(error, ToolError)
    assert error.error == "incompatible_run"
    assert "run_current_clamp" in error.message
    assert error.suggested_protocol_presets


@pytest.mark.parametrize("tool", _SPIKING_TOOLS)
def test_spiking_tools_report_a_silent_run(tool: Callable[..., Any]) -> None:
    """A run without spikes gives ``no_spikes``, not empty measurements.

    Args:
        tool: The analysis tool.
    """
    run_id = store_run([np.full(_SAMPLES, -65.0)])

    error = tool(run_id)

    assert isinstance(error, ToolError)
    assert error.error == "no_spikes"
    assert error.suggested_protocol_presets


@pytest.mark.parametrize("tool", _SPIKING_TOOLS)
def test_spiking_tools_report_an_unknown_run(tool: Callable[..., Any]) -> None:
    """A run ID that names no stored run gives ``unknown_run``.

    Args:
        tool: The analysis tool.
    """
    error = tool("missing")

    assert isinstance(error, ToolError)
    assert error.error == "unknown_run"


@pytest.mark.parametrize("tool", _SPIKING_TOOLS)
def test_spiking_tools_reject_a_sweep_outside_the_run(
    tool: Callable[..., Any],
) -> None:
    """A sweep index past the last sweep is out of range.

    Args:
        tool: The analysis tool.
    """
    run_id = store_run([_spike_train(_ADAPTING)], spike_counts=[6])

    error = tool(run_id, sweep=1)

    assert isinstance(error, ToolError)
    assert error.error == "out_of_range"


@pytest.mark.parametrize("tool", _SPIKING_TOOLS)
def test_spiking_tools_reject_a_non_boolean_option(tool: Callable[..., Any]) -> None:
    """``per_sweep`` must be true or false.

    Args:
        tool: The analysis tool.
    """
    run_id = store_run([_spike_train(_ADAPTING)], spike_counts=[6])

    error = tool(run_id, per_sweep="yes")

    assert isinstance(error, ToolError)
    assert error.error == "invalid_argument"


def test_ap_metrics_of_one_sweep_match_the_library() -> None:
    """One sweep's measurements are those of ``analyze_aps_from_result``."""
    run_id = store_run([_spike_train(_ADAPTING)], spike_counts=[6])
    record = default_registry().get(run_id)
    assert record is not None
    expected = analyze_aps_from_result(record.results[0])

    result = ap_metrics(run_id, per_sweep=True)

    assert not isinstance(result, ToolError)
    assert result.spike_count == expected.spike_count == 6
    assert result.mean_peak_mv == pytest.approx(expected.mean_peak_voltage)
    assert result.mean_half_width_ms == pytest.approx(expected.mean_half_width)
    assert result.firing_rate_hz == pytest.approx(expected.firing_rate)
    assert result.per_sweep is not None
    assert result.per_sweep[0].spike_count == 6
    to_jsonable(result)


def test_ap_metrics_pool_sweeps_without_a_firing_rate() -> None:
    """Spikes of several sweeps are pooled, and no single rate is reported."""
    run_id = store_run(
        [_spike_train([20.0]), _spike_train([20.0, 40.0])], spike_counts=[1, 2]
    )

    result = ap_metrics(run_id)

    assert not isinstance(result, ToolError)
    assert result.spike_count == 3
    assert result.sweep_indices == (0, 1)
    assert result.firing_rate_hz is None
    assert result.per_sweep is None


def test_sfa_measures_slowing_on_the_most_spiking_sweep() -> None:
    """Lengthening intervals give a positive adaptation index."""
    run_id = store_run(
        [_spike_train([20.0]), _spike_train(_ADAPTING)], spike_counts=[1, 6]
    )

    result = sfa(run_id, include_frequencies=True)

    assert not isinstance(result, ToolError)
    assert result.selected.sweep_index == 1
    assert result.selected.first_instantaneous_frequency_hz == pytest.approx(200.0)
    assert result.selected.last_instantaneous_frequency_hz == pytest.approx(40.0)
    assert result.selected.adaptation_index == pytest.approx(0.8)
    assert result.instantaneous_frequencies_hz is not None
    assert len(result.instantaneous_frequencies_hz) == 5
    to_jsonable(result)


def test_sfa_reports_a_chosen_sweep_with_one_spike() -> None:
    """A chosen sweep with a single spike has no interval to measure."""
    run_id = store_run(
        [_spike_train([20.0]), _spike_train(_ADAPTING)], spike_counts=[1, 6]
    )

    error = sfa(run_id, sweep=0)

    assert isinstance(error, ToolError)
    assert error.error == "no_spikes"


def test_burst_metrics_find_two_bursts() -> None:
    """Two tight clusters separated by a long gap are two bursts."""
    peaks = [20.0, 24.0, 28.0, 80.0, 84.0, 88.0]
    run_id = store_run([_spike_train(peaks)], spike_counts=[6])

    result = burst_metrics(run_id, isi_threshold_ms=10.0, per_sweep=True)

    assert not isinstance(result, ToolError)
    assert result.selected.burst_count == 2
    assert result.selected.mean_spikes_per_burst == pytest.approx(3.0)
    assert result.selected.burst_start_times_ms == pytest.approx((20.0, 80.0))
    assert result.selected.threshold_method == "user"
    assert result.per_sweep == (result.selected,)
    to_jsonable(result)


@pytest.mark.parametrize("threshold", [0.0, -1.0, True, "5", float("nan")])
def test_burst_metrics_reject_an_invalid_threshold(threshold: Any) -> None:
    """The interval threshold must be a positive number.

    Args:
        threshold: The threshold given.
    """
    run_id = store_run([_spike_train(_ADAPTING)], spike_counts=[6])

    error = burst_metrics(run_id, isi_threshold_ms=threshold)

    assert isinstance(error, ToolError)
    assert error.error == "invalid_argument"


def _rc_step(amplitude_mv: float, tau_ms: float = 10.0) -> np.ndarray:
    """Build the voltage of a passive membrane stepped from -65 mV at 10 ms.

    Args:
        amplitude_mv: Steady-state deflection in mV.
        tau_ms: Membrane time constant in ms.

    Returns:
        The voltage in mV over 130 ms, with the step ending at 110 ms.
    """
    time = np.arange(_SAMPLES) * DT_MS
    voltage = np.full(_SAMPLES, -65.0)
    on = (time >= 10.0) & (time < 110.0)
    voltage[on] = -65.0 + amplitude_mv * (1 - np.exp(-(time[on] - 10.0) / tau_ms))
    return voltage


@pytest.mark.parametrize(
    "kwargs, fragment",
    [
        ({"protocol_type": "Ramp", "levels": [None, None]}, "Step family"),
        ({"levels": [5.0]}, "Step family"),
        ({"levels": [-4.0, -2.0]}, "hyperpolarization"),
    ],
)
def test_fi_curve_rejects_runs_without_a_depolarizing_family(
    kwargs: dict[str, Any], fragment: str
) -> None:
    """An F-I curve needs a Step family with a positive step.

    Args:
        kwargs: How the stored run differs from a two-sweep Step family.
        fragment: Text the error message must contain.
    """
    levels = kwargs.pop("levels")
    run_id = store_run(
        [np.full(_SAMPLES, -65.0)] * len(levels), levels=levels, **kwargs
    )

    error = fi_curve(run_id)

    assert isinstance(error, ToolError)
    assert error.error == "incompatible_run"
    assert fragment in error.message
    assert error.suggested_protocol_presets == ("F-I Curve",)


def test_fi_curve_locates_the_rheobase_between_steps() -> None:
    """The first firing step is the rheobase, bracketed by the silent one."""
    run_id = store_run(
        [
            np.full(_SAMPLES, -65.0),
            _spike_train([30.0, 60.0]),
            _spike_train([20.0, 40.0, 60.0, 80.0]),
        ],
        levels=[0.0, 5.0, 10.0],
        spike_counts=[0, 2, 4],
    )

    result = fi_curve(run_id)

    assert not isinstance(result, ToolError), result
    assert result.rheobase_ua_per_cm2 == 5.0
    assert [p.spike_count for p in result.points] == [0, 2, 4]
    assert result.max_mean_firing_rate_hz == pytest.approx(50.0)
    assert any("between 0 and 5" in note for note in result.notes)
    to_jsonable(result)


def test_fi_curve_without_firing_is_a_result_with_no_rheobase() -> None:
    """A family that never fires has no rheobase and says to inject more."""
    run_id = store_run([np.full(_SAMPLES, -65.0)] * 2, levels=[1.0, 2.0])

    result = fi_curve(run_id)

    assert not isinstance(result, ToolError), result
    assert result.rheobase_ua_per_cm2 is None
    assert any("max_stimulus" in note for note in result.notes)


def test_hyperpolarization_rejects_a_run_without_negative_steps() -> None:
    """Sag needs a hyperpolarizing step."""
    run_id = store_run([np.full(_SAMPLES, -65.0)] * 2, levels=[1.0, 2.0])

    error = hyperpolarization(run_id)

    assert isinstance(error, ToolError)
    assert error.error == "incompatible_run"
    assert error.suggested_protocol_presets == ("Hyperpolarization Steps",)


def test_hyperpolarization_measures_sag_on_negative_steps_only() -> None:
    """A voltage that sags back during the step has a positive sag."""
    time = np.arange(_SAMPLES) * DT_MS
    sagging = _rc_step(-10.0, tau_ms=2.0)
    late = (time >= 30.0) & (time < 110.0)
    sagging[late] += 4.0 * (1 - np.exp(-(time[late] - 30.0) / 10.0))
    run_id = store_run(
        [sagging, _rc_step(-5.0), _rc_step(5.0)], levels=[-2.0, -1.0, 1.0]
    )

    result = hyperpolarization(run_id, per_sweep=True)

    assert not isinstance(result, ToolError), result
    assert result.sweep_count == 2
    assert result.largest_sag.current_ua_per_cm2 == -2.0
    assert result.largest_sag.sag_amplitude_mv == pytest.approx(4.0, abs=0.1)
    assert result.current_at_max_rebound_ua_per_cm2 is None
    assert result.per_sweep is not None
    assert len(result.per_sweep) == 2
    assert any("50 ms" in note for note in result.notes)
    to_jsonable(result)


def test_passive_properties_recover_a_known_rc_membrane() -> None:
    """A 5 mV deflection to -0.5 µA/cm² with τ = 10 ms gives 10 kΩ·cm², 1 µF/cm²."""
    run_id = store_run([_rc_step(-5.0)], levels=[-0.5])

    result = passive_properties(run_id)

    assert not isinstance(result, ToolError), result
    assert result.method == "sweep"
    assert result.sweep_index == 0
    assert result.input_resistance_kohm_cm2 == pytest.approx(10.0, rel=1e-2)
    assert result.time_constant_ms == pytest.approx(10.0, rel=1e-2)
    assert result.capacitance_uf_per_cm2 == pytest.approx(1.0, rel=2e-2)
    assert result.input_resistance_mohm is None
    to_jsonable(result)


def test_passive_properties_choose_the_smallest_silent_step() -> None:
    """The default sweep is the smallest nonzero step that does not fire."""
    run_id = store_run(
        [_rc_step(-10.0), _rc_step(-5.0), _spike_train([50.0])],
        levels=[-1.0, -0.5, 0.5],
        spike_counts=[0, 0, 1],
    )

    result = passive_properties(run_id)

    assert not isinstance(result, ToolError), result
    assert result.sweep_index == 1


@pytest.mark.parametrize(
    "kwargs, sweep",
    [
        ({"params": {"pre_stimulus_duration": 0.0}}, None),
        ({"spike_counts": [1]}, None),
        ({"spike_counts": [1]}, 0),
    ],
)
def test_passive_properties_reject_runs_without_a_passive_step(
    kwargs: dict[str, Any], sweep: int | None
) -> None:
    """A step needs a baseline and must not fire.

    Args:
        kwargs: How the stored run differs from a subthreshold step.
        sweep: The sweep asked for.
    """
    trace = _spike_train([50.0]) if "spike_counts" in kwargs else _rc_step(-5.0)
    run_id = store_run([trace], levels=[-0.5], **kwargs)

    error = passive_properties(run_id, sweep=sweep)

    assert isinstance(error, ToolError)
    assert error.error == "incompatible_run"
    assert "membrane_test" in error.message or "subthreshold" in error.message


def test_membrane_test_reports_a_neuron_without_leak() -> None:
    """A neuron with no passive conductance has no finite input resistance."""
    run_id = store_run([np.full(_SAMPLES, -65.0)])

    error = membrane_test(run_id)

    assert isinstance(error, ToolError)
    assert error.error == "analysis_failed"


def _inward_dips(peaks: list[float]) -> list[np.ndarray]:
    """Build total currents that dip to a given peak during the stimulus.

    Args:
        peaks: Peak current of each sweep in µA/cm².

    Returns:
        One current trace per sweep, zero except at 20 ms.
    """
    currents = []
    for peak in peaks:
        current = np.zeros(_SAMPLES)
        current[int(20.0 / DT_MS)] = peak
        currents.append(current)
    return currents


def _vc_run(
    levels: list[float], peaks: list[float], protocol_type: str = "Step"
) -> str:
    """Store a voltage-clamp run whose currents dip to the given peaks.

    Args:
        levels: Swept voltage of each sweep in mV.
        peaks: Peak current of each sweep in µA/cm².
        protocol_type: Waveform type.

    Returns:
        The run ID.
    """
    return store_run(
        [np.full(_SAMPLES, level) for level in levels],
        clamp_mode=VOLTAGE_CLAMP,
        protocol_type=protocol_type,
        levels=levels,
        currents=_inward_dips(peaks),
    )


@pytest.mark.parametrize("tool", [iv_curve, gv_curve, inactivation])
def test_voltage_clamp_tools_reject_a_current_clamp_run(
    tool: Callable[..., Any],
) -> None:
    """A current-clamp run is incompatible and the error names a preset.

    Args:
        tool: The analysis tool.
    """
    run_id = store_run([np.full(_SAMPLES, -65.0)] * 2, levels=[1.0, 2.0])

    error = tool(run_id)

    assert isinstance(error, ToolError)
    assert error.error == "incompatible_run"
    assert "run_voltage_clamp" in error.message
    assert len(error.suggested_protocol_presets) == 1


@pytest.mark.parametrize("tool", [iv_curve, gv_curve])
def test_step_tools_point_an_inactivation_run_to_the_inactivation_tool(
    tool: Callable[..., Any],
) -> None:
    """The swept voltage of a two-pulse run is the prepulse, not the step.

    Args:
        tool: The analysis tool.
    """
    run_id = _vc_run([-80.0, -60.0], [-1.0, -0.5], INACTIVATION_PROTOCOL)

    error = tool(run_id)

    assert isinstance(error, ToolError)
    assert error.error == "incompatible_run"
    assert "inactivation tool" in error.message


def test_iv_curve_rejects_a_single_step() -> None:
    """One voltage step is not a curve."""
    error = iv_curve(_vc_run([0.0], [-1.0]))

    assert isinstance(error, ToolError)
    assert error.error == "incompatible_run"


def test_iv_curve_finds_the_largest_inward_current() -> None:
    """The most negative peak and its voltage are reported."""
    run_id = _vc_run([-40.0, -20.0, 0.0], [-1.0, -3.0, -2.0])

    result = iv_curve(run_id)

    assert not isinstance(result, ToolError), result
    assert result.largest_inward_current_ua_per_cm2 == -3.0
    assert result.voltage_at_largest_inward_mv == -20.0
    assert [p.voltage_mv for p in result.points] == [-40.0, -20.0, 0.0]
    to_jsonable(result)


def test_iv_curve_without_inward_current_reports_none() -> None:
    """Outward-only currents have no largest inward current."""
    result = iv_curve(_vc_run([-40.0, 0.0], [1.0, 2.0]))

    assert not isinstance(result, ToolError), result
    assert result.largest_inward_current_ua_per_cm2 is None
    assert result.voltage_at_largest_inward_mv is None


def test_gv_curve_needs_a_sodium_channel() -> None:
    """A neuron without a gated Na⁺ channel has no activation curve."""
    error = gv_curve(_vc_run([-40.0, 0.0], [-1.0, -2.0]))

    assert isinstance(error, ToolError)
    assert error.error == "analysis_failed"


def test_inactivation_rejects_a_step_run() -> None:
    """A step family is not a two-pulse protocol."""
    error = inactivation(_vc_run([-80.0, -60.0], [-1.0, -0.5]))

    assert isinstance(error, ToolError)
    assert error.error == "incompatible_run"
    assert error.suggested_protocol_presets == ("Steady-State Inactivation",)


def test_inactivation_fits_a_known_availability_curve() -> None:
    """Peaks that follow h∞ with V½ = -60 mV and k = 7 mV are fitted."""
    levels = [float(v) for v in range(-120, -10, 10)]
    peaks = [-100.0 / (1 + np.exp((v + 60.0) / 7.0)) for v in levels]

    result = inactivation(_vc_run(levels, peaks, INACTIVATION_PROTOCOL), per_sweep=True)

    assert not isinstance(result, ToolError), result
    assert result.fit_converged
    assert result.v_half_mv == pytest.approx(-60.0, abs=0.1)
    assert result.slope_factor_mv == pytest.approx(7.0, abs=0.1)
    assert result.per_sweep is not None
    assert result.per_sweep[0].availability == pytest.approx(1.0)
    to_jsonable(result)


def test_inactivation_without_inward_current_fails() -> None:
    """A test pulse that never draws inward current has no availability."""
    error = inactivation(_vc_run([-80.0, -60.0], [1.0, 1.0], INACTIVATION_PROTOCOL))

    assert isinstance(error, ToolError)
    assert error.error == "analysis_failed"


@pytest.mark.parametrize("clamp_mode", ["Current Clamp", VOLTAGE_CLAMP])
def test_impedance_rejects_a_run_that_is_not_a_chirp(clamp_mode: str) -> None:
    """Only a chirp spans the frequencies that impedance is measured over.

    Args:
        clamp_mode: Clamp mode of the stored Step run.
    """
    run_id = store_run([np.full(_SAMPLES, -65.0)], clamp_mode=clamp_mode)

    error = impedance(run_id)

    assert isinstance(error, ToolError)
    assert error.error == "incompatible_run"
    assert error.suggested_protocol_presets == ("Frequency Response",)


def test_impedance_explains_a_chirp_that_fires_throughout() -> None:
    """A chirp response with spikes everywhere has no analyzable window."""
    peaks = [float(t) for t in range(12, 110, 4)]
    run_id = store_run([_spike_train(peaks)], protocol_type="Chirp")

    error = impedance(run_id)

    assert isinstance(error, ToolError)
    assert error.error == "analysis_failed"
    assert "fired" in error.message or "spike-free" in error.message


def test_trace_summary_thins_a_long_window_but_keeps_the_spike() -> None:
    """The returned samples respect the cap and include the spike peak."""
    run_id = store_run([_spike_train([60.0])], levels=[5.0])

    result = trace_summary(run_id, max_points=50)

    assert not isinstance(result, ToolError), result
    assert result.method == "min-max per bucket"
    assert len(result.time_ms) <= 50
    voltage, stimulus = result.signals
    assert (voltage.name, voltage.unit) == ("voltage", "mV")
    assert (stimulus.name, stimulus.unit) == ("stimulus", "µA/cm²")
    assert max(voltage.values) == pytest.approx(30.0, abs=0.5)
    assert voltage.window_max == pytest.approx(30.0, abs=0.5)
    assert len(voltage.values) == len(result.time_ms)
    to_jsonable(result)


def test_trace_summary_returns_every_sample_of_a_short_window() -> None:
    """A window within the cap is returned whole, clipped to the sweep."""
    run_id = store_run([np.full(_SAMPLES, -65.0)])

    result = trace_summary(run_id, start_ms=129.0, end_ms=500.0)

    assert not isinstance(result, ToolError), result
    assert result.method == "all samples"
    assert result.end_ms == pytest.approx(130.0 - DT_MS)
    assert len(result.time_ms) == result.source_sample_count


def test_trace_summary_of_voltage_clamp_shows_the_current_in_its_unit() -> None:
    """Voltage clamp defaults to the total current and the command in mV."""
    run_id = store_run(
        [np.full(_SAMPLES, -70.0)], clamp_mode=VOLTAGE_CLAMP, levels=[-70.0]
    )

    result = trace_summary(run_id)

    assert not isinstance(result, ToolError), result
    assert [(s.name, s.unit) for s in result.signals] == [
        ("Itotal", "µA/cm²"),
        ("stimulus", "mV"),
    ]


@pytest.mark.parametrize(
    "kwargs, code",
    [
        ({"signals": ["INa"]}, "invalid_argument"),
        ({"signals": "voltage"}, "invalid_argument"),
        ({"signals": ["voltage"] * 5}, "invalid_argument"),
        ({"start_ms": 200.0}, "out_of_range"),
        ({"start_ms": 50.0, "end_ms": 40.0}, "out_of_range"),
        ({"end_ms": float("nan")}, "invalid_argument"),
        ({"max_points": 1}, "out_of_range"),
        ({"max_points": 501}, "out_of_range"),
        ({"max_points": "5"}, "invalid_argument"),
        ({"start_ms": 0.001, "end_ms": 0.002}, "out_of_range"),
        ({"sweep": 1}, "out_of_range"),
    ],
)
def test_trace_summary_rejects_invalid_requests(
    kwargs: dict[str, Any], code: str
) -> None:
    """Unknown signals, empty windows and bad caps give an error.

    Args:
        kwargs: The invalid arguments.
        code: The expected error code.
    """
    run_id = store_run([np.full(_SAMPLES, -65.0)])

    error = trace_summary(run_id, **kwargs)

    assert isinstance(error, ToolError)
    assert error.error == code


def test_trace_summary_lists_the_signals_a_run_has() -> None:
    """An unknown signal name comes back with the valid names."""
    run_id = store_run([np.full(_SAMPLES, -65.0)])

    error = trace_summary(run_id, signals=["INa"])

    assert isinstance(error, ToolError)
    assert set(error.valid_values) == {"voltage", "Itotal", "stimulus"}


def test_trace_summary_keeps_distinct_sample_times_late_in_a_long_sweep() -> None:
    """Times past 1 s keep the resolution of the sample interval."""
    samples = int(2_000 / DT_MS)
    run_id = store_run([np.full(samples, -65.0)])

    result = trace_summary(run_id, start_ms=1_500.0, end_ms=1_503.0)

    assert not isinstance(result, ToolError), result
    assert len(set(result.time_ms)) == len(result.time_ms) == 121
    assert result.time_ms[1] - result.time_ms[0] == pytest.approx(DT_MS)


@pytest.mark.parametrize(
    "tool, clamp_mode, protocol_type, levels",
    [
        (fi_curve, "Current Clamp", "Step", [1.0, 2.0]),
        (hyperpolarization, "Current Clamp", "Step", [-2.0, -1.0]),
        (iv_curve, VOLTAGE_CLAMP, "Step", [-40.0, 0.0]),
        (gv_curve, VOLTAGE_CLAMP, "Step", [-40.0, 0.0]),
        (inactivation, VOLTAGE_CLAMP, INACTIVATION_PROTOCOL, [-80.0, -60.0]),
    ],
)
def test_step_tools_reject_a_step_too_short_to_measure(
    tool: Callable[..., Any], clamp_mode: str, protocol_type: str, levels: list[float]
) -> None:
    """A step without samples in its steady-state window is rejected.

    Args:
        tool: The analysis tool.
        clamp_mode: Clamp mode of the run.
        protocol_type: Waveform type of the run.
        levels: Step level of each sweep.
    """
    run_id = store_run(
        [np.full(_SAMPLES, -65.0)] * len(levels),
        clamp_mode=clamp_mode,
        protocol_type=protocol_type,
        levels=levels,
        params={"stimulus_duration": 0.1},
    )

    error = tool(run_id)

    assert isinstance(error, ToolError)
    assert error.error == "incompatible_run"
    assert "stimulus_duration" in error.message


def test_passive_properties_ignore_a_spike_after_the_step() -> None:
    """A rebound spike after the step leaves the step's passive response usable."""
    trace = _rc_step(-5.0)
    rebound = _spike_train([118.0])
    after = np.arange(_SAMPLES) * DT_MS >= 110.0
    trace[after] = rebound[after]
    run_id = store_run([trace], levels=[-0.5], spike_counts=[1])

    result = passive_properties(run_id)

    assert not isinstance(result, ToolError), result
    assert result.input_resistance_kohm_cm2 == pytest.approx(10.0, rel=1e-2)
