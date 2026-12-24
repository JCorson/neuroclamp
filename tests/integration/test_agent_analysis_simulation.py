"""End-to-end tests of the agent's analysis tools on simulated runs."""

import json
from collections.abc import Callable, Iterator
from typing import Any

import pytest

from neuroclamp import ClampRun
from neuroclamp.analysis import (
    ImpedanceProfile,
    PassiveProperties,
    RunAPAnalysisResult,
    analyze_fi,
    analyze_gv,
    analyze_hyperpolarization,
    analyze_impedance,
    analyze_inactivation,
    analyze_iv,
    analyze_run_aps,
    analyze_run_bursts,
    analyze_run_sfa,
    analyze_tau_v,
    estimate_fi_slope,
    estimate_rheobase,
    result_units,
    run_membrane_test,
)
from neuroclamp.analysis import to_jsonable as library_jsonable
from neuroclamp.constants import (
    ACTION_POTENTIAL,
    CA1_PYRAMIDAL,
    CORTICAL_PYRAMIDAL,
    FAST_SPIKING_INTERNEURON,
    FI_CURVE,
    FREQUENCY_RESPONSE,
    HYPERPOLARIZATION_STEPS,
    IV_CURVE,
    NA_CHANNEL_ACTIVATION,
    REPETITIVE_FIRING,
    SQUID_GIANT_AXON,
    STEADY_STATE_INACTIVATION,
    SUBTHRESHOLD_RESPONSE,
    THALAMIC_RELAY,
)
from neuroclamp_agent import (
    RunSummary,
    ToolError,
    TraceSummary,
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
    run_current_clamp,
    run_voltage_clamp,
    sfa,
    tau_v,
    to_jsonable,
    trace_summary,
)
from neuroclamp_agent._limits import MAX_SPECTRUM_POINTS

_NEURONS = [FAST_SPIKING_INTERNEURON, THALAMIC_RELAY]


@pytest.fixture(autouse=True)
def _empty_registry() -> Iterator[None]:
    """Give each test an empty run registry.

    Yields:
        Nothing.
    """
    default_registry().clear()
    yield
    default_registry().clear()


def _stored(summary: RunSummary | ToolError) -> tuple[str, ClampRun]:
    """Return the ID and the stored run of a simulation tool's summary.

    Args:
        summary: The tool's result.

    Returns:
        The run ID and the library run.
    """
    assert isinstance(summary, RunSummary)
    record = default_registry().get(summary.run_id)
    assert record is not None
    return summary.run_id, record.run


def _check(
    tool_output: Any, expected: dict[str, Any], result_type: type, run_id: str
) -> None:
    """Compare a tool's JSON with the library's JSON of a direct analysis.

    Args:
        tool_output: The tool's report.
        expected: The library's ``to_jsonable`` of the direct result, keyed by
            the report field that holds it.
        result_type: The library result type, for the units block.
        run_id: ID of the analyzed run.
    """
    assert not isinstance(tool_output, ToolError), tool_output
    converted = to_jsonable(tool_output)

    assert converted["ok"] is True
    assert converted["run_id"] == run_id
    for key, value in expected.items():
        assert converted[key] == value
    units = converted["units"]
    if "result" in expected:
        assert units["result"] == result_units(result_type)
    assert "units" not in converted.get("result", {})


@pytest.mark.parametrize("neuron", _NEURONS)
def test_fi_curve_matches_the_library(neuron: str) -> None:
    """The report holds the library's F-I curve, rheobase and slope.

    Args:
        neuron: Neuron preset name.
    """
    run_id, run = _stored(run_current_clamp(neuron, FI_CURVE))
    fi = analyze_fi(run)

    report = to_jsonable(fi_curve(run_id))

    assert report["fi"] == library_jsonable(fi)
    assert report["rheobase"] == library_jsonable(estimate_rheobase(fi))
    assert report["units"]["fi"]["points"]["mean_firing_rate"] == "Hz"
    assert "rheobase" in report["units"]
    slope = estimate_fi_slope(fi, area_cm2=run.neuron.area_cm2)
    assert report["slope"] == library_jsonable(slope)
    assert report["units"]["slope"]["slope"] == "Hz/(µA/cm²)"


def test_fi_curve_without_enough_firing_steps_has_no_slope() -> None:
    """A family that never fires reports a null slope, not an error."""
    run_id, _ = _stored(
        run_current_clamp(
            SQUID_GIANT_AXON, FI_CURVE, max_stimulus=1.0, stimulus_step=0.5
        )
    )
    report = to_jsonable(fi_curve(run_id))
    assert report["ok"]
    assert report["rheobase"]["rheobase"] is None
    assert report["slope"] is None


@pytest.mark.parametrize("neuron", _NEURONS)
def test_hyperpolarization_matches_the_library(neuron: str) -> None:
    """The hyperpolarization report equals a direct call.

    Args:
        neuron: Neuron preset name.
    """
    run_id, run = _stored(run_current_clamp(neuron, HYPERPOLARIZATION_STEPS))
    _check(
        hyperpolarization(run_id),
        {"result": library_jsonable(analyze_hyperpolarization(run))},
        type(analyze_hyperpolarization(run)),
        run_id,
    )


@pytest.mark.parametrize("neuron", _NEURONS)
@pytest.mark.parametrize("preset", [IV_CURVE, NA_CHANNEL_ACTIVATION])
def test_voltage_clamp_step_tools_match_the_library(neuron: str, preset: str) -> None:
    """I-V, G-V and tau-V reports equal direct calls on the stored run.

    Args:
        neuron: Neuron preset name.
        preset: Voltage-clamp Step protocol preset.
    """
    run_id, run = _stored(run_voltage_clamp(neuron, preset))
    cases: list[tuple[Callable[[], Any], Any]] = [
        (lambda: iv_curve(run_id), analyze_iv(run)),
        (lambda: gv_curve(run_id), analyze_gv(run)),
        (lambda: tau_v(run_id), analyze_tau_v(run)),
    ]
    for tool, direct in cases:
        _check(tool(), {"result": library_jsonable(direct)}, type(direct), run_id)

    no_fit = analyze_tau_v(run, fit_inactivation=False)
    _check(
        tau_v(run_id, fit_inactivation=False),
        {"result": library_jsonable(no_fit)},
        type(no_fit),
        run_id,
    )
    given = analyze_gv(run, reversal_potential=50.0)
    _check(
        gv_curve(run_id, reversal_potential=50.0),
        {"result": library_jsonable(given)},
        type(given),
        run_id,
    )


@pytest.mark.parametrize("neuron", _NEURONS)
def test_inactivation_matches_the_library(neuron: str) -> None:
    """The inactivation report equals a direct call.

    Args:
        neuron: Neuron preset name.
    """
    run_id, run = _stored(run_voltage_clamp(neuron, STEADY_STATE_INACTIVATION))
    direct = analyze_inactivation(run)

    _check(
        inactivation(run_id),
        {"result": library_jsonable(direct)},
        type(direct),
        run_id,
    )


def test_a_run_of_the_wrong_kind_suggests_the_matching_presets() -> None:
    """An I-V run cannot give an F-I curve; the error names the F-I preset."""
    run_id, _ = _stored(run_voltage_clamp(THALAMIC_RELAY, IV_CURVE))

    result = fi_curve(run_id)

    assert isinstance(result, ToolError)
    assert result.error == "incompatible_run"
    assert result.suggested_protocol_presets == (FI_CURVE,)
    inactivation_result = inactivation(run_id)
    assert isinstance(inactivation_result, ToolError)
    assert inactivation_result.suggested_protocol_presets == (
        STEADY_STATE_INACTIVATION,
    )


@pytest.mark.parametrize("neuron", _NEURONS)
def test_spike_tools_match_the_library_counts_and_means(neuron: str) -> None:
    """Default spike reports keep every count and mean of the direct analysis.

    Args:
        neuron: Neuron preset name.
    """
    run_id, run = _stored(run_current_clamp(neuron, REPETITIVE_FIRING))

    aps = _jsonable_report(ap_metrics(run_id))["result"]
    direct_aps = library_jsonable(analyze_run_aps(run))
    assert aps.pop("per_sweep") == []
    direct_aps.pop("per_sweep")
    assert aps == direct_aps

    adaptation = _jsonable_report(sfa(run_id))["result"]
    direct_sfa = library_jsonable(analyze_run_sfa(run))
    assert (
        adaptation["curve"]["adaptation_index"]
        == direct_sfa["curve"]["adaptation_index"]
    )
    assert adaptation["spike_count"] == direct_sfa["spike_count"]
    assert adaptation["curve"]["instantaneous_frequencies"] == []

    bursts = _jsonable_report(burst_metrics(run_id))["result"]
    direct_bursts = library_jsonable(analyze_run_bursts(run))
    assert bursts["analysis"].pop("bursts") == []
    direct_bursts["analysis"].pop("bursts")
    assert bursts == direct_bursts


@pytest.mark.parametrize("neuron", _NEURONS)
def test_spike_tools_with_detail_equal_the_library_on_a_short_run(neuron: str) -> None:
    """With per-sweep detail and few spikes, the report is the library's record.

    Args:
        neuron: Neuron preset name.
    """
    run_id, run = _stored(run_current_clamp(neuron, ACTION_POTENTIAL))

    aps = _jsonable_report(ap_metrics(run_id, per_sweep=True))
    assert aps["result"] == library_jsonable(analyze_run_aps(run))
    adaptation = _jsonable_report(sfa(run_id, per_sweep=True))
    assert adaptation["result"] == library_jsonable(analyze_run_sfa(run))
    bursts = _jsonable_report(burst_metrics(run_id, per_sweep=True))
    assert bursts["result"] == library_jsonable(analyze_run_bursts(run))
    assert aps["units"]["result"] == result_units(RunAPAnalysisResult)


def test_default_spike_report_stays_small_for_a_long_fast_firing_run() -> None:
    """A default report is a few kilobytes however many spikes the run has."""
    summary = run_current_clamp(
        FAST_SPIKING_INTERNEURON,
        REPETITIVE_FIRING,
        stimulus_duration=1000.0,
        min_stimulus=40.0,
        max_stimulus=40.0,
    )
    assert isinstance(summary, RunSummary)

    for tool in (ap_metrics, sfa, burst_metrics):
        assert len(json.dumps(to_jsonable(tool(summary.run_id)))) < 3000


def test_trace_summary_reports_the_unit_of_each_signal() -> None:
    """Voltage, a channel current and a gate come with their units."""
    run_id, run = _stored(run_current_clamp(SQUID_GIANT_AXON, ACTION_POTENTIAL))

    summary = trace_summary(run_id, signals=["voltage", "INa", "m"])

    assert isinstance(summary, TraceSummary)
    assert [(s.name, s.unit) for s in summary.signals] == [
        ("voltage", "mV"),
        ("INa", "µA/cm²"),
        ("m", ""),
    ]
    assert len(summary.time) <= 200
    voltage = summary.signals[0]
    assert voltage.window_max == pytest.approx(
        float(run.results["voltage"][0].max()), rel=1e-4
    )
    assert max(voltage.values) == pytest.approx(voltage.window_max, rel=1e-4)
    assert to_jsonable(summary)["units"]["time"] == "ms"


def test_trace_summary_uses_millivolts_for_a_voltage_clamp_stimulus() -> None:
    """The stimulus of a voltage-clamp run is in mV, and ``Itotal`` in µA/cm²."""
    run_id, _ = _stored(run_voltage_clamp(THALAMIC_RELAY, IV_CURVE))

    summary = trace_summary(run_id, sweep=2)

    assert isinstance(summary, TraceSummary)
    assert [(s.name, s.unit) for s in summary.signals] == [
        ("Itotal", "µA/cm²"),
        ("stimulus", "mV"),
    ]


@pytest.mark.parametrize("neuron", [CA1_PYRAMIDAL, CORTICAL_PYRAMIDAL])
def test_impedance_matches_the_library(neuron: str) -> None:
    """The report holds the library's profile, its spectrum only when asked.

    CA1 pyramidal cells resonate in the theta band and cortical pyramidal
    cells do not, so the two cover a profile with and without a resonance.

    Args:
        neuron: Neuron preset name.
    """
    run_id, run = _stored(run_current_clamp(neuron, FREQUENCY_RESPONSE))
    expected = library_jsonable(analyze_impedance(run))

    _check(
        impedance(run_id, spectrum=True), {"result": expected}, ImpedanceProfile, run_id
    )
    default = _jsonable_report(impedance(run_id))

    spectra = ("frequencies", "magnitude", "phase", "magnitude_mohm")
    assert {k: v for k, v in default["result"].items() if k not in spectra} == {
        k: v for k, v in expected.items() if k not in spectra
    }
    assert default["result"]["frequencies"] == []
    assert any("spectrum" in note for note in default["notes"])


def test_impedance_spectrum_of_a_long_chirp_is_thinned() -> None:
    """A long chirp's spectrum is cut to the cap, keeping both band edges."""
    run_id, run = _stored(
        run_current_clamp(CA1_PYRAMIDAL, FREQUENCY_RESPONSE, stimulus_duration=5000.0)
    )
    profile = analyze_impedance(run)
    assert len(profile.frequencies) > MAX_SPECTRUM_POINTS

    report = impedance(run_id, spectrum=True)

    assert not isinstance(report, ToolError), report
    frequencies = report.result.frequencies
    assert len(frequencies) == MAX_SPECTRUM_POINTS
    assert frequencies[0] == profile.frequencies[0]
    assert frequencies[-1] == profile.frequencies[-1]
    assert len(report.result.magnitude) == len(report.result.phase) == len(frequencies)
    assert report.result.max_impedance == profile.max_impedance
    assert any("thinned" in note for note in report.notes)


@pytest.mark.parametrize("neuron", _NEURONS)
def test_membrane_test_matches_the_library(neuron: str) -> None:
    """The report holds the library's membrane test of the run's neuron.

    Args:
        neuron: Neuron preset name.
    """
    run_id, run = _stored(run_current_clamp(neuron, SUBTHRESHOLD_RESPONSE))
    expected = library_jsonable(run_membrane_test(run.neuron))

    _check(membrane_test(run_id), {"result": expected}, PassiveProperties, run_id)


def test_membrane_test_measures_the_neuron_as_it_was_run() -> None:
    """A leak override changes the input resistance the test measures."""
    base_id, base = _stored(run_current_clamp(SQUID_GIANT_AXON, SUBTHRESHOLD_RESPONSE))
    g_kl = next(ch.g_max for ch in base.neuron.channels if ch.name == "KL")
    leaky_id, _ = _stored(
        run_current_clamp(
            SQUID_GIANT_AXON,
            SUBTHRESHOLD_RESPONSE,
            parameter_overrides={"g_KL": 4 * g_kl},
        )
    )

    base_report = membrane_test(base_id)
    leaky_report = membrane_test(leaky_id)

    assert not isinstance(base_report, ToolError), base_report
    assert not isinstance(leaky_report, ToolError), leaky_report
    assert leaky_report.result.input_resistance < base_report.result.input_resistance


def test_membrane_test_keeps_a_protocol_block_of_a_leak_channel() -> None:
    """A run that blocked a leak channel is tested without it, with a note.

    The Na+ Channel Activation preset blocks the K⁺ leak, and the squid axon
    keeps its Na⁺ leak.
    """
    run_id, run = _stored(run_voltage_clamp(SQUID_GIANT_AXON, NA_CHANNEL_ACTIVATION))

    report = membrane_test(run_id)

    assert not isinstance(report, ToolError), report
    assert report.result == run_membrane_test(run.neuron)
    assert any("blocked KL" in note for note in report.notes)


def test_membrane_test_names_a_protocol_block_that_left_no_leak() -> None:
    """A block of a neuron's only leak channel is named in the error.

    The thalamic relay neuron's only leak channel is the K⁺ leak, which the
    Na+ Channel Activation preset blocks.
    """
    run_id, _ = _stored(run_voltage_clamp(THALAMIC_RELAY, NA_CHANNEL_ACTIVATION))

    result = membrane_test(run_id)

    assert isinstance(result, ToolError)
    assert result.error == "incompatible_run"
    assert "blocked KL" in result.message


def _jsonable_report(report: Any) -> dict[str, Any]:
    """Convert a tool's report to JSON builtins, failing on an error.

    Args:
        report: The tool's result.

    Returns:
        The report as a dict.
    """
    assert not isinstance(report, ToolError), report
    return to_jsonable(report)
