"""Tests for converting analysis results to JSON-ready values."""

import dataclasses
import enum
import json
import math

import numpy as np
import pytest

from neuroclamp.analysis import (
    APAnalysisResult,
    BurstAnalysisResult,
    ExponentialFit,
    FIAnalysisResult,
    FIPoint,
    ImpedanceProfile,
    SpikeMetrics,
    analyze_aps,
    to_jsonable,
)


def _spike(index: int = 0) -> SpikeMetrics:
    """Return a spike record with plausible values.

    Args:
        index: Spike number, also used to offset its times.

    Returns:
        A :class:`SpikeMetrics` record.
    """
    return SpikeMetrics(
        index=index,
        threshold_voltage=-50.0,
        threshold_time=10.0 * index,
        peak_voltage=30.0,
        peak_time=10.0 * index + 1.0,
        rise_time=1.0,
        half_width=0.8,
        ahp_depth=None,
    )


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (np.float64(1.5), 1.5),
        (np.float32(0.5), 0.5),
        (np.int64(3), 3),
        (np.bool_(True), True),
        (2, 2),
        ("spike", "spike"),
        (None, None),
    ],
)
def test_scalars_become_builtins(value: object, expected: object) -> None:
    """Numpy scalars become the matching builtin type; builtins pass through.

    Args:
        value: The scalar to convert.
        expected: The expected builtin value.
    """
    converted = to_jsonable(value)
    assert converted == expected
    assert type(converted) is type(expected)


@pytest.mark.parametrize(
    "value",
    [math.nan, math.inf, -math.inf, np.float64(np.nan), np.float32(np.inf)],
)
def test_non_finite_floats_become_none(value: float) -> None:
    """NaN and infinite floats, builtin or numpy, become ``None``.

    Args:
        value: A non-finite float.
    """
    assert to_jsonable(value) is None


def test_negative_zero_keeps_its_sign() -> None:
    """Negative zero is finite and converts with its sign."""
    assert math.copysign(1.0, to_jsonable(np.float64(-0.0))) == -1.0


def test_arrays_become_lists() -> None:
    """Numpy arrays of any shape become nested lists, with NaN as ``None``."""
    assert to_jsonable(np.array(2.0)) == 2.0
    assert to_jsonable(np.array([1.0, np.nan])) == [1.0, None]
    assert to_jsonable(np.arange(4).reshape(2, 2)) == [[0, 1], [2, 3]]


def test_sequences_and_mappings_convert_recursively() -> None:
    """Tuples become lists, and the values of string-keyed mappings convert."""
    value = {"rates": (np.float64(1.0), math.nan), "count": np.int64(2)}
    assert to_jsonable(value) == {"rates": [1.0, None], "count": 2}


def test_enum_member_becomes_its_value() -> None:
    """An enum member converts to its value."""

    class Mode(enum.Enum):
        """A two-member enum."""

        CURRENT = "current"
        VOLTAGE = "voltage"

    assert to_jsonable(Mode.VOLTAGE) == "voltage"
    assert to_jsonable({Mode.CURRENT: 1.0}) == {"current": 1.0}


@pytest.mark.parametrize(
    "value",
    [{1: 2.0}, 1 + 2j, {1.0, 2.0}, b"bytes", object(), SpikeMetrics],
    ids=["int-key", "complex", "set", "bytes", "object", "dataclass-class"],
)
def test_values_without_a_json_form_raise(value: object) -> None:
    """Values with no JSON form raise ``TypeError``.

    Args:
        value: A value that cannot be converted.
    """
    with pytest.raises(TypeError):
        to_jsonable(value)


def test_result_keeps_field_names_by_default() -> None:
    """Without suffixes, a result's keys are its field names in order."""
    converted = to_jsonable(_spike())
    assert list(converted) == [f.name for f in dataclasses.fields(SpikeMetrics)]
    assert converted["ahp_depth"] is None


def test_unit_suffixes_name_each_field_unit() -> None:
    """With suffixes, each field with a unit carries it; unitless fields do not."""
    converted = to_jsonable(_spike(), unit_suffixes=True)
    assert converted["threshold_voltage_mv"] == pytest.approx(-50.0)
    assert converted["half_width_ms"] == pytest.approx(0.8)
    assert converted["index"] == 0


def test_unit_suffixes_apply_inside_nested_results() -> None:
    """Suffixes apply to records nested in a result's list fields."""
    result = APAnalysisResult(
        spike_count=2,
        spikes=[_spike(0), _spike(1)],
        isis=[10.0],
        mean_threshold_voltage=-50.0,
        mean_peak_voltage=30.0,
        mean_rise_time=1.0,
        mean_half_width=0.8,
        mean_ahp_depth=None,
        mean_isi=10.0,
        firing_rate=100.0,
    )
    converted = to_jsonable(result, unit_suffixes=True)
    assert converted["isis_ms"] == [10.0]
    assert converted["firing_rate_hz"] == pytest.approx(100.0)
    assert converted["spikes"][1]["peak_time_ms"] == pytest.approx(11.0)


def test_name_ending_in_its_suffix_is_not_suffixed_again() -> None:
    """A field already named for its unit keeps its name."""
    result = BurstAnalysisResult(
        burst_count=0,
        bursts=[],
        unburst_spike_count=3,
        mean_spikes_per_burst=None,
        mean_intra_burst_frequency=None,
        mean_inter_burst_interval=None,
        duty_cycle=None,
        isi_threshold_ms=12.5,
        threshold_method="fixed",
    )
    converted = to_jsonable(result, unit_suffixes=True)
    assert converted["isi_threshold_ms"] == pytest.approx(12.5)
    assert converted["threshold_method"] == "fixed"
    assert converted["mean_inter_burst_interval_ms"] is None


def test_per_area_and_absolute_impedance_keys_differ() -> None:
    """Per-area and absolute impedance magnitudes get distinct suffixed keys."""
    profile = ImpedanceProfile(
        frequencies=[1.0, 2.0],
        magnitude=[5.0, 4.0],
        phase=[-10.0, -20.0],
        max_impedance=5.0,
        resonance_frequency=None,
        peak_impedance=None,
        quality_factor=None,
        magnitude_mohm=[50.0, 40.0],
        area_cm2=1e-4,
    )
    converted = to_jsonable(profile, unit_suffixes=True)
    assert converted["magnitude_kohm_cm2"] == [5.0, 4.0]
    assert converted["magnitude_mohm"] == [50.0, 40.0]
    assert converted["phase_deg"] == [-10.0, -20.0]


def test_properties_are_left_out() -> None:
    """Derived properties of a result are not fields, so they are left out."""
    result = FIAnalysisResult(points=[FIPoint(10.0, 2, 20.0, 25.0, 15.0)])
    converted = to_jsonable(result)
    assert list(converted) == ["points"]


def test_failed_fit_residual_becomes_none() -> None:
    """A failed fit's infinite residual converts to ``None``."""
    fit = ExponentialFit(
        amplitude=0.0, tau_ms=0.0, offset=0.0, converged=False, rss=math.inf
    )
    assert to_jsonable(fit, unit_suffixes=True)["rss_ua_per_cm2_sq"] is None


def test_measured_ap_result_converts_to_strict_json() -> None:
    """A result measured from a trace converts to JSON with NaN disallowed."""
    time = np.arange(0.0, 100.0, 0.025)
    voltage = np.full_like(time, -65.0)
    for onset in (20.0, 50.0, 80.0):
        voltage += 100.0 * np.exp(-(((time - onset) / 0.5) ** 2))
    result = analyze_aps(time, voltage)
    assert result.spike_count == 3
    for unit_suffixes in (False, True):
        text = json.dumps(
            to_jsonable(result, unit_suffixes=unit_suffixes), allow_nan=False
        )
        assert json.loads(text)
