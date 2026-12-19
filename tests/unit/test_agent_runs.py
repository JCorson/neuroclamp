"""Tests for the agent's run lookup and selection helpers (no simulation runs)."""

from collections.abc import Iterator

import numpy as np
import pytest

from neuroclamp_agent import ToolError, default_registry
from neuroclamp_agent._runs import (
    check_flag,
    check_sweep,
    even_indices,
    finite,
    guarded,
    load_run,
    minmax_indices,
    most_spiking_sweep,
    stimulus_window_ms,
)
from tests._agent_runs import store_run


@pytest.fixture(autouse=True)
def _empty_registry() -> Iterator[None]:
    """Give each test an empty run registry.

    Yields:
        Nothing.
    """
    default_registry().clear()
    yield
    default_registry().clear()


def test_load_run_reports_an_unknown_id_with_the_stored_ids() -> None:
    """An unknown ID gives an error that lists the IDs still stored."""
    store_run([np.zeros(10)], run_id="kept")

    error = load_run("gone")

    assert isinstance(error, ToolError)
    assert error.error == "unknown_run"
    assert error.valid_values == ("kept",)


def test_load_run_rejects_a_non_string_id() -> None:
    """A run ID that is not a string is an invalid argument."""
    error = load_run(3)

    assert isinstance(error, ToolError)
    assert error.error == "invalid_argument"


@pytest.mark.parametrize(
    "sweep, code",
    [(-1, "out_of_range"), (2, "out_of_range"), (True, "invalid_argument")],
)
def test_check_sweep_rejects_indices_outside_the_run(sweep: object, code: str) -> None:
    """A sweep index must be an integer naming a sweep of the run.

    Args:
        sweep: The index given.
        code: The expected error code.
    """
    record = load_run(store_run([np.zeros(10), np.zeros(10)]))
    assert not isinstance(record, ToolError)

    error = check_sweep(record, sweep)

    assert isinstance(error, ToolError)
    assert error.error == code


def test_check_flag_accepts_only_booleans() -> None:
    """An option documented as true or false rejects other values."""
    assert check_flag("per_sweep", False) is None
    error = check_flag("per_sweep", 1)
    assert isinstance(error, ToolError)
    assert error.error == "invalid_argument"


def test_stimulus_window_follows_the_protocol_durations() -> None:
    """The stimulus starts after the pre-stimulus time and lasts its duration."""
    record = load_run(
        store_run(
            [np.zeros(10)],
            params={"pre_stimulus_duration": 25.0, "stimulus_duration": 40.0},
        )
    )
    assert not isinstance(record, ToolError)

    assert stimulus_window_ms(record) == (25.0, 65.0)


def test_most_spiking_sweep_prefers_the_last_of_equal_counts() -> None:
    """Ties go to the later sweep, the larger current of a step family."""
    record = load_run(store_run([np.zeros(10)] * 4, spike_counts=[0, 3, 1, 3]))
    assert not isinstance(record, ToolError)

    assert most_spiking_sweep(record) == 3


@pytest.mark.parametrize("value", [float("nan"), float("inf"), None])
def test_finite_maps_values_json_cannot_carry_to_none(value: float | None) -> None:
    """NaN, infinities and ``None`` become ``None``.

    Args:
        value: The value to convert.
    """
    assert finite(value) is None


def test_finite_keeps_a_number_as_a_builtin_float() -> None:
    """A finite NumPy value comes back as a Python float."""
    value = finite(np.float64(1.5))

    assert value == 1.5
    assert type(value) is float


def test_guarded_turns_an_analysis_exception_into_an_error() -> None:
    """An exception from an analysis comes back as ``analysis_failed``."""

    def fail() -> float:
        """Raise like an analysis that cannot measure its trace.

        Raises:
            ValueError: Always.
        """
        raise ValueError("negative half-width")

    error = guarded(fail)

    assert isinstance(error, ToolError)
    assert error.error == "analysis_failed"
    assert "negative half-width" in error.message


def test_minmax_indices_keep_a_narrow_peak_and_respect_the_cap() -> None:
    """A one-sample spike survives decimation that a fixed stride would skip."""
    values = np.zeros(10_001)
    values[5_003] = 40.0

    picked = minmax_indices(values, 200)

    assert len(picked) <= 200
    assert 5_003 in picked
    assert np.all(np.diff(picked) > 0)


def test_minmax_indices_return_every_sample_of_a_short_trace() -> None:
    """A trace within the cap is returned whole."""
    np.testing.assert_array_equal(minmax_indices(np.arange(5.0), 10), np.arange(5))


def test_even_indices_include_both_ends_within_the_cap() -> None:
    """Evenly spaced picks keep the first and last value."""
    picked = even_indices(1_000, 100)

    assert len(picked) <= 100
    assert picked[0] == 0
    assert picked[-1] == 999
