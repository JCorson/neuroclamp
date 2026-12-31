"""End-to-end tests of the agent's run tools."""

from collections.abc import Iterator

import numpy as np
import pytest

from neuroclamp import (
    Neuron,
    SimulationResult,
    build_protocol_from_preset,
    simulate_current_clamp,
    starting_state,
)
from neuroclamp.constants import (
    ACTION_POTENTIAL,
    CURRENT_CLAMP,
    FI_CURVE,
    IV_CURVE,
    NA_CHANNEL_ACTIVATION,
    NOISE_PROTOCOL,
    PURKINJE,
    RAMP_PROTOCOL,
    SQUID_GIANT_AXON,
    STEADY_STATE_INACTIVATION,
    STN,
    THALAMIC_RELAY,
    VOLTAGE_CLAMP,
)
from neuroclamp.presets import NEURON_PRESETS, resolve_protocol_preset
from neuroclamp_agent import (
    RunSummary,
    ToolError,
    default_registry,
    run_current_clamp,
    run_voltage_clamp,
    to_jsonable,
)
from neuroclamp_agent.tools import simulation


@pytest.fixture(autouse=True)
def _empty_registry() -> Iterator[None]:
    """Give each test an empty run registry.

    Yields:
        Nothing.
    """
    default_registry().clear()
    yield
    default_registry().clear()


def test_action_potential_run_matches_the_library_pipeline() -> None:
    """The stored trace equals one built directly from the library."""
    summary = run_current_clamp(SQUID_GIANT_AXON, ACTION_POTENTIAL)

    assert isinstance(summary, RunSummary)
    assert summary.sweep_count == 1
    assert summary.duration == pytest.approx(30.0)
    assert summary.sweeps[0].spike_count == 1
    assert summary.sweeps[0].stimulus == 10.0
    record = default_registry().get(summary.run_id)
    assert record is not None
    stimulus = build_protocol_from_preset(ACTION_POTENTIAL, SQUID_GIANT_AXON).stimulus
    neuron = NEURON_PRESETS[SQUID_GIANT_AXON]()
    expected = simulate_current_clamp(
        neuron, stimulus[0], initial_state=starting_state(neuron)
    )
    np.testing.assert_array_equal(record.run.results[0]["voltage"], expected["voltage"])
    assert to_jsonable(summary)["run_id"] == summary.run_id


def test_fi_curve_uses_the_neuron_adjustment() -> None:
    """A preset family runs with the neuron's longer tail."""
    summary = run_current_clamp(THALAMIC_RELAY, FI_CURVE)

    assert isinstance(summary, RunSummary)
    assert summary.spec.protocol_params["post_stimulus_duration"] == 40.0
    params = summary.spec.protocol_params
    assert summary.duration == pytest.approx(
        params["pre_stimulus_duration"] + params["stimulus_duration"] + 40.0
    )
    assert summary.sweep_count == len(summary.sweeps) > 1
    assert [s.index for s in summary.sweeps] == list(range(summary.sweep_count))


def test_stored_run_keeps_the_protocol_neuron_and_starting_state() -> None:
    """A current-clamp run stores its protocol, neuron and starting state."""
    summary = run_current_clamp(THALAMIC_RELAY, FI_CURVE)

    assert isinstance(summary, RunSummary)
    record = default_registry().get(summary.run_id)
    assert record is not None
    assert record.run.protocol.clamp_mode == CURRENT_CLAMP
    assert record.run.protocol.n_sweeps == summary.sweep_count
    assert list(record.run.protocol.step_levels) == [
        sweep.stimulus for sweep in summary.sweeps
    ]
    neuron = NEURON_PRESETS[THALAMIC_RELAY]()
    assert record.run.neuron.v_rest == neuron.v_rest
    assert record.run.neuron.calcium_dynamics == neuron.calcium_dynamics
    assert record.run.initial_state == starting_state(neuron)


def test_stored_voltage_run_starts_at_the_holding_voltage() -> None:
    """A voltage-clamp run stores its protocol, whose first command is the start."""
    summary = run_voltage_clamp(SQUID_GIANT_AXON, IV_CURVE)

    assert isinstance(summary, RunSummary)
    record = default_registry().get(summary.run_id)
    assert record is not None
    assert record.run.protocol.clamp_mode == VOLTAGE_CLAMP
    holding = resolve_protocol_preset(IV_CURVE, SQUID_GIANT_AXON)["holding_voltage"]
    assert record.run.protocol.stimulus[0, 0] == pytest.approx(holding)


def test_override_changes_the_run_but_not_the_preset() -> None:
    """A conductance override is recorded, applied and confined to the run."""
    original = NEURON_PRESETS[SQUID_GIANT_AXON]()
    g_kl = next(ch.g_max for ch in original.channels if ch.name == "KL")

    baseline = run_current_clamp(SQUID_GIANT_AXON, ACTION_POTENTIAL)
    changed = run_current_clamp(
        SQUID_GIANT_AXON,
        ACTION_POTENTIAL,
        parameter_overrides={"g_KL": 4 * g_kl},
    )

    assert isinstance(baseline, RunSummary)
    assert isinstance(changed, RunSummary)
    assert changed.spec.parameter_overrides == {"g_KL": 4 * g_kl}
    assert changed.spec.initial_voltage < baseline.spec.initial_voltage
    assert NEURON_PRESETS[SQUID_GIANT_AXON]() == original


def test_pacemaker_run_carries_a_note() -> None:
    """A cell without a stable rest starts at the preset voltage and says so."""
    summary = run_current_clamp(PURKINJE, ACTION_POTENTIAL)

    assert isinstance(summary, RunSummary)
    assert summary.spec.initial_voltage == NEURON_PRESETS[PURKINJE]().v_rest
    assert summary.notes


def test_voltage_family_reports_current_instead_of_spikes() -> None:
    """A voltage-clamp sweep has a current range and no spike count."""
    summary = run_voltage_clamp(SQUID_GIANT_AXON, IV_CURVE)

    assert isinstance(summary, RunSummary)
    assert summary.sweep_count == 17
    for sweep in summary.sweeps:
        assert sweep.spike_count is None
        assert sweep.i_total_min is not None
        assert sweep.i_total_max is not None


def test_sodium_activation_blocks_the_other_currents() -> None:
    """With the block, no outward K⁺ current appears at depolarized steps."""
    blocked = run_voltage_clamp(SQUID_GIANT_AXON, NA_CHANNEL_ACTIVATION)

    assert isinstance(blocked, RunSummary)
    assert blocked.spec.blocked_channels == ("K", "KL")
    record = default_registry().get(blocked.run_id)
    assert record is not None
    assert all(np.all(result["IK"] == 0.0) for result in record.run.results)


def test_inactivation_run_is_labeled_by_prepulse() -> None:
    """Each inactivation sweep is labeled with its conditioning voltage."""
    summary = run_voltage_clamp(SQUID_GIANT_AXON, STEADY_STATE_INACTIVATION)

    assert isinstance(summary, RunSummary)
    levels = [s.stimulus for s in summary.sweeps]
    assert levels == pytest.approx(list(range(-120, -10, 10)))


def test_noise_run_can_be_repeated_from_its_spec() -> None:
    """The recorded seed reproduces the noise."""
    first = run_current_clamp(SQUID_GIANT_AXON, protocol_type=NOISE_PROTOCOL)
    assert isinstance(first, RunSummary)

    again = run_current_clamp(
        SQUID_GIANT_AXON, protocol_type=NOISE_PROTOCOL, noise_seed=first.spec.noise_seed
    )

    assert isinstance(again, RunSummary)
    assert again.sweeps == first.sweeps
    assert again.run_id != first.run_id


def test_run_that_reaches_the_voltage_bound_is_rejected() -> None:
    """A cut-off trace is an error, not a run with spikes, and is not stored."""
    result = run_current_clamp(SQUID_GIANT_AXON, min_stimulus=-40.0, max_stimulus=-40.0)

    assert isinstance(result, ToolError)
    assert result.error == "simulation_unstable"
    assert default_registry().ids() == ()


def test_overriding_a_blocked_channel_unblocks_it() -> None:
    """A channel given its conductance back is not recorded as blocked."""
    summary = run_voltage_clamp(
        SQUID_GIANT_AXON,
        NA_CHANNEL_ACTIVATION,
        parameter_overrides={"g_K": 36.0},
    )

    assert isinstance(summary, RunSummary)
    assert summary.spec.blocked_channels == ("KL",)


def test_voltage_run_with_a_non_finite_current_is_rejected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A NaN current is an error, not a missing current in a successful run.

    Args:
        monkeypatch: Replaces the simulator with one that yields a NaN.
    """
    simulate = simulation.simulate_voltage_clamp

    def with_nan(neuron: Neuron, stimulus: np.ndarray) -> SimulationResult:
        """Simulate, then replace one current sample with NaN.

        Args:
            neuron: The neuron to simulate.
            stimulus: The command voltages.

        Returns:
            The results with a NaN in the total current.
        """
        results = simulate(neuron, stimulus)
        results["Itotal"][0, -1] = np.nan
        return results

    monkeypatch.setattr(simulation, "simulate_voltage_clamp", with_nan)

    result = run_voltage_clamp(SQUID_GIANT_AXON, IV_CURVE)

    assert isinstance(result, ToolError)
    assert result.error == "simulation_failed"


def test_holding_current_silences_a_pacemaker() -> None:
    """A held STN run starts at the held rest, without the no-rest note."""
    free = run_current_clamp(
        STN, pre_stimulus_duration=200.0, min_stimulus=0.0, max_stimulus=0.0
    )
    held = run_current_clamp(
        STN,
        pre_stimulus_duration=200.0,
        min_stimulus=0.0,
        max_stimulus=0.0,
        holding_current=-2.0,
    )

    assert isinstance(free, RunSummary) and isinstance(held, RunSummary)
    assert free.sweeps[0].spike_count != 0
    assert any("no stable resting potential" in note for note in free.notes)
    assert held.sweeps[0].spike_count == 0
    assert held.notes == ()
    assert held.spec.protocol_params["holding_current"] == -2.0
    assert held.spec.initial_voltage == pytest.approx(-69.1, abs=0.5)


def test_holding_current_too_weak_is_noted() -> None:
    """The note names the hold when the neuron has no stable rest under it."""
    summary = run_current_clamp(
        STN, min_stimulus=0.0, max_stimulus=0.0, holding_current=-1.0
    )

    assert isinstance(summary, RunSummary)
    assert any("holding current of -1 µA/cm²" in note for note in summary.notes)


def test_holding_current_is_ignored_by_other_waveforms() -> None:
    """A ramp has no hold, so its run starts at the resting state without one."""
    summary = run_current_clamp(
        SQUID_GIANT_AXON, protocol_type=RAMP_PROTOCOL, holding_current=-2.0
    )

    assert isinstance(summary, RunSummary)
    resting = starting_state(NEURON_PRESETS[SQUID_GIANT_AXON]()).V
    assert summary.spec.initial_voltage == pytest.approx(resting)
