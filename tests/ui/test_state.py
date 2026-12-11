"""Unit tests for pure logic in the neuroclamp_ui state package.

These tests exercise substate methods that contain no Reflex event-loop
machinery.  Instantiation uses ``_reflex_internal_init=True`` (the same
flag the framework passes internally) after setting ``PYTEST_CURRENT_TEST``
so that Reflex's ``is_testing_env()`` guard also passes.

The environment variable is set at import time so the substate metaclass
registration does not see a non-testing environment.
"""

import json
import os
from typing import Any
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

# Must be set before importing Reflex/SimulationState so the metaclass and init
# guard both see a testing environment.
os.environ.setdefault("PYTEST_CURRENT_TEST", "test_state.py::setup")

pytest.importorskip("reflex")

from neuroclamp import NEURON_PRESETS, find_coupled_equilibrium  # noqa: E402
from neuroclamp.constants import (
    ACTION_POTENTIAL,
    CA1_PYRAMIDAL,
    CORTICAL_PYRAMIDAL,
    DOPAMINERGIC,
    FAST_SPIKING_INTERNEURON,
    HYPERPOLARIZATION_STEPS,
    INACTIVATION_PROTOCOL,
    NA_CHANNEL_ACTIVATION,
    PURKINJE,
    REPETITIVE_FIRING,
    SQUID_GIANT_AXON,
    STN,
    THALAMIC_RELAY,
    TRN,
)
from neuroclamp_ui import constants  # noqa: E402
from neuroclamp_ui.log_handler import UILogRecord  # noqa: E402
from neuroclamp_ui.presets import (  # noqa: E402
    CHANNEL_NAME_TO_ID,
    DEFAULT_NEURON_PRESET,
    DEFAULT_PROTOCOL_PRESET,
    NEURON_CONFIG_SCALAR_DEFAULTS,
    NEURON_CONFIG_SCALAR_FIELDS,
    PRESET_CHANNEL_IDS,
    _is_sodium_carrying,
    _na_channel_activation_override,
    neuron_to_ui_state,
)
from neuroclamp_ui.state import SimulationState  # noqa: E402
from neuroclamp_ui.state._figure_js import _HOVER_READOUT_JS  # noqa: E402
from neuroclamp_ui.state.analysis import AnalysisState  # noqa: E402
from neuroclamp_ui.state.log import LogState  # noqa: E402
from neuroclamp_ui.state.neuron import NeuronState  # noqa: E402
from neuroclamp_ui.state.protocol import ProtocolState  # noqa: E402
from neuroclamp_ui.state.visibility import VisibilityState  # noqa: E402
from neuroclamp_ui.sweep import Sweep  # noqa: E402
from tests._rebound import post_release_rebound  # noqa: E402

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_state() -> SimulationState:
    """Return a fresh SimulationState instance bypassing the Reflex runtime guard."""
    return SimulationState(_reflex_internal_init=True)


def _make_log_state() -> LogState:
    """Return a fresh LogState instance bypassing the Reflex runtime guard."""
    return LogState(_reflex_internal_init=True)


def _make_neuron_state() -> NeuronState:
    """Return a fresh NeuronState instance bypassing the Reflex runtime guard."""
    return NeuronState(_reflex_internal_init=True)


def _make_protocol_state() -> ProtocolState:
    """Return a fresh ProtocolState instance bypassing the Reflex runtime guard."""
    return ProtocolState(_reflex_internal_init=True)


def _make_visibility_state() -> VisibilityState:
    """Return a fresh VisibilityState instance bypassing the Reflex runtime guard."""
    return VisibilityState(_reflex_internal_init=True)


def _make_analysis_state() -> AnalysisState:
    """Return a fresh AnalysisState instance bypassing the Reflex runtime guard."""
    return AnalysisState(_reflex_internal_init=True)


def _make_sweep(label: str = "test", color: str = "#000000") -> Sweep:
    """Return a minimal Sweep suitable for testing simulation state.

    Args:
        label: Human-readable label for the sweep.
        color: Hex color string.

    Returns:
        A Sweep with all-zero data for 100 time points over 50 ms.
    """
    n = 100
    t = np.linspace(0, 50, n)
    zeros = np.zeros(n)
    fields = [
        ("time", np.float64),
        ("voltage", np.float64),
        ("Itotal", np.float64),
        ("INa", np.float64),
        ("IK", np.float64),
        ("INaL", np.float64),
        ("IKL", np.float64),
        ("n", np.float64),
        ("m", np.float64),
        ("h", np.float64),
    ]
    result = np.empty(n, dtype=np.dtype(fields))
    result["time"] = t
    for name in (
        "voltage",
        "Itotal",
        "INa",
        "IK",
        "INaL",
        "IKL",
        "n",
        "m",
        "h",
    ):
        result[name] = zeros
    return Sweep.from_result(result, zeros, label, color, "Current Clamp")


def _make_get_state_fn(class_returns: dict):
    """Build an async get_state replacement for use with ``patch.object``.

    Returns a fresh ``MagicMock`` for any class not in ``class_returns``.

    Args:
        class_returns: Mapping from state class to the instance to return.

    Returns:
        An async method suitable for ``patch.object(StateClass, 'get_state', new=...)``.
    """

    async def _get_state(_self, cls):
        """Return the mapped instance or a fresh MagicMock."""
        return class_returns.get(cls, MagicMock())

    return _get_state


# ---------------------------------------------------------------------------
# ProtocolState._set_float
# ---------------------------------------------------------------------------


def test_set_float_accepts_plain_float() -> None:
    """_set_float stores a plain float value as-is."""
    ps = _make_protocol_state()
    ps._set_float("stimulus_duration", 99.5)
    assert ps.stimulus_duration == pytest.approx(99.5)


def test_set_float_accepts_string() -> None:
    """_set_float parses a string to float and stores it."""
    ps = _make_protocol_state()
    ps._set_float("stimulus_duration", "77.25")
    assert ps.stimulus_duration == pytest.approx(77.25)


def test_set_float_accepts_list_uses_first_element() -> None:
    """_set_float uses the first element when given a list (slider events)."""
    ps = _make_protocol_state()
    ps._set_float("stimulus_duration", [42.0, 50.0])
    assert ps.stimulus_duration == pytest.approx(42.0)


def test_set_float_ignores_unparseable_string() -> None:
    """_set_float silently ignores values that cannot be converted to float."""
    ps = _make_protocol_state()
    original = ps.stimulus_duration
    ps._set_float("stimulus_duration", "not_a_number")
    assert ps.stimulus_duration == pytest.approx(original)


def test_set_float_ignores_none() -> None:
    """_set_float silently ignores None without raising."""
    ps = _make_protocol_state()
    original = ps.stimulus_duration
    ps._set_float("stimulus_duration", None)
    assert ps.stimulus_duration == pytest.approx(original)


# ---------------------------------------------------------------------------
# Generated float setter
# ---------------------------------------------------------------------------


def test_generated_float_setter_stores_value() -> None:
    """set_stimulus_duration(50.0) stores 50.0 in self.stimulus_duration."""
    ps = _make_protocol_state()
    ps.set_stimulus_duration(50.0)
    assert ps.stimulus_duration == pytest.approx(50.0)


def test_generated_float_setter_accepts_string() -> None:
    """Generated float setter parses a string value via _set_float."""
    ps = _make_protocol_state()
    ps.set_stimulus_duration("123.4")
    assert ps.stimulus_duration == pytest.approx(123.4)


def test_generated_float_setter_accepts_list() -> None:
    """Generated float setter accepts a slider list and uses the first element."""
    ps = _make_protocol_state()
    ps.set_stimulus_duration([25.0, 50.0])
    assert ps.stimulus_duration == pytest.approx(25.0)


# ---------------------------------------------------------------------------
# Generated bool setter
# ---------------------------------------------------------------------------


async def test_generated_bool_setter_stores_false() -> None:
    """set_show_voltage(False) stores False in VisibilityState.show_voltage."""
    vs = _make_visibility_state()
    vs.show_voltage = True
    with patch.object(VisibilityState, "get_state", new=_make_get_state_fn({})):
        await vs.set_show_voltage(False)
    assert vs.show_voltage is False


async def test_generated_bool_setter_stores_true() -> None:
    """set_show_voltage(True) stores True in VisibilityState.show_voltage."""
    vs = _make_visibility_state()
    vs.show_voltage = False
    with patch.object(VisibilityState, "get_state", new=_make_get_state_fn({})):
        await vs.set_show_voltage(True)
    assert vs.show_voltage is True


# ---------------------------------------------------------------------------
# is_multi_sweep
# ---------------------------------------------------------------------------


def test_is_multi_sweep_false_when_no_sweeps() -> None:
    """is_multi_sweep is False when current_sweeps is empty."""
    s = _make_state()
    assert s.is_multi_sweep is False


def test_is_multi_sweep_false_for_single_sweep() -> None:
    """is_multi_sweep is False when there is exactly one current sweep."""
    s = _make_state()
    s._current_sweeps = [_make_sweep()]
    assert s.is_multi_sweep is False


def test_is_multi_sweep_true_for_multiple_sweeps() -> None:
    """is_multi_sweep is True when current_sweeps has more than one entry."""
    s = _make_state()
    s._current_sweeps = [_make_sweep(), _make_sweep()]
    assert s.is_multi_sweep is True


# ---------------------------------------------------------------------------
# load_protocol_preset
# ---------------------------------------------------------------------------


async def test_load_protocol_preset_action_potential_sets_stimulus_duration() -> None:
    """load_protocol_preset('Action Potential') sets stimulus_duration to 30.0."""
    ps = _make_protocol_state()
    with patch.object(ProtocolState, "get_state", new=_make_get_state_fn({})):
        [_ async for _ in ps.load_protocol_preset(ACTION_POTENTIAL)]
    assert ps.stimulus_duration == pytest.approx(30.0)


async def test_load_protocol_preset_action_potential_sets_clamp_mode() -> None:
    """load_protocol_preset('Action Potential') sets clamp_mode to 'Current Clamp'."""
    ps = _make_protocol_state()
    with patch.object(ProtocolState, "get_state", new=_make_get_state_fn({})):
        [_ async for _ in ps.load_protocol_preset(ACTION_POTENTIAL)]
    assert ps.clamp_mode == "Current Clamp"


async def test_load_protocol_preset_repetitive_firing_sets_stimulus_duration() -> None:
    """load_protocol_preset('Repetitive Firing') sets stimulus_duration to 180.0."""
    ps = _make_protocol_state()
    with patch.object(ProtocolState, "get_state", new=_make_get_state_fn({})):
        [_ async for _ in ps.load_protocol_preset(REPETITIVE_FIRING)]
    assert ps.stimulus_duration == pytest.approx(180.0)


async def test_load_protocol_preset_iv_curve_sets_voltage_clamp_mode() -> None:
    """load_protocol_preset('I-V Curve') sets clamp_mode to 'Voltage Clamp'."""
    ps = _make_protocol_state()
    with patch.object(ProtocolState, "get_state", new=_make_get_state_fn({})):
        [_ async for _ in ps.load_protocol_preset("I-V Curve")]
    assert ps.clamp_mode == "Voltage Clamp"


async def test_set_clamp_mode_clears_current_sweeps() -> None:
    """set_clamp_mode resets current_sweeps on the SimulationState."""
    ps = _make_protocol_state()
    sim_st = _make_state()
    sim_st._current_sweeps = [_make_sweep()]
    with patch.object(
        ProtocolState, "get_state", new=_make_get_state_fn({SimulationState: sim_st})
    ):
        [_ async for _ in ps.set_clamp_mode("Voltage Clamp")]
    assert len(sim_st._current_sweeps) == 0


async def test_set_clamp_mode_clears_stored_traces() -> None:
    """set_clamp_mode resets stored_traces on the SimulationState."""
    ps = _make_protocol_state()
    sim_st = _make_state()
    sim_st._stored_traces = [_make_sweep()]
    with patch.object(
        ProtocolState, "get_state", new=_make_get_state_fn({SimulationState: sim_st})
    ):
        [_ async for _ in ps.set_clamp_mode("Voltage Clamp")]
    assert len(sim_st._stored_traces) == 0


async def test_set_clamp_mode_resets_cont_has_state() -> None:
    """set_clamp_mode resets _cont_has_state on the SimulationState."""
    ps = _make_protocol_state()
    sim_st = _make_state()
    sim_st._cont_has_state = True
    with patch.object(
        ProtocolState, "get_state", new=_make_get_state_fn({SimulationState: sim_st})
    ):
        [_ async for _ in ps.set_clamp_mode("Voltage Clamp")]
    assert sim_st._cont_has_state is False


async def test_load_protocol_preset_unknown_name_is_ignored() -> None:
    """load_protocol_preset silently ignores an unknown preset name."""
    ps = _make_protocol_state()
    original = ps.stimulus_duration
    [_ async for _ in ps.load_protocol_preset("NonExistentPreset")]
    assert ps.stimulus_duration == pytest.approx(original)


# ---------------------------------------------------------------------------
# load_neuron_preset
# ---------------------------------------------------------------------------


async def test_load_neuron_preset_fast_spiking_interneuron() -> None:
    """load_neuron_preset exposes the HH-classic core plus IKv31 for Fast-Spiking."""
    ns = _make_neuron_state()
    with patch.object(NeuronState, "get_state", new=_make_get_state_fn({})):
        [_ async for _ in ns.load_neuron_preset(FAST_SPIKING_INTERNEURON)]
    assert set(ns.visible_channel_ids) == {"na", "k", "nal", "kl", "ikv31"}


async def test_load_neuron_preset_sets_active_neuron_type() -> None:
    """load_neuron_preset records the selected neuron type on NeuronState."""
    ns = _make_neuron_state()
    with patch.object(NeuronState, "get_state", new=_make_get_state_fn({})):
        [_ async for _ in ns.load_neuron_preset(CORTICAL_PYRAMIDAL)]
    assert ns.active_neuron_type == CORTICAL_PYRAMIDAL


async def test_load_neuron_preset_replaces_visible_channels() -> None:
    """Switching presets replaces visible_channel_ids — no leftovers."""
    ns = _make_neuron_state()
    with patch.object(NeuronState, "get_state", new=_make_get_state_fn({})):
        [_ async for _ in ns.load_neuron_preset(FAST_SPIKING_INTERNEURON)]
        assert "ikv31" in ns.visible_channel_ids
        [_ async for _ in ns.load_neuron_preset(CORTICAL_PYRAMIDAL)]
    assert "ikv31" not in ns.visible_channel_ids


async def test_load_neuron_preset_pyramidal_neuron() -> None:
    """load_neuron_preset exposes Ih, INaP, and IM among CP's channels."""
    ns = _make_neuron_state()
    with patch.object(NeuronState, "get_state", new=_make_get_state_fn({})):
        [_ async for _ in ns.load_neuron_preset(CORTICAL_PYRAMIDAL)]
    visible = set(ns.visible_channel_ids)
    assert {"ih", "inap", "im"} <= visible


async def test_load_neuron_preset_purkinje_cell() -> None:
    """load_neuron_preset exposes ICaL, ICaT, and IKCa among Purkinje's channels."""
    ns = _make_neuron_state()
    with patch.object(NeuronState, "get_state", new=_make_get_state_fn({})):
        [_ async for _ in ns.load_neuron_preset(PURKINJE)]
    visible = set(ns.visible_channel_ids)
    assert {"ical", "icat", "ikca"} <= visible


async def test_load_neuron_preset_dopaminergic_neuron() -> None:
    """load_neuron_preset exposes the SNc DA pacemaker channel set.

    The Putzier+Drion minimal SNc DA preset uses Cav1.3, SK, INaP and Ih.
    IM and Mainen-Sejnowski Kv are not characteristic of SNc DA neurons and
    are not exposed by this preset.
    """
    ns = _make_neuron_state()
    with patch.object(NeuronState, "get_state", new=_make_get_state_fn({})):
        [_ async for _ in ns.load_neuron_preset(DOPAMINERGIC)]
    visible = set(ns.visible_channel_ids)
    assert {"ih", "cav13", "sk", "inap"} <= visible
    assert "im" not in visible
    assert "mskv" not in visible


async def test_load_neuron_preset_thalamic_relay() -> None:
    """load_neuron_preset exposes ICaT and Ih among Thalamic Relay's channels."""
    ns = _make_neuron_state()
    with patch.object(NeuronState, "get_state", new=_make_get_state_fn({})):
        [_ async for _ in ns.load_neuron_preset(THALAMIC_RELAY)]
    visible = set(ns.visible_channel_ids)
    assert {"icat", "ih"} <= visible


# ---------------------------------------------------------------------------
# _build_neuron forwards preset.calcium_dynamics
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "preset_name",
    [TRN, THALAMIC_RELAY, STN, PURKINJE, CA1_PYRAMIDAL],
)
async def test_build_neuron_forwards_preset_calcium_dynamics(preset_name: str) -> None:
    """_build_neuron must propagate the preset's CalciumDynamics to the Neuron.

    Without this, every preset would silently fall back to a default
    auto-instantiated CalciumDynamics (alpha_ca=1e-4, tau_ca=200 ms),
    masking each preset's tuned values.  For TRN this collapses the HP92
    rebound burst (preset wants alpha_ca=1.2e-5 / tau_ca=20 ms — 8.3× and
    10× different from defaults).  This test asserts the bug class is
    fixed at the build-neuron level rather than only verifying the
    downstream simulation behavior.

    Args:
        preset_name: Name of a preset that overrides calcium_dynamics.
    """
    ns = _make_neuron_state()
    with patch.object(NeuronState, "get_state", new=_make_get_state_fn({})):
        [_ async for _ in ns.load_neuron_preset(preset_name)]
    neuron = ns._build_neuron()

    expected = NEURON_PRESETS[preset_name]().calcium_dynamics
    assert expected is not None, (
        f"Test fixture mismatch: {preset_name} preset must have "
        f"calcium_dynamics set for this regression test to apply"
    )
    actual = neuron.calcium_dynamics
    assert actual is not None, (
        f"{preset_name}: built neuron has no calcium_dynamics — "
        f"_build_neuron is dropping the preset's tuned values."
    )
    assert actual.alpha_ca == pytest.approx(expected.alpha_ca), (
        f"{preset_name}: built neuron alpha_ca={actual.alpha_ca} but "
        f"preset alpha_ca={expected.alpha_ca}"
    )
    assert actual.tau_ca == pytest.approx(expected.tau_ca), (
        f"{preset_name}: built neuron tau_ca={actual.tau_ca} but "
        f"preset tau_ca={expected.tau_ca}"
    )


async def test_trn_hyperpolarization_burst_via_ui_build_neuron() -> None:
    """End-to-end TRN HP92 rebound burst exercised via the UI's _build_neuron path.

    Loads the TRN preset into a NeuronState, builds a neuron via the UI's
    own ``_build_neuron`` method (the same code the live Reflex app uses
    when the user clicks Run), then runs the HYPERPOLARIZATION_STEPS
    protocol via :func:`simulate_current_clamp_batch` and asserts each deeper sweep
    (-1.2 to -2.0 µA/cm²) produces a 5+ spike rebound burst at 200–600 Hz.

    This covers the regression discovered when the user reported only ~2
    visible spikes per sweep in the UI: the previous version of
    ``_build_neuron`` silently dropped the preset's calcium_dynamics and
    used the auto-instantiated default (alpha_ca=1e-4, tau_ca=200 ms),
    which collapsed the burst after the first spike.  An assertion-only
    fix in the simulation domain is insufficient — the UI build path must
    be exercised end-to-end.
    """
    import neuroclamp
    from neuroclamp.clamp_simulations import simulate_current_clamp_batch
    from neuroclamp.presets import build_protocol_from_preset

    ns = _make_neuron_state()
    with patch.object(NeuronState, "get_state", new=_make_get_state_fn({})):
        [_ async for _ in ns.load_neuron_preset(TRN)]
    neuron = ns._build_neuron()

    # Sanity: assert the preset's tuned calcium dynamics survived the
    # build-neuron step (this is what the parametrised regression test
    # above exercises in isolation).
    assert neuron.calcium_dynamics is not None
    assert neuron.calcium_dynamics.alpha_ca == pytest.approx(1.2e-5)
    assert neuron.calcium_dynamics.tau_ca == pytest.approx(20.0)

    # Run the multi-sweep protocol via simulate_current_clamp_batch (the
    # same call the UI makes for multi-sweep current-clamp runs).
    protocol = build_protocol_from_preset(HYPERPOLARIZATION_STEPS, neuron_preset=TRN)
    results = list(simulate_current_clamp_batch(neuron, protocol))

    # The deeper sweeps (indices 0, 1, 2 — currents -2.0, -1.6, -1.2 µA/cm²)
    # must each produce a post-release LTS rebound burst.
    for sweep_idx in (0, 1, 2):
        result = results[sweep_idx]
        time_arr = np.asarray(result["time"])
        v_arr = np.asarray(result["voltage"])
        ap_result = neuroclamp.analyze_aps(time_arr, v_arr)
        analysis = neuroclamp.analyze_bursts(
            ap_result, total_duration_ms=float(time_arr[-1] - time_arr[0])
        )

        # Pipeline smoke check on the UI burst path.  The default-fixed
        # size cap (issue #290) reclassifies the full LTS rebound as tonic,
        # so the rebound itself is pinned from the spike train below — a
        # phenotype-matching cold-start cluster must not be allowed to mask
        # a regression in _build_neuron propagation.
        assert analysis.burst_count >= 1, (
            f"UI-build-path sweep {sweep_idx}: expected analyze_bursts to "
            f"resolve ≥1 cluster, got burst_count={analysis.burst_count}, "
            f"total APs={ap_result.spike_count}."
        )

        sweep = np.asarray(protocol[sweep_idx])
        neg_idx = np.flatnonzero(sweep < 0.0)
        release_idx = min(int(neg_idx[-1]) + 1, time_arr.size - 1)
        release_ms = float(time_arr[release_idx])
        n_spikes, freq = post_release_rebound(time_arr, v_arr, release_ms)
        assert 5 <= n_spikes <= 20, (
            f"UI-build-path sweep {sweep_idx}: expected a 5–20 spike "
            f"post-release LTS rebound, got {n_spikes} spikes after "
            f"release at {release_ms:.0f} ms.  This regression points at "
            f"_build_neuron — a preset attribute (calcium_dynamics, channel "
            f"factory, etc.) is likely not propagated to the built Neuron."
        )
        assert freq is not None and 200.0 <= freq <= 600.0, (
            f"UI-build-path sweep {sweep_idx}: expected 200–600 Hz "
            f"intra-burst frequency for the LTS rebound, got {freq} Hz."
        )


async def test_load_neuron_preset_unknown_name_is_ignored() -> None:
    """load_neuron_preset silently ignores an unknown preset name."""
    ns = _make_neuron_state()
    before = ns.active_neuron_type
    [_ async for _ in ns.load_neuron_preset("NonExistentNeuron")]
    assert ns.active_neuron_type == before


async def test_load_neuron_preset_preserves_stored_traces() -> None:
    """load_neuron_preset retains stored traces so neuron types can be compared."""
    sim_st = _make_state()
    sim_st._stored_traces = [_make_sweep()]
    ns = _make_neuron_state()
    with patch.object(
        NeuronState,
        "get_state",
        new=_make_get_state_fn({SimulationState: sim_st}),
    ):
        [_ async for _ in ns.load_neuron_preset(CORTICAL_PYRAMIDAL)]
    assert len(sim_st._stored_traces) == 1


async def test_load_neuron_preset_keeps_sweeps_when_stored() -> None:
    """load_neuron_preset preserves current_sweeps when stored traces exist.

    When the user stores a trace and then changes neuron type, the previous
    simulation should remain visible in the figure alongside the stored trace.
    """
    sim_st = _make_state()
    sim_st._stored_traces = [_make_sweep()]
    sim_st._current_sweeps = [_make_sweep()]
    ns = _make_neuron_state()
    with patch.object(
        NeuronState,
        "get_state",
        new=_make_get_state_fn({SimulationState: sim_st}),
    ):
        [_ async for _ in ns.load_neuron_preset(CORTICAL_PYRAMIDAL)]
    assert len(sim_st._current_sweeps) == 1


async def test_load_neuron_preset_clears_sweeps_without_stored() -> None:
    """load_neuron_preset clears current_sweeps when no stored traces exist.

    Without stored traces the previous simulation is stale and should be
    removed so the figure does not show results from the wrong neuron type.
    """
    sim_st = _make_state()
    sim_st._stored_traces = []
    sim_st._current_sweeps = [_make_sweep()]
    ns = _make_neuron_state()
    with patch.object(
        NeuronState,
        "get_state",
        new=_make_get_state_fn({SimulationState: sim_st}),
    ):
        [_ async for _ in ns.load_neuron_preset(CORTICAL_PYRAMIDAL)]
    assert len(sim_st._current_sweeps) == 0


def test_store_trace_label_includes_neuron_type() -> None:
    """store_trace includes the active neuron type in the stored trace label."""
    s = _make_state()
    s._label_neuron_type = CORTICAL_PYRAMIDAL
    s._current_sweeps = [_make_sweep()]
    s.store_trace()
    assert CORTICAL_PYRAMIDAL in s._stored_traces[0].label


# ---------------------------------------------------------------------------
# Neuron-type protocol adjustments
# ---------------------------------------------------------------------------


async def test_protocol_preset_with_active_neuron_type_applies_adjustment() -> None:
    """Repetitive Firing with Thalamic Relay applies a depolarizing adjustment."""
    ps = _make_protocol_state()
    mock_neuron = MagicMock()
    mock_neuron.active_neuron_type = THALAMIC_RELAY
    with patch.object(
        ProtocolState, "get_state", new=_make_get_state_fn({NeuronState: mock_neuron})
    ):
        [_ async for _ in ps.load_protocol_preset(REPETITIVE_FIRING)]
    assert ps.min_stimulus > 0.0


async def test_protocol_preset_without_active_neuron_type_uses_base_params() -> None:
    """Repetitive Firing with no active neuron type uses the base stimulus."""
    ps = _make_protocol_state()
    mock_neuron = MagicMock()
    mock_neuron.active_neuron_type = ""
    with patch.object(
        ProtocolState, "get_state", new=_make_get_state_fn({NeuronState: mock_neuron})
    ):
        [_ async for _ in ps.load_protocol_preset(REPETITIVE_FIRING)]
    assert ps.min_stimulus == pytest.approx(15.0)


async def test_protocol_preset_with_no_adjustment_entry_uses_base_params() -> None:
    """Repetitive Firing with Squid Giant Axon active falls through to base duration.

    SGA has no Repetitive Firing adjustment, so the base preset value (180 ms)
    should be used unchanged.
    """
    ps = _make_protocol_state()
    mock_neuron = MagicMock()
    mock_neuron.active_neuron_type = SQUID_GIANT_AXON
    with patch.object(
        ProtocolState, "get_state", new=_make_get_state_fn({NeuronState: mock_neuron})
    ):
        [_ async for _ in ps.load_protocol_preset(REPETITIVE_FIRING)]
    assert ps.stimulus_duration == pytest.approx(180.0)


async def test_protocol_preset_dopaminergic_repetitive_firing_long_duration() -> None:
    """Dopaminergic Neuron + Repetitive Firing sets stimulus_duration to 3000 ms."""
    ps = _make_protocol_state()
    mock_neuron = MagicMock()
    mock_neuron.active_neuron_type = DOPAMINERGIC
    with patch.object(
        ProtocolState, "get_state", new=_make_get_state_fn({NeuronState: mock_neuron})
    ):
        [_ async for _ in ps.load_protocol_preset(REPETITIVE_FIRING)]
    assert ps.stimulus_duration == pytest.approx(3000.0)


# ---------------------------------------------------------------------------
# store_trace / clear_stored_traces
# ---------------------------------------------------------------------------


def test_store_trace_appends_to_stored_traces() -> None:
    """store_trace promotes the current sweep to stored_traces."""
    s = _make_state()
    s._current_sweeps = [_make_sweep()]
    assert len(s._stored_traces) == 0
    s.store_trace()
    assert len(s._stored_traces) == 1


def test_store_trace_sets_stored_label() -> None:
    """store_trace labels the stored entry with index and neuron type."""
    s = _make_state()
    s._current_sweeps = [_make_sweep()]
    s.store_trace()
    assert s._stored_traces[0].label == f"Stored 1 ({s._label_neuron_type})"


def test_store_trace_twice_increments_label() -> None:
    """Calling store_trace twice creates sequentially numbered labels."""
    s = _make_state()
    s._current_sweeps = [_make_sweep()]
    s.store_trace()
    s.store_trace()
    assert len(s._stored_traces) == 2
    assert s._stored_traces[1].label == f"Stored 2 ({s._label_neuron_type})"


def test_store_trace_does_nothing_when_no_result() -> None:
    """store_trace is a no-op when current_sweeps is empty."""
    s = _make_state()
    assert len(s._current_sweeps) == 0
    s.store_trace()
    assert len(s._stored_traces) == 0


def test_clear_stored_traces_empties_list() -> None:
    """clear_stored_traces removes all entries from stored_traces."""
    s = _make_state()
    s._stored_traces = [_make_sweep(), _make_sweep()]
    assert len(s._stored_traces) == 2
    s.clear_stored_traces()
    assert len(s._stored_traces) == 0


def test_has_stored_traces_false_when_empty() -> None:
    """has_stored_traces is False when no traces have been stored."""
    s = _make_state()
    assert s.has_stored_traces is False


def test_has_stored_traces_true_after_store() -> None:
    """has_stored_traces is True after store_trace is called."""
    s = _make_state()
    s._current_sweeps = [_make_sweep()]
    s.store_trace()
    assert s.has_stored_traces is True


def test_stored_trace_chips_follow_store_and_clear() -> None:
    """Each stored trace has a chip with its label and color; clearing empties them."""
    s = _make_state()
    s._current_sweeps = [_make_sweep()]
    assert s.stored_trace_chips == []
    s.store_trace()
    s.store_trace()
    assert [(c.label, c.color) for c in s.stored_trace_chips] == [
        (t.label, t.color) for t in s._stored_traces
    ]
    assert len({c.color for c in s.stored_trace_chips}) == 2
    s.clear_stored_traces()
    assert s.stored_trace_chips == []


def test_stored_trace_keeps_only_the_plotted_traces() -> None:
    """A stored trace keeps time, response and stimulus, and drops the rest."""
    s = _make_state()
    current = _make_sweep()
    s._current_sweeps = [current]
    s.store_trace()
    stored = s._stored_traces[0]
    np.testing.assert_array_equal(stored.time, current.time)
    np.testing.assert_array_equal(stored.voltage, current.voltage)
    np.testing.assert_array_equal(stored.total_current, current.total_current)
    np.testing.assert_array_equal(stored.stimulus, current.stimulus)
    assert stored.clamp_mode == current.clamp_mode
    assert stored.dvdt.size == 0
    assert stored.channel_currents == {}
    assert stored.channel_gating == {}
    assert current.channel_currents, "the current sweep keeps its channels"


async def test_set_clamp_mode_to_current_resets_protocol_type() -> None:
    """set_clamp_mode('Current Clamp') resets protocol_type to the first CC option."""
    ps = _make_protocol_state()
    ps.clamp_mode = "Voltage Clamp"
    ps.protocol_type = "Ramp"
    with patch.object(ProtocolState, "get_state", new=_make_get_state_fn({})):
        [_ async for _ in ps.set_clamp_mode("Current Clamp")]
    assert ps.protocol_type == constants.CURRENT_PROTOCOLS[0]


async def test_set_clamp_mode_to_voltage_resets_protocol_type() -> None:
    """set_clamp_mode('Voltage Clamp') resets protocol_type to the first VC option."""
    ps = _make_protocol_state()
    with patch.object(ProtocolState, "get_state", new=_make_get_state_fn({})):
        [_ async for _ in ps.set_clamp_mode("Voltage Clamp")]
    assert ps.protocol_type == constants.VOLTAGE_PROTOCOLS[0]


# ---------------------------------------------------------------------------
# protocol_options computed var
# ---------------------------------------------------------------------------


def test_protocol_options_current_clamp() -> None:
    """protocol_options returns the current clamp list when mode is Current Clamp."""
    ps = _make_protocol_state()
    ps.clamp_mode = "Current Clamp"
    assert ps.protocol_options == constants.CURRENT_PROTOCOLS


def test_protocol_options_voltage_clamp() -> None:
    """protocol_options returns the voltage clamp list when mode is Voltage Clamp."""
    ps = _make_protocol_state()
    ps.clamp_mode = "Voltage Clamp"
    assert ps.protocol_options == constants.VOLTAGE_PROTOCOLS


# ---------------------------------------------------------------------------
# can_run_continuous computed var
# ---------------------------------------------------------------------------


def test_can_run_continuous_true_for_step_single_sweep() -> None:
    """can_run_continuous is True for a single-step Step protocol (min == max)."""
    ps = _make_protocol_state()
    ps.protocol_type = "Step"
    ps.min_stimulus = 10.0
    ps.max_stimulus = 10.0
    ps.stimulus_step = 0.0
    assert ps.can_run_continuous is True


def test_can_run_continuous_false_for_step_multi_sweep() -> None:
    """can_run_continuous is False for a multi-sweep Step protocol."""
    ps = _make_protocol_state()
    ps.protocol_type = "Step"
    ps.min_stimulus = -10.0
    ps.max_stimulus = 20.0
    ps.stimulus_step = 2.5
    assert ps.can_run_continuous is False


def test_can_run_continuous_true_for_ramp() -> None:
    """can_run_continuous is True for the Ramp protocol."""
    ps = _make_protocol_state()
    ps.protocol_type = "Ramp"
    assert ps.can_run_continuous is True


def test_can_run_continuous_false_for_inactivation() -> None:
    """can_run_continuous is False for the multi-sweep Inactivation protocol."""
    ps = _make_protocol_state()
    ps.protocol_type = INACTIVATION_PROTOCOL
    assert ps.can_run_continuous is False


# ---------------------------------------------------------------------------
# Stimulus range setters — constraint logic
# ---------------------------------------------------------------------------


def test_set_max_stimulus_auto_sets_step_when_range_opens() -> None:
    """set_max_stimulus auto-sets stimulus_step to 1.0 when min != max and step is 0."""
    ps = _make_protocol_state()
    ps.min_stimulus = 10.0
    ps.max_stimulus = 10.0
    ps.stimulus_step = 0.0
    ps.set_max_stimulus(20.0)
    assert ps.max_stimulus == 20.0
    assert ps.stimulus_step == 1.0


def test_set_min_stimulus_auto_sets_step_when_range_opens() -> None:
    """set_min_stimulus auto-sets stimulus_step to 1.0 when min != max and step is 0."""
    ps = _make_protocol_state()
    ps.min_stimulus = 10.0
    ps.max_stimulus = 10.0
    ps.stimulus_step = 0.0
    ps.set_min_stimulus(0.0)
    assert ps.min_stimulus == 0.0
    assert ps.stimulus_step == 1.0


def test_set_max_stimulus_does_not_change_step_when_already_nonzero() -> None:
    """set_max_stimulus leaves stimulus_step unchanged when it is already non-zero."""
    ps = _make_protocol_state()
    ps.min_stimulus = 0.0
    ps.max_stimulus = 20.0
    ps.stimulus_step = 5.0
    ps.set_max_stimulus(30.0)
    assert ps.stimulus_step == 5.0


def test_set_stimulus_step_zero_rejected_when_range_open() -> None:
    """set_stimulus_step resets to 1.0 when 0 is submitted in multi-sweep mode.

    Resetting to 1.0 (rather than keeping the previous value) guarantees a
    state change, which forces Reflex to emit a delta and snap the controlled
    input back to the validated value.
    """
    ps = _make_protocol_state()
    ps.min_stimulus = 0.0
    ps.max_stimulus = 20.0
    ps.stimulus_step = 5.0
    ps.set_stimulus_step(0.0)
    assert ps.stimulus_step == 1.0


def test_set_stimulus_step_negative_rejected_when_range_open() -> None:
    """set_stimulus_step resets to 1.0 for negative values in multi-sweep mode."""
    ps = _make_protocol_state()
    ps.min_stimulus = 0.0
    ps.max_stimulus = 20.0
    ps.stimulus_step = 5.0
    ps.set_stimulus_step(-1.0)
    assert ps.stimulus_step == 1.0


def test_set_stimulus_step_rejection_always_changes_state() -> None:
    """Rejected step values always mutate stimulus_step so Reflex emits a delta.

    Even when the previous step was already 1.0, a rejected value must still
    produce a state change so the frontend controlled input snaps back.
    """
    ps = _make_protocol_state()
    ps.min_stimulus = 0.0
    ps.max_stimulus = 20.0
    ps.stimulus_step = 1.0
    ps.set_stimulus_step(0.0)
    assert ps.stimulus_step == 1.0


def test_set_stimulus_step_zero_accepted_when_single_sweep() -> None:
    """set_stimulus_step accepts 0 when min_stimulus == max_stimulus."""
    ps = _make_protocol_state()
    ps.min_stimulus = 10.0
    ps.max_stimulus = 10.0
    ps.stimulus_step = 5.0
    ps.set_stimulus_step(0.0)
    assert ps.stimulus_step == 0.0


# ---------------------------------------------------------------------------
# Sweep mode toggle — set_step_multi_sweep / set_single_stimulus
# ---------------------------------------------------------------------------


def test_set_single_stimulus_mirrors_to_both_fields() -> None:
    """set_single_stimulus updates both min_stimulus and max_stimulus."""
    ps = _make_protocol_state()
    ps.min_stimulus = 5.0
    ps.max_stimulus = 5.0
    ps.set_single_stimulus(12.5)
    assert ps.min_stimulus == 12.5
    assert ps.max_stimulus == 12.5


def test_set_single_stimulus_invalid_input_keeps_bounds_synced() -> None:
    """Invalid input is rejected; min and max remain equal (no desync)."""
    ps = _make_protocol_state()
    ps.min_stimulus = 7.0
    ps.max_stimulus = 7.0
    ps.set_single_stimulus("not a number")
    assert ps.min_stimulus == 7.0
    assert ps.max_stimulus == 7.0


def test_set_step_multi_sweep_off_collapses_max_to_min() -> None:
    """Toggling multi-sweep off collapses max onto min and zeroes step."""
    ps = _make_protocol_state()
    ps.min_stimulus = 5.0
    ps.max_stimulus = 15.0
    ps.stimulus_step = 2.5
    ps.set_step_multi_sweep(False)
    assert ps.max_stimulus == 5.0
    assert ps.stimulus_step == 0.0
    assert ps.is_step_single_sweep is True


def test_set_step_multi_sweep_off_memoises_range_and_step() -> None:
    """Multi → Single transition saves (max - min) and step into backend memo."""
    ps = _make_protocol_state()
    ps.min_stimulus = 5.0
    ps.max_stimulus = 15.0
    ps.stimulus_step = 2.5
    ps.set_step_multi_sweep(False)
    assert ps._last_multi_range_delta == 10.0
    assert ps._last_multi_step == 2.5


def test_set_step_multi_sweep_on_restores_remembered_range() -> None:
    """Single → Multi restores the delta/step memoised on the previous toggle."""
    ps = _make_protocol_state()
    ps.min_stimulus = 5.0
    ps.max_stimulus = 15.0
    ps.stimulus_step = 2.5
    ps.set_step_multi_sweep(False)
    ps.set_step_multi_sweep(True)
    assert ps.min_stimulus == 5.0
    assert ps.max_stimulus == 15.0
    assert ps.stimulus_step == 2.5


def test_set_step_multi_sweep_on_uses_defaults_on_first_toggle() -> None:
    """Toggling fresh single → multi uses the initialized memo defaults."""
    ps = _make_protocol_state()
    # Initial state: min == max == 10, step == 0 (single sweep).
    ps.set_step_multi_sweep(True)
    assert ps.min_stimulus == 10.0
    assert ps.max_stimulus == 10.0 + ps._last_multi_range_delta
    assert ps.stimulus_step == ps._last_multi_step


def test_set_step_multi_sweep_off_when_already_single_preserves_memo() -> None:
    """A redundant off → off toggle must not clobber the memoised range."""
    ps = _make_protocol_state()
    ps.min_stimulus = 10.0
    ps.max_stimulus = 10.0
    ps.stimulus_step = 0.0
    prior_delta = ps._last_multi_range_delta
    prior_step = ps._last_multi_step
    ps.set_step_multi_sweep(False)
    assert ps._last_multi_range_delta == prior_delta
    assert ps._last_multi_step == prior_step


# ---------------------------------------------------------------------------
# continuous_active computed var
# ---------------------------------------------------------------------------


def test_continuous_active_false_by_default() -> None:
    """continuous_active is False when neither flag is set."""
    s = _make_state()
    assert s.continuous_active is False


def test_continuous_active_false_when_mode_only() -> None:
    """continuous_active is False when continuous_mode is True but loop not running."""
    s = _make_state()
    s.continuous_mode = True
    assert s.continuous_active is False


def test_continuous_active_false_when_loop_only() -> None:
    """continuous_active is False when loop is running but mode is False."""
    s = _make_state()
    s.continuous_loop_running = True
    assert s.continuous_active is False


def test_continuous_active_true_when_both_set() -> None:
    """continuous_active is True when both continuous_mode and the loop are active."""
    s = _make_state()
    s.continuous_mode = True
    s.continuous_loop_running = True
    assert s.continuous_active is True


# ---------------------------------------------------------------------------
# toggle_continuous_mode state transitions
# ---------------------------------------------------------------------------


def test_toggle_continuous_mode_sets_continuous_mode_true() -> None:
    """toggle_continuous_mode enables continuous_mode when the loop is not running."""
    s = _make_state()
    assert s.continuous_loop_running is False
    s.toggle_continuous_mode()
    assert s.continuous_mode is True


def test_toggle_continuous_mode_clears_continuous_mode_when_running() -> None:
    """toggle_continuous_mode disables continuous_mode when the loop is running."""
    s = _make_state()
    s.continuous_loop_running = True
    s.continuous_mode = True
    s.toggle_continuous_mode()
    assert s.continuous_mode is False


# ---------------------------------------------------------------------------
# filtered_log_entries computed var
# ---------------------------------------------------------------------------


def _make_log_record(level: str, message: str) -> UILogRecord:
    """Return a minimal UILogRecord for testing."""
    return UILogRecord(
        timestamp="2026-01-01T00:00:00Z",
        level=level,
        logger_name="test",
        message=message,
    )


def test_filtered_log_entries_returns_all_at_debug() -> None:
    """filtered_log_entries returns all records when filter is DEBUG."""
    s = _make_log_state()
    s.log_level_filter = "DEBUG"
    s.log_entries = [
        _make_log_record("DEBUG", "dbg"),
        _make_log_record("INFO", "info"),
        _make_log_record("WARNING", "warn"),
        _make_log_record("ERROR", "err"),
    ]
    assert len(s.filtered_log_entries) == 4


def test_filtered_log_entries_filters_below_info() -> None:
    """filtered_log_entries omits DEBUG entries when filter is INFO."""
    s = _make_log_state()
    s.log_level_filter = "INFO"
    s.log_entries = [
        _make_log_record("DEBUG", "dbg"),
        _make_log_record("INFO", "info"),
        _make_log_record("WARNING", "warn"),
    ]
    result = s.filtered_log_entries
    assert len(result) == 2
    assert all(e.level != "DEBUG" for e in result)


def test_filtered_log_entries_only_errors_at_error_level() -> None:
    """filtered_log_entries returns only ERROR records when filter is ERROR."""
    s = _make_log_state()
    s.log_level_filter = "ERROR"
    s.log_entries = [
        _make_log_record("DEBUG", "dbg"),
        _make_log_record("INFO", "info"),
        _make_log_record("WARNING", "warn"),
        _make_log_record("ERROR", "err"),
    ]
    result = s.filtered_log_entries
    assert len(result) == 1
    assert result[0].level == "ERROR"


def test_filtered_log_entries_newest_first() -> None:
    """filtered_log_entries returns entries in reverse order (newest first)."""
    s = _make_log_state()
    s.log_level_filter = "DEBUG"
    s.log_entries = [
        _make_log_record("INFO", "first"),
        _make_log_record("INFO", "second"),
        _make_log_record("INFO", "third"),
    ]
    result = s.filtered_log_entries
    assert result[0].message == "third"
    assert result[-1].message == "first"


def test_filtered_log_entries_empty_when_no_entries() -> None:
    """filtered_log_entries returns an empty list when log_entries is empty."""
    s = _make_log_state()
    assert s.filtered_log_entries == []


# ---------------------------------------------------------------------------
# toggle_hover
# ---------------------------------------------------------------------------


def test_show_hover_defaults_to_true() -> None:
    """show_hover is True on a freshly created SimulationState."""
    s = _make_state()
    assert s.show_hover is True


def test_toggle_hover_disables_when_on() -> None:
    """toggle_hover sets show_hover to False when it was True."""
    s = _make_state()
    assert s.show_hover is True
    s.toggle_hover()
    assert s.show_hover is False


def test_toggle_hover_enables_when_off() -> None:
    """toggle_hover sets show_hover to True when it was False."""
    s = _make_state()
    s.show_hover = False
    s.toggle_hover()
    assert s.show_hover is True


def test_toggle_hover_returns_call_script() -> None:
    """toggle_hover returns a non-None value (the rx.call_script event)."""
    s = _make_state()
    result = s.toggle_hover()
    assert result is not None


def test_toggle_hover_twice_restores_original_state() -> None:
    """Calling toggle_hover twice leaves show_hover unchanged."""
    s = _make_state()
    original = s.show_hover
    s.toggle_hover()
    s.toggle_hover()
    assert s.show_hover is original


def _script_text(event: Any) -> str:
    """Return the JavaScript source carried by an ``rx.call_script`` event.

    Args:
        event: The event spec returned by an event handler.

    Returns:
        The script source, decoded from the JS string literal Reflex renders.
    """
    return json.loads(str(event.args[0][1]))


def test_toggle_hover_off_hides_hover_readout() -> None:
    """Turning hover off also hides a multi-sweep readout that is showing."""
    s = _make_state()
    s._current_sweeps = [_make_sweep(), _make_sweep()]
    script = _script_text(s.toggle_hover())
    assert "hovermode:false" in script
    assert constants.HOVER_READOUT_ID in script


def test_toggle_hover_on_restores_multi_sweep_hovermode() -> None:
    """Turning hover back on restores the multi-sweep hovermode the readout needs."""
    s = _make_state()
    s._current_sweeps = [_make_sweep(), _make_sweep()]
    s.show_hover = False
    script = _script_text(s.toggle_hover())
    assert 'hovermode:"x"' in script
    assert constants.HOVER_READOUT_ID not in script


def test_figure_js_attaches_hover_readout_for_multi_sweep() -> None:
    """Multi-sweep figure renders (re-)attach the hover readout module."""
    s = _make_state()
    s._current_sweeps = [_make_sweep(), _make_sweep()]
    vis = _make_visibility_state()
    assert _HOVER_READOUT_JS in (s._apply_visibility_js(vis) or "")
    assert _HOVER_READOUT_JS in s._build_fetch_figure_js("token", vis)


def test_figure_js_omits_hover_readout_for_single_sweep() -> None:
    """Single-sweep figure renders keep the Plotly tooltip and skip the readout."""
    s = _make_state()
    s._current_sweeps = [_make_sweep()]
    vis = _make_visibility_state()
    assert _HOVER_READOUT_JS not in (s._apply_visibility_js(vis) or "")
    assert _HOVER_READOUT_JS not in s._build_fetch_figure_js("token", vis)


# ---------------------------------------------------------------------------
# _build_protocols label generation
# ---------------------------------------------------------------------------


def test_build_protocols_single_sweep_current_clamp_has_empty_label() -> None:
    """Single-sweep current clamp protocol returns an empty sweep label."""
    ps = _make_protocol_state()
    ps.clamp_mode = "Current Clamp"
    ps.protocol_type = "Step"
    ps.min_stimulus = 10.0
    ps.max_stimulus = 10.0
    ps.stimulus_step = 0.0
    result = ps._build_protocols()
    assert len(result) == 1
    assert result[0][1] == ""


def test_build_protocols_multi_sweep_current_clamp_labels_contain_unit() -> None:
    """Multi-sweep current clamp Step protocol labels include µA/cm² unit."""
    ps = _make_protocol_state()
    ps.clamp_mode = "Current Clamp"
    ps.protocol_type = "Step"
    ps.min_stimulus = 0.0
    ps.max_stimulus = 10.0
    ps.stimulus_step = 5.0
    result = ps._build_protocols()
    # 0 to 10 in steps of 5 → [0, 5, 10] = 3 sweeps
    assert len(result) == 3
    for _arr, label in result:
        assert label != ""
        assert "µA/cm²" in label


def test_build_protocols_multi_sweep_current_clamp_label_values() -> None:
    """Multi-sweep current clamp labels match the actual stimulus values."""
    ps = _make_protocol_state()
    ps.clamp_mode = "Current Clamp"
    ps.protocol_type = "Step"
    ps.min_stimulus = 0.0
    ps.max_stimulus = 10.0
    ps.stimulus_step = 5.0
    result = ps._build_protocols()
    labels = [label for _arr, label in result]
    assert labels == ["+0.0 µA/cm²", "+5.0 µA/cm²", "+10.0 µA/cm²"]


def test_build_protocols_single_sweep_voltage_clamp_has_empty_label() -> None:
    """Single-sweep voltage clamp protocol returns an empty sweep label."""
    ps = _make_protocol_state()
    ps.clamp_mode = "Voltage Clamp"
    ps.protocol_type = "Step"
    ps.min_stimulus = -70.0
    ps.max_stimulus = -70.0
    ps.stimulus_step = 0.0
    result = ps._build_protocols()
    assert len(result) == 1
    assert result[0][1] == ""


def test_build_protocols_multi_sweep_voltage_clamp_labels_contain_unit() -> None:
    """Multi-sweep voltage clamp Step protocol labels include mV unit."""
    ps = _make_protocol_state()
    ps.clamp_mode = "Voltage Clamp"
    ps.protocol_type = "Step"
    ps.min_stimulus = -40.0
    ps.max_stimulus = 40.0
    ps.stimulus_step = 20.0
    result = ps._build_protocols()
    # -40 to +40 in steps of 20 → 5 sweeps
    assert len(result) == 5
    for _arr, label in result:
        assert label != ""
        assert "mV" in label


def test_build_protocols_multi_sweep_voltage_clamp_label_values() -> None:
    """Multi-sweep voltage clamp labels match the actual voltage step values."""
    ps = _make_protocol_state()
    ps.clamp_mode = "Voltage Clamp"
    ps.protocol_type = "Step"
    ps.min_stimulus = -40.0
    ps.max_stimulus = 40.0
    ps.stimulus_step = 40.0
    result = ps._build_protocols()
    # -40 to +40 in steps of 40 → [-40, 0, +40] = 3 sweeps
    labels = [label for _arr, label in result]
    assert labels == ["-40 mV", "+0 mV", "+40 mV"]


# ---------------------------------------------------------------------------
# active_protocol_preset tracking
# ---------------------------------------------------------------------------


def test_active_protocol_preset_empty_by_default() -> None:
    """active_protocol_preset is an empty string on a fresh ProtocolState."""
    ps = _make_protocol_state()
    assert ps.active_protocol_preset == ""


async def test_active_protocol_preset_set_on_load() -> None:
    """load_protocol_preset records the preset name in active_protocol_preset."""
    ps = _make_protocol_state()
    with patch.object(ProtocolState, "get_state", new=_make_get_state_fn({})):
        [_ async for _ in ps.load_protocol_preset(REPETITIVE_FIRING)]
    assert ps.active_protocol_preset == REPETITIVE_FIRING


async def test_active_protocol_preset_updated_on_second_load() -> None:
    """active_protocol_preset is overwritten when a different preset is loaded."""
    ps = _make_protocol_state()
    with patch.object(ProtocolState, "get_state", new=_make_get_state_fn({})):
        [_ async for _ in ps.load_protocol_preset(ACTION_POTENTIAL)]
        [_ async for _ in ps.load_protocol_preset(REPETITIVE_FIRING)]
    assert ps.active_protocol_preset == REPETITIVE_FIRING


async def test_set_clamp_mode_clears_active_protocol_preset() -> None:
    """Switching clamp mode clears active_protocol_preset to avoid stale re-application.

    If a Current Clamp preset is active and the user manually switches to
    Voltage Clamp, the preset must be cleared so that a subsequent neuron
    change does not re-apply the old Current Clamp preset and flip the mode back.
    """
    ps = _make_protocol_state()
    ps.active_protocol_preset = REPETITIVE_FIRING
    with patch.object(ProtocolState, "get_state", new=_make_get_state_fn({})):
        [_ async for _ in ps.set_clamp_mode("Voltage Clamp")]
    assert ps.active_protocol_preset == ""


# ---------------------------------------------------------------------------
# load_neuron_preset — protocol override re-application
# ---------------------------------------------------------------------------


async def test_load_neuron_preset_reapplies_active_protocol_overrides() -> None:
    """Switching neuron type re-applies the active protocol preset with new overrides.

    Load 'Repetitive Firing' (Squid defaults: duration=180 ms), then switch to
    SNc Dopaminergic which has a longer 3000 ms duration override and lower
    0.3 µA/cm² stimulus (post-#318 review the cell is a Cav1.3+SK tonic
    pacemaker; ≳1 µA/cm² drives depolarization block, mid-range drive can
    produce abortive doublets).  The protocol params should update
    automatically.
    """
    ns = _make_neuron_state()
    ps = _make_protocol_state()
    ps.active_protocol_preset = REPETITIVE_FIRING
    ps._apply_protocol_preset(REPETITIVE_FIRING)
    sim_st = _make_state()
    with patch.object(
        NeuronState,
        "get_state",
        new=_make_get_state_fn({ProtocolState: ps, SimulationState: sim_st}),
    ):
        [_ async for _ in ns.load_neuron_preset(DOPAMINERGIC)]
    assert ps.stimulus_duration == pytest.approx(3000.0)
    assert ps.min_stimulus == pytest.approx(0.3)


async def test_load_neuron_preset_no_active_protocol_skips_override() -> None:
    """Switching neuron type with no active preset leaves protocol params unchanged."""
    ns = _make_neuron_state()
    ps = _make_protocol_state()
    # active_protocol_preset is empty — no override should be applied
    original_duration = ps.stimulus_duration
    sim_st = _make_state()
    with patch.object(
        NeuronState,
        "get_state",
        new=_make_get_state_fn({ProtocolState: ps, SimulationState: sim_st}),
    ):
        [_ async for _ in ns.load_neuron_preset(DOPAMINERGIC)]
    assert ps.stimulus_duration == pytest.approx(original_duration)


async def test_load_neuron_preset_squid_uses_base_protocol_params() -> None:
    """Switching to Squid Giant Axon applies the base preset params (no adjustments)."""
    ns = _make_neuron_state()
    ps = _make_protocol_state()
    ps.active_protocol_preset = REPETITIVE_FIRING
    ps._apply_protocol_preset(REPETITIVE_FIRING)
    sim_st = _make_state()
    with patch.object(
        NeuronState,
        "get_state",
        new=_make_get_state_fn({ProtocolState: ps, SimulationState: sim_st}),
    ):
        [_ async for _ in ns.load_neuron_preset(SQUID_GIANT_AXON)]
    # Squid Giant Axon has no Repetitive Firing entry in NEURON_PROTOCOL_ADJUSTMENTS
    assert ps.stimulus_duration == pytest.approx(180.0)
    assert ps.min_stimulus == pytest.approx(15.0)


async def test_load_neuron_preset_reapplies_protocol_neuron_overrides() -> None:
    """Switching neuron type re-applies PROTOCOL_NEURON_OVERRIDES on top of preset.

    Under 'Na+ Channel Activation' the override zeroes every non-Na-carrying
    channel slider.  Loading Cortical Pyramidal would normally restore those
    sliders to the preset baseline; the override must be re-applied on top
    so they stay at 0.  Cortical's delayed rectifier is M-S Kv (mskv), not
    the HH-classic K — confirms the dynamic per-preset override works.
    """
    ns = _make_neuron_state()
    ps = _make_protocol_state()
    ps.active_protocol_preset = "Na+ Channel Activation"
    ps._apply_protocol_preset("Na+ Channel Activation")
    sim_st = _make_state()
    with patch.object(
        NeuronState,
        "get_state",
        new=_make_get_state_fn({ProtocolState: ps, SimulationState: sim_st}),
    ):
        [_ async for _ in ns.load_neuron_preset(CORTICAL_PYRAMIDAL)]
    # All non-Na-carrying sliders dropped to 0 even though Cortical uses
    # M-S Kv / IM / Ih / KL instead of the HH-classic K.
    assert ns.mskv_g_max == pytest.approx(0.0)
    assert ns.im_g_max == pytest.approx(0.0)
    assert ns.ih_g_max == pytest.approx(0.0)
    assert ns.kl_g_max == pytest.approx(0.0)
    # Na-carrying sliders kept their preset baselines (i.e. not zeroed).
    assert ns.na_g_max > 0.0
    assert ns.nal_g_max > 0.0
    assert ns.inap_g_max > 0.0


# ---------------------------------------------------------------------------
# Na+ Channel Activation override callable + snapshot/restore round-trips
# ---------------------------------------------------------------------------


def test_is_sodium_carrying_classifies_known_channels() -> None:
    """The predicate distinguishes Na from K, Ca, and Goldman-mixed channels."""
    from neuroclamp.channels import (
        make_ical_channel,
        make_ih_channel,
        make_inap_channel,
        make_k_channel,
        make_na_channel,
        make_na_leak_channel,
    )

    assert _is_sodium_carrying(make_na_channel(g_max=1.0))  # gated Na
    assert _is_sodium_carrying(make_na_leak_channel(g_max=1.0))  # Na leak
    assert _is_sodium_carrying(make_inap_channel(g_max=1.0))  # persistent Na
    assert not _is_sodium_carrying(make_k_channel(g_max=1.0))  # gated K
    assert not _is_sodium_carrying(make_ical_channel(g_max=1.0))  # Ca
    assert not _is_sodium_carrying(make_ih_channel(g_max=1.0))  # Goldman


@pytest.mark.parametrize("preset_name", list(NEURON_PRESETS))
def test_na_channel_activation_override_zeroes_only_non_na(preset_name: str) -> None:
    """Override returns ``{slider: 0.0}`` for every non-Na-carrying channel.

    Na-carrying channels (Na, NaL, NaP, NaR variants) are absent from the
    returned dict so their sliders keep the user's prior values.

    Args:
        preset_name: Name of a registered neuron preset.
    """
    overrides = _na_channel_activation_override(preset_name)
    factory = NEURON_PRESETS[preset_name]
    baseline = factory()
    expected_zero_ids = {
        CHANNEL_NAME_TO_ID[ch.name]
        for ch in baseline.channels
        if not _is_sodium_carrying(ch) and ch.name in CHANNEL_NAME_TO_ID
    }
    expected_keys = {f"{ui_id}_g_max" for ui_id in expected_zero_ids}
    assert set(overrides.keys()) == expected_keys
    assert all(value == 0.0 for value in overrides.values())
    # No Na-carrying channel slider in the override.
    na_ids = {
        CHANNEL_NAME_TO_ID[ch.name]
        for ch in baseline.channels
        if _is_sodium_carrying(ch) and ch.name in CHANNEL_NAME_TO_ID
    }
    assert not (set(overrides.keys()) & {f"{ui_id}_g_max" for ui_id in na_ids})


def test_na_channel_activation_override_unknown_preset_returns_empty() -> None:
    """An unknown preset name yields an empty override dict (no crash)."""
    assert _na_channel_activation_override("not-a-real-preset") == {}


def test_na_channel_activation_override_squid_includes_k_and_kl() -> None:
    """Squid Giant Axon: K and KL drop to 0; Na and NaL stay untouched."""
    overrides = _na_channel_activation_override(SQUID_GIANT_AXON)
    assert overrides == {"k_g_max": 0.0, "kl_g_max": 0.0}


def test_na_channel_activation_override_cortical_includes_mskv_and_im() -> None:
    """Cortical Pyramidal: M-S Kv, IM, Ih, KL drop to 0; INaP stays."""
    overrides = _na_channel_activation_override(CORTICAL_PYRAMIDAL)
    assert overrides == {
        "mskv_g_max": 0.0,
        "im_g_max": 0.0,
        "ih_g_max": 0.0,
        "kl_g_max": 0.0,
    }


async def test_protocol_override_restored_on_protocol_switch() -> None:
    """Switching from Na+ Channel Activation restores prior slider values.

    Reproduces the UX bug where leaving the protocol left every non-Na
    slider stuck at 0.  After the snapshot/restore fix, switching to a
    protocol without overrides must restore the user's pre-override values.
    """
    ns = _make_neuron_state()
    ns._apply_neuron_preset(CORTICAL_PYRAMIDAL)
    # User customizes mskv_g_max away from the preset baseline (1.8).
    ns.mskv_g_max = 5.0
    # Activate Na+ Channel Activation: slider drops to 0.
    ns._apply_protocol_overrides(NA_CHANNEL_ACTIVATION)
    assert ns.mskv_g_max == pytest.approx(0.0)
    # Switch to a protocol without an override: snapshot restored.
    ns._apply_protocol_overrides(ACTION_POTENTIAL)
    assert ns.mskv_g_max == pytest.approx(5.0)


async def test_protocol_override_cleared_on_neuron_switch() -> None:
    """Changing neuron preset discards the snapshot.

    The snapshot's keys may reference sliders the new preset doesn't expose;
    holding onto them across a neuron-preset change would silently restore
    stale values when the user later left the protocol.  After the neuron
    switch, the active protocol's override is re-applied to the new preset.
    """
    ns = _make_neuron_state()
    ns._apply_neuron_preset(CORTICAL_PYRAMIDAL)
    ns.mskv_g_max = 5.0
    ns._apply_protocol_overrides(NA_CHANNEL_ACTIVATION)
    assert ns._protocol_override_snapshot != {}
    # Loading a new preset clears the snapshot in _apply_neuron_preset.
    ns._apply_neuron_preset(SQUID_GIANT_AXON)
    assert ns._protocol_override_snapshot == {}


async def test_protocol_override_re_applied_after_neuron_switch() -> None:
    """load_neuron_preset re-applies the active protocol's override on the new preset.

    User loads Cortical, activates Na+ Channel Activation, then switches to
    Squid: the override re-fires on Squid's channels (k, kl drop to 0)
    while Squid's Na/NaL stay at their preset values.
    """
    ns = _make_neuron_state()
    ps = _make_protocol_state()
    ps.active_protocol_preset = NA_CHANNEL_ACTIVATION
    ps._apply_protocol_preset(NA_CHANNEL_ACTIVATION)
    sim_st = _make_state()
    with patch.object(
        NeuronState,
        "get_state",
        new=_make_get_state_fn({ProtocolState: ps, SimulationState: sim_st}),
    ):
        [_ async for _ in ns.load_neuron_preset(SQUID_GIANT_AXON)]
    assert ns.k_g_max == pytest.approx(0.0)
    assert ns.kl_g_max == pytest.approx(0.0)
    assert ns.na_g_max > 0.0
    assert ns.nal_g_max > 0.0


async def test_load_neuron_preset_syncs_figure_clamp_mode() -> None:
    """load_neuron_preset syncs _figure_clamp_mode on SimulationState."""
    ns = _make_neuron_state()
    ps = _make_protocol_state()
    ps.active_protocol_preset = REPETITIVE_FIRING
    ps._apply_protocol_preset(REPETITIVE_FIRING)
    sim_st = _make_state()
    sim_st._figure_clamp_mode = "Voltage Clamp"

    async def _get_state(_self, cls):
        """Return the appropriate state instance for the given class."""
        if cls is ProtocolState:
            return ps
        if cls is SimulationState:
            return sim_st
        return MagicMock()

    with patch.object(NeuronState, "get_state", new=_get_state):
        [_ async for _ in ns.load_neuron_preset(DOPAMINERGIC)]
    assert sim_st._figure_clamp_mode == ps.clamp_mode


# ---------------------------------------------------------------------------
# NeuronState↔Neuron sync regression tests (#232)
# ---------------------------------------------------------------------------


def test_neuron_state_mirrors_all_neuron_config_scalar_fields() -> None:
    """Every Neuron scalar field appears on NeuronState with the correct default.

    This test fails if a new scalar field is added to Neuron without the
    corresponding entry flowing through to NeuronState.
    """
    ns = _make_neuron_state()
    for name in NEURON_CONFIG_SCALAR_FIELDS:
        assert hasattr(ns, name), f"NeuronState missing field: {name}"
        assert getattr(ns, name) == pytest.approx(
            NEURON_CONFIG_SCALAR_DEFAULTS[name]
        ), f"NeuronState.{name} default does not match Neuron"


def test_build_neuron_forwards_all_neuron_config_scalar_fields() -> None:
    """_build_neuron() forwards every scalar field value to the constructed Neuron.

    Mutates each NeuronState field to a widely-spaced sentinel, calls
    _build_neuron(), then checks the resulting Neuron.  Wide spacing (100 *
    index) makes field-swap bugs produce large diffs rather than near-misses.
    Fails if any field is silently dropped in the kwargs construction.
    """
    ns = _make_neuron_state()
    expected: dict[str, float] = {}
    for i, name in enumerate(NEURON_CONFIG_SCALAR_FIELDS):
        sentinel = NEURON_CONFIG_SCALAR_DEFAULTS[name] + 100.0 * (i + 1)
        setattr(ns, name, sentinel)
        expected[name] = sentinel

    neuron = ns._build_neuron()
    for name, value in expected.items():
        assert getattr(neuron, name) == pytest.approx(value), (
            f"_build_neuron dropped field: {name}"
        )


@pytest.mark.parametrize("preset_name", list(NEURON_PRESETS))
def test_neuron_to_ui_state_covers_all_scalar_fields(
    preset_name: str,
) -> None:
    """neuron_to_ui_state() returns a key for every scalar field.

    Parametrized over all presets so that value-forwarding bugs on specific
    presets are caught, not just field presence.  Fails if a new Neuron
    scalar field is missing from the returned dict or has a wrong value.

    Args:
        preset_name: Name of the preset to test.
    """
    neuron = NEURON_PRESETS[preset_name]()
    state = neuron_to_ui_state(neuron)
    for name in NEURON_CONFIG_SCALAR_FIELDS:
        assert name in state, f"neuron_to_ui_state missing key: {name}"
        assert state[name] == pytest.approx(getattr(neuron, name)), (
            f"neuron_to_ui_state value mismatch for: {name}"
        )


# ---------------------------------------------------------------------------
# initialize_defaults
# ---------------------------------------------------------------------------


async def test_initialize_defaults_applies_sga_q10() -> None:
    """initialize_defaults sets Q10 to the SGA preset value (1.0).

    Core regression for issue #235: the SGA preset overrides Q10 to 1.0 but
    Neuron.Q10 defaults to 3.0, so without initialize_defaults the app
    starts with the wrong Q10.
    """
    ns = _make_neuron_state()
    ps = _make_protocol_state()
    sim_st = _make_state()
    with patch.object(
        SimulationState,
        "get_state",
        new=_make_get_state_fn({NeuronState: ns, ProtocolState: ps}),
    ):
        [_ async for _ in sim_st.initialize_defaults()]
    assert ns.Q10 == pytest.approx(1.0)


async def test_initialize_defaults_applies_action_potential_with_sga_adjustment() -> (
    None
):
    """initialize_defaults applies the SGA-specific stimulus_duration=10.0 override.

    The base Action Potential preset uses stimulus_duration=30.0, but the SGA
    neuron-specific adjustment reduces it to 10.0 to elicit exactly one spike.
    Without this override the membrane re-fires within the 30 ms window.
    """
    ns = _make_neuron_state()
    ps = _make_protocol_state()
    sim_st = _make_state()
    with patch.object(
        SimulationState,
        "get_state",
        new=_make_get_state_fn({NeuronState: ns, ProtocolState: ps}),
    ):
        [_ async for _ in sim_st.initialize_defaults()]
    assert ps.stimulus_duration == pytest.approx(10.0)
    assert ps.active_protocol_preset == DEFAULT_PROTOCOL_PRESET
    assert ps.clamp_mode == "Current Clamp"


async def test_initialize_defaults_syncs_simulation_shadows() -> None:
    """initialize_defaults syncs _label_neuron_type and _figure_clamp_mode."""
    ns = _make_neuron_state()
    ps = _make_protocol_state()
    sim_st = _make_state()
    with patch.object(
        SimulationState,
        "get_state",
        new=_make_get_state_fn({NeuronState: ns, ProtocolState: ps}),
    ):
        [_ async for _ in sim_st.initialize_defaults()]
    assert sim_st._label_neuron_type == DEFAULT_NEURON_PRESET
    assert sim_st._figure_clamp_mode == "Current Clamp"


async def test_initialize_defaults_is_idempotent() -> None:
    """Calling initialize_defaults twice leaves state unchanged on the second call."""
    ns = _make_neuron_state()
    ps = _make_protocol_state()
    sim_st = _make_state()
    with patch.object(
        SimulationState,
        "get_state",
        new=_make_get_state_fn({NeuronState: ns, ProtocolState: ps}),
    ):
        [_ async for _ in sim_st.initialize_defaults()]
        q10_after_first = ns.Q10
        duration_after_first = ps.stimulus_duration
        [_ async for _ in sim_st.initialize_defaults()]
    assert ns.Q10 == pytest.approx(q10_after_first)
    assert ps.stimulus_duration == pytest.approx(duration_after_first)


async def test_reset_to_defaults_preserves_current_selection() -> None:
    """reset_to_defaults re-applies the current selection, not the startup defaults.

    The Reset button should restore preset defaults for whichever neuron and
    protocol the user has selected, rather than switching back to the startup
    defaults.  This test sets a non-default neuron and protocol, calls
    reset_to_defaults, and verifies the selection is preserved.
    reset() is patched to a no-op because the Reflex parent-state chain is not
    available in isolated unit tests.
    """
    ns = _make_neuron_state()
    ns.active_neuron_type = CORTICAL_PYRAMIDAL
    ps = _make_protocol_state()
    ps.active_protocol_preset = REPETITIVE_FIRING
    sim_st = _make_state()
    with (
        patch.object(SimulationState, "reset", return_value=None),
        patch.object(NeuronState, "reset", return_value=None),
        patch.object(ProtocolState, "reset", return_value=None),
        patch.object(
            SimulationState,
            "get_state",
            new=_make_get_state_fn({NeuronState: ns, ProtocolState: ps}),
        ),
    ):
        yielded = [e async for e in sim_st.reset_to_defaults()]

    assert ns.active_neuron_type == CORTICAL_PYRAMIDAL
    assert ps.active_protocol_preset == REPETITIVE_FIRING
    assert SimulationState.run_membrane_test in yielded
    assert SimulationState.initialize_defaults not in yielded


# ---------------------------------------------------------------------------
# Analysis results cleared when traces are cleared (issue #271)
# ---------------------------------------------------------------------------


def _prime_analysis(an_st: AnalysisState) -> None:
    """Populate every analysis field on an AnalysisState with non-empty data.

    Args:
        an_st: The AnalysisState instance to populate.
    """
    an_st.ap_metrics = [{"peak_v": 40.0}]
    an_st.ap_summary = {"mean_peak_v": 40.0}
    an_st.ap_is_multi_sweep = True
    an_st.ca_transient_metrics = [{"peak_concentration": "1.0"}]
    an_st.ca_transient_summary = {"transient_count": "1"}
    an_st.burst_metrics = [{"start_time": "10.0"}]
    an_st.burst_summary = {"burst_count": "1"}
    an_st.fi_data = {"current_steps": [0.1]}
    an_st.iv_data = {"voltage_steps": [-70.0]}
    an_st.gv_data = {"conductance": [0.5]}
    an_st.inactivation_data = {"h_normalized": [1.0, 0.5]}
    an_st.tau_v_data = {"voltages": [-40.0, -20.0]}
    an_st.sfa_data = {"isi": [10.0]}
    an_st.hyperpolarization_data = {"sag_ratio": 0.1}
    an_st.phase_plane_data = {"v": [-65.0]}


def _assert_analysis_cleared(an_st: AnalysisState) -> None:
    """Assert that all per-simulation analysis fields are reset to empty defaults.

    Args:
        an_st: The AnalysisState instance to inspect.
    """
    assert an_st.ap_metrics == []
    assert an_st.ap_summary == {}
    assert an_st.ap_is_multi_sweep is False
    assert an_st.ca_transient_metrics == []
    assert an_st.ca_transient_summary == {}
    assert an_st.burst_metrics == []
    assert an_st.burst_summary == {}
    assert an_st.fi_data == {}
    assert an_st.iv_data == {}
    assert an_st.gv_data == {}
    assert an_st.inactivation_data == {}
    assert an_st.tau_v_data == {}
    assert an_st.sfa_data == {}
    assert an_st.hyperpolarization_data == {}
    assert an_st.phase_plane_data == {}


async def test_set_clamp_mode_clears_analysis_results() -> None:
    """set_clamp_mode clears all per-simulation analysis fields on AnalysisState."""
    ps = _make_protocol_state()
    sim_st = _make_state()
    an_st = _make_analysis_state()
    _prime_analysis(an_st)
    with patch.object(
        ProtocolState,
        "get_state",
        new=_make_get_state_fn({SimulationState: sim_st, AnalysisState: an_st}),
    ):
        [_ async for _ in ps.set_clamp_mode("Voltage Clamp")]
    _assert_analysis_cleared(an_st)


async def test_set_clamp_mode_preserves_membrane_test_cache() -> None:
    """set_clamp_mode does not clear membrane test cache on AnalysisState.

    The mt_* fields are fingerprint-based and should survive protocol switches.
    """
    ps = _make_protocol_state()
    sim_st = _make_state()
    an_st = _make_analysis_state()
    an_st.mt_input_resistance = "100 kΩ·cm²"
    an_st.mt_neuron_fingerprint = "abc123"
    with patch.object(
        ProtocolState,
        "get_state",
        new=_make_get_state_fn({SimulationState: sim_st, AnalysisState: an_st}),
    ):
        [_ async for _ in ps.set_clamp_mode("Voltage Clamp")]
    assert an_st.mt_input_resistance == "100 kΩ·cm²"
    assert an_st.mt_neuron_fingerprint == "abc123"


async def test_load_protocol_preset_clears_analysis_results() -> None:
    """load_protocol_preset clears all per-simulation analysis fields."""
    ps = _make_protocol_state()
    sim_st = _make_state()
    an_st = _make_analysis_state()
    _prime_analysis(an_st)
    with patch.object(
        ProtocolState,
        "get_state",
        new=_make_get_state_fn({SimulationState: sim_st, AnalysisState: an_st}),
    ):
        [_ async for _ in ps.load_protocol_preset(ACTION_POTENTIAL)]
    _assert_analysis_cleared(an_st)


async def test_load_neuron_preset_clears_analysis_when_no_stored_traces() -> None:
    """load_neuron_preset clears analysis results when no stored traces exist.

    Without stored traces the simulation sweeps are cleared, so analysis
    results from a previous run should not persist for the new neuron type.
    """
    ns = _make_neuron_state()
    sim_st = _make_state()
    an_st = _make_analysis_state()
    sim_st._stored_traces = []
    _prime_analysis(an_st)
    with patch.object(
        NeuronState,
        "get_state",
        new=_make_get_state_fn({SimulationState: sim_st, AnalysisState: an_st}),
    ):
        [_ async for _ in ns.load_neuron_preset(CORTICAL_PYRAMIDAL)]
    _assert_analysis_cleared(an_st)


async def test_load_neuron_preset_preserves_analysis_with_stored_traces() -> None:
    """load_neuron_preset keeps analysis results when stored traces exist.

    When the user has stored a trace and changes neuron type, the previous
    simulation (and its analysis) remain visible alongside the stored trace.
    """
    ns = _make_neuron_state()
    sim_st = _make_state()
    an_st = _make_analysis_state()
    sim_st._stored_traces = [_make_sweep()]
    _prime_analysis(an_st)
    with patch.object(
        NeuronState,
        "get_state",
        new=_make_get_state_fn({SimulationState: sim_st, AnalysisState: an_st}),
    ):
        [_ async for _ in ns.load_neuron_preset(CORTICAL_PYRAMIDAL)]
    assert an_st.ap_metrics == [{"peak_v": 40.0}]
    assert an_st.fi_data == {"current_steps": [0.1]}


def test_clear_stored_traces_preserves_analysis_results() -> None:
    """clear_stored_traces does not affect analysis results on AnalysisState.

    Analysis results correspond to the current simulation sweeps, not the
    stored reference traces, so removing stored traces must not clear analysis.
    """
    s = _make_state()
    s._stored_traces = [_make_sweep()]
    an_st = _make_analysis_state()
    _prime_analysis(an_st)
    s.clear_stored_traces()
    assert an_st.ap_metrics == [{"peak_v": 40.0}]
    assert an_st.fi_data == {"current_steps": [0.1]}


def test_analysis_state_clear_results_resets_simulation_fields() -> None:
    """clear_results resets per-simulation fields and leaves mt_* fields untouched."""
    an_st = _make_analysis_state()
    _prime_analysis(an_st)
    an_st.mt_input_resistance = "50 kΩ·cm²"
    an_st.mt_neuron_fingerprint = "xyz"
    an_st.clear_results()
    _assert_analysis_cleared(an_st)
    assert an_st.mt_input_resistance == "50 kΩ·cm²"
    assert an_st.mt_neuron_fingerprint == "xyz"


# ---------------------------------------------------------------------------
# Cell-area metadata flowing through NeuronState (#222)
# ---------------------------------------------------------------------------


def test_build_neuron_carries_area_for_cortical_pyramidal() -> None:
    """A built Neuron carries the cortical pyramidal preset's area_cm2."""
    ns = _make_neuron_state()
    ns.active_neuron_type = CORTICAL_PYRAMIDAL
    neuron = ns._build_neuron()
    assert neuron.area_cm2 == pytest.approx(20e-6)


def test_build_neuron_has_no_area_for_squid() -> None:
    """The squid preset has no area_cm2 — built Neuron exposes ``None``."""
    ns = _make_neuron_state()
    ns.active_neuron_type = SQUID_GIANT_AXON
    neuron = ns._build_neuron()
    assert neuron.area_cm2 is None


# ---------------------------------------------------------------------------
# _build_neuron preserves slow-inactivation gates from preset factories
# ---------------------------------------------------------------------------


async def test_build_neuron_preserves_inap_slow_inactivation_for_stn() -> None:
    """STN _build_neuron preserves the INaP sNaP slow inactivation gate (#324).

    Regression: previously _build_neuron rebuilt channels from a per-name
    factory registry in a way that silently disabled INaP slow
    inactivation in the UI.  Visible consequence: STN at +5 µA/cm² ×
    200 ms exits the deepest depol block but settles into a damped
    quasi-plateau around −30 mV instead of autonomous tonic firing.
    Under policy A, _build_neuron preserves the preset's exact channel
    tuple via dataclasses.replace; this test pins that contract.
    """
    ns = _make_neuron_state()
    with patch.object(NeuronState, "get_state", new=_make_get_state_fn({})):
        [_ async for _ in ns.load_neuron_preset(STN)]
    neuron = ns._build_neuron()

    inap = next((ch for ch in neuron.channels if ch.name == "NaP"), None)
    assert inap is not None, "STN preset must include INaP channel"
    gate_names = {g.name for g in inap.gating_variables}
    assert "sNaP" in gate_names, (
        f"INaP slow-inactivation gate sNaP missing from UI-built STN neuron; "
        f"gates present: {sorted(gate_names)}.  Either make_inap_channel "
        f"stopped emitting sNaP, or _build_neuron is overriding the preset's "
        f"INaP factory."
    )


async def test_stn_recovers_from_depol_block_via_ui_build_neuron() -> None:
    """End-to-end #324 regression via UI _build_neuron path.

    Loads the STN preset into a NeuronState (the path the live Reflex app
    uses on Run), builds the neuron through ``_build_neuron``, drives
    +5 µA/cm² × 200 ms and asserts the membrane resumes autonomous tonic
    firing during the post-stim window (max V > 0 mV — APs present, mean V
    < −40 mV — not stuck on a quasi-plateau).

    Without this test, an integration test that bypasses _build_neuron
    happily passes while the live UI silently loses sNaP and stalls
    around −30 mV.
    """
    from neuroclamp.clamp_simulations import simulate_current_clamp
    from neuroclamp.constants import SIM_SAMPLING_FREQ

    ns = _make_neuron_state()
    with patch.object(NeuronState, "get_state", new=_make_get_state_fn({})):
        [_ async for _ in ns.load_neuron_preset(STN)]
    neuron = ns._build_neuron()

    def n_samples(ms: float) -> int:
        """Convert ms to simulation samples."""
        return int(ms * SIM_SAMPLING_FREQ / 1000.0)

    current = np.concatenate(
        [
            np.zeros(n_samples(10.0)),
            np.full(n_samples(200.0), 5.0),
            np.zeros(n_samples(700.0) + 1),
        ]
    )
    result = simulate_current_clamp(neuron, current_external=current)
    post = np.asarray(result["voltage"][n_samples(10.0) + n_samples(200.0) :])
    last_200ms = post[-n_samples(200.0) :]

    assert post.max() > 0.0, (
        f"STN failed to fire post-stim via UI build path: post-stim max V "
        f"= {post.max():.2f} mV (expected APs > 0 mV)"
    )
    assert last_200ms.mean() < -40.0, (
        f"STN settled on quasi-plateau via UI build path: mean V last 200 ms "
        f"= {last_200ms.mean():.2f} mV (expected < −40 mV for autonomous firing)"
    )


async def test_build_neuron_preserves_inap_slow_inactivation_for_cp() -> None:
    """Cortical pyramidal _build_neuron preserves INaP slow inactivation (#327).

    Mirror of the STN regression for cortical pyramidal: ``_build_neuron``
    must forward the preset's INaP factory so that the sNaP gate added in
    #327 round-trips through the UI build path.  make_inap_channel now
    always emits the sNaP gate; this test pins that the round-trip
    preserves it.
    """
    ns = _make_neuron_state()
    with patch.object(NeuronState, "get_state", new=_make_get_state_fn({})):
        [_ async for _ in ns.load_neuron_preset(CORTICAL_PYRAMIDAL)]
    neuron = ns._build_neuron()

    inap = next((ch for ch in neuron.channels if ch.name == "NaP"), None)
    assert inap is not None, "Cortical pyramidal preset must include INaP channel"
    gate_names = {g.name for g in inap.gating_variables}
    assert "sNaP" in gate_names, (
        f"INaP slow-inactivation gate sNaP missing from UI-built cortical "
        f"pyramidal neuron; gates present: {sorted(gate_names)}.  Either "
        f"make_inap_channel stopped emitting sNaP, or _build_neuron is "
        f"overriding the preset's INaP factory."
    )


async def test_build_neuron_preserves_nav12_sNa_for_cortical_pyramidal() -> None:
    """Cortical pyramidal _build_neuron preserves the Nav1.2 sNa12 gate (#327).

    ``_build_neuron`` forwards ``preset_cfg.na_channel_factory`` directly,
    so ``make_nav12_channel`` must round-trip and yield a 3-gate Na channel
    including the sNa12 slow inactivation gate.  Without this, the cortical
    pyramidal cell would lose the fast-Na slow-inactivation gate via the
    UI path even though the preset itself wires it on.
    """
    ns = _make_neuron_state()
    with patch.object(NeuronState, "get_state", new=_make_get_state_fn({})):
        [_ async for _ in ns.load_neuron_preset(CORTICAL_PYRAMIDAL)]
    neuron = ns._build_neuron()

    na = next((ch for ch in neuron.channels if ch.name == "Na"), None)
    assert na is not None, "Cortical pyramidal preset must include core Na channel"
    gate_names = {g.name for g in na.gating_variables}
    assert "sNa12" in gate_names, (
        f"Nav1.2 sNa12 gate missing from UI-built cortical pyramidal "
        f"neuron; gates present: {sorted(gate_names)}.  _build_neuron is "
        f"not forwarding the make_nav12_channel factory."
    )


async def test_cp_recovers_from_depol_block_via_ui_build_neuron() -> None:
    """End-to-end #327 regression via UI _build_neuron path.

    Loads the cortical pyramidal preset into a NeuronState (the path the
    live Reflex app uses on Run), builds the neuron through
    ``_build_neuron``, drives +12 µA/cm² × 200 ms and asserts the
    membrane settles below −50 mV in the last 200 ms of a 700 ms post-stim
    epoch.

    Without this test, an integration test that bypasses _build_neuron
    happily passes while the live UI silently loses sNa or sNaP.
    """
    from neuroclamp.clamp_simulations import simulate_current_clamp
    from neuroclamp.constants import SIM_SAMPLING_FREQ

    ns = _make_neuron_state()
    with patch.object(NeuronState, "get_state", new=_make_get_state_fn({})):
        [_ async for _ in ns.load_neuron_preset(CORTICAL_PYRAMIDAL)]
    neuron = ns._build_neuron()

    def n_samples(ms: float) -> int:
        """Convert ms to simulation samples."""
        return int(ms * SIM_SAMPLING_FREQ / 1000.0)

    current = np.concatenate(
        [
            np.zeros(n_samples(100.0)),
            np.full(n_samples(200.0), 12.0),
            np.zeros(n_samples(700.0) + 1),
        ]
    )
    result = simulate_current_clamp(neuron, current_external=current)
    last_200ms = np.asarray(result["voltage"][-n_samples(200.0) :])
    assert last_200ms.mean() < -50.0, (
        f"Cortical pyramidal failed to recover via UI build path: mean V "
        f"last 200 ms = {last_200ms.mean():.2f} mV (expected < −50 mV)"
    )


async def test_build_neuron_preserves_inap_slow_inactivation_for_ca1() -> None:
    """CA1 pyramidal _build_neuron preserves INaP slow inactivation (#328).

    Mirror of the cortical pyramidal regression for CA1: ``_build_neuron``
    must forward the preset's INaP factory so that the sNaP gate added in
    #328 round-trips through the UI build path.  make_inap_channel now
    always emits the sNaP gate; this test pins that the round-trip
    preserves it.
    """
    ns = _make_neuron_state()
    with patch.object(NeuronState, "get_state", new=_make_get_state_fn({})):
        [_ async for _ in ns.load_neuron_preset(CA1_PYRAMIDAL)]
    neuron = ns._build_neuron()

    inap = next((ch for ch in neuron.channels if ch.name == "NaP"), None)
    assert inap is not None, "CA1 pyramidal preset must include INaP channel"
    gate_names = {g.name for g in inap.gating_variables}
    assert "sNaP" in gate_names, (
        f"INaP slow-inactivation gate sNaP missing from UI-built CA1 "
        f"pyramidal neuron; gates present: {sorted(gate_names)}.  Either "
        f"make_inap_channel stopped emitting sNaP, or _build_neuron is "
        f"overriding the preset's INaP factory."
    )


async def test_build_neuron_preserves_nav12_sNa_for_ca1() -> None:
    """CA1 pyramidal _build_neuron preserves the Nav1.2 sNa12 gate (#328).

    ``_build_neuron`` forwards ``preset_cfg.na_channel_factory`` directly,
    so ``make_nav12_channel`` must round-trip and yield a 3-gate Na channel
    including the sNa12 slow inactivation gate.  Without this, the CA1
    pyramidal cell would lose the fast-Na slow-inactivation gate via the
    UI path even though the preset itself wires it on.
    """
    ns = _make_neuron_state()
    with patch.object(NeuronState, "get_state", new=_make_get_state_fn({})):
        [_ async for _ in ns.load_neuron_preset(CA1_PYRAMIDAL)]
    neuron = ns._build_neuron()

    na = next((ch for ch in neuron.channels if ch.name == "Na"), None)
    assert na is not None, "CA1 pyramidal preset must include core Na channel"
    gate_names = {g.name for g in na.gating_variables}
    assert "sNa12" in gate_names, (
        f"Nav1.2 sNa12 gate missing from UI-built CA1 pyramidal neuron; "
        f"gates present: {sorted(gate_names)}.  _build_neuron is not "
        f"forwarding the make_nav12_channel factory."
    )


async def test_ca1_recovers_from_depol_block_via_ui_build_neuron() -> None:
    """End-to-end #328 regression via UI _build_neuron path.

    Loads the CA1 pyramidal preset into a NeuronState (the path the
    live Reflex app uses on Run), builds the neuron through
    ``_build_neuron``, drives +30 µA/cm² × 200 ms and asserts the
    membrane settles below −50 mV in the last 200 ms of a 700 ms post-stim
    epoch.

    Without this test, an integration test that bypasses _build_neuron
    happily passes while the live UI silently loses sNa or sNaP.
    """
    from neuroclamp.clamp_simulations import simulate_current_clamp
    from neuroclamp.constants import SIM_SAMPLING_FREQ

    ns = _make_neuron_state()
    with patch.object(NeuronState, "get_state", new=_make_get_state_fn({})):
        [_ async for _ in ns.load_neuron_preset(CA1_PYRAMIDAL)]
    neuron = ns._build_neuron()

    def n_samples(ms: float) -> int:
        """Convert ms to simulation samples."""
        return int(ms * SIM_SAMPLING_FREQ / 1000.0)

    current = np.concatenate(
        [
            np.zeros(n_samples(100.0)),
            np.full(n_samples(200.0), 30.0),
            np.zeros(n_samples(700.0) + 1),
        ]
    )
    result = simulate_current_clamp(neuron, current_external=current)
    last_200ms = np.asarray(result["voltage"][-n_samples(200.0) :])
    assert last_200ms.mean() < -50.0, (
        f"CA1 pyramidal failed to recover via UI build path: mean V "
        f"last 200 ms = {last_200ms.mean():.2f} mV (expected < −50 mV)"
    )


async def test_build_neuron_preserves_inap_slow_inactivation_for_purkinje() -> None:
    """Purkinje _build_neuron preserves INaP slow inactivation (#329).

    Mirror of the cortical pyramidal / CA1 regression for Purkinje:
    ``_build_neuron`` must forward the preset's INaP factory so that the
    sNaP gate added in #329 round-trips through the UI build path.
    make_inap_channel now always emits the sNaP gate; this test pins
    that the round-trip preserves it.
    """
    ns = _make_neuron_state()
    with patch.object(NeuronState, "get_state", new=_make_get_state_fn({})):
        [_ async for _ in ns.load_neuron_preset(PURKINJE)]
    neuron = ns._build_neuron()

    inap = next((ch for ch in neuron.channels if ch.name == "NaP"), None)
    assert inap is not None, "Purkinje preset must include INaP channel"
    gate_names = {g.name for g in inap.gating_variables}
    assert "sNaP" in gate_names, (
        f"INaP slow-inactivation gate sNaP missing from UI-built Purkinje "
        f"neuron; gates present: {sorted(gate_names)}.  Either "
        f"make_inap_channel stopped emitting sNaP, or _build_neuron is "
        f"overriding the preset's INaP factory."
    )


async def test_build_neuron_preserves_purkinje_sNa_for_purkinje() -> None:
    """Purkinje _build_neuron preserves the always-on Purkinje-Na sNa gate (#329).

    ``_build_neuron`` forwards ``preset_cfg.na_channel_factory`` directly,
    so ``make_purkinje_na_channel`` must round-trip and yield a 3-gate
    Na channel including the Carter & Bean 2009 sNa slow inactivation
    gate.  This pins the channel-factory contract: a regression that
    dropped sNa from the factory itself would silently lose depol-block
    recovery via the UI path.
    """
    ns = _make_neuron_state()
    with patch.object(NeuronState, "get_state", new=_make_get_state_fn({})):
        [_ async for _ in ns.load_neuron_preset(PURKINJE)]
    neuron = ns._build_neuron()

    na = next((ch for ch in neuron.channels if ch.name == "Na"), None)
    assert na is not None, "Purkinje preset must include core Na channel"
    gate_names = {g.name for g in na.gating_variables}
    assert "sNa" in gate_names, (
        f"Purkinje sNa gate missing from UI-built Purkinje neuron; "
        f"gates present: {sorted(gate_names)}.  make_purkinje_na_channel "
        f"is no longer producing the Carter & Bean 2009 slow-inactivation "
        f"gate."
    )


async def test_purkinje_recovers_from_depol_block_via_ui_build_neuron() -> None:
    """End-to-end #329 regression via UI _build_neuron path.

    Loads the Purkinje preset into a NeuronState (the path the live
    Reflex app uses on Run), builds the neuron through ``_build_neuron``,
    drives +10 µA/cm² × 200 ms and asserts the membrane settles below
    −50 mV in the last 200 ms of a 700 ms post-stim epoch.

    Without this test, an integration test that bypasses _build_neuron
    happily passes while the live UI silently loses sNa or sNaP.
    """
    from neuroclamp.clamp_simulations import simulate_current_clamp
    from neuroclamp.constants import SIM_SAMPLING_FREQ

    ns = _make_neuron_state()
    with patch.object(NeuronState, "get_state", new=_make_get_state_fn({})):
        [_ async for _ in ns.load_neuron_preset(PURKINJE)]
    neuron = ns._build_neuron()

    def n_samples(ms: float) -> int:
        """Convert ms to simulation samples."""
        return int(ms * SIM_SAMPLING_FREQ / 1000.0)

    current = np.concatenate(
        [
            np.zeros(n_samples(100.0)),
            np.full(n_samples(200.0), 10.0),
            np.zeros(n_samples(700.0) + 1),
        ]
    )
    result = simulate_current_clamp(neuron, current_external=current)
    last_200ms = np.asarray(result["voltage"][-n_samples(200.0) :])
    assert last_200ms.mean() < -50.0, (
        f"Purkinje failed to recover via UI build path: mean V "
        f"last 200 ms = {last_200ms.mean():.2f} mV (expected < −50 mV)"
    )


async def test_build_neuron_preserves_snc_inap_slow_inactivation_for_dopaminergic() -> (
    None
):
    """Dopaminergic _build_neuron preserves the always-on sNaP_snc gate (#330).

    Under policy A, ``_build_neuron`` reuses the preset's own
    ``additional_channels`` tuple via ``dataclasses.replace``, so the SNc
    INaP channel produced by ``make_snc_inap_channel`` round-trips with
    its 2-gate Khaliq & Bean 2010 / Magistretti & Alonso 1999 sNaP_snc
    slow-inactivation gate intact.  This pins the channel-factory
    contract: a regression that dropped sNaP_snc from the factory would
    silently lose biological accuracy via the UI path.
    """
    ns = _make_neuron_state()
    with patch.object(NeuronState, "get_state", new=_make_get_state_fn({})):
        [_ async for _ in ns.load_neuron_preset(DOPAMINERGIC)]
    neuron = ns._build_neuron()

    inap = next((ch for ch in neuron.channels if ch.name == "NaP_SNc"), None)
    assert inap is not None, "Dopaminergic preset must include INaP_SNc channel"
    gate_names = {g.name for g in inap.gating_variables}
    assert "sNaP_snc" in gate_names, (
        f"INaP_SNc slow-inactivation gate sNaP_snc missing from UI-built "
        f"dopaminergic neuron; gates present: {sorted(gate_names)}.  "
        f"make_snc_inap_channel is no longer producing the slow-inactivation "
        f"gate."
    )


async def test_build_neuron_preserves_dopaminergic_sNa_da_for_dopaminergic() -> None:
    """Dopaminergic _build_neuron preserves the always-on sNa_da gate (#330).

    ``_build_neuron`` forwards ``preset_cfg.na_channel_factory`` directly,
    so ``make_dopaminergic_na_channel`` must round-trip and yield a 3-gate
    Na channel including the Khaliq & Bean 2010 sNa_da slow-inactivation
    gate.  This pins the channel-factory contract: a regression that
    dropped sNa_da from the factory would silently lose biological accuracy
    via the UI path.
    """
    ns = _make_neuron_state()
    with patch.object(NeuronState, "get_state", new=_make_get_state_fn({})):
        [_ async for _ in ns.load_neuron_preset(DOPAMINERGIC)]
    neuron = ns._build_neuron()

    na = next((ch for ch in neuron.channels if ch.name == "Na"), None)
    assert na is not None, "Dopaminergic preset must include core Na channel"
    gate_names = {g.name for g in na.gating_variables}
    assert "sNa_da" in gate_names, (
        f"Dopaminergic sNa_da gate missing from UI-built dopaminergic "
        f"neuron; gates present: {sorted(gate_names)}.  "
        f"make_dopaminergic_na_channel is no longer producing the Khaliq "
        f"& Bean 2010 slow-inactivation gate."
    )


# ---------------------------------------------------------------------------
# PRESET_CHANNEL_IDS — preset-scoped UI channel sets
# ---------------------------------------------------------------------------


def test_preset_channel_ids_squid_is_hh_quartet() -> None:
    """SQUID_GIANT_AXON exposes the four HH-classic channels (Na/K/NaL/KL)."""
    assert PRESET_CHANNEL_IDS[SQUID_GIANT_AXON] == frozenset({"na", "k", "nal", "kl"})


def test_preset_channel_ids_fast_spiking_includes_core_and_ikv31() -> None:
    """FAST_SPIKING_INTERNEURON exposes the HH quartet plus IKv3.1 since #320."""
    assert PRESET_CHANNEL_IDS[FAST_SPIKING_INTERNEURON] == frozenset(
        {"na", "k", "nal", "kl", "ikv31"}
    )


@pytest.mark.parametrize("preset_name", list(NEURON_PRESETS))
def test_preset_channel_ids_matches_factory_output(preset_name: str) -> None:
    """PRESET_CHANNEL_IDS[name] must equal the UI ids derived from the factory.

    Args:
        preset_name: Name of the preset to validate.
    """
    factory = NEURON_PRESETS[preset_name]
    expected = frozenset(
        ui_id
        for ch in factory().channels
        if (ui_id := CHANNEL_NAME_TO_ID.get(ch.name)) is not None
    )
    assert PRESET_CHANNEL_IDS[preset_name] == expected


# ---------------------------------------------------------------------------
# _build_neuron — per-channel g_max slider propagation
# ---------------------------------------------------------------------------


async def test_build_neuron_propagates_ih_g_max_slider() -> None:
    """Moving the Ih g_max slider on Cortical Pyramidal updates the built channel.

    Verifies the slider is functional under policy A: dataclasses.replace on
    the preset's IonChannel produces a Neuron whose Ih channel has the
    user-supplied g_max while every other channel keeps its preset value.
    """
    ns = _make_neuron_state()
    with patch.object(NeuronState, "get_state", new=_make_get_state_fn({})):
        [_ async for _ in ns.load_neuron_preset(CORTICAL_PYRAMIDAL)]

    baseline = NEURON_PRESETS[CORTICAL_PYRAMIDAL]()
    preset_g_max = {ch.name: ch.g_max for ch in baseline.channels}
    sentinel_g_max = 0.123
    assert preset_g_max["h"] != pytest.approx(sentinel_g_max), (
        "Sentinel must differ from preset value or test is vacuous."
    )

    ns.ih_g_max = sentinel_g_max
    neuron = ns._build_neuron()

    by_name = {ch.name: ch for ch in neuron.channels}
    assert by_name["h"].g_max == pytest.approx(sentinel_g_max)
    for name, g in preset_g_max.items():
        if name == "h":
            continue
        assert by_name[name].g_max == pytest.approx(g), (
            f"Non-Ih channel '{name}' g_max changed unexpectedly: "
            f"{by_name[name].g_max} vs preset {g}"
        )


async def test_visible_channel_ids_for_squid() -> None:
    """SQUID_GIANT_AXON exposes the four HH-classic channel sliders since #320."""
    ns = _make_neuron_state()
    with patch.object(NeuronState, "get_state", new=_make_get_state_fn({})):
        [_ async for _ in ns.load_neuron_preset(SQUID_GIANT_AXON)]
    assert set(ns.visible_channel_ids) == {"na", "k", "nal", "kl"}


@pytest.mark.parametrize("preset_name", list(NEURON_PRESETS))
async def test_visible_channel_ids_matches_active_preset(preset_name: str) -> None:
    """visible_channel_ids must reflect the loaded preset's auxiliary channels.

    Args:
        preset_name: Name of the preset to load and verify.
    """
    ns = _make_neuron_state()
    with patch.object(NeuronState, "get_state", new=_make_get_state_fn({})):
        [_ async for _ in ns.load_neuron_preset(preset_name)]
    assert set(ns.visible_channel_ids) == PRESET_CHANNEL_IDS[preset_name]


async def test_visible_channel_ids_updates_on_preset_switch() -> None:
    """Switching presets must update visible_channel_ids reactively."""
    ns = _make_neuron_state()
    with patch.object(NeuronState, "get_state", new=_make_get_state_fn({})):
        [_ async for _ in ns.load_neuron_preset(FAST_SPIKING_INTERNEURON)]
        first = list(ns.visible_channel_ids)
        [_ async for _ in ns.load_neuron_preset(CORTICAL_PYRAMIDAL)]
        second = list(ns.visible_channel_ids)
    assert set(first) == PRESET_CHANNEL_IDS[FAST_SPIKING_INTERNEURON]
    assert set(second) == PRESET_CHANNEL_IDS[CORTICAL_PYRAMIDAL]
    assert first != second


async def test_g_max_slider_does_not_invalidate_membrane_test_cache() -> None:
    """Moving an auxiliary-channel g_max must not bust the membrane-test fingerprint.

    The membrane test depends only on passive parameters (ungated-channel
    g_max, C_m, ion concentrations, T) — gated auxiliary channels are silent
    in the passive run.  This regression test pins that contract.
    """
    ns = _make_neuron_state()
    with patch.object(NeuronState, "get_state", new=_make_get_state_fn({})):
        [_ async for _ in ns.load_neuron_preset(CORTICAL_PYRAMIDAL)]

    fingerprint_before = ns._compute_fingerprint()
    ns.ih_g_max = ns.ih_g_max + 0.5
    fingerprint_after = ns._compute_fingerprint()
    assert fingerprint_before == fingerprint_after


@pytest.mark.parametrize("slider", ["nal_g_max", "kl_g_max"])
async def test_passive_channel_slider_invalidates_membrane_test_cache(
    slider: str,
) -> None:
    """Moving an ungated-channel g_max slider must bust the fingerprint.

    Args:
        slider: Name of the ungated-channel g_max slider to perturb.
    """
    ns = _make_neuron_state()
    with patch.object(NeuronState, "get_state", new=_make_get_state_fn({})):
        [_ async for _ in ns.load_neuron_preset(SQUID_GIANT_AXON)]

    fingerprint_before = ns._compute_fingerprint()
    setattr(ns, slider, getattr(ns, slider) + 0.01)
    fingerprint_after = ns._compute_fingerprint()
    assert fingerprint_before != fingerprint_after


@pytest.mark.parametrize("field", ["C_m", "Na_out", "Na_in", "K_out", "K_in", "T"])
async def test_passive_scalar_field_invalidates_membrane_test_cache(
    field: str,
) -> None:
    """Changing a passive scalar field must bust the fingerprint.

    Args:
        field: Name of the NeuronState scalar attribute to perturb.
    """
    ns = _make_neuron_state()
    with patch.object(NeuronState, "get_state", new=_make_get_state_fn({})):
        [_ async for _ in ns.load_neuron_preset(SQUID_GIANT_AXON)]

    fingerprint_before = ns._compute_fingerprint()
    setattr(ns, field, getattr(ns, field) + 0.01)
    fingerprint_after = ns._compute_fingerprint()
    assert fingerprint_before != fingerprint_after


async def test_fingerprint_falls_back_safely_for_unknown_preset() -> None:
    """An unknown active_neuron_type must not raise and must yield a valid digest.

    Mirrors ``_build_neuron``'s ``factory is None`` fallback so the membrane
    test still computes (against an empty channel list) rather than crashing
    the UI when the active preset name is stale.
    """
    ns = _make_neuron_state()
    ns.active_neuron_type = "not-a-real-preset"
    fingerprint = ns._compute_fingerprint()
    assert isinstance(fingerprint, str)
    assert len(fingerprint) == 64


async def test_fingerprint_changes_when_preset_switch_changes_passive_channels() -> (
    None
):
    """Switching to a preset with different passive g_max must change the fingerprint.

    Pins that the channel walk is actually wired through the active
    baseline — a silent no-op would leave the fingerprint dependent only
    on scalar fields, and the Squid → Cortical Pyramidal switch (which
    changes nal_g_max and kl_g_max defaults) would not produce a new digest.
    """
    ns = _make_neuron_state()
    with patch.object(NeuronState, "get_state", new=_make_get_state_fn({})):
        [_ async for _ in ns.load_neuron_preset(SQUID_GIANT_AXON)]
        squid_fingerprint = ns._compute_fingerprint()
        [_ async for _ in ns.load_neuron_preset(CORTICAL_PYRAMIDAL)]
        cortical_fingerprint = ns._compute_fingerprint()
    assert squid_fingerprint != cortical_fingerprint


# ---------------------------------------------------------------------------
# Export context capture
# ---------------------------------------------------------------------------


def test_record_export_context_captures_run_provenance() -> None:
    """_record_export_context stores metadata, neuron name and protocol name."""
    from neuroclamp_ui.state.simulation import _protocol_export_params

    st = _make_state()
    st._current_sweeps = [_make_sweep("a"), _make_sweep("b")]
    ps = _make_protocol_state()
    st._record_export_context(
        NEURON_PRESETS[SQUID_GIANT_AXON](),
        neuron_preset=SQUID_GIANT_AXON,
        protocol_preset="",
        mode="Current Clamp",
        ptype="Step",
        protocol_params=_protocol_export_params(ps),
    )
    meta = dict(st._export_metadata)
    assert meta["neuron_preset"] == SQUID_GIANT_AXON
    assert meta["protocol_type"] == "Step"
    assert meta["stimulus_duration_ms"] == f"{ps.stimulus_duration:g}"
    assert meta["sweep s02"] == "b"
    assert meta["continuous_mode"] == "false"
    assert st._export_neuron_name == SQUID_GIANT_AXON
    assert st._export_protocol_name == "Step"


def test_protocol_export_params_step_records_range() -> None:
    """A current-clamp Step records its timing and min/max/step range."""
    from neuroclamp_ui.state.simulation import _protocol_export_params

    ps = _make_protocol_state()
    ps.protocol_type = "Step"
    ps.min_stimulus, ps.max_stimulus, ps.stimulus_step = 0.0, 20.0, 5.0
    params = _protocol_export_params(ps)
    assert params["min_stimulus_uA_cm2"] == pytest.approx(0.0)
    assert params["max_stimulus_uA_cm2"] == pytest.approx(20.0)
    assert params["stimulus_step_uA_cm2"] == pytest.approx(5.0)
    assert params["pre_stimulus_duration_ms"] == pytest.approx(ps.pre_stimulus_duration)
    assert "holding_voltage_mV" not in params


def test_protocol_export_params_ramp_records_endpoints_only() -> None:
    """A current-clamp Ramp records start/end current, not the step range."""
    from neuroclamp_ui.state.simulation import _protocol_export_params

    ps = _make_protocol_state()
    ps.protocol_type = "Ramp"
    ps.start_current, ps.end_current = 1.0, 9.0
    params = _protocol_export_params(ps)
    assert params["start_current_uA_cm2"] == pytest.approx(1.0)
    assert params["end_current_uA_cm2"] == pytest.approx(9.0)
    assert not any(k.startswith(("min_", "max_", "stimulus_step")) for k in params)


def test_protocol_export_params_voltage_clamp_records_holding_voltage() -> None:
    """Every voltage-clamp protocol records its holding voltage in mV."""
    from neuroclamp_ui.state.simulation import _protocol_export_params

    ps = _make_protocol_state()
    ps.clamp_mode = "Voltage Clamp"
    ps.holding_voltage = -80.0
    for ptype in ("Step", "Ramp", "Pulse Train"):
        ps.protocol_type = ptype
        params = _protocol_export_params(ps)
        assert params["holding_voltage_mV"] == pytest.approx(-80.0)
    ps.protocol_type = "Step"
    ps.min_stimulus = -20.0
    assert _protocol_export_params(ps)["min_stimulus_mV"] == pytest.approx(-20.0)


def test_clear_for_new_protocol_clears_export_context() -> None:
    """_clear_for_new_protocol drops the export metadata along with the sweeps."""
    st = _make_state()
    st._current_sweeps = [_make_sweep()]
    st._export_metadata = [("k", "v")]
    st._export_neuron_name = "n"
    st._export_protocol_name = "p"
    st._clear_for_new_protocol()
    assert st._export_metadata == []
    assert st._export_neuron_name == ""
    assert st._export_protocol_name == ""


def test_neuron_state_has_no_resting_potential_control() -> None:
    """The starting voltage is derived from the neuron, not set by the user.

    ``NeuronState`` exposes neither a ``v_rest`` var nor its setter, and the
    neuron panel has no slider range for it.
    """
    from neuroclamp_ui.constants import PARAM_RANGES

    ns = _make_neuron_state()
    assert not hasattr(ns, "v_rest")
    assert not hasattr(NeuronState, "set_v_rest")
    assert "v_rest" not in PARAM_RANGES
    assert "v_rest" not in NEURON_CONFIG_SCALAR_FIELDS


def test_effective_leak_reversal_without_leak_is_preset_start_voltage() -> None:
    """With both leak conductances at zero, E_L shows the preset's start voltage.

    The g-weighted average is undefined without leak conductance, so the grid
    falls back to the voltage the preset starts from.
    """
    ns = _make_neuron_state()
    ns.active_neuron_type = THALAMIC_RELAY
    ns.nal_g_max = 0.0
    ns.kl_g_max = 0.0
    assert ns.E_L == pytest.approx(NEURON_PRESETS[THALAMIC_RELAY]().v_rest)


def test_build_neuron_starts_at_the_rest_set_by_the_sliders() -> None:
    """The built neuron starts at the zero-current potential of the sliders.

    Raising K_out depolarizes rest; the run's starting voltage follows it.
    """
    ns = _make_neuron_state()
    ns.K_out = 10.0
    neuron = ns._build_neuron()
    v_eq, _ = find_coupled_equilibrium(neuron)
    assert neuron.v_rest == pytest.approx(v_eq, abs=1e-6)
    assert neuron.v_rest > -63.0  # depolarized from the preset's −65 mV


def test_zero_current_potential_display_follows_the_sliders() -> None:
    """The read-only zero-current potential moves with a concentration change."""
    ns = _make_neuron_state()
    ns.active_neuron_type = SQUID_GIANT_AXON
    for name, value in neuron_to_ui_state(NEURON_PRESETS[SQUID_GIANT_AXON]()).items():
        setattr(ns, name, value)
    assert ns.zero_current_potential == "-65.02 mV"
    ns.K_out = 10.0
    assert ns.zero_current_potential == "-60.98 mV"


def test_zero_current_potential_display_marks_a_pacemaker_unstable() -> None:
    """A spontaneously firing cell's zero-current potential reads as unstable."""
    ns = _make_neuron_state()
    ns.active_neuron_type = PURKINJE
    for name, value in neuron_to_ui_state(NEURON_PRESETS[PURKINJE]()).items():
        setattr(ns, name, value)
    assert ns.zero_current_potential == "-40.59 mV (unstable)"


def test_zero_current_potential_display_without_a_root() -> None:
    """With no zero-current potential in the search range, the display is a dash."""
    ns = _make_neuron_state()
    ns.active_neuron_type = CORTICAL_PYRAMIDAL
    for name, value in neuron_to_ui_state(NEURON_PRESETS[CORTICAL_PYRAMIDAL]()).items():
        setattr(ns, name, value)
    ns.K_out = 50.0
    assert ns.zero_current_potential == "—"


@pytest.mark.parametrize(
    ("preset_name", "expected"),
    [(STN, "-37.06 mV (unstable)"), (DOPAMINERGIC, "—")],
)
def test_zero_current_potential_display_for_spontaneous_presets(
    preset_name: str, expected: str
) -> None:
    """A pacemaker reads as unstable; a search that does not converge as a dash.

    Args:
        preset_name: Name of a spontaneously firing preset.
        expected: The displayed zero-current potential.
    """
    ns = _make_neuron_state()
    ns.active_neuron_type = preset_name
    for name, value in neuron_to_ui_state(NEURON_PRESETS[preset_name]()).items():
        setattr(ns, name, value)
    assert ns.zero_current_potential == expected
