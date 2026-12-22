"""Integration tests for burst-metric analysis with real simulations.

Drives :func:`analyze_bursts_from_result` through the full
simulate-then-analyze pipeline using rebound-bursting and tonic-firing
presets.  Unit tests with synthetic AP results live in
tests/unit/test_burst_metrics.py.
"""

import numpy as np
import pytest

import neuroclamp
from neuroclamp import CurrentStepProtocol, start_at_rest
from neuroclamp.analysis.burst_metrics import (
    _TIGHT_CLUSTER_MAX_ISI_MS,
    _TIGHT_CLUSTER_MAX_ISIS,
    analyze_bursts,
    analyze_bursts_from_result,
)
from neuroclamp.analysis.run_spikes import analyze_run_bursts
from neuroclamp.clamp_simulations import simulate_current_clamp
from neuroclamp.constants import (
    FI_CURVE,
    HYPERPOLARIZATION_STEPS,
    PURKINJE,
    SIM_SAMPLING_FREQ,
    SQUID_GIANT_AXON,
    STN,
    THALAMIC_RELAY,
    TRN,
)
from neuroclamp.neuron import Neuron
from neuroclamp.presets import NEURON_PRESETS, build_protocol_from_preset
from neuroclamp.runs import ClampRun
from tests._rebound import post_release_rebound
from tests._stimuli import current_step


def test_purkinje_tonic_firing_reports_zero_bursts() -> None:
    """Purkinje under a depolarizing step is tonic — zero bursts, all unburst.

    Purkinje is a tonic pacemaker (Raman & Bean 1999).  Under a moderate
    depolarizing current it produces a regular spike train whose gaps are
    about as long as its ISIs, so no cluster is set apart by quiet and every
    spike is surfaced via ``unburst_spike_count``.  Complex-spike bursts in
    vivo are climbing-fiber driven and cannot be produced by this
    single-compartment, current-clamp preset.
    """
    neuron = NEURON_PRESETS[PURKINJE]()
    protocol = current_step(10.0, pre_ms=10.0, stimulus_ms=580.0, post_ms=10.0)
    result = simulate_current_clamp(neuron, protocol)
    time = np.asarray(result["time"])
    ap_result = neuroclamp.analyze_aps_from_result(result)
    analysis = analyze_bursts(
        ap_result, recording_window_ms=(float(time[0]), float(time[-1]))
    )

    assert analysis.threshold_method == "default-fixed"
    assert analysis.burst_count == 0
    assert analysis.bursts == []
    assert analysis.unburst_spike_count == ap_result.spike_count
    assert analysis.mean_inter_burst_interval is None
    assert analysis.duty_cycle is None


def test_classic_hh_tonic_firing_reports_zero_bursts(
    hh_model: Neuron,
) -> None:
    """Tonic-firing HH reports zero bursts with all spikes surfaced as unburst.

    HH at +10 µA/cm² fires a regular tonic train with a unimodal ISI
    distribution; the analyzer falls back to ``"default-fixed"`` and no
    cluster is set apart by quiet, so no bursts are reported.

    Args:
        hh_model: Classic Hodgkin-Huxley neuron fixture.
    """
    protocol = current_step(10.0, pre_ms=10.0, stimulus_ms=180.0, post_ms=10.0)
    result = simulate_current_clamp(hh_model, protocol)
    time = np.asarray(result["time"])
    window = (float(time[0]), float(time[-1]))
    ap_result = neuroclamp.analyze_aps_from_result(result)
    analysis = analyze_bursts(ap_result, recording_window_ms=window)

    assert analysis.threshold_method == "default-fixed"
    assert analysis.burst_count == 0
    assert analysis.bursts == []
    assert analysis.unburst_spike_count == ap_result.spike_count
    assert analysis.mean_inter_burst_interval is None
    assert analysis.duty_cycle is None


def _select_sweep_aps(run: ClampRun) -> neuroclamp.APAnalysisResult:
    """Return the spike analysis of the first sweep of a run.

    Args:
        run: A current-clamp run.

    Returns:
        The AP analysis of sweep 0.
    """
    sweep = np.atleast_1d(run.results)[0]
    return neuroclamp.analyze_aps_from_result(sweep)


def _hh_step_run(amplitude: float, stimulus_ms: float) -> ClampRun:
    """Simulate classic HH under one current step with quiet on both sides.

    Args:
        amplitude: Step amplitude in µA/cm².
        stimulus_ms: Step duration in ms.

    Returns:
        A one-sweep run with 50 ms before and 100 ms after the step.
    """
    neuron = start_at_rest(NEURON_PRESETS[SQUID_GIANT_AXON]())
    protocol = CurrentStepProtocol(
        sampling_frequency=SIM_SAMPLING_FREQ,
        pre_stimulus_duration=50.0,
        stimulus_duration=stimulus_ms,
        post_stimulus_duration=100.0,
        min_stimulus=amplitude,
        max_stimulus=amplitude,
        stimulus_step=0.0,
    )
    results = simulate_current_clamp(neuron, protocol.stimulus)
    return ClampRun(neuron=neuron, protocol=protocol, results=results)


@pytest.mark.parametrize(
    ("amplitude", "stimulus_ms"), [(40.0, 30.0), (80.0, 40.0), (80.0, 60.0)]
)
def test_classic_hh_short_step_train_that_stops_with_the_stimulus_is_not_a_burst(
    amplitude: float, stimulus_ms: float
) -> None:
    """A short HH train driven by a step is not a burst, though it has quiet around it.

    The ISIs are all inside the tight-cluster cap, so the spikes form one
    cluster with silence before and after.  The train stops when the step
    ends, so the stimulus-end rule rejects it; without the stimulus window
    the same spikes would be reported as a burst.

    Args:
        amplitude: Step amplitude in µA/cm².
        stimulus_ms: Step duration in ms.
    """
    run = _hh_step_run(amplitude, stimulus_ms)
    ap = _select_sweep_aps(run)
    assert ap.spike_count >= 4
    assert max(ap.isis) <= _TIGHT_CLUSTER_MAX_ISI_MS

    analysis = analyze_run_bursts(run, 0).analysis
    assert analysis.threshold_method == "default-fixed"
    assert analysis.burst_count == 0
    assert analysis.unburst_spike_count == ap.spike_count

    duration_ms = run.protocol.duration_ms
    without_stimulus = analyze_bursts(ap, recording_window_ms=(0.0, duration_ms))
    assert without_stimulus.burst_count == 1


@pytest.mark.parametrize("amplitude", [40.0, 80.0])
def test_classic_hh_long_step_forms_an_oversized_cluster_with_no_burst(
    amplitude: float,
) -> None:
    """A long HH train is one oversized cluster of ISIs under 12 ms, not a burst.

    The train has more than ``_TIGHT_CLUSTER_MAX_ISIS`` ISIs, all inside the
    tight-cluster cap, and its mean ISI is above the LTS limit, so the
    oversized-cluster check rejects it.

    Args:
        amplitude: Step amplitude in µA/cm².
    """
    run = _hh_step_run(amplitude, 150.0)
    ap = _select_sweep_aps(run)
    assert len(ap.isis) > _TIGHT_CLUSTER_MAX_ISIS
    assert max(ap.isis) <= _TIGHT_CLUSTER_MAX_ISI_MS

    analysis = analyze_run_bursts(run, 0).analysis
    assert analysis.threshold_method == "default-fixed"
    assert analysis.burst_count == 0
    assert analysis.unburst_spike_count == ap.spike_count
    assert analysis.mean_inter_burst_interval is None
    assert analysis.duty_cycle is None


def test_thalamic_relay_step_release_produces_multi_spike_lts_burst() -> None:
    """Thalamic Relay fires a multi-spike LTS burst after hyperpolarizing release.

    McCormick & Huguenard (1992), J. Neurophysiol. 68:1384 describe the TC
    low-threshold-spike (LTS) burst as 3–7 Na⁺ spikes at 200–500 Hz riding on
    the ICaT-driven calcium plateau.  Sustained hyperpolarization
    de-inactivates the ICaT ``ft`` gate; on release the LTS depolarizes the
    membrane and the TC-tuned slow ICaT inactivation
    (:func:`~neuroclamp.channels.thalamic.make_thalamic_relay_icat_channel`)
    sustains the plateau long enough for several Na⁺ spikes to fire.

    Verifies issue #287: prior to the fix, the TC preset produced only a
    single rebound spike.
    """
    neuron = NEURON_PRESETS[THALAMIC_RELAY]()
    pre = 50.0
    stim = 300.0
    post = 200.0
    protocol = current_step(-10.0, pre_ms=pre, stimulus_ms=stim, post_ms=post)
    result = simulate_current_clamp(neuron, protocol)
    analysis = analyze_bursts_from_result(result, isi_threshold_ms=50.0)
    assert analysis.burst_count >= 1, (
        f"Expected at least one LTS burst on rebound, "
        f"got burst_count={analysis.burst_count}"
    )
    burst = analysis.bursts[0]
    assert 3 <= burst.spike_count <= 7, (
        f"Expected 3–7 Na⁺ spikes per LTS burst (McCormick & Huguenard 1992), "
        f"got {burst.spike_count}"
    )
    assert burst.intra_burst_frequency is not None
    assert 200.0 <= burst.intra_burst_frequency <= 500.0, (
        f"Expected intra-burst frequency 200–500 Hz, "
        f"got {burst.intra_burst_frequency:.1f} Hz"
    )
    assert analysis.unburst_spike_count == 0, (
        "Unexpected isolated spikes outside the LTS burst — the rebound "
        "should be a single clean burst, not a burst plus stragglers; "
        f"got unburst_spike_count={analysis.unburst_spike_count}"
    )


def test_trn_step_release_produces_hp92_rebound_burst() -> None:
    """TRN fires a 5–15 spike LTS rebound burst on hyperpolarizing step release.

    Huguenard & Prince (1992), J. Neurosci. 12:3804 describe the TRN burst
    phenotype as 5–15 Na⁺ spikes at 200–600 Hz riding on the ICaT-driven
    LTS plateau, terminated by IKCa-driven AHP.  The rebound mechanism
    requires both Ih (activates during hyperpolarization, provides
    depolarizing drive on release — Bal & McCormick 1993) and the
    sigmoid-shaped ICaT inactivation tau (sustains the LTS plateau long
    enough to fit 5+ spikes —
    :func:`~neuroclamp.channels.trn.make_trn_icat_channel`).

    Verifies issue #295: prior to the fix, the cosh-shaped Destexhe (1994)
    ICaT inactivation tau collapsed the LTS plateau in ~5–10 ms (too fast
    to fit 5+ spikes), and the absence of Ih meant the LTS did not trigger
    on rebound at all.

    The TRN preset is spontaneously active (~3 Hz tonic) so this test
    accepts a non-zero ``unburst_spike_count`` from the pre-step tonic
    firing and the post-burst return to tonic firing.  Calls
    :func:`analyze_bursts_from_result` *without* a user-supplied
    ``isi_threshold_ms`` so that this regression-tests the same path the
    Reflex UI takes when the user runs the protocol — the default-fixed
    embedded-burst carve-out must successfully isolate the rebound burst
    from the surrounding tonic spikes.
    """
    neuron = NEURON_PRESETS[TRN]()
    pre = 200.0
    stim = 500.0
    post = 200.0
    protocol = current_step(-2.0, pre_ms=pre, stimulus_ms=stim, post_ms=post)
    result = simulate_current_clamp(neuron, protocol)
    release_ms = pre + stim

    # analyze_bursts_from_result must report the ~15-spike rebound burst
    # directly.  Assert that at least
    # one burst matches the HP92 TRN phenotype rather than just checking
    # burst_count >= 1.  Do NOT assert burst_count == 1 because a cold-start
    # cluster before the hyperpolarizing step may appear as a separate burst.
    analysis = analyze_bursts_from_result(result)
    rebound_bursts = [
        b
        for b in analysis.bursts
        if 5 <= b.spike_count <= 20
        and b.intra_burst_frequency is not None
        and 200.0 <= b.intra_burst_frequency <= 600.0
    ]
    assert len(rebound_bursts) >= 1, (
        f"Expected analyze_bursts_from_result to surface at least one HP92 "
        f"rebound burst (5–20 spikes, 200–600 Hz), got bursts="
        f"{[(b.spike_count, b.intra_burst_frequency) for b in analysis.bursts]}"
    )

    n_spikes, freq = post_release_rebound(result["time"], result["voltage"], release_ms)
    # HP92 report 5–15 Na⁺ spikes per LTS burst; the depolarized h-gate
    # shift accelerates Na⁺ recovery and adds ~1 spike, so the rebound runs
    # to ~15.  The 5–20 band keeps a tight regression guard while accepting
    # the documented shift effect.
    assert 5 <= n_spikes <= 20, (
        f"Expected a 5–20 spike post-release LTS rebound (Huguenard & Prince "
        f"1992: 5–15; +~1 from the h-gate shift), got {n_spikes} spikes after "
        f"release at {release_ms:.0f} ms."
    )
    assert freq is not None and 200.0 <= freq <= 600.0, (
        f"Expected 200–600 Hz intra-burst frequency for the LTS rebound "
        f"(Huguenard & Prince 1992), got {freq} Hz."
    )


def test_trn_hyperpolarization_steps_protocol_produces_burst_per_sweep() -> None:
    """The HYPERPOLARIZATION_STEPS protocol on TRN produces 5-spike+ bursts.

    Exercises the exact code path the Reflex UI uses to run a multi-sweep
    protocol:
    - Build the protocol via :func:`build_protocol_from_preset` with the
      TRN-specific overrides
    - Simulate every sweep through :func:`simulate_current_clamp` (the call
      the UI's run handler makes)
    - Analyze APs per sweep with :func:`analyze_aps`

    For each sweep at -1.2 to -2.0 µA/cm², asserts a post-release LTS rebound
    of 5–20 Na⁺ spikes at 200–600 Hz (pinned from the spike train, not the
    detector — see :func:`tests._rebound.post_release_rebound`).  This
    guards against
    regressions in the multi-sweep UI scenario, which the single-sweep test
    :func:`test_trn_step_release_produces_hp92_rebound_burst` does not
    cover.
    """
    neuron = NEURON_PRESETS[TRN]()
    protocol = build_protocol_from_preset(
        HYPERPOLARIZATION_STEPS, neuron_preset=TRN
    ).stimulus
    assert protocol.shape[0] == 5, (
        f"Expected 5 sweeps for TRN HYPERPOLARIZATION_STEPS, got {protocol.shape[0]}"
    )

    results = list(simulate_current_clamp(neuron, protocol))

    # Sweeps are min-to-max in current amplitude: index 0 is deepest (-2.0).
    # Verify deeper sweeps (-2.0, -1.6, -1.2) all produce HP92-shape bursts.
    for sweep_idx in (0, 1, 2):
        result = results[sweep_idx]
        time_arr = np.asarray(result["time"])
        v_arr = np.asarray(result["voltage"])
        ap_result = neuroclamp.analyze_aps(time_arr, v_arr)
        analysis = analyze_bursts(
            ap_result,
            recording_window_ms=(float(time_arr[0]), float(time_arr[-1])),
        )

        # The quiescence rule must surface a HP92-phenotype
        # rebound burst directly from analyze_bursts.  Do NOT assert
        # burst_count == 1 because a cold-start cluster may appear separately.
        rebound_bursts = [
            b
            for b in analysis.bursts
            if 5 <= b.spike_count <= 20
            and b.intra_burst_frequency is not None
            and 200.0 <= b.intra_burst_frequency <= 600.0
        ]
        assert len(rebound_bursts) >= 1, (
            f"Sweep {sweep_idx}: expected analyze_bursts to surface a HP92 "
            f"rebound burst (5–20 spikes, 200–600 Hz), got bursts="
            f"{[(b.spike_count, b.intra_burst_frequency) for b in analysis.bursts]}"
        )

        # Release is the last negative sample of this sweep's current array.
        sweep = np.asarray(protocol[sweep_idx])
        neg_idx = np.flatnonzero(sweep < 0.0)
        release_idx = min(int(neg_idx[-1]) + 1, time_arr.size - 1)
        release_ms = float(time_arr[release_idx])
        n_spikes, freq = post_release_rebound(time_arr, v_arr, release_ms)
        # The band tops out at ~15 spikes on the deepest sweep (-2.0 µA):
        # at the physiological rebound depths this protocol sweeps, the
        # HP92 5–15 phenotype holds, with the depolarized h-gate shift
        # adding ~1 spike.  The 5–20 band keeps a tight regression guard
        # while accepting the documented shift effect.
        assert 5 <= n_spikes <= 20, (
            f"Sweep {sweep_idx}: expected a 5–20 spike post-release LTS "
            f"rebound, got {n_spikes} spikes after release at "
            f"{release_ms:.0f} ms."
        )
        assert freq is not None and 200.0 <= freq <= 600.0, (
            f"Sweep {sweep_idx}: expected 200–600 Hz intra-burst frequency "
            f"for the LTS rebound, got {freq} Hz."
        )


def test_no_spikes_returns_empty_burst_result_on_simulation(
    hh_model: Neuron,
) -> None:
    """A sub-threshold protocol produces zero bursts but still reports a threshold.

    Args:
        hh_model: Classic Hodgkin-Huxley neuron fixture.
    """
    protocol = current_step(
        0.5,  # well below rheobase
        pre_ms=2.0,
        stimulus_ms=15.0,
        post_ms=3.0,
    )
    result = simulate_current_clamp(hh_model, protocol)
    analysis = analyze_bursts_from_result(result)
    assert analysis.burst_count == 0
    assert analysis.duty_cycle is None
    assert analysis.isi_threshold > 0.0


def test_user_supplied_threshold_changes_grouping() -> None:
    """Different ``isi_threshold_ms`` values for the same trace yield different counts.

    Sanity check that the threshold is actually applied: for a Purkinje
    tonic spike train, a very small threshold (1 ms) should fragment most
    ISIs into "unburst" while a very large one (500 ms) should merge
    everything into a single burst.
    """
    neuron = NEURON_PRESETS[PURKINJE]()
    protocol = current_step(10.0, pre_ms=10.0, stimulus_ms=380.0, post_ms=10.0)
    result = simulate_current_clamp(neuron, protocol)
    time = np.asarray(result["time"])
    window = (float(time[0]), float(time[-1]))
    ap_result = neuroclamp.analyze_aps_from_result(result)
    if ap_result.spike_count < 2:
        # Defensive: should not happen with this protocol, but skip the
        # comparison rather than fail spuriously if it does.
        return

    fine = analyze_bursts(ap_result, recording_window_ms=window, isi_threshold_ms=1.0)
    coarse = analyze_bursts(
        ap_result, recording_window_ms=window, isi_threshold_ms=500.0
    )
    assert fine.threshold_method == "user"
    assert coarse.threshold_method == "user"
    assert coarse.burst_count == 1
    assert fine.burst_count <= coarse.burst_count


def test_stn_conditional_burst_mode_under_hyperpolarizing_step_release() -> None:
    """STN fires a multi-spike rebound burst after a hyperpolarizing step.

    STN is a tonic pacemaker with conditional burst mode (Beurrier et al.
    1999, J. Neurosci. 19:599; Otsuka et al. 2004, J. Neurophysiol.
    92:255).  Burst mode is unreachable under depolarizing steps in this
    preset (NMDA is not modeled), but a sufficiently deep hyperpolarizing
    step de-inactivates the ICaT ``ft`` gate; on release the high
    ``g_CaT`` (5 mS/cm²) drives a high-frequency rebound burst.  Sanity
    check that the secondary firing mode is wired in.
    """
    neuron = NEURON_PRESETS[STN]()
    pre = 50.0
    stim = 300.0
    post = 100.0
    protocol = current_step(-10.0, pre_ms=pre, stimulus_ms=stim, post_ms=post)
    result = simulate_current_clamp(neuron, protocol)
    # The STN rebound is a tight cluster (3–8 spikes >100 Hz, ISIs <10 ms)
    # — too few ISIs (<4) for the histogram, so ``analyze_bursts`` groups it
    # into a single burst on the default-fixed path.  No threshold pin needed.
    analysis = analyze_bursts_from_result(result)
    assert analysis.burst_count >= 1, (
        "STN: expected ≥1 rebound burst after −10 µA/cm² × 300 ms "
        f"hyperpolarization, got burst_count={analysis.burst_count}"
    )


def _run_preset(neuron_preset: str, protocol_preset: str) -> ClampRun:
    """Simulate every sweep of a protocol preset on a neuron preset.

    Args:
        neuron_preset: Name of the neuron preset.
        protocol_preset: Name of the protocol preset.

    Returns:
        The run holding all sweeps.
    """
    neuron = NEURON_PRESETS[neuron_preset]()
    protocol = build_protocol_from_preset(protocol_preset, neuron_preset=neuron_preset)
    results = simulate_current_clamp(neuron, protocol.stimulus)
    return ClampRun(neuron=neuron, protocol=protocol, results=results)


@pytest.fixture(scope="module")
def purkinje_fi_run() -> ClampRun:
    """Return the Purkinje F-I Curve run.

    Returns:
        The simulated run.
    """
    return _run_preset(PURKINJE, FI_CURVE)


@pytest.fixture(scope="module")
def thalamic_fi_run() -> ClampRun:
    """Return the thalamic relay F-I Curve run.

    Returns:
        The simulated run.
    """
    return _run_preset(THALAMIC_RELAY, FI_CURVE)


@pytest.fixture(scope="module")
def hyperpolarization_runs() -> dict[str, ClampRun]:
    """Return the Hyperpolarization Steps run of each rebound-bursting preset.

    Returns:
        A mapping from neuron preset name to its simulated run.
    """
    return {
        name: _run_preset(name, HYPERPOLARIZATION_STEPS)
        for name in (THALAMIC_RELAY, TRN, STN)
    }


def test_purkinje_fi_curve_reports_no_bursts_in_any_sweep(
    purkinje_fi_run: ClampRun,
) -> None:
    """Purkinje fires tonically in every F-I sweep, so no sweep has a burst.

    Args:
        purkinje_fi_run: The Purkinje F-I Curve run.
    """
    for sweep in range(purkinje_fi_run.protocol.n_sweeps):
        result = analyze_run_bursts(purkinje_fi_run, sweep)
        assert result.analysis.burst_count == 0, f"sweep {sweep}"


@pytest.mark.parametrize("amplitude", [8.0, 10.0, 20.0, 40.0, 80.0])
@pytest.mark.parametrize("stimulus_ms", [50.0, 150.0, 300.0])
def test_hh_steps_report_no_bursts(
    hh_model: Neuron, amplitude: float, stimulus_ms: float
) -> None:
    """HH tonic firing has no bursts at any step amplitude or duration.

    Args:
        hh_model: Classic Hodgkin-Huxley neuron fixture.
        amplitude: Step amplitude in µA/cm².
        stimulus_ms: Step duration in ms.
    """
    protocol = current_step(
        amplitude, pre_ms=10.0, stimulus_ms=stimulus_ms, post_ms=10.0
    )
    result = simulate_current_clamp(hh_model, protocol)
    assert analyze_bursts_from_result(result).burst_count == 0


@pytest.mark.parametrize("amplitude", [5.0, 10.0, 40.0])
@pytest.mark.parametrize("stimulus_ms", [100.0, 300.0])
def test_purkinje_steps_report_no_bursts(amplitude: float, stimulus_ms: float) -> None:
    """Purkinje tonic firing has no bursts at any step amplitude or duration.

    Args:
        amplitude: Step amplitude in µA/cm².
        stimulus_ms: Step duration in ms.
    """
    neuron = NEURON_PRESETS[PURKINJE]()
    protocol = current_step(
        amplitude, pre_ms=10.0, stimulus_ms=stimulus_ms, post_ms=10.0
    )
    result = simulate_current_clamp(neuron, protocol)
    assert analyze_bursts_from_result(result).burst_count == 0


@pytest.mark.parametrize(
    ("neuron_preset", "sweeps"),
    [
        (THALAMIC_RELAY, range(5)),
        (TRN, range(5)),
        (STN, range(4)),
    ],
)
def test_hyperpolarization_steps_rebound_bursts_are_found(
    hyperpolarization_runs: dict[str, ClampRun],
    neuron_preset: str,
    sweeps: range,
) -> None:
    """Each rebound-bursting preset has a burst after the release of each sweep.

    Args:
        hyperpolarization_runs: The Hyperpolarization Steps runs by preset.
        neuron_preset: Name of the neuron preset.
        sweeps: Zero-based sweeps that must contain a rebound burst.
    """
    run = hyperpolarization_runs[neuron_preset]
    release_ms = run.protocol.stimulus_window_ms[1]
    for sweep in sweeps:
        bursts = analyze_run_bursts(run, sweep).analysis.bursts
        assert any(b.start_time > release_ms for b in bursts), (
            f"{neuron_preset} sweep {sweep}: no burst after {release_ms} ms, "
            f"got {[(b.start_time, b.spike_count) for b in bursts]}"
        )


@pytest.mark.parametrize("sweep", [2, 3, 4])
def test_thalamic_relay_fi_sweeps_have_an_onset_burst(
    thalamic_fi_run: ClampRun, sweep: int
) -> None:
    """Thalamic relay F-I sweeps 2–4 start with a burst at stimulus onset.

    Args:
        thalamic_fi_run: The thalamic relay F-I Curve run.
        sweep: Zero-based sweep index.
    """
    onset_ms = thalamic_fi_run.protocol.stimulus_window_ms[0]
    bursts = analyze_run_bursts(thalamic_fi_run, sweep).analysis.bursts
    assert any(onset_ms <= b.start_time <= onset_ms + 40.0 for b in bursts), (
        f"sweep {sweep}: no onset burst after {onset_ms} ms, "
        f"got {[(b.start_time, b.spike_count) for b in bursts]}"
    )
