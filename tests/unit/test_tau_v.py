"""Unit tests for neuroclamp.analysis.tau_v.

Covers the exponential model functions, single/double-exp selection logic,
and per-sweep / multi-sweep entry points using synthetic data.  Integration
tests against real HH simulations live in
tests/integration/test_tau_v_simulation.py.
"""

from collections.abc import Callable

import numpy as np
import pytest
from scipy.optimize import curve_fit

from neuroclamp import ClampProtocol, build_voltage_protocol
from neuroclamp.analysis.tau_v import (
    _MAXFEV,
    _TAU_FLOOR_MS,
    DoubleExponentialFit,
    _fit_double_exp_decay,
    _fit_single_exp,
    _project_double_exp,
    _projected_jacobian,
    _single_exp_decay_jac,
    _single_exp_rise_jac,
    analyze_tau_v,
    compute_tau_v_point,
    double_exp_decay,
    single_exp_decay,
    single_exp_rise,
)
from tests._vc_runs import make_vc_run

# ---------------------------------------------------------------------------
# Model functions
# ---------------------------------------------------------------------------


def test_single_exp_rise_at_zero_returns_offset():
    """single_exp_rise(0, A, tau, C) equals C for any A, tau."""
    assert single_exp_rise(0.0, A=1.0, tau=5.0, C=-2.0) == pytest.approx(-2.0)


def test_single_exp_rise_at_infinity_approaches_a_plus_offset():
    """single_exp_rise at large t approaches A + C."""
    val = single_exp_rise(1000.0, A=3.0, tau=5.0, C=1.0)
    assert val == pytest.approx(4.0, abs=1e-6)


def test_single_exp_decay_at_zero_returns_amplitude_plus_offset():
    """single_exp_decay(0, A, tau, C) equals A + C."""
    assert single_exp_decay(0.0, A=2.0, tau=5.0, C=1.0) == pytest.approx(3.0)


def test_single_exp_decay_at_infinity_approaches_offset():
    """single_exp_decay at large t approaches C."""
    val = single_exp_decay(1000.0, A=2.0, tau=5.0, C=1.0)
    assert val == pytest.approx(1.0, abs=1e-6)


def test_double_exp_decay_at_zero_returns_sum_plus_offset():
    """double_exp_decay(0, A1, tau1, A2, tau2, C) equals A1 + A2 + C."""
    val = double_exp_decay(0.0, A1=1.0, tau1=2.0, A2=0.5, tau2=20.0, C=0.1)
    assert val == pytest.approx(1.6)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_synth_sweep(
    rise_amp: float = -10.0,
    rise_tau: float = 0.8,
    decay_tau: float = 8.0,
    baseline: float = 0.0,
    asymptote: float | None = None,
    stim_start: float = 5.0,
    stim_end: float = 105.0,
    pre_post_padding: float = 5.0,
    sample_freq_khz: float = 50.0,
    rng_seed: int = 0,
    noise_std: float = 0.0,
    rise_window_ms: float = 5.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Build a synthetic voltage-clamp sweep with controllable rise + decay.

    The sweep is flat at ``baseline`` before ``stim_start``, rises with
    ``single_exp_rise(rise_amp, rise_tau)`` over the first ``rise_window_ms``
    of the step, then decays with ``single_exp_decay`` toward ``asymptote``
    until ``stim_end``, then flat at ``asymptote`` afterwards.

    Args:
        rise_amp: Amplitude of the rising phase (signed).
        rise_tau: τ_activation of the rising phase (ms).
        decay_tau: τ_inactivation of the decaying phase (ms).
        baseline: Pre-step current (µA/cm²).
        asymptote: Steady-state current at the end of the decay; defaults to
            ``baseline``.
        stim_start: Start of the step window (ms).
        stim_end: End of the step window (ms).
        pre_post_padding: Padding before / after the step (ms).
        sample_freq_khz: Sampling frequency (kHz).
        rng_seed: Seed for additive Gaussian noise.
        noise_std: Standard deviation of additive Gaussian noise.
        rise_window_ms: Duration of the rising phase before decay begins.

    Returns:
        A 2-tuple ``(time, current)`` of NumPy arrays.
    """
    if asymptote is None:
        asymptote = baseline
    t_total_start = stim_start - pre_post_padding
    t_total_end = stim_end + pre_post_padding
    dt = 1.0 / sample_freq_khz
    n = int(round((t_total_end - t_total_start) / dt)) + 1
    t = np.linspace(t_total_start, t_total_end, n)
    i = np.full_like(t, baseline, dtype=float)
    rise_end = stim_start + rise_window_ms
    rise_mask = (t >= stim_start) & (t < rise_end)
    i[rise_mask] = single_exp_rise(
        t[rise_mask] - stim_start, rise_amp, rise_tau, baseline
    )
    decay_mask = (t >= rise_end) & (t <= stim_end)
    peak_value = float(
        single_exp_rise(rise_end - stim_start, rise_amp, rise_tau, baseline)
    )
    decay_amp_used = peak_value - asymptote
    i[decay_mask] = single_exp_decay(
        t[decay_mask] - rise_end, decay_amp_used, decay_tau, asymptote
    )
    post_mask = t > stim_end
    i[post_mask] = asymptote
    if noise_std > 0.0:
        rng = np.random.default_rng(rng_seed)
        i = i + rng.normal(0.0, noise_std, size=i.size)
    return t, i


# ---------------------------------------------------------------------------
# Analytic Jacobians of the model functions
# ---------------------------------------------------------------------------


def _central_difference_jacobian(
    model: Callable[..., float | np.ndarray],
    t: np.ndarray,
    params: tuple[float, ...],
    rel_step: float = 1e-6,
) -> np.ndarray:
    """Approximate a model's Jacobian with central differences.

    Args:
        model: The model function, called as ``model(t, *params)``.
        t: Time points (ms).
        params: Parameter values at which to differentiate.
        rel_step: Step size relative to ``max(|p|, 1)`` for each parameter.

    Returns:
        An array of shape ``(t.size, len(params))``.
    """
    jac = np.empty((t.size, len(params)))
    for k, value in enumerate(params):
        h = rel_step * max(abs(value), 1.0)
        up = list(params)
        down = list(params)
        up[k] = value + h
        down[k] = value - h
        jac[:, k] = (np.asarray(model(t, *up)) - np.asarray(model(t, *down))) / (
            2.0 * h
        )
    return jac


# Each case is (model, Jacobian, parameter values, indices of the τ parameters).
_JACOBIAN_CASES = [
    (single_exp_rise, _single_exp_rise_jac, (-3.0, 2.5, 0.4), (1,)),
    (single_exp_rise, _single_exp_rise_jac, (5.0, 0.01, -1.0), (1,)),
    (single_exp_decay, _single_exp_decay_jac, (-3.0, 2.5, 0.4), (1,)),
    (single_exp_decay, _single_exp_decay_jac, (5.0, 0.01, -1.0), (1,)),
]
_CASE_NAMES = ("model", "jac", "params", "tau_indices")


@pytest.mark.parametrize(_CASE_NAMES, _JACOBIAN_CASES)
def test_analytic_jacobian_matches_central_differences(model, jac, params, tau_indices):
    """Each analytic Jacobian agrees with a central-difference approximation.

    Args:
        model: The model function.
        jac: Its analytic Jacobian.
        params: Parameter values at which to compare.
        tau_indices: Positions of the τ parameters; unused here.
    """
    t = np.linspace(0.0, 50.0, 401)
    expected = _central_difference_jacobian(model, t, params)
    assert jac(t, *params) == pytest.approx(expected, rel=1e-5, abs=1e-8)


@pytest.mark.parametrize(_CASE_NAMES, _JACOBIAN_CASES)
def test_analytic_jacobian_shape_and_offset_column(model, jac, params, tau_indices):
    """The Jacobian has one row per sample, one column per parameter, and dy/dC = 1.

    Args:
        model: The model function; unused here.
        jac: Its analytic Jacobian.
        params: Parameter values at which to evaluate.
        tau_indices: Positions of the τ parameters; unused here.
    """
    t = np.linspace(0.0, 50.0, 101)
    result = jac(t, *params)
    assert result.shape == (t.size, len(params))
    assert result[:, -1] == pytest.approx(np.ones(t.size))


@pytest.mark.parametrize(_CASE_NAMES, _JACOBIAN_CASES)
def test_analytic_jacobian_finite_at_tau_floor(model, jac, params, tau_indices):
    """At the τ floor over a long window the Jacobian is finite with no overflow.

    Args:
        model: The model function; unused here.
        jac: Its analytic Jacobian.
        params: Parameter values; every τ is replaced by the floor.
        tau_indices: Positions of the τ parameters in *params*.
    """
    floored = list(params)
    for k in tau_indices:
        floored[k] = _TAU_FLOOR_MS
    t = np.linspace(0.0, 200.0, 10001)
    with np.errstate(over="raise", invalid="raise", divide="raise", under="ignore"):
        result = jac(t, *floored)
    assert np.all(np.isfinite(result))


def test_single_exp_fits_match_finite_difference_fit():
    """Rise and decay fits with the analytic Jacobian match finite-difference fits."""
    rng = np.random.default_rng(1)
    t = np.linspace(0.0, 20.0, 1001)
    bounds = ([-100.0, _TAU_FLOOR_MS, -100.0], [100.0, 200.0, 100.0])
    for model, jac, true_params in [
        (single_exp_rise, _single_exp_rise_jac, (-10.0, 0.7, 0.5)),
        (single_exp_decay, _single_exp_decay_jac, (-8.0, 4.0, -1.0)),
    ]:
        y = np.asarray(model(t, *true_params)) + rng.normal(0.0, 0.1, t.size)
        p0 = [-5.0, 1.0, 0.0]
        reference, _ = curve_fit(model, t, y, p0=p0, bounds=bounds, maxfev=_MAXFEV)
        fit = _fit_single_exp(model, jac, t, y, p0, bounds)
        assert fit.converged is True
        assert fit.tau_ms == pytest.approx(reference[1], rel=1e-5)
        assert fit.amplitude == pytest.approx(reference[0], rel=1e-5)
        assert fit.offset == pytest.approx(reference[2], rel=1e-5, abs=1e-8)


def _fit_double(
    t: np.ndarray,
    y: np.ndarray,
    tau_seed: tuple[float, float],
    amplitude_limit: float = 100.0,
) -> DoubleExponentialFit:
    """Run the double-exponential fit with wide bounds.

    Args:
        t: Time points (ms).
        y: Samples to fit.
        tau_seed: Initial ``(tau1, tau2)`` (ms).
        amplitude_limit: Largest accepted amplitude magnitude.

    Returns:
        The fit result.
    """
    return _fit_double_exp_decay(
        t,
        y,
        tau_seed=tau_seed,
        tau_bounds=(_TAU_FLOOR_MS, 200.0),
        amplitude_limit=amplitude_limit,
        offset_bounds=(-100.0, 100.0),
    )


def test_double_exp_fit_matches_full_parameter_curve_fit():
    """On noisy two-component data the fit matches a five-parameter curve_fit."""
    rng = np.random.default_rng(2)
    t = np.linspace(0.0, 100.0, 2001)
    y = np.asarray(double_exp_decay(t, -6.0, 2.0, -3.0, 25.0, -0.5))
    y = y + rng.normal(0.0, 0.05, t.size)
    p0 = [-4.0, 1.0, -4.0, 20.0, 0.0]
    bounds = (
        [-100.0, _TAU_FLOOR_MS, -100.0, _TAU_FLOOR_MS, -100.0],
        [100.0, 200.0, 100.0, 200.0, 100.0],
    )
    reference, _ = curve_fit(
        double_exp_decay, t, y, p0=p0, bounds=bounds, maxfev=_MAXFEV
    )
    (amp_fast, tau_fast), (amp_slow, tau_slow) = sorted(
        [(reference[0], reference[1]), (reference[2], reference[3])],
        key=lambda component: component[1],
    )
    fit = _fit_double(t, y, tau_seed=(1.0, 20.0))
    assert fit.converged is True
    assert fit.tau_fast_ms == pytest.approx(tau_fast, rel=1e-5)
    assert fit.tau_slow_ms == pytest.approx(tau_slow, rel=1e-5)
    assert fit.amplitude_fast == pytest.approx(amp_fast, rel=1e-5)
    assert fit.amplitude_slow == pytest.approx(amp_slow, rel=1e-5)
    assert fit.offset == pytest.approx(reference[4], rel=1e-5, abs=1e-8)
    residuals = y - double_exp_decay(t, *reference)
    assert fit.rss == pytest.approx(float(residuals @ residuals), rel=1e-8)


def test_double_exp_fit_resolves_closely_spaced_taus():
    """Components a factor of 3 apart (3 and 9 ms) are recovered from clean data."""
    t = np.linspace(0.0, 40.0, 1601)
    y = np.asarray(double_exp_decay(t, -5.0, 3.0, -4.0, 9.0, 0.2))
    fit = _fit_double(t, y, tau_seed=(1.5, 13.0))
    assert fit.converged is True
    assert fit.tau_fast_ms == pytest.approx(3.0, rel=1e-4)
    assert fit.tau_slow_ms == pytest.approx(9.0, rel=1e-4)
    assert fit.amplitude_fast == pytest.approx(-5.0, rel=1e-4)
    assert fit.amplitude_slow == pytest.approx(-4.0, rel=1e-4)
    assert fit.offset == pytest.approx(0.2, abs=1e-4)


def test_double_exp_fit_orders_components_when_seeds_are_reversed():
    """Seeding the slow τ first still reports the fast component as fast."""
    t = np.linspace(0.0, 60.0, 1201)
    y = np.asarray(double_exp_decay(t, -7.0, 1.0, -2.0, 15.0, 0.0))
    fit = _fit_double(t, y, tau_seed=(20.0, 0.5))
    assert fit.converged is True
    assert fit.tau_fast_ms == pytest.approx(1.0, rel=1e-4)
    assert fit.tau_slow_ms == pytest.approx(15.0, rel=1e-4)
    assert fit.amplitude_fast == pytest.approx(-7.0, rel=1e-4)
    assert fit.amplitude_slow == pytest.approx(-2.0, rel=1e-4)


def test_double_exp_fit_on_flat_window_fits_the_offset_exactly():
    """A constant window is fit exactly by the offset, with no amplitude."""
    t = np.linspace(0.0, 10.0, 201)
    y = np.full_like(t, -3.0)
    fit = _fit_double(t, y, tau_seed=(1.0, 5.0))
    assert fit.converged is True
    assert fit.rss == pytest.approx(0.0, abs=1e-12)
    assert fit.offset + fit.amplitude_fast + fit.amplitude_slow == pytest.approx(-3.0)


def test_double_exp_fit_rejects_offset_outside_its_bounds():
    """A fit whose offset leaves ``offset_bounds`` is reported as failed."""
    t = np.linspace(0.0, 60.0, 1201)
    y = np.asarray(double_exp_decay(t, -7.0, 1.0, -2.0, 15.0, 4.0))
    fit = _fit_double_exp_decay(
        t,
        y,
        tau_seed=(0.5, 20.0),
        tau_bounds=(_TAU_FLOOR_MS, 200.0),
        amplitude_limit=100.0,
        offset_bounds=(-1.0, 1.0),
    )
    assert fit.converged is False
    assert fit.rss == float("inf")


def test_double_exp_fit_with_non_finite_samples_fails():
    """NaN samples make the fit report failure instead of raising."""
    t = np.linspace(0.0, 10.0, 201)
    y = np.asarray(single_exp_decay(t, -3.0, 2.0, 0.0))
    y[50] = np.nan
    fit = _fit_double(t, y, tau_seed=(1.0, 5.0))
    assert fit.converged is False
    assert fit.rss == float("inf")


def test_double_exp_fit_rejects_amplitudes_beyond_the_limit():
    """A fit whose amplitudes exceed ``amplitude_limit`` is reported as failed."""
    t = np.linspace(0.0, 60.0, 1201)
    y = np.asarray(double_exp_decay(t, -7.0, 1.0, -2.0, 15.0, 0.0))
    fit = _fit_double(t, y, tau_seed=(0.5, 20.0), amplitude_limit=5.0)
    assert fit.converged is False
    assert fit.rss == float("inf")


# ---------------------------------------------------------------------------
# Variable projection of the double-exponential model
# ---------------------------------------------------------------------------


def test_projection_recovers_amplitudes_and_offset_at_true_taus():
    """At the true τ values the projection is exact and recovers the coefficients."""
    t = np.linspace(0.0, 50.0, 801)
    y = np.asarray(double_exp_decay(t, -6.0, 1.5, 2.5, 18.0, -0.7))
    projection = _project_double_exp(t, y, 1.5, 18.0)
    assert projection.coefficients == pytest.approx([-6.0, 2.5, -0.7], rel=1e-9)
    assert np.max(np.abs(projection.residual)) == pytest.approx(0.0, abs=1e-10)


def test_projection_with_equal_taus_matches_single_exponential_projection():
    """With τ1 = τ2 the projection drops the duplicate column without warnings.

    The residual equals the least-squares residual of the single-exponential
    model at that τ, and the coefficients are finite.
    """
    t = np.linspace(0.0, 20.0, 401)
    y = np.asarray(double_exp_decay(t, -4.0, 0.8, -1.0, 6.0, 0.3))
    with np.errstate(all="raise", under="ignore"):
        projection = _project_double_exp(t, y, 3.0, 3.0)
    single_basis = np.column_stack([np.exp(-t / 3.0), np.ones_like(t)])
    coeffs, *_ = np.linalg.lstsq(single_basis, y, rcond=None)
    expected = y - single_basis @ coeffs
    assert np.all(np.isfinite(projection.coefficients))
    assert projection.residual == pytest.approx(expected, abs=1e-10)
    assert projection.coefficients[0] == pytest.approx(projection.coefficients[1])


def test_projection_handles_taus_much_longer_than_the_window():
    """Very long τ values (columns ≈ constant) give a finite projection."""
    t = np.linspace(0.0, 1.0, 101)
    y = np.asarray(single_exp_decay(t, 2.0, 0.3, 0.0))
    projection = _project_double_exp(t, y, 1e9, 2e9)
    assert np.all(np.isfinite(projection.coefficients))
    assert np.all(np.isfinite(projection.residual))


def _projected_residual(t: np.ndarray, y: np.ndarray, taus: np.ndarray) -> np.ndarray:
    """Return the projected residual at the given τ pair.

    Args:
        t: Time points (ms).
        y: Samples to fit.
        taus: The ``(tau1, tau2)`` pair.

    Returns:
        The residual vector.
    """
    return _project_double_exp(t, y, float(taus[0]), float(taus[1])).residual


@pytest.mark.parametrize("taus", [(1.5, 18.0), (0.05, 4.0)])
def test_projected_jacobian_matches_central_differences_on_exact_data(taus):
    """On noise-free data the Kaufman Jacobian equals the residual's derivative.

    Args:
        taus: The true ``(tau1, tau2)``, at which the residual is zero.
    """
    t = np.linspace(0.0, 30.0, 601)
    y = np.asarray(double_exp_decay(t, -6.0, taus[0], 2.5, taus[1], -0.7))
    x = np.array(taus)
    expected = np.empty((t.size, 2))
    for k in range(2):
        h = 1e-6 * x[k]
        up, down = x.copy(), x.copy()
        up[k] += h
        down[k] -= h
        diff = _projected_residual(t, y, up) - _projected_residual(t, y, down)
        expected[:, k] = diff / (2.0 * h)
    projection = _project_double_exp(t, y, *taus)
    result = _projected_jacobian(t, projection, *taus)
    assert result == pytest.approx(expected, rel=1e-5, abs=1e-7)


def test_projected_jacobian_finite_at_tau_floor():
    """At the τ floor over a long window the projected Jacobian is finite."""
    t = np.linspace(0.0, 200.0, 10001)
    y = np.asarray(single_exp_decay(t, -3.0, 5.0, 0.2))
    with np.errstate(over="raise", invalid="raise", divide="raise", under="ignore"):
        projection = _project_double_exp(t, y, _TAU_FLOOR_MS, _TAU_FLOOR_MS * 2.0)
        result = _projected_jacobian(t, projection, _TAU_FLOOR_MS, _TAU_FLOOR_MS * 2.0)
    assert result.shape == (t.size, 2)
    assert np.all(np.isfinite(result))


# ---------------------------------------------------------------------------
# compute_tau_v_point — recovery of known parameters
# ---------------------------------------------------------------------------


def test_compute_tau_v_point_recovers_known_activation_tau():
    """A clean rise with τ=0.5 ms is recovered to within 5%."""
    rise_tau = 0.5
    t, i = _make_synth_sweep(rise_amp=-10.0, rise_tau=rise_tau, decay_tau=20.0)
    pt = compute_tau_v_point(
        time=t,
        current=i,
        voltage_step=-20.0,
        stim_start_ms=5.0,
        stim_end_ms=105.0,
    )
    assert pt.activation_converged is True
    assert pt.tau_activation_ms is not None
    assert pt.tau_activation_ms == pytest.approx(rise_tau, rel=0.05)


def test_compute_tau_v_point_recovers_known_inactivation_tau():
    """A clean decay with τ=8 ms is recovered to within 5%."""
    decay_tau = 8.0
    t, i = _make_synth_sweep(
        rise_amp=-12.0,
        rise_tau=0.5,
        decay_tau=decay_tau,
        rise_window_ms=2.0,
    )
    pt = compute_tau_v_point(
        time=t,
        current=i,
        voltage_step=-20.0,
        stim_start_ms=5.0,
        stim_end_ms=105.0,
    )
    assert pt.inactivation_converged is True
    assert pt.tau_inactivation_ms is not None
    assert pt.tau_inactivation_ms == pytest.approx(decay_tau, rel=0.05)
    assert pt.inactivation_is_double is False


def test_compute_tau_v_point_voltage_step_preserved():
    """The voltage_step argument passes through to the returned point."""
    t, i = _make_synth_sweep()
    pt = compute_tau_v_point(t, i, 42.0, 5.0, 105.0)
    assert pt.voltage_step == 42.0


# ---------------------------------------------------------------------------
# compute_tau_v_point — edge cases
# ---------------------------------------------------------------------------


def test_compute_tau_v_point_no_inactivation_returns_none():
    """Sustained current (peak ≈ end value) yields tau_inactivation_ms is None."""
    # decay_amp=0 makes the post-peak trace flat → no inactivation phase
    t, i = _make_synth_sweep(
        rise_amp=-10.0,
        rise_tau=0.5,
        decay_tau=8.0,
        asymptote=-10.0,  # asymptote equals plateau → no decay
        rise_window_ms=5.0,
    )
    pt = compute_tau_v_point(t, i, -20.0, 5.0, 105.0)
    assert pt.tau_inactivation_ms is None
    assert pt.inactivation_converged is False


def test_compute_tau_v_point_window_too_short_returns_none_taus():
    """A stimulus window with fewer than _MIN_FIT_POINTS samples yields None taus."""
    # 50 kHz sampling gives 0.02 ms per sample; a 0.05 ms window has ~3 samples
    t = np.linspace(0.0, 1.0, 51)  # dt = 0.02 ms
    i = np.zeros_like(t)
    pt = compute_tau_v_point(
        time=t,
        current=i,
        voltage_step=-20.0,
        stim_start_ms=0.50,
        stim_end_ms=0.55,
    )
    assert pt.tau_activation_ms is None
    assert pt.tau_inactivation_ms is None
    assert pt.activation_converged is False
    assert pt.inactivation_converged is False


def test_compute_tau_v_point_handles_constant_current_gracefully():
    """A flat current trace yields None taus without raising."""
    t = np.linspace(0.0, 100.0, 5001)
    i = np.full_like(t, -5.0)
    pt = compute_tau_v_point(t, i, -20.0, 5.0, 95.0)
    # No activation rise, no inactivation drop → both None
    assert pt.tau_activation_ms is None
    assert pt.activation_converged is False
    assert pt.tau_inactivation_ms is None
    assert pt.inactivation_converged is False


def test_compute_tau_v_point_fit_inactivation_false_skips_decay():
    """fit_inactivation=False reports tau_inactivation_ms as None for clean decay."""
    t, i = _make_synth_sweep(rise_tau=0.5, decay_tau=8.0)
    pt = compute_tau_v_point(
        time=t,
        current=i,
        voltage_step=-20.0,
        stim_start_ms=5.0,
        stim_end_ms=105.0,
        fit_inactivation=False,
    )
    assert pt.tau_inactivation_ms is None
    assert pt.inactivation_converged is False
    assert pt.activation_converged is True


# ---------------------------------------------------------------------------
# compute_tau_v_point — double-exponential acceptance
# ---------------------------------------------------------------------------


def _make_biexp_sweep(
    a_fast: float,
    tau_fast: float,
    a_slow: float,
    tau_slow: float,
    baseline: float = 0.0,
    asymptote: float = 0.0,
    stim_start: float = 5.0,
    stim_end: float = 205.0,
    rise_window_ms: float = 1.0,
    rise_tau: float = 0.3,
    sample_freq_khz: float = 50.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Build a sweep whose decay is the sum of two exponentials.

    Args:
        a_fast: Fast component amplitude.
        tau_fast: Fast time constant (ms).
        a_slow: Slow component amplitude.
        tau_slow: Slow time constant (ms).
        baseline: Pre-step current.
        asymptote: Asymptote of the decay.
        stim_start: Start of the step (ms).
        stim_end: End of the step (ms).
        rise_window_ms: Activation rise window (ms).
        rise_tau: τ for the rising phase (ms).
        sample_freq_khz: Sampling frequency (kHz).

    Returns:
        A 2-tuple ``(time, current)`` of NumPy arrays.
    """
    pre_post_padding = 5.0
    dt = 1.0 / sample_freq_khz
    n = (
        int(round((stim_end + pre_post_padding - (stim_start - pre_post_padding)) / dt))
        + 1
    )
    t = np.linspace(stim_start - pre_post_padding, stim_end + pre_post_padding, n)
    i = np.full_like(t, baseline, dtype=float)
    peak_value = a_fast + a_slow + asymptote
    rise_end = stim_start + rise_window_ms
    rise_mask = (t >= stim_start) & (t < rise_end)
    i[rise_mask] = single_exp_rise(
        t[rise_mask] - stim_start, peak_value - baseline, rise_tau, baseline
    )
    decay_mask = (t >= rise_end) & (t <= stim_end)
    i[decay_mask] = double_exp_decay(
        t[decay_mask] - rise_end,
        a_fast,
        tau_fast,
        a_slow,
        tau_slow,
        asymptote,
    )
    post_mask = t > stim_end
    i[post_mask] = asymptote
    return t, i


def test_compute_tau_v_point_double_exp_accepted_when_clearly_biexponential():
    """A clean A1*exp(-t/2) + A2*exp(-t/30) decay is recovered as double-exp."""
    t, i = _make_biexp_sweep(
        a_fast=-7.0,
        tau_fast=2.0,
        a_slow=-3.0,
        tau_slow=30.0,
        stim_end=305.0,
    )
    pt = compute_tau_v_point(t, i, -20.0, 5.0, 305.0)
    assert pt.inactivation_converged is True
    assert pt.inactivation_is_double is True
    assert pt.tau_inactivation_ms is not None
    assert pt.tau_inactivation_slow_ms is not None
    assert pt.tau_inactivation_ms == pytest.approx(2.0, rel=0.10)
    assert pt.tau_inactivation_slow_ms == pytest.approx(30.0, rel=0.10)


def test_compute_tau_v_point_resolves_a_fast_component_hidden_in_a_slow_decay():
    """A decay with components at 1.65 and 14.3 ms is reported as double-exponential."""
    t, i = _make_biexp_sweep(
        a_fast=-4.0,
        tau_fast=1.65,
        a_slow=-6.0,
        tau_slow=14.3,
        stim_end=105.0,
    )
    pt = compute_tau_v_point(t, i, -40.0, 5.0, 105.0)
    assert pt.inactivation_is_double is True
    assert pt.tau_inactivation_ms == pytest.approx(1.65, rel=0.02)
    assert pt.tau_inactivation_slow_ms == pytest.approx(14.3, rel=0.02)


def test_compute_tau_v_point_never_reports_a_sub_sample_time_constant():
    """A component faster than one sample interval is not reported as a τ.

    The decay is a 0.15 ms inactivation plus a 0.012 ms component, sampled
    every 0.025 ms, so the fast component only shapes the first sample after
    the peak.  A double-exponential fit captures it exactly, but the point
    reports the single-exponential τ instead.
    """
    sample_interval = 0.025
    t, i = _make_biexp_sweep(
        a_fast=-30.0,
        tau_fast=0.012,
        a_slow=-160.0,
        tau_slow=0.15,
        stim_end=25.0,
        sample_freq_khz=1.0 / sample_interval,
    )
    pt = compute_tau_v_point(t, i, 40.0, 5.0, 25.0)
    assert pt.inactivation_converged is True
    assert pt.tau_inactivation_ms is not None
    assert pt.inactivation_is_double is False
    assert pt.tau_inactivation_ms > sample_interval
    assert pt.tau_inactivation_ms == pytest.approx(0.15, rel=0.15)


def test_compute_tau_v_point_double_exp_rejected_when_marginal():
    """A pure single-exponential decay is not promoted to a double-exp fit."""
    t, i = _make_synth_sweep(
        rise_amp=-10.0,
        rise_tau=0.5,
        decay_tau=8.0,
        rise_window_ms=2.0,
    )
    pt = compute_tau_v_point(t, i, -20.0, 5.0, 105.0)
    assert pt.inactivation_converged is True
    assert pt.inactivation_is_double is False
    assert pt.tau_inactivation_slow_ms is None


# ---------------------------------------------------------------------------
# analyze_tau_v
# ---------------------------------------------------------------------------


def _tau_v_protocol(**overrides: float) -> ClampProtocol:
    """Build a voltage-step family whose step window is (5, 105) ms.

    Args:
        **overrides: Builder parameters to change.

    Returns:
        The protocol record, with steps at -40 and -20 mV.
    """
    params = {
        "pre_stimulus_duration": 5.0,
        "stimulus_duration": 100.0,
        "post_stimulus_duration": 5.0,
        "min_stimulus": -40.0,
        "max_stimulus": -20.0,
        "stimulus_step": 20.0,
    }
    params.update(overrides)
    return build_voltage_protocol("Step", **params)


def _synth_trace(time: np.ndarray, level: float) -> np.ndarray:
    """Sample :func:`_make_synth_sweep` on a run's time axis.

    Args:
        time: Time axis in ms.
        level: The sweep's step voltage in mV; unused.

    Returns:
        Current in µA/cm² with τ_activation 0.5 ms and τ_inactivation 8 ms.
    """
    t, i = _make_synth_sweep(rise_tau=0.5, decay_tau=8.0, sample_freq_khz=40.0)
    return np.interp(time, t, i)


def test_analyze_tau_v_fits_each_sweep_at_its_step_level():
    """Each sweep is fitted in the stimulus window and reported at its level."""
    run = make_vc_run(_tau_v_protocol(), _synth_trace)

    result = analyze_tau_v(run)

    assert result.voltage_steps == pytest.approx([-40.0, -20.0])
    assert result.tau_activation_values == pytest.approx([0.5, 0.5], rel=0.1)
    assert result.tau_inactivation_values == pytest.approx([8.0, 8.0], rel=0.1)


def test_analyze_tau_v_handles_mixed_success_and_failure():
    """One sweep with failed fits does not affect a successful sweep."""

    def trace(time: np.ndarray, level: float) -> np.ndarray:
        """Give the -40 mV sweep a flat current and the other a fittable one.

        Args:
            time: Time axis in ms.
            level: The sweep's step voltage in mV.

        Returns:
            Current in µA/cm².
        """
        if level == -40.0:
            return np.full_like(time, -2.0)
        return _synth_trace(time, level)

    result = analyze_tau_v(make_vc_run(_tau_v_protocol(), trace))

    points_by_v = {p.voltage_step: p for p in result.points}
    assert points_by_v[-20.0].tau_activation_ms is not None
    assert points_by_v[-40.0].tau_inactivation_ms is None


def test_analyze_tau_v_fit_inactivation_false_skips_decay_fits():
    """Turning off the inactivation fits leaves only activation taus."""
    run = make_vc_run(_tau_v_protocol(), _synth_trace)

    result = analyze_tau_v(run, fit_inactivation=False)

    assert result.tau_inactivation_values == [None, None]
    assert all(tau is not None for tau in result.tau_activation_values)


def test_tau_v_result_property_lists_match_points():
    """The convenience properties on TauVAnalysisResult agree with .points."""
    result = analyze_tau_v(make_vc_run(_tau_v_protocol(), _synth_trace))
    assert len(result.tau_activation_values) == 2
    assert len(result.tau_inactivation_values) == 2
    assert len(result.tau_inactivation_slow_values) == 2


@pytest.mark.parametrize(
    ("protocol", "message"),
    [
        (
            build_voltage_protocol(
                "Inactivation",
                min_stimulus=-100.0,
                max_stimulus=-40.0,
                stimulus_step=20.0,
            ),
            "not an Inactivation run",
        ),
        (_tau_v_protocol(min_stimulus=-20.0), "at least 2 sweeps"),
        (_tau_v_protocol(stimulus_duration=0.5), "at least 1 ms"),
    ],
    ids=["inactivation", "one-sweep", "short-step"],
)
def test_analyze_tau_v_rejects_a_run_it_cannot_measure(
    protocol: ClampProtocol, message: str
):
    """A run of the wrong protocol, one sweep or a too-short step raises.

    Args:
        protocol: The protocol of the rejected run.
        message: Pattern the error message must match.
    """
    with pytest.raises(ValueError, match=message):
        analyze_tau_v(make_vc_run(protocol))
