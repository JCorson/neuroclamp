"""Simulation tests for the ion channel framework.

Run current- and voltage-clamp simulations of neurons with optional
channels added, and check the recorded columns, gate bounds and current
bookkeeping.  The channel math without simulation lives in
``tests/unit/test_channels.py``.
"""

import dataclasses
from typing import Any

import numpy as np
import pytest

from neuroclamp.calcium import CalciumDynamics
from neuroclamp.channels import (
    GatingVariable,
    IonChannel,
    IonSpecies,
    NernstSpec,
    make_ical_channel,
    make_ican_channel,
    make_icat_channel,
    make_ih_channel,
    make_ika_channel,
    make_ikca_channel,
    make_ikir_channel,
    make_ikv31_channel,
    make_im_channel,
    make_inap_channel,
    make_inar_channel,
    make_snc_kv4_channel,
)
from neuroclamp.clamp_simulations import simulate_current_clamp, simulate_voltage_clamp
from neuroclamp.constants import SIM_SAMPLING_FREQ
from neuroclamp.neuron import Neuron
from neuroclamp.presets import make_dopaminergic, make_squid_giant_axon
from neuroclamp.protocols import step_current, step_voltage
from neuroclamp.rates import CalciumDependentFn, VoltageOnlyFn


def _hh_with(*extras: IonChannel, **overrides: Any) -> Neuron:
    """Build an HH52 squid neuron with the given extra channels appended.

    Args:
        *extras: Channels appended after the HH52 Na⁺, K⁺ and leak channels.
        **overrides: Neuron fields set with :func:`dataclasses.replace` after
            the channels are assembled.

    Returns:
        The neuron.
    """
    base = make_squid_giant_axon()
    return dataclasses.replace(base, channels=base.channels + extras, **overrides)


def test_current_clamp_no_additional_channels_identical_columns(hh_model):
    """simulate_current_clamp with no additional channels has exact classic columns."""
    stim = step_current(
        duration=10.0,
        current_amplitude=10.0,
        step_start=2.0,
        step_duration=5.0,
        sampling_frequency=40000.0,
    )
    result = simulate_current_clamp(hh_model, stim)
    expected = {
        "time",
        "voltage",
        "INa",
        "IK",
        "INaL",
        "IKL",
        "Itotal",
        "n",
        "m",
        "h",
    }
    assert result.dtype.names is not None
    assert set(result.dtype.names) == expected


def test_voltage_clamp_no_additional_channels_identical_columns(hh_model):
    """simulate_voltage_clamp with no additional channels has exact classic columns."""
    prot = step_voltage(
        duration=10.0,
        voltage_amplitude=0.0,
        step_start=2.0,
        step_duration=5.0,
        holding_voltage=-70.0,
        sampling_frequency=40000.0,
    )
    result = simulate_voltage_clamp(hh_model, prot)
    expected = {
        "time",
        "voltage",
        "Itotal",
        "INa",
        "IK",
        "INaL",
        "IKL",
        "n",
        "m",
        "h",
    }
    assert result.dtype.names is not None
    assert set(result.dtype.names) == expected


def test_current_clamp_empty_neuron_holds_v_rest():
    """A Neuron with no channels has no membrane currents; voltage stays at v_rest."""
    stim = step_current(
        duration=5.0,
        current_amplitude=0.0,
        step_start=1.0,
        step_duration=1.0,
        sampling_frequency=40000.0,
    )
    result = simulate_current_clamp(Neuron(), stim)
    expected = np.full_like(result["voltage"], Neuron().v_rest)
    np.testing.assert_allclose(result["voltage"], expected, atol=1e-12)


def test_current_clamp_with_ih_extra_columns():
    """Current clamp with h channel adds Ih and r columns."""
    neuron = _hh_with(make_ih_channel())
    stim = step_current(
        duration=20.0,
        current_amplitude=10.0,
        step_start=5.0,
        step_duration=10.0,
        sampling_frequency=40000.0,
    )
    result = simulate_current_clamp(neuron, stim)
    assert result.dtype.names is not None
    assert "Ih" in result.dtype.names
    assert "r" in result.dtype.names


def test_current_clamp_ih_gating_variable_in_bounds():
    """Ih gating variable r stays in [0, 1] during current clamp."""
    neuron = _hh_with(make_ih_channel())
    stim = step_current(
        duration=30.0,
        current_amplitude=10.0,
        step_start=5.0,
        step_duration=20.0,
        sampling_frequency=40000.0,
    )
    result = simulate_current_clamp(neuron, stim)
    assert result["r"].min() >= 0.0
    assert result["r"].max() <= 1.0


def test_voltage_clamp_with_ih_extra_columns():
    """Voltage clamp with h channel adds Ih and r columns."""
    neuron = _hh_with(make_ih_channel())
    prot = step_voltage(
        duration=20.0,
        voltage_amplitude=-40.0,
        step_start=5.0,
        step_duration=10.0,
        holding_voltage=-70.0,
        sampling_frequency=40000.0,
    )
    result = simulate_voltage_clamp(neuron, prot)
    assert result.dtype.names is not None
    assert "Ih" in result.dtype.names
    assert "r" in result.dtype.names


def test_voltage_clamp_total_current_includes_ih():
    """total_current includes Ih contribution: I_total == I_Na + I_K + I_L + I_Ih."""
    neuron = _hh_with(make_ih_channel())
    prot = step_voltage(
        duration=10.0,
        voltage_amplitude=-40.0,
        step_start=2.0,
        step_duration=5.0,
        holding_voltage=-70.0,
        sampling_frequency=40000.0,
    )
    result = simulate_voltage_clamp(neuron, prot)
    expected = (
        result["INa"] + result["IK"] + result["INaL"] + result["IKL"] + result["Ih"]
    )
    np.testing.assert_allclose(result["Itotal"], expected, rtol=1e-10)


def test_multiple_optional_channels_coexist():
    """Two distinct optional channels can coexist and each contributes columns."""
    ch1 = make_ih_channel(g_max=0.1)
    gv2 = GatingVariable(
        name="q",
        power=1,
        alpha=VoltageOnlyFn(lambda V, ca_i: 0.05),
        beta=VoltageOnlyFn(lambda V, ca_i: 0.05),
    )
    ch2 = IonChannel(
        name="q",
        g_max=0.05,
        gating_variables=(gv2,),
        reversal_spec=NernstSpec(IonSpecies.POTASSIUM),
    )
    neuron = _hh_with(ch1, ch2)
    stim = step_current(
        duration=10.0,
        current_amplitude=5.0,
        step_start=2.0,
        step_duration=5.0,
        sampling_frequency=40000.0,
    )
    result = simulate_current_clamp(neuron, stim)
    assert result.dtype.names is not None
    assert "Ih" in result.dtype.names
    assert "Iq" in result.dtype.names
    assert "r" in result.dtype.names
    assert "q" in result.dtype.names


def test_current_clamp_with_ika_extra_columns():
    """Current clamp with Ka channel adds IKa, a, and b columns."""
    neuron = _hh_with(make_ika_channel())
    stim = step_current(
        duration=20.0,
        current_amplitude=10.0,
        step_start=5.0,
        step_duration=10.0,
        sampling_frequency=40000.0,
    )
    result = simulate_current_clamp(neuron, stim)
    assert result.dtype.names is not None
    assert "IKa" in result.dtype.names
    assert "a" in result.dtype.names
    assert "b" in result.dtype.names


def test_current_clamp_ika_gating_in_bounds():
    """IKa gating variables a and b stay in [0, 1] during current clamp."""
    neuron = _hh_with(make_ika_channel())
    stim = step_current(
        duration=30.0,
        current_amplitude=10.0,
        step_start=5.0,
        step_duration=20.0,
        sampling_frequency=40000.0,
    )
    result = simulate_current_clamp(neuron, stim)
    assert result["a"].min() >= 0.0
    assert result["a"].max() <= 1.0
    assert result["b"].min() >= 0.0
    assert result["b"].max() <= 1.0


def test_voltage_clamp_with_ika_extra_columns():
    """Voltage clamp with Ka channel adds IKa, a, and b columns."""
    neuron = _hh_with(make_ika_channel())
    prot = step_voltage(
        duration=20.0,
        voltage_amplitude=0.0,
        step_start=5.0,
        step_duration=10.0,
        holding_voltage=-70.0,
        sampling_frequency=40000.0,
    )
    result = simulate_voltage_clamp(neuron, prot)
    assert result.dtype.names is not None
    assert "IKa" in result.dtype.names
    assert "a" in result.dtype.names
    assert "b" in result.dtype.names


def test_ika_and_ih_coexist():
    """Ka and h channels can coexist and each contributes its columns."""
    neuron = _hh_with(make_ika_channel(), make_ih_channel())
    stim = step_current(
        duration=20.0,
        current_amplitude=10.0,
        step_start=5.0,
        step_duration=10.0,
        sampling_frequency=40000.0,
    )
    result = simulate_current_clamp(neuron, stim)
    assert result.dtype.names is not None
    assert "IKa" in result.dtype.names
    assert "Ih" in result.dtype.names
    assert "a" in result.dtype.names
    assert "b" in result.dtype.names
    assert "r" in result.dtype.names


def test_current_clamp_with_ikv31():
    """Current clamp with IKv31 channel adds Kv31 and nk columns."""
    neuron = _hh_with(make_ikv31_channel())
    stimulus = np.zeros(int(40_000 * 0.05))
    result = simulate_current_clamp(neuron=neuron, current_external=stimulus)
    assert "IKv31" in result.dtype.names
    assert "nk" in result.dtype.names


def test_current_clamp_with_inap_extra_columns():
    """Current clamp with INaP channel exposes both p and sNaP gating columns."""
    neuron = _hh_with(make_inap_channel())
    stim = step_current(
        duration=20.0,
        current_amplitude=10.0,
        step_start=5.0,
        step_duration=10.0,
        sampling_frequency=40000.0,
    )
    result = simulate_current_clamp(neuron, stim)
    assert result.dtype.names is not None
    assert "INaP" in result.dtype.names
    assert "p" in result.dtype.names
    assert "sNaP" in result.dtype.names


def test_voltage_clamp_with_inap_extra_columns():
    """Voltage clamp with NaP channel adds INaP and p columns."""
    neuron = _hh_with(make_inap_channel())
    prot = step_voltage(
        duration=20.0,
        voltage_amplitude=0.0,
        step_start=5.0,
        step_duration=10.0,
        holding_voltage=-70.0,
        sampling_frequency=40000.0,
    )
    result = simulate_voltage_clamp(neuron, prot)
    assert result.dtype.names is not None
    assert "INaP" in result.dtype.names
    assert "p" in result.dtype.names


def test_current_clamp_inap_gating_in_bounds():
    """INaP gating variable p stays in [0, 1] during current clamp."""
    neuron = _hh_with(make_inap_channel())
    stim = step_current(
        duration=30.0,
        current_amplitude=10.0,
        step_start=5.0,
        step_duration=20.0,
        sampling_frequency=40000.0,
    )
    result = simulate_current_clamp(neuron, stim)
    assert result["p"].min() >= 0.0
    assert result["p"].max() <= 1.0


def test_current_clamp_inap_slow_inactivation_gating_in_bounds():
    """Both p and sNaP gates stay in [0, 1] during current clamp."""
    neuron = _hh_with(make_inap_channel())
    stim = step_current(
        duration=30.0,
        current_amplitude=10.0,
        step_start=5.0,
        step_duration=20.0,
        sampling_frequency=40000.0,
    )
    result = simulate_current_clamp(neuron, stim)
    assert result["p"].min() >= 0.0
    assert result["p"].max() <= 1.0
    assert result["sNaP"].min() >= 0.0
    assert result["sNaP"].max() <= 1.0


def test_current_clamp_with_inar_extra_columns():
    """Current clamp with NaR channel adds INaR, s, and hr columns."""
    neuron = _hh_with(make_inar_channel())
    stim = step_current(
        duration=20.0,
        current_amplitude=10.0,
        step_start=5.0,
        step_duration=10.0,
        sampling_frequency=40000.0,
    )
    result = simulate_current_clamp(neuron, stim)
    assert result.dtype.names is not None
    assert "INaR" in result.dtype.names
    assert "s" in result.dtype.names
    assert "hr" in result.dtype.names


def test_voltage_clamp_with_inar_extra_columns():
    """Voltage clamp with NaR channel adds INaR, s, and hr columns."""
    neuron = _hh_with(make_inar_channel())
    prot = step_voltage(
        duration=20.0,
        voltage_amplitude=0.0,
        step_start=5.0,
        step_duration=10.0,
        holding_voltage=-70.0,
        sampling_frequency=40000.0,
    )
    result = simulate_voltage_clamp(neuron, prot)
    assert result.dtype.names is not None
    assert "INaR" in result.dtype.names
    assert "s" in result.dtype.names
    assert "hr" in result.dtype.names


def test_current_clamp_inar_gating_in_bounds():
    """INaR gating variables s and hr stay in [0, 1] during current clamp."""
    neuron = _hh_with(make_inar_channel())
    stim = step_current(
        duration=30.0,
        current_amplitude=10.0,
        step_start=5.0,
        step_duration=20.0,
        sampling_frequency=40000.0,
    )
    result = simulate_current_clamp(neuron, stim)
    assert result["s"].min() >= 0.0
    assert result["s"].max() <= 1.0
    assert result["hr"].min() >= 0.0
    assert result["hr"].max() <= 1.0


def test_inap_and_inar_coexist():
    """NaP and NaR channels can coexist and each contributes columns."""
    neuron = _hh_with(make_inap_channel(), make_inar_channel())
    stim = step_current(
        duration=20.0,
        current_amplitude=10.0,
        step_start=5.0,
        step_duration=10.0,
        sampling_frequency=40000.0,
    )
    result = simulate_current_clamp(neuron, stim)
    assert result.dtype.names is not None
    assert "INaP" in result.dtype.names
    assert "INaR" in result.dtype.names
    assert "p" in result.dtype.names
    assert "s" in result.dtype.names
    assert "hr" in result.dtype.names


def test_inap_slow_inactivation_and_inar_no_gate_collision():
    """INaP slow inactivation and INaR coexist with distinct gate columns.

    Regression test for the gate-naming hazard noted in the channel
    docstring: the gating-state dictionary is keyed by gate name only, so
    INaP's slow inactivation gate must be named ``sNaP`` (not ``s``) to
    avoid aliasing with :func:`make_inar_channel`'s activation gate.
    """
    neuron = _hh_with(make_inap_channel(), make_inar_channel())
    stim = step_current(
        duration=20.0,
        current_amplitude=10.0,
        step_start=5.0,
        step_duration=10.0,
        sampling_frequency=40000.0,
    )
    result = simulate_current_clamp(neuron, stim)
    assert result.dtype.names is not None
    # Both gates present and distinct
    assert "sNaP" in result.dtype.names
    assert "s" in result.dtype.names


def test_all_additional_channels_coexist():
    """All seven additional channels (Ih, IKa, INaP, INaR, IM, IKir, IKCa) coexist."""
    neuron = _hh_with(
        make_ih_channel(),
        make_ika_channel(),
        make_inap_channel(),
        make_inar_channel(),
        make_im_channel(),
        make_ikir_channel(),
        make_ikca_channel(),
        calcium_dynamics=CalciumDynamics(),
    )
    stim = step_current(
        duration=20.0,
        current_amplitude=10.0,
        step_start=5.0,
        step_duration=10.0,
        sampling_frequency=40000.0,
    )
    result = simulate_current_clamp(neuron, stim)
    assert result.dtype.names is not None
    for col in (
        "Ih",
        "IKa",
        "INaP",
        "INaR",
        "IM",
        "IKir",
        "IKCa",
    ):
        assert col in result.dtype.names
    for gate in ("r", "a", "b", "p", "s", "hr", "w", "kir", "q"):
        assert gate in result.dtype.names


def test_current_clamp_with_im_extra_columns():
    """Current clamp with M channel adds IM and w columns."""
    neuron = _hh_with(make_im_channel())
    stim = step_current(
        duration=20.0,
        current_amplitude=10.0,
        step_start=5.0,
        step_duration=10.0,
        sampling_frequency=40000.0,
    )
    result = simulate_current_clamp(neuron, stim)
    assert result.dtype.names is not None
    assert "IM" in result.dtype.names
    assert "w" in result.dtype.names


def test_voltage_clamp_with_im_extra_columns():
    """Voltage clamp with M channel adds IM and w columns."""
    neuron = _hh_with(make_im_channel())
    prot = step_voltage(
        duration=20.0,
        voltage_amplitude=0.0,
        step_start=5.0,
        step_duration=10.0,
        holding_voltage=-70.0,
        sampling_frequency=40000.0,
    )
    result = simulate_voltage_clamp(neuron, prot)
    assert result.dtype.names is not None
    assert "IM" in result.dtype.names
    assert "w" in result.dtype.names


def test_current_clamp_im_gating_in_bounds():
    """IM gating variable w stays in [0, 1] during current clamp."""
    neuron = _hh_with(make_im_channel())
    stim = step_current(
        duration=30.0,
        current_amplitude=10.0,
        step_start=5.0,
        step_duration=20.0,
        sampling_frequency=40000.0,
    )
    result = simulate_current_clamp(neuron, stim)
    assert result["w"].min() >= 0.0
    assert result["w"].max() <= 1.0


def test_current_clamp_with_ikir_extra_columns():
    """Current clamp with Kir channel adds IKir and kir columns."""
    neuron = _hh_with(make_ikir_channel())
    stim = step_current(
        duration=20.0,
        current_amplitude=10.0,
        step_start=5.0,
        step_duration=10.0,
        sampling_frequency=40000.0,
    )
    result = simulate_current_clamp(neuron, stim)
    assert result.dtype.names is not None
    assert "IKir" in result.dtype.names
    assert "kir" in result.dtype.names


def test_voltage_clamp_with_ikir_extra_columns():
    """Voltage clamp with Kir channel adds IKir and kir columns."""
    neuron = _hh_with(make_ikir_channel())
    prot = step_voltage(
        duration=20.0,
        voltage_amplitude=0.0,
        step_start=5.0,
        step_duration=10.0,
        holding_voltage=-70.0,
        sampling_frequency=40000.0,
    )
    result = simulate_voltage_clamp(neuron, prot)
    assert result.dtype.names is not None
    assert "IKir" in result.dtype.names
    assert "kir" in result.dtype.names


def test_current_clamp_ikir_gating_in_bounds():
    """IKir gating variable kir stays in [0, 1] during current clamp."""
    neuron = _hh_with(make_ikir_channel())
    stim = step_current(
        duration=30.0,
        current_amplitude=10.0,
        step_start=5.0,
        step_duration=20.0,
        sampling_frequency=40000.0,
    )
    result = simulate_current_clamp(neuron, stim)
    assert result["kir"].min() >= 0.0
    assert result["kir"].max() <= 1.0


def test_calcium_gating_variable_in_integrator():
    """A channel with a Ca²⁺-sensitive GatingVariable runs without error."""
    cg = GatingVariable(
        name="q_test",
        power=1,
        alpha=CalciumDependentFn(lambda V, ca_i: 0.1 * ca_i if ca_i > 0 else 0.0),
        beta=VoltageOnlyFn(lambda V, ca_i: 0.1),
    )
    ch = IonChannel(
        name="Test",
        g_max=0.5,
        gating_variables=(cg,),
        reversal_spec=NernstSpec(IonSpecies.POTASSIUM),
    )

    neuron = _hh_with(
        ch,
        calcium_dynamics=CalciumDynamics(),
    )
    stim = step_current(
        duration=10.0,
        current_amplitude=0.0,
        step_start=2.0,
        step_duration=5.0,
        sampling_frequency=40000.0,
    )
    result = simulate_current_clamp(neuron, stim)
    assert result.dtype.names is not None
    assert "ITest" in result.dtype.names
    assert "q_test" in result.dtype.names


def test_existing_channels_unaffected_by_calcium_gating_infra():
    """Voltage-only channels still work alongside Ca²⁺-sensitive gate infrastructure."""
    neuron = _hh_with(make_ih_channel(), make_ika_channel())
    stim = step_current(
        duration=10.0,
        current_amplitude=10.0,
        step_start=2.0,
        step_duration=5.0,
        sampling_frequency=40000.0,
    )
    result = simulate_current_clamp(neuron, stim)
    assert result.dtype.names is not None
    assert "Ih" in result.dtype.names
    assert "IKa" in result.dtype.names
    assert result["r"].min() >= 0.0
    assert result["r"].max() <= 1.0


def test_current_clamp_with_ikca():
    """Current clamp with KCa channel adds IKCa and q columns."""
    neuron = _hh_with(
        make_ikca_channel(),
        calcium_dynamics=CalciumDynamics(),
    )
    stim = step_current(
        duration=20.0,
        current_amplitude=10.0,
        step_start=5.0,
        step_duration=10.0,
        sampling_frequency=40000.0,
    )
    result = simulate_current_clamp(neuron, stim)
    assert result.dtype.names is not None
    assert "IKCa" in result.dtype.names
    assert "q" in result.dtype.names


def test_current_clamp_ikca_gating_in_bounds():
    """IKCa gating variable q stays in [0, 1] during current clamp."""
    neuron = _hh_with(
        make_ikca_channel(),
        calcium_dynamics=CalciumDynamics(),
    )
    stim = step_current(
        duration=30.0,
        current_amplitude=10.0,
        step_start=5.0,
        step_duration=20.0,
        sampling_frequency=40000.0,
    )
    result = simulate_current_clamp(neuron, stim)
    assert result["q"].min() >= 0.0
    assert result["q"].max() <= 1.0


def test_current_clamp_with_ical_extra_columns():
    """Current clamp with CaL channel adds ICaL, d, and f columns."""
    neuron = _hh_with(
        make_ical_channel(),
        calcium_dynamics=CalciumDynamics(),
    )
    stim = step_current(
        duration=20.0,
        current_amplitude=10.0,
        step_start=5.0,
        step_duration=10.0,
        sampling_frequency=40000.0,
    )
    result = simulate_current_clamp(neuron, stim)
    assert result.dtype.names is not None
    assert "ICaL" in result.dtype.names
    assert "d" in result.dtype.names
    assert "f" in result.dtype.names


def test_current_clamp_ical_gating_in_bounds():
    """ICaL gating variables d and f stay in [0, 1] during current clamp."""
    neuron = _hh_with(
        make_ical_channel(),
        calcium_dynamics=CalciumDynamics(),
    )
    stim = step_current(
        duration=30.0,
        current_amplitude=10.0,
        step_start=5.0,
        step_duration=20.0,
        sampling_frequency=40000.0,
    )
    result = simulate_current_clamp(neuron, stim)
    assert result["d"].min() >= 0.0
    assert result["d"].max() <= 1.0
    assert result["f"].min() >= 0.0
    assert result["f"].max() <= 1.0


def test_voltage_clamp_with_ical_extra_columns():
    """Voltage clamp with CaL channel adds ICaL, d, and f columns."""
    neuron = _hh_with(
        make_ical_channel(),
        calcium_dynamics=CalciumDynamics(),
    )
    prot = step_voltage(
        duration=20.0,
        voltage_amplitude=0.0,
        step_start=5.0,
        step_duration=10.0,
        holding_voltage=-70.0,
        sampling_frequency=40000.0,
    )
    result = simulate_voltage_clamp(neuron, prot)
    assert result.dtype.names is not None
    assert "ICaL" in result.dtype.names
    assert "d" in result.dtype.names
    assert "f" in result.dtype.names


def test_current_clamp_with_icat_extra_columns():
    """Current clamp with CaT channel adds ICaT, dt, and ft columns."""
    neuron = _hh_with(
        make_icat_channel(),
        calcium_dynamics=CalciumDynamics(),
    )
    stim = step_current(
        duration=20.0,
        current_amplitude=10.0,
        step_start=5.0,
        step_duration=10.0,
        sampling_frequency=40000.0,
    )
    result = simulate_current_clamp(neuron, stim)
    assert result.dtype.names is not None
    assert "ICaT" in result.dtype.names
    assert "dt" in result.dtype.names
    assert "ft" in result.dtype.names


def test_current_clamp_icat_gating_in_bounds():
    """ICaT gating variables dt and ft stay in [0, 1] during current clamp."""
    neuron = _hh_with(
        make_icat_channel(),
        calcium_dynamics=CalciumDynamics(),
    )
    stim = step_current(
        duration=30.0,
        current_amplitude=10.0,
        step_start=5.0,
        step_duration=20.0,
        sampling_frequency=40000.0,
    )
    result = simulate_current_clamp(neuron, stim)
    assert result["dt"].min() >= 0.0
    assert result["dt"].max() <= 1.0
    assert result["ft"].min() >= 0.0
    assert result["ft"].max() <= 1.0


def test_voltage_clamp_with_icat_extra_columns():
    """Voltage clamp with CaT channel adds ICaT, dt, and ft columns."""
    neuron = _hh_with(
        make_icat_channel(),
        calcium_dynamics=CalciumDynamics(),
    )
    prot = step_voltage(
        duration=20.0,
        voltage_amplitude=0.0,
        step_start=5.0,
        step_duration=10.0,
        holding_voltage=-70.0,
        sampling_frequency=40000.0,
    )
    result = simulate_voltage_clamp(neuron, prot)
    assert result.dtype.names is not None
    assert "ICaT" in result.dtype.names
    assert "dt" in result.dtype.names
    assert "ft" in result.dtype.names


def test_current_clamp_with_ican_extra_columns():
    """Current clamp with CaN channel adds ICaN, dn, and fn columns."""
    neuron = _hh_with(
        make_ican_channel(),
        calcium_dynamics=CalciumDynamics(),
    )
    stim = step_current(
        duration=20.0,
        current_amplitude=10.0,
        step_start=5.0,
        step_duration=10.0,
        sampling_frequency=40000.0,
    )
    result = simulate_current_clamp(neuron, stim)
    assert result.dtype.names is not None
    assert "ICaN" in result.dtype.names
    assert "dn" in result.dtype.names
    assert "fn" in result.dtype.names


def test_current_clamp_ican_gating_in_bounds():
    """ICaN gating variables dn and fn stay in [0, 1] during current clamp."""
    neuron = _hh_with(
        make_ican_channel(),
        calcium_dynamics=CalciumDynamics(),
    )
    stim = step_current(
        duration=30.0,
        current_amplitude=10.0,
        step_start=5.0,
        step_duration=20.0,
        sampling_frequency=40000.0,
    )
    result = simulate_current_clamp(neuron, stim)
    assert result["dn"].min() >= 0.0
    assert result["dn"].max() <= 1.0
    assert result["fn"].min() >= 0.0
    assert result["fn"].max() <= 1.0


def test_voltage_clamp_with_ican_extra_columns():
    """Voltage clamp with CaN channel adds ICaN, dn, and fn columns."""
    neuron = _hh_with(
        make_ican_channel(),
        calcium_dynamics=CalciumDynamics(),
    )
    prot = step_voltage(
        duration=20.0,
        voltage_amplitude=0.0,
        step_start=5.0,
        step_duration=10.0,
        holding_voltage=-70.0,
        sampling_frequency=40000.0,
    )
    result = simulate_voltage_clamp(neuron, prot)
    assert result.dtype.names is not None
    assert "ICaN" in result.dtype.names
    assert "dn" in result.dtype.names
    assert "fn" in result.dtype.names


@pytest.mark.parametrize("backend", ["python", "rust"])
def test_snc_kv4_step_matches_snc_a_current(backend):
    """A −100 → −40 mV step reproduces the SNc A-current of Haddjeri-Hopkins 2021.

    Haddjeri-Hopkins et al. (2021) evoke I_A in mouse SNc DA neurons with a
    500 ms prestep to −100 mV and a step to −40 mV.  The current peaks at about
    2.1 nA (16.5 pA/pF with the about 130 pF capacitance implied by their
    reported charge and charge density), decays with a 30.9 ms time constant,
    and leaves a small window current.  The channel is added to the SNc
    dopaminergic preset, whose rates are held at their 35 °C reference
    (Q10 = 1).

    Args:
        backend: Simulation backend.
    """
    base = make_dopaminergic()
    neuron = dataclasses.replace(
        base, channels=(*base.channels, make_snc_kv4_channel())
    )
    protocol = step_voltage(
        duration=1000.0,
        voltage_amplitude=-40.0,
        step_start=500.0,
        holding_voltage=-100.0,
    )
    result = simulate_voltage_clamp(neuron, protocol, backend=backend)
    per_ms = int(SIM_SAMPLING_FREQ / 1000)
    current = np.asarray(result["IKv4"])[500 * per_ms :]
    peak = int(np.argmax(current))
    assert current[peak] == pytest.approx(16.5, rel=0.02)
    assert current[-1] < 0.05 * current[peak]

    t_ms = np.arange(len(current)) / per_ms
    decay = slice(peak + 2 * per_ms, peak + 150 * per_ms)
    slope = np.polyfit(t_ms[decay], np.log(current[decay] - current[-1]), 1)[0]
    assert -1.0 / slope == pytest.approx(30.9, rel=0.02)
