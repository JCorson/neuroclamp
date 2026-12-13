"""Analysis results state for the neuroclamp web UI."""

from typing import Any

import reflex as rx


class AnalysisState(rx.State):
    """State for AP, F-I, I-V, g-V, SFA, phase-plane, and impedance results."""

    ap_metrics: list[dict[str, Any]] = []  # Per-spike metrics (serialized)
    ap_summary: dict[str, Any] = {}  # Aggregate summary statistics
    ap_is_multi_sweep: bool = False  # True when AP data is pooled from multiple sweeps
    # Per-transient calcium-transient metrics (serialized).
    ca_transient_metrics: list[dict[str, Any]] = []
    # Aggregate calcium-transient summary statistics (em-dash for None).
    ca_transient_summary: dict[str, Any] = {}
    # Per-burst metrics (serialized).
    burst_metrics: list[dict[str, Any]] = []
    # Aggregate burst summary statistics (em-dash for None).
    burst_summary: dict[str, Any] = {}
    fi_data: dict[str, Any] = {}  # Serialized FIAnalysisResult for the UI
    iv_data: dict[str, Any] = {}  # Serialized IVAnalysisResult for the UI
    gv_data: dict[str, Any] = {}  # Serialized GVAnalysisResult for the UI
    # Serialized InactivationAnalysisResult (h∞ curve) for the UI.
    inactivation_data: dict[str, Any] = {}
    tau_v_data: dict[str, Any] = {}  # Serialized TauVAnalysisResult for the UI
    sfa_data: dict[str, Any] = {}  # Serialized SFAAnalysisResult for the UI
    hyperpolarization_data: dict[str, Any] = {}  # Serialized sag/rebound analysis
    impedance_data: dict[str, Any] = {}  # Serialized chirp impedance profile

    # The analysis figures, as the Plotly JSON ``rx.plotly`` takes.  The run's
    # executor step builds them off the event loop
    # (:func:`~neuroclamp_ui.state._sweep_executor._build_analysis_figures`);
    # an empty dict means the run has no such figure.
    fi_figure: dict[str, Any] = {}
    iv_figure: dict[str, Any] = {}
    gv_figure: dict[str, Any] = {}
    inactivation_figure: dict[str, Any] = {}
    tau_v_figure: dict[str, Any] = {}
    hyperpolarization_figure: dict[str, Any] = {}
    sfa_figure: dict[str, Any] = {}
    phase_plane_figure: dict[str, Any] = {}
    impedance_figure: dict[str, Any] = {}

    # Membrane test results — persisted across protocol/simulation changes.
    # Only invalidated when neuron parameters change (neuron_fingerprint mismatch).
    mt_input_resistance: str = ""  # R_in formatted as string (mode-aware)
    mt_time_constant: str = ""  # τ_m formatted as string (ms)
    mt_membrane_capacitance: str = ""  # C_m formatted as string (mode-aware)
    mt_r_units: str = "kΩ·cm²"  # units suffix for mt_input_resistance
    mt_c_units: str = "µF/cm²"  # units suffix for mt_membrane_capacitance
    mt_units_mode: str = "density"  # "density" or "absolute"
    mt_neuron_fingerprint: str = ""  # fingerprint used to detect stale cache
    mt_fit_converged: bool = True  # False when exponential fit did not converge

    def clear_results(self) -> None:
        """Clear all analysis result fields to their empty defaults.

        Called by SimulationState before populating new analysis data so that
        stale results from a previous run do not persist into the new one.
        """
        self.ap_metrics = []
        self.ap_summary = {}
        self.ap_is_multi_sweep = False
        self.ca_transient_metrics = []
        self.ca_transient_summary = {}
        self.burst_metrics = []
        self.burst_summary = {}
        self.fi_data = {}
        self.iv_data = {}
        self.gv_data = {}
        self.inactivation_data = {}
        self.tau_v_data = {}
        self.sfa_data = {}
        self.hyperpolarization_data = {}
        self.impedance_data = {}
        self.fi_figure = {}
        self.iv_figure = {}
        self.gv_figure = {}
        self.inactivation_figure = {}
        self.tau_v_figure = {}
        self.hyperpolarization_figure = {}
        self.sfa_figure = {}
        self.phase_plane_figure = {}
        self.impedance_figure = {}

    @rx.var
    def has_membrane_test(self) -> bool:
        """Return True when the membrane test has been run at least once.

        Uses ``mt_neuron_fingerprint`` as the sentinel: it is set unconditionally
        at the end of ``run_membrane_test`` (even when the fit fails and values
        are em-dashes), making it a more robust indicator than ``mt_input_resistance``.
        """
        return self.mt_neuron_fingerprint != ""

    @rx.var
    def has_ap_metrics(self) -> bool:
        """Return True when AP analysis results are available for display."""
        return len(self.ap_metrics) > 0

    @rx.var
    def has_ca_transient_metrics(self) -> bool:
        """Return True when calcium-transient analysis results are available."""
        return len(self.ca_transient_metrics) > 0

    @rx.var
    def has_burst_summary(self) -> bool:
        """Return True when a burst-analysis summary is available for display.

        The summary is emitted whenever the spike train was long enough to
        run the burst analyzer (≥1 spike) — even a zero-burst result still
        carries the threshold and method, so the UI can show that the
        analysis ran.  ``burst_metrics`` is a separate list (one entry per
        detected burst) and is empty when ``burst_count == 0``.
        """
        return len(self.burst_summary) > 0

    @rx.var
    def has_ap_or_fi(self) -> bool:
        """Return True when AP metrics, F-I, or hyperpolarization data are available."""
        return (
            len(self.ap_metrics) > 0
            or len(self.fi_data) > 0
            or len(self.hyperpolarization_data) > 0
        )

    @rx.var
    def has_fi_data(self) -> bool:
        """Return True when F-I analysis results are available for display."""
        return len(self.fi_data) > 0

    @rx.var
    def has_iv_data(self) -> bool:
        """Return True when I-V analysis results are available for display."""
        return len(self.iv_data) > 0

    @rx.var
    def has_gv_data(self) -> bool:
        """Return True when g-V analysis results are available for display."""
        return len(self.gv_data) > 0

    @rx.var
    def has_inactivation_data(self) -> bool:
        """Return True when h∞ steady-state inactivation results are available."""
        return len(self.inactivation_data) > 0

    @rx.var
    def has_tau_v_data(self) -> bool:
        """Return True when τ-V analysis results are available for display."""
        return len(self.tau_v_data) > 0

    @rx.var
    def has_sfa_data(self) -> bool:
        """Return True when SFA analysis results are available for display."""
        return len(self.sfa_data) > 0

    @rx.var
    def has_hyperpolarization_data(self) -> bool:
        """Return True when hyperpolarization (sag/rebound) results are available."""
        return len(self.hyperpolarization_data) > 0

    @rx.var
    def has_phase_plane_data(self) -> bool:
        """Return True when the run has a phase-plane figure to display.

        The V and dV/dt traces behind the figure stay on the server; the
        browser receives only the figure.
        """
        return len(self.phase_plane_figure) > 0

    @rx.var
    def has_impedance_data(self) -> bool:
        """Return True when a renderable chirp impedance-profile is available.

        A dict carrying only an ``unavailable_reason`` (the analysis bailed out)
        is intentionally treated as *no* impedance data so the panel falls
        through to the reason-aware placeholder.
        """
        return "frequencies" in self.impedance_data

    @rx.var
    def impedance_unavailable_reason(self) -> str:
        """Return the reason the chirp impedance analysis didn't run, or ``""``.

        Set by :func:`neuroclamp_ui.state._analysis_format._compute_impedance_data`
        when :func:`neuroclamp.analyze_impedance` returns ``None``; the impedance
        panel renders this in place of the generic placeholder.
        """
        return self.impedance_data.get("unavailable_reason", "")

    @rx.var
    def impedance_caption(self) -> str:
        """Return the sub-window caption for the impedance plot, or ``""``.

        Populated when ``analyze_impedance`` recovered the profile from a
        spike-free sub-window rather than the full chirp window.
        """
        return self.impedance_data.get("caption", "")
