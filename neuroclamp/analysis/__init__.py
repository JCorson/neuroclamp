"""Analysis subpackage for neuroclamp.

Provides tools for extracting quantitative metrics from simulation results.

Modules:
    ap_metrics: Action potential detection and metric extraction.
    burst_metrics: Burst detection and burst-metric extraction.
    calcium_transients: Calcium transient detection and decay-τ fitting.
    derivatives: General-purpose derivative utilities (e.g. dV/dt).
    fi_curve: F-I curve construction from current clamp multi-sweep results.
    hyperpolarization: Sag and rebound analysis from hyperpolarization sweeps.
    impedance: Impedance-profile analysis from a chirp current-clamp run.
    inactivation: Steady-state inactivation (h∞) curve of a VC Inactivation run.
    iv_curve: I-V curve of a voltage-clamp Step run.
    membrane_test: Dedicated membrane test for passive property characterization.
    passive_properties: Passive membrane property extraction (R_in, τₘ, Cₘ).
    run_spikes: Spike analyses of a current-clamp ClampRun.
    sfa: Spike-frequency adaptation curves and adaptation index.
    tau_v: Activation/inactivation time-constant fits of a voltage-clamp Step run.

Every numeric field of a result record declares its unit as dataclass field
metadata. :func:`to_jsonable` converts any result to JSON-ready builtins, and
:func:`result_units` gives the units of a result type's fields.
"""

from ._units import result_units, to_jsonable
from .ap_metrics import (
    APAnalysisResult,
    SpikeMetrics,
    analyze_aps,
    analyze_aps_from_result,
)
from .burst_metrics import (
    BurstAnalysisResult,
    BurstMetrics,
    analyze_bursts,
    analyze_bursts_from_result,
)
from .calcium_transients import (
    CalciumTransient,
    CalciumTransientAnalysisResult,
    analyze_calcium_transients,
    analyze_calcium_transients_from_result,
)
from .derivatives import compute_dvdt
from .fi_curve import (
    FIAnalysisResult,
    FIPoint,
    RheobaseEstimate,
    analyze_run_fi,
    compute_fi_point,
    estimate_rheobase,
)
from .gv_curve import (
    BoltzmannFit,
    GVAnalysisResult,
    GVPoint,
    analyze_gv,
    boltzmann,
    gv_sodium_channel,
)
from .hyperpolarization import (
    HyperpolarizationAnalysisResult,
    SagPoint,
    analyze_run_hyperpolarization,
    compute_sag_point,
)
from .impedance import (
    ImpedanceProfile,
    analyze_impedance,
    impedance_unavailable_reason,
)
from .inactivation import (
    InactivationAnalysisResult,
    InactivationPoint,
    analyze_inactivation,
)
from .iv_curve import IVAnalysisResult, IVPoint, analyze_iv, compute_iv_point
from .membrane_test import (
    MEMBRANE_TEST_CURRENT,
    MEMBRANE_TEST_POST_MS,
    MEMBRANE_TEST_PRE_MS,
    MEMBRANE_TEST_STEP_MS,
    run_membrane_test,
)
from .passive_properties import (
    PassiveProperties,
    PassivePropertiesAnalysisResult,
    analyze_passive_properties,
    density_to_absolute_c_m,
    density_to_absolute_r_in,
    is_subthreshold,
    longest_subthreshold_run,
)
from .run_spikes import (
    RunAPAnalysisResult,
    RunBurstAnalysisResult,
    RunSFAAnalysisResult,
    SpontaneousFiringResult,
    analyze_run_aps,
    analyze_run_bursts,
    analyze_run_sfa,
    detect_spontaneous_firing,
)
from .sfa import SFACurve, compute_sfa
from .tau_v import (
    DoubleExponentialFit,
    ExponentialFit,
    TauVAnalysisResult,
    TauVPoint,
    analyze_tau_v,
    compute_tau_v_point,
    double_exp_decay,
    single_exp_decay,
    single_exp_rise,
)

__all__ = [
    "analyze_aps",
    "analyze_aps_from_result",
    "analyze_bursts",
    "analyze_bursts_from_result",
    "analyze_calcium_transients",
    "analyze_calcium_transients_from_result",
    "analyze_gv",
    "analyze_run_fi",
    "analyze_run_hyperpolarization",
    "analyze_impedance",
    "analyze_inactivation",
    "analyze_iv",
    "analyze_passive_properties",
    "analyze_run_aps",
    "analyze_run_bursts",
    "analyze_run_sfa",
    "analyze_tau_v",
    "boltzmann",
    "compute_dvdt",
    "compute_fi_point",
    "compute_iv_point",
    "compute_sag_point",
    "compute_sfa",
    "compute_tau_v_point",
    "density_to_absolute_c_m",
    "density_to_absolute_r_in",
    "detect_spontaneous_firing",
    "double_exp_decay",
    "estimate_rheobase",
    "gv_sodium_channel",
    "impedance_unavailable_reason",
    "is_subthreshold",
    "longest_subthreshold_run",
    "result_units",
    "run_membrane_test",
    "single_exp_decay",
    "single_exp_rise",
    "to_jsonable",
    "APAnalysisResult",
    "BoltzmannFit",
    "BurstAnalysisResult",
    "BurstMetrics",
    "CalciumTransient",
    "CalciumTransientAnalysisResult",
    "DoubleExponentialFit",
    "ExponentialFit",
    "FIAnalysisResult",
    "FIPoint",
    "HyperpolarizationAnalysisResult",
    "ImpedanceProfile",
    "InactivationAnalysisResult",
    "InactivationPoint",
    "SagPoint",
    "GVAnalysisResult",
    "GVPoint",
    "IVAnalysisResult",
    "IVPoint",
    "MEMBRANE_TEST_CURRENT",
    "MEMBRANE_TEST_POST_MS",
    "MEMBRANE_TEST_PRE_MS",
    "MEMBRANE_TEST_STEP_MS",
    "PassiveProperties",
    "PassivePropertiesAnalysisResult",
    "RheobaseEstimate",
    "RunAPAnalysisResult",
    "RunBurstAnalysisResult",
    "RunSFAAnalysisResult",
    "SFACurve",
    "SpikeMetrics",
    "SpontaneousFiringResult",
    "TauVAnalysisResult",
    "TauVPoint",
]
