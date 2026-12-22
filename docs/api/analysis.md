# Analysis

Post-hoc metric extraction from a `SimulationResult`, or from a current-clamp
`ClampRun` for the spike analyses and the impedance profile (a Chirp run),
or a voltage-clamp `ClampRun` for the I-V, G-V, inactivation and τ-V
analyses. The members below are
documented from the `neuroclamp.analysis` subpackage. Each numeric field of a
result object declares its unit as dataclass field metadata. `to_jsonable`
converts any result to JSON-ready values, and `result_units` gives the units
of a result type's fields. The unit constants that declare them, such as `MV`
and `MS`, are in `neuroclamp.analysis.units`.

::: neuroclamp.analysis
