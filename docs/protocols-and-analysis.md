# Protocols & analysis

This page covers the second and fourth steps of the workflow: building stimulus
**protocols** and running **analysis** on the recorded results.

## Clamp modes

A simulation runs in one of two modes, identified by the constants
`neuroclamp.CURRENT_CLAMP` (`"Current Clamp"`) and `neuroclamp.VOLTAGE_CLAMP`
(`"Voltage Clamp"`):

- **Current clamp** injects a current waveform and records the resulting
  membrane voltage (and the underlying channel currents and gating variables).
- **Voltage clamp** holds the membrane at a commanded voltage waveform and
  records the ionic currents required to clamp it.

## Current-clamp protocols

The available current-clamp protocol types are listed in
`neuroclamp.CURRENT_PROTOCOLS`:

| Type | Builder | Description |
| --- | --- | --- |
| Step | `step_current` | A constant current step between two times. |
| Ramp | `ramp_current` | A linearly increasing (or decreasing) current. |
| Pulse Train | `pulse_train` | A repeating train of brief current pulses. |
| Sinusoidal | `sinusoidal_current` | A sine wave on a DC offset. |
| Chirp | `chirp_current` | A swept-frequency sine (ZAP) for impedance probing. |
| Noise | `noise_current` | Gaussian white-noise current. |

The low-level builders (`step_current`, `ramp_current`, ...) return a single
**1-D** stimulus array ready to pass straight to `simulate_current_clamp`. The
higher-level `build_current_protocol(protocol_type, sampling_frequency, ...)`
dispatches to them by name with a uniform keyword interface.

## Voltage-clamp protocols

The available voltage-clamp protocol types are listed in
`neuroclamp.VOLTAGE_PROTOCOLS`:

| Type | Builder | Description |
| --- | --- | --- |
| Step | `step_voltage` | A holding potential stepped to a test potential. |
| Ramp | `ramp_voltage` | A linear voltage ramp (for I-V curves). |
| Pulse Train | `pulse_train_voltage` | A repeating train of voltage pulses. |
| Inactivation | (two-pulse protocol) | A conditioning prepulse then a fixed test pulse, for steady-state inactivation (h-infinity). |

The dispatcher is `build_voltage_protocol(protocol_type, ...)`. The
steady-state-inactivation protocol type is named by
`neuroclamp.INACTIVATION_PROTOCOL` (`"Inactivation"`).

## Protocol presets

For ready-made experiments, `build_protocol_from_preset` composes a named
protocol preset with a neuron's per-cell adjustments:

```python
import neuroclamp

# (protocol preset name, neuron preset name)
protocol = neuroclamp.build_protocol_from_preset(
    "F-I Curve", "Cortical Pyramidal Neuron"
)
```

The protocol-preset names are in `neuroclamp.PROTOCOL_PRESET_NAMES`: **Action
Potential**, **Subthreshold Response**, **Repetitive Firing**, **F-I Curve**,
**Hyperpolarization Steps**, **I-V Curve**, **Na+ Channel Activation**,
**Steady-State Inactivation**, and **Frequency Response**. These are the presets
exposed in the UI's protocol picker.

Unlike the single-sweep builders, `build_protocol_from_preset` returns a **2-D**
array shaped (sweeps, samples) — multi-sweep protocols such as an F-I or I-V
series produce one row per sweep, driven by the multi-sweep runner.

## Running simulations

The two core runners take a `Neuron` and a stimulus array:

```python
result = neuroclamp.simulate_current_clamp(neuron, current_external=stimulus)
result = neuroclamp.simulate_voltage_clamp(neuron, voltage_protocol=command)
```

Both return a `SimulationResult` — a NumPy structured array whose fields include
`time`, `voltage`, the total membrane current `Itotal`, one current field per
channel, and the gating variables. Related entry points:

- `simulate_current_clamp_from_state` / `simulate_voltage_clamp_from_state` —
  resume a simulation from a saved gating state (used for continuous mode).
- `simulate_current_clamp_batch` / `simulate_voltage_clamp_batch` — run a
  protocol family (a 2-D array, or a list of arrays that may differ in
  length), one sweep per protocol, in parallel.
- `simulate_batch` — run any simulation function over many protocols on a
  process pool.

A script that runs a process pool (`simulate_batch`, or a batch function on the
Python backend) must start it under an `if __name__ == "__main__":` guard on
macOS and Windows, and on Linux from Python 3.14. There each worker process
imports the script, which fails without the guard. The batch functions on the
Rust backend use threads and need no guard.

```python
if __name__ == "__main__":
    results = list(neuroclamp.simulate_batch(neuron, protocols))
```

### Compiled simulation

Every runner above simulates with an integrator compiled in Rust by default.
A single run is typically 30 to 90 times faster than with the Python
integrator, and a batch family typically 35 to 80 times faster than the Python
process pool. The `backend` argument chooses:

- `"auto"` (default): Rust when the neuron can be compiled, Python otherwise.
- `"rust"`: always Rust; raises if the neuron cannot be compiled.
- `"python"`: always the Python integrator.

```python
result = neuroclamp.simulate_current_clamp(neuron, stimulus)  # Rust if possible
result = neuroclamp.simulate_voltage_clamp(neuron, command, backend="python")
print(neuroclamp.resolve_backend(neuron))  # "rust" or "python"
```

With the batch functions, the Rust backend runs the whole family in one call,
its sweeps in parallel on a thread pool instead of in separate processes.
`max_workers` caps the number of threads, as it caps the number of processes
for the pool. The results are yielded once every sweep has finished, rather
than one by one as with the process pool. `simulate_batch` runs on the process
pool only, since it takes an arbitrary `simulate_fn`.

Both backends give results with the same fields that agree to within
rounding. The Rust backend needs every gate's rates to be built from the rate
expressions in `neuroclamp.rates`, as all built-in channels are. A gate that
wraps a plain Python function in `VoltageOnlyFn` or `CalciumDependentFn` runs
on Python under `"auto"`, and raises a `TypeError` naming the channel and gate
with `backend="rust"`.

## Analysis

The `neuroclamp.analysis` subpackage turns a recorded trace into physiological
metrics. Each family has a high-level entry point and a typed result object.

- **Action potentials** — `analyze_aps(time, voltage)` returns an
  `APAnalysisResult` (`spike_count`, `firing_rate`, per-spike `SpikeMetrics`,
  inter-spike intervals, mean peak/threshold/half-width/AHP).
- **F-I curves** — `analyze_fi` builds a firing-rate-vs-current curve;
  `estimate_rheobase` finds the firing threshold; `compute_fi_point` scores one
  sweep.
- **I-V curves** — `analyze_iv` / `compute_iv_point` build a current-vs-voltage
  curve from a voltage-clamp series.
- **Activation (G-V) curves** — `compute_gv` builds a conductance-vs-voltage
  curve and `boltzmann` fits it, returning a `BoltzmannFit`.
- **Steady-state inactivation** — `compute_inactivation` builds the h-infinity
  curve from the two-pulse inactivation protocol.
- **Bursting** — `analyze_bursts` detects bursts and reports `BurstMetrics`
  (intra-burst rate, spikes per burst, burst duration).
- **Calcium transients** — `analyze_calcium_transients` detects calcium
  transients and fits their decay (for presets with calcium dynamics). Each
  transient is measured from the trough just before it, found after the
  previous transient's peak, so transients in a spike train are measured one
  by one rather than from the baseline before the train. The decay τ comes
  from a single-exponential fit with a free asymptote, up to the trough
  before the next transient. It is reported only when that decay lasts at
  least one time constant, follows a single exponential, and pins τ down;
  otherwise it is `None`. This withholds τ for transients followed closely
  by another, and for decays cut short by the end of the trace, where τ
  cannot be separated from the level the decay heads toward. Presets with
  calcium dynamics therefore end their voltage-clamp protocols, and the
  current-clamp protocols where a longer trace adds no spikes, two `tau_ca`
  after the stimulus. The measured τ equals the Ca²⁺ removal time constant
  (`tau_ca`) only while Ca²⁺ influx is steady or stopped; a shorter τ
  reflects changing influx, such as Ca²⁺ channels inactivating, not
  removal. A τ longer than `max_decay_window_ms` (500 ms by default) is not
  reported.
- **Sag and rebound** — `analyze_hyperpolarization` / `compute_sag_point`
  quantify Ih-driven sag and post-inhibitory rebound.
- **Impedance** — `analyze_impedance` computes an impedance profile from a chirp
  (ZAP) protocol; `impedance_unavailable_reason` explains when it cannot.
- **Spike-frequency adaptation** — `analyze_sfa` / `compute_sfa` quantify ISI
  growth across a sustained train.
- **Kinetics versus voltage (tau-V)** — `analyze_tau_v` / `compute_tau_v_point`
  fit activation and inactivation time constants from the current at each
  voltage-clamp step, using a single exponential for activation and a single
  or double exponential for inactivation.
- **Passive properties** — `analyze_passive_properties` and `run_membrane_test`
  measure input resistance, capacitance, and membrane time constant, returning
  `PassiveProperties`.

A minimal current-clamp-then-analyze example is in the
[overview](index.md#a-first-simulation-in-code). For full signatures and the
result-object fields, see the **API reference** section of this site.
