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
`neuroclamp.constants.CURRENT_PROTOCOLS`:

| Type | Record | Description |
| --- | --- | --- |
| Step | `CurrentStepProtocol` | A constant current step, one sweep per amplitude, added to a holding current (0 by default). |
| Ramp | `CurrentRampProtocol` | A linearly increasing (or decreasing) current. |
| Pulse Train | `CurrentPulseTrainProtocol` | A repeating train of brief current pulses. |
| Sinusoidal | `SinusoidalProtocol` | A sine wave on a DC offset. |
| Chirp | `ChirpProtocol` | A swept-frequency sine (ZAP) for impedance probing. |
| Noise | `NoiseProtocol` | Gaussian white-noise current. |

`build_current_protocol(protocol_type, ...)` picks the record by name with a
uniform keyword interface; the record class can also be constructed directly
(see [Protocol records](#protocol-records)). Either way, `protocol.stimulus`
has one row per sweep, and a single row, `protocol.stimulus[0]`, is a 1-D
stimulus ready to pass to `simulate_current_clamp`:

```python
protocol = neuroclamp.build_current_protocol(
    "Step", min_stimulus=15.0, max_stimulus=15.0
)
result = neuroclamp.simulate_current_clamp(neuron, protocol.stimulus[0])
```

## Voltage-clamp protocols

The available voltage-clamp protocol types are listed in
`neuroclamp.constants.VOLTAGE_PROTOCOLS`:

| Type | Record | Description |
| --- | --- | --- |
| Step | `VoltageStepProtocol` | A holding potential stepped to a test potential. |
| Ramp | `VoltageRampProtocol` | A linear voltage ramp (for I-V curves). |
| Pulse Train | `VoltagePulseTrainProtocol` | A repeating train of voltage pulses. |
| Inactivation | `InactivationProtocol` | A conditioning prepulse then a fixed test pulse, for steady-state inactivation (h-infinity). |

The dispatcher is `build_voltage_protocol(protocol_type, ...)`, which also
returns a protocol record.

Each protocol type also has a constant in `neuroclamp.constants`, such as
`STEP_PROTOCOL` (`"Step"`) and `INACTIVATION_PROTOCOL` (`"Inactivation"`), which
can be used in place of the string.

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

`build_protocol_from_preset` returns a `ClampProtocol` too. Its `stimulus` is a
**2-D** array shaped (sweeps, samples): multi-sweep protocols such as an F-I or
I-V series produce one row per sweep, driven by the multi-sweep runner.

## Running simulations

The two core runners take a `Neuron` and a stimulus array:

```python
result = neuroclamp.simulate_current_clamp(neuron, current_external=stimulus)
result = neuroclamp.simulate_voltage_clamp(neuron, voltage_protocol=command)
```

Both return a `SimulationResult` — a NumPy structured array whose fields include
`time`, `voltage`, the total membrane current `Itotal`, one current field per
channel, and the gating variables.

Each clamp mode has this one entry point. The shape of the stimulus sets the
shape of the result:

- A 1-D array `(n_steps,)` is one sweep.
- A 2-D array `(n_sweeps, n_steps)`, such as the `stimulus` of a protocol
  family from `build_protocol_from_preset`, is one independent sweep per row, run in
  parallel. `result["voltage"]` has the same 2-D shape, and `result[i]` is sweep
  `i`, ready for the analysis functions.

```python
family = neuroclamp.simulate_voltage_clamp(neuron, protocols)
peak_currents = family["Itotal"].min(axis=1)
first_sweep = family[0]
```

Sweeps in one array share a length; simulate sweeps of different lengths with
one call each. `max_threads` caps the number of threads, and `None` uses one per
core. The sweeps run on threads, so a script needs no
`if __name__ == "__main__":` guard.

To start from a saved state rather than the clamp mode's usual one, pass
`initial_state`, a `ClampState` holding the voltage, the gating variables, and
the intracellular Ca²⁺. `final_state` reads it from the end of a sweep, which is
how the app's continuous mode carries a neuron from one run to the next:

```python
first = neuroclamp.simulate_current_clamp(neuron, stimulus)
state = neuroclamp.final_state(first, neuron)
second = neuroclamp.simulate_current_clamp(neuron, stimulus, initial_state=state)
```

Both functions integrate with the compiled simulation core, `neuroclamp._core`,
which every published wheel includes. `import neuroclamp` raises an
`ImportError` if the core is missing, as in a source checkout that has not been
built; installing from source needs a Rust toolchain.

Every gate's rates must be built from the expression forms in
`neuroclamp.rates`, as all built-in channels do. A custom `Rate` subclass
evaluates in Python, for example in steady-state curves, but the simulation
functions raise a `TypeError` naming the channel and gate. They raise a
`ValueError` for a neuron whose channels share a gate name or that has a
non-finite parameter.

## Holding current

A current-clamp Step protocol can inject a steady `holding_current` throughout
the sweep, with each step added to it. Use it to silence a neuron that fires on
its own, so that its response to the step starts from a steady voltage. Pass the
same current to `starting_state`, so that the run starts at the resting state
under that current instead of drifting to it:

```python
protocol = neuroclamp.build_current_protocol(
    "Step",
    holding_current=-2.0,
    min_stimulus=-10.0,
    max_stimulus=-2.0,
    stimulus_step=2.0,
    pre_stimulus_duration=50.0,
    stimulus_duration=300.0,
)
state = neuroclamp.starting_state(neuron, protocol.holding_current)
family = neuroclamp.simulate_current_clamp(
    neuron, protocol.stimulus, initial_state=state
)
```

Without that starting state the voltage drifts toward the held one during the
sweep, and a baseline measured from it, and so a sag ratio, is wrong. The STN,
Purkinje and TRN presets' Hyperpolarization Steps protocols have a hold, so
start those neurons this way too.

If the neuron has no stable resting state at that current, for example because it
still fires, the run starts from the preset's voltage. It also starts there when
a positive current would make the neuron fire on its way to a stable voltage,
such as a depolarization block. `min_stimulus`, `max_stimulus`,
`step_levels` and the currents in the analysis results are the steps themselves,
not the total current, so a rheobase measured with a hold is the current to add
to it.

## Protocol records

`build_current_protocol`, `build_voltage_protocol` and
`build_protocol_from_preset` return a protocol record: one frozen class per
protocol type, such as `CurrentStepProtocol` or `InactivationProtocol`, all
subclasses of `ClampProtocol`. Its fields are the parameters that type uses,
and it builds its stimulus from them, as `protocol.stimulus`. It also gives the
protocol's `clamp_mode`, `protocol_type`, `stimulus_window_ms` and the level of
each sweep, `step_levels`:

```python
protocol = neuroclamp.build_current_protocol(
    "Step", min_stimulus=0.0, max_stimulus=20.0, stimulus_step=5.0
)
family = neuroclamp.simulate_current_clamp(neuron, protocol.stimulus)
start, end = protocol.stimulus_window_ms
for level, sweep in zip(protocol.step_levels, family):
    ...
```

The windows are `(start, end)` times in ms from the start of the sweep, both
ends included. Durations are rounded to the nearest sample at the protocol's
sampling frequency, and the window times are the times of the first and last
samples at the stimulus level, so they are among the protocol's sample times:

| Protocol type | `stimulus_window_ms` | `step_levels` |
|---|---|---|
| Step | the step | the step amplitude of each sweep; in current clamp, relative to the holding current |
| Ramp | the ramp | `None` |
| Pulse Train | from the first pulse to the end of the sweep, where the pulses run | `None` |
| Sinusoidal, Chirp, Noise | the stimulus, or from its start to the end of the sweep when `stimulus_duration` is 0 | `None` |
| Inactivation | the test pulse | the conditioning prepulse voltage of each sweep |

An `InactivationProtocol` also has `prepulse_window_ms` and `test_window_ms`.
A Noise protocol built without a `seed` records the one it drew as
`protocol.seed`, which rebuilds the same noise. `protocol.time_ms` is the time
of each sample, spaced at exactly the sampling interval; at the default 40 kHz
it is identical to the `time` field of the simulation result.

## Runs

A `ClampRun` keeps a protocol together with the neuron it ran on, its results
and the `ClampState` the simulation started from, so that one object carries
everything needed to analyze a run. Run the protocol's stimulus with
`simulate_current_clamp` or `simulate_voltage_clamp` and pass the result:

```python
protocol = neuroclamp.build_current_protocol(
    "Step", min_stimulus=0.0, max_stimulus=20.0, stimulus_step=5.0
)
results = neuroclamp.simulate_current_clamp(neuron, protocol.stimulus)
run = neuroclamp.ClampRun(neuron=neuron, protocol=protocol, results=results)
```

`initial_state` is optional; pass the state given to the runner, if any.
`run.results` is a read-only copy with one row per sweep, so `run.results[i]`
lines up with `protocol.step_levels[i]`; a single-sweep result from a 1-D
stimulus is stored as one row. The record raises `ValueError` if the results
do not have one sweep per protocol sweep, one sample per stimulus sample, or
the protocol's time axis; the time-axis check rejects a protocol built at a
sampling frequency other than the simulator's 40 kHz, the builders' default.
It does not check the clamp mode or the neuron the results came from. The
spike analyses of a current-clamp run are described under
[Analyzing a run](#analyzing-a-run).

## Analysis

The `neuroclamp.analysis` subpackage turns a recorded trace into physiological
metrics. Each family has a high-level entry point and a typed result object.
The result objects are frozen dataclasses: assigning to a field raises, and
`dataclasses.replace(result, ...)` builds a changed copy.

- **Action potentials** — `analyze_aps(time, voltage)` returns an
  `APAnalysisResult` (`spike_count`, `firing_rate`, per-spike `SpikeMetrics`,
  inter-spike intervals, mean peak/threshold/half-width/AHP). Two peaks count
  as separate spikes when the voltage falls below `min_spike_height` (−20 mV by
  default) between them, at any sampling rate that resolves the spikes. A
  spike's threshold is where its regenerative upstroke starts: the last point
  before the steepest part where dV/dt climbs past `dvdt_threshold` and past the
  rate at which the injected current alone charges the membrane.
  `upstroke_start_time` is the first time dV/dt reaches `dvdt_threshold`, which
  is earlier when the edge of a current step comes first. Low-pass filter a
  noisy recording before measuring thresholds: noise of 0.05 mV (SD) at 40 kHz
  typically moves them by less than 1 mV, but 0.1 mV can move single ones by
  more than 5 mV. Extremely strong currents, and currents that
  switch off around the upstroke, can also shift the threshold; see `analyze_aps`
  in the API reference.
- **F-I curves** — `analyze_fi` builds a firing-rate-vs-current curve from a run
  (see [Analyzing a run](#analyzing-a-run)); `estimate_rheobase` brackets the
  firing threshold; `estimate_fi_slope` fits the slope (gain);
  `compute_fi_point` scores one sweep from its `APAnalysisResult`, for example
  `compute_fi_point(analyze_aps(time, voltage), level, start, end)`.
- **I-V curves** — `analyze_iv(run)` builds a current-vs-voltage curve from a
  voltage-clamp Step `ClampRun`, measuring each sweep's total current in the
  protocol's stimulus window at the sweep's step level; `compute_iv_point`
  scores one sweep.
- **Activation (G-V) curves** — `analyze_gv(run)` builds a
  conductance-vs-voltage curve from a voltage-clamp Step run and fits it with
  `boltzmann`, returning a `GVAnalysisResult` whose `boltzmann` is a
  `BoltzmannFit`. Unless you pass
  `reversal_potential`, it uses E_Na of the channel `gv_sodium_channel(neuron)`
  chooses: the gated, Nernst Na⁺ channel with the largest nonzero `g_max`. The
  ungated Na⁺ leak, Goldman channels such as Ih, and blocked channels
  (`g_max == 0`) are not candidates; with none left, `analyze_gv` raises
  `ValueError` unless you pass `reversal_potential`. Every Nernst Na⁺ channel
  of a neuron shares E_Na, so the choice decides whether a sodium G-V exists,
  not its values. The result's `channel` names the channel used. The curve
  describes a Na⁺ conductance when the inward current is mostly Na⁺, as in the
  Na+ Channel Activation preset, whose channel blocks must be applied to the
  run's neuron.
- **Steady-state inactivation** — `analyze_inactivation(run)` builds the
  h-infinity curve from a two-pulse Inactivation run: the peak inward current
  in the test pulse against each sweep's conditioning prepulse voltage.
- **Bursting** — `analyze_bursts` detects bursts and reports `BurstMetrics`
  (intra-burst rate, spikes per burst, burst duration). It takes the recording
  window `recording_window_ms=(start, end)`, whose length is the duty-cycle
  denominator, and optionally the stimulus window `stimulus_window_ms=(start,
  end)`; `analyze_run_bursts` passes the protocol's. When the inter-spike
  intervals have no bimodal split, a group of fast spikes is a burst only when
  quiet sets it apart on both sides: the silence before its first spike and
  after its last must each be at least 3.5 times its mean inter-spike
  interval. At a recording edge the distance to the edge stands in for the
  silence, and the end of the recording needs at least 30 ms, since a
  recording can end mid-train. The end of the stimulus is an edge too: a group
  that ends inside the stimulus window must end at least 3.5 mean intervals
  (and 30 ms) before the stimulus does, so a train that stops when a step ends
  is stimulus-driven, not a burst. The stimulus start is not an edge, since
  low-threshold bursts begin just after a step starts. Steady tonic firing
  therefore has no bursts. One limit remains: a step-driven train that stops
  well before the step ends, such as one that enters depolarization block, can
  still be reported when it is short. A threshold you supply or one found in a
  bimodal split skips these checks.
  `min_spikes_per_burst` must be at least 2, since a burst is defined by the
  intervals between its spikes.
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
- **Sag and rebound** — `analyze_hyperpolarization` (for a run) and
  `compute_sag_point(time, voltage, ap_result, ...)` (for one sweep) quantify
  voltage sag and post-inhibitory rebound. Sag is reported in mV
  (`sag_amplitude`) and as `sag_ratio`, the fraction of the peak deflection
  that relaxes back by the end of the step:
  `(steady_state_voltage - peak_voltage) / (baseline_voltage - peak_voltage)`.
  A ratio of 0 means no sag, and a larger ratio means more. This is the
  convention of the Allen Institute's `ipfx` and of eFEL's `sag_ratio1`. Other
  sources, such as NeuroElectro and eFEL's `sag_ratio2`, call the steady-state
  over peak deflection the sag ratio; that is `1 - sag_ratio`. When reading a
  sag ratio:
    - The baseline is the mean voltage over the last 10 ms before the step.
    - It is `None` when the neuron spikes within `min_quiet_ms` (50 ms by
      default) before the step, since the voltage may still be recovering from
      the spike. It is also `None` when the neuron spikes during the step, when
      there are no samples before the step, or when the step does not
      hyperpolarize the neuron. To measure a neuron that fires on its own,
      silence it with a [holding current](#holding-current), as the Purkinje,
      STN and TRN presets' Hyperpolarization Steps protocols do.
    - Spikes during the step leave no ratio, and they also distort
      `sag_amplitude`.
    - It varies with the size of the step, so compare it at matched steps and
      do not average it across steps.
    - It varies with the duration of the step, so compare only steps that last
      equally long. The steady-state voltage is the mean of the last 15% of the
      step. While Ih is still activating, the ratio is lower than it would be
      after a longer step. While the voltage is still falling, a passive
      response has a small positive ratio: at most 0.075, and below 0.004 once
      the step lasts five membrane time constants.
    - Sag is not specific to Ih. K⁺ currents that close on hyperpolarization
      also produce it while the voltage stays above E_K, for example in the
      squid giant axon preset, which has no Ih.
- **Impedance** — `analyze_impedance(run)` computes the membrane impedance
  profile of a current-clamp Chirp (ZAP) `ClampRun`, reading the chirp's
  window, its swept band and the neuron's membrane area from the run. When the
  response has spikes, it uses the longest spike-free segment and gives its
  duration as `analyzed_window`. It raises `ValueError`, saying why, when
  the run is not a Chirp run, the chirp's end frequency is not above its
  start, the chirp lasts less than 50 ms, a trace has NaN or infinite values,
  the cell fires throughout the chirp (no spike-free segment of at least
  50 ms), the chirp injects no varying current in its band, or too few FFT
  bins in the band carry chirp power.
- **Spike-frequency adaptation** — `analyze_run_sfa` / `compute_sfa` quantify ISI
  growth across a sustained train.
- **Kinetics versus voltage (tau-V)** — `analyze_tau_v(run)` and
  `compute_tau_v_point` fit activation and inactivation time constants from
  the current at each step of a voltage-clamp Step run, using a single
  exponential for activation and a single or double exponential for
  inactivation.
- **Passive properties** — `run_membrane_test(neuron)` measures the input
  resistance, time constant and capacitance of the neuron's passive membrane,
  and returns them as `PassiveProperties`. As a recording would with channel
  blockers, it removes the voltage-gated channels, applies a small
  hyperpolarizing step from the leak reversal potential and fits one
  exponential to the response. It takes a neuron rather than a run, so it works
  for a cell that fires spontaneously. The web app and the agent's
  `membrane_test` tool report the same measurement. It raises `ValueError` when
  the neuron has no leak conductance, or one too weak to measure, when the
  time constant is shorter than the simulation's 0.025 ms sample interval, and
  when the leak potential is at the simulator's voltage limits (±150 mV). For
  the full model's response to a step, voltage-gated channels included, use
  `analyze_hyperpolarization(run)`.

### Analyzing a run

These functions analyze a current-clamp `ClampRun`. They use the run's own time
axis and protocol timing, so no windows, durations or step levels are passed:

```python
aps = neuroclamp.analyze_run_aps(run)  # every sweep
sfa = neuroclamp.analyze_run_sfa(run)  # the most-spiking sweep
bursts = neuroclamp.analyze_run_bursts(run, 2)  # sweep 2
spont = neuroclamp.detect_spontaneous_firing(run)
fi = neuroclamp.analyze_fi(run, ap_results=aps)  # reuses the spikes
rheobase = neuroclamp.estimate_rheobase(fi)
gain = neuroclamp.estimate_fi_slope(fi, area_cm2=run.neuron.area_cm2)
sag = neuroclamp.analyze_hyperpolarization(hyperpolarizing_run)
```

- `analyze_run_aps(run, sweeps=None)` detects spikes in each chosen sweep
  (every sweep by default, in the order given) and returns a
  `RunAPAnalysisResult` with the per-sweep `APAnalysisResult` list and the
  spike count and mean threshold, peak, rise time, half-width and AHP depth over
  all the chosen spikes. The AHP mean uses only spikes that have a measurable
  trough. `mean_isi` and `firing_rate` are set only when exactly one sweep is
  chosen, because the sweeps of a family are driven at different currents and
  intervals pooled across them would mix different firing rates.
- `analyze_run_sfa(run, sweep=None)` and `analyze_run_bursts(run, sweep=None)`
  analyze one sweep. By default it is the sweep with the most spikes; a tie goes
  to the later sweep, and when no sweep fires it is the last sweep. The result
  names the `sweep_index` used. `RunSFAAnalysisResult.curve` is `None` for a
  sweep with fewer than two spikes, and a sweep with fewer than two spikes has
  no bursts.
- `detect_spontaneous_firing(run, sweeps=None)` counts the spikes whose
  upstroke starts before the stimulus window (a spike exactly at
  the start does not count) and returns a `SpontaneousFiringResult`. Only firing
  inside the pre-stimulus period can be seen, so a slow pacemaker needs a
  pre-stimulus period longer than its interspike interval; the substantia nigra
  dopaminergic preset, for example, paces too slowly to fire within the short
  pre-stimulus periods of the protocol presets. Spikes are counted from the first
  sample, so start the run at rest (`starting_state`); a run that starts away from
  rest can fire at onset and be counted as spontaneous. It raises `ValueError` when the
  pre-stimulus period is empty or when a checked sweep injects current before the
  stimulus, such as a ramp that starts at a nonzero current.

- `analyze_fi(run, *, ap_results=None)` scores every sweep of a family of
  current steps and returns an `FIAnalysisResult`, one `FIPoint` per step sorted
  by current. Each point counts the spikes whose upstroke starts in the
  stimulus window, and, as `pre_stimulus_spike_count`, those before it. The
  firing rates come from the intervals between spikes. When firing stops before
  the step ends, as in an onset burst or depolarization block, they describe only
  the spikes before it stopped, and `fires_throughout` is `False`.
- `estimate_rheobase(fi)` returns a `RheobaseEstimate`: the weakest step that
  fires (`lowest_firing_step`), the strongest silent step below it
  (`highest_silent_step`), and `fires_spontaneously`, which is set when a sweep
  fires before its stimulus or a step of zero or negative current fires. The
  rheobase lies between the two steps; `rheobase` is the firing step, or `None`
  when no step fires or the neuron fires spontaneously, since such a neuron
  fires with no injected current. When no step fires, `highest_silent_step` is
  the strongest step tested; when the weakest step already fires, it is `None`.
- `estimate_fi_slope(fi, *, area_cm2=None)` fits a line to the mean firing rate
  against the step current and returns an `FISlope`: the `slope` in
  Hz/(µA/cm²), the `intercept`, the fitted range (`lowest_step` to
  `highest_step`), `n_points` and `r_squared`. The fit covers the steps that fire
  throughout, up to the one with the highest rate. Silent steps, single spikes,
  steps where firing stops early and steps above the peak are left out, so the
  fit can start above the rheobase. It returns `None` when fewer than two
  different currents are left. A neuron that fires spontaneously has a slope
  although it has no rheobase.

  F-I curves usually flatten at strong currents, and neurons adapt during a step,
  so the slope depends on the range and duration of the steps. Compare slopes
  measured with similar steps. With the membrane area, `slope_hz_per_na` gives the
  gain for absolute current. Most presets' areas are close to that of the soma
  alone, so it can be larger than in a recording from a whole cell with
  dendrites, whose membrane area is larger.
- `analyze_hyperpolarization(run, *, ap_results=None, rebound_window_ms=50.0)`
  measures sag and rebound in each negative step of a family of current steps
  (sweeps at zero or positive current are left out) and returns a
  `HyperpolarizationAnalysisResult`, most negative step first. Its
  `sag_ratios` and `sag_amplitudes` list the sag at each step. Its
  `fires_spontaneously` property is set when a sweep fires before its step,
  since rebound counts then include the neuron's own spikes.

`analyze_fi` and `analyze_hyperpolarization` raise `ValueError` for a run
that is not a Step protocol, has fewer than two sweeps or a step of 0 ms, and
`analyze_hyperpolarization` also for a run with no negative step. Both
detect spikes in every sweep unless given `ap_results`, the run's
`analyze_run_aps(run)` over every sweep in order; pass
`analyze_run_aps(run, dvdt_threshold=...)` to use other detection thresholds.

All these functions raise `ValueError` for a voltage-clamp run. The sweep-based
ones raise `ValueError` for a sweep index that is outside the run, repeated or
empty; a sweep index that is not an integer raises `TypeError`, as does a bare
index passed as `sweeps` (pass `[2]` for one sweep).

#### Voltage-clamp runs

`analyze_iv`, `analyze_gv`, `analyze_inactivation` and `analyze_tau_v` take the
windows and step levels from the run, so no durations are passed. They raise
`ValueError` for a run of another protocol type (an Inactivation run passed to
the Step analyses included, since its swept voltage is the prepulse), for fewer
than two sweeps, and for a stimulus shorter than 1 ms, too short to reach a
steady state. A `ClampRun` does not record the clamp mode its results came
from, so pass a run simulated with `simulate_voltage_clamp`:

```python
neuron = neuroclamp.NEURON_PRESETS["Squid Giant Axon (Classic HH)"]()
protocol = neuroclamp.build_protocol_from_preset(
    "I-V Curve", "Squid Giant Axon (Classic HH)"
)
results = neuroclamp.simulate_voltage_clamp(neuron, protocol.stimulus)
run = neuroclamp.ClampRun(neuron=neuron, protocol=protocol, results=results)
iv = neuroclamp.analyze_iv(run)
gv = neuroclamp.analyze_gv(run)
```

A minimal current-clamp-then-analyze example is in the
[overview](index.md#a-first-simulation-in-code). For full signatures and the
result-object fields, see the **API reference** section of this site.

### Units and JSON output

Every numeric field of a result object declares its unit as dataclass field
metadata under the key `"unit"`. An empty unit (`""`) marks a count or a
dimensionless ratio, such as `spike_count` or `duty_cycle`. Flags, labels and
nested result objects declare no unit.

```python
import dataclasses

from neuroclamp.analysis import SpikeMetrics

units = {f.name: f.metadata.get("unit") for f in dataclasses.fields(SpikeMetrics)}
# {"index": "", "threshold_voltage": "mV", "threshold_time": "ms", ...}
```

`to_jsonable(result)` converts any result object to plain dicts, lists,
numbers, strings and `None`, ready for `json.dumps(..., allow_nan=False)`.
Numpy scalars and arrays become Python numbers and lists, and NaN and infinite
values become `None`. Keys are the field names.

`result_units(type(result))` gives the units with the same nesting as the
converted result. Each numeric field maps to its unit symbol, a list of
records maps to its element's units once, and flags and labels are left out.
Send the two side by side, so that a reader looks up each unit rather than
inferring it from a field's name:

```python
import json

from neuroclamp.analysis import analyze_aps, result_units, to_jsonable

result = analyze_aps(time, voltage)
payload = {"values": to_jsonable(result), "units": result_units(type(result))}
print(json.dumps(payload, allow_nan=False, ensure_ascii=False))
# {"values": {"spike_count": 3, "spikes": [{"index": 0, ...}, ...], ...},
#  "units": {"spike_count": "", "spikes": {"index": "", "peak_voltage": "mV", ...},
#            "isis": "ms", ..., "firing_rate": "Hz"}}
```

The unit symbols are `mV`, `ms`, `Hz`, `µA/cm²`, `(µA/cm²)²`, `mS/cm²`,
`kΩ·cm²`, `MΩ`, `µF/cm²`, `pF`, `cm²`, `µM` and `deg` (degrees of phase).
They keep their case and the micro sign, so `ms` (milliseconds) and `mS/cm²`
(millisiemens per square centimeter) stay distinct.
