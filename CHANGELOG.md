# Changelog

All notable user-facing changes to neuroclamp are recorded here: new features,
changes in behavior, changes to the `neuroclamp` Python API, and fixes that
change simulation results. Internal refactors, test, CI, and dependency updates
are not listed; see the pull request history for those.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and
the project uses [Semantic Versioning](https://semver.org/spec/v2.0.0.html).
Before 1.0, minor releases may include breaking API changes; these are always
listed under **Changed** or **Removed**.

## [Unreleased]

## [0.4.0] - 2027-01-01

This release compares neuron presets with published recordings, and corrects the
two presets that have them.

- **Presets closer to recorded cells:** the Fast-Spiking Interneuron and Cortical
  Pyramidal Neuron presets now match published recordings in resting potential and
  spike shape, and in time constant or sag.
- **Checking and fitting presets:** `neuroclamp audit` reports how the presets
  compare with the recordings, and two new agent tools check and fit changed
  parameters.
- **A more reliable app:** fixes for blank plots, failed CSV exports and continuous
  mode.
- **Upgrading from 0.3:**
  - Both retuned presets need more current to fire. Adjust scripts that use
    fixed currents with them.
  - Import the protocol-type constants from `neuroclamp.constants`.

  Entries marked **Breaking:** below give the details.

### Added

- **Agent tools:** `check_targets` compares a neuron preset, with or without
  parameter changes, with published recordings of the same cell type, and says
  which properties lie outside the range of the recorded cells. It simulates the
  neuron at the temperature of the recordings instead of the preset's 37 °C. The
  fast-spiking interneuron and cortical pyramidal presets have published values.
- **`neuroclamp audit`** compares every preset with its published recordings and
  prints a pass/fail report. It can also write draft issues for the presets that
  fail.
- **Agent tools:** `fit_parameters` searches for parameter values that bring a
  preset into its published ranges, changing only the parameters the agent
  chooses. It proposes values and does not change the preset.
- `neuroclamp.constants` has a constant for the name of every protocol type:
  `STEP_PROTOCOL`, `RAMP_PROTOCOL`, `PULSE_TRAIN_PROTOCOL`, `SINUSOIDAL_PROTOCOL`
  and `NOISE_PROTOCOL` join `CHIRP_PROTOCOL` and `INACTIVATION_PROTOCOL`.

### Changed

- **Breaking:** `CHIRP_PROTOCOL`, `INACTIVATION_PROTOCOL`, `CURRENT_PROTOCOLS` and
  `VOLTAGE_PROTOCOLS` are no longer exported from `neuroclamp`. Import them from
  `neuroclamp.constants`.
- **Breaking:** the Fast-Spiking Interneuron preset has a realistic membrane time
  constant, resting potential, cell size and spike width, compared with recordings
  by Goldberg et al. (2008). It needs less current per area and more total current
  to fire, so scripts that use fixed currents with this preset give different
  results. Its protocol presets use new amplitudes. The afterhyperpolarization is
  deeper than before, and deeper than in recorded cells.

  | At 37 °C | Before | Now |
  | --- | --- | --- |
  | Time constant | 0.67 ms | 5.7 ms |
  | Resting potential | -65 mV | -73 mV |
  | Input resistance | 220 MΩ | 78 MΩ |
  | Rheobase | 25.6 µA/cm² (77 pA) | 10.2 µA/cm² (714 pA) |
  | Half-width (at 31 °C) | 0.31 ms (0.57 ms) | 0.26 ms (0.45 ms) |
  | `area_cm2` | 3e-6 | 70e-6 |
- **Breaking:** the Cortical Pyramidal Neuron preset has a realistic sag, resting
  potential, rheobase and cell size, compared with recordings by Kroon et al. (2019).
  It has less Ih and INaP, and more leak and IM. It needs more than five times the
  current per area to start firing, and more total current because the cell is
  larger, so scripts that use fixed currents with this preset give different
  results. Its firing rate adapts less, and it keeps firing at 12 µA/cm², the
  strongest step of its F-I Curve protocol, instead of going into depolarization
  block. It no longer fires a rebound spike after the steps of its Hyperpolarization
  Steps protocol. Its Subthreshold Response protocol now uses 0.5 µA/cm² instead of
  0.3, and its Action Potential protocol 3 instead of 2.

  | At 37 °C | Before | Now |
  | --- | --- | --- |
  | Sag, 500 ms step of 7.5 mV (at 31 °C) | 60% (61%) | 24% (24%) |
  | Resting potential (at 31 °C) | -70 mV (-69 mV) | -73 mV (-72 mV) |
  | Time constant | 20 ms | 11.1 ms |
  | Input resistance | 246 MΩ | 41 MΩ |
  | Rheobase | 0.17 µA/cm² (3.3 pA) | 0.93 µA/cm² (158 pA) |
  | `area_cm2` | 20e-6 | 170e-6 |

### Fixed

- Spike thresholds and rise times from `analyze_aps` are correct under very strong
  currents. In the Fast-Spiking Interneuron preset at 105 µA/cm² the threshold is
  -38 mV instead of -62 mV, and the rise time 0.35 ms instead of 0.9 ms. Slight
  recording noise (0.05 mV) no longer moves the typical threshold by several mV.
  In any preset, thresholds of spikes evoked by strong steps, sinusoidal or noise
  currents can change by 10 mV or more. With the protocol presets the change is
  less than 1 mV.
- **App:** the trace plot no longer stays blank when the first run on a page shows
  no analysis chart, such as Subthreshold Response, a voltage-clamp run with a single
  sweep, a run in continuous mode, or any run with the analysis panel collapsed.
- **App:** the arrow keys scroll the page again after a multi-sweep plot is cleared,
  for example by choosing another preset, instead of causing an error.
- **App:** continuous mode draws on slow connections, where the plot could stay
  blank. It now makes each new trace only once the browser has asked for the last
  one.
- **App:** runs and CSV exports no longer fail because of other open pages. A page
  in continuous mode, or several pages running or exporting at once, could leave
  another page's plot blank or its download missing.
- **App:** continuous mode ends when its page is reloaded, and within seconds of its
  page being closed. It used to keep running on the server.
- **App:** a brief loss of connection no longer resets the neuron and protocol to
  the defaults.

## [0.3.0] - 2026-12-24

This release lets AI agents run experiments, and reworks the Python API around
a record of each run.

- **Agent tools:** `neuroclamp mcp`, installed with the `agent` extra, serves
  neuroclamp's presets, simulations and analyses to AI agents such as Claude Code
  over the Model Context Protocol.
- **New in the analyses and the app:** the F-I slope, the sag ratio, and a holding
  current for current-clamp steps.
- **More accurate spike measurements:** very fast firing is counted in full, and
  the threshold under strong currents is measured at the spike's own upstroke, so
  some spike counts, firing rates, thresholds and widths change.
- **Upgrading Python code from 0.2:** most scripts need changes.
  - The protocol builders return a record; its `stimulus` is the array they
    returned before.
  - `simulate_current_clamp()` and `simulate_voltage_clamp()` run single sweeps
    and families of sweeps, and replace the batch and from-state functions.
  - The F-I, sag, impedance, I-V, G-V, inactivation and τ-V analyses take a
    `ClampRun`.
  - The waveform generators, `analyze_passive_properties()`, `analyze_sfa()`, the
    Python integrator and the `backend` argument are removed.

  Entries marked **Breaking:** below give the details.

### Added

- Protocol records: one frozen class per protocol type (`CurrentStepProtocol`,
  `CurrentRampProtocol`, `CurrentPulseTrainProtocol`, `SinusoidalProtocol`,
  `ChirpProtocol`, `NoiseProtocol`, `VoltageStepProtocol`,
  `VoltageRampProtocol`, `VoltagePulseTrainProtocol`, `InactivationProtocol`),
  all subclasses of `ClampProtocol`. Each holds its type's parameters and
  stimulus, the stimulus window (and the prepulse and test windows of an
  Inactivation protocol) and the step level of each sweep. Parameters that
  cannot give a valid stimulus raise `ValueError` when the record is created.
- `ClampRun`: a record of a run that keeps the protocol together with the neuron
  it ran on, its results (one read-only row per protocol sweep) and the
  `ClampState` it started from. Build it from the output of
  `simulate_current_clamp` or `simulate_voltage_clamp`; it raises `ValueError`
  if the results do not match the protocol's sweeps, samples or sampling
  frequency.
- Units of analysis results: every numeric field of a result object in
  `neuroclamp.analysis` declares its unit (for example `"mV"`, `"ms"` or
  `"Hz"`, or `""` for a count or ratio) as dataclass field metadata under the
  key `"unit"`. `result_units()` returns the units of a result type's fields,
  nested like the result, for example
  `{"firing_rate": "Hz", "spikes": {"peak_voltage": "mV", ...}, ...}`. The
  constants that declare the units are in `neuroclamp.analysis.units`.
- `to_jsonable()` converts any analysis result to plain dicts, lists, numbers,
  strings and `None`, ready for `json.dumps(..., allow_nan=False)`. NaN and
  infinite values become `None`. Keys are the field names; send
  `result_units()` beside the values for their units.
- Spike analyses of a current-clamp `ClampRun`, which use the run's own time axis
  and protocol timing and raise `ValueError` for a voltage-clamp run:
  - `analyze_run_aps(run, sweeps=None)` returns a `RunAPAnalysisResult`: the
    per-sweep AP analyses, the spike count and the mean threshold, peak, rise
    time, half-width and AHP depth over all the spikes of the chosen sweeps (the
    AHP mean over spikes with a measurable trough). `mean_isi` and `firing_rate`
    are set only for a single sweep, since intervals pooled across sweeps at
    different currents would mix firing rates.
  - `analyze_run_sfa(run, sweep=None)` and `analyze_run_bursts(run, sweep=None)`
    analyze one sweep, by default the one with the most spikes (the later sweep
    on a tie, the last sweep when none fires), and return a
    `RunSFAAnalysisResult` or `RunBurstAnalysisResult` that names the sweep.
  - `detect_spontaneous_firing(run, sweeps=None)` returns a
    `SpontaneousFiringResult`: the spikes before the stimulus window, which
    can only show a pacemaker whose interval is shorter than the pre-stimulus
    period. It raises `ValueError` when there is no pre-stimulus period or
    current is injected before the stimulus.
- Voltage sag as a ratio, in the library, the agent's `hyperpolarization` tool
  and the web app. `SagPoint.sag_ratio` is the fraction of the peak deflection
  that relaxes back by the end of the step, `(steady_state_voltage -
  peak_voltage) / (baseline_voltage - peak_voltage)`: 0 means no sag. The
  steady-state over peak deflection, also called "sag ratio", is
  `1 - sag_ratio`. The baseline is the mean voltage over the last 10 ms before
  the step. The ratio is `None` when the neuron spikes during the step or within
  `min_quiet_ms` (50 ms by default) before it, there are no samples before the
  step, or the step does not hyperpolarize the neuron. `HyperpolarizationAnalysisResult.sag_ratios` lists
  it for each step.
- `RheobaseEstimate`: the rheobase with the steps that bracket it, the weakest
  firing step and the strongest silent step below it, and whether the neuron
  fires spontaneously.
- `estimate_fi_slope()`: the slope (gain) of an F-I curve, from a line fitted
  to the mean firing rate over the steps that fire throughout, up to the highest
  rate. It returns an `FISlope` with the slope in Hz/(µA/cm²), the intercept,
  the range and number of steps fitted and R², and, given a membrane area, the
  slope in Hz/nA. It returns `None` when fewer than two different currents can
  be fitted.
- In the app, an **F-I slope** in the summary of a multi-sweep current-clamp run,
  and its fitted line on the F-I curve.
- The `neuroclamp_agent` package, installed with the `agent` extra: tool
  functions that list and describe neuron and protocol presets and run current-
  and voltage-clamp simulations, returning compact JSON-ready summaries.
  `to_jsonable()` converts a result to JSON with a top-level `"units"` block,
  nested like the values, that gives the unit of each number (for example
  `"mS/cm²"` or `"mV"`), including each protocol value and parameter override;
  an overridable parameter names its unit in its own entry. Field names carry
  no units, and NaN and infinite values become `null`. A voltage-clamp run
  whose current is not finite returns a `simulation_failed` error.
- Agent analysis tools in `neuroclamp_agent`: `fi_curve` (with the rheobase and slope),
  `hyperpolarization`, `iv_curve`, `gv_curve`, `inactivation` and
  `tau_v` analyze a stored run by its ID and return the library's result with a
  `"units"` block. A run the analysis cannot use gives an `incompatible_run`
  error that lists protocol presets that suit it.
- Agent spike tools in `neuroclamp_agent`: `ap_metrics`, `sfa` and
  `burst_metrics` analyze the spikes of a stored current-clamp run. They return
  counts and means over every spike, and list the first spikes, intervals or
  bursts of each sweep only when `per_sweep` is set. `trace_summary` returns a
  thinned view of one sweep's voltage, currents, gates or stimulus over a time
  window, at most 500 points, with each signal's unit and its lowest and
  highest value over every sample of the window.
- Agent `impedance` tool in `neuroclamp_agent`: measures the membrane
  impedance of a stored chirp run, with the resonance frequency, quality factor
  and largest impedance. The magnitude and phase spectrum, at up to 100
  frequencies, is returned only when `spectrum` is set.
- Agent `membrane_test` tool in `neuroclamp_agent`: runs the membrane test on
  the neuron of any stored run, with its parameter overrides, and returns the
  input resistance, time constant and capacitance of its passive membrane. A
  neuron left with no leak conductance gives an `incompatible_run` error.
- `neuroclamp mcp`, installed with the `agent` extra: a Model Context Protocol
  server over stdio that lets an AI agent such as Claude Code or Claude Desktop
  use every `neuroclamp_agent` tool. Each result is sent as JSON with its units,
  and arguments a tool does not have are rejected. The repository's `.mcp.json`
  sets it up for Claude Code.
- `starting_state()`, `find_starting_point()` and `StartingPoint`: compute the
  resting state that a current-clamp run starts from, as the web app does. Pass
  the state to `simulate_current_clamp()` as `initial_state`. Give them a
  `holding_current` for the resting state under a steady current;
  `find_equilibria()` and `find_resting_equilibrium()` take one too.
- `holding_current` for current-clamp Step protocols, in `CurrentStepProtocol`
  and `build_current_protocol()`: a steady current throughout the sweep, for
  example to silence a pacemaking neuron. Each step is added to it, and the
  currents in the analysis results are relative to it. The agent's
  `run_current_clamp` tool takes it too, and starts the run from the held
  resting state, as does the web app, which has a **Holding current** field for
  these protocols.
- `PROTOCOL_CHANNEL_BLOCKS` and `carries_sodium()`: the channels a protocol
  preset blocks, such as every non-Na⁺ channel for Na+ Channel Activation.
- `gv_sodium_channel()`: the Na⁺ channel whose reversal potential a sodium
  G-V uses. It is the gated, Nernst Na⁺ channel with the largest nonzero
  `g_max` (the first listed on a tie), or `None` when there is none; the Na⁺
  leak, Goldman channels such as Ih and blocked channels are never chosen.
- `PROTOCOL_PRESET_DESCRIPTIONS`: what each protocol preset measures.
- `NEURON_PARAMETER_RANGES`: the bounds and unit of each neuron parameter a
  user may set, as the web app's sliders use them.
- `resolve_protocol_preset()`: the parameters of a protocol preset with a
  neuron's adjustments and your overrides applied.
- `build_current_protocol()` takes a `seed`, which makes a Noise protocol
  reproducible.
- `initial_state=` on `simulate_current_clamp()` and `simulate_voltage_clamp()`
  starts a run from a `ClampState`, and `final_state()` reads that state from
  the end of a sweep.

### Changed

- **Breaking:** `python -m neuroclamp_ui` is now `python -m neuroclamp_cli`. The
  `neuroclamp` command itself is unchanged.
- **Breaking:** `analyze_bursts()` takes `recording_window_ms=(start, end)` in
  place of `total_duration_ms`. The window's length is the duty-cycle
  denominator, and its ends stand in for the missing neighbor when a group of
  spikes touches the start or end of the recording. It raises `ValueError` if
  the end is before the start. Pass `(time[0], time[-1])` for a trace.
  `analyze_bursts()` and `analyze_bursts_from_result()` also accept an optional
  `stimulus_window_ms=(start, end)`, and `analyze_run_bursts()` passes the
  protocol's stimulus window. Both windows must be finite.
- **Breaking:** `analyze_bursts()`, `analyze_bursts_from_result()` and
  `analyze_run_bursts()` raise `ValueError` when `min_spikes_per_burst` is less
  than 2. A burst is defined by the intervals between its spikes, so a single
  spike is never a burst.
- **Breaking:** `run_membrane_test()` returns `PassiveProperties`, never `None`,
  and raises `ValueError` when it cannot measure the membrane: the neuron has no
  leak conductance or one too weak to measure, its time constant is shorter
  than the 0.025 ms sample interval, or its leak potential is at the simulator's
  voltage limits (±150 mV). The web app shows "—" for such a neuron.
- `MEMBRANE_TEST_CURRENT` is -0.005 µA/cm². It was -0.5, which could drive a
  neuron with a weak leak to the simulator's voltage limit.
- **Breaking:** the voltage-clamp analyses take a `ClampRun` and read the step
  levels and the stimulus window from its protocol:
  - `analyze_iv(time, currents, voltage_steps, stim_start_ms, stim_end_ms)` is
    now `analyze_iv(run)`.
  - `compute_gv(iv_result, reversal_potential, driving_force_threshold)` is now
    `analyze_gv(run, reversal_potential=None, driving_force_threshold=5.0)`.
    Without a `reversal_potential` it uses E_Na of the channel
    `gv_sodium_channel()` chooses for the run's neuron, and raises
    `ValueError` when there is none. `GVAnalysisResult.channel` names the
    channel used, or is `None` when you gave the reversal potential.
  - `compute_inactivation(iv_result)` is now `analyze_inactivation(run)`,
    which measures the test pulse of an Inactivation run.
  - `analyze_tau_v(time, currents, voltage_steps, stim_start_ms, stim_end_ms,
    fit_inactivation=True)` is now `analyze_tau_v(run, fit_inactivation=True)`.

  Each raises `ValueError` for a run of another protocol type (`analyze_iv`,
  `analyze_gv` and `analyze_tau_v` need a voltage-clamp Step run, so an
  Inactivation run is rejected), for fewer than two sweeps, and for a stimulus
  shorter than 1 ms.
- The web app no longer shows an I-V curve for a Steady-State Inactivation run,
  where it plotted the test-pulse current against the prepulse voltage as if it
  were a step's, and shows no I-V, G-V or τ-V data for a step shorter than
  1 ms.
- The web app chooses the G-V curve's Na⁺ channel with `gv_sodium_channel()`.
  Every preset still uses its Na channel. A neuron whose gated Na⁺ channels
  are all blocked now shows no G-V curve.
- **Breaking:** the analysis result records in `neuroclamp.analysis` (for
  example `APAnalysisResult`, `SpikeMetrics`, `FIPoint` and
  `PassiveProperties`) are frozen, so assigning to a field raises
  `dataclasses.FrozenInstanceError`. Build a changed copy with
  `dataclasses.replace`.
- **Breaking:** analysis result fields in milliseconds no longer end in `_ms`,
  like the other result fields; `result_units()` gives their unit. Function
  arguments such as `isi_threshold_ms` keep their names.
  - `ExponentialFit.tau_ms` is now `tau`.
  - `DoubleExponentialFit.tau_fast_ms` and `tau_slow_ms` are now `tau_fast` and
    `tau_slow`.
  - `TauVPoint.tau_activation_ms`, `tau_inactivation_ms` and
    `tau_inactivation_slow_ms` are now `tau_activation`, `tau_inactivation` and
    `tau_inactivation_slow`.
  - `BurstAnalysisResult.isi_threshold_ms` is now `isi_threshold`.
  - `ImpedanceProfile.analyzed_window_ms` is now `analyzed_window`.
- **Breaking:** `build_current_protocol()`, `build_voltage_protocol()` and
  `build_protocol_from_preset()` return the protocol record for the protocol
  type instead of an array; the array is its `stimulus`. A Noise protocol built
  without a `seed` records the seed it drew as `seed`.
- **Breaking:** the protocol builders raise `ValueError` for a NaN or infinite
  parameter, a negative pre-stimulus, stimulus or post-stimulus duration, or a
  pulse width that is not positive, instead of building a stimulus from it.
- `build_current_protocol()` and `build_voltage_protocol()` default
  `sampling_frequency` to the simulator's 40 kHz.
- **Breaking:** a neuron whose channels share a gate name, or that has a
  non-finite parameter, raises `ValueError` when simulated.
- **Breaking:** a starting state with a NaN or Inf voltage, Ca²⁺ concentration
  or gating value raises `ValueError` instead of returning NaN traces. Voltage
  clamp does not use the voltage, so it does not check it.
- `simulate_current_clamp()` and `simulate_voltage_clamp()` also
  run a protocol family. A 2-D stimulus of shape `(n_sweeps, n_steps)` returns a
  result of the same shape, its sweeps run in parallel, and `max_threads` caps
  the threads. A stimulus that is not 1-D or 2-D raises `ValueError`.
- Protocol durations that are not a whole number of sampling intervals are
  rounded to the nearest sample. The stimulus is sampled at exactly the
  simulator's interval and changes level at the samples `stimulus_window_ms`
  names, and the windows report those sample times, so they line up with
  `time_ms` and with the result's `time` field, which are now identical. A
  sweep such as 0.3 ms at 40 kHz has all 13 of its samples instead of 12.
  Presets are unchanged: their durations are whole numbers of samples.
- **Breaking:** a sweep shorter than one sampling interval, or a ramp or chirp whose
  start and end round to the same sample, raises `ValueError`.
- **Breaking:** `analyze_fi()` and `analyze_hyperpolarization()` take a
  current-clamp `ClampRun` of current steps instead of arrays, levels and a
  window, which they read from the run's protocol. They can reuse the run's
  spike analysis (`ap_results=analyze_run_aps(run)`), and raise `ValueError`
  for a run that is not a Step protocol, has fewer than two sweeps or has a
  step of 0 ms. `analyze_hyperpolarization()` measures only the negative steps,
  raises `ValueError` when there are none, and its result's
  `fires_spontaneously` says whether a sweep fires before its step, so that
  rebound counts include the neuron's own spikes.
- **Breaking:** `compute_fi_point()` takes the sweep's `APAnalysisResult` in
  place of `time` and `voltage`, and `compute_sag_point()` takes it after
  `voltage`. For a trace, pass `analyze_aps(time, voltage)`.
- **Breaking:** `FIPoint` and `SagPoint` have a `pre_stimulus_spike_count`
  field, the spikes that cross threshold before the stimulus window; in
  `FIPoint` it follows `spike_count`. `SagPoint` also has `baseline_voltage`,
  after `current_step`, and `sag_ratio`, after `sag_amplitude`.
- **Breaking:** `FIPoint` has a required `fires_throughout` field, after the
  firing rates: whether the neuron keeps firing until the end of the step. When
  it is `False`, as for an onset burst or a neuron that goes into depolarization
  block, the firing rates describe only the spikes before firing stopped, and can
  be far above the rate over the whole step.
- **Breaking:** `estimate_rheobase()` returns a `RheobaseEstimate` instead of a
  number. Its `rheobase` is the weakest firing step as before, or `None` when no
  step fires or the neuron fires spontaneously: a sweep fires before its
  stimulus, or a step of zero or negative current fires.
- **Breaking:** `analyze_impedance()` takes a current-clamp Chirp `ClampRun`
  instead of time, voltage and current arrays, a window, a band and an area,
  which it reads from the run's protocol and neuron. Where it returned `None`,
  it raises `ValueError` saying why: the run is not a Chirp run, the chirp's
  end frequency is not above its start, the chirp lasts less than 50 ms, a
  trace has NaN or infinite values, the cell fires throughout the chirp, the chirp injects no varying current in its
  band, or too few FFT bins carry chirp power.
- `compute_sag_point()` raises `ValueError` when the step, or the part of it
  used for the steady-state voltage, holds no samples.
- The STN and Purkinje presets' Hyperpolarization Steps protocols hold the
  neuron at -2 and -3 µA/cm², which stops its spontaneous firing, so that its
  sag can be measured from a steady baseline. The steps are added to the hold.
  When you run them from the library, start from the held resting state: pass
  `starting_state(neuron, protocol.holding_current)` as `initial_state`.
- The thalamic reticular nucleus preset's Hyperpolarization Steps protocol
  holds the neuron at -0.25 µA/cm², for the same reason, and its steps last
  1000 ms instead of 500. Its sag ratio is about 0.25 instead of 0.30 to 0.40
  and no longer depends on the time before the step. The rebound burst is
  slightly smaller and starts later, so fewer of its spikes are counted, and
  none after the weakest step. Start it from the held resting state too.
- The fast-spiking interneuron preset's F-I Curve protocol steps from 0 to
  50 µA/cm² by 5, instead of 0 to 20 by 2.5. The neuron starts firing near
  26 µA/cm², so the earlier range gave no spikes and an empty F-I curve.
- The app's sag and rebound plot shows the sag ratio instead of the sag
  amplitude, which is now shown on hover.
- In the app, the impedance panel says why there is no impedance profile in
  every case, including a chirp of zero amplitude or one too short for its
  band, where it showed a generic message.
- In the app, the rheobase of a neuron that fires spontaneously, such as the
  Purkinje neuron, shows "—" instead of the weakest firing step, for a
  single sweep as for a family of steps.
- Exported CSV metadata of a current-clamp run records the voltage it started
  from as `initial_voltage_mV`. `v_rest` is now the neuron preset's own value.
- **Breaking:** `SpikeMetrics` has a new required field, `upstroke_start_time`:
  the time at which dV/dt first rises to the detection threshold on the way to
  the spike. Code that builds `SpikeMetrics` itself must pass it. The F-I,
  spontaneous-firing and sag analyses use it, instead of `threshold_time`, to
  tell whether a spike began before or during the stimulus. The agent's AP
  metrics include it.

### Removed

- **Breaking:** `analyze_passive_properties()`. Use `run_membrane_test(neuron)`,
  which the web app also reports. The removed function measured the full model's
  response to a step, and its capacitance was wrong for most presets (1.35 to
  194,000 µF/cm² for a true value of 1.0), because voltage-gated channels shape
  that response.
- **Breaking:** `PassiveProperties.fit_converged`. A membrane that cannot be
  measured raises `ValueError` instead.
- **Breaking:** `impedance_unavailable_reason()`. Catch the `ValueError` that
  `analyze_impedance()` raises; its message gives the reason.
- **Breaking:** `analyze_sfa()` and `SFAAnalysisResult`. Use
  `analyze_run_sfa(run)` for a run, or `compute_sfa()` on each
  `APAnalysisResult`.
- **Breaking:** the waveform generators `step_current()`, `ramp_current()`,
  `pulse_train()`, `sinusoidal_current()`, `chirp_current()`,
  `noise_current()`, `step_voltage()`, `ramp_voltage()` and
  `pulse_train_voltage()`. Build a stimulus with `build_current_protocol()` or
  `build_voltage_protocol()`, or with a protocol record such as
  `CurrentStepProtocol`, and pass its `stimulus` (or one sweep of it,
  `stimulus[0]`) to the simulation. For example,
  `step_current(duration, amplitude, step_start, step_duration)` is a Step
  protocol with `min_stimulus=max_stimulus=amplitude`,
  `pre_stimulus_duration=step_start`, `stimulus_duration=step_duration` and
  the rest of the sweep as `post_stimulus_duration`. The generators'
  `num_pulses` and `phase` options have no replacement: a pulse train runs to
  the end of the sweep, and a sinusoid starts in sine phase.
- **Breaking:** the Python integrator. Every simulation runs on the compiled
  core `neuroclamp._core`, which every wheel includes. `import neuroclamp`
  raises `ImportError` without it, and installing from source needs a Rust
  toolchain.
- **Breaking:** the `backend` argument of every simulation function, and
  `resolve_backend()`.
- **Breaking:** `simulate_current_clamp_batch()`,
  `simulate_voltage_clamp_batch()` and `simulate_batch()`. Pass a 2-D array to
  `simulate_current_clamp()` or `simulate_voltage_clamp()`; simulate sweeps of
  different lengths with one call each.
- **Breaking:** `simulate_current_clamp_from_state()` and
  `simulate_voltage_clamp_from_state()`. Pass
  `initial_state=ClampState(V=..., gating=..., ca_i=...)` instead.
- **Breaking:** `neuroclamp.rates.VoltageOnlyFn`, `CalciumDependentFn`,
  `VoltageOnlyRate` and `CalciumDependentRate`. Build rates from the expression
  forms. A rate not built from them raises `TypeError` when simulated.

### Fixed

- The membrane test gives the right input resistance and capacitance for a
  neuron with a weak leak, whose voltage does not settle within the test step.
  With a twentieth of its leak, the SNc dopaminergic preset read 3.49 µF/cm²
  instead of 1.0. With no leak, the web app showed a time constant of about
  2,000,000 ms.
- Burst analysis no longer reports regular tonic firing as bursts. When the
  inter-spike intervals have no bimodal split, a group of fast spikes is a burst
  only when the silence before it and after it are each at least 3.5 times its
  mean inter-spike interval; at the start of a recording a short group needs
  only that ratio, a group of more than 8 spikes also needs 30 ms of silence
  before it, and at the end of a recording every group needs 30 ms. The Purkinje
  F-I Curve reported bursts in sweeps 1 and 2 and now reports none. Thalamic
  relay, TRN and STN rebound bursts are still found. A short recording that ends
  right after a group of spikes no longer reports that group. A train that
  stops when the stimulus ends is not reported as a burst, so a short train
  driven by a current step is excluded; bursts that start just after a step
  begins and rebound bursts after it ends are still found.
- In the web app, a single current-clamp sweep without a current step, such as
  a ramp, chirp or noise sweep, shows no rheobase. It showed "≤" the Step
  protocol's minimum current, a step that did not run.
- In the web app, a single hyperpolarizing sweep whose only spikes are rebound
  spikes after the step shows no rheobase. It showed "≤" the step.
- In the web app, a family of current steps whose step is too short to measure
  (such as 0 ms) runs and shows no F-I or sag/rebound plot. A family of only
  hyperpolarizing steps failed with an error, and other families drew an F-I
  curve with no firing rates.
- In the web app, the AP summary of a family of only hyperpolarizing current
  steps with rebound spikes shows "—" for the rheobase. It showed
  "undefined µA/cm²". A missing AP summary value, such as a rheobase or a
  half-width that cannot be measured, shows "—" without a unit.
- A holding level, or the start current of a ramp, given as a whole number (`-70`
  rather than `-70.0`) gives the same stimulus as the equal float. The fractional
  levels of Step, Ramp and voltage-clamp Pulse Train protocols were cut to whole
  numbers, so the results of such protocols change.
- Spike detection finds every spike of a neuron that fires very fast. It missed
  about every other one, so the spike count and firing rate were about half of
  the true values: the fast-spiking interneuron showed 12 of its 23 spikes in a
  50 ms step of 57 µA/cm². Two peaks now count as separate spikes when the
  voltage falls below `min_spike_height` between them, instead of when they are
  at least 40 samples apart, so traces sampled below 40 kHz no longer lose
  spikes either. Spike counts of the neuron presets with the protocol presets do
  not change. With strong injected noise (a standard deviation of about 10
  µA/cm² or more) counts can go up or down: small peaks on a sustained
  depolarization no longer count, but noise that carries the voltage back and
  forth through `min_spike_height` within a spike can add one.
- The threshold of a spike driven by a strong current is measured where the
  spike's own upstroke starts, also when the current alone changes the voltage
  faster than `dvdt_threshold`. It was measured at the edge of the current step
  or in the rebound from the previous spike, which gave a threshold that was too
  negative (often the resting potential), a rise time that was too long and a
  half-width that was too wide. The spike of the fast-spiking interneuron in the
  Action Potential protocol now has a threshold of −42 mV instead of −65 mV, and
  the first spike of the hippocampal CA1 F-I Curve at 30 µA/cm² has −45 mV
  instead of −65 mV.

### Security

- The app's plot toolbars no longer show a *Share chart* button, which could
  upload a plot's data to Plotly Cloud.

## [0.2.0] - 2026-12-13

### Added

- `make_snc_kv4_channel()`, the Kv4.3 A-type potassium current of substantia
  nigra dopaminergic neurons, with the inactivation midpoint (−68.9 mV) and
  time constant (30.9 ms) measured by Haddjeri-Hopkins et al. (2021) and a
  default conductance that reproduces the peak current density derived from
  their recordings. The SNc
  Dopaminergic preset does not include it: in that single-compartment model
  it truncates the spikes and speeds pacing, whereas in real neurons it slows
  pacing.
- Support for Python 3.14. On Linux, Python 3.14 starts worker processes
  differently, so a script that runs a process pool (`simulate_batch()`, or a
  batch function on the Python backend) needs an
  `if __name__ == "__main__":` guard, as on macOS and Windows.
- Rate expressions in `neuroclamp.rates` for defining gating kinetics as data
  rather than as Python functions: the forms `Exp`, `Sigmoid`, `ExpLinear`,
  `Sech`, `Hill` (Ca²⁺-dependent) and `Const`, combined with `+`, `-`, `*`,
  `/` and `Max`, plus `inf_tau()` to build a gate's rates from its steady
  state and time constant. Expressions can be used anywhere a rate function
  can, compare by value, and pickle for `simulate_batch`. Each expression
  compiles to a single Python function on first use, so it runs as fast as a
  hand-written rate function. A custom `Expr` subclass only needs to define
  `evaluate()`.
- A compiled Rust integrator, typically 30 to 90 times faster than the Python
  one, with the same result to within rounding. Every simulation runner takes
  a `backend` argument: `"auto"` (the default) uses Rust when the neuron can be
  compiled, which needs every gate built from rate expressions as all built-in
  channels are, and the Python integrator otherwise, for example for a gate
  that wraps a plain Python function in `VoltageOnlyFn`. `"rust"` requires the
  compiled core and `"python"` always uses the Python integrator.
  `resolve_backend(neuron)` reports which backend `"auto"` picks for a neuron
  without running a simulation.
- `simulate_current_clamp_batch()` and `simulate_voltage_clamp_batch()` run a
  protocol family, one sweep per protocol, each as the matching single run
  would. Protocols may be a 2-D array or a list of arrays of different
  lengths. They take `backend="rust"` too: the whole family then runs in one
  call on the compiled core, its sweeps in parallel on a thread pool,
  typically 35 to 80 times faster than the process pool. `max_workers` caps
  the worker processes or threads. `simulate_batch()` stays the process-pool
  runner for any `simulate_fn`.
- `Rate.uses_calcium` reports whether a rate depends on intracellular Ca²⁺.
  Expressions derive it automatically; a custom `Rate` subclass that does not
  declare it is treated as Ca²⁺-dependent.
- A read-only row under Reversal Potentials in the app's Neuron Parameters
  panel that shows the voltage at which the membrane currents cancel,
  computed from the current settings. It is labeled **Resting potential**
  when that voltage is stable, and **Zero-current potential**, marked
  "(unstable)", for a cell that fires spontaneously and so has no resting
  potential. It shows "—" when no such voltage is found. When there are
  several such voltages it shows the stable one nearest the preset voltage,
  or, if none is stable, the unstable one nearest it.
- `is_stable_equilibrium(neuron, v, ca_i)` reports whether an equilibrium,
  such as the one `find_coupled_equilibrium()` returns, is stable: a true
  resting potential that the cell stays at, rather than the zero-current
  point of a spontaneously firing cell.
- `find_equilibria(neuron)` lists every zero-current equilibrium in a voltage
  range (−100 to −20 mV by default), each with its Ca²⁺ and whether it is
  stable, as an `Equilibrium` record. `find_resting_equilibrium(neuron)` picks
  the stable one nearest the neuron's `v_rest`, or the unstable one nearest it
  when none is stable. Unlike `find_coupled_equilibrium()`, whose answer
  depends on the search range when a cell has several zero-current points (the
  cortical pyramidal and thalamic relay presets have three each), these find
  the resting potential wherever the range ends, as long as it contains the
  resting potential.

### Changed

- The SNc dopaminergic preset is recalibrated to measured SNc physiology.
  Simulation results for this preset change.
  - It handles Ca²⁺ as SNc somata do: Ca²⁺ decays with a 124 ms time
    constant instead of 30 ms, and each spike raises it by about 0.3 µM
    instead of about 0.6 µM.
  - It gains N-type and T-type Ca²⁺ currents (ICaN and ICaT, with their own
    conductance sliders in the app). SK no longer depends on Cav1.3 alone,
    so the cell keeps pacing with Cav1.3 blocked instead of going into
    depolarization block.
  - SK is much smaller (0.16 mS/cm² instead of 1.75) and nearly closed at the
    100 nM Ca²⁺ floor. The delayed rectifier, now 1.8 mS/cm² instead of 0.5,
    repolarizes the spike, which narrows it to a half-width of about 1.1 ms.
    Other conductances change too: Na⁺ 8 mS/cm² instead of 10, Cav1.3 0.034
    instead of 0.04, persistent Na⁺ 0.03 instead of 0.012, and the Na⁺/K⁺
    leaks 0.0046/0.0354 instead of 0.012/0.028 (the same total).
  - It paces at about 5 Hz instead of 7 Hz, with a shallower AHP trough near
    −85 mV, and keeps pacing regularly with Ih blocked. It no longer has a
    silent stable state that it could fall into and stay in, so it paces
    from any starting state.
  - Strong sustained drive (about 5 µA/cm² for 1 s) now holds it in
    depolarization block.
  - It starts at its zero-current point (−67.5 mV, Ca²⁺ 0.25 µM) instead of
    −55 mV. The Hyperpolarization Steps protocol for it steps from −4 to
    −1 µA/cm² instead of −20 to −5, since its input resistance is higher.
- Current-clamp runs in the app start at the cell's resting potential,
  computed from its ion concentrations and conductances, so a run with no
  stimulus is flat from the first sample, also after you change a
  concentration or a conductance. Spontaneously firing cells (Purkinje, SNc
  dopaminergic, subthalamic, thalamic reticular) have no stable resting
  potential and start from their preset voltage as before, as does a cell for
  which no resting potential is found. When the currents cancel at more than
  one voltage, as in the cortical pyramidal cell at 4 mM K_out or the
  subthalamic cell with doubled K⁺ leak, the run starts at the stable one
  nearest the preset voltage. Exported CSV
  metadata records the computed starting voltage as `v_rest`. In continuous
  mode, this applies to the first run and to restarts after loading a
  different neuron.
- The trace plot appears sooner after a run, because the data sent to the
  browser is about a quarter of the size: for example 15 MB instead of 59 MB
  for CA1 Steady-State Inactivation. Plotted values keep about seven
  significant digits, far more than the plot and hover readout show. Export
  CSV is unchanged.
- Storing a reference trace and clearing stored traces update the trace plot
  almost at once: only the stored trace is sent to the browser, instead of
  the whole plot again. The plot keeps its zoom.
- The app finishes processing a run's results sooner, most of all for long,
  multi-sweep protocols: collecting the sweeps of Hippocampal CA1
  Steady-State Inactivation takes about 23 ms instead of 290 ms. Storing a
  reference trace no longer sends a copy of the whole trace to the browser
  (about 10 MB for that protocol), only its label and color. Results, plots
  and Export CSV are unchanged.
- The analysis plots (F-I, I-V, g-V, τ-V, h∞, sag, adaptation, phase plane
  and impedance) are built alongside the trace plot instead of holding up the
  app while a run's results are applied, so the first run after starting the
  app no longer pauses for about 0.3 s. The phase plane is sent to the browser
  once, as the plot alone, instead of also as the full voltage and dV/dt
  traces of every sweep: for example 1.2 MB instead of 7.3 MB for Cortical
  Pyramidal F-I Curve. Its plotted values keep about seven significant
  digits, far more than the hover readout shows.
- Hovering a multi-sweep plot in the app shows a small box beside the cursor
  with the nearest trace's quantity for every sweep, in place of a tooltip
  table of every quantity for every sweep that covered most of the plot.
  The readout lists only the traces currently shown. Multi-sweep plots also
  load faster, since hover tables are no longer sent with the figure.
- Simulations run on the compiled Rust integrator by default
  (`backend="auto"`), for every neuron whose rates can be compiled, including
  every preset. Results differ from earlier releases only by floating-point
  rounding; pass `backend="python"` to use the Python integrator.
- The app runs its simulations (single runs, protocol families and continuous
  mode) on the compiled Rust core, so they finish typically 30 to 90 times
  faster. Results are unchanged apart from floating-point rounding.
- `neuroclamp` now ships platform-specific wheels that include the compiled
  simulation core, for Linux (x86_64 and aarch64), macOS (Intel and Apple
  silicon) and Windows (x86_64). Each wheel serves Python 3.12 and later.
  Installing from the source distribution on any other platform needs a Rust
  toolchain.
- **Breaking:** `simulate_voltage_clamp()` lists its result fields in the same
  order as `simulate_current_clamp()`: `time`, `voltage`, the channel
  currents, `Itotal`, the gating variables, then `ca_i`. `Itotal` used to come
  right after `voltage`. Values and field names are unchanged; only code that
  relies on field position, such as `result.dtype.names` or the columns of
  `pd.DataFrame(result)`, sees a difference.
- **Breaking:** every built-in channel's gating rates are now rate
  expressions. Public rate objects such as `neuroclamp.channels.alpha_m`,
  `pospischil_alpha_m` and `mainen_sejnowski_beta_h` are `neuroclamp.rates`
  expression nodes instead of `VoltageOnlyFn` wrappers around Python
  functions, and `boltzmann_cosh_rates()` returns the expressions built by
  `inf_tau()`. Calling a rate as `rate(V, ca_i)` works as before, and
  simulation results are unchanged apart from floating-point rounding. Code
  that reads a built-in rate's `.fn`, checks `isinstance(rate, VoltageOnlyFn)`,
  or reads fields of the old `boltzmann_cosh_rates()` results (`half`,
  `slope`, `is_alpha`, ...) must be updated.
- **Breaking:** `initial_ca_i` in `simulate_voltage_clamp_from_state()` and
  `simulate_current_clamp_from_state()` now defaults to the Ca²⁺ a fresh run
  starts from (`ca_init` or `ca_rest` with Ca²⁺ dynamics, `Ca_in` without)
  instead of 0.0. Calls that omit it on a neuron with Ca²⁺ channels or Ca²⁺
  dynamics give different results; pass `initial_ca_i=0.0` to keep the old
  starting point.
- The τ-V analysis (`analyze_tau_v()` and the app's τ-V panel) runs about 6
  times faster across the voltage-clamp presets, and about 11 times faster on
  the slowest case, the Squid Giant Axon Na⁺ activation protocol. The
  two-exponential inactivation fit now finds two-component decays it used to
  miss, so a few steps report a fast and a slow τ_inactivation where they
  reported one τ, with a residual 48–99% smaller: Cortical
  Pyramidal I-V at −40 mV, Thalamic Relay and Thalamic Reticular I-V at
  −60 mV, Squid Giant Axon I-V at −20 mV, Subthalamic Nucleus Na⁺ activation
  at −40 mV, and Purkinje Na⁺ activation at 50 and 60 mV. Neither component
  of a two-exponential fit can now be faster than one sample interval, since
  such a component describes only the first sample after the peak; Purkinje
  Na⁺ activation at 10 mV therefore reports a single τ_inactivation of
  0.159 ms in place of 0.156 ms plus a small 32 ms component. Other fitted
  time constants change by less than 0.1%.
- The app prepares the trace plot after a run faster, most of all for
  multi-sweep protocols: about 1.9 times faster for the Hippocampal CA1
  Steady-State Inactivation protocol (2.0 s down to 1.1 s on the server).
  The step that builds the plot from the results and encodes it for the
  browser now takes about 0.13 s instead of 0.36 s for that protocol, and
  0.03 s instead of 0.31 s for the Purkinje I-V Curve protocol. Storing and
  clearing reference traces is faster too. The plot itself is unchanged.

### Removed

- **Breaking:** `neuroclamp.electrochemistry.BoltzmannCoshRate`. Use the rates
  returned by `boltzmann_cosh_rates()`, which are ordinary rate expressions.
- The **Resting potential** slider under Neuron Parameters → Membrane
  Properties in the app. It only set the voltage a run started from: the cell
  then relaxed to its true resting potential, which follows from the ion
  concentrations and conductances, and in continuous mode the slider had no
  effect at all. Change the concentrations or the leak conductances to move
  the resting potential.

### Fixed

- A voltage-clamp run of a neuron with Ca²⁺ dynamics now starts intracellular
  Ca²⁺ where its dynamics rest at the first command voltage, as the gates
  already do, instead of at `ca_rest`. The holding segment is now flat; before,
  Ca²⁺ and the Ca²⁺-dependent currents drifted during the hold, and the wrong
  starting Ca²⁺ carried into the test steps through E_Ca and Ca²⁺-activated
  K⁺ channels. This changes `simulate_voltage_clamp()`,
  `simulate_voltage_clamp_batch()` (each sweep at its own first voltage),
  `simulate_voltage_clamp_from_state()` when `initial_ca_i` is not given, and
  voltage-clamp runs in the app, for the Purkinje, SNc dopaminergic, thalamic
  relay, CA1 pyramidal, subthalamic and thalamic reticular presets. The SNc
  dopaminergic neuron changes most, because its SK current depends steeply on
  Ca²⁺. `ca_init` still sets the starting Ca²⁺ of current-clamp runs only.
- `find_coupled_equilibrium()` now converges for cells whose search alternated
  between two voltages without settling, such as the SNc dopaminergic neuron.
  The meaning of its `max_iter` argument has changed with the new method: it
  limits the iterations of a single root search.
- On multi-sweep plots in the app, hovering or clicking highlights the sweep
  nearest the cursor, rather than the sweep nearest a point about 60 pixels
  to its left.
- `simulate_batch()` accepts the 2-D array from `build_protocol_from_preset()`
  directly, one sweep per row, instead of raising a `ValueError` about an
  ambiguous truth value. A `max_workers` below 1 now raises when
  `simulate_batch()` is called rather than when its results are first read.
- A neuron with Ca²⁺ channels but no `calcium_dynamics` now holds
  intracellular Ca²⁺ at its `Ca_in` instead of at zero. Before, its Ca²⁺
  channels saw an E_Ca of about +286 mV instead of about +125 mV, so their
  inward current was far too large. This changes results for such neurons in
  `simulate_voltage_clamp`, `simulate_current_clamp` and continuous mode in
  the app; the built-in presets are unaffected. `find_zero_current_voltage()`
  and `find_coupled_equilibrium()` use the same `Ca_in`, so the resting
  potential they return no longer drifts when simulated, and
  `find_coupled_equilibrium()` returns `Ca_in` instead of 0.0 as its Ca²⁺.
- Calcium transients in spike trains and bursts are now measured one by one.
  Each transient is measured from the trough just before it, found after the
  previous transient's peak (or the mean of the samples leading into it when
  they are flat). Its amplitude and time to peak describe that transient
  alone, and its amplitude is always positive.
  Before, transients on a rising staircase were measured from the baseline
  before the whole train, so their amplitude and time to peak were
  cumulative; a transient on an earlier one's tail could get a baseline above
  its peak; and a small change in peak height could switch its baseline and
  amplitude abruptly.
- Calcium decay τ is now fitted toward a free asymptote over the decay up to
  the trough before the next transient, and is reported only when that decay
  lasts at least one time constant, follows a single exponential, and pins τ
  down; otherwise it is `None` (shown as "—" in the app). Before, the fit was held
  at the transient's baseline and ran into the next transient's rise, so τ
  inside trains was biased while reported as converged: for example 57 ms
  instead of 20 ms for the first transient of a fast train, and around 200 ms
  for the CA1 pyramidal neuron, whose Ca²⁺ relaxes toward a raised plateau
  during a depolarizing step. `analyze_calcium_transients()` no longer
  reports a decay fit as converged when its amplitude is not positive, and
  reports no τ for a decay shorter than about three samples, such as a
  single-sample noise spike. Mean decay τ changes for neurons that fire
  repetitively (Purkinje, Subthalamic Nucleus, Thalamic Reticular Nucleus,
  Thalamic Relay, CA1 pyramidal): far fewer transients report a τ, and those
  that do lie close to the preset's `tau_ca`. Before, a τ fitted toward
  the baseline over a decay cut short by the end of the trace could be off
  by 50% or more.
- The protocol presets now run on for two Ca²⁺ decay time constants
  (`tau_ca`) after the stimulus for neurons with calcium dynamics, so the
  decay of their Ca²⁺ transients can be measured. This applies to the I-V
  Curve, Na+ Channel Activation and Steady-State Inactivation protocols for
  every such neuron, and to current-clamp protocols where the longer trace
  adds no spikes: Action Potential, Repetitive Firing and F-I Curve for the
  SNc dopaminergic neuron, F-I Curve for the Thalamic Relay neuron, Action
  Potential and Hyperpolarization Steps for the CA1 pyramidal neuron,
  Action Potential for the Subthalamic Nucleus neuron, and Subthreshold
  Response, Repetitive Firing and F-I Curve for the Thalamic Reticular
  Nucleus neuron. Their traces are longer: for example, the CA1 I-V Curve
  now runs 200 ms after each step instead of 5 ms. Results from these
  `build_protocol_from_preset()` protocols and from the app's preset
  protocols change accordingly.

## [0.1.0] - 2026-11-25

The first release of neuroclamp, a patch-clamp experiment simulator built on
conductance-based (Hodgkin-Huxley) neuron models. It ships as a Python library
(`neuroclamp`) and an interactive web app. Requires Python 3.12 or newer.

### Added

#### Neuron model

- `Neuron`, a single-compartment conductance-based model assembled from a list
  of ion channels, with configurable membrane capacitance, ion concentrations,
  and temperature.
- Reversal potentials computed from ion concentrations with the Nernst equation
  (`nernst_potential`), and with the Goldman-Hodgkin-Katz equation
  (`goldman_potential`) for mixed-cation channels such as Ih.
- Q10 temperature scaling of channel gating rates.
- Optional intracellular calcium dynamics (`CalciumDynamics`), coupled to the
  calcium-permeable channels; the calcium reversal potential tracks the
  intracellular calcium concentration as it changes.
- Resting-state solvers: `find_zero_current_voltage` and
  `find_coupled_equilibrium`.
- Channels beyond the classic Na⁺, K⁺, and leak: Ih, IKA, Kv3.1, INaP, INaR,
  IM, IKir, IKATP, IKCa (SK), ICaL, ICaT, and ICaN, along with cell-type-specific
  Na⁺/K⁺ kinetics from the published models the presets are based on.

#### Neuron presets

- Nine biologically tuned cell types, available from `NEURON_PRESETS` or as
  `make_*` factory functions: Squid Giant Axon (Classic HH), Fast-Spiking
  Interneuron, Cortical Pyramidal Neuron, Purkinje Neuron, SNc Dopaminergic
  Neuron, Thalamic Relay Neuron, Hippocampal CA1 Pyramidal Neuron, Subthalamic
  Nucleus Neuron, and Thalamic Reticular Nucleus Neuron. Each is tuned against
  published action-potential shape, resting potential, and firing pattern
  (tonic pacemaking, spike-frequency adaptation, rebound bursting, and so on).
  Known limitations are listed per preset in the documentation.

#### Protocols and simulation

- Current-clamp protocols: step, ramp, pulse train, sinusoidal, chirp (ZAP),
  and noise.
- Voltage-clamp protocols: step, ramp, pulse train, and two-pulse steady-state
  inactivation.
- Multi-sweep step protocols for F-I, I-V, and hyperpolarization-step series.
- Nine protocol presets (Action Potential, Subthreshold Response, Repetitive
  Firing, F-I Curve, I-V Curve, Na+ Channel Activation, Steady-State
  Inactivation, Frequency Response, and Hyperpolarization Steps), built with
  `build_protocol_from_preset` and automatically adjusted to each neuron
  preset's physiological range.
- `simulate_current_clamp`, `simulate_voltage_clamp`, and `simulate_batch`, plus
  `*_from_state` variants that resume from a saved state. All return a
  `SimulationResult` with voltage, per-channel currents, gating variables, and
  intracellular calcium.

#### Analysis

- `neuroclamp.analysis`, which turns traces into physiological metrics, each with
  a typed result object:
  - Action potentials: threshold, peak, rise time, half-width, AHP depth, ISI,
    and firing rate.
  - F-I curves and rheobase estimation.
  - I-V curves, G-V activation curves with Boltzmann fits, and steady-state
    inactivation (h∞) curves.
  - Activation and inactivation time constants versus voltage (τ-V).
  - Spike-frequency adaptation.
  - Burst detection and burst metrics.
  - Calcium transients: peak, time to peak, and decay τ.
  - Sag and rebound from hyperpolarizing steps.
  - Impedance profile, resonance frequency, and Q factor from chirp protocols.
  - Passive properties (input resistance, membrane time constant, capacitance)
    from a built-in membrane test, reported both per unit area and as absolute
    values (MΩ, pF) for the cell's surface area.

#### Web app

- An interactive simulator inspired by pClamp, with panels for configuring the
  neuron and protocol, a trace plot, and analysis.
- Neuron and protocol preset selectors, conductance sliders for every channel
  in the model, and editable membrane properties and ion concentrations.
- Overlaid multi-sweep traces with click, hover, and keyboard sweep selection;
  per-channel current and gating-variable traces; and stored reference traces
  for comparing runs.
- A continuous mode that re-runs the simulation in a loop, like an oscilloscope.
- An analysis panel that switches with the clamp mode: AP metrics, phase plane,
  and F-I curve; bursts; calcium transients; impedance; and I-V, g-V, h∞, and
  τ-V plots.
- Export of the latest run, with every simulated quantity, to CSV.
- A built-in user guide at `/help`.
- A log viewer, a dark mode toggle, and a Reset button.
- A Docker image and Compose file for running the app without installing
  Python, uv, or Node.

#### Installation

- neuroclamp installs from PyPI: `pip install neuroclamp` for the library, or
  `pip install "neuroclamp[ui]"` for the library and the web app. The library
  ships type annotations (`py.typed`) for type checkers.
- The `neuroclamp ui` command starts the web app from any directory, with
  `--port`, `--host`, `--no-browser`, `--workdir`, `--reset` and `--verbose`
  options. It opens the app in your browser once the server is ready.

#### Documentation

- A library documentation site covering the presets, protocols, and analysis,
  with a generated API reference.

[Unreleased]: https://github.com/JCorson/neuroclamp/compare/v0.4.0...HEAD
[0.4.0]: https://github.com/JCorson/neuroclamp/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/JCorson/neuroclamp/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/JCorson/neuroclamp/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/JCorson/neuroclamp/releases/tag/v0.1.0
