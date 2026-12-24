# Analysis panels

The **Analysis** panel on the right computes metrics from the latest run. Its
contents depend on the clamp mode and protocol. Use the close icon to collapse
it to a thin strip, and the icon on that strip to reopen it.

![The analysis panel after an action-potential run](/screenshots/analysis.png)

## Passive membrane test

Shown for every run: **Input resistance**, **Time constant**, and
**Capacitance**, measured from a small built-in test pulse with the
voltage-gated channels blocked. They show "—" when the test cannot measure the
membrane, for example when every leak conductance is 0.

## Current clamp

For most current-clamp protocols the panel shows **AP Analysis**:

- Summary metrics — **Spikes**, **Threshold**, **Peak**, **Rise time**,
  **Half-width**, **AHP depth**, and **Rheobase** (plus **ISI**, **Firing
  rate**, and **Adapt. index** for single sweeps, and **F-I slope** for
  multi-sweep runs).
- **Rheobase** is the weakest current step that fires during the stimulus. A
  single sweep only bounds it, so a single step that fires shows "≤" its step;
  a single sweep with no step, such as a ramp, shows "—".
  It shows "—" when no step fires, or when the neuron fires on its own, before
  the stimulus or at 0 µA/cm² (the Purkinje neuron, for example), since such a
  neuron has no threshold current.
- **F-I slope** (gain) is how much the mean firing rate rises per µA/cm² of
  current. It comes from a straight line fitted to the F-I curve, shown there as
  the dashed gray **Slope fit** line. The fit leaves out steps where firing stops
  before the step ends (a burst at the start, or a neuron that stops firing at
  strong current), steps with fewer than two spikes, and steps above the highest
  rate. It shows "—" when fewer than two steps are left.
  The slope depends on the range and duration of the steps, so compare neurons
  using similar steps.
- A per-spike table with threshold, peak, rise time, half-width, and AHP depth.
- A **phase-plane** plot (dV/dt vs. V).
- For multi-sweep runs, an **F-I curve** (firing rate vs. injected current).
- For steps that are all negative, a **sag and rebound** plot in place of the
  F-I curve: the sag ratio and the number of rebound spikes vs. injected
  current. Hover over a point for the sag amplitude in mV.
  Rebound spikes are counted for 50 ms after the step ends, so a burst that
  starts late or lasts long, as in the thalamic reticular neuron, is counted
  only in part or not at all.
  The **sag ratio** is the fraction of the peak voltage deflection that relaxes
  back by the end of the step, (steady state − peak) / (baseline − peak). 0
  means no sag, and a larger ratio means more. Some papers use the steady-state
  over peak deflection instead, which is 1 minus this ratio. Compare ratios only
  between steps of the same size and duration.
  The baseline is the mean voltage over the last 10 ms before the step. A step
  has no ratio when the neuron spikes in the 50 ms before it or during it, or
  when there is no pre-stimulus period. To measure a neuron that fires on its
  own, silence it with a holding current. Spikes during the step also distort
  the sag amplitude in mV.

Two further tabs are available:

- **Bursts** — burst count, spikes per burst, intra-burst frequency, inter-burst
  interval, and a per-burst table. A fast group of spikes counts as a burst only
  when quiet sets it apart on both sides, so steady tonic firing shows none. A
  train that stops when the current step ends is not a burst, because the step
  drives it; bursts that start just after the step begins, and rebound bursts
  after it ends, are still found.
- **Calcium** — transient count, baseline, peak, time to peak, decay τ, and
  amplitude, with a per-transient table (for models with calcium dynamics). A
  `*` after a decay τ marks an estimate from the 1/e crossing, used when the
  exponential fit fails. Each transient is measured from the trough just
  before it, so transients in a spike train are measured one by one. A "—"
  means the decay could not be measured: the next transient arrived, or the
  trace ended, before the decay lasted one time constant, or the decay did
  not follow a single exponential. In fast spike trains most transients
  show "—", and the decay τ comes from the last transient of the train.
  For neurons with calcium dynamics, the preset protocols run on for two
  Ca²⁺ decay time constants after the stimulus, so the decay after the last
  transient can be measured. If you shorten the post-stimulus duration, the
  decay τ may show "—".

## Chirp protocol

When the protocol is the chirp (Frequency Response), the panel shows
**Impedance Analysis**: the impedance magnitude versus frequency, with the
resonance frequency and Q factor. If the chirp gives no impedance profile, for
example because the cell fires throughout it, the panel says why.

## Voltage clamp

In voltage clamp the panel shows **I-V Analysis**:

- An **I-V curve** (peak inward, peak outward, and steady-state current vs.
  voltage), for Step protocols.
- A **g-V** activation curve with a Boltzmann fit, for Step protocols on a
  neuron with an unblocked voltage-gated Na⁺ channel.
- An **h∞** steady-state inactivation curve (for the Inactivation protocol).
- a **τ-V** plot of activation/inactivation time constants where available,
  for Step protocols.

These analyses need a step of at least 1 ms, long enough for the current to
reach a steady state; a shorter step shows none of them.
