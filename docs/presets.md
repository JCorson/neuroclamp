# Neuron presets

A **preset** is a zero-argument factory that returns a fully configured
[`Neuron`](api/neuron.md) — with the right ion channels, conductances, ion concentrations,
temperature, and (where relevant) calcium dynamics for a particular cell type.
Presets are the fastest way to get biologically realistic behavior without
hand-assembling channels.

## Using presets

The presets are registered in two parallel structures:

```python
import neuroclamp

# Map of display name -> factory function.
neuroclamp.NEURON_PRESETS  # {"Squid Giant Axon (Classic HH)": <fn>, ...}
neuroclamp.NEURON_PRESET_NAMES  # ordered list of the display names

# Build a neuron from a preset:
neuron = neuroclamp.NEURON_PRESETS["Cortical Pyramidal Neuron"]()
```

Each cell type also defines **protocol adjustments** — per-cell tweaks to the
default stimulus parameters (amplitude, duration, step range) so that each
protocol lands in the physiologically interesting range for that neuron. Cell
types with calcium dynamics also lengthen the post-stimulus duration of some
protocols to two Ca²⁺ decay time constants (`tau_ca`), so the decay of their
calcium transients can be measured. They
are exposed as `neuroclamp.NEURON_PROTOCOL_ADJUSTMENTS` and applied automatically
by `build_protocol_from_preset` (see [Protocols & analysis](protocols-and-analysis.md)).

The factory functions are also importable directly: `make_squid_giant_axon`,
`make_fast_spiking_interneuron`, `make_cortical_pyramidal`, `make_purkinje`,
`make_dopaminergic`, `make_thalamic_relay`, `make_ca1_pyramidal`, `make_stn`,
`make_trn`.

## The nine presets

### Squid Giant Axon (Classic HH)

The original Hodgkin & Huxley (1952) model of the *Loligo* squid giant axon.
Carries only the classic fast sodium, delayed-rectifier potassium, and sodium/
potassium leak channels. Characterized at room temperature, so `Q10 = 1.0` (no
thermal correction), with seawater `K_out = 7.8 mM` (E_K around -77 mV). Produces
textbook single and repetitive action potentials, and the classic anode-break
(post-hyperpolarization) rebound spike.

### Fast-Spiking Interneuron

A cortical fast-spiking basket/chandelier interneuron (Erisir 1999, Pospischil
2008). Uses Pospischil Nav1.1 sodium, a Pospischil delayed-rectifier potassium,
and a Kv3.1 channel for rapid repolarization, plus leaks. Fires non-adapting,
high-frequency trains (roughly 100-500 Hz) with a narrow action potential
(half-width around 0.26 ms at 37 °C). The membrane time constant (5.7 ms) and
input resistance (about 78 MΩ) follow recordings by
[Goldberg et al. (2008)](https://doi.org/10.1016/j.neuron.2008.03.003); the area of
70e-6 cm² stands for the soma and dendrites together. The afterhyperpolarization is
too deep, a known limitation of the single compartment: its trough, near -81 mV, is
about 40 mV below the spike threshold, against 19 ± 9 mV in the same recordings
([#50](https://github.com/JCorson/neuroclamp/issues/50)).

### Cortical Pyramidal Neuron

A neocortical regular-spiking pyramidal cell. Combines Pospischil Nav1.2 sodium
with a Mainen-Sejnowski Kv potassium channel, plus the hyperpolarization-
activated current Ih, the muscarinic potassium current IM, and a persistent
sodium current INaP. The IM current drives spike-frequency adaptation during
sustained firing; Ih produces sag on hyperpolarizing steps and an overshoot after
them, which evokes a rebound spike only after long or very strong steps. The resting
potential (-73 mV), sag (24% of the peak deflection at the end of a 500 ms step of
7.5 mV), input resistance (about 41 MΩ) and rheobase (about 158 pA) are in the range
of recordings by
[Kroon et al. (2019)](https://doi.org/10.1038/s41598-019-41661-9); the area of
170e-6 cm² stands for the soma and dendrites together. Sag grows with the length of
the step. At the recording temperature of 31 °C the rheobase is 138 pA, or about
190 pA with the 5 s ramp used in the recordings, which give 184 ± 68 pA.

### Purkinje Neuron

A cerebellar Purkinje cell. A rich channel set — Purkinje-tuned sodium and
potassium, a resurgent sodium current INaR, persistent sodium INaP, L- and
T-type calcium (ICaL, ICaT), calcium-activated potassium IKCa, and Ih — coupled
to intracellular calcium dynamics. Fires as a spontaneous tonic pacemaker (it
spikes with no injected current). The in-vivo climbing-fiber "complex spike" is
not modeled.

### SNc Dopaminergic Neuron

A substantia nigra pars compacta dopaminergic neuron (Canavier/Komendantov
kinetics). Carries dopaminergic sodium and potassium channels, a low-voltage-
activated Cav1.3 L-type calcium current, N-type and T-type calcium currents, an
SNc-tuned persistent sodium current, an SK calcium-activated potassium current,
and Ih, with calcium dynamics. Its calcium decays with the 124 ms time constant
measured in SNc somata, and each spike raises it by about 0.3 µM. Fires a
regular tonic pacemaker rhythm of about 5 Hz, keeps pacing regularly with Cav1.3
or Ih blocked, and has no stable resting state at its default settings; reducing
the persistent sodium current gives it a silent one. Strong sustained drive
pushes it into depolarization block. Ih drives prominent sag, and Ih with the
T-type current drives rebound spikes after hyperpolarization. Its spikes (about
1.1 ms half-width) are narrower than in typical recordings, and its interspike
trough (about −85 mV) deeper than recorded troughs. It omits the Kv4.3 A-type
potassium current of real SNc neurons: the library provides it as
`make_snc_kv4_channel()`, but in this single-compartment model it truncates the
spikes and speeds pacing rather than slowing it.

### Thalamic Relay Neuron

A thalamocortical relay neuron (McCormick & Huguenard 1992). Carries relay-tuned
sodium and potassium, a slow-inactivating T-type calcium current (ICaT), and Ih,
with calcium dynamics. Exhibits the two canonical thalamic modes: tonic firing
from depolarized potentials, and — after sustained hyperpolarization that de-
inactivates ICaT — a post-inhibitory low-threshold calcium spike (LTS) crowned
by a burst of fast spikes on release.

### Hippocampal CA1 Pyramidal Neuron

A hippocampal CA1 pyramidal cell. The most channel-dense preset: Nav1.2 sodium,
Pospischil potassium, A-type potassium (IKa), muscarinic IM, persistent sodium
INaP, L-, N-, and T-type calcium (ICaL, ICaN, ICaT), calcium-activated potassium
IKCa, and Ih, with calcium dynamics. Fires regular trains with strong spike-
frequency adaptation driven by IM accumulation and gradual IKCa activation.

### Subthalamic Nucleus Neuron

A subthalamic nucleus (STN) pacemaker (Bevan & Wilson 1999). Carries STN sodium,
Kv3.1, A-type potassium, persistent sodium, L- and T-type calcium, calcium-
activated potassium IKCa, an ATP-sensitive potassium current (KATP), and Ih,
with calcium dynamics. Fires an autonomous tonic rhythm (about 5-50 Hz) and
produces a post-inhibitory rebound burst via its strong T-type calcium current.

### Thalamic Reticular Nucleus Neuron

A thalamic reticular nucleus (TRN) neuron (Huguenard & Prince 1992). Carries
TRN-tuned sodium and potassium, a T-type calcium current, calcium-activated
potassium IKCa, and Ih, with calcium dynamics. Fires a tonic pacemaker rhythm
(around 10 Hz) and produces a pronounced post-inhibitory LTS rebound burst (5-15
spikes) on release from hyperpolarization.

## Customizing a preset

Because a `Neuron` is immutable, customizing one means building a new instance.
Start from a factory to get a realistic baseline, then construct a modified
`Neuron` (for example with different conductances, ion concentrations, or
temperature). See the `Neuron` entry in the API reference for the full set of
constructor parameters and the channel factory functions available under
`neuroclamp.channels`.

## Starting voltage and resting potential

A neuron's `v_rest` is the voltage a current-clamp run starts from when you give
it no `initial_state`, with every gate at its steady state for that voltage. It
does not set the resting potential. The cell settles wherever its membrane
currents cancel, a voltage fixed by its conductances and reversal potentials. So
after you change a concentration or a conductance, a run that starts from the
preset's `v_rest` drifts at the start. To start at the resting state instead,
compute it with `starting_state`, as the web app does:

```python
import dataclasses

import neuroclamp

neuron = dataclasses.replace(
    neuroclamp.NEURON_PRESETS["Squid Giant Axon (Classic HH)"](), K_out=8.0
)
protocol = neuroclamp.build_current_protocol("Step", max_stimulus=10.0)
result = neuroclamp.simulate_current_clamp(
    neuron, protocol.stimulus, initial_state=neuroclamp.starting_state(neuron)
)
```

A neuron with no resting state starts from its `v_rest`. The rest of this section
explains how the resting state is found.

`find_coupled_equilibrium` finds the voltage, and with Ca²⁺ dynamics the
intracellular Ca²⁺, at which the currents cancel. `is_stable_equilibrium`
tells you what kind of point it is:

- **Stable:** a cell placed there stays there. This is the **resting
  potential**, and a run started there with no stimulus is flat.
- **Unstable:** the currents cancel, but any small disturbance grows, so the
  cell fires away from that voltage. Cells that fire spontaneously (the
  Purkinje, SNc dopaminergic, subthalamic and thalamic reticular presets) have
  no resting potential, only this **zero-current potential**. Starting one of
  them there, with its Na⁺ channels inactivated at the depolarized voltage, can
  put it into depolarization block, so keep the preset's `v_rest` for these
  cells.

A cell can have more than one point where the currents cancel. The cortical
pyramidal and thalamic relay presets each have three between −100 and −20 mV,
and only the most hyperpolarized one is stable. `find_coupled_equilibrium`
returns whichever one its search lands on, which depends on the search range.
`find_equilibria` lists them all, each with its Ca²⁺ and its stability, and
`find_resting_equilibrium` picks the stable one nearest the neuron's `v_rest`
(or, when none is stable, the unstable one nearest it).

A Ca²⁺ dynamics' `ca_init` applies to current clamp only: a voltage-clamp run
starts Ca²⁺, like the gates, at steady state at its first command voltage.
`find_resting_equilibrium` raises `ValueError` when the currents do not cancel
anywhere in its search range (−100 to −20 mV by default).
