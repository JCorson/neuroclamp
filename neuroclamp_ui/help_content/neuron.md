# Configuring the neuron

The **Neuron Parameters** panel (top of the left sidebar) defines the cell
model: which ion channels it has, its membrane properties, and its ion
concentrations.

![The Neuron Parameters panel](/screenshots/neuron-panel.png)

## Presets

The *Load neuron type…* dropdown loads a fully configured cell model. Nine
presets are available:

- **Squid Giant Axon (Classic HH)** — the original Hodgkin-Huxley model.
- **Fast-Spiking Interneuron** — non-adapting high-frequency firing.
- **Cortical Pyramidal Neuron** — regular spiking with adaptation.
- **Purkinje Neuron** — spontaneous tonic pacemaker.
- **SNc Dopaminergic Neuron** — slow tonic pacemaker.
- **Thalamic Relay Neuron** — tonic firing and rebound bursts.
- **Hippocampal CA1 Pyramidal Neuron** — strong spike-frequency adaptation.
- **Subthalamic Nucleus Neuron** — autonomous pacemaker.
- **Thalamic Reticular Nucleus Neuron** — tonic firing with rebound bursts.

Loading a preset replaces all parameters below; you can then adjust any of them.

## Membrane Properties

Expand the **Membrane Properties** accordion to set:

- **Capacitance (µF/cm²)** — membrane capacitance.
- **Temperature (K)** — sets channel kinetics via Q10 scaling.

Each field has both a numeric input and a slider.

There is no resting-potential control, because the resting potential is not a
free parameter of the cell. It is the voltage at which the membrane currents
cancel, set by the reversal potentials and the conductances. To move it, change
the ion concentrations or the leak conductances, as you would in an
experiment.

Each current-clamp run starts at the cell's resting potential, computed from
its current settings, so a run with no stimulus is flat from the first sample.
Cells that fire spontaneously (Purkinje, SNc dopaminergic, subthalamic and
thalamic reticular neurons) have no stable resting potential, so they start
from their preset voltage instead. So does any cell for which no resting
potential is found. With a [holding current](protocol.md), a run starts at
the resting state under that current instead, which can give these cells a
stable one. In continuous mode, this starting point is used for the
first run and after you load a different neuron; later runs carry on from where
the previous one ended.

Each voltage-clamp run starts as if the cell had been held at the protocol's
first voltage long enough to settle: the channel gates and, in cells with
Ca²⁺ dynamics, intracellular Ca²⁺ start at their steady state for that
voltage, so the holding current is flat until the first step. In continuous
mode this applies to the first run and after you load a different neuron,
protocol or clamp mode; later runs carry on from where the previous one
ended, so a run that starts at a different voltage from where the last one
ended does not begin flat.

## Ion Concentrations (mM)

Expand **Ion Concentrations** to set the intra- and extracellular concentrations
of **Na⁺**, **K⁺**, and **Ca²⁺**. These determine the reversal potentials via
the Nernst equation, so changing them shifts the driving forces on each current.

## Channels

When the selected preset includes additional (auxiliary) channels, a
**Channels** accordion appears with a **Max conductance (mS/cm²)** slider for
each one (for example *Ih (HCN)*, *IKa (A-type K⁺)*, *IKv31 (Kv3.1-type K⁺)*).
Set a conductance to zero to switch a channel off.

## Reversal Potentials

The read-only **Reversal Potentials** grid shows the computed equilibrium
potentials for **Na⁺**, **K⁺**, **Leak**, and **Ca²⁺** (in mV), updating live as
you change concentrations or temperature.

Below it, one more row shows the voltage at which the membrane currents
cancel, computed from all the current settings. Its label depends on whether
the cell would stay at that voltage:

- **Resting potential** — the voltage is stable: a cell placed there stays
  there, so it is the cell's resting membrane potential. This is the case for
  quiescent cells such as the squid axon and the cortical pyramidal neuron.
- **Zero-current potential**, marked *(unstable)* — the currents cancel at
  this voltage, but any small disturbance grows, so the cell fires away from it
  instead of resting there. Cells that fire spontaneously (Purkinje, SNc
  dopaminergic, subthalamic and thalamic reticular neurons) have no resting
  potential, only this unstable point.

A dash means none was found between −100 and −20 mV, for example when most
conductances are switched off.

The currents can cancel at more than one voltage. The cortical pyramidal and
thalamic relay neurons, for example, each have a stable resting potential and
two unstable points at more depolarized voltages. The row then shows the stable
voltage nearest the preset's voltage, and runs start there. When none is
stable, it shows the unstable voltage nearest the preset's voltage.

Changing a concentration or a conductance can move a cell from one case to the
other. For example, enough extra K⁺ leak stops a pacemaker firing and gives it
a resting potential, as does reducing the persistent Na⁺ current of the SNc
dopaminergic neuron.
