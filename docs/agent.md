# AI agents (MCP server)

neuroclamp can act as a [Model Context Protocol](https://modelcontextprotocol.io)
(MCP) server, so that an AI agent such as Claude Code or Claude Desktop can run
patch-clamp experiments and answer questions about the neuron models. The agent
picks a protocol, runs the simulation, analyzes the run and repeats until it has
an answer. The server runs on your computer.

## Install

The server needs the `agent` extra:

```
pip install "neuroclamp[agent]"
```

`neuroclamp mcp` starts it. The server talks to the agent over standard input and
output, so you normally do not run the command yourself: you tell the MCP client
about it, and the client starts and stops it.

## Connect Claude Code

Register the command, using the full path of `neuroclamp` if it is installed in a
virtual environment that is not active when you start Claude Code:

```
claude mcp add neuroclamp -- /path/to/venv/bin/neuroclamp mcp
```

In a source checkout this is already set up: the repository's `.mcp.json` starts
the server through uv. Install the extra first, because the first start otherwise
also compiles the Rust core and can exceed Claude Code's startup time limit:

```
uv sync --frozen --extra=agent
```

If you also run the web UI from the checkout, add `--extra=ui`: `uv sync` removes
the packages of extras you do not name.

Claude Code asks for approval the first time it finds a project's server. The
`/mcp` command shows whether it is connected. After editing the Python code,
reconnect the server from `/mcp` to load the changes.

## Connect Claude Desktop

Add the server to `claude_desktop_config.json`, with the full path of the command,
and restart Claude Desktop:

```json
{
  "mcpServers": {
    "neuroclamp": {
      "command": "/path/to/venv/bin/neuroclamp",
      "args": ["mcp"]
    }
  }
}
```

On Windows the command is `Scripts\neuroclamp.exe` in the virtual environment
(in JSON, write each backslash twice).

## Example prompts

- What are the rheobase and sag ratio of the hippocampal CA1 pyramidal neuron?
- Does the thalamic relay neuron fire a rebound burst after hyperpolarization?
- How does doubling the leak conductance change the input resistance and rheobase
  of the squid giant axon?
- How does the F-I slope of the thalamic relay neuron compare with that of the
  cortical pyramidal neuron?
- Which neuron presets show a membrane resonance, and at what frequency?

## Tools

| Purpose | Tools |
| --- | --- |
| Neuron models | `list_presets`, `describe_preset` |
| Protocols | `list_protocol_presets`, `describe_protocol_preset` |
| Simulations | `run_current_clamp`, `run_voltage_clamp` |
| Spikes | `ap_metrics`, `sfa`, `burst_metrics`, `fi_curve` |
| Membrane properties | `membrane_test`, `hyperpolarization`, `impedance` |
| Voltage-clamp currents | `iv_curve`, `gv_curve`, `inactivation`, `tau_v` |
| Traces | `trace_summary` |
| Comparison with published recordings | `check_targets`, `fit_parameters` |

A simulation tool returns a summary with a `run_id`, which the other tools take to
analyze that run. Every result gives the unit of each number in a `units` block.
The tools return metrics and thinned traces, never full recordings.

## Comparison with published recordings

`check_targets` measures a preset, with or without parameter changes, and compares
it with recordings of the same cell type. Two presets have published values so far:

| Preset | Source |
| --- | --- |
| Fast-Spiking Interneuron | [Goldberg et al. (2008)](https://doi.org/10.1016/j.neuron.2008.03.003), mouse barrel cortex, layer 2/3 |
| Cortical Pyramidal Neuron | [Kroon et al. (2019)](https://doi.org/10.1038/s41598-019-41661-9), mouse prefrontal cortex, layer 5 |

A value passes if it lies within two standard deviations of the paper's mean. Every
value for a preset comes from one paper, because papers differ in species, age and
method. Keep in mind:

- **Known deviations.** A preset's value may be known to miss the range. It is reported
  as `known_deviation` with the reason and the issue that tracks it, and as
  `fail` if it gets worse.
- **Cell size.** Input resistance in MΩ and rheobase in pA depend on the size of the
  cell, which a preset only approximates. These are `informational`, not judged.
- **Temperature.** The preset is simulated at the recording temperature, 31 °C for
  both papers, because cooling slows the channels and widens the spikes. The other
  tools and the web app use the preset's own 37 °C, so they give other values: the
  fast-spiking interneuron's half-width is 0.26 ms at 37 °C and 0.45 ms at 31 °C.

### Audit every preset

`neuroclamp audit` makes the same comparison for all presets, without an agent, a
model or the `agent` extra, and prints a report for each:

```
neuroclamp audit
neuroclamp audit "Cortical Pyramidal Neuron" --json
neuroclamp audit --issues drafts
```

The exit code is 0 when every checked preset passes, 1 when a value fails or cannot
be measured, and 2 for a mistake in the command. Known deviations do not fail the
audit. `--issues` writes the draft of an issue for each preset that fails, for you to
edit and file. The audit never changes a preset.

### Fit parameters

`fit_parameters` searches for parameter values that bring a preset into the
published ranges. The agent chooses which parameters may change and between which
bounds, and a numerical optimizer does the search. The result is a proposal with
every metric before and after; the preset itself does not change.

- Different parameter sets can give the same metrics, so a good fit does not show
  that its values are the real ones.
- If the targets are not reached, the search did not find them with those
  parameters and bounds. They may still be reachable with others.
- A search takes about half a second per try and stops after 50 tries by default,
  so that it ends before the one-minute limit of some MCP clients. If the agent
  uses more tries, raise the client's tool timeout: a search whose client stopped
  waiting runs on, and its result is lost.
- Conductances, capacitance and ion concentrations can be fitted. The gating
  kinetics and the Ca²⁺ dynamics cannot.

## Limits

- Runs are kept in memory only. They are lost when the server stops, and the
  oldest are dropped once 32 runs or 1 GiB of data are stored. The agent can run
  the protocol again.
- Changes to a preset's parameters apply to a single run; no tool edits a preset.
- An agent can choose an unsuitable protocol or misread a result. Each run's
  summary records the preset, the parameter changes and the protocol, so you can
  repeat it in Python or in the web app.
