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

A simulation tool returns a summary with a `run_id`, which the other tools take to
analyze that run. Every result gives the unit of each number in a `units` block.
The tools return metrics and thinned traces, never full recordings.

## Limits

- Runs are kept in memory only. They are lost when the server stops, and the
  oldest are dropped once 32 runs or 1 GiB of data are stored. The agent can run
  the protocol again.
- Changes to a preset's parameters apply to a single run; no tool edits a preset.
- An agent can choose an unsuitable protocol or misread a result. Each run's
  summary records the preset, the parameter changes and the protocol, so you can
  repeat it in Python or in the web app.
