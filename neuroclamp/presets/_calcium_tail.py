"""Post-stimulus tails long enough to measure Ca²⁺ transient decay.

The decay τ of a Ca²⁺ transient is reported only when the trace shows enough
of the decay (see :mod:`neuroclamp.analysis.calcium_transients`).  The base
protocol presets end 5–30 ms after the stimulus, shorter than the Ca²⁺
removal time constant of every preset with calcium dynamics, so presets
lengthen the post-stimulus tail of selected protocols with
:func:`with_calcium_decay_tails`.
"""

from typing import Any

#: Post-stimulus tail length, in multiples of the preset's ``tau_ca``.  Over
#: two time constants Ca²⁺ falls by 86% after the stimulus ends, enough for
#: the decay fit to pin τ down with margin.
CALCIUM_DECAY_TAIL_TAUS: float = 2.0


def with_calcium_decay_tails(
    adjustments: dict[str, dict[str, Any]],
    *,
    tau_ca_ms: float,
    protocols: tuple[str, ...],
) -> dict[str, dict[str, Any]]:
    """Add a post-stimulus tail of ``2 · tau_ca`` to the listed protocols.

    Args:
        adjustments: A preset's protocol adjustments, keyed by protocol
            preset name; not modified.
        tau_ca_ms: The preset's Ca²⁺ removal time constant (ms).
        protocols: Protocol preset names whose tail is lengthened.

    Returns:
        A copy of ``adjustments`` in which each listed protocol sets
        ``post_stimulus_duration`` to ``CALCIUM_DECAY_TAIL_TAUS · tau_ca_ms``.
    """
    tail_ms = CALCIUM_DECAY_TAIL_TAUS * tau_ca_ms
    merged = {name: dict(params) for name, params in adjustments.items()}
    for name in protocols:
        merged.setdefault(name, {})["post_stimulus_duration"] = tail_ms
    return merged
