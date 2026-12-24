"""Independent spike count for tests of spike detection."""

import numpy as np


def upward_crossings(voltage: np.ndarray, level: float = 0.0) -> int:
    """Count the samples at which the voltage rises through a level.

    Args:
        voltage: Voltage of one sweep (mV).
        level: Level to cross (mV).

    Returns:
        The number of upward crossings.
    """
    return int(np.sum((voltage[:-1] < level) & (voltage[1:] >= level)))
