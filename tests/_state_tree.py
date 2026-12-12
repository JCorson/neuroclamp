"""One real instance of each UI substate, for tests that drive state handlers.

Reflex resolves ``await self.get_state(OtherState)`` to the one instance of
``OtherState`` in the user's session.  :class:`StateTree` stands in for that
session: it holds a real instance of every substate, and
:func:`patch_get_state` makes ``get_state`` return them.  Handlers therefore
read and write real collaborators, so a test sees what a handler actually
does to the rest of the app.  Asking for a substate the tree does not hold
fails loudly instead of returning a stand-in that accepts any call.

Import this module only from tests that already require Reflex.
"""

import os
from collections.abc import Generator
from contextlib import ExitStack, contextmanager
from typing import Any
from unittest.mock import patch

# Reflex's State.__init__ permits bare instantiation outside a live app only
# when PYTEST_CURRENT_TEST is set; set it before the state classes load.
os.environ.setdefault("PYTEST_CURRENT_TEST", "tests/_state_tree.py::setup")

from neuroclamp_ui.state import SimulationState  # noqa: E402
from neuroclamp_ui.state.analysis import AnalysisState  # noqa: E402
from neuroclamp_ui.state.help import HelpState  # noqa: E402
from neuroclamp_ui.state.log import LogState  # noqa: E402
from neuroclamp_ui.state.neuron import NeuronState  # noqa: E402
from neuroclamp_ui.state.protocol import ProtocolState  # noqa: E402
from neuroclamp_ui.state.visibility import VisibilityState  # noqa: E402

#: Every substate class of the app.
STATE_CLASSES: tuple[type, ...] = (
    SimulationState,
    NeuronState,
    ProtocolState,
    AnalysisState,
    VisibilityState,
    LogState,
    HelpState,
)


def new_state(cls: type) -> Any:
    """Return a fresh substate with its default values.

    ``_reflex_internal_init=True`` is the flag Reflex itself passes to skip
    its check for a running app.  If a Reflex upgrade breaks this, search the
    Reflex source for the new bypass.

    Args:
        cls: A substate class.

    Returns:
        A new instance of *cls*.
    """
    return cls(_reflex_internal_init=True)


class StateTree:
    """A session's substates: one real instance of each.

    Attributes:
        sim: Simulation substate.
        neuron: Neuron substate.
        protocol: Protocol substate.
        analysis: Analysis substate.
        visibility: Visibility substate.
        log: Log substate.
    """

    def __init__(self, *instances: Any) -> None:
        """Create fresh substates, using *instances* for their classes.

        Args:
            *instances: Substates a test has already set up; the tree holds
                them in place of fresh ones.

        Raises:
            TypeError: If an instance is not of a substate class, or two are
                of the same class.
        """
        given: dict[type, Any] = {}
        for instance in instances:
            cls = type(instance)
            if cls not in STATE_CLASSES:
                raise TypeError(f"{cls.__name__} is not a substate class")
            if cls in given:
                raise TypeError(f"two {cls.__name__} instances given")
            given[cls] = instance
        self._states = {cls: given.get(cls) or new_state(cls) for cls in STATE_CLASSES}
        self.sim: SimulationState = self._states[SimulationState]
        self.neuron: NeuronState = self._states[NeuronState]
        self.protocol: ProtocolState = self._states[ProtocolState]
        self.analysis: AnalysisState = self._states[AnalysisState]
        self.visibility: VisibilityState = self._states[VisibilityState]
        self.log: LogState = self._states[LogState]

    def get(self, cls: type) -> Any:
        """Return the tree's instance of *cls*, as ``get_state`` would.

        Args:
            cls: The requested substate class.

        Returns:
            The instance of *cls*.

        Raises:
            LookupError: If *cls* is not a substate class of the app.
        """
        try:
            return self._states[cls]
        except KeyError:
            raise LookupError(f"no {cls.__name__} in the state tree") from None


@contextmanager
def patch_get_state(tree: StateTree) -> Generator[StateTree]:
    """Make every substate's ``get_state`` resolve within *tree*.

    Args:
        tree: The substates to return.

    Yields:
        *tree*.
    """

    async def get_state(_self: object, cls: type) -> Any:
        """Return *tree*'s instance of *cls*.

        Args:
            _self: The substate whose handler asked.
            cls: The requested substate class.

        Returns:
            The instance of *cls*.
        """
        return tree.get(cls)

    with ExitStack() as stack:
        for cls in STATE_CLASSES:
            stack.enter_context(patch.object(cls, "get_state", new=get_state))
        yield tree


@contextmanager
def session(*instances: Any) -> Generator[StateTree]:
    """Run handlers against a state tree holding *instances*.

    Args:
        *instances: Substates a test has already set up; every other
            substate is fresh.

    Yields:
        The tree, for access to the substates the test did not pass in.
    """
    with patch_get_state(StateTree(*instances)) as tree:
        yield tree
