"""SynapsIA: a network core that expects, notices, and finds causes.

The engine keeps a living expectation for every node of a network, raises
an alert when something deviates from it (including when something that
should happen does not), and tests hypotheses with safe experiments until
they become readable, auditable laws.
"""

from .actions import ActionGateway, ActionType, Decision, Policy
from .core import Alert, MetricSpec, SynapsIANetworkCore
from .events import Event, EventLog, TamperError
from .expectations import Estimator, Expectation, PriorPool
from .graph import Graph
from .science import Hypothesis, Law, ScienceEngine

__version__ = "0.1.0"

__all__ = [
    "ActionGateway", "ActionType", "Alert", "Decision", "Estimator", "Event", "EventLog",
    "Expectation", "Graph", "Hypothesis", "Law", "MetricSpec", "Policy", "PriorPool",
    "ScienceEngine", "SynapsIANetworkCore", "TamperError",
]
