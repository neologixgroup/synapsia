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
from .findings import Finding
from .narrate import Narrator, Vocabulary
from .graph import Graph
from .science import Hypothesis, Law, ScienceEngine
from .verify import Gate, Statement, check

__version__ = "0.2.0"

__all__ = [
    "ActionGateway", "ActionType", "Alert", "Decision", "Estimator", "Event", "EventLog",
    "Expectation", "Finding", "Gate", "Graph", "Hypothesis", "Law", "MetricSpec", "Narrator", "Policy",
    "PriorPool", "ScienceEngine", "Statement", "SynapsIANetworkCore", "TamperError", "Vocabulary", "check",
]
