"""Actions with permission.

No agent writes anything directly. An agent *requests* a typed action, and
the gateway:

1. validates that the action exists and its parameters have the right types;
2. checks that the agent's policy allows it (and that agents are not paused);
3. checks the agent's budget for the current period;
4. asks a human for approval when the policy's rule says so;
5. records the decision in the event log: executed actions with their
   expected effect, and refusals with their reason.

Every executed action is therefore an event that can be audited, and every
expected effect can later be compared with what really happened.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

from .events import Event, EventLog


@dataclass(frozen=True)
class ActionType:
    name: str
    params: dict[str, type]
    cost: Callable[[dict[str, Any]], float] = lambda p: 0.0
    description: str = ""

    def validate(self, params: dict[str, Any]) -> None:
        missing = set(self.params) - set(params)
        extra = set(params) - set(self.params)
        if missing:
            raise ValueError(f"{self.name}: missing parameters {sorted(missing)}")
        if extra:
            raise ValueError(f"{self.name}: unknown parameters {sorted(extra)}")
        for key, typ in self.params.items():
            value = params[key]
            # bool is a subclass of int in Python; do not let True pass as a number
            if isinstance(value, bool) and typ is not bool:
                raise TypeError(f"{self.name}: {key} must be {typ.__name__}")
            if not isinstance(value, typ):
                raise TypeError(f"{self.name}: {key} must be {typ.__name__}")


@dataclass
class Policy:
    """What one agent may do.

    budget        maximum total cost per period (None = no budget)
    period        length of a budget period, in the log's time units
    needs_approval  rule that returns True when a human must approve
    """

    agent: str
    allowed: set[str]
    budget: float | None = None
    period: float = 30.0
    needs_approval: Callable[[str, dict[str, Any]], bool] = lambda action, params: False


@dataclass
class Decision:
    status: str  # executed | rejected | denied | over_budget | paused
    reason: str = ""
    event: Event | None = None


@dataclass
class ActionGateway:
    log: EventLog
    source: str
    types: dict[str, ActionType] = field(default_factory=dict)
    policies: dict[str, Policy] = field(default_factory=dict)
    approver: Callable[[str, str, dict[str, Any]], bool] = lambda agent, action, params: False
    paused: bool = False
    _spent: dict[tuple[str, int], float] = field(default_factory=dict)

    def register(self, action_type: ActionType) -> None:
        self.types[action_type.name] = action_type

    def set_policy(self, policy: Policy) -> None:
        self.policies[policy.agent] = policy

    def spent(self, agent: str, t: float) -> float:
        p = self.policies[agent]
        return self._spent.get((agent, int(t // p.period)), 0.0)

    def request(
        self,
        t: float,
        agent: str,
        action: str,
        params: dict[str, Any],
        node: str,
        expected_effect: dict[str, Any] | None = None,
        experiment: str | None = None,
    ) -> Decision:
        def refuse(status: str, reason: str) -> Decision:
            self.log.append(t, "action_refused", node, {"agent": agent, "action": action, "params": params, "status": status, "reason": reason}, self.source)
            return Decision(status, reason)

        if self.paused:
            return refuse("paused", "all agents are paused")
        atype = self.types.get(action)
        if atype is None:
            return refuse("rejected", f"unknown action {action!r}")
        try:
            atype.validate(params)
        except (ValueError, TypeError) as exc:
            return refuse("rejected", str(exc))
        policy = self.policies.get(agent)
        if policy is None or action not in policy.allowed:
            return refuse("denied", f"{agent} may not {action}")
        cost = float(atype.cost(params))
        if cost < 0:
            return refuse("rejected", "an action cannot have a negative cost")
        window = (agent, int(t // policy.period))
        if policy.budget is not None and self._spent.get(window, 0.0) + cost > policy.budget:
            return refuse("over_budget", f"{agent} would exceed its budget of {policy.budget}")
        approved_by = None
        if policy.needs_approval(action, params):
            if not self.approver(agent, action, params):
                return refuse("denied", "a human did not approve")
            approved_by = "human"
        ev = self.log.append(
            t,
            "action",
            node,
            {
                "agent": agent,
                "action": action,
                "params": params,
                "cost": cost,
                "expected_effect": expected_effect,
                "experiment": experiment,
                "approved_by": approved_by,
            },
            self.source,
        )
        # spend only once the action is recorded
        self._spent[window] = self._spent.get(window, 0.0) + cost
        return Decision("executed", event=ev)

    def compensate(self, t: float, original: Event, reason: str) -> Event:
        """Undo is never a deletion: it is a new event that compensates the
        original one and says why."""
        if original.kind != "action":
            raise ValueError("only actions can be compensated")
        return self.log.append(
            t, "action_compensated", original.node, {"original_seq": original.seq, "reason": reason}, self.source
        )
