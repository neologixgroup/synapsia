"""SynapsIANetworkCore: the engine that ties the pieces together.

Flow of a fact:

1. the fact is appended to the exact memory (the signed event log);
2. it is compared with the node's alert expectation -> surprise;
3. the node's baseline learns from it, unless it happened under an
   intervention;
4. risky surprise accumulates in the node's *risk score* and part of it is
   spread to connected nodes as pressure;
5. when a risk score crosses the alert threshold, an alert is raised with the
   reasons that built it.

Facts that are *expected* (a payment due on a date) are registered with
``expect``. Every ``tick`` checks them: if one is late beyond what is normal
for that node, the absence itself produces surprise.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .events import EventLog
from .expectations import Estimator, Expectation, PriorPool
from .graph import Graph


@dataclass
class Alert:
    t: float
    node: str
    score: float
    reasons: dict[str, float]

    def top_reason(self) -> str:
        return max(self.reasons, key=self.reasons.get) if self.reasons else "unknown"


@dataclass
class _Pending:
    node: str
    metric: str
    ref_t: float
    group: str
    data: dict[str, Any]


@dataclass
class MetricSpec:
    """How a metric is read. ``risky_sign`` is +1 when higher is worse
    (days late) and -1 when lower is worse (share of the amount paid)."""

    name: str
    prior_mean: float
    prior_var: float
    risky_sign: int = 1
    decay: float = 0.9
    min_var: float = 1e-6  # no node is ever "perfectly regular"


@dataclass
class SynapsIANetworkCore:
    log: EventLog
    source: str
    graph: Graph = field(default_factory=Graph)
    z_floor: float = 1.5  # surprise below this is ordinary noise
    risk_decay: float = 0.97  # per tick
    alert_threshold: float = 6.0
    spread_share: float = 0.6  # how much of a node's risky surprise is spread
    propagate: bool = True
    metrics: dict[str, MetricSpec] = field(default_factory=dict)
    pools: dict[str, PriorPool] = field(default_factory=dict)
    expectations: dict[tuple[str, str], Expectation] = field(default_factory=dict)
    risk: dict[str, float] = field(default_factory=dict)
    reasons: dict[str, dict[str, float]] = field(default_factory=dict)
    alerts: list[Alert] = field(default_factory=list)
    _open_alert: set[str] = field(default_factory=set)
    _pending: dict[str, _Pending] = field(default_factory=dict)
    _signal: dict[str, dict[str, float]] = field(default_factory=dict)
    _groups: dict[str, Estimator] = field(default_factory=dict)
    group_warmup: int = 30
    _members: dict[str, dict[str, float]] = field(default_factory=dict)
    _members_size: int = -1
    _group_surprised: set[str] = field(default_factory=set)

    # --- setup ----------------------------------------------------------------

    def define_metric(self, spec: MetricSpec) -> None:
        self.metrics[spec.name] = spec
        self.pools[spec.name] = PriorPool(spec.prior_mean, spec.prior_var)

    def expectation(self, node: str, metric: str, group: str) -> Expectation:
        key = (node, metric)
        if key not in self.expectations:
            spec = self.metrics[metric]
            mean, var = self.pools[metric].prior(group)
            self.expectations[key] = Expectation(Estimator(mean, max(var, spec.min_var), decay=spec.decay, min_var=spec.min_var))
        return self.expectations[key]

    # --- facts ------------------------------------------------------------------

    def observe(
        self,
        t: float,
        node: str,
        metric: str,
        value: float,
        group: str,
        kind: str,
        data: dict[str, Any] | None = None,
        intervened: bool = False,
    ) -> float:
        """Record a fact and return its signed surprise."""
        spec = self.metrics[metric]
        exp = self.expectation(node, metric, group)
        surprise = exp.surprise(value)
        # what was expected is logged with the fact, so any later claim about
        # "expected vs observed" can be checked against the log itself
        self.log.append(
            t, kind, node,
            {**(data or {}), metric: value, "expected": round(exp.alert_mean, 4), "intervened": intervened},
            self.source,
        )
        exp.observe(value, intervened)
        if not intervened:
            self.pools[metric].observe(group, value - exp.law_offset)
        risky = spec.risky_sign * surprise - self.z_floor
        if risky > 0:
            self._add_signal(node, f"surprise:{metric}", risky)
        return surprise

    def expect(self, key: str, node: str, metric: str, ref_t: float, group: str, data: dict[str, Any] | None = None) -> None:
        """Register a fact that should happen around ``ref_t``."""
        self._pending[key] = _Pending(node, metric, ref_t, group, data or {})

    def fulfil(self, key: str, t: float, kind: str, data: dict[str, Any] | None = None, intervened: bool = False) -> float:
        """An expected fact arrived. Its metric is how late it came."""
        p = self._pending.pop(key)
        return self.observe(t, p.node, p.metric, t - p.ref_t, p.group, kind, {**p.data, **(data or {})}, intervened)

    def cancel(self, key: str) -> None:
        self._pending.pop(key, None)

    def pending_for(self, node: str) -> list[str]:
        return [k for k, p in self._pending.items() if p.node == node]

    # --- time -------------------------------------------------------------------

    def tick(self, t: float) -> list[Alert]:
        """Advance one step: absences, propagation, decay, alerts."""
        for p in self._pending.values():
            elapsed = t - p.ref_t
            if elapsed <= 0:
                continue
            exp = self.expectation(p.node, p.metric, p.group)
            z = exp.absence_surprise(elapsed) - self.z_floor
            if z > 0:
                # absence keeps adding pressure, but at a bounded rate
                self._add_signal(p.node, f"absence:{p.metric}", min(z, 3.0) * 0.25)

        signals, self._signal = self._signal, {}
        if self.propagate:
            self._propagate(t, signals)

        for node in list(self.risk):
            self.risk[node] *= self.risk_decay
            r = self.reasons[node]
            for k in r:
                r[k] *= self.risk_decay
        for node, parts in signals.items():
            self.risk[node] = self.risk.get(node, 0.0) + sum(parts.values())
            r = self.reasons.setdefault(node, {})
            for k, v in parts.items():
                r[k] = r.get(k, 0.0) + v

        new = []
        for node, score in self.risk.items():
            if node in self._open_alert:
                if score < self.alert_threshold / 2:
                    self._open_alert.discard(node)
                    self.log.append(t, "alert_closed", node, {"score": round(score, 4)}, self.source)
                continue
            if score >= self.alert_threshold and not node.startswith("group:"):
                a = Alert(t, node, score, dict(self.reasons.get(node, {})))
                self.alerts.append(a)
                self.log.append(t, "alert", node, {"score": round(score, 4), "reasons": {k: round(v, 4) for k, v in a.reasons.items()}}, self.source)
                self._open_alert.add(node)
                new.append(a)
        return new

    def _propagate(self, t: float, signals: dict[str, dict[str, float]]) -> None:
        """Spread risky surprise to connected nodes.

        Direct connections pass a damped share of a node's signal to its
        neighbours. Group nodes (``group:...``, such as a sector or a zone)
        are nodes with their own expectation: every tick they measure the
        average signal of their members and compare it with what is normal
        for the group. Only a *surprising* group passes pressure to its
        members. Everyday noise spread over hundreds of members therefore
        cancels out, while a shock that hits many members at once does not.
        """
        incoming: dict[str, dict[str, float]] = {}
        totals = {node: sum(parts.values()) for node, parts in signals.items()}
        group_sum: dict[str, float] = {}
        for node, total in totals.items():
            for nb, w in self.graph.neighbours(node).items():
                if nb.startswith("group:"):
                    group_sum[nb] = group_sum.get(nb, 0.0) + total * w
                elif not node.startswith("group:"):
                    v = total * self.spread_share * w * 0.5
                    incoming.setdefault(nb, {})
                    incoming[nb]["propagated:" + node] = incoming[nb].get("propagated:" + node, 0.0) + v
        for group, members in self._group_members().items():
            value = group_sum.get(group, 0.0) / max(len(members), 1)
            est = self._groups.get(group)
            if est is None:
                est = self._groups[group] = Estimator(0.0, 1e-4, weight=1.0, decay=0.98, min_var=1e-4)
            z = est.z(value)
            ready = est.n >= self.group_warmup
            normal = est.mean
            est.update(value)
            excess = z - self.z_floor - 1.0
            if ready:
                self._log_group_state(t, group, excess > 0, z, value, normal)
            if ready and excess > 0:
                push = min(excess, 5.0) * self.spread_share * 0.5
                for m, w in members.items():
                    incoming.setdefault(m, {})
                    incoming[m]["propagated:" + group] = incoming[m].get("propagated:" + group, 0.0) + push * w
        for node, parts in incoming.items():
            target = signals.setdefault(node, {})
            for k, v in parts.items():
                target[k] = target.get(k, 0.0) + v

    def _log_group_state(self, t: float, group: str, surprised: bool, z: float, value: float, normal: float) -> None:
        """Log when a whole group starts or stops deviating from what is
        normal for it. Only the changes are logged, not every tick."""
        if surprised and group not in self._group_surprised:
            self._group_surprised.add(group)
            self.log.append(t, "group_surprise", group, {"z": round(z, 3), "signal": round(value, 5), "normal": round(normal, 5)}, self.source)
        elif not surprised and group in self._group_surprised:
            self._group_surprised.discard(group)
            self.log.append(t, "group_settled", group, {"z": round(z, 3)}, self.source)

    def _group_members(self) -> dict[str, dict[str, float]]:
        size = hash(tuple(sorted((a, b, w) for a, nbs in self.graph.edges.items() for b, w in nbs.items())))
        if size != self._members_size:
            self._members = {n: dict(nbs) for n, nbs in self.graph.edges.items() if n.startswith("group:")}
            self._members_size = size
        return self._members

    def _add_signal(self, node: str, reason: str, value: float) -> None:
        parts = self._signal.setdefault(node, {})
        parts[reason] = parts.get(reason, 0.0) + value

    @property
    def alerting(self) -> frozenset[str]:
        """Nodes with an alert currently open."""
        return frozenset(self._open_alert)

    # --- laws -------------------------------------------------------------------

    def apply_law(self, node: str, metric: str, group: str, law_id: str, effect: float) -> None:
        """A confirmed law is being applied to ``node``: its alert expectation
        moves by the law's effect, so the expected change no longer looks
        like a surprise. Several laws add up. The baseline is untouched."""
        self.expectation(node, metric, group).offsets[law_id] = effect

    def remove_law(self, node: str, metric: str, group: str, law_id: str) -> None:
        self.expectation(node, metric, group).offsets.pop(law_id, None)
