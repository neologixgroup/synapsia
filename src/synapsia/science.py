"""Continuous science.

A hypothesis says: "doing action A changes metric M". The engine tests it
with experiments, measures the effect against the baseline expectation (the
untouched control), and only turns it into a *law* when the effect repeats.

How it decides
--------------
* **Randomised groups, never prices per person.** Units are split at random
  between a control group and one group per hypothesis. Groups never overlap,
  so two experiments cannot contaminate each other through the same unit.
* **Measured against the baseline.** Each unit's outcome is its *residual*:
  observed value minus what its baseline expected.
* **Replication before confirmation.** An effect counts only if it is
  significant, with the same sign, in ``replications`` independent rounds.
* **The engine looks for the condition; it is not told it.** Units carry
  several attributes (for example sector, zone, income pattern). For each
  attribute the engine tests whether the effect differs between its values
  (a heterogeneity test that must also replicate). If one attribute explains
  the difference, the law is written for the values of that attribute where
  the effect holds. If none does, the law is written for everyone, but only if
  the pooled effect replicates.

Effects use a difference of means with a normal-approximation interval, and
replications are pooled by inverse variance. Group sizes below ``min_group``
are not analysed; a hypothesis that never reaches them is closed as
"insufficient".
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Any

from .events import EventLog

ALL = "all"


def _chi2_sf(q: float, df: int) -> float:
    """Survival function of the chi-square distribution (Wilson-Hilferty)."""
    if df <= 0 or q <= 0:
        return 1.0
    z = ((q / df) ** (1 / 3) - (1 - 2 / (9 * df))) / math.sqrt(2 / (9 * df))
    return 0.5 * math.erfc(z / math.sqrt(2))


@dataclass(frozen=True)
class Hypothesis:
    id: str
    action: str
    params: tuple[tuple[str, object], ...]
    metric: str
    description: str

    @property
    def params_dict(self) -> dict:
        return dict(self.params)


@dataclass
class Estimate:
    effect: float
    se: float
    n_treated: int
    n_control: int

    def interval(self, z: float) -> tuple[float, float]:
        return self.effect - z * self.se, self.effect + z * self.se

    def significant(self, z: float) -> bool:
        lo, hi = self.interval(z)
        return lo > 0 or hi < 0


@dataclass
class Law:
    id: str
    says: str
    hypothesis: str
    action: str
    params: dict
    metric: str
    condition: str  # "all" or "attribute=value"
    effect: float
    low: float
    high: float
    rounds: int
    units: int
    status: str  # confirmed

    def applies_to(self, attrs: dict[str, str]) -> bool:
        if self.condition == ALL:
            return True
        key, _, value = self.condition.partition("=")
        return attrs.get(key) == value

    def to_yaml(self) -> str:
        params = ", ".join(f"{k}: {v}" for k, v in self.params.items())
        return (
            f"law: {self.id}\n"
            f"says: \"{self.says}\"\n"
            f"action: {self.action}\n"
            f"params: {{{params}}}\n"
            f"metric: {self.metric}\n"
            f"condition: {self.condition}\n"
            f"evidence: {{rounds: {self.rounds}, units: {self.units}, "
            f"effect: {self.effect:+.2f}, interval: [{self.low:+.2f}, {self.high:+.2f}]}}\n"
            f"status: {self.status}\n"
        )


def _estimate(treated: list[float], control: list[float]) -> Estimate:
    def mv(xs: list[float]) -> tuple[float, float]:
        m = sum(xs) / len(xs)
        v = sum((x - m) ** 2 for x in xs) / (len(xs) - 1)
        return m, v

    mt, vt = mv(treated)
    mc, vc = mv(control)
    se = math.sqrt(vt / len(treated) + vc / len(control)) or 1e-12
    return Estimate(mt - mc, se, len(treated), len(control))


def _pool(ests: list[Estimate]) -> Estimate:
    w = [1 / e.se**2 for e in ests]
    eff = sum(wi * e.effect for wi, e in zip(w, ests)) / sum(w)
    return Estimate(eff, math.sqrt(1 / sum(w)), sum(e.n_treated for e in ests), sum(e.n_control for e in ests))


@dataclass
class ScienceEngine:
    """``attributes`` maps each attribute name to its possible values, e.g.
    {"income": ["payday", "regular"], "sector": [...]}. Every unit must carry
    a value for each attribute."""

    attributes: dict[str, list[str]]
    replications: int = 2
    z: float = 1.96
    heterogeneity_p: float = 0.001
    min_group: int = 30
    log: EventLog | None = None
    source: str | None = None
    hypotheses: dict[str, Hypothesis] = field(default_factory=dict)
    status: dict[str, str] = field(default_factory=dict)  # hypothesis -> testing | done
    rounds: dict[str, list[dict[str, Estimate]]] = field(default_factory=dict)
    laws: dict[str, Law] = field(default_factory=dict)
    verdicts: dict[str, str] = field(default_factory=dict)
    _round: int = 0
    _attrs: dict[str, dict[str, str]] = field(default_factory=dict)
    _outcomes: dict[str, list[tuple[str, float]]] = field(default_factory=dict)

    def _record_event(self, t: float, kind: str, node: str, data: dict[str, Any]) -> None:
        if self.log is not None and self.source is not None:
            self.log.append(t, kind, node, data, self.source)

    def propose(self, h: Hypothesis, t: float = 0.0) -> None:
        self.hypotheses[h.id] = h
        self.status[h.id] = "testing"
        self.rounds[h.id] = []
        self._record_event(t, "hypothesis", f"hypothesis:{h.id}", {"action": h.action, "params": h.params_dict, "metric": h.metric, "description": h.description})

    def active(self) -> list[Hypothesis]:
        return [h for h in self.hypotheses.values() if self.status[h.id] == "testing"]

    # --- one experiment round ---------------------------------------------------

    def assign(self, t: float, units: dict[str, dict[str, str]], rng: random.Random) -> dict[str, str]:
        """Split ``units`` (unit -> attributes) at random into control and one
        arm per active hypothesis, balanced within the first attribute."""
        arms = ["control", *[h.id for h in self.active()]]
        if len(arms) == 1:
            return {}
        first = next(iter(self.attributes))
        assignment: dict[str, str] = {}
        for value in self.attributes[first]:
            members = sorted(u for u, a in units.items() if a[first] == value)
            rng.shuffle(members)
            for i, u in enumerate(members):
                assignment[u] = arms[i % len(arms)]
        self._attrs = {u: dict(units[u]) for u in assignment}
        self._record_event(t, "experiment_round_started", f"round:{self._round + 1}", {"arms": arms, "assignment": assignment, "attributes": self._attrs})
        return assignment

    def record(self, unit: str, arm: str, residual: float) -> None:
        if unit not in self._attrs:
            return
        self._outcomes.setdefault(arm, []).append((unit, residual))

    def close_round(self, t: float) -> None:
        self._round += 1
        control = self._outcomes.get("control", [])
        summary: dict[str, Any] = {}
        for h in self.active():
            treated = self._outcomes.get(h.id, [])
            est: dict[str, Estimate] = {}
            for cond, members in self._conditions():
                tr = [r for u, r in treated if members(u)]
                co = [r for u, r in control if members(u)]
                if len(tr) >= self.min_group and len(co) >= self.min_group:
                    est[cond] = _estimate(tr, co)
            self.rounds[h.id].append(est)
            summary[h.id] = {c: [e.effect, e.se, e.n_treated, e.n_control] for c, e in est.items()}
        self._record_event(t, "experiment_round_closed", f"round:{self._round}", {"results": summary})
        self._outcomes.clear()
        self._attrs = {}
        for h in list(self.active()):
            if len(self.rounds[h.id]) >= self.replications:
                self._decide(h, t)

    def _conditions(self):
        yield ALL, lambda u: True
        for attr, values in self.attributes.items():
            for v in values:
                yield f"{attr}={v}", (lambda u, a=attr, v=v: self._attrs[u][a] == v)

    # --- turning evidence into laws ---------------------------------------

    def _replicates(self, h: Hypothesis, cond: str) -> Estimate | None:
        last = [r.get(cond) for r in self.rounds[h.id][-self.replications :]]
        if any(e is None for e in last):
            return None
        if not all(e.significant(self.z) for e in last):
            return None
        if not (all(e.effect > 0 for e in last) or all(e.effect < 0 for e in last)):
            return None
        return _pool(last)

    def _heterogeneity_p(self, h: Hypothesis, attr: str) -> float:
        """Largest heterogeneity p-value across rounds: the difference between
        groups must show up in every round."""
        worst = 0.0
        for r in self.rounds[h.id][-self.replications :]:
            ests = [r[f"{attr}={v}"] for v in self.attributes[attr] if f"{attr}={v}" in r]
            if len(ests) < 2:
                return 1.0
            w = [1 / e.se**2 for e in ests]
            mean = sum(wi * e.effect for wi, e in zip(w, ests)) / sum(w)
            q = sum(wi * (e.effect - mean) ** 2 for wi, e in zip(w, ests))
            worst = max(worst, _chi2_sf(q, len(ests) - 1))
        return worst

    def _decide(self, h: Hypothesis, t: float) -> None:
        self.status[h.id] = "done"
        if not any(self.rounds[h.id][-self.replications :]):
            self.verdicts[h.id] = "insufficient"
            self._record_event(t, "hypothesis_closed", f"hypothesis:{h.id}", {"verdict": "insufficient"})
            return
        # Which attribute, if any, explains a different effect between groups?
        # Bonferroni across attributes keeps decoy attributes from winning by chance.
        threshold = self.heterogeneity_p / len(self.attributes)
        best_attr, best_p = None, 1.0
        for attr in self.attributes:
            p = self._heterogeneity_p(h, attr)
            if p < threshold and p < best_p:
                best_attr, best_p = attr, p
        conditions = [f"{best_attr}={v}" for v in self.attributes[best_attr]] if best_attr else [ALL]
        made = []
        for cond in conditions:
            pooled = self._replicates(h, cond)
            if pooled is None:
                continue
            lo, hi = pooled.interval(self.z)
            lid = f"{h.id}__{cond.replace('=', '_')}"
            direction = "reduces" if pooled.effect < 0 else "increases"
            law = Law(
                id=lid,
                says=f"{h.description} {direction} {h.metric} by {abs(pooled.effect):.2f} (condition: {cond})",
                hypothesis=h.id,
                action=h.action,
                params=h.params_dict,
                metric=h.metric,
                condition=cond,
                effect=pooled.effect,
                low=lo,
                high=hi,
                rounds=self.replications,
                units=pooled.n_treated,
                status="confirmed",
            )
            self.laws[lid] = law
            made.append(lid)
            self._record_event(t, "law_confirmed", f"law:{lid}", dict(law.__dict__))
        self.verdicts[h.id] = "confirmed" if made else "discarded"
        self._record_event(
            t,
            "hypothesis_closed",
            f"hypothesis:{h.id}",
            {"verdict": self.verdicts[h.id], "explained_by": best_attr, "heterogeneity_p": best_p, "laws": made},
        )

    def confirmed(self) -> list[Law]:
        return [l for l in self.laws.values() if l.status == "confirmed"]
