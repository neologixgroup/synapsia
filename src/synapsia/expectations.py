"""Living expectations.

Every node keeps, for each metric, an estimate of what it expects: a centre
and a spread. When a fact arrives it is compared with that expectation and
the difference, measured in standard deviations, is the *surprise*.

Two expectations exist per node and metric:

* the **baseline** learns only from facts that happened without any
  intervention. It is the control group: "what would have happened if we had
  done nothing".
* the **alert** expectation is the baseline plus the effect of every
  confirmed law that is currently being applied to the node. It is what the
  node expects today, and it is what alerts are measured against.

Keeping them apart stops the system from confirming its own laws: an
experiment is always measured against a baseline that no law has touched.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field


@dataclass
class Estimator:
    """Exponentially weighted mean and variance with a prior.

    ``prior_weight`` acts as a number of pseudo-observations: a new node starts
    from the prior (for example, the average of similar nodes) and moves away
    from it as its own facts accumulate. ``decay`` (0..1) controls memory:
    0.98 means an observation 35 steps old weighs about half as much.
    """

    mean: float
    var: float
    weight: float = 3.0
    decay: float = 0.98
    min_var: float = 1e-6
    n: int = 0
    _s: float = field(init=False)

    def __post_init__(self) -> None:
        self._s = self.var * self.weight

    def update(self, x: float) -> None:
        w = self.decay * self.weight + 1.0
        delta = x - self.mean
        self.mean += delta / w
        self._s = self.decay * self._s + delta * (x - self.mean)
        self.weight = w
        self.var = max(self._s / self.weight, self.min_var)
        self.n += 1

    @property
    def sd(self) -> float:
        return math.sqrt(self.var)

    def z(self, x: float) -> float:
        """Signed surprise of ``x`` in standard deviations."""
        return (x - self.mean) / self.sd

    def copy(self) -> "Estimator":
        e = Estimator(self.mean, self.var, self.weight, self.decay, self.min_var, self.n)
        e._s = self._s
        return e


@dataclass
class Expectation:
    """The pair of expectations for one node and one metric."""

    baseline: Estimator
    offsets: dict[str, float] = field(default_factory=dict)  # law id -> effect

    @property
    def law_offset(self) -> float:
        """Summed effect of every confirmed law currently applied."""
        return sum(self.offsets.values())

    def observe(self, x: float, intervened: bool) -> None:
        """Teach the baseline. Facts produced under an experiment are skipped.
        Facts produced while laws are applied are corrected by the laws'
        effect first, so the baseline keeps meaning "without intervention"
        and keeps learning."""
        if intervened:
            return
        self.baseline.update(x - self.law_offset)

    @property
    def alert_mean(self) -> float:
        return self.baseline.mean + self.law_offset

    def surprise(self, x: float) -> float:
        """Signed surprise against the alert expectation."""
        return (x - self.alert_mean) / self.baseline.sd

    def residual(self, x: float) -> float:
        """Difference from the baseline: the measure experiments use."""
        return x - self.baseline.mean

    def absence_surprise(self, elapsed: float) -> float:
        """Surprise caused by something that has *not* happened yet.

        ``elapsed`` is how far past its reference point an expected fact is
        (for example, days since a payment was due). While it is inside the
        usual range the surprise is zero; beyond it, it grows with every
        step, even though no new fact arrived.
        """
        z = (elapsed - self.alert_mean) / self.baseline.sd
        return max(0.0, z)


@dataclass
class PriorPool:
    """Cold start from similar nodes.

    Version 0.1 groups nodes by a declared key (for example, a sector) and
    pools what the group has seen. The neural memory planned for later
    versions will replace the declared key with learned similarity.
    """

    default_mean: float
    default_var: float
    decay: float = 0.995
    groups: dict[str, Estimator] = field(default_factory=dict)

    def observe(self, group: str, x: float) -> None:
        if group not in self.groups:
            self.groups[group] = Estimator(self.default_mean, self.default_var, decay=self.decay)
        self.groups[group].update(x)

    def prior(self, group: str) -> tuple[float, float]:
        g = self.groups.get(group)
        if g is None or g.n < 20:
            return self.default_mean, self.default_var
        return g.mean, g.var
