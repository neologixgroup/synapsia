"""The graph of nodes and connections, and how surprise travels through it.

When a node is surprised in a risky direction, part of that surprise is
passed to its neighbours as *pressure*: they become a little more alert
before anything has happened to them. ``spread`` gives the damped share each
node would receive, reaching every node once by its shortest path, so a
surprise cannot echo in a cycle. The core uses direct connections for
single hops and treats group nodes separately (see ``core._propagate``).

Version 0.1 propagates along declared connections with fixed weights.
Learned connection strengths (connections that start as suspicions and are
promoted to laws once tested) are planned for a later version.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field


@dataclass
class Graph:
    edges: dict[str, dict[str, float]] = field(default_factory=lambda: defaultdict(dict))

    def connect(self, a: str, b: str, weight: float = 1.0, symmetric: bool = True) -> None:
        if not 0.0 <= weight <= 1.0:
            raise ValueError("weight must be between 0 and 1")
        self.edges[a][b] = weight
        if symmetric:
            self.edges[b][a] = weight

    def neighbours(self, node: str) -> dict[str, float]:
        return self.edges.get(node, {})

    def spread(self, source: str, amount: float, damping: float = 0.5, max_hops: int = 2) -> dict[str, float]:
        """Return the pressure each reachable node receives from ``source``.

        Breadth-first, each node is reached once by its shortest path, so
        cycles cannot amplify the signal.
        """
        received: dict[str, float] = {}
        frontier = {source: amount}
        seen = {source}
        for _ in range(max_hops):
            nxt: dict[str, float] = {}
            for node, value in frontier.items():
                for nb, w in self.neighbours(node).items():
                    if nb in seen:
                        continue
                    nxt[nb] = nxt.get(nb, 0.0) + value * w * damping
            for nb, v in nxt.items():
                seen.add(nb)
                received[nb] = received.get(nb, 0.0) + v
            frontier = nxt
            if not frontier:
                break
        return received
