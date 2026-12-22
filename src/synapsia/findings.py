"""Findings: what the engine can claim, each with the events that prove it.

A finding is structured, not prose: a kind, the facts an agent may cite and
the sequence numbers of the log events that back them. Interfaces turn
findings into language (see :mod:`synapsia.narrate`) and the confidence layer
(:mod:`synapsia.verify`) checks that every number they say comes from here.

Most findings are read straight from the signed log, so anyone holding the
log can recompute them. Some facts cannot be in the log, such as how a
detector scored against a simulator's hidden truth; those findings say so in
``source``.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass, field
from typing import Any

from .events import EventLog, TamperError
from .graph import Graph

LOG = "log"  # recomputable from the signed log


@dataclass(frozen=True)
class Finding:
    id: str
    kind: str
    facts: dict[str, Any]
    evidence: tuple[int, ...] = ()
    source: str = LOG
    detail: dict[str, Any] = field(default_factory=dict)  # for display; never cited

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["evidence"] = list(self.evidence)
        return d


def integrity(log: EventLog, head: tuple[int, str] | None = None) -> Finding:
    """Whether the whole chain verifies, and how long it is."""
    head = head or log.head()
    try:
        log.verify(head)
        ok, problem = True, ""
    except TamperError as exc:
        ok, problem = False, str(exc)
    return Finding(
        "integrity",
        "integrity",
        {"events": len(log), "intact": ok},
        evidence=(len(log) - 1,) if len(log) else (),
        detail={"head": head[1], "problem": problem},
    )


def laws(log: EventLog) -> list[Finding]:
    """Every confirmed law, with the experiment rounds and the decision that
    produced it as evidence."""
    rounds = [e.seq for e in log if e.kind in ("experiment_round_started", "experiment_round_closed")]
    closed = {e.node: e.seq for e in log if e.kind == "hypothesis_closed"}
    out = []
    for e in log:
        if e.kind != "law_confirmed":
            continue
        d = e.data
        facts = {k: d[k] for k in ("effect", "low", "high", "rounds", "units") if k in d}
        facts.update({k: d[k] for k in ("hypothesis", "condition", "metric") if k in d})
        evidence = (*rounds, e.seq, closed.get(f"hypothesis:{d.get('hypothesis')}", e.seq))
        out.append(Finding(f"law:{d['id']}", "law", facts, tuple(sorted(set(evidence))), detail={"params": d.get("params", {})}))
    return out


def discarded(log: EventLog) -> Finding | None:
    """Hypotheses that were tested and did not hold."""
    gone = [e for e in log if e.kind == "hypothesis_closed" and e.data.get("verdict") in ("discarded", "insufficient")]
    if not gone:
        return None
    return Finding(
        "discarded",
        "discarded",
        {"count": len(gone), "hypotheses": [e.node.split(":", 1)[1] for e in gone]},
        tuple(e.seq for e in gone),
    )


def group_status(log: EventLog, graph: Graph, outcome_kind: str | None = None, evidence_cap: int = 60) -> list[Finding]:
    """For every group node (``group:...``): how many of its members were
    alerted compared with the group's share of the network, when the group as
    a whole first deviated from its own expectation (``group_surprise``
    events) and, if ``outcome_kind`` names an event kind (such as
    ``"default"``), how many of those outcomes fell in the group.

    ``z`` measures how far the group's alerts are from what its size alone
    would give (a binomial approximation): around 0 is ordinary, 3 or more is
    hard to explain by chance.
    """
    groups = {g: set(m) for g, m in graph.edges.items() if g.startswith("group:")}
    nodes = {n for n in graph.edges if not n.startswith("group:")}
    if not groups or not nodes:
        return []
    alerted_first: dict[str, int] = {}
    surprises: dict[str, list[int]] = defaultdict(list)
    settled: dict[str, list[int]] = defaultdict(list)
    outcomes: dict[str, int] = {}
    for e in log:
        if e.kind == "alert" and e.node not in alerted_first:
            alerted_first[e.node] = e.seq
        elif e.kind == "group_surprise":
            surprises[e.node].append(e.seq)
        elif e.kind == "group_settled":
            settled[e.node].append(e.seq)
        elif outcome_kind and e.kind == outcome_kind:
            outcomes.setdefault(e.node, e.seq)
    total = len(alerted_first)
    last_t = log[len(log) - 1].t if len(log) else 0.0
    out = []
    for g, members in sorted(groups.items()):
        inside = [n for n in members if n in alerted_first]
        share_members = len(members) / len(nodes)
        expected = total * share_members
        sd = (expected * (1 - share_members)) ** 0.5
        s_t = [log[i].t for i in surprises[g]]
        e_t = [log[i].t for i in settled[g]]
        days = sum((e_t[i] if i < len(e_t) else last_t) - s for i, s in enumerate(s_t))
        facts: dict[str, Any] = {
            "group": g,
            "members": len(members),
            "share_members": round(share_members, 4),
            "alerted": len(inside),
            "alerted_total": total,
            "share_alerted": round(len(inside) / total, 4) if total else 0.0,
            "lift": round(len(inside) / expected, 2) if expected else 0.0,
            "z": round((len(inside) - expected) / sd, 1) if sd else 0.0,
            "group_deviated_first_day": int(s_t[0]) if s_t else None,
            "group_deviated_days": int(days),
        }
        if outcome_kind:
            facts["outcomes"] = sum(1 for n in members if n in outcomes)
            facts["outcomes_total"] = len(outcomes)
        alert_seqs = sorted(alerted_first[n] for n in inside)
        evidence = tuple(sorted(set(surprises[g] + alert_seqs[:evidence_cap])))
        out.append(Finding(f"status:{g}", "group_status", facts, evidence, detail={"alert_seqs": alert_seqs}))
    return out


def group_concentration(
    log: EventLog,
    graph: Graph,
    outcome_kind: str | None = None,
    min_lift: float = 1.5,
    min_z: float = 3.0,
    min_alerted: int = 10,
) -> list[Finding]:
    """Groups where alerts pile up far beyond the group's share of the
    network: at least ``min_lift`` times what its size would give, and hard
    to explain by chance (``z`` of at least ``min_z``)."""
    out = []
    for f in group_status(log, graph, outcome_kind):
        x = f.facts
        if x["alerted"] >= min_alerted and x["lift"] >= min_lift and x["z"] >= min_z:
            out.append(Finding(f"concentration:{x['group']}", "group_concentration", x, f.evidence, detail=f.detail))
    out.sort(key=lambda f: -f.facts["z"])
    return out


def collect(log: EventLog, graph: Graph | None = None, outcome_kind: str | None = None) -> list[Finding]:
    """Every finding the log supports, most important first within each kind."""
    found = [integrity(log)]
    if graph is not None:
        found += group_concentration(log, graph, outcome_kind)
    found += laws(log)
    d = discarded(log)
    if d:
        found.append(d)
    return found
