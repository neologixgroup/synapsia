"""Run SynapsIA on the synthetic fintech and score it against the hidden truth.

Two questions are scored:

1. **Detection.** Does SynapsIA see a default coming earlier than the usual
   collections rules ("flag at k days past due"), and how many false alarms
   does it raise?
2. **Discovery.** Of three reminder hypotheses, does continuous science
   confirm the one that works, find the condition under which it works by
   itself (among real and decoy attributes), and avoid false laws?

How detection is scored (the same way for every method)
-------------------------------------------------------
Each method produces *episodes*: an alert that opens and later closes (for
SynapsIA, when the risk score falls back; for a rule, when the borrower is no
longer k days past due). A default is *caught* if an episode was open when it
happened; the *lead* is how long that episode had been open. An episode is a
*hit* if a default happens while it is open, and a *false alarm* otherwise.
Only episodes that started early enough for their outcome to be known are
counted in precision.
"""

from __future__ import annotations

import random
import statistics
from dataclasses import dataclass, field
from typing import Any

from ..actions import ActionGateway, ActionType, Policy
from ..core import MetricSpec, SynapsIANetworkCore
from ..events import EventLog
from ..graph import Graph
from ..science import Hypothesis, ScienceEngine
from .fintech import SECTORS, FintechWorld, Installment, true_effect

HYPOTHESES = [
    Hypothesis("reminder_2d_before", "send_reminder", (("when", "2_days_before"),), "days_late", "A reminder 2 days before the due date"),
    Hypothesis("reminder_same_day", "send_reminder", (("when", "due_day"),), "days_late", "A reminder on the due date"),
    Hypothesis("friendly_tone", "send_reminder", (("when", "due_day_friendly"),), "days_late", "A friendly-tone reminder"),
]
WHEN = {h.id: dict(h.params)["when"] for h in HYPOTHESES}
REMIND_BEFORE = {"reminder_2d_before": 2, "reminder_same_day": 0, "friendly_tone": 0}

# Attributes the science engine may use to explain an effect. "coin" is a
# decoy with no relation to anything; sector matters for the shock but not for
# reminders. The engine is not told which one matters.
ATTRIBUTES = {
    "income": ["payday", "regular"],
    "sector": SECTORS,
    "coin": ["heads", "tails"],
}

ROUNDS = [(30, 60, 80), (88, 118, 138)]  # (dues from, dues until, close on)
APPLY_FROM = 138
PLAN_AHEAD = 5  # installments are planned this many days before they fall due


@dataclass
class Config:
    seed: int = 0
    n: int = 2000
    days: int = 240
    propagate: bool = True
    # tuned on seed 0 only; the benchmark reports seeds 1-10
    alert_threshold: float = 20.0
    risk_decay: float = 0.98
    z_floor: float = 1.0
    rules: tuple[int, ...] = (10, 15, 20, 30)
    cure_days: int = 30  # also score each rule with a 30-day cure period
    # hidden truth of the world; the benchmark keeps the defaults
    shock_sector: str = "transport"
    shock_day: int = 100


@dataclass
class Result:
    config: Config
    detection: dict[str, dict[str, Any]] = field(default_factory=dict)
    laws: list[dict[str, Any]] = field(default_factory=list)
    verdicts: dict[str, str] = field(default_factory=dict)
    correct_law: bool = False
    false_laws: int = 0
    wrong_condition_laws: int = 0
    realized_effect: float | None = None  # what the true law really did, on average
    events: int = 0
    chain_ok: bool = False
    # kept for explanation (findings, the demo); not part of the score
    log: EventLog | None = field(default=None, repr=False, compare=False)
    graph: Graph | None = field(default=None, repr=False, compare=False)
    world: FintechWorld | None = field(default=None, repr=False, compare=False)


class Episodes:
    """Open/close tracking for one detection method. ``cure_days`` keeps an
    episode open until the condition has been false for that many days, the
    way collections teams usually wait for a cure period."""

    def __init__(self, cure_days: int = 0) -> None:
        self.cure_days = cure_days
        self.last_true: dict[int, int] = {}
        self.open: dict[int, int] = {}
        self.done: list[tuple[int, int, bool]] = []  # (borrower, start, hit)
        self.caught: dict[int, int] = {}  # borrower -> lead

    def set(self, bid: int, active: bool, t: int) -> None:
        if active:
            self.last_true[bid] = t
        elif bid in self.last_true and t - self.last_true[bid] < self.cure_days:
            active = True
        if active and bid not in self.open:
            self.open[bid] = t
        elif not active and bid in self.open:
            self.done.append((bid, self.open.pop(bid), False))

    def default(self, bid: int, t: int) -> None:
        if bid in self.open:
            start = self.open.pop(bid)
            self.caught[bid] = t - start
            self.done.append((bid, start, True))

    def finish(self) -> None:
        for bid, start in self.open.items():
            self.done.append((bid, start, False))
        self.open = {}


def attributes_of(b) -> dict[str, str]:
    return {"income": b.segment, "sector": b.sector, "coin": "heads" if b.id % 2 else "tails"}


def run(cfg: Config) -> Result:
    world = FintechWorld(seed=cfg.seed, n=cfg.n, days=cfg.days, shock_day=cfg.shock_day, shock_sector=cfg.shock_sector)
    rng = random.Random(cfg.seed + 10_000)

    log = EventLog()
    for src in ("operator", "gateway", "science"):
        log.register_source(src, f"{src}-key-{cfg.seed}".encode())

    graph = Graph()
    for b in world.borrowers:
        graph.connect(b.node, f"group:zone:{b.zone}", 0.3)
        graph.connect(b.node, f"group:sector:{b.sector}", 0.3)

    core = SynapsIANetworkCore(
        log, "operator", graph, propagate=cfg.propagate, alert_threshold=cfg.alert_threshold,
        risk_decay=cfg.risk_decay, z_floor=cfg.z_floor,
    )
    core.define_metric(MetricSpec("days_late", prior_mean=1.0, prior_var=9.0, risky_sign=1, min_var=1.0))
    core.define_metric(MetricSpec("paid_ratio", prior_mean=1.0, prior_var=0.01, risky_sign=-1, min_var=0.0025))

    gateway = ActionGateway(log, "gateway")
    gateway.register(ActionType("send_reminder", {"when": str}, cost=lambda p: 0.01))
    gateway.set_policy(Policy("collections", {"send_reminder"}, budget=100.0, period=30))

    science = ScienceEngine(attributes=ATTRIBUTES, log=log, source="science")
    for h in HYPOTHESES:
        science.propose(h)

    by_id = {b.id: b for b in world.borrowers}
    attrs = {b.id: attributes_of(b) for b in world.borrowers}
    open_dues: dict[int, dict[str, int]] = {b.id: {} for b in world.borrowers}
    remind_on: dict[int, list[Installment]] = {}
    pay_on: dict[int, list[Installment]] = {}
    arms: dict[str, str] = {}
    round_idx = 0
    laws_in_force: list = []
    realized: dict[tuple[str, str], list[int]] = {}  # hidden: shifts that really happened
    syn = Episodes()
    rules = {(k, 0): Episodes() for k in cfg.rules}
    rules.update({(k, cfg.cure_days): Episodes(cfg.cure_days) for k in cfg.rules})

    for t in range(cfg.days):
        world.advance(t)

        # experiment rounds
        if round_idx < len(ROUNDS) and t == ROUNDS[round_idx][0] - PLAN_AHEAD:
            units = {b.node: attrs[b.id] for b in world.borrowers if b.defaulted_at is None}
            arms = science.assign(t, units, rng)
        if round_idx < len(ROUNDS) and t == ROUNDS[round_idx][2]:
            science.close_round(t)
            round_idx += 1
            arms = {}
        if t == APPLY_FROM:
            laws_in_force = [l for l in science.confirmed() if l.effect < 0]  # only laws that help

        # plan installments a few days before they fall due
        for b in world.borrowers:
            if b.defaulted_at is not None:
                continue
            due = t + PLAN_AHEAD
            if due % 30 != b.due_day % 30:
                continue
            in_round = round_idx < len(ROUNDS) and ROUNDS[round_idx][0] <= due < ROUNDS[round_idx][1]
            arm, law = None, None
            if in_round:
                arm = arms.get(b.node)
            elif t >= APPLY_FROM:
                applicable = [l for l in laws_in_force if l.applies_to(attrs[b.id])]
                if applicable:
                    law = applicable[0]
                    arm = law.hypothesis
            inst = world.make_installment(b, due, arm)
            inst.round = round_idx if in_round else None
            inst.law = law.id if law else None
            core.expect(inst.key, b.node, "days_late", inst.due, b.sector, {"amount": b.amount})
            open_dues[b.id][inst.key] = inst.due
            if arm in REMIND_BEFORE:
                remind_on.setdefault(due - REMIND_BEFORE[arm], []).append(inst)
            if inst.pay_day is not None:
                inst.pay_day = max(inst.pay_day, t)
                pay_on.setdefault(inst.pay_day, []).append(inst)

        # reminders: requested through the gateway; they only act if executed
        for inst in remind_on.pop(t, []):
            b = by_id[inst.borrower]
            if b.defaulted_at is not None or inst.key not in open_dues[b.id]:
                continue
            tag = None if inst.round is None else f"round{inst.round + 1}"
            decision = gateway.request(t, "collections", "send_reminder", {"when": WHEN[inst.arm]}, b.node, experiment=tag)
            if decision.status != "executed":
                continue
            if inst.law:
                law = next(l for l in laws_in_force if l.id == inst.law)
                core.apply_law(b.node, law.metric, b.sector, law.id, law.effect)
            old = inst.pay_day
            new = world.apply_reminder(b, inst, inst.arm, t)
            if new is not None and old is not None:
                pay_on[old].remove(inst)
                pay_on.setdefault(new, []).append(inst)

        # payments arriving today
        for inst in pay_on.pop(t, []):
            b = by_id[inst.borrower]
            if b.defaulted_at is not None or inst.key not in open_dues[b.id]:
                continue
            in_experiment = inst.round is not None and inst.arm not in (None, "control")
            exp = core.expectation(b.node, "days_late", b.sector)
            residual = (t - inst.due) - exp.baseline.mean
            core.fulfil(inst.key, t, "payment", {"amount": round(b.amount * inst.ratio, 2), "arm": inst.arm, "residual": round(residual, 4)}, intervened=in_experiment)
            core.observe(t, b.node, "paid_ratio", inst.ratio, b.sector, "payment_amount")
            del open_dues[b.id][inst.key]
            if inst.round is not None and inst.round == round_idx and inst.arm is not None:
                science.record(b.node, inst.arm, residual)
                realized.setdefault((inst.arm, b.segment), []).append(inst.shift)

        # the operator's collections rules, and defaults
        for b in world.borrowers:
            if b.defaulted_at is not None:
                continue
            past_due = [d for d in open_dues[b.id].values() if d <= t]
            dpd = t - min(past_due) if past_due else -1
            for (k, _), ep in rules.items():
                ep.set(b.id, dpd >= k, t)
            if dpd >= world.default_dpd:
                b.defaulted_at = t
                log.append(t, "default", b.node, {"dpd": dpd}, "operator")
                for key in list(open_dues[b.id]):
                    core.cancel(key)
                open_dues[b.id].clear()
                syn.default(b.id, t)
                for ep in rules.values():
                    ep.default(b.id, t)
                world.on_default(b)

        core.tick(t)
        alerted = core.alerting
        for b in world.borrowers:
            if b.defaulted_at is None:
                syn.set(b.id, b.node in alerted, t)

    syn.finish()
    for ep in rules.values():
        ep.finish()

    res = Result(cfg)
    res.detection = {"synapsia": _score(world, syn, cfg)}
    for (k, cure), ep in rules.items():
        name = f"rule_dpd{k}" + (f"_cure{cure}" if cure else "")
        res.detection[name] = _score(world, ep, cfg)

    res.verdicts = dict(science.verdicts)
    shifts = realized.get(("reminder_2d_before", "payday"), [])
    res.realized_effect = statistics.mean(shifts) if shifts else None
    for law in science.confirmed():
        members = [b for b in world.borrowers if law.applies_to(attrs[b.id])]
        truth = statistics.mean(true_effect(law.hypothesis, b.payday, world.reminder_effect) for b in members)
        res.laws.append({**law.__dict__, "true_effect": truth})
        if abs(truth) < 1e-9:
            res.false_laws += 1
        elif law.hypothesis == "reminder_2d_before" and law.condition == "income=payday":
            res.correct_law = True
        else:
            res.wrong_condition_laws += 1
    log.verify(head=log.head())
    res.chain_ok = True
    res.events = len(log)
    res.log, res.graph, res.world = log, graph, world
    return res


def _score(world: FintechWorld, ep: Episodes, cfg: Config) -> dict[str, Any]:
    defaults = [b for b in world.borrowers if b.defaulted_at is not None]
    leads = list(ep.caught.values())
    horizon = cfg.days - world.default_dpd
    judged = [(bid, start, hit) for bid, start, hit in ep.done if start <= horizon]
    hits = sum(1 for _, _, hit in judged if hit)
    misses = [bid for bid, _, hit in judged if not hit]
    return {
        "defaults": len(defaults),
        "caught": len(leads),
        "recall": len(leads) / len(defaults) if defaults else 0.0,
        "median_lead_days": statistics.median(leads) if leads else None,
        "episodes": len(judged),
        "precision": hits / len(judged) if judged else None,
        "false_alarms_per_1000": 1000 * len(misses) / world.n,
        "alarms_on_healthy_per_1000": 1000 * sum(1 for bid in misses if world.borrowers[bid].max_health < 0.2) / world.n,
    }
