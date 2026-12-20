import dataclasses
import random

import pytest

from synapsia import (
    ActionGateway,
    ActionType,
    EventLog,
    Graph,
    Hypothesis,
    MetricSpec,
    Policy,
    ScienceEngine,
    SynapsIANetworkCore,
    TamperError,
)
from synapsia.events import verify_rows
from synapsia.expectations import Estimator, Expectation


def make_log() -> EventLog:
    log = EventLog()
    log.register_source("op", b"op-test-key")
    return log


# --- exact memory -------------------------------------------------------------


def test_log_verifies_and_detects_tampering():
    log = make_log()
    for i in range(5):
        log.append(i, "payment", "n1", {"amount": 10 + i}, "op")
    log.verify()
    # changing a stored fact breaks verification
    bad = dataclasses.replace(log[2], body=log[2].body.replace("12", "999"))
    log._events[2] = bad
    with pytest.raises(TamperError):
        log.verify()


def test_truncation_is_detected_with_a_trusted_head():
    log = make_log()
    for i in range(5):
        log.append(i, "x", "n", {"i": i}, "op")
    head = log.head()
    rows = log.export()[:3]
    with pytest.raises(TamperError):
        verify_rows(rows, log.keys, head)
    assert verify_rows(log.export(), log.keys, head) == 5


def test_non_finite_time_is_rejected():
    log = make_log()
    with pytest.raises(ValueError):
        log.append(float("nan"), "x", "n", {}, "op")


def test_log_rejects_unknown_source_and_time_travel():
    log = make_log()
    with pytest.raises(PermissionError):
        log.append(0, "x", "n", {}, "nobody")
    log.append(5, "x", "n", {}, "op")
    with pytest.raises(ValueError):
        log.append(4, "x", "n", {}, "op")


def test_log_copies_data_so_callers_cannot_change_history():
    log = make_log()
    data = {"amount": 10}
    log.append(0, "payment", "n", data, "op")
    data["amount"] = 999
    log[0].data["amount"] = 999  # the returned dict is a copy
    assert log[0].data["amount"] == 10
    log.verify()


def test_export_contains_hashes_for_an_exit_plan():
    log = make_log()
    log.append(0, "x", "n", {"a": 1}, "op")
    row = log.export()[0]
    assert {"hash", "sig", "prev", "body"} <= set(row)


# --- expectations ---------------------------------------------------------------


def test_baseline_ignores_intervened_facts():
    e = Expectation(Estimator(0.0, 1.0))
    for _ in range(50):
        e.observe(0.0, intervened=False)
    before = e.baseline.mean
    for _ in range(50):
        e.observe(10.0, intervened=True)
    assert e.baseline.mean == before


def test_laws_add_up_and_move_alert_but_not_baseline():
    e = Expectation(Estimator(5.0, 1.0))
    e.offsets["law_a"] = -1.0
    e.offsets["law_b"] = -2.0
    assert e.alert_mean == 2.0
    assert e.baseline.mean == 5.0
    assert e.surprise(2.0) == pytest.approx(0.0)


def test_baseline_keeps_learning_under_a_law():
    e = Expectation(Estimator(5.0, 1.0, decay=0.9))
    e.offsets["law"] = -3.0
    for _ in range(100):
        e.observe(7.0 - 3.0, intervened=False)  # the world moved to 7, the law takes 3 off
    assert e.baseline.mean == pytest.approx(7.0, abs=0.05)


def test_absence_surprise_grows_with_time():
    e = Expectation(Estimator(2.0, 1.0))
    assert e.absence_surprise(2.0) == 0.0
    assert e.absence_surprise(6.0) > e.absence_surprise(4.0) > 0


# --- graph -------------------------------------------------------------------


def test_spread_does_not_echo_in_cycles():
    g = Graph()
    g.connect("a", "b", 1.0)
    g.connect("b", "c", 1.0)
    g.connect("c", "a", 1.0)
    out = g.spread("a", 1.0, damping=0.5, max_hops=5)
    assert "a" not in out
    assert out["b"] == pytest.approx(0.5)


# --- actions with permission ----------------------------------------------------


def make_gateway(approve: bool = False) -> tuple[EventLog, ActionGateway]:
    log = make_log()
    log.register_source("gw", b"gw-test-key")
    gw = ActionGateway(log, "gw", approver=lambda a, b, c: approve)
    gw.register(ActionType("discount", {"pct": float}, cost=lambda p: p["pct"]))
    gw.set_policy(Policy("promo", {"discount"}, budget=30.0, period=7, needs_approval=lambda a, p: p["pct"] > 20))
    return log, gw


def test_action_is_validated_and_recorded():
    log, gw = make_gateway()
    assert gw.request(0, "promo", "discount", {"pct": "ten"}, "n").status == "rejected"
    assert gw.request(0, "stranger", "discount", {"pct": 10.0}, "n").status == "denied"
    d = gw.request(0, "promo", "discount", {"pct": 10.0}, "n", expected_effect={"sales": "+10%"})
    assert d.status == "executed"
    assert d.event.data["expected_effect"] == {"sales": "+10%"}
    log.verify()


def test_refusals_are_logged_and_bools_are_not_numbers():
    log, gw = make_gateway()
    assert gw.request(0, "promo", "discount", {"pct": True}, "n").status == "rejected"
    assert log[-1].kind == "action_refused"


def test_budget_and_approval_are_enforced():
    _, gw = make_gateway(approve=False)
    assert gw.request(0, "promo", "discount", {"pct": 25.0}, "n").status == "denied"
    assert gw.request(0, "promo", "discount", {"pct": 15.0}, "n").status == "executed"
    assert gw.request(1, "promo", "discount", {"pct": 16.0}, "n").status == "over_budget"
    # next budget period
    assert gw.request(7, "promo", "discount", {"pct": 16.0}, "n").status == "executed"


def test_pause_and_compensation():
    log, gw = make_gateway()
    d = gw.request(0, "promo", "discount", {"pct": 5.0}, "n")
    comp = gw.compensate(1, d.event, "sent to the wrong customers")
    assert comp.data["original_seq"] == d.event.seq
    gw.paused = True
    assert gw.request(2, "promo", "discount", {"pct": 5.0}, "n").status == "paused"
    log.verify()


# --- continuous science ---------------------------------------------------------


def run_science(effects: dict, rounds: int = 2, seed: int = 1, n: int = 1600) -> ScienceEngine:
    """effects: (hypothesis, income) -> true effect. 'colour' is a decoy."""
    rng = random.Random(seed)
    eng = ScienceEngine(attributes={"income": ["payday", "regular"], "colour": ["red", "green", "blue"]})
    eng.propose(Hypothesis("works_for_payday", "act", (), "m", "Action X"))
    eng.propose(Hypothesis("does_nothing", "act", (), "m", "Action Y"))
    units = {f"u{i}": {"income": "payday" if i % 2 else "regular", "colour": ["red", "green", "blue"][i % 3]} for i in range(n)}
    for r in range(rounds):
        arms = eng.assign(r, units, rng)
        for u, arm in arms.items():
            eng.record(u, arm, rng.gauss(effects.get((arm, units[u]["income"]), 0.0), 2.0))
        eng.close_round(r + 0.5)
    return eng


def test_engine_finds_the_condition_itself():
    eng = run_science({("works_for_payday", "payday"): -2.0})
    laws = {(l.hypothesis, l.condition) for l in eng.confirmed()}
    assert laws == {("works_for_payday", "income=payday")}
    law = eng.confirmed()[0]
    assert -2.6 < law.effect < -1.4
    assert "condition: income=payday" in law.to_yaml()
    assert law.applies_to({"income": "payday", "colour": "red"})
    assert not law.applies_to({"income": "regular", "colour": "red"})


def test_effect_for_everyone_gives_a_law_for_all():
    eng = run_science({("works_for_payday", "payday"): -2.0, ("works_for_payday", "regular"): -2.0})
    assert {l.condition for l in eng.confirmed()} == {"all"}


def test_opposite_effects_do_not_become_an_all_law():
    # +2 in one group and -2 in the other must not be summarised as "no effect for all"
    eng = run_science({("works_for_payday", "payday"): -2.0, ("works_for_payday", "regular"): 2.0})
    conds = {l.condition: l.effect for l in eng.confirmed()}
    assert "all" not in conds
    assert conds["income=payday"] < 0 < conds["income=regular"]


def test_law_intervals_cover_the_truth_most_of_the_time():
    covered = 0
    for seed in range(40):
        laws = run_science({("works_for_payday", "payday"): -2.0}, seed=seed).confirmed()
        covered += any(l.low <= -2.0 <= l.high for l in laws if l.condition == "income=payday")
    assert covered >= 34  # nominal 95%


def test_no_law_without_replication():
    eng = run_science({("works_for_payday", "payday"): -2.0}, rounds=1)
    assert eng.confirmed() == []


def test_null_hypotheses_rarely_become_laws():
    false = 0
    for seed in range(30):
        false += len(run_science({}, seed=seed).confirmed())
    assert false <= 2  # replication keeps false laws rare


def test_experiments_are_written_to_the_log():
    log = make_log()
    log.register_source("sci", b"science-key")
    rng = random.Random(0)
    eng = ScienceEngine(attributes={"income": ["payday", "regular"]}, log=log, source="sci")
    eng.propose(Hypothesis("h", "act", (), "m", "Action"))
    units = {f"u{i}": {"income": "payday" if i % 2 else "regular"} for i in range(400)}
    for r in range(2):
        for u, arm in eng.assign(r, units, rng).items():
            eng.record(u, arm, rng.gauss(-3.0 if arm == "h" else 0.0, 1.0))
        eng.close_round(r + 0.5)
    kinds = [e.kind for e in log]
    assert "experiment_round_started" in kinds and "law_confirmed" in kinds
    log.verify()


# --- the core ---------------------------------------------------------------------


def make_core(propagate: bool = True) -> SynapsIANetworkCore:
    g = Graph()
    for i in range(40):
        g.connect(f"n{i}", "group:sector", 0.3)
    core = SynapsIANetworkCore(make_log(), "op", g, propagate=propagate, alert_threshold=6.0, z_floor=1.0, risk_decay=0.97, group_warmup=10)
    core.define_metric(MetricSpec("late", 0.0, 1.0, risky_sign=1, min_var=1.0))
    return core


def test_absence_raises_an_alert_without_any_new_fact():
    core = make_core(propagate=False)
    for t in range(10):
        core.observe(t, "n0", "late", 0.0, "g", "payment")
        core.tick(t)
    core.expect("due1", "n0", "late", ref_t=10, group="g")
    alerts = []
    for t in range(10, 40):
        alerts += core.tick(t)
    assert alerts and alerts[0].node == "n0"
    assert alerts[0].top_reason() == "absence:late"


def test_a_shock_to_many_members_reaches_the_quiet_ones():
    core = make_core()
    rng = random.Random(0)
    for t in range(40):  # normal life: everyone pays on time, small noise
        for i in range(40):
            core.observe(t, f"n{i}", "late", rng.gauss(0, 1), "g", "payment")
        core.tick(t)
    for t in range(40, 46):  # half the group is suddenly much later
        for i in range(20):
            core.observe(t, f"n{i}", "late", 8.0, "g", "payment")
        core.tick(t)
    quiet = [n for n, r in core.reasons.items() if n in {f"n{i}" for i in range(20, 40)}]
    assert any(core.reasons[n].get("propagated:group:sector", 0) > 0 for n in quiet)


def test_fulfil_measures_lateness_and_logs_the_fact():
    core = make_core(propagate=False)
    core.expect("k", "n1", "late", ref_t=5, group="g")
    core.fulfil("k", 8, "payment", {"amount": 10})
    ev = core.log[-1]
    assert ev.kind == "payment" and ev.data["late"] == 3
    core.log.verify()
