"""Findings, the confidence layer and the narrator."""

import json

import pytest

from synapsia.events import EventLog
from synapsia.findings import Finding, discarded, integrity, laws
from synapsia.narrate import Narrator, Vocabulary, compare, de, num, pct
from synapsia.sim.story import Demo
from synapsia.verify import Gate, Statement, check, numbers_in, parse_number


# --- the confidence layer ---------------------------------------------------------


@pytest.mark.parametrize("token,value,decimals", [
    ("603", 603, 0), ("36.385", 36385, 0), ("1.000", 1000, 0), ("2.000.000", 2_000_000, 0),
    ("2,89", 2.89, 2), ("10,5", 10.5, 1), ("2.89", 2.89, 2), ("36.385,5", 36385.5, 1),
])
def test_numbers_are_read_in_spanish_notation(token, value, decimals):
    assert parse_number(token) == (value, decimals)


def test_numbers_inside_words_are_not_claims():
    assert [n[0] for n in numbers_in("El evento #12 del día 134, ruta A3")] == ["12", "134"]


def test_supported_numbers_pass_and_invented_ones_are_blocked():
    facts = {"law": {"effect": -2.8948, "rounds": 2, "units": 603, "share": 0.1985}}
    assert check(Statement("Adelanta el cobro 2,9 días en 2 rondas con 603 personas", ("law",)), facts).ok
    assert check(Statement("Es el 20 % de la cartera", ("law",)), facts).ok
    bad = check(Statement("Adelanta el cobro 3,1 días", ("law",)), facts)
    assert not bad.ok and bad.unsupported == ("3,1",)


def test_a_number_from_a_finding_not_cited_is_blocked():
    facts = {"a": {"x": 134}, "b": {"y": 7}}
    assert not check(Statement("El día 134", ("b",)), facts).ok


def test_unknown_references_are_blocked():
    assert not check(Statement("Hola", ("nope",)), {}).unknown_refs == ()


def test_digits_in_proper_names_are_not_claims():
    facts = {"z": {"alerted": 14}}
    assert not check(Statement("En la zona 13 alerté a 14", ("z",)), facts).ok
    assert check(Statement("En la zona 13 alerté a 14", ("z",), names=("la zona 13",)), facts).ok


def test_gate_counts_what_it_stops():
    gate = Gate({"f": {"n": 5}})
    kept = gate.filter([Statement("Son 5", ("f",)), Statement("Son 6", ("f",))])
    assert [s.text for s in kept] == ["Son 5"] and gate.passed == 1 and len(gate.blocked) == 1


# --- findings ---------------------------------------------------------------------


def test_integrity_finding_reports_a_broken_chain():
    log = EventLog()
    log.register_source("s", b"source-key")
    for t in range(3):
        log.append(t, "x", "n", {"v": t}, "s")
    assert integrity(log).facts == {"events": 3, "intact": True}
    assert integrity(log, head=(4, "0" * 64)).facts["intact"] is False


def test_no_laws_no_discarded_on_an_empty_log():
    log = EventLog()
    assert laws(log) == [] and discarded(log) is None


# --- the narrator -----------------------------------------------------------------


def test_spanish_helpers():
    assert num(36385) == "36.385" and num(2.8948, 1) == "2,9" and pct(0.1985) == "20 %"
    assert de("el sector transporte") == "del sector transporte" and de("la zona 3") == "de la zona 3"
    assert compare(23, 0.86, 45, 0.43) == "avisa antes que yo y acierta menos"


def test_narrator_with_no_findings_still_answers():
    reply = Narrator([], Vocabulary()).summary()
    assert reply.blocked == 0 and reply.statements


def test_a_wrong_template_is_stopped_by_the_gate():
    f = Finding("law:x", "law", {"effect": -2.0, "low": -2.5, "high": -1.5, "rounds": 2, "units": 100,
                                 "hypothesis": "h", "condition": "all", "metric": "m"})
    v = Vocabulary(actions={"h": "llamar 7 veces"})  # "7" is not in the facts
    reply = Narrator([f], v).summary()
    assert reply.blocked == 1


@pytest.fixture(scope="module")
def demo():
    return Demo(seed=1)


def test_every_answer_passes_the_gate(demo):
    for q in ["Resumen", "¿Por qué?", "Muéstramelo", "¿Y si la regla espera 30 días de cura?", "Compruébalo",
              "Ver los eventos", "Enséñamelo todo", "¿qué pasa con comercio?", "¿qué pasa con la zona 13?", "hola"]:
        r = json.loads(demo.ask(q))
        assert r["blocked"] == 0, (q, r)
        assert r["statements"], q


def test_summary_finds_the_shocked_sector_and_the_law(demo):
    text = " ".join(s["text"] for s in json.loads(demo.ask("Resumen"))["statements"])
    assert "transporte" in text and "quincena" in text


def test_views_carry_data(demo):
    r = json.loads(demo.ask("Enséñamelo todo"))
    assert r["data"]["chart"]["weeks"] and r["data"]["compare"]["rows"] and r["data"]["integrity"]["intact"]


def test_tampering_with_a_copy_is_caught_and_the_log_is_untouched(demo):
    out = json.loads(demo.tamper())
    assert out["caught"] and str(out["seq"]) in out["problem"]
    demo.res.log.verify(demo.res.log.head())
