"""A narrator with no language model: findings in, short verified answers out.

It answers a handful of intents (the summary, why, show me, prove it,
everything, a question about one group) with fixed sentence templates filled
from the findings. Every sentence goes through the confidence layer
(:mod:`synapsia.verify`) before it is returned; a sentence whose numbers the
findings do not support is dropped and counted.

A language model can replace the templates later. It will go through the same
gate.

Only Spanish templates ship in version 0.2. Domain words (what a node is
called, how a group or an action reads) come from a :class:`Vocabulary`, so
the same narrator works for a fintech, a delivery network or a marketplace.
"""

from __future__ import annotations

import unicodedata
from dataclasses import dataclass, field
from typing import Any, Iterable

from .findings import Finding
from .verify import Gate, Statement


# --- formatting ----------------------------------------------------------------


def num(x: float, decimals: int = 0) -> str:
    """Spanish number: 36.385 · 2,9 · 10,5"""
    s = f"{abs(x):,.{decimals}f}".replace(",", "§").replace(".", ",").replace("§", ".")
    return ("-" if x < 0 else "") + s


def pct(share: float) -> str:
    return f"{num(share * 100)} %"


def _plain(text: str) -> str:
    text = unicodedata.normalize("NFD", text.lower())
    return "".join(c for c in text if unicodedata.category(c) != "Mn")


# --- domain words ----------------------------------------------------------------


@dataclass
class Vocabulary:
    entity: tuple[str, str] = ("nodo", "nodos")
    outcome: tuple[str, str] = ("incidencia", "incidencias")
    population: str = "la red"
    groups: dict[str, str] = field(default_factory=dict)  # node -> "el sector transporte"
    short: dict[str, str] = field(default_factory=dict)  # node -> "transporte"
    keywords: dict[str, str] = field(default_factory=dict)  # plain word -> group node
    actions: dict[str, str] = field(default_factory=dict)  # hypothesis -> "recordar el pago {days_before} días antes"
    conditions: dict[str, str] = field(default_factory=dict)  # "income=payday" -> "a quienes cobran en quincena"
    effects: dict[str, tuple[str, str, str]] = field(default_factory=dict)  # metric -> (if lower, if higher, unit)

    def group(self, node: str) -> str:
        return self.groups.get(node, node.split(":")[-1])

    def action(self, f: Finding) -> str:
        text = self.actions.get(f.facts.get("hypothesis", ""), f.facts.get("hypothesis", "una acción"))
        return text.format(**{k: num(v) if isinstance(v, (int, float)) else v for k, v in f.facts.items()})

    def condition(self, cond: str) -> str:
        return "a todos" if cond == "all" else self.conditions.get(cond, f"cuando {cond}")


def _cap(s: str) -> str:
    return s[:1].upper() + s[1:]


def de(label: str) -> str:
    """Spanish contraction: de + el sector -> del sector."""
    return "del " + label[3:] if label.startswith("el ") else "de " + label


def compare(lead_a: float, prec_a: float, lead_b: float, prec_b: float) -> str:
    """How B compares with A, in words, from the numbers alone."""
    earlier = "avisa antes" if lead_b > lead_a else ("avisa más tarde" if lead_b < lead_a else "avisa a la vez")
    if abs(prec_b - prec_a) < 0.03:
        sure = "acierta casi igual"
    else:
        sure = "acierta más" if prec_b > prec_a else "acierta menos"
    return f"{earlier} que yo y {sure}"


@dataclass
class Reply:
    intent: str
    statements: list[Statement]
    views: list[str] = field(default_factory=list)
    focus: str | None = None
    chips: list[tuple[str, str]] = field(default_factory=list)  # (label, what to ask)
    checked: int = 0
    blocked: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "intent": self.intent,
            "statements": [{"text": s.text, "role": s.role, "refs": list(s.refs)} for s in self.statements],
            "views": self.views,
            "focus": self.focus,
            "chips": [{"label": a, "ask": b} for a, b in self.chips],
            "checked": self.checked,
            "blocked": self.blocked,
        }


class Narrator:
    """Turns findings into short answers.

    Expected finding ids, all optional (a missing one just shortens the
    answer): ``scope`` (facts ``days``, ``nodes``), ``integrity``,
    ``concentration:*``, ``status:*``, ``law:*``, ``discarded``,
    ``detection`` (scores against ground truth) and ``truth`` (a
    simulator's hidden facts).
    """

    def __init__(self, findings: Iterable[Finding], vocab: Vocabulary) -> None:
        self.findings = {f.id: f for f in findings}
        self.v = vocab

    # --- helpers ---------------------------------------------------------------

    def _of(self, kind: str) -> list[Finding]:
        return [f for f in self.findings.values() if f.kind == kind]

    def _get(self, fid: str | None) -> Finding | None:
        return self.findings.get(fid) if fid else None

    def _finish(self, intent: str, statements: list[Statement], views=(), focus=None, chips=()) -> Reply:
        gate = Gate(self.findings)
        kept = gate.filter(statements)
        return Reply(intent, kept, list(views), focus, list(chips), checked=gate.passed + len(gate.blocked), blocked=len(gate.blocked))

    # --- sentences ---------------------------------------------------------------

    def _group_line(self, f: Finding) -> list[Statement]:
        x = f.facts
        g = self.v.group(x["group"])
        out = [Statement(
            f"{_cap(g)} concentra el {pct(x['share_alerted'])} de mis alertas ({num(x['alerted'])} de {num(x['alerted_total'])}), "
            f"aunque solo es el {pct(x['share_members'])} de {self.v.population}.",
            (f.id,), "alert", (_cap(g), g),
        )]
        if x.get("group_deviated_first_day") is not None:
            out.append(Statement(f"Como grupo entero, se apartó de lo normal el día {num(x['group_deviated_first_day'])}.", (f.id,), "alert"))
        return out

    def _law_line(self, f: Finding) -> Statement:
        x = f.facts
        lower, higher, unit = self.v.effects.get(x["metric"], ("reduce " + x["metric"], "aumenta " + x["metric"], ""))
        verb = lower if x["effect"] < 0 else higher
        return Statement(
            f"Descubrí una causa: {self.v.action(f)} {verb} {num(abs(x['effect']), 1)} {unit}, pero solo {self.v.condition(x['condition'])}. "
            f"Lo confirmé en {num(x['rounds'])} rondas con {num(x['units'])} {self.v.entity[1]}.",
            (f.id,), "law",
        )

    def _detection_line(self, f: Finding) -> Statement:
        x = f.facts
        return Statement(
            f"De {num(x['outcomes'])} {self.v.outcome[1]}, avisé a tiempo de {num(x['caught'])}, en la mediana {num(x['lead'])} días antes. "
            f"El {pct(x['false_share'])} de mis alertas evaluadas fueron falsas.",
            (f.id,), "result",
        )

    def _top_group(self) -> Finding | None:
        g = self._of("group_concentration")
        return g[0] if g else None

    def _top_law(self) -> Finding | None:
        laws = sorted(self._of("law"), key=lambda f: -abs(f.facts["effect"]) * f.facts.get("units", 1))
        return laws[0] if laws else None

    # --- intents -------------------------------------------------------------------

    CHIPS_SUMMARY = [("¿Por qué?", "¿Por qué?"), ("Muéstramelo", "Muéstramelo"), ("Compruébalo", "Compruébalo"), ("Enséñamelo todo", "Enséñamelo todo")]
    BACK = ("Volver al resumen", "Resumen")

    def summary(self) -> Reply:
        scope, group, law, det = self._get("scope"), self._top_group(), self._top_law(), self._get("detection")
        items = [x for x in (group, law, det) if x]
        words = {1: "Una cosa importa", 2: "Dos cosas importan", 3: "Tres cosas importan"}
        days = scope.facts["days"] if scope else None
        head = f"{words.get(len(items), 'Esto es lo que importa')} de estos {num(days)} días." if days else "Esto es lo que importa."
        out = [Statement(head, ("scope",) if scope else (), "heading")]
        if group:
            out += self._group_line(group)
        if law:
            out.append(self._law_line(law))
        if det:
            out.append(self._detection_line(det))
        if not items:
            out.append(Statement("No encontré nada fuera de lo normal ni ninguna causa confirmada.", (), "line"))
        out.append(Statement("Solo digo lo que el registro puede demostrar. Cada frase enlaza a su prueba.", (), "note"))
        chips = list(self.CHIPS_SUMMARY)
        if group:
            chips[0] = (f"¿Por qué {self.v.short.get(group.facts['group'], 'ese grupo')}?", "¿Por qué?")
        return self._finish("summary", out, chips=chips)

    def why(self, focus: str | None = None) -> Reply:
        f = self._get(focus) or self._top_group()
        if f is None or f.kind not in ("group_concentration", "group_status"):
            law = self._top_law()
            if law is None:
                return self._finish("why", [Statement("No tengo ningún cambio que explicar todavía.", (), "line")], chips=[self.BACK])
            return self._finish("why", [self._law_line(law), Statement(
                "La encontré probando ideas con grupos elegidos al azar y repitiendo la prueba antes de aceptarla.", (law.id,), "line")],
                views=["law"], focus=law.id, chips=[("Compruébalo", "Compruébalo"), self.BACK])
        x, g = f.facts, self.v.group(f.facts["group"])
        names = (_cap(g), g)
        out = []
        if "late_before" in x and "late_peak" in x:
            out.append(Statement(
                f"{_cap(g)} pagaba con {num(x['late_before'], 1)} días de retraso medio; en su peor semana llegó a {num(x['late_peak'], 1)}.",
                (f.id,), "line", names))
        if x.get("group_deviated_first_day") is not None:
            out.append(Statement(
                f"No lo busqué a propósito: el grupo entero se apartó de su propia expectativa el día {num(x['group_deviated_first_day'])}.",
                (f.id,), "line"))
        if "outcomes" in x:
            out.append(Statement(
                f"De los {num(x['outcomes_total'])} {self.v.outcome[1]}, {num(x['outcomes'])} fueron de este grupo.", (f.id,), "line"))
        truth = self._get("truth")
        if truth and truth.facts.get("group") == x["group"]:
            t = truth.facts
            out.append(Statement(
                f"Dato oculto del simulador: el golpe real empezó el día {num(t['shock_day'])} y fue gradual. "
                f"Como grupo lo noté {num(t['delay'])} días después; antes ya había avisado a {num(t['early_alerts'])} {self.v.entity[1]} por separado.",
                ("truth",), "note"))
        return self._finish("why", out, views=["chart"], focus=f.id,
                            chips=[("Muéstramelo", "Muéstramelo"), ("Compruébalo", "Compruébalo"), self.BACK])

    def show(self, focus: str | None = None) -> Reply:
        f = self._get(focus) or self._top_group()
        out, views = [], []
        if f is not None:
            g = self.v.group(f.facts["group"])
            out.append(Statement(
                f"Este es {g} semana a semana. La línea punteada es lo que esperaba; la sólida, lo que pasó; "
                "las barras, mis alertas nuevas.", (f.id,), "line", (g,)))
            views.append("chart")
        det = self._get("detection")
        if det:
            x = det.facts
            words = compare(x["lead"], x["precision"], x["rule_lead"], x["rule_precision"])
            out.append(Statement(
                f"Frente a la regla de {num(x['rule_days'])} días de mora: la regla {words}. Avisa {num(x['rule_lead'])} días antes en la mediana "
                f"y acierta el {pct(x['rule_precision'])}; yo, {num(x['lead'])} días y el {pct(x['precision'])}.", (det.id,), "line"))
            views.append("compare")
        chips = [("¿Y si la regla espera?", "¿Y si la regla espera 30 días de cura?"), ("Compruébalo", "Compruébalo"), self.BACK]
        return self._finish("show", out, views, focus=f.id if f else None, chips=chips)

    def cure(self) -> Reply:
        det = self._get("detection")
        if not det or "cure_precision" not in det.facts:
            return self._finish("cure", [Statement("No tengo esa comparación.", (), "line")], chips=[self.BACK])
        x = det.facts
        words = compare(x["lead"], x["precision"], x["cure_lead"], x["cure_precision"])
        out = [Statement(
            f"Si la regla espera {num(x['cure_days'])} días de cura antes de cerrar una alerta, {words}: "
            f"avisa {num(x['cure_lead'])} días antes en la mediana y acierta el {pct(x['cure_precision'])}.", (det.id,), "line"),
            Statement("En el benchmark completo, una regla bien ajustada con periodo de cura queda a la par conmigo. "
                      "Todavía no la supero: es lo siguiente que hay que mejorar.", (), "note")]
        return self._finish("cure", out, ["compare"], chips=[("Compruébalo", "Compruébalo"), self.BACK])

    def prove(self, focus: str | None = None) -> Reply:
        out, views = [], []
        integ = self._get("integrity")
        if integ:
            if integ.facts["intact"]:
                out.append(Statement(f"La cadena está íntegra: {num(integ.facts['events'])} eventos, cada uno firmado y encadenado al anterior.", ("integrity",), "line"))
            else:
                out.append(Statement("La cadena está rota: alguien cambió el registro y ya no puedo respaldar lo que digo.", ("integrity",), "alert"))
            views.append("integrity")
        law = self._get(focus) if focus and focus.startswith("law:") else self._top_law()
        if law:
            x = law.facts
            lower, higher, unit = self.v.effects.get(x["metric"], ("", "", ""))
            out.append(Statement(
                f"La causa: {self.v.action(law)}. Efecto: {num(abs(x['effect']), 2)} {unit} (entre {num(abs(x['high']), 2)} y {num(abs(x['low']), 2)}), "
                f"solo {self.v.condition(x['condition'])}. Grupos al azar, {num(x['rounds'])} rondas, {num(x['units'])} {self.v.entity[1]}.",
                (law.id,), "law"))
            views.append("law")
        d = self._get("discarded")
        if d:
            names = " y ".join(self.v.actions.get(h, h) for h in d.facts["hypotheses"])
            out.append(Statement(f"Descarté {num(d.facts['count'])} ideas que no funcionaban: {names}.", ("discarded",), "line"))
        return self._finish("prove", out, views, focus=focus, chips=[("Ver los eventos en bruto", "Ver los eventos"), ("Muéstramelo", "Muéstramelo"), self.BACK])

    def raw(self, focus: str | None = None) -> Reply:
        f = self._get(focus) or self._top_group() or self._top_law()
        if f is None:
            return self._finish("raw", [Statement("No hay eventos que mostrar.", (), "line")], chips=[self.BACK])
        what = {"law": "la causa descubierta", "detection": "los impagos", "integrity": "el registro",
                "discarded": "las ideas descartadas"}.get(f.kind, self.v.group(f.facts["group"]) if "group" in f.facts else "esto")
        out = [Statement(f"Estos son los primeros eventos que respaldan lo que dije {de(what)}. Cada uno lleva su huella y la del anterior.", (), "line", (what,))]
        return self._finish("raw", out, ["raw"], focus=f.id, chips=[("Compruébalo", "Compruébalo"), self.BACK])

    def everything(self) -> Reply:
        out = []
        for g in self._of("group_concentration"):
            out += self._group_line(g)
        for law in self._of("law"):
            out.append(self._law_line(law))
        d = self._get("discarded")
        if d:
            out.append(Statement(f"Probé otras {num(d.facts['count'])} ideas y las descarté.", ("discarded",), "line"))
        det = self._get("detection")
        if det:
            out.append(self._detection_line(det))
        integ = self._get("integrity")
        if integ and integ.facts["intact"]:
            out.append(Statement(f"Todo sale de {num(integ.facts['events'])} eventos verificables.", ("integrity",), "note"))
        top = self._top_group()
        return self._finish("all", out, ["chart", "compare", "integrity", "law"], focus=top.id if top else None,
                            chips=[("Ver los eventos en bruto", "Ver los eventos"), self.BACK])

    def group(self, node: str) -> Reply:
        conc = self._get(f"concentration:{node}")
        if conc:
            return self._finish("group", self._group_line(conc), ["chart"], focus=conc.id,
                                chips=[("¿Por qué?", "¿Por qué?"), ("Compruébalo", "Compruébalo"), self.BACK])
        st = self._get(f"status:{node}")
        if not st:
            return self.unknown()
        x, g = st.facts, self.v.group(node)
        if x["z"] <= -2:
            how = f"por debajo de su tamaño ({pct(x['share_members'])} de {self.v.population})"
            lead = f"En {g} hay menos alertas de lo normal"
        elif x["z"] < 2:
            how = f"en línea con su tamaño ({pct(x['share_members'])} de {self.v.population})"
            lead = f"En {g} no veo nada fuera de lo normal"
        else:
            how = f"algo más de lo que le tocaría por su tamaño ({pct(x['share_members'])} de {self.v.population}), aunque no lo bastante para llamarlo un patrón"
            lead = f"En {g} hay algo más de movimiento"
        out = [Statement(
            f"{lead}: alerté a {num(x['alerted'])} de sus {num(x['members'])} {self.v.entity[1]}, "
            f"el {pct(x['share_alerted'])} de mis alertas, {how}.", (st.id,), "line", (g,))]
        return self._finish("group", out, focus=st.id, chips=[self.BACK])

    def unknown(self) -> Reply:
        examples = [self.v.short[g] for g in list(self.v.short)[:2]]
        hint = f" (por ejemplo, «¿qué pasa con {examples[0]}?»)" if examples else ""
        return self._finish("unknown", [Statement(
            f"Todavía no entiendo esa pregunta. Puedo darte el resumen, explicarte el porqué, mostrártelo, comprobarlo o hablarte de un grupo{hint}.",
            (), "line")], chips=list(self.CHIPS_SUMMARY))

    # --- routing ---------------------------------------------------------------------

    def ask(self, text: str, focus: str | None = None) -> Reply:
        q = _plain(text)
        for word, node in sorted(self.v.keywords.items(), key=lambda kv: -len(kv[0])):
            if word in q and not any(k in q for k in ("por que", "porque")):
                return self.group(node)
        if "todo" in q:
            return self.everything()
        if "regla" in q and ("cura" in q or "espera" in q):
            return self.cure()
        if any(k in q for k in ("evento", "bruto", "huella")):
            return self.raw(focus)
        if any(k in q for k in ("comprueb", "demuestr", "prueba", "verific", "creer")):
            return self.prove(focus)
        if any(k in q for k in ("muestr", "ensen", "grafic", "ver ")):
            return self.show(focus)
        if any(k in q for k in ("por que", "porque", "razon", "explica")):
            return self.why(focus)
        if any(k in q for k in ("resumen", "inicio", "volver", "hola")):
            return self.summary()
        return self.unknown()
