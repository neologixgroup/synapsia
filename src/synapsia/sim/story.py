"""The fintech simulation, told by the agent.

``Demo`` runs one simulated world, collects the findings the log supports,
adds the ones that need the simulator's hidden truth (marked as such), and
answers questions through the narrator. Everything it returns is plain data
(dicts, lists, strings), so a web page can render it directly.
"""

from __future__ import annotations

import json
import random
import statistics
from typing import Any

from ..events import TamperError, canonical, verify_rows
from ..findings import Finding, collect, group_status
from ..narrate import Narrator, Vocabulary, num, pct
from .fintech import SECTORS
from .run import APPLY_FROM, REMIND_BEFORE, Config, Result, run

SECTOR_ES = {
    "retail": "comercio",
    "food": "alimentación",
    "transport": "transporte",
    "services": "servicios",
    "construction": "construcción",
}


def vocabulary(zones: int = 25) -> Vocabulary:
    groups, short, keywords = {}, {}, {}
    for s in SECTORS:
        node = f"group:sector:{s}"
        groups[node] = f"el sector {SECTOR_ES[s]}"
        short[node] = SECTOR_ES[s]
        keywords[SECTOR_ES[s].replace("ó", "o").replace("í", "i")] = node
    for z in range(zones):
        node = f"group:zone:{z}"
        groups[node] = f"la zona {z}"
        short[node] = f"zona {z}"
        keywords[f"zona {z}"] = node
    keywords["comida"] = "group:sector:food"
    keywords["tienda"] = "group:sector:retail"
    return Vocabulary(
        entity=("prestatario", "prestatarios"),
        outcome=("impago", "impagos"),
        population="la cartera",
        groups=groups,
        short=short,
        keywords=keywords,
        actions={
            "reminder_2d_before": "recordar el pago {days_before} días antes",
            "reminder_same_day": "recordar el pago el mismo día",
            "friendly_tone": "un recordatorio con tono amable",
        },
        conditions={
            "income=payday": "a quienes cobran en quincena",
            "income=regular": "a quienes tienen ingresos regulares",
            **{f"sector={s}": f"al sector {SECTOR_ES[s]}" for s in SECTORS},
            "coin=heads": "a un grupo sin relación con nada",
            "coin=tails": "a un grupo sin relación con nada",
        },
        effects={"days_late": ("adelanta el cobro", "retrasa el cobro", "días")},
    )


def _weekly(res: Result, members: set[str]) -> list[dict[str, Any]]:
    weeks: dict[int, dict[str, Any]] = {}
    for e in res.log:
        if e.node not in members or e.kind not in ("payment", "alert"):
            continue
        w = weeks.setdefault(int(e.t) // 7, {"actual": [], "expected": [], "alerts": 0})
        if e.kind == "alert":
            w["alerts"] += 1
        else:
            d = e.data
            w["actual"].append(d["days_late"])
            w["expected"].append(d["expected"])
    out = []
    for i in range(res.config.days // 7 + 1):
        w = weeks.get(i)
        enough = w is not None and len(w["actual"]) >= 5
        out.append({
            "day": i * 7,
            "actual": round(statistics.mean(w["actual"]), 2) if enough else None,
            "expected": round(statistics.mean(w["expected"]), 2) if enough else None,
            "alerts": w["alerts"] if w else 0,
            "n": len(w["actual"]) if w else 0,
        })
    return out


def explain(res: Result) -> tuple[list[Finding], dict[str, Any]]:
    """All findings for one run, plus the series the chart needs."""
    cfg = res.config
    found = collect(res.log, res.graph, outcome_kind="default")
    series: dict[str, list[dict[str, Any]]] = {}
    out: list[Finding] = [Finding("scope", "scope", {"days": cfg.days, "nodes": cfg.n, "seed": cfg.seed}, source="config")]
    for f in found:
        if f.kind == "law" and f.facts.get("hypothesis") in REMIND_BEFORE:
            f = Finding(f.id, f.kind, {**f.facts, "days_before": REMIND_BEFORE[f.facts["hypothesis"]]}, f.evidence, f.source, f.detail)
        if f.kind == "group_concentration":
            members = set(res.graph.neighbours(f.facts["group"]))
            weeks = _weekly(res, members)
            series[f.id] = weeks
            first = f.facts.get("group_deviated_first_day")
            extra: dict[str, Any] = {}
            if first is not None:
                before = [w["actual"] for w in weeks if w["actual"] is not None and 28 <= w["day"] and w["day"] + 7 <= first - 30]
                if before:
                    extra["late_before"] = round(statistics.mean(before), 2)
            peaks = [w["actual"] for w in weeks if w["actual"] is not None]
            if peaks:
                extra["late_peak"] = max(peaks)
            f = Finding(f.id, f.kind, {**f.facts, **extra}, f.evidence, f.source, f.detail)
        out.append(f)
    out += group_status(res.log, res.graph, outcome_kind="default")

    syn = res.detection.get("synapsia")
    rule = res.detection.get("rule_dpd15")
    cure = res.detection.get(f"rule_dpd15_cure{cfg.cure_days}")
    if syn and rule and syn["precision"] is not None and rule["precision"] is not None:
        facts = {
            "outcomes": syn["defaults"], "caught": syn["caught"], "lead": syn["median_lead_days"],
            "precision": round(syn["precision"], 4), "false_share": round(1 - syn["precision"], 4),
            "episodes": syn["episodes"], "false_per_1000": syn["false_alarms_per_1000"],
            "rule_days": 15, "rule_caught": rule["caught"], "rule_lead": rule["median_lead_days"],
            "rule_precision": round(rule["precision"], 4), "rule_episodes": rule["episodes"],
            "rule_false_per_1000": rule["false_alarms_per_1000"],
        }
        if cure and cure["precision"] is not None:
            facts.update({
                "cure_days": cfg.cure_days, "cure_caught": cure["caught"], "cure_lead": cure["median_lead_days"],
                "cure_precision": round(cure["precision"], 4), "cure_episodes": cure["episodes"],
                "cure_false_per_1000": cure["false_alarms_per_1000"],
            })
        defaults = tuple(e.seq for e in res.log if e.kind == "default")[:60]
        out.append(Finding("detection", "detection", facts, defaults, source="scored against the simulator's hidden truth"))

    shocked = f"group:sector:{cfg.shock_sector}"
    conc = next((f for f in out if f.id == f"concentration:{shocked}"), None)
    if conc and conc.facts.get("group_deviated_first_day") is not None:
        first = conc.facts["group_deviated_first_day"]
        early = sum(1 for s in conc.detail["alert_seqs"] if cfg.shock_day <= res.log[s].t < first)
        out.append(Finding("truth", "truth", {
            "group": shocked, "shock_day": cfg.shock_day, "delay": first - cfg.shock_day, "early_alerts": early,
        }, source="the simulator's hidden truth"))
    return out, {"series": series}


class Demo:
    """One simulated world and an agent that answers questions about it."""

    def __init__(self, seed: int = 1, n: int = 2000, shock_sector: str = "transport", shock_day: int = 100) -> None:
        self.cfg = Config(seed=seed, n=n, shock_sector=shock_sector, shock_day=shock_day)
        self.res = run(self.cfg)
        self.findings, extra = explain(self.res)
        self.series = extra["series"]
        self.by_id = {f.id: f for f in self.findings}
        self.vocab = vocabulary(self.res.world.zones)
        self.narrator = Narrator(self.findings, self.vocab)
        self.focus: str | None = None

    @classmethod
    def random(cls, rng: random.Random | None = None, n: int = 2000) -> "Demo":
        rng = rng or random.Random()
        return cls(seed=rng.randrange(1, 10_000), n=n, shock_sector=rng.choice(SECTORS), shock_day=rng.randrange(80, 121))

    # --- what the page asks for ---------------------------------------------------

    def info(self) -> dict[str, Any]:
        integ = self.by_id["integrity"].facts
        return {"seed": self.cfg.seed, "nodes": self.cfg.n, "days": self.cfg.days, "events": integ["events"], "intact": integ["intact"]}

    def ask(self, text: str, focus: str | None = None) -> str:
        reply = self.narrator.ask(text, focus or self.focus)
        if reply.focus:
            self.focus = reply.focus
        d = reply.to_dict()
        seen: set[str] = set()
        for st in d["statements"]:
            ref = next((r for r in st["refs"] if self.by_id.get(r) is not None and self.by_id[r].evidence), None)
            st["proof"] = ref if ref and ref not in seen else None
            if ref:
                seen.add(ref)
        d["data"] = {v: self.view(v, reply.focus) for v in reply.views}
        return json.dumps(d, ensure_ascii=False)

    def view(self, name: str, focus: str | None) -> Any:
        if name == "chart":
            fid = focus if focus in self.series else next(iter(self.series), None)
            if fid is None:
                return None
            f = self.by_id[fid]
            truth = self.by_id.get("truth")
            return {
                "title": f"{self.vocab.group(f.facts['group'])[:1].upper()}{self.vocab.group(f.facts['group'])[1:]}: lo esperado frente a lo ocurrido",
                "weeks": self.series[fid],
                "deviated_day": f.facts.get("group_deviated_first_day"),
                "truth_day": truth.facts["shock_day"] if truth and truth.facts["group"] == f.facts["group"] else None,
                "law_day": APPLY_FROM if any(x.kind == "law" for x in self.findings) else None,
                "days": self.cfg.days,
            }
        if name == "compare":
            d = self.by_id.get("detection")
            if not d:
                return None
            x = d.facts
            rows = [
                ["Impagos detectados", f"{num(x['caught'])} de {num(x['outcomes'])}", f"{num(x['rule_caught'])} de {num(x['outcomes'])}"],
                ["Alertas evaluadas", num(x["episodes"]), num(x["rule_episodes"])],
                ["Alertas acertadas", pct(x["precision"]), pct(x["rule_precision"])],
                ["Falsas por cada 1.000 prestatarios", num(x["false_per_1000"], 1), num(x["rule_false_per_1000"], 1)],
                ["Aviso mediano antes del impago", f"{num(x['lead'])} días", f"{num(x['rule_lead'])} días"],
            ]
            head = ["Medida", "SynapsIA", f"Regla de {num(x['rule_days'])} días"]
            if "cure_precision" in x:
                head.append(f"Regla + {num(x['cure_days'])} días de cura")
                extra = [f"{num(x['cure_caught'])} de {num(x['outcomes'])}", num(x["cure_episodes"]), pct(x["cure_precision"]),
                         num(x["cure_false_per_1000"], 1), f"{num(x['cure_lead'])} días"]
                rows = [r + [e] for r, e in zip(rows, extra)]
            return {"head": head, "rows": rows, "note": f"Simulación {self.cfg.seed}, {num(self.cfg.n)} prestatarios, puntuada contra la verdad oculta del simulador."}
        if name == "integrity":
            f = self.by_id["integrity"]
            return {"events": f.facts["events"], "intact": f.facts["intact"], "head": f.detail["head"][:16]}
        if name == "law":
            law = self.by_id.get(focus) if focus and focus.startswith("law:") else next((f for f in self.findings if f.kind == "law"), None)
            if not law:
                return None
            x = law.facts
            return {"rows": [
                ["Acción", self.vocab.action(law)[:1].upper() + self.vocab.action(law)[1:]],
                ["Efecto", f"{'Adelanta' if x['effect'] < 0 else 'Retrasa'} el cobro {num(abs(x['effect']), 2)} días (entre {num(abs(x['high']), 2)} y {num(abs(x['low']), 2)})"],
                ["Solo si", self.vocab.condition(x["condition"])[2:].capitalize() if self.vocab.condition(x["condition"]).startswith("a ") else self.vocab.condition(x["condition"])],
                ["Cómo se probó", f"Grupos elegidos al azar, {num(x['rounds'])} rondas, {num(x['units'])} prestatarios"],
                ["Eventos que lo respaldan", ", ".join(f"#{s}" for s in law.evidence)],
            ]}
        if name == "raw":
            f = self.by_id.get(focus) if focus else None
            seqs = list(f.evidence[:12]) if f else []
            rows = []
            for s in seqs:
                e = self.res.log[s]
                data = e.data
                brief = ", ".join(f"{k}: {v}" for k, v in list(data.items())[:4] if not isinstance(v, (dict, list)))
                rows.append({"seq": e.seq, "t": int(e.t), "kind": e.kind, "node": e.node, "data": brief[:90], "hash": e.hash[:12], "prev": e.prev[:12]})
            return {"rows": rows, "total": len(f.evidence) if f else 0}
        return None

    def tamper(self) -> str:
        """Change one fact in a copy of the log and verify the copy."""
        rows = self.res.log.export()
        target = None
        conc = next((f for f in self.findings if f.kind == "group_concentration"), None)
        members = set(self.res.graph.neighbours(conc.facts["group"])) if conc else set()
        for r in rows:
            if r["kind"] == "payment" and (not members or r["node"] in members):
                target = r
        if target is None:
            target = rows[len(rows) // 2]
        body = json.loads(target["body"])
        field = "days_late" if "days_late" in body["data"] else next(iter(body["data"]))
        before = body["data"][field]
        after = (before - 5) if isinstance(before, (int, float)) else f"{before}?"
        body["data"][field] = after
        target["body"] = canonical(body)
        try:
            verify_rows(rows, self.res.log.keys, self.res.log.head())
            caught, problem = False, ""
        except TamperError as exc:
            caught, problem = True, str(exc)
        return json.dumps({
            "seq": target["seq"], "field": field, "before": before, "after": after, "node": target["node"],
            "caught": caught, "problem": problem, "problem_es": _problem_es(problem),
        }, ensure_ascii=False)


_PROBLEMS_ES = {
    "content does not match its hash": "su contenido ya no coincide con su huella, así que todo lo que viene detrás deja de ser fiable.",
    "chain broken": "la cadena está rota en ese punto.",
    "bad signature": "la firma no corresponde.",
    "sequence broken": "falta o sobra un evento.",
    "does not match the signed body": "un campo no coincide con lo firmado.",
}


def _problem_es(problem: str) -> str:
    for en, es in _PROBLEMS_ES.items():
        if en in problem:
            return es
    return problem
