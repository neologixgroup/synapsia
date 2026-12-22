# SynapsIA

**A network core that knows what to expect, notices what deviates or goes missing, and finds causes with safe experiments.**

SynapsIA watches a network of many units (borrowers, merchants, shipments, devices), keeps a living expectation for each of them, and stays silent while things go as expected. When something deviates, or when something that should have happened does not, it raises an alert with the reasons that built it. When nobody knows *why* something happens, it tests hypotheses with small, reversible experiments and keeps what it learns as readable, auditable laws.

> Status: **version 0.2, research preview.** The core, a benchmark simulator and an agent that explains its findings work and are tested. It is not production software. See [results and honest limits](#results-and-honest-limits).

**[Try the demo in your browser →](https://neologixgroup.github.io/synapsia/)** A simulated fintech with 2,000 borrowers and hidden causes. SynapsIA runs inside the page (Python compiled to WebAssembly with Pyodide): no server, no data sent anywhere. The demo is in Spanish.

## Why

Most data systems store what happened and leave it to people to notice what matters. Most prediction systems learn correlations and cannot say what would happen if you acted. SynapsIA closes the loop:

**fact → expectation → surprise → hypothesis → experiment → law → better expectation**

Facts, actions (executed and refused), alerts, experiment assignments, experiment results and confirmed laws are written to a signed, append-only log. Expectations and risk scores are derived state: they can be recomputed from the facts.

## The pieces

| Module | What it does |
| --- | --- |
| `events` | **Exact memory.** Append-only event log, hash-chained and signed per source. Stores the exact text it hashed, so verification survives a trip through a database. `head()` gives the length and last hash to publish or sign, which makes truncation detectable. `verify_rows` checks an exported log anywhere. |
| `expectations` | **Living expectations.** Two per node and metric: a *baseline* that learns only from facts free of experiments (the control group), and an *alert* expectation that adds the effects of the laws being applied. Under a law, the baseline keeps learning from facts corrected by the law's effect. The absence of an expected fact produces surprise too. |
| `graph` + `core` | **Propagation.** Risky surprise accumulates per node and spreads to directly connected nodes. Group nodes (a sector, a zone) have their own expectation and only pass pressure on when the group itself is surprised, so everyday noise cancels out. |
| `actions` | **Actions with permission.** Agents never write directly: typed actions, per-agent policies, budgets, human approval rules, a global pause, and compensation instead of deletion. Refusals are logged with their reason. |
| `science` | **Continuous science.** Randomised, non-overlapping groups; effects measured against the baseline; replication before confirmation. The engine is given candidate attributes, not the answer: it tests which attribute, if any, explains a different effect between groups and writes the law for that condition. |
| `findings` | **Findings with proof.** What the engine can claim, as structured facts plus the sequence numbers of the log events that back them: groups where alerts pile up beyond chance, confirmed laws, discarded hypotheses, the state of the chain. Read from the signed log, so anyone with the log can recompute them. |
| `verify` | **The confidence layer.** Every sentence an agent wants to say cites findings; every number in it must come from those findings, rounded as written. Anything else is blocked and counted. It does not understand language, so it cannot be talked round. |
| `narrate` | **An agent with no language model.** Short answers to a few intents (summary, why, show me, prove it, everything, one group), built from fixed templates and passed through the confidence layer. Domain words come from a vocabulary, so the same narrator serves a fintech or a delivery network. |
| `sql/001_synapsia_core.sql` | PostgreSQL schema in its own `synapsia` schema: append-only triggers, chain and hash checks, revoked update/delete rights and a recommended non-owner writer role. |

Laws are plain text that people can read and argue with. This one was found in benchmark seed 1, where three attributes (income pattern, sector and a random decoy) were offered as possible conditions:

```yaml
law: reminder_2d_before__income_payday
says: "A reminder 2 days before the due date reduces days_late by 2.89 (condition: income=payday)"
action: send_reminder
params: {when: 2_days_before}
metric: days_late
condition: income=payday
evidence: {rounds: 2, units: 603, effect: -2.89, interval: [-3.17, -2.62]}
status: confirmed
```

The reminder really moved those payments by 2.66 days on average in that run (nominally 3, but borrowers who had already paid before the reminder could not change).

## Quick start

```bash
git clone https://github.com/neologixgroup/synapsia.git
cd synapsia
python -m pip install -e ".[dev]"
python -m pytest
python benchmarks/fintech_benchmark.py
```

No runtime dependencies beyond the Python standard library (3.10+).

```python
from synapsia import EventLog, Graph, MetricSpec, SynapsIANetworkCore

log = EventLog()
log.register_source("operator", b"a-secret-key")

core = SynapsIANetworkCore(log, "operator", Graph())
core.define_metric(MetricSpec("days_late", prior_mean=1.0, prior_var=9.0, min_var=1.0))

core.expect("inst-42", "borrower:42", "days_late", ref_t=30, group="retail")
# days pass and the payment never arrives: the absence itself raises the alert
for t in range(30, 60):
    for alert in core.tick(t):
        print(t, alert.node, alert.top_reason())   # 49 borrower:42 absence:days_late
```

## An agent that can only say what it can prove

Most people who decide on a system like this will not read a README. They will ask a question. So SynapsIA's findings are told by an agent that shows three lines by default and the evidence only when asked:

```python
from synapsia.sim.story import Demo

demo = Demo(seed=1)
print(demo.ask("Resumen"))      # the three things that matter, each with its proof
print(demo.ask("¿Por qué?"))    # why that group, with the chart data
print(demo.ask("Compruébalo"))  # the chain, the law, the discarded ideas
print(demo.tamper())            # change one fact in a copy of the log: verification fails
```

From seed 1 (every number below passed the confidence layer):

> El sector transporte concentra el 51 % de mis alertas (135 de 265), aunque solo es el 20 % de la cartera. Como grupo entero, se apartó de lo normal el día 134.
>
> Descubrí una causa: recordar el pago 2 días antes adelanta el cobro 2,9 días, pero solo a quienes cobran en quincena. Lo confirmé en 2 rondas con 603 prestatarios.

When the simulator's hidden truth is used (the real shock started on day 100, 34 days before the group as a whole crossed the line), the agent says so and labels it as hidden truth. Each finding records where its facts come from: the log, the configuration, or the simulator.

The demo page is built with `python web/build.py` (writes `site/index.html`).

## The benchmark

`benchmarks/fintech_benchmark.py` runs SynapsIA on a synthetic consumer-credit network (2,000 borrowers, 240 days) with hidden causes it never sees: a sector shock, background deterioration that often recovers on its own, sudden defaults, contagion between borrowers in the same zone, and three reminder hypotheses of which only one works, and only for borrowers who depend on a mid-month payday.

Settings were tuned on seed 0 only. Results are averaged over seeds 1 to 10.

**How detection is scored, the same way for every method.** Each method produces episodes: an alert that opens and later closes. A default is caught if an episode was open when it happened; the lead is how long that episode had been open. An episode that closes without a default is a false alarm. Rules are scored twice: closing as soon as the borrower is current again, and with a 30-day cure period, which is closer to how collections teams work and is the fair comparison, because SynapsIA's alerts also stay open until the risk falls back.

## Results and honest limits

**Discovery works.** Three reminder hypotheses, three candidate attributes, two replicated rounds:

- the true law (reminder two days before the due date, `income=payday`) was confirmed in **10 of 10** seeds, with the condition found by the engine;
- **0** false laws and **0** laws with a wrong or too broad condition;
- the estimated effect averaged **−2.72 days** against a realized true effect of **−2.69**;
- the 95% interval covered the realized effect in **7 of 10** seeds, fewer than the nominal 9 or 10. The intervals are probably too narrow and this needs investigating.

**Detection matches good rules; it does not beat them yet.**

| Method | Recall | Lead (days) | Precision | False alarms per 1,000 |
| --- | --- | --- | --- | --- |
| SynapsIA, threshold 16 | 1.00 | 65.5 | 0.76 | 25.4 |
| SynapsIA, threshold 20 | 1.00 | 39.0 | 0.87 | 10.9 |
| Rule: 15 days past due, 30-day cure | 1.00 | 75.0 | 0.76 | 28.2 |
| Rule: 20 days past due, 30-day cure | 1.00 | 40.0 | 0.87 | 10.8 |
| Rule: 30 days past due, 30-day cure | 1.00 | 30.0 | 1.00 | 0.0 |
| Rule: 15 days past due, no cure period | 1.00 | 45.0 | 0.41 | 89.7 |
| SynapsIA, threshold 20, no propagation | 1.00 | 26.9 | 0.90 | 7.2 |

Lead is the mean of the per-seed medians. At the same false-alarm level, SynapsIA gives about the same warning as a days-past-due rule with a cure period: slightly less than the 15-day rule, the same as the 20-day rule. In this simulator lateness is almost the only signal, and those rules measure it directly. Propagation adds about 12 days of warning at the cost of a few more alerts. The median lead also jumps between seeds because payments are monthly. Beating these rules is the next piece of work, and the benchmark is here so anyone can check whether a change really helps.

Other limits of version 0.2:

- the narrator speaks Spanish only and understands a handful of question types; the confidence layer checks numbers, not whether a true number is used in a misleading way (that is what the evidence links are for);

- signatures use HMAC per source; public-key signatures per device are planned;
- connection weights are declared, not learned;
- cold start uses declared groups instead of learned similarity between nodes;
- hypotheses are given, not yet proposed by a language model;
- the PostgreSQL schema was checked by hand against PostgreSQL 16 (append-only triggers, revoked rights, a log verified after a round trip), but there is no automated SQL test and no Python store for it yet.

## Roadmap

1. Detection that beats days-past-due rules with a cure period, and a second simulated world (a platform with 500 merchants).
2. Investigate interval coverage in the science engine.
3. A PostgreSQL store with verification on read, automated SQL tests and public-key signatures.
4. Learned connection strengths and similarity-based cold start.
5. Hypotheses proposed by a language model that only wakes up on unexplained surprises; experiment choice by expected information gain.
6. A language-model narrator for free conversation, behind the same confidence layer; English templates.

## Licence

Apache License 2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).

SynapsIA is developed by NeoLogiX (NLX).
