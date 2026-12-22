# Architecture

SynapsIA turns facts into expectations, surprises, experiments and laws, and records every step.

```
facts ──► exact memory (signed log) ──► living expectations ──► surprise / absence
                                              ▲                        │
                                              │                        ▼
                         confirmed laws ◄── continuous science ◄── risk + propagation ──► alerts
                                              │
                                              ▼
                                   actions with permission ──► back into the log
```

## Rules that do not change

1. **No number comes out of a neural network.** Figures always come from the exact memory. Learned components decide where to look and what to expect.
2. **Two expectations per node.** The baseline learns only from facts that happened without intervention and is the control for every experiment. The alert expectation adds the effect of the laws being applied.
3. **A law is confirmed only when it repeats**, with the same sign, in independent rounds.
4. **No agent writes directly.** Every change goes through a typed action, a policy and, where the policy says so, a human.
5. **Nothing is deleted.** Corrections are compensating events.

## Version 0.1 versus the full design

| Layer | In 0.1 | Planned |
| --- | --- | --- |
| Perception | The operator sends clean events | Ingestion that turns messy inputs into events |
| Exact memory | In-memory log; PostgreSQL schema | PostgreSQL store, public-key signatures |
| Neural memory | Declared groups for cold start | Learned similarity between nodes |
| Semantic layer | Metrics declared with `MetricSpec` | Shared metric definitions |
| Living expectations | Exponentially weighted estimators, absence surprise, group nodes | Families of small prediction models |
| Continuous science | Given hypotheses, randomised groups, replication | Hypotheses proposed by a language model, experiment choice by expected information gain |
| Actions with permission | Typed actions, policies, budgets, approval, pause, compensation | Per-node schedules, simulation before activation |
| Router, agents, API | Not yet | Query router and API |

## From findings to words (version 0.2)

```
signed log ──► findings (facts + event numbers) ──► narrator (templates) ──► confidence layer ──► answer
                     ▲                                                          │
                     └──────────────── "prove it": the cited events ◄───────────┘
```

* `findings.collect(log, graph)` reads what the log supports: chain integrity, groups whose alerts exceed what their size explains (`z` ≥ 3), confirmed laws and discarded hypotheses. Facts that need something outside the log (a score against a simulator's hidden truth) live in findings whose `source` says so.
* `narrate.Narrator` answers a few intents with Spanish templates. Every sentence names the findings it uses.
* `verify.check` accepts a sentence only if each number in it can be read from the cited findings, rounded as written (as is, absolute, or as a percentage of a share). Digits inside proper names ("la zona 13") are declared and skipped. Blocked sentences are dropped and counted, and the interface shows the count.
* The core logs two things for this: what was expected with every observed fact, and when a whole group starts and stops deviating (`group_surprise`, `group_settled`).
