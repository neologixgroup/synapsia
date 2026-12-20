"""Benchmark: SynapsIA on the synthetic fintech, seeds 1-10.

Settings were tuned on seed 0 only. Run from the repository root:

    python benchmarks/fintech_benchmark.py

Writes benchmarks/results/fintech.json and prints a summary table.
"""

from __future__ import annotations

import json
import statistics
import sys
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from synapsia.sim.run import Config, run  # noqa: E402

SEEDS = range(1, 11)
METHODS = {
    "SynapsIA, threshold 16": dict(alert_threshold=16.0),
    "SynapsIA, threshold 20": dict(alert_threshold=20.0),
    "SynapsIA, threshold 20, no propagation": dict(alert_threshold=20.0, propagate=False),
}
REFERENCE = "SynapsIA, threshold 20"


def mean(xs):
    xs = [x for x in xs if x is not None]
    return statistics.mean(xs) if xs else None


def main() -> None:
    rows: dict[str, list[dict]] = {}
    configs: dict[str, dict] = {}
    science = []
    for seed in SEEDS:
        for name, kw in METHODS.items():
            cfg = Config(seed=seed, **kw)
            configs[name] = {k: v for k, v in asdict(cfg).items() if k != "seed"}
            r = run(cfg)
            rows.setdefault(name, []).append(r.detection["synapsia"])
            if name == REFERENCE:
                for key, d in r.detection.items():
                    if key.startswith("rule_"):
                        k = key.split("_")[1][3:]
                        label = f"Rule: {k} days past due" + (", 30-day cure period" if "cure" in key else "")
                        rows.setdefault(label, []).append(d)
                science.append({
                    "seed": seed,
                    "verdicts": r.verdicts,
                    "correct_law": r.correct_law,
                    "false_laws": r.false_laws,
                    "wrong_condition_laws": r.wrong_condition_laws,
                    "realized_effect": r.realized_effect,
                    "laws": r.laws,
                    "events": r.events,
                    "chain_ok": r.chain_ok,
                })
        print(f"seed {seed} done", flush=True)

    summary = {}
    for name, ds in rows.items():
        summary[name] = {
            "recall": mean(d["recall"] for d in ds),
            "lead_days_mean_of_seed_medians": mean(d["median_lead_days"] for d in ds),
            "precision": mean(d["precision"] for d in ds),
            "false_alarms_per_1000": mean(d["false_alarms_per_1000"] for d in ds),
            "alarms_on_healthy_per_1000": mean(d["alarms_on_healthy_per_1000"] for d in ds),
        }

    correct = sum(s["correct_law"] for s in science)
    false_laws = sum(s["false_laws"] for s in science)
    wrong = sum(s["wrong_condition_laws"] for s in science)
    pairs = [
        (l, s["realized_effect"])
        for s in science
        for l in s["laws"]
        if l["hypothesis"] == "reminder_2d_before" and l["condition"] == "income=payday"
    ]
    covered = sum(1 for l, real in pairs if real is not None and l["low"] <= real <= l["high"])

    out = Path(__file__).parent / "results"
    out.mkdir(exist_ok=True)
    (out / "fintech.json").write_text(
        json.dumps({"seeds": list(SEEDS), "configs": configs, "detection": summary, "science": science}, indent=2, default=str)
    )

    print("\nDetection (mean over seeds 1-10; lead = mean of per-seed medians)")
    print(f"{'method':48s} {'recall':>7s} {'lead':>6s} {'prec.':>6s} {'false/1k':>9s}")
    for name, s in summary.items():
        print(f"{name:48s} {s['recall']:7.2f} {s['lead_days_mean_of_seed_medians']:6.1f} {s['precision']:6.2f} {s['false_alarms_per_1000']:9.1f}")
    print("\nDiscovery (attributes: income, sector, decoy coin)")
    print(f"correct law (reminder 2 days before, income=payday): {correct}/{len(science)} seeds")
    print(f"laws with a wrong or too broad condition: {wrong}")
    print(f"false laws (no real effect): {false_laws}")
    if pairs:
        est = statistics.mean(l["effect"] for l, _ in pairs)
        real = statistics.mean(r for _, r in pairs if r is not None)
        print(f"estimated effect: mean {est:+.2f} days; realized true effect: mean {real:+.2f}; interval covers it in {covered}/{len(pairs)}")


if __name__ == "__main__":
    main()
