# Contributing

Thanks for your interest in SynapsIA.

- **Run the tests** before opening a pull request: `python -m pytest`.
- **Claims need the benchmark.** A change that is meant to improve detection or discovery should include the output of `python benchmarks/fintech_benchmark.py` before and after. Tune on seed 0 only; report seeds 1 to 10.
- **The log is sacred.** Nothing may update or delete an event. Corrections are new events.
- **No number from a neural network.** Learned components may decide where to look or what to expect; reported figures always come from the event log.
- **Keep dependencies at zero** in the core unless there is a strong reason.

By contributing you agree that your contributions are licensed under the Apache License 2.0.
