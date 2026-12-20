from synapsia.sim.run import Config, run


def test_small_simulation_runs_end_to_end():
    r = run(Config(seed=3, n=400, days=200))
    assert r.chain_ok
    assert r.events > 1000
    assert set(r.detection) >= {"synapsia", "rule_dpd15", "rule_dpd30", "rule_dpd15_cure30"}
    for d in r.detection.values():
        assert 0.0 <= d["recall"] <= 1.0


def test_discovery_on_the_tuning_seed():
    r = run(Config(seed=0))
    assert r.correct_law
    assert r.false_laws == 0 and r.wrong_condition_laws == 0
