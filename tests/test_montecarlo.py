import numpy as np
import pytest

from quant_toolkit import montecarlo as mc

Z = 4.0  # tolerance in standard errors; with fixed seeds these are deterministic anyway


def within(est: mc.MCEstimate, truth: float) -> bool:
    return abs(est.estimate - truth) < Z * est.std_error


@pytest.mark.parametrize("pattern, expected", [("HTH", 10), ("HHT", 8), ("HH", 6), ("HT", 4), ("HHH", 14)])
def test_waiting_time_closed_form(pattern, expected):
    assert mc.expected_waiting_time(pattern) == pytest.approx(expected)


def test_waiting_time_biased_coin():
    # E[time to H] = 1/p
    assert mc.expected_waiting_time("H", p=0.2) == pytest.approx(5.0)


@pytest.mark.parametrize("pattern", ["HTH", "HHT"])
def test_waiting_time_simulation(pattern):
    est = mc.simulate_waiting_time(pattern, n_trials=100_000, seed=1)
    assert within(est, mc.expected_waiting_time(pattern))


def test_pattern_race_exact_values():
    res = mc.pattern_race_exact("HTH", "HHT")
    assert res["p_a_first"] == pytest.approx(1 / 3)
    assert res["expected_flips"] == pytest.approx(6.0)
    assert res["expected_flips_given_a"] == pytest.approx(16 / 3)


def test_pattern_race_simulation_matches_exact():
    exact = mc.pattern_race_exact("HTH", "HHT")
    sim = mc.simulate_pattern_race("HTH", "HHT", n_trials=200_000, seed=2026)
    for key, value in exact.items():
        assert within(sim[key], value), key


def test_pattern_race_rejects_nested_patterns():
    with pytest.raises(ValueError):
        mc.pattern_race_exact("HT", "HTH")


def test_first_passage_pmf():
    pmf = mc.first_passage_pmf(300, 30)
    assert pmf.sum() == pytest.approx(1.0)
    assert np.all(np.diff(pmf) < 0)  # the target itself is the most likely final total
    # Renewal theory limit: P(overshoot = k) -> (sides - k) / sum(1..sides)
    np.testing.assert_allclose(pmf, (30 - np.arange(30)) / 465, atol=1e-6)


def test_first_passage_small_case_by_enumeration():
    # target 2 with a 2-sided die: totals 2 (via 1+1 or 2) or 3 (via 1+2).
    np.testing.assert_allclose(mc.first_passage_pmf(2, 2), [0.75, 0.25])


def test_first_passage_simulation():
    totals = mc.simulate_first_passage(300, 30, n_trials=100_000, seed=42)
    assert totals.min() >= 300 and totals.max() <= 329
    pmf = mc.first_passage_pmf(300, 30)
    freq = np.bincount(totals - 300, minlength=30) / totals.size
    se = np.sqrt(pmf * (1 - pmf) / totals.size)
    assert np.all(np.abs(freq - pmf) < Z * se)


def test_floor_ratio_even():
    est = mc.simulate_floor_ratio_even(n_trials=1_000_000, seed=42)
    assert mc.floor_ratio_even_exact() == pytest.approx(1 - np.log(2) / 2)
    assert within(est, mc.floor_ratio_even_exact())


@pytest.mark.parametrize("n", [1, 5, 30])
def test_uniform_estimators(n):
    exact = mc.uniform_max_estimators_mse_exact(10.0, n)
    sim = mc.simulate_uniform_max_estimators_mse(10.0, n, reps=100_000, seed=0)
    for key in exact:
        assert sim[key] == pytest.approx(exact[key], rel=0.03), key
    # The unbiased max estimator dominates the method-of-moments estimator for n > 1.
    if n > 1:
        assert exact["unbiased_max"] < exact["max"] < exact["twice_mean"]


def test_ci_contains_estimate():
    est = mc.MCEstimate.from_samples(np.array([0.0, 1.0, 2.0, 3.0]))
    lo, hi = est.ci95
    assert lo < est.estimate < hi


def test_bad_inputs():
    with pytest.raises(ValueError):
        mc.expected_waiting_time("HXH")
    with pytest.raises(ValueError):
        mc.expected_waiting_time("HT", p=1.0)
    with pytest.raises(ValueError):
        mc.first_passage_pmf(0, 6)
