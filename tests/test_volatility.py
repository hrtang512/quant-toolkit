import numpy as np
import pytest

from quant_toolkit.volatility import (
    GARCHParams,
    fit_garch,
    forecast_variance,
    garch_neg_loglik,
    garch_variance,
    simulate_garch,
)

TRUE = GARCHParams(mu=5e-4, omega=1e-6, alpha=0.08, beta=0.90)


@pytest.fixture(scope="module")
def returns():
    r, _ = simulate_garch(5000, TRUE, seed=0)
    return r


def test_simulation_is_reproducible_and_matches_filter():
    r1, s1 = simulate_garch(500, TRUE, seed=7)
    r2, s2 = simulate_garch(500, TRUE, seed=7)
    np.testing.assert_array_equal(r1, r2)
    # The vectorised filter must reproduce the simulation's own variance path.
    filtered = garch_variance(r1 - TRUE.mu, TRUE.omega, TRUE.alpha, TRUE.beta, s1[0])
    np.testing.assert_allclose(filtered, s1, rtol=1e-10)


def test_sample_variance_near_unconditional(returns):
    assert np.var(returns) == pytest.approx(TRUE.unconditional_variance, rel=0.15)


def test_mle_recovers_parameters(returns):
    fit = fit_garch(returns)
    assert fit.converged
    assert fit.params.alpha == pytest.approx(TRUE.alpha, abs=0.02)
    assert fit.params.beta == pytest.approx(TRUE.beta, abs=0.03)
    assert fit.params.persistence == pytest.approx(TRUE.persistence, abs=0.01)
    assert fit.params.persistence < 1
    assert fit.params.unconditional_variance == pytest.approx(TRUE.unconditional_variance, rel=0.25)


def test_mle_beats_true_parameters_in_likelihood(returns):
    fit = fit_garch(returns)
    nll_true = garch_neg_loglik([TRUE.mu, TRUE.omega, TRUE.alpha, TRUE.beta], returns)
    assert fit.neg_loglik <= nll_true + 1e-6
    p = fit.params
    assert fit.neg_loglik == pytest.approx(garch_neg_loglik([p.mu, p.omega, p.alpha, p.beta], returns), rel=1e-9)


def test_forecast_one_step_and_mean_reversion():
    eps, s2 = 0.03, 4e-4
    f = forecast_variance(TRUE, eps, s2, horizon=500)
    assert f[0] == pytest.approx(TRUE.omega + TRUE.alpha * eps**2 + TRUE.beta * s2)
    assert np.all(np.diff(f) < 0)  # starts above vbar, decays monotonically
    assert f[-1] == pytest.approx(TRUE.unconditional_variance, rel=1e-3)
    # Matches the expectation recursion E[s2_{k+1}] = omega + (alpha + beta) E[s2_k].
    rec = [f[0]]
    for _ in range(4):
        rec.append(TRUE.omega + TRUE.persistence * rec[-1])
    np.testing.assert_allclose(f[:5], rec)


def test_validation():
    with pytest.raises(ValueError):
        GARCHParams(0.0, -1e-6, 0.1, 0.8)
    with pytest.raises(ValueError):
        GARCHParams(0.0, 1e-6, 0.5, 0.6).unconditional_variance
    with pytest.raises(ValueError):
        fit_garch(np.zeros(10))
