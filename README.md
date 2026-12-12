# quant-toolkit

[![tests](https://github.com/hrtang512/quant-toolkit/actions/workflows/tests.yml/badge.svg)](https://github.com/hrtang512/quant-toolkit/actions/workflows/tests.yml)

A small Python library of quantitative methods, grown from my own study notebooks into tested code: GARCH(1,1) volatility
estimation and forecasting, Monte Carlo solutions to classic probability puzzles checked
against their exact answers, numerical linear algebra and Newton-type solvers (including a
Black-Scholes implied-volatility solver), and KL divergence with a knowledge-distillation loss.
Each method has type hints, input validation, and unit tests that compare it against a
closed form, a reference implementation, or a known textbook value.

## Modules

| Module | Contents |
|---|---|
| `quant_toolkit.volatility` | GARCH(1,1) simulation, vectorised variance filter, Gaussian negative log-likelihood, MLE fit (SLSQP with `alpha + beta < 1`), k-step variance forecast |
| `quant_toolkit.montecarlo` | Seeded, vectorised simulators with exact counterparts: coin-pattern waiting times (overlap formula), pattern races (absorbing Markov chain), dice first-passage distribution (renewal recursion), P(floor(Y/X) even), MSE of estimators for U(0, theta) |
| `quant_toolkit.linalg` | Cholesky decomposition from scratch, correlated normal sampling, SVD low-rank approximation (Eckart-Young), SVD pseudo-inverse |
| `quant_toolkit.optimize` | Newton root finding, division-free reciprocal iteration, Newton minimisation vs. gradient descent |
| `quant_toolkit.options` | Black-Scholes price and vega (with dividend yield), implied volatility by Newton's method with a Brent fallback |
| `quant_toolkit.divergence` | Discrete KL divergence, temperature softmax, cross-entropy, Hinton-style distillation loss |

## Quick start

```bash
git clone https://github.com/hrtang512/quant-toolkit.git
cd quant-toolkit
pip install -e ".[dev]"
```

```python
from quant_toolkit.volatility import GARCHParams, simulate_garch, fit_garch
from quant_toolkit.montecarlo import pattern_race_exact, simulate_pattern_race
from quant_toolkit.options import bs_price, implied_vol

# GARCH(1,1): simulate, fit by MLE, forecast variance 10 days ahead
true = GARCHParams(mu=5e-4, omega=1e-6, alpha=0.08, beta=0.90)
returns, _ = simulate_garch(3000, true, seed=42)
fit = fit_garch(returns)
print(fit.params.alpha, fit.params.beta, fit.forecast(10))

# Which comes first in fair coin flips, HTH or HHT?
print(pattern_race_exact("HTH", "HHT"))            # exact: P = 1/3, E[T | HTH wins] = 16/3
print(simulate_pattern_race("HTH", "HHT", seed=0))  # Monte Carlo estimates with standard errors

# Implied volatility round trip
price = bs_price(S=100, K=110, T=0.5, r=0.03, sigma=0.25, kind="call")
print(implied_vol(price, S=100, K=110, T=0.5, r=0.03, kind="call"))  # 0.25
```

## Results

Produced by the scripts in `examples/` (fixed seeds, so the numbers are reproducible).

**Monte Carlo vs. exact** (`python examples/montecarlo_puzzles.py`). z is
(estimate - exact) / standard error.

| Quantity | MC est. | s.e. | Exact | z |
|---|---:|---:|---:|---:|
| E[flips until HTH] | 9.9977 | 0.0170 | 10 | -0.13 |
| E[flips until HHT] | 7.9980 | 0.0110 | 8 | -0.18 |
| P(HTH before HHT) | 0.3335 | 0.0009 | 1/3 | +0.21 |
| E[flips in HTH-vs-HHT race] | 6.0039 | 0.0061 | 6 | +0.64 |
| E[flips given HTH wins the race] | 5.3460 | 0.0100 | 16/3 = 5.3333 | +1.27 |
| P(floor(Y/X) even), X, Y ~ U(0,1) | 0.6532 | 0.0005 | 1 - ln(2)/2 = 0.6534 | -0.46 |
| P(running total of d30 rolls first reaches 300 exactly) | 0.0640 | 0.0005 | 0.0645 | -0.93 |
| E[final total], d30 rolls until total >= 300 | 309.6951 | 0.0160 | 309.6667 | +1.77 |

Exact values come from the overlap formula for pattern waiting times, a fundamental-matrix
solve on the pattern-race Markov chain, and a renewal recursion for the dice problem (the
most likely stopping total is 300 itself, with probability close to the renewal limit 2/31).

For estimating theta from n = 5 draws of U(0, theta = 10) (100,000 replications), the
simulated MSEs are 4.746 (max), 6.651 (2 x mean) and 2.840 ((n+1)/n x max), against exact
values 4.762, 6.667 and 2.857.

**GARCH(1,1) estimation** (`python examples/garch_forecast.py`, 3,000 simulated daily returns):

| Parameter | True | MLE |
|---|---:|---:|
| omega | 1.000e-06 | 9.56e-07 |
| alpha | 0.080 | 0.071 |
| beta | 0.900 | 0.911 |
| alpha + beta | 0.980 | 0.982 |
| Long-run vol (annualised) | 11.22% | 11.46% |

The filtered conditional volatility has correlation 0.9986 with the true simulated
volatility. The forecast decays from 14.81% (1 day ahead) towards the fitted long-run
level of 11.46%.

![GARCH forecast](examples/figures/garch_forecast.png)

**Implied volatility.** Pricing calls at sigma = 25% (S = 100, T = 0.5, r = 3%, K = 80, 100,
120) and inverting returns 0.2500000000 in each case; the test suite checks round trips
for calls and puts across five strikes and volatilities from 10% to 150%.

## Tests

```bash
pip install -e ".[dev]"
pytest -q
```

The suite (102 tests, about 2 seconds) checks, among other things, that the GARCH MLE
recovers simulated parameters and attains a likelihood at least as high as the true
parameters; that every Monte Carlo estimate lies within 4 standard errors of its exact
value; that the from-scratch Cholesky matches `numpy.linalg.cholesky` and reconstructs A;
that Newton converges quadratically and the reciprocal iteration diverges outside
(0, 2/a); that implied volatility round-trips and Black-Scholes satisfies put-call parity;
and that KL divergence is non-negative, zero for identical inputs, and matches
`scipy.stats.entropy`. GitHub Actions runs the suite on Python 3.10, 3.11 and 3.12.

## License

MIT
