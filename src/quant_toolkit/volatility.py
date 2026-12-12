"""GARCH(1,1) volatility model: simulation, Gaussian MLE, and variance forecasts.

Model::

    r_t       = mu + eps_t,        eps_t = sigma_t * z_t,   z_t ~ N(0, 1)
    sigma_t^2 = omega + alpha * eps_{t-1}^2 + beta * sigma_{t-1}^2

with omega > 0, alpha >= 0, beta >= 0 and alpha + beta < 1 (covariance stationarity).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import minimize
from scipy.signal import lfilter

__all__ = [
    "GARCHParams",
    "GARCHFit",
    "simulate_garch",
    "garch_variance",
    "garch_neg_loglik",
    "fit_garch",
    "forecast_variance",
]


@dataclass(frozen=True)
class GARCHParams:
    """Parameters of a GARCH(1,1) model with constant mean."""

    mu: float
    omega: float
    alpha: float
    beta: float

    def __post_init__(self) -> None:
        if self.omega <= 0:
            raise ValueError("omega must be positive.")
        if self.alpha < 0 or self.beta < 0:
            raise ValueError("alpha and beta must be non-negative.")

    @property
    def persistence(self) -> float:
        """alpha + beta; controls how fast shocks to variance decay."""
        return self.alpha + self.beta

    @property
    def unconditional_variance(self) -> float:
        """Long-run variance omega / (1 - alpha - beta)."""
        if self.persistence >= 1:
            raise ValueError("Unconditional variance is undefined when alpha + beta >= 1.")
        return self.omega / (1.0 - self.persistence)


def simulate_garch(
    n: int, params: GARCHParams, seed: int | np.random.Generator | None = None
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Simulate ``n`` returns; returns ``(returns, sigma2)``.

    The recursion starts from the unconditional variance, so ``alpha + beta < 1`` is required.
    """
    if n < 1:
        raise ValueError("n must be a positive integer.")
    rng = np.random.default_rng(seed)
    z = rng.standard_normal(n)
    sigma2 = np.empty(n)
    eps = np.empty(n)
    sigma2[0] = params.unconditional_variance
    eps[0] = np.sqrt(sigma2[0]) * z[0]
    for t in range(1, n):
        sigma2[t] = params.omega + params.alpha * eps[t - 1] ** 2 + params.beta * sigma2[t - 1]
        eps[t] = np.sqrt(sigma2[t]) * z[t]
    return params.mu + eps, sigma2


def garch_variance(
    eps: ArrayLike, omega: float, alpha: float, beta: float, sigma2_0: float
) -> NDArray[np.float64]:
    """Filter conditional variances sigma_t^2 from residuals ``eps`` (vectorised IIR filter)."""
    eps = np.asarray(eps, dtype=float)
    x = np.empty_like(eps)
    x[0] = sigma2_0
    x[1:] = omega + alpha * eps[:-1] ** 2
    # sigma2_t - beta * sigma2_{t-1} = x_t
    return lfilter([1.0], [1.0, -beta], x)


def garch_neg_loglik(theta: ArrayLike, returns: ArrayLike, sigma2_0: float | None = None) -> float:
    """Gaussian negative log-likelihood at ``theta = (mu, omega, alpha, beta)``.

    ``sigma2_0`` defaults to the sample variance of the returns (a common backcast choice).
    """
    mu, omega, alpha, beta = (float(v) for v in theta)
    r = np.asarray(returns, dtype=float)
    eps = r - mu
    s0 = float(np.var(r)) if sigma2_0 is None else sigma2_0
    sigma2 = garch_variance(eps, omega, alpha, beta, s0)
    if np.any(sigma2 <= 0) or not np.all(np.isfinite(sigma2)):
        return np.inf
    return 0.5 * float(np.sum(np.log(2 * np.pi) + np.log(sigma2) + eps**2 / sigma2))


@dataclass(frozen=True)
class GARCHFit:
    """Result of :func:`fit_garch`."""

    params: GARCHParams
    neg_loglik: float
    sigma2: NDArray[np.float64]
    last_eps: float
    converged: bool

    def forecast(self, horizon: int) -> NDArray[np.float64]:
        """Variance forecasts for steps 1..horizon after the last observation."""
        return forecast_variance(self.params, self.last_eps, float(self.sigma2[-1]), horizon)


def fit_garch(returns: ArrayLike) -> GARCHFit:
    """Fit GARCH(1,1) by Gaussian maximum likelihood (SLSQP, alpha + beta < 1 enforced).

    Returns are standardised by their sample std before optimisation for numerical
    conditioning; ``mu`` and ``omega`` are mapped back to the original scale.
    """
    r = np.asarray(returns, dtype=float)
    if r.ndim != 1 or r.size < 50:
        raise ValueError("returns must be a 1-D array with at least 50 observations.")
    if not np.all(np.isfinite(r)):
        raise ValueError("returns contain non-finite values.")
    scale = float(np.std(r))
    if scale == 0:
        raise ValueError("returns have zero variance.")
    z = r / scale

    x0 = np.array([z.mean(), 0.05, 0.05, 0.90])  # var(z) = 1 -> omega = 1 - alpha - beta
    bounds = [(None, None), (1e-8, 10.0), (0.0, 1.0), (0.0, 1.0)]
    constraints = [{"type": "ineq", "fun": lambda th: 1.0 - 1e-6 - th[2] - th[3]}]
    res = minimize(
        garch_neg_loglik,
        x0,
        args=(z,),
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"maxiter": 500, "ftol": 1e-10},
    )
    mu_z, omega_z, alpha, beta = res.x
    params = GARCHParams(mu=mu_z * scale, omega=omega_z * scale**2, alpha=alpha, beta=beta)
    eps = r - params.mu
    sigma2 = garch_variance(eps, params.omega, alpha, beta, float(np.var(r)))
    # Change of variables r = scale * z adds n * log(scale) to the NLL.
    nll = float(res.fun) + r.size * np.log(scale)
    return GARCHFit(params, nll, sigma2, float(eps[-1]), bool(res.success))


def forecast_variance(
    params: GARCHParams, last_eps: float, last_sigma2: float, horizon: int
) -> NDArray[np.float64]:
    """k-step-ahead conditional variance forecasts, k = 1..horizon.

    sigma^2_{T+1} = omega + alpha * eps_T^2 + beta * sigma_T^2 and, for k >= 2,
    sigma^2_{T+k} = vbar + (alpha + beta)^(k-1) * (sigma^2_{T+1} - vbar).
    """
    if horizon < 1:
        raise ValueError("horizon must be >= 1.")
    one_step = params.omega + params.alpha * last_eps**2 + params.beta * last_sigma2
    vbar = params.unconditional_variance
    k = np.arange(horizon)
    return vbar + params.persistence**k * (one_step - vbar)
