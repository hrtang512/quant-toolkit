"""Black-Scholes European option pricing, vega, and Newton implied volatility."""

from __future__ import annotations

import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm

from .optimize import newton_root

__all__ = ["bs_price", "bs_vega", "implied_vol"]


def _validate(S: float, K: float, T: float, sigma: float, kind: str) -> None:
    if S <= 0 or K <= 0 or T <= 0:
        raise ValueError("S, K and T must be positive.")
    if sigma <= 0:
        raise ValueError("sigma must be positive.")
    if kind not in ("call", "put"):
        raise ValueError("kind must be 'call' or 'put'.")


def _d1_d2(S: float, K: float, T: float, r: float, sigma: float, q: float) -> tuple[float, float]:
    vol_sqrt_t = sigma * np.sqrt(T)
    d1 = (np.log(S / K) + (r - q + 0.5 * sigma**2) * T) / vol_sqrt_t
    return d1, d1 - vol_sqrt_t


def bs_price(
    S: float, K: float, T: float, r: float, sigma: float, kind: str = "call", q: float = 0.0
) -> float:
    """Black-Scholes price of a European call or put with continuous dividend yield q."""
    _validate(S, K, T, sigma, kind)
    d1, d2 = _d1_d2(S, K, T, r, sigma, q)
    df_s, df_k = S * np.exp(-q * T), K * np.exp(-r * T)
    if kind == "call":
        return float(df_s * norm.cdf(d1) - df_k * norm.cdf(d2))
    return float(df_k * norm.cdf(-d2) - df_s * norm.cdf(-d1))


def bs_vega(S: float, K: float, T: float, r: float, sigma: float, q: float = 0.0) -> float:
    """dPrice/dsigma (identical for calls and puts)."""
    _validate(S, K, T, sigma, "call")
    d1, _ = _d1_d2(S, K, T, r, sigma, q)
    return float(S * np.exp(-q * T) * norm.pdf(d1) * np.sqrt(T))


def implied_vol(
    price: float,
    S: float,
    K: float,
    T: float,
    r: float,
    kind: str = "call",
    q: float = 0.0,
    tol: float = 1e-10,
) -> float:
    """Implied volatility by Newton's method on sigma -> bs_price(sigma) - price.

    Starts from sigma0 = sqrt(2 |ln(F/K)| / T) (the inflection point of price in sigma,
    floored at 0.1). Falls back to Brent's method on [1e-6, 10] if Newton fails, e.g.
    when vega underflows far from the money.
    """
    _validate(S, K, T, 1.0, kind)
    df_s, df_k = S * np.exp(-q * T), K * np.exp(-r * T)
    lower = max(df_s - df_k, 0.0) if kind == "call" else max(df_k - df_s, 0.0)
    upper = df_s if kind == "call" else df_k
    if not lower < price < upper:
        raise ValueError(f"price must lie strictly within no-arbitrage bounds ({lower:.6g}, {upper:.6g}).")

    def f(sig: float) -> float:
        return bs_price(S, K, T, r, sig, kind, q) - price

    def fprime(sig: float) -> float:
        return bs_vega(S, K, T, r, sig, q) if sig > 0 else 0.0  # 0 -> Newton gives up

    forward = S * np.exp((r - q) * T)
    sigma0 = max(np.sqrt(2.0 * abs(np.log(forward / K)) / T), 0.1)
    res = newton_root(lambda s: f(s) if s > 0 else -price, fprime, sigma0, tol=tol)
    if res.converged and res.root > 0:
        return res.root
    return float(brentq(f, 1e-6, 10.0, xtol=tol))
