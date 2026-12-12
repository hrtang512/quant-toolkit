import numpy as np
import pytest

from quant_toolkit.options import bs_price, bs_vega, implied_vol


def test_known_value():
    # Hull, Options, Futures and Other Derivatives: S=42, K=40, r=10%, sigma=20%, T=0.5.
    assert bs_price(42, 40, 0.5, 0.10, 0.20, "call") == pytest.approx(4.76, abs=0.005)
    assert bs_price(42, 40, 0.5, 0.10, 0.20, "put") == pytest.approx(0.81, abs=0.005)


@pytest.mark.parametrize("K", [60, 90, 100, 110, 150])
def test_put_call_parity(K):
    S, T, r, q, sig = 100.0, 0.75, 0.04, 0.01, 0.3
    lhs = bs_price(S, K, T, r, sig, "call", q) - bs_price(S, K, T, r, sig, "put", q)
    assert lhs == pytest.approx(S * np.exp(-q * T) - K * np.exp(-r * T), abs=1e-10)


def test_vega_matches_finite_difference():
    h = 1e-5
    fd = (bs_price(100, 105, 1.0, 0.02, 0.25 + h) - bs_price(100, 105, 1.0, 0.02, 0.25 - h)) / (2 * h)
    assert bs_vega(100, 105, 1.0, 0.02, 0.25) == pytest.approx(fd, rel=1e-7)


@pytest.mark.parametrize("kind", ["call", "put"])
@pytest.mark.parametrize("K", [70, 85, 100, 120, 150])
@pytest.mark.parametrize("sigma", [0.1, 0.25, 0.6, 1.5])
def test_implied_vol_round_trip(kind, K, sigma):
    S, T, r = 100.0, 0.5, 0.03
    price = bs_price(S, K, T, r, sigma, kind)
    assert implied_vol(price, S, K, T, r, kind) == pytest.approx(sigma, rel=1e-6)


def test_implied_vol_rejects_arbitrage_prices():
    with pytest.raises(ValueError):
        implied_vol(120.0, 100, 100, 1.0, 0.0)  # call above spot
    with pytest.raises(ValueError):
        implied_vol(0.5, 100, 90, 1.0, 0.0)  # call below intrinsic
