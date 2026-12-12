"""Compare Monte Carlo estimates with exact answers for several probability puzzles.

Run from the repository root:  python examples/montecarlo_puzzles.py
"""

import numpy as np

from quant_toolkit import montecarlo as mc
from quant_toolkit.options import bs_price, implied_vol


def row(name: str, est: mc.MCEstimate, exact: float) -> None:
    z = (est.estimate - exact) / est.std_error
    print(f"| {name:<38} | {est.estimate:>9.4f} | {est.std_error:>7.4f} | {exact:>9.4f} | {z:>+6.2f} |")


def main() -> None:
    print("| Quantity                               |  MC est. |    s.e. |     Exact |      z |")
    print("|----------------------------------------|---------:|--------:|----------:|-------:|")
    for pat in ("HTH", "HHT"):
        row(f"E[flips until {pat}]", mc.simulate_waiting_time(pat, 200_000, seed=1),
            mc.expected_waiting_time(pat))

    exact = mc.pattern_race_exact("HTH", "HHT")
    sim = mc.simulate_pattern_race("HTH", "HHT", 300_000, seed=2026)
    row("P(HTH before HHT)", sim["p_a_first"], exact["p_a_first"])
    row("E[flips in HTH-vs-HHT race]", sim["expected_flips"], exact["expected_flips"])
    row("E[flips given HTH wins race]", sim["expected_flips_given_a"], exact["expected_flips_given_a"])

    row("P(floor(Y/X) even), X,Y ~ U(0,1)", mc.simulate_floor_ratio_even(1_000_000, seed=42),
        mc.floor_ratio_even_exact())

    totals = mc.simulate_first_passage(300, 30, 200_000, seed=42)
    pmf = mc.first_passage_pmf(300, 30)
    row("P(d30 running total stops at 300)", mc.MCEstimate.from_samples(totals == 300), pmf[0])
    row("E[final total], d30 to reach 300", mc.MCEstimate.from_samples(totals),
        float(np.dot(300 + np.arange(30), pmf)))

    print("\nU(0, theta) estimators, theta = 10, n = 5 (MSE, 100k replications):")
    sim_mse = mc.simulate_uniform_max_estimators_mse(10.0, 5, 100_000, seed=0)
    for k, v in mc.uniform_max_estimators_mse_exact(10.0, 5).items():
        print(f"  {k:<13} MC {sim_mse[k]:.4f}   exact {v:.4f}")

    print("\nImplied vol round trip (S=100, T=0.5, r=3%, true sigma=25%):")
    for K in (80, 100, 120):
        price = bs_price(100, K, 0.5, 0.03, 0.25, "call")
        print(f"  K={K:<4} call {price:8.4f} -> implied vol {implied_vol(price, 100, K, 0.5, 0.03):.10f}")


if __name__ == "__main__":
    main()
