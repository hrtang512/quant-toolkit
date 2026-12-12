"""Simulate GARCH(1,1) returns, fit the model by MLE, and forecast volatility.

Run from the repository root:  python examples/garch_forecast.py
Saves a figure to examples/figures/garch_forecast.png.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from quant_toolkit.volatility import GARCHParams, fit_garch, simulate_garch

TRUE = GARCHParams(mu=5e-4, omega=1e-6, alpha=0.08, beta=0.90)
N_OBS, HORIZON, SEED = 3000, 250, 42


def main() -> None:
    returns, true_sigma2 = simulate_garch(N_OBS, TRUE, seed=SEED)
    fit = fit_garch(returns)
    p = fit.params

    print(f"{'param':<8}{'true':>12}{'fitted':>12}")
    for name in ("mu", "omega", "alpha", "beta"):
        print(f"{name:<8}{getattr(TRUE, name):>12.3e}{getattr(p, name):>12.3e}")
    print(f"{'alpha+beta':<8}{TRUE.persistence:>10.4f}{p.persistence:>12.4f}")
    ann = lambda v: np.sqrt(252 * v)  # noqa: E731  annualised vol from daily variance
    print(f"long-run vol (ann.): true {ann(TRUE.unconditional_variance):.2%}, "
          f"fitted {ann(p.unconditional_variance):.2%}")
    corr = np.corrcoef(np.sqrt(fit.sigma2[100:]), np.sqrt(true_sigma2[100:]))[0, 1]
    print(f"corr(fitted sigma_t, true sigma_t), t > 100: {corr:.4f}")

    forecast = fit.forecast(HORIZON)
    print(f"forecast vol (ann.): 1-day {ann(forecast[0]):.2%}, {HORIZON}-day {ann(forecast[-1]):.2%}")

    t = np.arange(N_OBS)
    t_f = np.arange(N_OBS, N_OBS + HORIZON)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    ax1.plot(t, returns, lw=0.6, color="0.35")
    ax1.set_ylabel("daily return")
    ax1.set_title("Simulated GARCH(1,1) returns")
    ax2.plot(t, ann(true_sigma2), lw=0.9, color="0.6", label="true volatility")
    ax2.plot(t, ann(fit.sigma2), lw=0.9, color="C0", label="fitted (filtered) volatility")
    ax2.plot(t_f, ann(forecast), lw=1.5, color="C1", label=f"{HORIZON}-day forecast")
    ax2.axhline(ann(p.unconditional_variance), ls="--", lw=0.8, color="C1", label="fitted long-run level")
    ax2.set_ylabel("annualised volatility")
    ax2.set_xlabel("day")
    ax2.legend(frameon=False, fontsize=8, loc="upper left")
    for ax in (ax1, ax2):
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    out = Path(__file__).parent / "figures" / "garch_forecast.png"
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=130)
    print(f"saved {out.relative_to(Path.cwd()) if out.is_relative_to(Path.cwd()) else out}")


if __name__ == "__main__":
    main()
