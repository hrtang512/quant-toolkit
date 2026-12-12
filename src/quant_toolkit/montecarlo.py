"""Monte Carlo simulators for classic probability puzzles, each paired with an exact answer.

Every simulator takes a ``seed`` (int or ``numpy.random.Generator``) and is vectorised
over trials. Exact counterparts use closed forms or small linear systems.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

__all__ = [
    "MCEstimate",
    "expected_waiting_time",
    "simulate_waiting_time",
    "pattern_race_exact",
    "simulate_pattern_race",
    "first_passage_pmf",
    "simulate_first_passage",
    "floor_ratio_even_exact",
    "simulate_floor_ratio_even",
    "uniform_max_estimators_mse_exact",
    "simulate_uniform_max_estimators_mse",
]

Seed = int | np.random.Generator | None


@dataclass(frozen=True)
class MCEstimate:
    """A Monte Carlo point estimate with its standard error."""

    estimate: float
    std_error: float
    n: int

    @property
    def ci95(self) -> tuple[float, float]:
        """Normal-approximation 95% Monte Carlo interval."""
        return self.estimate - 1.96 * self.std_error, self.estimate + 1.96 * self.std_error

    @classmethod
    def from_samples(cls, x: NDArray) -> "MCEstimate":
        x = np.asarray(x, dtype=float)
        return cls(float(x.mean()), float(x.std(ddof=1) / np.sqrt(x.size)), int(x.size))


def _check_pattern(pattern: str) -> str:
    if not pattern or set(pattern) - {"H", "T"}:
        raise ValueError("pattern must be a non-empty string of 'H' and 'T'.")
    return pattern


def _check_p(p: float) -> None:
    if not 0 < p < 1:
        raise ValueError("p must lie in (0, 1).")


def _check_trials(n_trials: int) -> None:
    if n_trials < 2:
        raise ValueError("n_trials must be at least 2.")


# --------------------------------------------------------------------------- coin patterns
def expected_waiting_time(pattern: str, p: float = 0.5) -> float:
    """Expected flips until ``pattern`` first appears (P(H) = p).

    Uses the overlap (Conway / martingale) formula E[T] = sum over k with
    prefix_k == suffix_k of 1 / P(prefix_k). For a fair coin: HTH -> 10, HHT -> 8.
    """
    _check_pattern(pattern)
    _check_p(p)
    total = 0.0
    for k in range(1, len(pattern) + 1):
        if pattern[:k] == pattern[-k:]:
            n_h = pattern[:k].count("H")
            total += 1.0 / (p**n_h * (1 - p) ** (k - n_h))
    return total


def _first_hits(
    patterns: list[str], n_trials: int, rng: np.random.Generator, p: float
) -> NDArray[np.int64]:
    """Flip coins on ``n_trials`` paths, each stopped when any pattern first appears.

    Returns an (n_trials, len(patterns)) array of 1-based first-hit times; -1 marks a
    pattern that had not appeared by the stopping time.
    """
    pats = [np.array([c == "H" for c in s]) for s in patterns]
    block = max(64, 2 * max(pat.size for pat in pats))
    hits = np.full((n_trials, len(pats)), -1, dtype=np.int64)
    active = np.arange(n_trials)
    history = np.empty((n_trials, 0), dtype=bool)  # flips of still-active paths
    while active.size:
        history = np.concatenate([history, rng.random((active.size, block)) < p], axis=1)
        for j, pat in enumerate(pats):
            windows = np.lib.stride_tricks.sliding_window_view(history, pat.size, axis=1)
            match = (windows == pat).all(axis=2)
            found = match.any(axis=1)
            hits[active[found], j] = match[found].argmax(axis=1) + pat.size
        done = (hits[active] > 0).any(axis=1)
        active, history = active[~done], history[~done]
    stop = np.where(hits > 0, hits, np.iinfo(np.int64).max).min(axis=1, keepdims=True)
    hits[hits > stop] = -1
    return hits


def simulate_waiting_time(
    pattern: str, n_trials: int = 100_000, p: float = 0.5, seed: Seed = None
) -> MCEstimate:
    """Monte Carlo estimate of the expected number of flips until ``pattern`` appears."""
    _check_pattern(pattern)
    _check_p(p)
    _check_trials(n_trials)
    rng = np.random.default_rng(seed)
    return MCEstimate.from_samples(_first_hits([pattern], n_trials, rng, p)[:, 0])


def _race_states(a: str, b: str) -> list[str]:
    return sorted({s[:k] for s in (a, b) for k in range(len(s))}, key=lambda s: (len(s), s))


def pattern_race_exact(a: str, b: str, p: float = 0.5) -> dict[str, float]:
    """Exact results for flipping until ``a`` or ``b`` appears, via an absorbing Markov chain.

    Returns ``p_a_first``, ``expected_flips`` and ``expected_flips_given_a`` (E[T | a first]).
    For a = "HTH", b = "HHT" and a fair coin: 1/3, 6 and 16/3.
    """
    _check_pattern(a)
    _check_pattern(b)
    _check_p(p)
    if a in b or b in a:
        raise ValueError("Neither pattern may contain the other.")
    states = _race_states(a, b)
    idx = {s: i for i, s in enumerate(states)}
    m = len(states)
    Q = np.zeros((m, m))
    r_a = np.zeros(m)
    for s in states:
        for c, pc in (("H", p), ("T", 1 - p)):
            nxt = s + c
            if nxt.endswith(a):
                r_a[idx[s]] += pc
            elif not nxt.endswith(b):
                while nxt not in idx:  # longest suffix that is a live prefix
                    nxt = nxt[1:]
                Q[idx[s], idx[nxt]] += pc
    N = np.linalg.inv(np.eye(m) - Q)  # fundamental matrix
    h = N @ r_a  # P(a wins | state)
    t = N @ np.ones(m)  # E[T | state]
    g = N @ h  # E[T * 1{a wins} | state]
    s0 = idx[""]
    return {
        "p_a_first": float(h[s0]),
        "expected_flips": float(t[s0]),
        "expected_flips_given_a": float(g[s0] / h[s0]),
    }


def simulate_pattern_race(
    a: str, b: str, n_trials: int = 100_000, p: float = 0.5, seed: Seed = None
) -> dict[str, MCEstimate]:
    """Monte Carlo counterpart of :func:`pattern_race_exact`."""
    _check_pattern(a)
    _check_pattern(b)
    _check_p(p)
    _check_trials(n_trials)
    rng = np.random.default_rng(seed)
    hits = _first_hits([a, b], n_trials, rng, p)
    a_wins = hits[:, 0] > 0
    stop = np.where(a_wins, hits[:, 0], hits[:, 1])
    return {
        "p_a_first": MCEstimate.from_samples(a_wins),
        "expected_flips": MCEstimate.from_samples(stop),
        "expected_flips_given_a": MCEstimate.from_samples(stop[a_wins]),
    }


# --------------------------------------------------------------------------- dice first passage
def first_passage_pmf(target: int, sides: int) -> NDArray[np.float64]:
    """Exact pmf of the running total of fair ``sides``-sided die rolls when it first reaches
    ``>= target``. Element k is P(final total = target + k), k = 0..sides-1.

    Uses the renewal probabilities u_s = P(running total ever equals s).
    """
    if target < 1 or sides < 2:
        raise ValueError("target must be >= 1 and sides >= 2.")
    u = np.zeros(target)
    u[0] = 1.0
    for s in range(1, target):
        u[s] = u[max(0, s - sides) : s].sum() / sides
    pmf = np.empty(sides)
    for k in range(sides):
        lo = max(0, target + k - sides)  # last pre-target total s needs s + roll = target + k
        pmf[k] = u[lo:target].sum() / sides
    return pmf


def simulate_first_passage(
    target: int = 300, sides: int = 30, n_trials: int = 100_000, seed: Seed = None
) -> NDArray[np.int64]:
    """Simulate final totals of repeated die rolls stopped once the total reaches ``target``."""
    if target < 1 or sides < 2:
        raise ValueError("target must be >= 1 and sides >= 2.")
    rng = np.random.default_rng(seed)
    totals = np.zeros(n_trials, dtype=np.int64)
    active = np.arange(n_trials)
    while active.size:
        totals[active] += rng.integers(1, sides + 1, size=active.size)
        active = active[totals[active] < target]
    return totals


# --------------------------------------------------------------------------- floor(Y / X) even
def floor_ratio_even_exact() -> float:
    """P(floor(Y / X) is even) for independent X, Y ~ U(0, 1); equals 1 - ln(2) / 2.

    P(floor = 0) = 1/2 and P(floor = k) = 1 / (2k(k+1)) for k >= 1; summing over even k
    gives 1/2 + (1 - ln 2) / 2.
    """
    return 1.0 - np.log(2.0) / 2.0


def simulate_floor_ratio_even(n_trials: int = 1_000_000, seed: Seed = None) -> MCEstimate:
    """Monte Carlo estimate of P(floor(Y / X) is even)."""
    _check_trials(n_trials)
    rng = np.random.default_rng(seed)
    x = 1.0 - rng.random(n_trials)  # in (0, 1], avoids division by zero
    y = rng.random(n_trials)
    return MCEstimate.from_samples(np.floor(y / x) % 2 == 0)


# --------------------------------------------------------------------------- U(0, theta) estimators
def uniform_max_estimators_mse_exact(theta: float, n: int) -> dict[str, float]:
    """Exact MSEs of three estimators of theta from n i.i.d. U(0, theta) draws.

    max: 2 theta^2 / ((n+1)(n+2));  2*mean: theta^2 / (3n);
    (n+1)/n * max (unbiased): theta^2 / (n(n+2)).
    """
    if theta <= 0 or n < 1:
        raise ValueError("theta must be positive and n >= 1.")
    t2 = theta**2
    return {
        "max": 2 * t2 / ((n + 1) * (n + 2)),
        "twice_mean": t2 / (3 * n),
        "unbiased_max": t2 / (n * (n + 2)),
    }


def simulate_uniform_max_estimators_mse(
    theta: float, n: int, reps: int = 100_000, seed: Seed = None
) -> dict[str, float]:
    """Monte Carlo MSEs of the estimators in :func:`uniform_max_estimators_mse_exact`."""
    if theta <= 0 or n < 1:
        raise ValueError("theta must be positive and n >= 1.")
    rng = np.random.default_rng(seed)
    x = rng.uniform(0, theta, size=(reps, n))
    mx = x.max(axis=1)
    ests = {"max": mx, "twice_mean": 2 * x.mean(axis=1), "unbiased_max": (n + 1) / n * mx}
    return {k: float(np.mean((v - theta) ** 2)) for k, v in ests.items()}
