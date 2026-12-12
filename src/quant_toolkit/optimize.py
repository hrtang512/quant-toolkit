"""Newton's method for root finding and minimisation, with gradient descent for contrast."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import ArrayLike, NDArray

__all__ = ["RootResult", "newton_root", "reciprocal_newton", "newton_minimize", "gradient_descent"]


@dataclass(frozen=True)
class RootResult:
    """Outcome of an iterative scalar solver."""

    root: float
    iterations: int
    converged: bool
    history: list[float] = field(default_factory=list, repr=False)


def newton_root(
    f: Callable[[float], float],
    fprime: Callable[[float], float],
    x0: float,
    tol: float = 1e-12,
    max_iter: int = 50,
) -> RootResult:
    """Solve f(x) = 0 with x_{n+1} = x_n - f(x_n) / f'(x_n).

    Stops when |step| <= tol * max(1, |x|). Does not raise on failure; check ``converged``.
    """
    x = float(x0)
    history = [x]
    for it in range(1, max_iter + 1):
        d = fprime(x)
        if d == 0 or not np.isfinite(d):
            return RootResult(x, it, False, history)
        step = f(x) / d
        x -= step
        history.append(x)
        if not np.isfinite(x):
            return RootResult(x, it, False, history)
        if abs(step) <= tol * max(1.0, abs(x)):
            return RootResult(x, it, True, history)
    return RootResult(x, max_iter, False, history)


def reciprocal_newton(a: float, x0: float, tol: float = 1e-14, max_iter: int = 60) -> RootResult:
    """Compute 1/a using only multiplication and subtraction: x_{n+1} = x_n (2 - a x_n).

    This is Newton's method on f(x) = 1/x - a. The error e_n = 1 - a x_n satisfies
    e_{n+1} = e_n^2, so the iteration converges (quadratically) iff 0 < x0 < 2/a.
    """
    if a == 0:
        raise ValueError("a must be non-zero.")
    x = float(x0)
    history = [x]
    for it in range(1, max_iter + 1):
        x = x * (2.0 - a * x)
        history.append(x)
        if not np.isfinite(x):
            return RootResult(x, it, False, history)
        if abs(1.0 - a * x) <= tol:
            return RootResult(x, it, True, history)
    return RootResult(x, max_iter, False, history)


def newton_minimize(
    grad: Callable[[NDArray], NDArray],
    hess: Callable[[NDArray], NDArray],
    x0: ArrayLike,
    tol: float = 1e-10,
    max_iter: int = 50,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Newton's method for unconstrained minimisation: x <- x - H(x)^{-1} grad(x).

    Returns ``(x_final, path)``. On a quadratic the first step lands on the minimiser.
    """
    x = np.asarray(x0, dtype=float).copy()
    path = [x.copy()]
    for _ in range(max_iter):
        g = np.asarray(grad(x), dtype=float)
        if np.linalg.norm(g) <= tol:
            break
        x = x - np.linalg.solve(hess(x), g)
        path.append(x.copy())
    return x, np.array(path)


def gradient_descent(
    grad: Callable[[NDArray], NDArray],
    x0: ArrayLike,
    lr: float,
    n_iter: int = 500,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Fixed-step gradient descent; returns ``(x_final, path)``."""
    if lr <= 0:
        raise ValueError("lr must be positive.")
    x = np.asarray(x0, dtype=float).copy()
    path = [x.copy()]
    for _ in range(n_iter):
        x = x - lr * np.asarray(grad(x), dtype=float)
        path.append(x.copy())
    return x, np.array(path)
