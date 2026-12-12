"""Numerical linear algebra: Cholesky from scratch, correlated sampling, SVD utilities."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

__all__ = ["cholesky", "correlated_normals", "low_rank_approx", "pinv"]


def _as_matrix(a: ArrayLike) -> NDArray[np.float64]:
    a = np.asarray(a, dtype=float)
    if a.ndim != 2 or a.size == 0:
        raise ValueError("Input must be a non-empty 2-D array.")
    return a


def cholesky(a: ArrayLike, tol: float = 1e-12) -> NDArray[np.float64]:
    """Lower-triangular L with A = L @ L.T for a symmetric positive-definite A.

    Cholesky-Banachiewicz (row-by-row) algorithm::

        L[i, i] = sqrt(A[i, i] - sum_k L[i, k]^2)
        L[i, j] = (A[i, j] - sum_k L[i, k] L[j, k]) / L[j, j],   j < i
    """
    A = _as_matrix(a)
    n, m = A.shape
    if n != m:
        raise ValueError("Matrix must be square.")
    if not np.allclose(A, A.T, atol=tol, rtol=0):
        raise ValueError("Matrix must be symmetric.")
    L = np.zeros_like(A)
    for i in range(n):
        for j in range(i + 1):
            partial = L[i, :j] @ L[j, :j]
            if i == j:
                d = A[i, i] - partial
                if d <= 0:
                    raise ValueError("Matrix must be positive definite.")
                L[i, i] = np.sqrt(d)
            else:
                L[i, j] = (A[i, j] - partial) / L[j, j]
    return L


def correlated_normals(
    mean: ArrayLike, cov: ArrayLike, n: int, seed: int | np.random.Generator | None = None
) -> NDArray[np.float64]:
    """Draw ``n`` samples from N(mean, cov) as mean + Z @ L.T, with L = cholesky(cov)."""
    mean = np.asarray(mean, dtype=float)
    L = cholesky(cov)
    if mean.shape != (L.shape[0],):
        raise ValueError("mean and cov dimensions do not match.")
    z = np.random.default_rng(seed).standard_normal((n, L.shape[0]))
    return mean + z @ L.T


def low_rank_approx(a: ArrayLike, k: int) -> NDArray[np.float64]:
    """Best rank-``k`` approximation of A in Frobenius / spectral norm (Eckart-Young).

    Keeps the top-k singular triplets: A_k = U[:, :k] diag(s[:k]) Vt[:k].
    """
    A = _as_matrix(a)
    if not 1 <= k <= min(A.shape):
        raise ValueError(f"k must be between 1 and {min(A.shape)}.")
    U, s, Vt = np.linalg.svd(A, full_matrices=False)
    return (U[:, :k] * s[:k]) @ Vt[:k]


def pinv(a: ArrayLike, rcond: float = 1e-12) -> NDArray[np.float64]:
    """Moore-Penrose pseudo-inverse via SVD; singular values <= rcond * s_max are dropped."""
    A = _as_matrix(a)
    U, s, Vt = np.linalg.svd(A, full_matrices=False)
    keep = s > rcond * s.max() if s.size and s.max() > 0 else np.zeros_like(s, dtype=bool)
    s_inv = np.zeros_like(s)
    s_inv[keep] = 1.0 / s[keep]
    return (Vt.T * s_inv) @ U.T
