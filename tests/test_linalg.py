import numpy as np
import pytest

from quant_toolkit.linalg import cholesky, correlated_normals, low_rank_approx, pinv

CLASSIC = np.array([[4.0, 12, -16], [12, 37, -43], [-16, -43, 98]])


def test_cholesky_classic_example():
    L = cholesky(CLASSIC)
    np.testing.assert_allclose(L, [[2, 0, 0], [6, 1, 0], [-8, 5, 3]])


@pytest.mark.parametrize("n", [1, 5, 40])
def test_cholesky_matches_numpy_and_reconstructs(n):
    rng = np.random.default_rng(n)
    X = rng.standard_normal((n + 5, n))
    A = X.T @ X + n * np.eye(n)
    L = cholesky(A)
    np.testing.assert_allclose(L, np.linalg.cholesky(A), atol=1e-10)
    np.testing.assert_allclose(L @ L.T, A, atol=1e-10)
    assert np.allclose(L, np.tril(L))


@pytest.mark.parametrize(
    "bad",
    [
        np.array([[1.0, 2.0], [3.0, 4.0]]),  # not symmetric
        np.array([[1.0, 2.0], [2.0, 1.0]]),  # indefinite
        np.ones((2, 3)),  # not square
    ],
)
def test_cholesky_rejects_invalid(bad):
    with pytest.raises(ValueError):
        cholesky(bad)


def test_correlated_normals_sample_covariance():
    cov = np.array([[1.0, 0.6, -0.3], [0.6, 2.0, 0.4], [-0.3, 0.4, 1.5]])
    x = correlated_normals([0.0, 1.0, -1.0], cov, n=200_000, seed=0)
    np.testing.assert_allclose(x.mean(axis=0), [0.0, 1.0, -1.0], atol=0.02)
    np.testing.assert_allclose(np.cov(x, rowvar=False), cov, atol=0.03)


def test_low_rank_approx_eckart_young():
    rng = np.random.default_rng(1)
    A = rng.standard_normal((8, 6))
    s = np.linalg.svd(A, compute_uv=False)
    for k in range(1, 7):
        Ak = low_rank_approx(A, k)
        assert np.linalg.matrix_rank(Ak) == k
        assert np.linalg.norm(A - Ak) == pytest.approx(np.sqrt(np.sum(s[k:] ** 2)), abs=1e-10)
    np.testing.assert_allclose(low_rank_approx(A, 6), A, atol=1e-12)


def test_svd_hand_example():
    A = np.array([[1.0, 1.0], [1.0, -1.0], [0.0, 2.0]])
    np.testing.assert_allclose(np.linalg.svd(A, compute_uv=False), [np.sqrt(6), np.sqrt(2)])


def test_pinv_matches_numpy_including_rank_deficient():
    rng = np.random.default_rng(2)
    full = rng.standard_normal((6, 4))
    deficient = full @ np.diag([1.0, 1.0, 1.0, 0.0]) @ rng.standard_normal((4, 4))
    for A in (full, deficient):
        P = pinv(A)
        np.testing.assert_allclose(P, np.linalg.pinv(A), atol=1e-10)
        np.testing.assert_allclose(A @ P @ A, A, atol=1e-10)  # Penrose condition


def test_pinv_least_squares():
    rng = np.random.default_rng(3)
    X = rng.standard_normal((50, 3))
    y = X @ np.array([1.0, -2.0, 0.5]) + 0.01 * rng.standard_normal(50)
    np.testing.assert_allclose(pinv(X) @ y, np.linalg.lstsq(X, y, rcond=None)[0], atol=1e-10)
