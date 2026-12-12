import numpy as np
import pytest

from quant_toolkit.optimize import gradient_descent, newton_minimize, newton_root, reciprocal_newton


def test_newton_root_sqrt2_quadratic_convergence():
    res = newton_root(lambda x: x**2 - 2, lambda x: 2 * x, x0=1.0)
    assert res.converged
    assert res.root == pytest.approx(np.sqrt(2), abs=1e-14)
    errors = [abs(x - np.sqrt(2)) for x in res.history[:5]]
    # Quadratic convergence: e_{n+1} / e_n^2 stays bounded (-> 1 / (2 sqrt 2)).
    ratios = [errors[i + 1] / errors[i] ** 2 for i in range(3)]
    assert all(r < 1.0 for r in ratios)


def test_newton_root_reports_failure():
    res = newton_root(lambda x: x**2 + 1, lambda x: 2 * x, x0=0.0)  # f'(0) = 0
    assert not res.converged


@pytest.mark.parametrize("a, x0", [(12.0, 0.1), (6.0, 0.1), (3.0, 0.01)])
def test_reciprocal_newton_converges_inside_basin(a, x0):
    res = reciprocal_newton(a, x0)
    assert res.converged
    assert res.root == pytest.approx(1 / a, rel=1e-13)
    assert res.iterations < 15


def test_reciprocal_newton_diverges_outside_basin():
    # Converges iff 0 < x0 < 2/a; for a = 12 that is (0, 1/6).
    res = reciprocal_newton(12.0, x0=1.0, max_iter=8)
    assert not res.converged
    assert res.root < -1e6


def test_newton_vs_gradient_descent_on_ill_conditioned_quadratic():
    # f(x, y) = 100 x^2 + y^2, condition number 100.
    grad = lambda v: np.array([200 * v[0], 2 * v[1]])
    hess = lambda v: np.diag([200.0, 2.0])
    x0 = np.array([20.0, 10.0])

    x_newton, path = newton_minimize(grad, hess, x0)
    np.testing.assert_allclose(x_newton, 0.0, atol=1e-12)
    assert len(path) == 2  # one step on a quadratic

    x_gd, gd_path = gradient_descent(grad, x0, lr=0.009, n_iter=500)
    # Along the flat direction each step only shrinks y by (1 - 0.009 * 2): slow, linear rate.
    assert x_gd[1] == pytest.approx(10.0 * (1 - 0.018) ** 500)
    assert abs(x_gd[0]) < 1e-40
    # Step 0.009 * 200 = 1.8 > 1 makes the x-coordinate oscillate in sign (zig-zag).
    assert np.all(np.sign(gd_path[1:6, 0]) == [-1, 1, -1, 1, -1])
