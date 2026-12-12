import numpy as np
import pytest
from scipy.stats import entropy

from quant_toolkit.divergence import cross_entropy, distillation_loss, kl_divergence, softmax


def test_kl_zero_for_identical():
    p = np.array([0.2, 0.5, 0.3])
    assert kl_divergence(p, p) == pytest.approx(0.0, abs=1e-15)


def test_kl_nonnegative_and_matches_scipy():
    rng = np.random.default_rng(0)
    for _ in range(200):
        p, q = rng.dirichlet(np.ones(5)), rng.dirichlet(np.ones(5))
        kl = kl_divergence(p, q)
        assert kl >= 0
        assert kl == pytest.approx(entropy(p, q), rel=1e-12)


def test_kl_known_value_and_asymmetry():
    p, q = [0.5, 0.5], [0.25, 0.75]
    assert kl_divergence(p, q) == pytest.approx(0.5 * np.log(2) + 0.5 * np.log(2 / 3))
    assert kl_divergence(p, q) != pytest.approx(kl_divergence(q, p))
    assert kl_divergence([1.0, 0.0], [0.5, 0.5], base=2) == pytest.approx(1.0)


def test_kl_support_mismatch_is_infinite():
    assert kl_divergence([0.5, 0.5], [1.0, 0.0]) == np.inf
    assert np.isfinite(kl_divergence([1.0, 0.0], [0.5, 0.5]))


def test_kl_batched():
    p = np.array([[0.1, 0.9], [0.5, 0.5]])
    q = np.array([[0.1, 0.9], [0.9, 0.1]])
    out = kl_divergence(p, q)
    assert out.shape == (2,)
    assert out[0] == pytest.approx(0.0) and out[1] > 0


def test_kl_validation():
    with pytest.raises(ValueError):
        kl_divergence([0.5, 0.6], [0.5, 0.5])
    with pytest.raises(ValueError):
        kl_divergence([-0.1, 1.1], [0.5, 0.5])


def test_softmax_temperature():
    z = np.array([2.0, 1.0, 0.0])
    assert softmax(z).sum() == pytest.approx(1.0)
    # Higher temperature -> softer (higher-entropy) distribution.
    assert entropy(softmax(z, 5.0)) > entropy(softmax(z, 1.0)) > entropy(softmax(z, 0.2))
    np.testing.assert_allclose(softmax(np.array([1000.0, 1000.0])), [0.5, 0.5])


def test_distillation_loss_components():
    rng = np.random.default_rng(1)
    s, t = rng.standard_normal((4, 3)), rng.standard_normal((4, 3))
    y = np.array([0, 2, 1, 1])
    # Student equal to teacher: the soft term vanishes, leaving (1 - eta) * CE.
    assert distillation_loss(t, t, y, temperature=3.0, eta=0.5) == pytest.approx(0.5 * cross_entropy(t, y))
    # eta = 0 is plain cross-entropy; eta = 1 is T^2 * mean KL.
    assert distillation_loss(s, t, y, eta=0.0) == pytest.approx(cross_entropy(s, y))
    soft = np.mean(kl_divergence(softmax(t, 2.0), softmax(s, 2.0)))
    assert distillation_loss(s, t, y, temperature=2.0, eta=1.0) == pytest.approx(4.0 * soft)


def test_cross_entropy_uniform_logits():
    assert cross_entropy(np.zeros((3, 4)), [0, 1, 3]) == pytest.approx(np.log(4))
