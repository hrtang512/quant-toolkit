"""KL divergence for discrete distributions and a temperature-softened distillation loss."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

__all__ = ["kl_divergence", "softmax", "cross_entropy", "distillation_loss"]


def _as_distribution(p: ArrayLike, name: str, atol: float = 1e-8) -> NDArray[np.float64]:
    p = np.asarray(p, dtype=float)
    if p.ndim == 0 or p.shape[-1] == 0:
        raise ValueError(f"{name} must be a non-empty array of probabilities.")
    if np.any(p < 0) or not np.all(np.isfinite(p)):
        raise ValueError(f"{name} must contain finite, non-negative values.")
    if not np.allclose(p.sum(axis=-1), 1.0, atol=atol):
        raise ValueError(f"{name} must sum to 1 along the last axis.")
    return p


def kl_divergence(p: ArrayLike, q: ArrayLike, base: float | None = None) -> NDArray[np.float64] | float:
    """KL(p || q) = sum_i p_i log(p_i / q_i) along the last axis.

    Terms with p_i = 0 contribute 0; if q_i = 0 where p_i > 0 the result is +inf.
    Natural log by default; pass ``base=2`` for bits.
    """
    p = _as_distribution(p, "p")
    q = _as_distribution(q, "q")
    if p.shape != q.shape:
        raise ValueError("p and q must have the same shape.")
    with np.errstate(divide="ignore", invalid="ignore"):
        terms = np.where(p > 0, p * (np.log(p) - np.log(q)), 0.0)
    kl = terms.sum(axis=-1)
    if base is not None:
        kl = kl / np.log(base)
    return float(kl) if np.ndim(kl) == 0 else kl


def softmax(logits: ArrayLike, temperature: float = 1.0) -> NDArray[np.float64]:
    """Numerically stable softmax(logits / T) along the last axis."""
    if temperature <= 0:
        raise ValueError("temperature must be positive.")
    z = np.asarray(logits, dtype=float) / temperature
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def cross_entropy(logits: ArrayLike, labels: ArrayLike) -> float:
    """Mean negative log-likelihood of integer ``labels`` under softmax(``logits``)."""
    z = np.atleast_2d(np.asarray(logits, dtype=float))
    y = np.atleast_1d(np.asarray(labels))
    if y.shape != (z.shape[0],) or not np.issubdtype(y.dtype, np.integer):
        raise ValueError("labels must be integers, one per row of logits.")
    if np.any((y < 0) | (y >= z.shape[1])):
        raise ValueError("labels out of range.")
    z = z - z.max(axis=1, keepdims=True)
    log_probs = z - np.log(np.exp(z).sum(axis=1, keepdims=True))
    return float(-log_probs[np.arange(y.size), y].mean())


def distillation_loss(
    student_logits: ArrayLike,
    teacher_logits: ArrayLike,
    labels: ArrayLike,
    temperature: float = 2.0,
    eta: float = 0.5,
) -> float:
    """Knowledge-distillation loss (Hinton et al., 2015)::

        eta * T^2 * mean KL(softmax(teacher / T) || softmax(student / T))
            + (1 - eta) * CE(labels, softmax(student))

    The T^2 factor keeps the soft-target gradient scale comparable across temperatures.
    """
    if not 0 <= eta <= 1:
        raise ValueError("eta must lie in [0, 1].")
    s = np.atleast_2d(np.asarray(student_logits, dtype=float))
    t = np.atleast_2d(np.asarray(teacher_logits, dtype=float))
    if s.shape != t.shape:
        raise ValueError("student and teacher logits must have the same shape.")
    soft = np.mean(kl_divergence(softmax(t, temperature), softmax(s, temperature)))
    hard = cross_entropy(s, labels)
    return float(eta * temperature**2 * soft + (1 - eta) * hard)
