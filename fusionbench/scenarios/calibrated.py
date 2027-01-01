"""Calibrated base-model prediction generators.

Binary foundation (calibrated by construction)
----------------------------------------------
Draw the shared true label ``y in {0,1}``. For a model with *signal strength*
``s >= 0`` define a latent evidence

    t = (2y - 1) * s + noise,   noise ~ N(0, 1)

Under this well-specified Gaussian model (equal class prior) the exact Bayes
posterior is ``P(y=1 | t) = sigmoid(2 s t)``. A model that *outputs that
posterior* is therefore perfectly calibrated. Its accuracy at threshold 0.5 is
``Phi(s)``, so ``s = Phi^{-1}(accuracy)`` gives direct control.

Correlation between models is introduced by sharing part of the noise while
keeping each model's marginal ``noise ~ N(0,1)``, which preserves single-model
calibration.

The binary generator censors both tails. At either endpoint the calibrated
probability is conditional on the whole tail. Multiclass reports are softmax
scores whose class likelihoods depend on the separation parameter.
"""

from __future__ import annotations

from statistics import NormalDist

import numpy as np
from scipy.special import erfcx, expit

from fusionbench.scenarios._validation import closed_unit, detector_accuracy

_NORM = NormalDist()
DETECTOR_FLOOR = 1e-6


def log_report_probabilities(preds: np.ndarray) -> np.ndarray:
    """Log probabilities for continuous models whose reports must be positive."""
    p = np.asarray(preds, dtype=float)
    if not np.all((p > 0) & (p <= 1)):
        raise ValueError(
            "Expected probabilities in (0, 1]. Check for numerical underflow "
            "or saturation in the generator."
        )
    return np.log(p)


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def logit(p: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    p = np.clip(p, eps, 1 - eps)
    return np.log(p / (1 - p))


def acc_to_strength(accuracy: float) -> float:
    """Signal strength ``s`` giving a calibrated binary model of this accuracy."""
    return _NORM.inv_cdf(detector_accuracy(accuracy))


def to_binary_proba(p1: np.ndarray) -> np.ndarray:
    """Map P(class=1) vector ``[N]`` to a ``[N, 2]`` proba matrix."""
    p1 = np.clip(p1, 0.0, 1.0)
    return np.stack([1.0 - p1, p1], axis=1)


def binary_calibrated(
    y: np.ndarray,
    accuracy: float,
    rng: np.random.Generator,
    *,
    shared_noise: np.ndarray | None = None,
    shared_weight: float = 0.0,
    active: np.ndarray | None = None,
) -> np.ndarray:
    """Report a censored Gaussian detector score of shape ``[N]``.

    ``shared_noise`` (a pre-drawn ``N(0,1)`` vector) mixed in with weight
    ``shared_weight in [0,1]`` correlates this model's errors with others while
    keeping its marginal noise standard normal.

    Where ``active`` is False the model *defers* (outputs ~0.5), modelling a
    specialist that is competent only on its region of expertise.
    """
    s = acc_to_strength(accuracy)
    n = y.shape[0]
    indep = rng.standard_normal(n)
    w = closed_unit(shared_weight, "shared_weight")
    if shared_noise is not None and w > 0.0:
        noise = np.sqrt(1.0 - w) * indep + np.sqrt(w) * shared_noise
    else:
        noise = indep
    t = (2.0 * y - 1.0) * s + noise
    p1 = sigmoid(2.0 * s * t)
    if active is not None:
        defer = ~active.astype(bool)
        # Tiny jitter around 0.5 keeps "deferral" close to the decision boundary
        # so confidence-based routers correctly ignore it.
        p1 = p1.copy()
        p1[defer] = 0.5 + 0.001 * rng.standard_normal(int(defer.sum()))
    return np.clip(p1, DETECTOR_FLOOR, 1 - DETECTOR_FLOOR)


def sharpen(p1: np.ndarray, k: float) -> np.ndarray:
    """Re-scale confidence in logit space. ``k>1`` overconfident, ``k<1`` under."""
    return sigmoid(k * logit(p1))


def random_binary(
    y: np.ndarray, rng: np.random.Generator, spread: float = 0.05
) -> np.ndarray:
    """A near-useless model: probabilities clustered around 0.5, ~chance accuracy."""
    return np.clip(0.5 + spread * rng.standard_normal(y.shape[0]), 1e-6, 1 - 1e-6)


# --------------------------------------------------------------------------- #
# Multiclass (logit-normal scores)
# --------------------------------------------------------------------------- #
def mc_strength(accuracy: float, n_classes: int) -> float:
    """Map a nominal accuracy knob to logit separation.

    The achieved top-1 probability also depends on the number of competitors.
    A single provider's posterior is softmax(s * logits), where s is this boost.
    """
    base = acc_to_strength(accuracy)
    return base * (1.0 + 0.35 * np.log(max(n_classes, 2)))


def multiclass_calibrated(
    y: np.ndarray,
    accuracy: float,
    n_classes: int,
    rng: np.random.Generator,
    *,
    shared_noise: np.ndarray | None = None,
    shared_weight: float = 0.0,
    active: np.ndarray | None = None,
    class_strength: np.ndarray | None = None,
) -> np.ndarray:
    """Return a ``[N, n_classes]`` softmax proba with controllable top-1 accuracy.

    ``class_strength`` (length ``n_classes``) lets a model be competent only on
    certain classes (class-conditional competence). ``active`` toggles per-sample
    deferral (uniform output).
    """
    n = y.shape[0]
    s = mc_strength(accuracy, n_classes)
    indep = rng.standard_normal((n, n_classes))
    w = closed_unit(shared_weight, "shared_weight")
    if shared_noise is not None and w > 0.0:
        noise = np.sqrt(1.0 - w) * indep + np.sqrt(w) * shared_noise
    else:
        noise = indep
    boost = np.zeros((n, n_classes))
    if class_strength is None:
        boost[np.arange(n), y] = s
    else:
        boost[np.arange(n), y] = s * class_strength[y]
    z = boost + noise
    if active is not None:
        defer = ~active.astype(bool)
        z[defer] = 0.01 * rng.standard_normal((int(defer.sum()), n_classes))
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


# --------------------------------------------------------------------------- #
# Analytic Bayes oracles (derived from the DGP; method-independent ceilings)
# --------------------------------------------------------------------------- #
def detector_log_ratio(p1: np.ndarray, accuracy: float) -> np.ndarray:
    """Likelihood ratio in log space for a censored Gaussian detector.

    At the upper bound we observe T >= h/(2s), with h = logit(1 - floor).
    Take the ratio of normal survival probabilities under means +s and -s.
    Factoring out the common quadratic via erfcx avoids cancellation for
    near-chance detectors. The lower tail is symmetric.
    """
    if accuracy == 0.5:
        return np.zeros_like(p1, dtype=float)
    s = acc_to_strength(accuracy)
    h = np.log((1 - DETECTOR_FLOOR) / DETECTOR_FLOOR)
    cutoff = h / (2 * s)
    upper = h + np.log(
        erfcx((cutoff - s) / np.sqrt(2)) / erfcx((cutoff + s) / np.sqrt(2))
    )
    return np.where(
        p1 <= DETECTOR_FLOOR,
        -upper,
        np.where(p1 >= 1 - DETECTOR_FLOOR, upper, logit(p1)),
    )


def binary_independent_oracle(preds: np.ndarray, *, accuracy: float) -> np.ndarray:
    """Equal-prior posterior from independent, equally strong detectors."""
    evidence = detector_log_ratio(preds[:, :, 1], accuracy).sum(axis=1)
    return np.column_stack((expit(-evidence), expit(evidence)))


def binary_gaussian_oracle(
    t: np.ndarray, s: np.ndarray, sigma_inv: np.ndarray, prior_logodds: float = 0.0
) -> np.ndarray:
    """Bayes posterior for jointly-Gaussian latent evidence ``t`` ``[N, K]``.

    Under ``t | y ~ N((2y-1) s, Sigma)`` the optimal log-odds is
    ``2 s^T Sigma^{-1} t`` (Gaussian linear discriminant), correctly
    down-weighting correlated (redundant) evidence.
    """
    v = 2.0 * sigma_inv @ np.asarray(s, dtype=float)  # [K]
    lo = prior_logodds + t @ v
    return to_binary_proba(sigmoid(lo))


def multiclass_independent_oracle(
    preds: np.ndarray,
    strengths: np.ndarray | None = None,
    log_prior: np.ndarray | None = None,
    *,
    min_probability: float = 1e-12,
) -> np.ndarray:
    """Bayes posterior for conditionally-independent logit-normal models.

    Optimal combination is ``softmax_c( log_prior_c + sum_m s_m log p_{m,c} )``
    — the (strength-weighted) product of probabilities. ``preds`` is ``[N, K, C]``.
    The default floor preserves the earlier behavior of the generic combiner.
    """
    logp = np.log(np.clip(preds, min_probability, 1.0))  # [N, K, C]
    if strengths is None:
        agg = logp.sum(axis=1)
    else:
        agg = np.tensordot(np.asarray(strengths, dtype=float), logp, axes=(0, 1))
    if log_prior is not None:
        agg = agg + log_prior
    agg = agg - agg.max(axis=1, keepdims=True)
    e = np.exp(agg)
    return e / e.sum(axis=1, keepdims=True)


def multiclass_gaussian_oracle(
    preds: np.ndarray, accuracy: float, *, shared_weight: float = 0.0
) -> np.ndarray:
    """Posterior for equally strong logit-normal providers with shared Gaussian noise.

    Given class c, each provider logit vector has mean s times the c-th
    unit vector. The observable log ratios discard only a class-independent
    row offset. Multiplying their sum by s / (1 + (K-1) rho) is Gaussian
    discriminant analysis with the generator's equicorrelation covariance.
    At rho=1 all provider outputs coincide and the expression reduces to
    the single-provider posterior.
    """
    preds = np.asarray(preds, dtype=np.float64)
    _, k, classes = preds.shape
    rho = closed_unit(shared_weight, "shared_weight")
    strength = mc_strength(accuracy, classes) / (1 + (k - 1) * rho)
    weights = np.full(k, strength)
    return multiclass_independent_oracle(
        preds, strengths=weights, min_probability=np.nextafter(0.0, 1.0)
    )


def recover_t(p1: np.ndarray, accuracy: float) -> np.ndarray:
    """Recover latent evidence ``t`` from a calibrated binary output ``p1``.

    Exact only in the uncensored interior for positive strength. At a clipping
    limit this returns the threshold, not the original latent observation.
    """
    s = acc_to_strength(accuracy)
    if s == 0:
        raise ValueError("A chance detector has no recoverable measurement")
    return logit(p1) / (2.0 * s)
