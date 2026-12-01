"""Imbalanced binary pool with model-specific log-odds operating-point biases."""

from __future__ import annotations

from numbers import Integral, Real
from typing import ClassVar

import numpy as np
from scipy.special import expit

from fusionbench.scenarios.base import Scenario
from fusionbench.scenarios.calibrated import acc_to_strength


def _open_unit(value, name: str, *, low: float = 0.0, high: float = 1.0) -> float:
    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, Real)
        or not np.isfinite(value)
        or not low < float(value) < high
    ):
        raise ValueError(f"{name} must be a finite float in ({low}, {high})")
    return float(value)


def _finite_real(value, name: str, *, minimum: float | None = None) -> float:
    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, Real)
        or not np.isfinite(value)
    ):
        raise ValueError(f"{name} must be a finite real number")
    val = float(value)
    if minimum is not None and val < minimum:
        raise ValueError(f"{name} must be >= {minimum}")
    return val


def _integer_min(value, minimum: int, name: str) -> int:
    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, Integral)
        or int(value) < minimum
    ):
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


class ThresholdAsymmetry(Scenario):
    """Equal-skill binary base models operating at different precision-recall points.

    Each base model observes an independent Gaussian signal of identical
    strength under an imbalanced class prior, but reports probabilities shifted
    by a model-specific log-odds intercept ``b_m`` (mirroring models trained
    with different class weights or loss functions). Averaging raw probabilities
    suffers from both the nonlinear sigmoid distortion across opposite offsets
    and the nonzero mean bias, whereas ranking-based pruning discards equally
    informative shifted models.
    """

    task = "binary"
    primary_metric = "brier"
    expected_winners: ClassVar[list[str]] = ["stacking_logit"]
    oracle_description = (
        "Exact log-odds sum after subtracting each model's known intercept offset "
        "and correcting for the shared class prior"
    )

    def __init__(
        self,
        k: int = 6,
        accuracy: float = 0.80,
        positive_prevalence: float = 0.15,
        bias_spread: float = 2.0,
        bias_shift: float = 0.75,
        **kwargs,
    ):
        self.k = _integer_min(k, 2, "k")
        self.accuracy = _open_unit(accuracy, "accuracy", low=0.5, high=1.0)
        self.positive_prevalence = _open_unit(
            positive_prevalence, "positive_prevalence", low=0.0, high=1.0
        )
        self.bias_spread = _finite_real(bias_spread, "bias_spread", minimum=0.0)
        self.bias_shift = _finite_real(bias_shift, "bias_shift")
        super().__init__(
            k=self.k,
            accuracy=self.accuracy,
            positive_prevalence=self.positive_prevalence,
            bias_spread=self.bias_spread,
            bias_shift=self.bias_shift,
            **kwargs,
        )
        self.strength = float(acc_to_strength(self.accuracy))
        self.prior_logit = float(
            np.log(self.positive_prevalence / (1.0 - self.positive_prevalence))
        )
        self.biases = (
            np.linspace(-self.bias_spread, self.bias_spread, self.k, dtype=float)
            + self.bias_shift
        )

    @property
    def n_classes(self) -> int:
        return 2

    def model_ids(self) -> list[str]:
        return [f"model_{i}" for i in range(self.k)]

    def sample(self, n: int, rng: np.random.Generator):
        y = (rng.random(n) < self.positive_prevalence).astype(np.int64)
        noise = rng.standard_normal((n, self.k))
        raw = (2 * y - 1)[:, None] * self.strength + noise
        logits = self.prior_logit + 2.0 * self.strength * raw + self.biases[None, :]
        scores = np.stack([expit(-logits), expit(logits)], axis=-1)
        return scores, y, {"raw": raw}

    def bayes_oracle(self, preds: np.ndarray, latent: dict) -> np.ndarray:
        safe = np.maximum(np.asarray(preds, dtype=float), np.finfo(float).tiny)
        logits = np.log(safe[:, :, 1]) - np.log(safe[:, :, 0])
        evidence = np.sum(logits - self.prior_logit - self.biases[None, :], axis=1)
        posterior_logit = self.prior_logit + evidence
        return np.stack([expit(-posterior_logit), expit(posterior_logit)], axis=-1)
