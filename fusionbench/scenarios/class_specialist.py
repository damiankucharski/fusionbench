"""Multiclass pool pairing moderate generalists with dedicated per-class specialists."""

from __future__ import annotations

from numbers import Integral, Real
from typing import ClassVar

import numpy as np
from scipy.special import softmax

from fusionbench.scenarios.base import Scenario
from fusionbench.scenarios.calibrated import log_report_probabilities


def _nonneg_real(value, name: str) -> float:
    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, Real)
        or not np.isfinite(value)
        or float(value) < 0.0
    ):
        raise ValueError(f"{name} must be a finite nonnegative real number")
    return float(value)


def _integer_min(value, minimum: int, name: str) -> int:
    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, Integral)
        or int(value) < minimum
    ):
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


class ClassSpecialist(Scenario):
    """Multiclass committee with moderate generalists and one strong specialist per class.

    Each generalist produces informative Gaussian logits for all ``C`` classes.
    Each specialist ``r`` produces a strong positive signal exclusively on class
    ``r`` when ``Y == r`` and pure isotropic noise otherwise. Consequently,
    every specialist scores poorly on overall metrics and is discarded by global
    ranking methods (such as Top-N) or diluted by uniform averaging, while a
    class-aware combiner can route each class to its corresponding specialist
    alongside the generalists.
    """

    task = "multiclass"
    primary_metric = "brier"
    expected_winners: ClassVar[list[str]] = ["stacking_logit"]
    oracle_description = (
        "Exact multiclass Gaussian posterior summing centered generalist log "
        "probabilities across all classes and each class specialist on its own channel"
    )

    def __init__(
        self,
        n_classes: int = 6,
        k_generalists: int = 2,
        generalist_strength: float = 1.6,
        specialist_strength: float = 3.2,
        **kwargs,
    ):
        self._n_classes = _integer_min(n_classes, 3, "n_classes")
        self.k_generalists = _integer_min(k_generalists, 1, "k_generalists")
        self.generalist_strength = _nonneg_real(
            generalist_strength, "generalist_strength"
        )
        self.specialist_strength = _nonneg_real(
            specialist_strength, "specialist_strength"
        )
        super().__init__(
            n_classes=self._n_classes,
            k_generalists=self.k_generalists,
            generalist_strength=self.generalist_strength,
            specialist_strength=self.specialist_strength,
            **kwargs,
        )

    @property
    def n_classes(self) -> int:
        return self._n_classes

    def model_ids(self) -> list[str]:
        return [f"generalist_{g}" for g in range(self.k_generalists)] + [
            f"specialist_{c}" for c in range(self._n_classes)
        ]

    def sample(self, n: int, rng: np.random.Generator):
        c = self._n_classes
        y = rng.integers(0, c, size=n, dtype=np.int64)
        eye = np.eye(c, dtype=float)
        n_models = self.k_generalists + c
        noise = rng.standard_normal((n, n_models, c))

        logits = noise.copy()
        if self.generalist_strength > 0.0:
            logits[:, : self.k_generalists, :] += (
                self.generalist_strength * eye[y][:, None, :]
            )
        if self.specialist_strength > 0.0:
            for r in range(c):
                active = y == r
                logits[active, self.k_generalists + r, r] += self.specialist_strength

        probs = softmax(logits, axis=-1)
        return probs, y, {"logits": logits}

    def bayes_oracle(self, preds: np.ndarray, latent: dict) -> np.ndarray:
        evidence = np.zeros((len(preds), self.n_classes))
        if self.generalist_strength:
            logp = log_report_probabilities(preds[:, : self.k_generalists])
            # Each generalist contributes the same offset to every class.
            evidence += self.generalist_strength * logp.sum(axis=1)
        if self.specialist_strength:
            logp = log_report_probabilities(preds[:, self.k_generalists :])
            # Each class uses a different specialist, so its offset must be removed.
            centered = logp - logp.mean(axis=-1, keepdims=True)
            evidence += self.specialist_strength * np.diagonal(
                centered, axis1=1, axis2=2
            )
        return softmax(evidence, axis=-1)
