"""Pure label/prior shift with invariant class-conditional base-model reports."""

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


def _integer_min(value, minimum: int, name: str) -> int:
    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, Integral)
        or int(value) < minimum
    ):
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


class PriorShift(Scenario):
    """Invariant class-conditional likelihoods under a prevalence shift across splits.

    Base models are calibrated to ``fit_prevalence`` and retain identical
    class-conditional distributions ``P(p | Y)`` on both splits, while the true
    positive prevalence moves from ``fit_prevalence`` on the fitting split to
    ``test_prevalence`` on the held-out split. Under pure prior shift, the
    Bayes-optimal log-odds weights remain unchanged, but every combiner fitted
    without prior adaptation incurs a deterministic intercept mismatch.
    """

    task = "binary"
    primary_metric = "brier"
    expected_winners: ClassVar[list[str]] = ["stacking_logit"]
    oracle_description = (
        "Exact split-aware Bayes posterior combining the invariant log-likelihood "
        "ratios with the split's true positive prevalence"
    )

    def __init__(
        self,
        k: int = 6,
        accuracy: float = 0.78,
        fit_prevalence: float = 0.50,
        test_prevalence: float = 0.10,
        **kwargs,
    ):
        self.k = _integer_min(k, 1, "k")
        self.accuracy = _open_unit(accuracy, "accuracy", low=0.5, high=1.0)
        self.fit_prevalence = _open_unit(
            fit_prevalence, "fit_prevalence", low=0.0, high=1.0
        )
        self.test_prevalence = _open_unit(
            test_prevalence, "test_prevalence", low=0.0, high=1.0
        )
        super().__init__(
            k=self.k,
            accuracy=self.accuracy,
            fit_prevalence=self.fit_prevalence,
            test_prevalence=self.test_prevalence,
            **kwargs,
        )
        self.strength = float(acc_to_strength(self.accuracy))
        self.fit_prior_logit = float(
            np.log(self.fit_prevalence / (1.0 - self.fit_prevalence))
        )
        self.test_prior_logit = float(
            np.log(self.test_prevalence / (1.0 - self.test_prevalence))
        )

    @property
    def n_classes(self) -> int:
        return 2

    def model_ids(self) -> list[str]:
        return [f"model_{i}" for i in range(self.k)]

    def sample(self, n: int, rng: np.random.Generator):
        return self.sample_split(n, rng, "fit")

    def sample_split(self, n: int, rng: np.random.Generator, split: str):
        if split not in ("fit", "test"):
            raise ValueError("split must be 'fit' or 'test'")
        prevalence = self.test_prevalence if split == "test" else self.fit_prevalence
        y = (rng.random(n) < prevalence).astype(np.int64)
        noise = rng.standard_normal((n, self.k))
        raw = (2 * y - 1)[:, None] * self.strength + noise
        # Frozen base models report probabilities calibrated to fit_prevalence.
        logits = self.fit_prior_logit + 2.0 * self.strength * raw
        scores = np.stack([expit(-logits), expit(logits)], axis=-1)
        return scores, y, {"split": split, "raw": raw}

    def bayes_oracle(self, preds: np.ndarray, latent: dict) -> np.ndarray:
        split = latent.get("split", "fit")
        if split not in ("fit", "test"):
            raise ValueError("latent['split'] must be 'fit' or 'test'")
        prior_logit = (
            self.test_prior_logit if split == "test" else self.fit_prior_logit
        )
        safe = np.maximum(np.asarray(preds, dtype=float), np.finfo(float).tiny)
        logits = np.log(safe[:, :, 1]) - np.log(safe[:, :, 0])
        evidence = np.sum(logits - self.fit_prior_logit, axis=1)
        posterior_logit = prior_logit + evidence
        return np.stack([expit(-posterior_logit), expit(posterior_logit)], axis=-1)
