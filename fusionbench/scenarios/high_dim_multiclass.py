"""High-dimensional multiclass pool where dense stacking overfits while sparse pooling generalizes."""

from __future__ import annotations

from numbers import Integral, Real
from typing import ClassVar

import numpy as np
from scipy.special import softmax

from fusionbench.scenarios.base import Scenario


def _integer_min(value, minimum: int, name: str) -> int:
    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, Integral)
        or int(value) < minimum
    ):
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def _positive_real(value, name: str) -> float:
    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, Real)
        or not np.isfinite(value)
        or float(value) <= 0.0
    ):
        raise ValueError(f"{name} must be a finite positive real number")
    return float(value)


def _nonneg_real(value, name: str) -> float:
    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, Real)
        or not np.isfinite(value)
        or float(value) < 0.0
    ):
        raise ValueError(f"{name} must be a finite nonnegative real number")
    return float(value)


def _half_open_corr(value, name: str) -> float:
    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, Real)
        or not np.isfinite(value)
        or not 0.0 <= float(value) < 1.0
    ):
        raise ValueError(f"{name} must be a finite float in [0, 1)")
    return float(value)


class HighDimMulticlass(Scenario):
    """Many-class pool combining correlated competent models with noisy distractors.

    Mirrors real medical-imaging ensembles (such as 9-class MedMNIST panels)
    where ``M * C`` probability inputs give multinomial stackers over a
    thousand free parameters. On finite fitting splits, dense logistic, logit,
    and boosted-tree stackers memorize fitting noise while sparse selection and
    low-parameter channel-symmetric logit combiners generalize cleanly.
    """

    task = "multiclass"
    primary_metric = "brier"
    expected_winners: ClassVar[list[str]] = ["top_n", "caruana", "okapi"]
    oracle_description = (
        "Exact equicorrelated multiclass Gaussian posterior over the informative "
        "correlated models, discarding the uninformative distractors"
    )

    def __init__(
        self,
        n_classes: int = 9,
        n_good: int = 8,
        n_bad: int = 8,
        separation: float = 2.6,
        corr: float = 0.75,
        noise_scale: float = 0.8,
        **kwargs,
    ):
        self._n_classes = _integer_min(n_classes, 3, "n_classes")
        self.n_good = _integer_min(n_good, 1, "n_good")
        self.n_bad = _integer_min(n_bad, 0, "n_bad")
        self.separation = _positive_real(separation, "separation")
        self.corr = _half_open_corr(corr, "corr")
        self.noise_scale = _nonneg_real(noise_scale, "noise_scale")
        super().__init__(
            n_classes=self._n_classes,
            n_good=self.n_good,
            n_bad=self.n_bad,
            separation=self.separation,
            corr=self.corr,
            noise_scale=self.noise_scale,
            **kwargs,
        )

    @property
    def n_classes(self) -> int:
        return self._n_classes

    def model_ids(self) -> list[str]:
        return [f"good_{i}" for i in range(self.n_good)] + [
            f"noise_{j}" for j in range(self.n_bad)
        ]

    def sample(self, n: int, rng: np.random.Generator):
        c = self._n_classes
        y = rng.integers(0, c, size=n, dtype=np.int64)
        eye = np.eye(c, dtype=float)
        shared = rng.standard_normal((n, 1, c))
        indep = rng.standard_normal((n, self.n_good, c))
        noise_good = np.sqrt(self.corr) * shared + np.sqrt(1.0 - self.corr) * indep
        z_good = self.separation * eye[y][:, None, :] + noise_good
        # Individually calibrated softmax outputs: log p_m = s * z_m + const.
        p_good = softmax(self.separation * z_good, axis=-1)

        if self.n_bad > 0:
            z_bad = self.noise_scale * rng.standard_normal((n, self.n_bad, c))
            p_bad = softmax(z_bad, axis=-1)
            probs = np.concatenate([p_good, p_bad], axis=1)
        else:
            probs = p_good
        return probs, y, {"z_good": z_good}

    def oracle_n_models(self) -> int:
        return self.n_good

    def bayes_oracle(self, preds: np.ndarray, latent: dict) -> np.ndarray:
        good = np.maximum(
            np.asarray(preds[:, : self.n_good, :], dtype=float), np.finfo(float).tiny
        )
        logp = np.log(good)
        centered = logp - logp.mean(axis=-1, keepdims=True)
        # Equicorrelated Gaussian precision weight: 1 / (1 + (n_good - 1) * corr).
        denom = 1.0 + (self.n_good - 1) * self.corr
        return softmax(centered.sum(axis=1) / denom, axis=-1)
