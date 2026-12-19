"""Binary pool with symmetric label noise on the fitting split and clean test labels."""

from __future__ import annotations

from numbers import Integral, Real
from typing import ClassVar

import numpy as np
from scipy.special import expit

from fusionbench.scenarios.base import Scenario
from fusionbench.scenarios.calibrated import acc_to_strength


def _integer_min(value, minimum: int, name: str) -> int:
    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, Integral)
        or int(value) < minimum
    ):
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def _open_unit(value, name: str, *, low: float = 0.0, high: float = 1.0) -> float:
    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, Real)
        or not np.isfinite(value)
        or not low < float(value) < high
    ):
        raise ValueError(f"{name} must be a finite float in ({low}, {high})")
    return float(value)


def _noise_rate(value, name: str) -> float:
    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, Real)
        or not np.isfinite(value)
        or not 0.0 <= float(value) < 0.5
    ):
        raise ValueError(f"{name} must be a finite float in [0, 0.5)")
    return float(value)


class NoisyFitLabels(Scenario):
    """Informative models plus noise distractors fitted under corrupted annotations.

    Mirrors noisy validation labels in remote-sensing and medical segmentation
    tasks: fitting annotations are flipped symmetrically with probability
    ``fit_label_noise`` while held-out test labels remain clean (or carry
    ``test_label_noise``). High-capacity meta-learners memorize the corrupted
    fitting rows and absorb the distractor models, whereas parsimonious
    selectors and compact rules resist label corruption.
    """

    task = "binary"
    primary_metric = "brier"
    expected_winners: ClassVar[list[str]] = ["top_n", "caruana", "okapi"]
    oracle_description = (
        "Exact split-aware Bayes posterior over the informative models, "
        "attenuated by the split's symmetric label flip rate"
    )

    def __init__(
        self,
        n_good: int = 4,
        n_bad: int = 12,
        accuracy: float = 0.80,
        fit_label_noise: float = 0.20,
        test_label_noise: float = 0.0,
        **kwargs,
    ):
        self.n_good = _integer_min(n_good, 1, "n_good")
        self.n_bad = _integer_min(n_bad, 0, "n_bad")
        self.accuracy = _open_unit(accuracy, "accuracy", low=0.5, high=1.0)
        self.fit_label_noise = _noise_rate(fit_label_noise, "fit_label_noise")
        self.test_label_noise = _noise_rate(test_label_noise, "test_label_noise")
        super().__init__(
            n_good=self.n_good,
            n_bad=self.n_bad,
            accuracy=self.accuracy,
            fit_label_noise=self.fit_label_noise,
            test_label_noise=self.test_label_noise,
            **kwargs,
        )
        self.strength = float(acc_to_strength(self.accuracy))

    @property
    def n_classes(self) -> int:
        return 2

    def model_ids(self) -> list[str]:
        return [f"good_{i}" for i in range(self.n_good)] + [
            f"noise_{j}" for j in range(self.n_bad)
        ]

    def sample(self, n: int, rng: np.random.Generator):
        return self.sample_split(n, rng, "fit")

    def sample_split(self, n: int, rng: np.random.Generator, split: str):
        if split not in ("fit", "test"):
            raise ValueError("split must be 'fit' or 'test'")
        noise = self.test_label_noise if split == "test" else self.fit_label_noise
        y_clean = rng.integers(0, 2, size=n, dtype=np.int64)
        raw_good = (2 * y_clean - 1)[:, None] * self.strength + rng.standard_normal(
            (n, self.n_good)
        )
        logits_good = 2.0 * self.strength * raw_good
        p_good = np.stack([expit(-logits_good), expit(logits_good)], axis=-1)

        if self.n_bad > 0:
            logits_bad = 0.6 * rng.standard_normal((n, self.n_bad))
            p_bad = np.stack([expit(-logits_bad), expit(logits_bad)], axis=-1)
            scores = np.concatenate([p_good, p_bad], axis=1)
        else:
            scores = p_good

        flipped = rng.random(n) < noise
        y_obs = np.where(flipped, 1 - y_clean, y_clean).astype(np.int64)
        return scores, y_obs, {"split": split, "y_clean": y_clean, "flipped": flipped}

    def oracle_n_models(self) -> int:
        return self.n_good

    def bayes_oracle(self, preds: np.ndarray, latent: dict) -> np.ndarray:
        split = latent.get("split", "fit")
        if split not in ("fit", "test"):
            raise ValueError("latent['split'] must be 'fit' or 'test'")
        noise = self.test_label_noise if split == "test" else self.fit_label_noise
        good = np.maximum(
            np.asarray(preds[:, : self.n_good, :], dtype=float), np.finfo(float).tiny
        )
        logits = np.log(good[:, :, 1]) - np.log(good[:, :, 0])
        q_clean = expit(logits.sum(axis=1))
        q_obs = (1.0 - noise) * q_clean + noise * (1.0 - q_clean)
        return np.stack([1.0 - q_obs, q_obs], axis=-1)
