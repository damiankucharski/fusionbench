"""Latent difficulty regime switching between independent easy rows and correlated hard rows."""

from __future__ import annotations

from numbers import Integral, Real
from typing import ClassVar

import numpy as np
from scipy.special import expit

from fusionbench.scenarios.base import Scenario
from fusionbench.scenarios.calibrated import acc_to_strength


def _closed_unit(value, name: str) -> float:
    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, Real)
        or not np.isfinite(value)
        or not 0.0 <= float(value) <= 1.0
    ):
        raise ValueError(f"{name} must be a finite float in [0, 1]")
    return float(value)


def _open_unit(value, name: str, *, low: float = 0.0, high: float = 1.0) -> float:
    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, Real)
        or not np.isfinite(value)
        or not low < float(value) < high
    ):
        raise ValueError(f"{name} must be a finite float in ({low}, {high})")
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


def _integer_min(value, minimum: int, name: str) -> int:
    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, Integral)
        or int(value) < minimum
    ):
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


class DifficultyCorrelation(Scenario):
    """Row-dependent error correlation inferred solely from within-row dispersion.

    Each row is either easy (independent Gaussian noise across base models,
    higher accuracy) or hard (strongly equicorrelated Gaussian noise across all
    base models, lower accuracy). The difficulty indicator is unobserved at
    prediction time, yet the within-row variance of the reported logits reveals
    whether tight agreement comes from genuine independent confirmation or from
    a shared hard-row error mode. No linear function of logits can separate the
    two regimes, whereas nonlinear combiners that inspect cross-model spread
    can dampen confidence selectively on correlated hard rows.
    """

    task = "binary"
    primary_metric = "brier"
    evaluation_group_fields: ClassVar[tuple[str, ...]] = ("hard",)
    expected_winners: ClassVar[list[str]] = ["stacking_gbdt"]
    oracle_description = (
        "Exact two-component equicorrelated Gaussian mixture posterior "
        "marginalizing the latent easy/hard correlation regime"
    )

    def __init__(
        self,
        k: int = 6,
        hard_fraction: float = 0.45,
        easy_accuracy: float = 0.85,
        hard_accuracy: float = 0.65,
        hard_corr: float = 0.92,
        **kwargs,
    ):
        self.k = _integer_min(k, 2, "k")
        self.hard_fraction = _closed_unit(hard_fraction, "hard_fraction")
        self.easy_accuracy = _open_unit(
            easy_accuracy, "easy_accuracy", low=0.5, high=1.0
        )
        self.hard_accuracy = _open_unit(
            hard_accuracy, "hard_accuracy", low=0.5, high=1.0
        )
        self.hard_corr = _half_open_corr(hard_corr, "hard_corr")
        super().__init__(
            k=self.k,
            hard_fraction=self.hard_fraction,
            easy_accuracy=self.easy_accuracy,
            hard_accuracy=self.hard_accuracy,
            hard_corr=self.hard_corr,
            **kwargs,
        )
        self.easy_strength = float(acc_to_strength(self.easy_accuracy))
        self.hard_strength = float(acc_to_strength(self.hard_accuracy))
        self.report_scale = float(
            np.sqrt(
                (1.0 - self.hard_fraction) * self.easy_strength**2
                + self.hard_fraction * self.hard_strength**2
            )
        )

    @property
    def n_classes(self) -> int:
        return 2

    def model_ids(self) -> list[str]:
        return [f"model_{i}" for i in range(self.k)]

    def sample(self, n: int, rng: np.random.Generator):
        y = rng.integers(0, 2, size=n, dtype=np.int64)
        hard = rng.random(n) < self.hard_fraction
        common = rng.standard_normal(n)
        indep = rng.standard_normal((n, self.k))
        rho = self.hard_corr
        hard_noise = np.sqrt(rho) * common[:, None] + np.sqrt(1.0 - rho) * indep
        noise = np.where(hard[:, None], hard_noise, indep)
        strength = np.where(hard, self.hard_strength, self.easy_strength)
        raw = ((2 * y - 1) * strength)[:, None] + noise
        logits = 2.0 * self.report_scale * raw
        scores = np.stack([expit(-logits), expit(logits)], axis=-1)
        return scores, y, {"hard": hard, "raw": raw}

    def _regime_log_density(
        self, mean_t: np.ndarray, ss_t: np.ndarray, *, sign: float, strength: float, corr: float
    ) -> np.ndarray:
        k = self.k
        lam_mean = 1.0 + (k - 1) * corr
        lam_orth = 1.0 - corr
        log_det = np.log(lam_mean) + (k - 1) * np.log(lam_orth)
        quad = (k * (mean_t - sign * strength) ** 2) / lam_mean + ss_t / lam_orth
        return -0.5 * (log_det + quad)

    def bayes_oracle(self, preds: np.ndarray, latent: dict) -> np.ndarray:
        safe = np.maximum(np.asarray(preds, dtype=float), np.finfo(float).tiny)
        logits = np.log(safe[:, :, 1]) - np.log(safe[:, :, 0])
        raw = logits / (2.0 * self.report_scale)
        mean_t = raw.mean(axis=1)
        ss_t = np.sum((raw - mean_t[:, None]) ** 2, axis=1)

        if self.hard_fraction == 0.0:
            lp1 = self._regime_log_density(
                mean_t, ss_t, sign=1.0, strength=self.easy_strength, corr=0.0
            )
            lp0 = self._regime_log_density(
                mean_t, ss_t, sign=-1.0, strength=self.easy_strength, corr=0.0
            )
        elif self.hard_fraction == 1.0:
            lp1 = self._regime_log_density(
                mean_t, ss_t, sign=1.0, strength=self.hard_strength, corr=self.hard_corr
            )
            lp0 = self._regime_log_density(
                mean_t, ss_t, sign=-1.0, strength=self.hard_strength, corr=self.hard_corr
            )
        else:
            log_easy = np.log(1.0 - self.hard_fraction)
            log_hard = np.log(self.hard_fraction)
            lp1 = np.logaddexp(
                log_easy
                + self._regime_log_density(
                    mean_t, ss_t, sign=1.0, strength=self.easy_strength, corr=0.0
                ),
                log_hard
                + self._regime_log_density(
                    mean_t,
                    ss_t,
                    sign=1.0,
                    strength=self.hard_strength,
                    corr=self.hard_corr,
                ),
            )
            lp0 = np.logaddexp(
                log_easy
                + self._regime_log_density(
                    mean_t, ss_t, sign=-1.0, strength=self.easy_strength, corr=0.0
                ),
                log_hard
                + self._regime_log_density(
                    mean_t,
                    ss_t,
                    sign=-1.0,
                    strength=self.hard_strength,
                    corr=self.hard_corr,
                ),
            )
        posterior_logit = lp1 - lp0
        return np.stack([expit(-posterior_logit), expit(posterior_logit)], axis=-1)
