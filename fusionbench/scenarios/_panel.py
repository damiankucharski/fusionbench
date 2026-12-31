"""Common signal and difficulty law for three multiclass providers."""

from numbers import Integral, Real

import numpy as np
from scipy.special import softmax

from fusionbench.scenarios.base import Scenario
from fusionbench.scenarios.calibrated import log_report_probabilities


def finite(value, name, *, high=np.inf):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real number")
    value = float(value)
    if not np.isfinite(value) or not 0 <= value <= high:
        raise ValueError(f"{name} must be a finite number in [0, {high}]")
    return value


def centered_logits(p, temperature):
    """Remove the additive log normalizer on each provider's class axis."""
    logp = log_report_probabilities(p)
    return (logp - logp.mean(axis=-1, keepdims=True)) * temperature


class ThreeProviderPanel(Scenario):
    """Gaussian class contrasts with a shared binary difficulty variable."""

    task = "multiclass"
    primary_metric = "brier"

    def __init__(
        self,
        *,
        n_classes=10,
        separation=6.0,
        hard_fraction=0.15,
        hard_scale=0.55,
        strengths=(1.0, 0.9, 0.8),
        temperatures=(1.5, 1.0, 0.75),
        confusion_bias=0.0,
        name=None,
    ):
        if (
            isinstance(n_classes, (bool, np.bool_))
            or not isinstance(n_classes, Integral)
            or n_classes < 3
        ):
            raise ValueError("n_classes must be an integer of at least 3")
        self._classes = int(n_classes)
        self.separation = finite(separation, "separation")
        self.hard_fraction = finite(hard_fraction, "hard_fraction", high=1)
        self.hard_scale = finite(hard_scale, "hard_scale", high=1)
        self.confusion_bias = finite(confusion_bias, "confusion_bias")
        if np.shape(strengths) != (3,) or np.shape(temperatures) != (3,):
            raise ValueError("Provide three strengths and three temperatures")
        self.strengths = tuple(finite(s, "strengths") for s in strengths)
        self.temperatures = tuple(finite(t, "temperatures") for t in temperatures)
        if min(self.temperatures) <= 0:
            raise ValueError("temperatures must be positive")
        super().__init__(
            name=name,
            n_classes=self._classes,
            separation=self.separation,
            hard_fraction=self.hard_fraction,
            hard_scale=self.hard_scale,
            strengths=self.strengths,
            temperatures=self.temperatures,
            confusion_bias=self.confusion_bias,
        )

    @property
    def n_classes(self):
        return self._classes

    def model_ids(self):
        return ["provider_0", "provider_1", "provider_2"]

    def _draw_scores(self, n, seed, rho):
        rng = np.random.default_rng(seed)
        y = rng.integers(self.n_classes, size=n)
        hard = rng.random(n) < self.hard_fraction
        shared = rng.standard_normal((n, 1, self.n_classes))
        private = rng.standard_normal((n, 3, self.n_classes))
        logits = np.sqrt(rho) * shared + np.sqrt(1 - rho) * private
        boost = self.separation * np.where(hard, self.hard_scale, 1.0)
        rows = np.arange(n)[:, None]
        providers = np.arange(3)
        logits[rows, providers, y[:, None]] += boost[:, None] * self.strengths
        wrong = (y[:, None] + 1 + providers % (self.n_classes - 1)) % self.n_classes
        logits[rows, providers, wrong] += hard[:, None] * self.confusion_bias
        scores = softmax(logits / np.asarray(self.temperatures)[:, None], axis=2)
        return scores, y, {"hard": hard}

    def _regimes(self, label):
        """Log prior and centered Gaussian mean for each possible difficulty."""
        for hard, prior in (
            (False, 1 - self.hard_fraction),
            (True, self.hard_fraction),
        ):
            if not prior:
                continue
            mean = np.zeros((3, self.n_classes))
            scale = self.hard_scale if hard else 1.0
            mean[:, label] = self.separation * scale * np.asarray(self.strengths)
            if hard:
                j = np.arange(3)
                mean[j, (label + 1 + j % (self.n_classes - 1)) % self.n_classes] = (
                    self.confusion_bias
                )
            yield np.log(prior), mean - mean.mean(axis=1, keepdims=True)
