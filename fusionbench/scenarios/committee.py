"""Fusion under independent errors and a correlated multiclass control.

The independent binary providers contribute log likelihood ratios. At
clipping limits each contribution accounts for the whole Gaussian tail.
"""

from __future__ import annotations

from typing import ClassVar

import numpy as np

from fusionbench.scenarios import calibrated as cal
from fusionbench.scenarios._validation import (
    closed_unit,
    detector_accuracy,
    integer_min,
)
from fusionbench.scenarios.base import Scenario


class Committee(Scenario):
    """K equal-quality Gaussian detectors with independent errors."""

    task = "binary"
    expected_winners: ClassVar[list[str]] = ["stacking_logit", "simple_average"]
    oracle_description = (
        "Sum of log likelihood ratios for independent censored detectors"
    )

    def __init__(self, k: int = 10, accuracy: float = 0.75, *, name=None):
        integer_min(k, 1, "k")
        detector_accuracy(accuracy)
        super().__init__(k=k, accuracy=accuracy, name=name)
        self.k, self.accuracy = k, accuracy

    @property
    def n_classes(self) -> int:
        return 2

    def model_ids(self) -> list[str]:
        return [f"m{i}" for i in range(self.k)]

    def sample(self, n, rng):
        y = rng.integers(0, 2, n)
        cols = [
            cal.to_binary_proba(cal.binary_calibrated(y, self.accuracy, rng))
            for _ in range(self.k)
        ]
        return np.stack(cols, axis=1), y, {}

    def bayes_oracle(self, preds, latent):
        return cal.binary_independent_oracle(preds, accuracy=self.accuracy)


class DeadWeight(Scenario):
    """Strong models mixed with near-random garbage models.

    The noise scores are independent of the label. Their likelihood ratio
    is exactly one even when an individual score is far from 0.5.
    """

    task = "binary"
    expected_winners: ClassVar[list[str]] = [
        "stacking_logit",
        "top_5",
        "nsga3",
        "okapi",
    ]
    oracle_description = (
        "Sum of detector log likelihood ratios over informative providers only"
    )

    def __init__(
        self, n_good: int = 4, n_bad: int = 6, accuracy: float = 0.82, *, name=None
    ):
        integer_min(n_good, 0, "n_good")
        integer_min(n_bad, 0, "n_bad")
        if not n_good and not n_bad:
            raise ValueError("n_good and n_bad must specify at least one provider")
        detector_accuracy(accuracy)
        super().__init__(n_good=n_good, n_bad=n_bad, accuracy=accuracy, name=name)
        self.n_good, self.n_bad, self.accuracy = n_good, n_bad, accuracy

    @property
    def n_classes(self) -> int:
        return 2

    def model_ids(self):
        return [f"good{i}" for i in range(self.n_good)] + [
            f"bad{i}" for i in range(self.n_bad)
        ]

    def sample(self, n, rng):
        y = rng.integers(0, 2, n)
        cols = [
            cal.to_binary_proba(cal.binary_calibrated(y, self.accuracy, rng))
            for _ in range(self.n_good)
        ]
        cols += [
            cal.to_binary_proba(cal.random_binary(y, rng)) for _ in range(self.n_bad)
        ]
        return np.stack(cols, axis=1), y, {}

    def bayes_oracle(self, preds, latent):
        # Garbage models are independent of y, so their log-likelihood ratio is
        # identically 0 (their realised logit is noise, not evidence). The Bayes
        # oracle therefore sums logits over the informative models only.
        good = preds[:, : self.n_good, :]
        return cal.binary_independent_oracle(good, accuracy=self.accuracy)

    def oracle_n_models(self) -> int:
        return self.n_good


class Needle(DeadWeight):
    """Needle-in-a-haystack: a few informative models among many noise models.

    Stresses meta-learner robustness to a wide feature space and rewards
    parsimonious selection (compact, auditable, cheap-at-inference rules).
    """

    expected_winners: ClassVar[list[str]] = ["okapi", "stacking_logit", "top_5"]
    oracle_description = (
        "Sum of detector log likelihood ratios over informative providers only"
    )

    def __init__(
        self, n_good: int = 3, n_bad: int = 97, accuracy: float = 0.80, *, name=None
    ):
        super().__init__(n_good=n_good, n_bad=n_bad, accuracy=accuracy, name=name)


class Saturated(Scenario):
    """Redundant pool of near-identical, individually-excellent models.

    A shared Gaussian component limits the gain from pooling. The accuracy
    parameter controls separation, while the achieved top-1 rate also depends
    on the class count. At perfect correlation all providers coincide.
    """

    task = "multiclass"
    expected_winners: ClassVar[list[str]] = ["best_single", "simple_average", "okapi"]
    oracle_description = "Gaussian posterior weighted for shared logit noise"

    def __init__(
        self,
        k: int = 6,
        n_classes: int = 4,
        accuracy: float = 0.95,
        corr: float = 0.95,
        *,
        name=None,
    ):
        integer_min(k, 1, "k")
        integer_min(n_classes, 2, "n_classes")
        detector_accuracy(accuracy)
        closed_unit(corr, "corr")
        super().__init__(
            k=k, n_classes=n_classes, accuracy=accuracy, corr=corr, name=name
        )
        self.k, self._nc, self.accuracy, self.corr = k, n_classes, accuracy, corr

    @property
    def n_classes(self) -> int:
        return self._nc

    def model_ids(self):
        return [f"m{i}" for i in range(self.k)]

    def sample(self, n, rng):
        y = rng.integers(0, self._nc, n)
        shared = rng.standard_normal((n, self._nc))
        cols = [
            cal.multiclass_calibrated(
                y,
                self.accuracy,
                self._nc,
                rng,
                shared_noise=shared,
                shared_weight=self.corr,
            )
            for _ in range(self.k)
        ]
        return np.stack(cols, axis=1), y, {}

    def bayes_oracle(self, preds, latent):
        return cal.multiclass_gaussian_oracle(
            preds, self.accuracy, shared_weight=self.corr
        )
