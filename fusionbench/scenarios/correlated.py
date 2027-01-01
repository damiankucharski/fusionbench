"""Equal-accuracy providers with a block of correlated Gaussian errors.

The block mean is sufficient for the class. Its noise variance is
rho + (1 - rho) / n_block, including at the duplicate limit rho = 1.
"""

from __future__ import annotations

from typing import ClassVar

import numpy as np
from scipy.special import softmax

from fusionbench.scenarios import calibrated as cal
from fusionbench.scenarios._validation import (
    closed_unit,
    detector_accuracy,
    integer_min,
    open_unit,
)
from fusionbench.scenarios.base import Scenario


class CorrelatedRedundancy(Scenario):
    task = "binary"
    expected_winners: ClassVar[list[str]] = ["stacking_logit", "nsga3", "okapi"]
    oracle_description = "Gaussian discriminant down-weighting the correlated block"

    def __init__(
        self,
        n_block: int = 8,
        n_diverse: int = 2,
        accuracy: float = 0.75,
        corr: float = 0.85,
        *,
        name=None,
    ):
        integer_min(n_block, 0, "n_block")
        integer_min(n_diverse, 0, "n_diverse")
        if not n_block and not n_diverse:
            raise ValueError("n_block and n_diverse must specify at least one provider")
        detector_accuracy(accuracy)
        closed_unit(corr, "corr")
        super().__init__(
            n_block=n_block,
            n_diverse=n_diverse,
            accuracy=accuracy,
            corr=corr,
            name=name,
        )
        self.n_block, self.n_diverse = n_block, n_diverse
        self.accuracy, self.corr = accuracy, corr

    @property
    def n_classes(self) -> int:
        return 2

    def model_ids(self):
        return [f"block{i}" for i in range(self.n_block)] + [
            f"diverse{i}" for i in range(self.n_diverse)
        ]

    def sample(self, n, rng):
        s = cal.acc_to_strength(self.accuracy)
        w = self.corr
        y = rng.integers(0, 2, n)
        signal = (2.0 * y - 1.0) * s
        shared = rng.standard_normal(n)
        t_cols = []
        for _ in range(self.n_block):
            e = rng.standard_normal(n)
            t_cols.append(signal + np.sqrt(w) * shared + np.sqrt(1 - w) * e)
        for _ in range(self.n_diverse):
            t_cols.append(signal + rng.standard_normal(n))
        t = np.stack(t_cols, axis=1)  # [N, K]
        logits = 2.0 * s * t
        preds = np.stack((cal.sigmoid(-logits), cal.sigmoid(logits)), axis=-1)
        return preds, y, {}

    def bayes_oracle(self, preds, latent):
        logp = cal.log_report_probabilities(preds)
        m = self.n_block
        evidence = logp[:, m:].sum(axis=1)
        if m:
            # Only the all-ones eigendirection distinguishes the classes.
            # At rho=1 identical copies contribute exactly one report.
            evidence += logp[:, :m].sum(axis=1) / (1 + (m - 1) * self.corr)
        return softmax(evidence, axis=1)


class CalibratedSuppressor(Scenario):
    """Two individually calibrated providers with potentially opposite joint weights.

    The standard deviations of the two Gaussian logits are 2 and 1. Changing
    their class-conditional correlation preserves both marginal calibration curves.
    Kahn (2004) derives the affine aggregate for class-conditional Gaussian
    log odds with shared covariance. Here unequal marginal variances make the
    weaker provider's joint coefficient negative when correlation exceeds 0.5.
    Kahn, "A Generative Bayesian Model for Aggregating Experts' Probabilities"
    (UAI 2004), https://arxiv.org/abs/1207.4144.
    """

    primary_metric = "brier"
    expected_winners: ClassVar[list[str]] = ["stacking_logit"]
    oracle_description = (
        "Gaussian likelihood ratio of two correlated calibrated source logits"
    )

    def __init__(self, corr: float = 0.85, *, name=None):
        open_unit(corr, "corr", low=-1)
        super().__init__(corr=corr, name=name)
        self.corr = float(corr)
        self.covariance = np.array([[4.0, 2 * corr], [2 * corr, 1.0]])

    @property
    def n_classes(self):
        return 2

    def model_ids(self):
        return ["source_0", "source_1"]

    def sample(self, n, rng):
        y = rng.integers(2, size=n)
        class_sign = 2 * y[:, None] - 1
        logits = rng.standard_normal((n, 2)) @ np.linalg.cholesky(self.covariance).T
        logits += class_sign * (0.5 * self.covariance.diagonal())
        preds = np.stack((cal.sigmoid(-logits), cal.sigmoid(logits)), axis=2)
        return preds, y, {}

    def bayes_oracle(self, preds, latent):
        weights = np.linalg.solve(self.covariance, self.covariance.diagonal())
        logits = np.log(preds[:, :, 1]) - np.log(preds[:, :, 0])
        return cal.to_binary_proba(cal.sigmoid(logits @ weights))
