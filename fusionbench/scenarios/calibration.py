"""Calibration-driven pathologies.

These are judged primarily by log-loss, not accuracy: miscalibration leaves the
argmax decision (and thus accuracy/F1) unchanged but ruins probability quality.
Methods that recalibrate in logit space (logistic stackers) win; plain averaging
and confidence-routing do not. Another honest, non-OKAPI-favouring region.
"""

from __future__ import annotations

from typing import ClassVar

import numpy as np
from scipy.special import expit

from fusionbench.scenarios import calibrated as cal
from fusionbench.scenarios._validation import (
    closed_unit,
    detector_accuracy,
    integer_min,
)
from fusionbench.scenarios.base import Scenario


class Miscalibration(Scenario):
    """Scale logit multipliers k to k**temperature_range (0..1)."""

    task = "binary"
    primary_metric = "log_loss"
    expected_winners: ClassVar[list[str]] = ["stacking_logit", "stacking_lr"]
    oracle_description = "per-model recalibration then logit-sum"

    def __init__(
        self,
        k: int = 6,
        accuracy: float = 0.78,
        temperature_range: float = 1.0,
        name: str | None = None,
    ):
        integer_min(k, 1, "k")
        detector_accuracy(accuracy)
        closed_unit(temperature_range, "temperature_range")
        self.temperature_range = temperature_range
        kw = {}
        if temperature_range != 1:
            kw["temperature_range"] = temperature_range
        super().__init__(name=name, k=k, accuracy=accuracy, **kw)
        self.k, self.accuracy = k, accuracy

    @property
    def n_classes(self):
        return 2

    def model_ids(self):
        return [f"m{i}" for i in range(self.k)]

    def _temperatures(self):
        return np.linspace(0.5, 2.5, self.k) ** self.temperature_range

    def sample(self, n, rng):
        y = rng.integers(0, 2, n)
        ks = self._temperatures()
        cols = []
        for k in ks:
            true_p = cal.binary_calibrated(y, self.accuracy, rng)
            # Compute each channel directly. 1 - sigmoid(z) loses information
            # about upper-tail clipping when the temperature is large.
            z = k * cal.logit(true_p)
            cols.append(np.column_stack((expit(-z), expit(z))))
        return np.stack(cols, axis=1), y, {"ks": ks}

    def bayes_oracle(self, preds, latent):
        ks = self._temperatures()
        logp = cal.log_report_probabilities(preds)
        raw = expit((logp[:, :, 1] - logp[:, :, 0]) / ks)
        # Recognize atoms in the recorded channels before inversion roundoff.
        floor = cal.DETECTOR_FLOOR
        low = expit(ks * cal.logit(floor))
        high_complement = expit(-ks * cal.logit(1 - floor))
        raw = np.where(preds[:, :, 1] <= low, floor, raw)
        raw = np.where(preds[:, :, 0] <= high_complement, 1 - floor, raw)
        evidence = cal.detector_log_ratio(raw, self.accuracy).sum(axis=1)
        return np.column_stack((expit(-evidence), expit(evidence)))


class MulticlassCommittee(Scenario):
    """K independent logit-normal multiclass models (multiclass control)."""

    task = "multiclass"
    expected_winners: ClassVar[list[str]] = ["stacking_lr", "simple_average"]
    oracle_description = "strength-weighted product from independent Gaussian logits"

    def __init__(
        self, k: int = 8, n_classes: int = 5, accuracy: float = 0.6, *, name=None
    ):
        integer_min(k, 1, "k")
        integer_min(n_classes, 2, "n_classes")
        detector_accuracy(accuracy)
        super().__init__(k=k, n_classes=n_classes, accuracy=accuracy, name=name)
        self.k, self._nc, self.accuracy = k, n_classes, accuracy

    @property
    def n_classes(self):
        return self._nc

    def model_ids(self):
        return [f"m{i}" for i in range(self.k)]

    def sample(self, n, rng):
        y = rng.integers(0, self._nc, n)
        cols = [
            cal.multiclass_calibrated(y, self.accuracy, self._nc, rng)
            for _ in range(self.k)
        ]
        return np.stack(cols, axis=1), y, {}

    def bayes_oracle(self, preds, latent):
        return cal.multiclass_gaussian_oracle(preds, self.accuracy)
