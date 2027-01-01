"""Logistic-regression stackers (learned linear meta-models).

``StackingLR`` operates on the raw probability features (the classic stacking
baseline). ``StackingLogit`` operates on logit-transformed features; since for
calibrated independent models the Bayes rule is a sum of logits, the logit
stacker is near-oracle on the conditionally-independent pathologies — a strong,
fair competitor that is *not* OKAPI.
"""

from __future__ import annotations

from inspect import signature

import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from fusionbench.eval.metrics import normalize_proba
from fusionbench.methods.base import Method, flatten


def _logit(p: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    p = np.clip(p, eps, 1 - eps)
    return np.log(p / (1 - p))


def _regularization(c_value: float) -> dict[str, float]:
    """scikit-learn 1.10 renamed the inverse penalty C to the penalty alpha."""
    if c_value <= 0 or np.isnan(c_value):
        raise ValueError("c_value must be positive")
    if "alpha" in signature(LogisticRegression).parameters:
        return {"alpha": 1.0 / c_value}
    return {"C": c_value}


class _Stacker(Method):
    use_logit = False

    def __init__(self, c_value: float = 1.0, max_iter: int = 2000):
        self.c_value, self.max_iter = c_value, max_iter

    def _features(self, preds: np.ndarray) -> np.ndarray:
        x = flatten(preds)
        return _logit(x) if self.use_logit else x

    def fit(self, fit_preds, fit_y, *, task, n_classes):
        super().fit(fit_preds, fit_y, task=task, n_classes=n_classes)
        labels = np.asarray(fit_y).ravel()
        self.provider_shape_ = fit_preds.shape[1:]
        # Small source banks can contain just one observed class.
        estimator = (
            DummyClassifier(strategy="prior")
            if len(np.unique(labels)) == 1
            else LogisticRegression(
                solver="lbfgs", max_iter=self.max_iter, **_regularization(self.c_value)
            )
        )
        self.model = make_pipeline(StandardScaler(), estimator)
        self.model.fit(self._features(fit_preds), labels)
        self.classes_ = self.model.classes_
        return self

    def predict(self, preds):
        if preds.shape[1:] != self.provider_shape_:
            raise ValueError("Prediction provider and class axes must match fitting")
        proba = self.model.predict_proba(self._features(preds))
        # Re-order/pad columns to canonical 0..C-1 in case a class is absent.
        out = np.zeros((proba.shape[0], self.n_classes))
        for j, cls in enumerate(self.classes_):
            out[:, int(cls)] = proba[:, j]
        return normalize_proba(out)


class StackingLR(_Stacker):
    name = "stacking_lr"
    use_logit = False


class StackingLogit(_Stacker):
    name = "stacking_logit"
    use_logit = True


class StackingGBDT(Method):
    """Nonlinear gradient-boosted tree meta-learner over flattened probabilities."""

    name = "stacking_gbdt"

    def __init__(
        self,
        max_iter: int = 100,
        max_depth: int = 3,
        learning_rate: float = 0.05,
        l2_regularization: float = 1.0,
        seed: int = 0,
    ):
        self.max_iter = max_iter
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.l2_regularization = l2_regularization
        self.seed = seed

    def fit(self, fit_preds, fit_y, *, task, n_classes):
        super().fit(fit_preds, fit_y, task=task, n_classes=n_classes)
        labels = np.asarray(fit_y).ravel()
        self.provider_shape_ = fit_preds.shape[1:]
        features = flatten(np.asarray(fit_preds, dtype=float))
        if len(np.unique(labels)) == 1:
            self.model = DummyClassifier(strategy="prior")
        else:
            min_leaf = min(20, max(1, len(labels) // 4))
            self.model = HistGradientBoostingClassifier(
                max_iter=self.max_iter,
                max_depth=self.max_depth,
                learning_rate=self.learning_rate,
                l2_regularization=self.l2_regularization,
                min_samples_leaf=min_leaf,
                early_stopping=False,
                random_state=self.seed,
            )
        self.model.fit(features, labels)
        self.classes_ = self.model.classes_
        return self

    def predict(self, preds):
        if preds.shape[1:] != self.provider_shape_:
            raise ValueError("Prediction provider and class axes must match fitting")
        proba = self.model.predict_proba(flatten(np.asarray(preds, dtype=float)))
        out = np.zeros((proba.shape[0], self.n_classes), dtype=float)
        for j, cls in enumerate(self.classes_):
            out[:, int(cls)] = proba[:, j]
        return normalize_proba(out)
