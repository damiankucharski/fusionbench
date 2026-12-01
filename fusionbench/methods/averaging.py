"""Averaging / selection baselines (no learned meta-model)."""

from __future__ import annotations

from numbers import Integral

import numpy as np

from fusionbench.eval.metrics import HIGHER_BETTER, normalize_proba, score
from fusionbench.methods.base import Method


def _model_val_f1(
    fit_preds: np.ndarray, fit_y: np.ndarray, n_classes: int
) -> np.ndarray:
    return np.array(
        [
            score(fit_y, fit_preds[:, m, :], n_classes, metrics=("macro_f1",))[
                "macro_f1"
            ]
            for m in range(fit_preds.shape[1])
        ]
    )


class SimpleAverage(Method):
    name = "simple_average"

    def predict(self, preds):
        return normalize_proba(preds.mean(axis=1))


class BestSingle(Method):
    name = "best_single"

    def fit(self, fit_preds, fit_y, *, task, n_classes):
        super().fit(fit_preds, fit_y, task=task, n_classes=n_classes)
        self.best = int(np.argmax(_model_val_f1(fit_preds, fit_y, n_classes)))
        return self

    def predict(self, preds):
        return normalize_proba(preds[:, self.best, :])

    @property
    def n_models_used(self) -> int | None:
        return 1 if hasattr(self, "best") else None


class TopK(Method):
    def __init__(self, k: int = 5):
        self.k = k
        self.name = f"top_{k}"

    def fit(self, fit_preds, fit_y, *, task, n_classes):
        super().fit(fit_preds, fit_y, task=task, n_classes=n_classes)
        f1 = _model_val_f1(fit_preds, fit_y, n_classes)
        k = min(self.k, fit_preds.shape[1])
        self.idx = np.argsort(-f1)[:k]
        return self

    def predict(self, preds):
        return normalize_proba(preds[:, self.idx, :].mean(axis=1))

    @property
    def n_models_used(self) -> int | None:
        return int(len(self.idx)) if hasattr(self, "idx") else None


class TopN(Method):
    """Average the best-scoring prefix of providers ranked on the fit split.

    Score each provider individually, sort best to worst, then score the mean
    of each prefix, including the full pool. Equal individual scores retain
    input order. Equal prefix scores favor the shorter prefix.
    """

    name = "top_n"

    def __init__(self, metric: str | None = None):
        if metric is not None and metric not in HIGHER_BETTER:
            raise ValueError(f"Unknown selection metric {metric!r}")
        self.metric = metric

    def fit(self, fit_preds, fit_y, *, task, n_classes, primary_metric="macro_f1"):
        super().fit(fit_preds, fit_y, task=task, n_classes=n_classes)
        metric = self.metric or primary_metric
        if metric not in HIGHER_BETTER:
            raise ValueError(f"Unknown selection metric {metric!r}")
        preds = np.asarray(fit_preds)
        labels = np.asarray(fit_y).ravel()
        if (
            preds.ndim != 3
            or preds.shape[0] != len(labels)
            or preds.shape[2] != n_classes
            or min(preds.shape) < 1
        ):
            raise ValueError(
                "Expected nonempty predictions [sample, provider, class] and matching labels"
            )

        def value(p):
            result = score(labels, p, n_classes, metrics=(metric,))[metric]
            if not np.isfinite(result):
                raise ValueError(f"{metric} is undefined for the fitting sample")
            return result

        individual = np.array([value(preds[:, i, :]) for i in range(preds.shape[1])])
        direction = -1 if HIGHER_BETTER[metric] else 1
        ranking = np.argsort(direction * individual, kind="stable")
        total = np.zeros((len(labels), n_classes), dtype=float)
        prefix_scores = []
        for n, i in enumerate(ranking, start=1):
            total += preds[:, i, :]
            prefix_scores.append(value(total / n))
        self.metric_ = metric
        self.ranking_ = ranking
        self.individual_scores_ = individual
        self.prefix_scores_ = np.asarray(prefix_scores)
        self.n_selected_ = int(np.argmin(direction * self.prefix_scores_)) + 1
        self.selected_indices_ = ranking[: self.n_selected_].copy()
        return self

    def predict(self, preds):
        if not hasattr(self, "selected_indices_"):
            raise ValueError("Fit top_n before prediction")
        preds = np.asarray(preds)
        if preds.ndim != 3 or preds.shape[1:] != (len(self.ranking_), self.n_classes):
            raise ValueError("Prediction provider and class axes must match fitting")
        total = np.zeros((preds.shape[0], self.n_classes), dtype=float)
        for i in self.selected_indices_:
            total += preds[:, i, :]
        return normalize_proba(total / self.n_selected_)

    @property
    def n_models_used(self) -> int | None:
        return int(self.n_selected_) if hasattr(self, "n_selected_") else None


class CaruanaSelection(Method):
    """Greedy forward ensemble selection with replacement (Caruana et al. 2004).

    Initializes with the best ``init_top_k`` base models under the selection
    metric and greedily appends one base model per step (with replacement) up
    to ``n_steps`` total members, keeping the shortest step count that achieves
    the best fit-split score. Equal candidate scores break ties by input order.
    """

    name = "caruana"

    def __init__(
        self,
        n_steps: int = 25,
        init_top_k: int = 1,
        metric: str | None = None,
    ):
        if (
            isinstance(n_steps, (bool, np.bool_))
            or not isinstance(n_steps, Integral)
            or int(n_steps) < 1
        ):
            raise ValueError("n_steps must be an integer >= 1")
        if (
            isinstance(init_top_k, (bool, np.bool_))
            or not isinstance(init_top_k, Integral)
            or int(init_top_k) < 1
        ):
            raise ValueError("init_top_k must be an integer >= 1")
        if metric is not None and metric not in HIGHER_BETTER:
            raise ValueError(f"Unknown selection metric {metric!r}")
        self.n_steps = int(n_steps)
        self.init_top_k = int(init_top_k)
        self.metric = metric

    def fit(self, fit_preds, fit_y, *, task, n_classes, primary_metric="macro_f1"):
        super().fit(fit_preds, fit_y, task=task, n_classes=n_classes)
        metric = self.metric or primary_metric
        if metric not in HIGHER_BETTER:
            raise ValueError(f"Unknown selection metric {metric!r}")
        preds = np.asarray(fit_preds, dtype=float)
        labels = np.asarray(fit_y).ravel()
        if (
            preds.ndim != 3
            or preds.shape[0] != len(labels)
            or preds.shape[2] != n_classes
            or min(preds.shape) < 1
        ):
            raise ValueError(
                "Expected nonempty predictions [sample, provider, class] and matching labels"
            )
        k = preds.shape[1]
        direction = -1.0 if HIGHER_BETTER[metric] else 1.0

        if metric == "brier":
            onehot = np.eye(n_classes, dtype=float)[labels.astype(int)]

            def loss(p):
                normed = normalize_proba(p)
                return float(np.mean(np.sum((normed - onehot) ** 2, axis=1)))
        else:

            def loss(p):
                val = score(labels, p, n_classes, metrics=(metric,))[metric]
                if not np.isfinite(val):
                    raise ValueError(f"{metric} is undefined for the fitting sample")
                return direction * float(val)

        individual = np.array([loss(preds[:, m, :]) for m in range(k)], dtype=float)
        ranking = np.argsort(individual, kind="stable")
        init_n = min(self.init_top_k, k, self.n_steps)

        counts = np.zeros(k, dtype=np.int64)
        for idx in ranking[:init_n]:
            counts[idx] += 1
        running_sum = preds[:, ranking[:init_n], :].sum(axis=1)
        step = init_n
        best_loss = loss(running_sum / step)
        best_counts = counts.copy()

        while step < self.n_steps:
            next_step = step + 1
            best_cand = 0
            best_cand_loss = np.inf
            for m in range(k):
                cand_loss = loss((running_sum + preds[:, m, :]) / next_step)
                if cand_loss < best_cand_loss - 1e-15:
                    best_cand_loss = cand_loss
                    best_cand = m
            counts[best_cand] += 1
            running_sum = running_sum + preds[:, best_cand, :]
            step = next_step
            if best_cand_loss < best_loss - 1e-15:
                best_loss = best_cand_loss
                best_counts = counts.copy()

        self.metric_ = metric
        self.counts_ = best_counts
        self.weights_ = best_counts.astype(float) / float(best_counts.sum())
        self.selected_indices_ = np.flatnonzero(best_counts > 0)
        self.n_selected_ = int(len(self.selected_indices_))
        self.n_steps_used_ = int(best_counts.sum())
        return self

    def predict(self, preds):
        if not hasattr(self, "weights_"):
            raise ValueError("Fit caruana before prediction")
        preds = np.asarray(preds, dtype=float)
        if preds.ndim != 3 or preds.shape[1:] != (len(self.weights_), self.n_classes):
            raise ValueError("Prediction provider and class axes must match fitting")
        fused = np.tensordot(self.weights_, preds, axes=(0, 1))
        return normalize_proba(fused)

    @property
    def n_models_used(self) -> int | None:
        return int(self.n_selected_) if hasattr(self, "n_selected_") else None


class ValWeighted(Method):
    """Weighted average with weights softmax(beta * (val_f1 - 0.5))."""

    name = "val_weighted"

    def __init__(self, beta: float = 8.0):
        self.beta = beta

    def fit(self, fit_preds, fit_y, *, task, n_classes):
        super().fit(fit_preds, fit_y, task=task, n_classes=n_classes)
        f1 = _model_val_f1(fit_preds, fit_y, n_classes)
        z = self.beta * (f1 - 0.5)
        z -= z.max()
        w = np.exp(z)
        self.w = w / w.sum()
        return self

    def predict(self, preds):
        fused = np.tensordot(self.w, preds, axes=(0, 1))  # [N, C]
        return normalize_proba(fused)
