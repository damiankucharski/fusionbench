"""Boolean labels observed through noisy Gaussian detectors.

In the fair-bit law, independent bit posteriors combine by products for AND,
inclusion-exclusion for OR and a polynomial interaction for XOR. A min/max
tree can encode the logical truth table on bits, but that does not make it
an exact posterior for uncertain bits.

Optional case controls reweight the fair-bit reference law. positive_prevalence
is P(y=1); decisive_fraction is P(decisive | eligible label). The eligible
outcome is negative for a veto or single weakest-link failure and positive for
a sole rescue, second-only pathway, or safe rescue-only compound branch.
Within each group, Boolean patterns retain their reference proportions.
The stress posterior uses the changed joint prior and observed detector scores.

Each condition has ``rep`` independent measurements given its value.
"""

from __future__ import annotations

from itertools import product
from typing import ClassVar

import numpy as np
from scipy.special import expit
from scipy.stats import binom

from fusionbench.scenarios import calibrated as cal
from fusionbench.scenarios._validation import (
    closed_unit,
    detector_accuracy,
    integer_min,
)
from fusionbench.scenarios.base import Scenario


def _detector(cond: np.ndarray, accuracy: float, rng) -> np.ndarray:
    """Censored [N,2] detector of one Boolean condition."""
    return cal.to_binary_proba(cal.binary_calibrated(cond, accuracy, rng))


def _reps(cond, accuracy, rep, rng):
    return [_detector(cond, accuracy, rng) for _ in range(rep)]


def _combine(p1_cols: np.ndarray, accuracy: float) -> np.ndarray:
    """Posterior of a fair bit given independent, censored detector reports."""
    return expit(cal.detector_log_ratio(p1_cols, accuracy).sum(axis=1))


class _GateScenario(Scenario):
    """Reweight decisive, other eligible and opposite-label Boolean patterns.

    Patterns within a group remain equiprobable. Detector likelihoods given
    the bits are unchanged. The posterior reweights the same three observable
    evidence masses by their new prior divided by their original prior.
    """

    def __init__(
        self, knobs, /, *, positive_prevalence=None, decisive_fraction=None, name=None
    ):
        # Subclasses pass their detector settings separately. Only the named
        # options above can be forwarded by callers of a concrete gate.
        integer_min(knobs["rep"], 1, "rep")
        self._depth = knobs.get("m", knobs.get("n_detect", self._fixed_depth))
        self._active = positive_prevalence is not None or decisive_fraction is not None
        self._positive_eligible = self._kind in ("rescue", "paths", "compound")
        self._count_gate = self._kind in ("weak", "rescue")
        if self._active:
            for key, value in (
                ("positive_prevalence", positive_prevalence),
                ("decisive_fraction", decisive_fraction),
            ):
                if value is not None:
                    closed_unit(value, key)
                    knobs[key] = value
            if self._count_gate:
                self._depth = int(self._depth)
                counts = np.arange(self._depth + 1)
                # Count successes in OR, failures in AND. Groups 0,1,2 are
                # opposite label, decisive eligible, other eligible.
                self._pattern_groups = np.minimum(2, counts)
                self._pattern_probs = binom.pmf(counts, self._depth, 0.5)
                # Fair-bit group sizes are 1, d and 2**d - d - 1. Summing
                # binomial masses and subtracting from one loses the rare
                # label long before its conditional likelihood is negligible.
                log_none = -float(self._depth) * np.log(2.0)
                log_one = log_none + np.log(self._depth)
                log_many = (
                    np.log1p(-np.exp(log_none + np.log1p(self._depth)))
                    if self._depth > 1
                    else -np.inf
                )
                log_base = np.array([log_none, log_one, log_many])
            else:
                self._states = np.array(list(product((0, 1), repeat=self._depth)))
                y, decisive = self._outcomes(self._states.T)
                self._pattern_groups = np.where(
                    y != self._positive_eligible, 0, np.where(decisive, 1, 2)
                )
                self._pattern_probs = np.full(len(y), 1 / len(y))
                log_base = np.log(np.bincount(self._pattern_groups) / len(y))
            self._set_prior(log_base, positive_prevalence, decisive_fraction)
            self.evaluation_group_fields = ("decisive",)
            self.oracle_description = (
                "Clipped Gaussian detector likelihoods integrated over Boolean "
                "patterns with the configured label and decisive-case probabilities."
            )
        super().__init__(name=name, **knobs)

    def _set_prior(self, log_base, prevalence, fraction):
        """Adjust label odds and the conditional pattern mix independently."""
        log_eligible = np.logaddexp(log_base[1], log_base[2])
        self._log_weights = np.zeros(3)
        if prevalence is None:
            opposite = np.exp(log_base[0])
            self._positive = 1 - opposite if self._positive_eligible else opposite
        else:
            self._positive = float(prevalence)
            opposite = 1 - self._positive if self._positive_eligible else self._positive
            eligible = self._positive if self._positive_eligible else 1 - self._positive
            with np.errstate(divide="ignore"):
                self._log_weights[0] = np.log(opposite) - log_base[0]
                self._log_weights[1:] = np.log(eligible) - log_eligible

        if fraction is None:
            self._fraction = np.exp(log_base[1] - log_eligible)
            return
        self._fraction = float(fraction)
        if np.isneginf(log_base[2]):  # One bit has no multiple-event state.
            if self._fraction < 1 and np.isfinite(self._log_weights[2]):
                raise ValueError(
                    "Requested decisive fraction assigns mass to an impossible gate pattern"
                )
            return
        with np.errstate(divide="ignore"):
            conditional = np.log([self._fraction, 1 - self._fraction])
        self._log_weights[1:] += conditional - (log_base[1:] - log_eligible)

    def _outcomes(self, bits):
        if self._count_gate:
            count = np.sum(bits, axis=0)
            events = count if self._positive_eligible else self._depth - count
            label = count > 0 if self._positive_eligible else events == 0
            return label, events == 1
        a, b, *tail = bits
        if self._kind == "veto":
            return a & b, (a == 1) & (b == 0)
        if self._kind == "compound":
            (safe,) = tail
            return (a | b) & safe, (a == 0) & (b == 1) & (safe == 1)
        c, d = tail
        return (a & b) | (c & d), ((a & b) == 0) & ((c & d) == 1)

    def _conditions(self, n, rng):
        if not self._active:
            return [rng.integers(0, 2, n) for _ in range(self._depth)]
        if (
            self._count_gate
            and self._depth > 53
            and "positive_prevalence" not in self.knobs
        ):
            # A float64 uniform cannot represent the fair 2**(-d) event.
            opposite = rng.binomial(self._depth, 0.5, n) == 0
            y = ~opposite if self._positive_eligible else opposite
        else:
            y = rng.random(n) < self._positive
        decisive = rng.random(n) < self._fraction
        groups = np.where(y != self._positive_eligible, 0, np.where(decisive, 1, 2))
        u = rng.random(n)
        pattern = np.empty(n, dtype=int)
        for group in range(3):
            rows = groups == group
            if not rows.any():
                continue
            choices = np.flatnonzero(self._pattern_groups == group)
            if len(choices) == 1:
                # A singleton is deterministic even when its fair-bit mass
                # underflows. The requested group mass can still be large.
                pattern[rows] = choices[0]
                continue
            cdf = np.cumsum(self._pattern_probs[choices])
            pattern[rows] = choices[
                np.searchsorted(cdf / cdf[-1], u[rows], side="right")
            ]
        if not self._count_gate:
            return self._states[pattern].T
        # Given its count, every subset has equal probability. This also
        # handles deep conjunctions without enumerating 2**depth states.
        ranks = rng.random((n, self._depth)).argsort(axis=1).argsort(axis=1)
        selected = ranks < pattern[:, None]
        return (selected if self._positive_eligible else ~selected).astype(int).T

    def sample(self, n, rng):
        bits = self._conditions(n, rng)
        y, decisive = self._outcomes(bits)
        cols = []
        for condition, accuracy in zip(bits, self._accuracies(), strict=True):
            cols.extend(_reps(condition, accuracy, self.rep, rng))
        return np.stack(cols, axis=1), y.astype(int), {"decisive": decisive}

    def _accuracies(self):
        if self._kind == "veto":
            return (self.acc_detect, self.acc_veto)
        if self._kind == "compound":
            return (self.acc_core, self.acc_rescue, self.acc_safe)
        return [self.accuracy] * self._depth

    def _weighted_oracle(self, preds):
        evidence = np.stack(
            [
                cal.detector_log_ratio(
                    preds[:, i * self.rep : (i + 1) * self.rep, 1], accuracy
                ).sum(axis=1)
                for i, accuracy in enumerate(self._accuracies())
            ]
        )
        log_one = -np.logaddexp(0, -evidence)
        log_zero = -np.logaddexp(0, evidence)
        if self._count_gate:
            if not self._positive_eligible:
                log_one, log_zero = log_zero, log_one
            none = np.zeros(len(preds))
            one = np.full(len(preds), -np.inf)
            many = one.copy()
            for event, other in zip(log_one, log_zero, strict=True):
                many = np.logaddexp(many, one + event)
                one = np.logaddexp(one + other, none + event)
                none = none + other
            mass = np.stack((none, one, many))
        else:
            mass = np.full((3, len(preds)), -np.inf)
            for state, group in zip(self._states, self._pattern_groups, strict=True):
                joint = np.where(state[:, None], log_one, log_zero).sum(axis=0)
                mass[group] = np.logaddexp(mass[group], joint)
        mass += self._log_weights[:, None]
        eligible_log_odds = np.logaddexp(mass[1], mass[2]) - mass[0]
        return cal.to_binary_proba(
            expit(eligible_log_odds if self._positive_eligible else -eligible_log_odds)
        )


class HardVeto(_GateScenario):
    """Both presence and safety must hold.

    For independent fair bits the posterior is the product of the two bit
    posteriors. A custom pattern prior requires the joint calculation.
    """

    _kind = "veto"
    _fixed_depth = 2

    task = "binary"
    expected_winners: ClassVar[list[str]] = ["okapi", "tpot"]
    oracle_description = (
        "Product of the presence and safety posteriors given censored reports"
    )

    def __init__(
        self, acc_detect: float = 0.85, acc_veto: float = 0.88, rep: int = 3, **kw
    ):
        detector_accuracy(acc_detect, "acc_detect")
        detector_accuracy(acc_veto, "acc_veto")
        super().__init__(
            {"acc_detect": acc_detect, "acc_veto": acc_veto, "rep": rep}, **kw
        )
        self.acc_detect, self.acc_veto, self.rep = acc_detect, acc_veto, rep

    @property
    def n_classes(self):
        return 2

    def model_ids(self):
        return [f"detect{i}" for i in range(self.rep)] + [
            f"veto{i}" for i in range(self.rep)
        ]

    def bayes_oracle(self, preds, latent):
        if self._active:
            return self._weighted_oracle(preds)
        p1 = preds[:, :, 1]
        presence = _combine(p1[:, : self.rep], self.acc_detect)
        safe = _combine(p1[:, self.rep :], self.acc_veto)
        return cal.to_binary_proba(presence * safe)


class HardRescue(_GateScenario):
    """y = OR of n_detect conditions. Each pathway caught by rep detectors.

    Bayes optimum is the noisy-OR; averaging dilutes a single firing pathway, a
    max-like gate keeps it.
    """

    _kind = "rescue"
    _fixed_depth = 3

    task = "binary"
    expected_winners: ClassVar[list[str]] = ["okapi", "tpot"]
    oracle_description = "Noisy OR of condition posteriors given censored reports"

    def __init__(self, n_detect: int = 3, accuracy: float = 0.88, rep: int = 2, **kw):
        integer_min(n_detect, 1, "n_detect")
        detector_accuracy(accuracy)
        super().__init__({"n_detect": n_detect, "accuracy": accuracy, "rep": rep}, **kw)
        self.n_detect, self.accuracy, self.rep = n_detect, accuracy, rep

    @property
    def n_classes(self):
        return 2

    def model_ids(self):
        return [f"c{j}_d{i}" for j in range(self.n_detect) for i in range(self.rep)]

    def bayes_oracle(self, preds, latent):
        if self._active:
            return self._weighted_oracle(preds)
        p1 = preds[:, :, 1]
        pos = np.ones(p1.shape[0])
        for j in range(self.n_detect):
            pj = _combine(p1[:, j * self.rep : (j + 1) * self.rep], self.accuracy)
            pos = pos * (1.0 - pj)
        return cal.to_binary_proba(1.0 - pos)


class WeakestLink(_GateScenario):
    """y = AND of m conditions (each detected by rep models).

    The positive region is the high-corner of an m-cube. A product / min-style
    gate requires every condition to hold; a single linear boundary permits
    trading a high score against a low one.
    """

    _kind = "weak"
    _fixed_depth = 4

    task = "binary"
    expected_winners: ClassVar[list[str]] = ["okapi", "tpot"]
    oracle_description = "Product of condition posteriors given censored reports"

    def __init__(self, m: int = 4, accuracy: float = 0.85, rep: int = 2, **kw):
        integer_min(m, 1, "m")
        detector_accuracy(accuracy)
        super().__init__({"m": m, "accuracy": accuracy, "rep": rep}, **kw)
        self.m, self.accuracy, self.rep = m, accuracy, rep

    @property
    def n_classes(self):
        return 2

    def model_ids(self):
        return [f"link{j}_d{i}" for j in range(self.m) for i in range(self.rep)]

    def bayes_oracle(self, preds, latent):
        if self._active:
            return self._weighted_oracle(preds)
        p1 = preds[:, :, 1]
        pos = np.ones(p1.shape[0])
        for j in range(self.m):
            pos = pos * _combine(
                p1[:, j * self.rep : (j + 1) * self.rep], self.accuracy
            )
        return cal.to_binary_proba(pos)


class TwoPathways(_GateScenario):
    """Either successful pair, A AND B or C AND D, produces a positive.

    Both paths can succeed on the same row. The Boolean rule equals the
    maximum of the two pairwise minima on noiseless bits. With noisy
    detectors and independent fair bits the posterior is the probability
    of the union, computed from the two pairwise products. Changing the
    pattern prior can introduce dependence between the paths.
    """

    _kind = "paths"
    _fixed_depth = 4

    task = "binary"
    expected_winners: ClassVar[list[str]] = ["okapi", "tpot"]
    oracle_description = (
        "Noisy OR of two products of bit posteriors given censored reports"
    )

    def __init__(self, accuracy: float = 0.9, rep: int = 3, **kw):
        detector_accuracy(accuracy)
        super().__init__({"accuracy": accuracy, "rep": rep}, **kw)
        self.accuracy, self.rep = accuracy, rep

    @property
    def n_classes(self):
        return 2

    def model_ids(self):
        return [f"{v}_d{i}" for v in ("a", "b", "c", "d") for i in range(self.rep)]

    def bayes_oracle(self, preds, latent):
        if self._active:
            return self._weighted_oracle(preds)
        p1 = preds[:, :, 1]
        r = self.rep
        pa, pb, pc, pd = (
            _combine(p1[:, i * r : (i + 1) * r], self.accuracy) for i in range(4)
        )
        return cal.to_binary_proba(1.0 - (1.0 - pa * pb) * (1.0 - pc * pd))


class Parity(Scenario):
    """The label is positive exactly when two independent fair bits differ.

    For bit posteriors u and v, the class probability u + v - 2uv contains
    a pairwise interaction. The effect of raising u reverses as v crosses
    one half. An uninformative second detector group gives a constant 0.5.
    """

    task = "binary"
    expected_winners: ClassVar[list[str]] = ["okapi", "tpot"]
    oracle_description = (
        "XOR probability from the two bit posteriors given censored reports"
    )

    def __init__(
        self, accuracy: float = 0.92, rep: int = 2, second_accuracy=None, *, name=None
    ):
        integer_min(rep, 1, "rep")
        detector_accuracy(accuracy)
        knobs = {"accuracy": accuracy, "rep": rep}
        if second_accuracy is not None:
            detector_accuracy(second_accuracy, "second_accuracy")
            knobs["second_accuracy"] = second_accuracy
        self.second_accuracy = second_accuracy
        super().__init__(name=name, **knobs)
        self.accuracy, self.rep = accuracy, rep

    @property
    def n_classes(self):
        return 2

    def model_ids(self):
        return [f"c{j}_d{i}" for j in range(2) for i in range(self.rep)]

    def sample(self, n, rng):
        c1 = rng.integers(0, 2, n)
        c2 = rng.integers(0, 2, n)
        y = (c1 ^ c2).astype(int)
        a = _reps(c1, self.accuracy, self.rep, rng)
        b = _reps(
            c2,
            self.accuracy if self.second_accuracy is None else self.second_accuracy,
            self.rep,
            rng,
        )
        return np.stack(a + b, axis=1), y, {}

    def bayes_oracle(self, preds, latent):
        p1 = preds[:, :, 1]
        second = self.accuracy if self.second_accuracy is None else self.second_accuracy
        a = _combine(p1[:, : self.rep], self.accuracy)
        b = _combine(p1[:, self.rep :], second)
        return cal.to_binary_proba(a * (1 - b) + (1 - a) * b)


class Compound(_GateScenario):
    """y = (core OR rescue) AND safe. Consensus, rescue, and veto in one rule.

    Requires a depth>=2 composition: a consensus core, OR'd with a rescue
    detector, then AND'd (vetoed) by a safety detector. Each concept is detected
    by ``rep`` models. Only compositional / nonlinear methods reach the optimum.
    """

    _kind = "compound"
    _fixed_depth = 3

    task = "binary"
    expected_winners: ClassVar[list[str]] = ["okapi", "tpot"]
    oracle_description = (
        "[1-(1-core)(1-rescue)]*safe using bit posteriors given censored reports"
    )

    def __init__(
        self,
        acc_core: float = 0.78,
        acc_rescue: float = 0.9,
        acc_safe: float = 0.9,
        rep: int = 3,
        **kw,
    ):
        detector_accuracy(acc_core, "acc_core")
        detector_accuracy(acc_rescue, "acc_rescue")
        detector_accuracy(acc_safe, "acc_safe")
        super().__init__(
            {
                "acc_core": acc_core,
                "acc_rescue": acc_rescue,
                "acc_safe": acc_safe,
                "rep": rep,
            },
            **kw,
        )
        self.acc_core, self.acc_rescue, self.acc_safe, self.rep = (
            acc_core,
            acc_rescue,
            acc_safe,
            rep,
        )

    @property
    def n_classes(self):
        return 2

    def model_ids(self):
        return (
            [f"core{i}" for i in range(self.rep)]
            + [f"rescue{i}" for i in range(self.rep)]
            + [f"safe{i}" for i in range(self.rep)]
        )

    def bayes_oracle(self, preds, latent):
        if self._active:
            return self._weighted_oracle(preds)
        p1 = preds[:, :, 1]
        r = self.rep
        core = _combine(p1[:, :r], self.acc_core)
        rescue = _combine(p1[:, r : 2 * r], self.acc_rescue)
        safe = _combine(p1[:, 2 * r :], self.acc_safe)
        return cal.to_binary_proba((1.0 - (1.0 - core) * (1.0 - rescue)) * safe)
