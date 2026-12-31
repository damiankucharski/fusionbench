"""Change which wrong class a provider favors while preserving its per-row loss."""

import hashlib
import json

import numpy as np
from scipy.special import logsumexp, softmax

from fusionbench.scenarios._panel import ThreeProviderPanel, centered_logits, finite
from fusionbench.scenarios.base import Scenario


def _destination_cdf(weights, shape, name):
    if weights is None:
        return np.broadcast_to(0.0, shape)
    weights = np.asarray(weights)
    if weights.shape != shape or weights.dtype.kind not in "biuf":
        raise ValueError(f"{name} must be a real array of shape {shape}")
    if not np.isfinite(weights).all() or np.any(weights < 0):
        raise ValueError(f"{name} must contain finite nonnegative preference weights")
    if np.any(weights.diagonal(axis1=-2, axis2=-1)):
        raise ValueError(f"{name} must have zero on its true-class diagonal")
    # Scaling first avoids overflowing when summing several large finite weights.
    peak = weights.max(axis=-1, keepdims=True)
    normalized = np.divide(weights, peak, out=np.zeros(shape), where=peak > 0)
    cdf = np.cumsum(normalized, axis=-1)
    total = cdf[..., -1:]
    return np.divide(cdf, total, out=np.zeros_like(cdf), where=total > 0)


class SharedConfusionPanel(ThreeProviderPanel):
    """Direct the largest wrong probability toward a sampled preferred class.

    shared_matrix[y, c] and provider_matrices[j, y, c] are destination weights.
    On each row and provider, strength is the probability of applying a swap.
    Given a swap, deviation_mix is the probability of using provider weights.
    A row of zero weights leaves the original prediction intact. Omitting
    provider_matrices reuses shared_matrix for all three providers.
    """

    oracle_description = (
        "Pointwise posterior integrating difficulty, swap destinations and "
        "possible original orderings of the continuous class scores."
    )

    def __init__(
        self,
        *,
        shared_error=0.65,
        shared_matrix=None,
        provider_matrices=None,
        strength=0.0,
        deviation_mix=0.0,
        name=None,
        **panel_parameters,
    ):
        self.shared_error = finite(shared_error, "shared_error", high=1)
        if self.shared_error == 1:
            raise ValueError("shared_error must be below 1 for a nonsingular panel")
        super().__init__(name=name, **panel_parameters)
        self.strength = finite(strength, "strength", high=1)
        self.deviation_mix = finite(deviation_mix, "deviation_mix", high=1)
        classes = self.n_classes
        self._shared_cdf = _destination_cdf(
            shared_matrix, (classes, classes), "shared_matrix"
        )
        if provider_matrices is None:
            self._provider_cdfs = np.broadcast_to(
                self._shared_cdf, (3, classes, classes)
            )
        else:
            self._provider_cdfs = _destination_cdf(
                provider_matrices, (3, classes, classes), "provider_matrices"
            )
        self.knobs.update(
            shared_error=self.shared_error,
            shared_matrix=None
            if shared_matrix is None
            else np.asarray(shared_matrix).tolist(),
            provider_matrices=None
            if provider_matrices is None
            else np.asarray(provider_matrices).tolist(),
            strength=self.strength,
            deviation_mix=self.deviation_mix,
        )
        if name is None:
            # Full matrices are recorded in metadata, and a short digest fits on disk.
            config = json.dumps(self.knobs, sort_keys=True).encode()
            self.name = (
                f"shared_confusion_panel_{hashlib.sha256(config).hexdigest()[:16]}"
            )

    def sample(self, n, rng):
        # Both panels reserve three streams per split. This keeps the shared
        # Gaussian draws paired with the voting panel for the same seed.
        latent_seed = rng.integers(2**63, size=3, dtype=np.uint64)[0]
        x, y, latent = self._draw_scores(n, latent_seed, self.shared_error)
        if self.strength == 0:
            return x, y, latent
        # Independent of the latent scores and difficulty draws.
        # Draw all gates, destinations and tie choices before selecting a subset.
        rng = np.random.default_rng([int(latent_seed), 0x534350])
        gate, private, destination, tie = rng.random((n, 3, 4)).transpose(2, 0, 1)
        prefer_private = private < self.deviation_mix
        for label in np.unique(y):
            for provider in range(3):
                active = (y == label) & (gate[:, provider] < self.strength)
                for use_private, cdf in (
                    (False, self._shared_cdf[label]),
                    (True, self._provider_cdfs[provider, label]),
                ):
                    if cdf[-1] == 0:
                        continue
                    rows = np.flatnonzero(
                        active & (prefer_private[:, provider] == use_private)
                    )
                    if not len(rows):
                        continue
                    dest = np.searchsorted(
                        cdf, destination[rows, provider], side="right"
                    )
                    wrong = x[rows, provider]
                    wrong[:, label] = -np.inf
                    maxima = wrong == wrong.max(axis=1, keepdims=True)
                    tie_rank = tie[rows, provider] * maxima.sum(axis=1)
                    src = (maxima.cumsum(axis=1) > tie_rank[:, None]).argmax(axis=1)
                    x[rows, provider, src], x[rows, provider, dest] = (
                        x[rows, provider, dest],
                        x[rows, provider, src],
                    )
        return x, y, latent

    def _transition(self, label):
        """For each provider, return P(no action) and P(redirect to each class)."""
        mix = self.deviation_mix
        shared = self._shared_cdf[label]
        private = self._provider_cdfs[:, label]
        # Empty rows encode no action even when the gate fires.
        stay = (1 - self.strength) + self.strength * (
            (1 - mix) * (1 - shared[-1]) + mix * (1 - private[:, -1])
        )
        redirect = self.strength * (
            (1 - mix) * np.diff(shared, prepend=0)
            + mix * np.diff(private, prepend=0, axis=-1)
        )
        return stay, redirect

    def _label_density(self, z, label):
        stay, redirect = self._transition(label)
        regimes = list(self._regimes(label))
        result = np.full(len(z), -np.inf)
        if not redirect.any():
            for prior, mean in regimes:
                logp = _log_density(
                    z[:, :, None, :] - mean[:, None, :], self.shared_error
                )
                result = np.logaddexp(result, prior + logp[:, 0, 0, 0])
            return result

        wrong = np.delete(np.arange(self.n_classes), label)
        dest = wrong[z[:, :, wrong].argmax(axis=2)]
        mass = redirect[np.arange(3), dest]
        # A forced redirection to any other destination rules this label out.
        possible = np.flatnonzero(((mass > 0) | (stay > 0)).all(axis=1))
        # One axis per provider's original maximum. Bound the number of
        # triples in each block, including for large custom class counts.
        block = max(1, 262144 // len(wrong) ** 3)
        for start in range(0, len(possible), block):
            idx = possible[start : start + block]
            originals = _originals(z[idx], wrong, dest[idx])
            # A redirect can start from any wrong class. No action contributes
            # only to the identity permutation. Both paths can emit the same row.
            weight = mass[idx, :, None] + stay[:, None] * (wrong == dest[idx, :, None])
            with np.errstate(divide="ignore"):
                lw = np.log(weight)
            for prior, mean in regimes:
                joint = _log_density(originals - mean[:, None, :], self.shared_error)
                joint += lw[:, 0, :, None, None]
                joint += lw[:, 1, None, :, None]
                joint += lw[:, 2, None, None, :]
                logp = logsumexp(joint, axis=(1, 2, 3))
                result[idx] = np.logaddexp(result[idx], prior + logp)
        return result

    def bayes_oracle(self, preds, latent):
        """Sum over preimages. The log-ratio Jacobian is permutation invariant."""
        z = centered_logits(preds, np.asarray(self.temperatures)[:, None])
        scores = np.column_stack(
            [self._label_density(z, label) for label in range(self.n_classes)]
        )
        if not np.all(np.isfinite(scores.max(axis=1))):
            raise ValueError("Reports have no finite likelihood under this panel")
        return softmax(scores, axis=1)


def _originals(z, wrong, dest):
    """Undo each possible source-to-destination swap, including the identity."""
    rows = np.arange(len(z))[:, None, None]
    models = np.arange(3)[None, :, None]
    choices = np.arange(len(wrong))[None, None, :]
    d = dest[:, :, None]
    candidates = np.repeat(z[:, :, None, :], len(wrong), axis=2)
    candidates[rows, models, choices, wrong] = z[rows, models, d]
    candidates[rows, models, choices, d] = z[rows, models, wrong]
    return candidates


def _log_density(residual, rho):
    """Equicorrelated log density up to a common constant, for all triples.

    The axes are (row, provider, original position, class). Compute pairwise
    differences before squaring to avoid cancellation near perfect correlation.
    The precision is (I + rho/(1-rho) * (3I - 11')) / (1 + 2 rho).
    """
    norms = (residual**2).sum(axis=-1)
    quadratic = (
        norms[:, 0, :, None, None]
        + norms[:, 1, None, :, None]
        + norms[:, 2, None, None, :]
    )
    if rho:

        def distance(i, j):
            delta = residual[:, i, :, None, :] - residual[:, j, None, :, :]
            return (delta**2).sum(axis=-1)

        quadratic += (rho / (1 - rho)) * (
            distance(0, 1)[:, :, :, None]
            + distance(0, 2)[:, :, None, :]
            + distance(1, 2)[:, None, :, :]
        )
    return quadratic * (-0.5 / (1 + 2 * rho))


class SimilarClasses38(Scenario):
    """Mix a shared 3 ↔ 8 preference with provider-private destinations.

    At deviation_mix=1 each provider j targets class j for both 3 and 8.
    At zero the models all target the other member of the pair. All three
    models report continuous probabilities, so their pre-swap logit density
    is available up to a common change of variables.
    """

    task = "multiclass"
    primary_metric = "brier"
    oracle_description = (
        "Pointwise posterior under the continuous three-model law, summing over "
        "difficulty, confusion destinations and possible original class orders."
    )

    def __init__(self, *, deviation_mix=0.0, name=None):
        shared = np.zeros((10, 10))
        shared[3, 8] = shared[8, 3] = 1
        private = None
        if deviation_mix:
            private = np.zeros((3, 10, 10))
            for j in range(3):
                private[j, [3, 8], j] = 1
        self.panel = SharedConfusionPanel(
            shared_matrix=shared,
            provider_matrices=private,
            deviation_mix=deviation_mix,
            strength=1.0,
        )
        default_name = (
            f"similar_classes_38_deviation_mix{deviation_mix}"
            if deviation_mix
            else "similar_classes_38"
        )
        super().__init__(name=name or default_name, **self.panel.knobs)

    @property
    def n_classes(self):
        return self.panel.n_classes

    def model_ids(self):
        return self.panel.model_ids()

    def sample(self, n, rng):
        return self.panel.sample(n, rng)

    def bayes_oracle(self, preds, latent):
        return self.panel.bayes_oracle(preds, latent)
