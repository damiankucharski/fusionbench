"""Paired probability and count reports with a tractable private-noise law."""

from numbers import Integral

import numpy as np
from scipy.special import betaln, gammaln, log_softmax, softmax

from fusionbench.scenarios._panel import ThreeProviderPanel, centered_logits, finite
from fusionbench.scenarios.calibrated import log_report_probabilities


def _counts(p, votes):
    """Recover the multinomial counts, including from stored float32 reports."""
    scaled = np.asarray(p, dtype=float) * votes
    counts = np.rint(scaled)
    # Reject off-grid values instead of silently assigning them to a nearby bin.
    if (
        not np.all((counts >= 0) & (counts <= votes))
        or not np.all(counts.sum(axis=-1) == votes)
        or not np.allclose(counts, scaled, atol=1e-12, rtol=1e-7)
    ):
        raise ValueError(f"Expected frequencies of {votes} votes")
    return counts


class MulticlassProviderPanel(ThreeProviderPanel):
    """Compare exact probabilities with finite votes on paired examples.

    Provider 0 reveals a continuous anchor. All three logits share its
    Gaussian noise. Conditional on the logits, each other provider draws
    a private probability vector from Dirichlet(1/2 + concentration * p).
    A zero vote count returns that vector directly. Positive votes report sample
    frequencies. With concentration=None both voters sample directly from
    the shared-noise softmax and both vote counts must be positive.
    """

    oracle_description = (
        "Pointwise posterior integrating private probabilities with Dirichlet "
        "or count likelihoods and averaging over hidden difficulty."
    )

    def __init__(self, *, votes=(31, 7), concentration=64.0, **params):
        # A count must be recoverable from a frequency stored in float32.
        if np.shape(votes) != (2,) or any(
            isinstance(v, (bool, np.bool_))
            or not isinstance(v, Integral)
            or not 0 <= v <= 2**23
            for v in votes
        ):
            raise ValueError("votes must be two integer counts between 0 and 2**23")
        self.votes = tuple(map(int, votes))
        if concentration is None:
            if min(self.votes) == 0:
                raise ValueError("concentration=None requires two positive vote counts")
        else:
            concentration = finite(concentration, "concentration")
            # Continuous log densities lose precision if Gamma terms dwarf
            # class differences. Count likelihoods use stable beta ratios.
            if not all(self.votes) and concentration > 1e5:
                raise ValueError("Continuous channels require concentration <= 100000")
        self.concentration = concentration
        super().__init__(**params)
        self.knobs.update(votes=self.votes, concentration=concentration)
        if params.get("name") is None:
            self.name = self.default_name(**self.knobs)

    def sample(self, n, rng):
        seed, *streams = rng.integers(2**63, size=3, dtype=np.uint64)
        x, y, meta = self._draw_scores(n, seed, rho=1.0)
        # Separate streams for private probabilities, votes and difficulty
        # groups keep the other reports paired when one setting changes.
        for j, (votes, stream) in enumerate(zip(self.votes, streams, strict=True), 1):
            for hard in (0, 1):
                rows = meta["hard"] == hard
                if not rows.any():
                    continue
                p = x[rows, j]
                if self.concentration is not None:
                    private = np.random.default_rng([int(stream), hard, 0])
                    gamma = private.standard_gamma(0.5 + self.concentration * p)
                    p = gamma / gamma.sum(axis=1, keepdims=True)
                if votes:
                    voter = np.random.default_rng([int(stream), hard, 1])
                    p = voter.multinomial(votes, p) / votes
                x[rows, j] = p
        return x, y, meta

    def _log_likelihood(self, logits, report, votes):
        """Omit terms constant across candidate classes and difficulties."""
        if self.concentration is None:
            return (report * log_softmax(logits, axis=1)).sum(axis=1)
        alpha = 0.5 + self.concentration * softmax(logits, axis=1)
        # The total Dirichlet concentration is constant. A count report
        # integrates the private vector out by Dirichlet-multinomial conjugacy.
        if votes:
            # For n>0, -log B(alpha,n) differs from the log rising
            # factorial only by a count-dependent constant. A zero count
            # contributes zero even in the limit of very large concentration.
            # Masked betaln(..., where=...) can abort with SciPy 1.17.1
            # and NumPy 2.4.6. Evaluate only the positive counts explicitly.
            positive = report > 0
            terms = np.zeros_like(alpha)
            terms[positive] = betaln(alpha[positive], report[positive])
            return -terms.sum(axis=1)
        return ((alpha - 1) * report - gammaln(alpha)).sum(axis=1)

    def bayes_oracle(self, preds, latent):
        z0 = centered_logits(preds[:, 0], self.temperatures[0])
        reports = [
            _counts(preds[:, j], v) if v else log_report_probabilities(preds[:, j])
            for j, v in enumerate(self.votes, 1)
        ]
        scores = np.full((len(preds), self.n_classes), -np.inf)
        for label in range(self.n_classes):
            for log_prior, mean in self._regimes(label):
                # Conditional on this hypothesis the first report determines
                # all Gaussian contrasts. Its log-ratio Jacobian cancels.
                noise = z0 - mean[0]
                joint = log_prior - 0.5 * (noise**2).sum(axis=1)
                for j, votes in enumerate(self.votes, 1):
                    logits = (noise + mean[j]) / self.temperatures[j]
                    joint += self._log_likelihood(logits, reports[j - 1], votes)
                scores[:, label] = np.logaddexp(scores[:, label], joint)
        if not np.isfinite(scores).all():
            raise ValueError(
                "Nonfinite vote likelihood. Check temperatures and concentration."
            )
        return softmax(scores, axis=1)
