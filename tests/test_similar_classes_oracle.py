"""Verify the 3/8 posterior with Gaussian densities of additive log ratios."""

from itertools import product

import numpy as np
import pytest
from scipy.special import logsumexp, softmax
from scipy.stats import multivariate_normal

from fusionbench import get_scenario

# Use class 8 as denominator so a swap can change the reference coordinate.
_CONTRASTS = np.delete(np.eye(10), 8, axis=0) - np.eye(10)[8]
_NOISE = multivariate_normal(
    cov=np.kron(0.35 * np.eye(3) + 0.65, _CONTRASTS @ _CONTRASTS.T)
)


def _preimages(row, label, mix):
    """Return possible original probability vectors and their destination weight."""
    if label not in (3, 8):
        return row[None], 1.0
    wrong = np.delete(np.arange(10), label)
    alternatives = []
    weight = 1.0
    for j, p in enumerate(row):
        destination = wrong[p[wrong].argmax()]
        if destination == (8 if label == 3 else 3):
            weight *= 1 - mix
        elif destination == j:
            weight *= mix
        else:
            return None, 0.0
        # Any wrong class could have been the maximum, including its destination.
        original = np.tile(p, (len(wrong), 1))
        original[:, destination] = p[wrong]
        original[np.arange(len(wrong)), wrong] = p[destination]
        alternatives.append(original)
    return np.array(list(product(*alternatives))), weight


def _density_reference(row, mix):
    scores = np.full(10, -np.inf)
    for label in range(10):
        originals, weight = _preimages(row, label, mix)
        if weight == 0:
            continue
        logits = np.log(originals) * np.array([1.5, 1.0, 0.75])[:, None]
        observations = (logits @ _CONTRASTS.T).reshape(len(originals), -1)
        # A single difficulty draw governs all providers. The log-ratio
        # Jacobian is invariant under the swaps, so it cancels across labels.
        boost = np.outer([1.0, 0.9, 0.8], _CONTRASTS[:, label]).ravel()
        easy = _NOISE.logpdf(observations - 6.0 * boost)
        hard = _NOISE.logpdf(observations - 6.0 * 0.55 * boost)
        scores[label] = np.log(weight) + logsumexp(
            np.logaddexp(np.log(0.85) + easy, np.log(0.15) + hard)
        )
    return softmax(scores)


@pytest.mark.parametrize("mix", [0.0, 0.37, 1.0])
def test_posterior_matches_joint_density_over_inverse_swaps(mix):
    scenario = get_scenario("similar_classes_38", deviation_mix=mix)
    x, y, latent = scenario.sample(256, np.random.default_rng(2))
    hard = latent["hard"]
    # Include ambiguous cases and an unaffected label in each difficulty group.
    rows = [
        np.flatnonzero((y == label) & (hard == difficulty))[0]
        for label in (3, 8, 2)
        for difficulty in (True, False)
    ]
    preds = x[rows]
    original = preds.copy()
    expected = np.stack([_density_reference(row, mix) for row in preds])
    actual = scenario.bayes_oracle(preds, {})
    np.testing.assert_array_equal(preds, original)
    np.testing.assert_array_equal(actual == 0, expected == 0)
    np.testing.assert_allclose(actual, expected, rtol=2e-11, atol=0)
    np.testing.assert_array_equal(
        actual, scenario.bayes_oracle(preds, {"hard": ~hard[rows]})
    )


def test_default_provides_three_continuous_predictions_and_a_posterior():
    scenario = get_scenario("similar_classes_38")
    assert tuple(scenario.knobs["votes"]) == (0, 0)
    data = scenario.build(n_per_split=128, seed=97)
    for split in ("fit", "test"):
        preds = getattr(data, f"{split}_preds")
        posterior = getattr(data, f"{split}_oracle")
        assert preds.shape == (128, 3, 10)
        assert (preds > 0).all()
        assert posterior.shape == (128, 10)
        assert (posterior >= 0).all()
        np.testing.assert_allclose(posterior.sum(axis=1), 1, atol=1e-14, rtol=0)
        assert (posterior[np.arange(128), getattr(data, f"{split}_y")] > 0).all()
