"""Check the vote panel against three-class joint densities and finite sums."""

from itertools import product

import numpy as np
import pytest
from scipy import stats
from scipy.special import softmax

from fusionbench import get_scenario

_ANCHOR = np.array([0.55, 0.30, 0.15])


def _reports(n):
    if n == 0:
        return [np.array([0.2, 0.3, 0.5])]
    return [
        np.array([i, j, n - i - j]) / n for i in range(n + 1) for j in range(n - i + 1)
    ]


def _joint(panel):
    """Evaluate every vote pair at a fixed anchor and any continuous report."""
    rows = np.array([[_ANCHOR, a, b] for a, b in product(*map(_reports, panel.votes))])
    # Subtract class 2 from the other two logits. The two noise differences
    # have variance 2 and covariance 1. The anchor Jacobian cancels.
    noise = stats.multivariate_normal(cov=[[2, 1], [1, 2]])
    z = panel.temperatures[0] * np.log(_ANCHOR)
    anchor_mass = np.zeros(3)
    joint = np.zeros((len(rows), 3))
    for label, hard in product(range(3), (False, True)):
        mean = np.zeros((3, 3))
        mean[:, label] = panel.separation * np.asarray(panel.strengths)
        if hard:
            mean *= panel.hard_scale
            for j in range(3):
                mean[j, (label + 1 + j % 2) % 3] += panel.confusion_bias
        residual = z - mean[0]
        prior = panel.hard_fraction if hard else 1 - panel.hard_fraction
        density = prior * noise.pdf(residual[:2] - residual[2])
        anchor_mass[label] += density
        mass = np.full(len(rows), density)
        for j, n in enumerate(panel.votes, start=1):
            p = softmax((residual + mean[j]) / panel.temperatures[j])
            counts = np.rint(n * rows[:, j]).astype(int)
            if panel.concentration is None:
                mass *= stats.multinomial.pmf(counts, n, p)
            else:
                alpha = 0.5 + panel.concentration * p
                if n:
                    mass *= stats.dirichlet_multinomial.pmf(counts, alpha, n)
                else:
                    mass *= stats.dirichlet.pdf(rows[:, j].T, alpha)
        joint[:, label] += mass
    return rows, joint / anchor_mass.sum(), anchor_mass / anchor_mass.sum()


@pytest.mark.parametrize(
    "votes, concentration, hard_fraction",
    [
        ((2, 3), 64, 0.35),
        ((2, 3), None, 1),
        ((0, 3), 5, 0),
        ((2, 0), 5, 1),
        ((0, 0), 5, 0.35),
    ],
)
def test_joint_vote_and_continuous_densities(votes, concentration, hard_fraction):
    panel = get_scenario(
        "multiclass_provider_panel",
        n_classes=3,
        votes=votes,
        concentration=concentration,
        hard_fraction=hard_fraction,
        separation=1.6,
        confusion_bias=1.1,
    )
    rows, joint, anchor = _joint(panel)
    actual = panel.bayes_oracle(rows, {})
    np.testing.assert_allclose(
        actual, joint / joint.sum(axis=1, keepdims=True), rtol=2e-11, atol=0
    )
    if all(votes):
        np.testing.assert_allclose(joint.sum(axis=0), anchor, rtol=1e-12)


def test_sparse_and_dense_votes_match_closed_form_posterior():
    panel = get_scenario(
        "multiclass_provider_panel",
        n_classes=10,
        votes=(10, 10),
        hard_fraction=0,
        strengths=(0, 1, 1),
        temperatures=(1, 1, 1),
        separation=np.log(2),
        concentration=11,
    )
    a = np.array([[10] + [0] * 9, [0, 2] * 5, [1] * 10])
    b = np.roll(a, 1, axis=0)
    anchor = np.full(a.shape, 0.1)
    rows = np.stack([anchor, a / 10, b / 10], axis=1)

    # A uniform anchor fixes every noise contrast at zero. Each voter has
    # Dirichlet parameters 2.5 for the candidate class and 1.5 elsewhere.
    # For c votes the rising factorial ratio (2.5)_c / (1.5)_c is (3+2c)/3.
    weights = (3 + 2 * a) * (3 + 2 * b)
    expected = weights / weights.sum(axis=1, keepdims=True)
    np.testing.assert_allclose(
        panel.bayes_oracle(rows, {}), expected, atol=1e-14, rtol=0
    )


@pytest.mark.parametrize(
    "strengths, gain", [((1, 0.9, 0.8), 0.00540812946138), ((1, 1, 1), 0.0)]
)
def test_one_vote_per_provider_recovers_anchor_and_brier_gain(strengths, gain):
    panel = get_scenario(
        "multiclass_provider_panel",
        n_classes=3,
        votes=(1, 1),
        concentration=None,
        separation=2.5,
        strengths=strengths,
    )
    rows, joint, anchor = _joint(panel)
    np.testing.assert_allclose(
        anchor, [0.8614468733023, 0.1211817468528, 0.0173713798449], atol=1e-13, rtol=0
    )
    weights = joint.sum(axis=1)
    posterior = panel.bayes_oracle(rows, {})
    np.testing.assert_allclose(weights @ posterior, anchor, atol=1e-13, rtol=0)
    # Equal strengths leave no information in the votes beyond the anchor.
    improvement = weights @ ((posterior - anchor) ** 2).sum(axis=1)
    assert improvement == pytest.approx(gain, abs=1e-13)
