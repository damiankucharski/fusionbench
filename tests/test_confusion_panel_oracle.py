"""Verify the continuous panel by enumerating the forward observation process."""

from itertools import permutations, product
from math import prod

import numpy as np
import pytest
from scipy.stats import multivariate_normal

from fusionbench import get_scenario


def _origins(observed, label, provider, params):
    """Try every original order and sum the paths that emit the given report."""
    shared = params["shared_matrix"]
    private = params["provider_matrices"][provider]
    strength, mix = params["strength"], params["deviation_mix"]
    wrong = np.delete(np.arange(len(observed)), label)
    for order in permutations(wrong):
        original = observed.copy()
        original[wrong] = observed[list(order)]
        unchanged = np.array_equal(original, observed)
        mass = (1 - strength) * unchanged
        source = wrong[original[wrong].argmax()]
        for weight, matrix in ((1 - mix, shared), (mix, private)):
            row = matrix[label]
            if not row.any():
                mass += strength * weight * unchanged
                continue
            for dest in np.flatnonzero(row):
                emitted = original.copy()
                emitted[source], emitted[dest] = original[dest], original[source]
                if np.array_equal(emitted, observed):
                    mass += strength * weight * row[dest] / row.sum()
        if mass:
            yield original, mass


def _posterior(row, params):
    c = row.shape[1]
    # Contrast against the last class, which itself can move in a swap.
    contrasts = np.eye(c)[:-1] - np.eye(c)[-1]
    rho = params["shared_error"]
    noise = multivariate_normal(
        cov=np.kron((1 - rho) * np.eye(3) + rho, contrasts @ contrasts.T)
    )
    likelihood = np.zeros(c)
    for label in range(c):
        candidates = [_origins(p, label, j, params) for j, p in enumerate(row)]
        paths = list(product(*candidates))
        if not paths:
            continue
        weights = [prod(w for _, w in path) for path in paths]
        original = np.array([[p for p, _ in path] for path in paths])
        logits = np.log(original) * np.asarray(params["temperatures"])[:, None]
        # The log-ratio Jacobian is invariant under every permutation here.
        frac = params["hard_fraction"]
        for hard, prior in ((False, 1 - frac), (True, frac)):
            mean = np.zeros_like(row)
            mean[:, label] = params["separation"] * np.asarray(params["strengths"])
            if hard:
                mean *= params["hard_scale"]
                for j in range(3):
                    mean[j, (label + 1 + j % (c - 1)) % c] += params["confusion_bias"]
            residual = ((logits - mean) @ contrasts.T).reshape(len(paths), -1)
            likelihood[label] += prior * np.dot(
                weights, np.atleast_1d(noise.pdf(residual))
            )
    return likelihood / likelihood.sum()


@pytest.mark.parametrize(
    "strength, mix, hard_fraction",
    [(0, 0.4, 1), (0.65, 0.4, 0.35), (1, 0, 0), (1, 1, 1)],
)
def test_panel_matches_forward_path_densities(strength, mix, hard_fraction):
    shared = np.array([[0, 2, 1, 3], [0, 0, 0, 0], [1, 0, 0, 0], [0, 2, 1, 0]])
    private = np.array([shared.T, np.zeros_like(shared), np.rot90(shared, 2)])
    params = {
        "n_classes": 4,
        "shared_matrix": shared,
        "provider_matrices": private,
        "strength": strength,
        "deviation_mix": mix,
        "hard_fraction": hard_fraction,
        "separation": 1.3,
        "strengths": (0.6, 1.1, 0.9),
        "temperatures": (0.8, 1.2, 1.5),
        "shared_error": 0.46,
        "hard_scale": 0.7,
        "confusion_bias": 1.2,
    }
    panel = get_scenario("shared_confusion_panel", **params)
    data = panel.build(6, seed=643)
    expected = np.stack([_posterior(row, params) for row in data.test_preds])
    np.testing.assert_allclose(data.test_oracle, expected, rtol=2e-11, atol=0)
    np.testing.assert_allclose(
        panel.bayes_oracle(data.test_preds, {}), expected, rtol=2e-11, atol=0
    )


def test_independent_noise_can_reveal_a_label_through_swaps_alone():
    panel = get_scenario(
        "shared_confusion_panel",
        n_classes=3,
        strength=1,
        separation=0,
        shared_error=0,
        shared_matrix=[[0, 1, 0], [0, 0, 0], [0, 0, 0]],
    )
    # Given label 0 each provider must report p1 > p2. Both original orders
    # are equally likely, hence 2**3 times the density under either other label.
    rows = np.tile([0.3, 0.5, 0.2], (2, 3, 1))
    rows[1, 0] = [0.3, 0.2, 0.5]
    expected = [[0.8, 0.1, 0.1], [0, 0.5, 0.5]]
    np.testing.assert_allclose(
        panel.bayes_oracle(rows, {}), expected, atol=0, rtol=1e-13
    )
