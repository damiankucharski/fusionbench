"""Independent checks of the one-row reference for grouped binary tasks."""

import numpy as np
import pytest
from scipy.integrate import quad_vec
from scipy.special import expit
from scipy.stats import multivariate_normal, norm

from fusionbench import get_scenario

IDS = ("grouped_rare_event", "shared_error_bloc", "rare_scene_specialist")


def integrate_joint_density(scenario, logits):
    """Directly integrate the generator likelihood against the signal prior.

    Unlike the implementation, this never conditions a joint Gaussian or
    uses Gauss-Hermite nodes. Work in the original provider order.
    """
    k = scenario.knobs
    prior = norm(-k["event_offset"], np.sqrt(1.45))
    scale = np.exp(k["heterogeneity"] * np.linspace(-1, 1, 8))
    scale *= np.sqrt(1.4725 / (scale @ scale / 8))
    corr = np.eye(8)
    m = k["bloc_size"]
    corr[:m, :m] = k["common_error_share"]
    np.fill_diagonal(corr, 1)
    covariance = scale[:, None] * corr * scale
    noise = multivariate_normal(cov=covariance)

    def masses(strength):
        if strength == 1:
            # The exact report fixes S. Its density includes dS/dL_3.
            signal = logits[3] / 1.8
            other = np.arange(8) != 3
            residual = logits[other] - scenario.provider_signal_slope * signal
            density = multivariate_normal.pdf(residual, cov=covariance[other][:, other])
            return prior.pdf(signal) * density / 1.8 * np.array([1.0, expit(logits[3])])

        def integrand(signal):
            ordinary = logits.copy()
            ordinary[3] = (ordinary[3] - strength * 1.8 * signal) / (1 - strength)
            density = noise.pdf(ordinary - scenario.provider_signal_slope * signal)
            return (
                prior.pdf(signal)
                * density
                / (1 - strength)
                * np.array([1.0, expit(1.8 * signal)])
            )

        return quad_vec(integrand, -np.inf, np.inf, epsabs=1e-22, epsrel=1e-12)[0]

    rate = k["specialist_rate"]
    total, positive = (1 - rate) * masses(0) + rate * masses(k["specialist_strength"])
    return positive / total


@pytest.mark.parametrize("scenario_id", IDS)
@pytest.mark.parametrize(
    "settings", [{}, {"provider_signal_slope": 1.8, "event_offset": 0.3}]
)
def test_posterior_matches_direct_integration(scenario_id, settings):
    scenario = get_scenario(scenario_id, **settings)
    logits = np.linspace(-2.2, -0.5, 8)
    p = expit(logits)
    reports = np.stack((1 - p, p), axis=-1)[None]
    actual = scenario.bayes_oracle(reports, {})
    expected = integrate_joint_density(scenario, logits)
    np.testing.assert_allclose(actual[0], [1 - expected, expected], rtol=0, atol=1e-11)


@pytest.mark.parametrize("scenario_id", IDS)
def test_pointwise_reference_ignores_scene_and_latent_information(scenario_id):
    original = get_scenario(scenario_id)
    x, _, latent = original.sample(21, np.random.default_rng(42))
    q = original.bayes_oracle(x, latent)
    assert np.max(np.abs(q[:, 1] - latent["posterior"])) > 1e-3
    ordered = get_scenario(
        scenario_id, provider_order_seed=43, scene_size=1, scene_error_share=0
    )
    permuted = x[:, ordered.provider_order]
    singles = np.vstack([ordered.bayes_oracle(row[None], {}) for row in permuted])
    np.testing.assert_allclose(q, singles, atol=1e-13)
    assert np.all((q >= 0) & (q <= 1))
    np.testing.assert_allclose(q.sum(axis=1), 1)


@pytest.mark.parametrize("size", [2, 4, 8])
def test_unequal_scales_and_perfect_correlation_determine_signal(size):
    sc = get_scenario(
        "grouped_rare_event",
        common_error_share=1,
        bloc_size=size,
        provider_order_seed=7,
    )
    x, _, latent = sc.sample(64, np.random.default_rng(8))
    np.testing.assert_allclose(
        sc.bayes_oracle(x, {})[:, 1], latent["posterior"], atol=1e-12
    )


@pytest.mark.parametrize("strength", [0.5, 1.0])
def test_identical_bloc_reports_reveal_specialist_activity(strength):
    sc = get_scenario(
        "shared_error_bloc", common_error_share=1, specialist_strength=strength
    )
    x, _, latent = sc.sample(256, np.random.default_rng(17))
    active = latent["specialist_region"]
    assert active.any() and not active.all()
    q = sc.bayes_oracle(x, {})[:, 1]
    np.testing.assert_allclose(q[active], latent["posterior"][active], atol=1e-12)
    # The six identical bloc members provide only one independent observation.
    slope = 1.3
    variance = 1 / (1 / 1.45 + 3 * slope**2 / 1.4725)
    logits = np.log(x[:, [0, 6, 7], 1] / x[:, [0, 6, 7], 0])
    mean = variance * (-2 / 1.45 + slope * logits.sum(1) / 1.4725)
    expected = quad_vec(
        lambda z: norm.pdf(z) * expit(1.8 * (mean + z * np.sqrt(variance))),
        -np.inf,
        np.inf,
    )[0]
    np.testing.assert_allclose(q[~active], expected[~active], atol=1e-11)


def test_always_active_exact_specialist_outside_duplicate_bloc():
    sc = get_scenario(
        "rare_scene_specialist", common_error_share=1, bloc_size=3, specialist_rate=1
    )
    x, _, _ = sc.sample(32, np.random.default_rng(10))
    np.testing.assert_allclose(sc.bayes_oracle(x, {})[:, 1], x[:, 3, 1], atol=1e-14)


def test_no_fabricated_reference_for_saturation_or_ill_conditioning():
    saturated = get_scenario("grouped_rare_event", provider_signal_slope=1e8)
    assert saturated.build(32, seed=3).test_oracle is None
    unstable = get_scenario("shared_error_bloc", common_error_share=1 - 1e-15)
    assert unstable.build(32, seed=3).test_oracle is None
