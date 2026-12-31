"""Check singular and regular block covariance without generator side information."""

import numpy as np
import pytest
from scipy.special import expit, ndtri
from scipy.stats import multivariate_normal

from fusionbench import get_scenario


@pytest.mark.parametrize("rho", [0.0, 0.85, np.nextafter(1.0, 0.0), 1.0])
@pytest.mark.parametrize("block,diverse", [(8, 2), (3, 0), (0, 3)])
def test_block_mean_is_sufficient(rho, block, diverse):
    m = get_scenario("correlated", n_block=block, n_diverse=diverse, corr=rho)
    data = m.build(128, 1729)
    x = data.test_preds
    # Compare joint densities in coordinates with independent Gaussian noise:
    # independent providers plus a single (possibly repeated) block mean.

    s = ndtri(0.75)
    t = (np.log(x[..., 1]) - np.log(x[..., 0])) / (2 * s)
    z = t[:, block:]
    variance = np.ones(diverse)
    if block:
        z = np.column_stack((z, t[:, :block].mean(axis=1)))
        variance = np.append(variance, rho + (1 - rho) / block)
    noise = multivariate_normal(cov=np.diag(variance))
    expected = expit(noise.logpdf(z - s) - noise.logpdf(z + s))
    np.testing.assert_allclose(data.test_oracle[:, 1], expected, atol=1e-14)
    np.testing.assert_array_equal(
        m.bayes_oracle(x, {"s": np.nan, "t": None}), data.test_oracle
    )


def test_chance_preserves_both_labels_and_identical_reports():
    data = get_scenario("correlated", accuracy=0.5, corr=1).build(128, 1729)
    assert set(data.fit_y) == {0, 1}
    assert (data.fit_preds == 0.5).all()
    assert (data.fit_oracle == 0.5).all()
