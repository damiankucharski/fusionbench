import numpy as np
import pytest

from fusionbench.methods.stacking import StackingLogit, StackingLR


@pytest.mark.parametrize("stacker", (StackingLR, StackingLogit))
def test_missing_classes_preserve_canonical_columns_across_refits(stacker):
    x = np.random.default_rng(41).dirichlet([1, 1, 1], size=(18, 2))
    model = stacker().fit(x, np.tile([0, 2], 9), task="multiclass", n_classes=3)
    p = model.predict(x)
    assert p.shape == (18, 3)
    assert np.all(p[:, 1] <= 1e-11)
    np.testing.assert_allclose(p.sum(axis=1), 1)

    model.fit(x, np.full(18, 2), task="multiclass", n_classes=3)
    assert np.all(model.predict(x)[:, 2] >= 1 - 1e-11)
    model.fit(x, np.tile([0, 1, 2], 6), task="multiclass", n_classes=3)
    assert np.all(model.predict(x) > 0)
    with pytest.raises(ValueError, match="axes"):
        model.predict(x.reshape((18, 3, 2)))


def test_nondefault_logistic_penalty_is_preserved():
    import warnings

    x = np.random.default_rng(42).dirichlet([1, 1], size=(24, 2))
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        model = StackingLR(c_value=0.25).fit(
            x, np.tile([0, 1], 12), task="binary", n_classes=2
        )
    estimator = model.model.steps[-1][1]
    if hasattr(estimator, "alpha"):
        assert estimator.alpha == 4.0
    else:
        assert estimator.C == 0.25
