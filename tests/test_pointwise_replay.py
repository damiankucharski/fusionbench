"""Built-in posteriors can be replayed without realized hidden state."""

import numpy as np
import pytest

from fusionbench import get_scenario
from fusionbench.profiles import list_profiles
from fusionbench.scenarios.registry import BUILTIN_IDS, STANDARD_SCENARIOS


@pytest.mark.parametrize("name", BUILTIN_IDS)
def test_reference_needs_only_one_row_and_design_constants(name):
    size = 37
    profiles = list_profiles(name) if name in STANDARD_SCENARIOS else {"default": {}}
    for settings in profiles.values():
        scenario = get_scenario(name, **settings)
        bank = scenario.build(size, seed=6151)
        for split in ("fit", "test"):
            x = getattr(bank, split + "_preds")
            expected = getattr(bank, split + "_oracle")
            assert expected is not None
            x.flags.writeable = False
            for i in [size - 1, 0]:
                replay = scenario.bayes_oracle(
                    x[i : i + 1], {"split": split, "bank_size": size}
                )
                np.testing.assert_allclose(
                    replay, expected[i : i + 1], atol=1e-12, rtol=0
                )
