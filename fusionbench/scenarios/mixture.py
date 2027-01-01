"""Input-dependent routing between two experts.

The selector is evidence about the region. Conditional on either region, the
two expert targets are independent fair bits. Their reports therefore add
no information about the region. Each report is calibrated on its own target
by accounting for the two clipping events before forming the mixture.
"""

from __future__ import annotations

from typing import ClassVar

import numpy as np

from fusionbench.scenarios import calibrated as cal
from fusionbench.scenarios._validation import detector_accuracy
from fusionbench.scenarios.base import Scenario


class GatedExperts(Scenario):
    """Generate two regional specialists and an observed noisy selector.

    Jacobs et al. (1991) trained a gate to allocate inputs among experts.
    In this generator, the selector supplies evidence about the
    active region, giving a known input-dependent mixture for comparison.
    Jacobs et al., "Adaptive Mixtures of Local Experts" (1991),
    https://doi.org/10.1162/neco.1991.3.1.79.
    """

    task = "binary"
    expected_winners: ClassVar[list[str]] = ["okapi", "tpot"]
    oracle_description = (
        "(1-S)*E1 + S*E2 using selector and expert posteriors after censoring"
    )

    def __init__(
        self, acc_select: float = 0.92, acc_expert: float = 0.90, *, name=None
    ):
        detector_accuracy(acc_select, "acc_select")
        detector_accuracy(acc_expert, "acc_expert")
        super().__init__(acc_select=acc_select, acc_expert=acc_expert, name=name)
        self.acc_select, self.acc_expert = acc_select, acc_expert

    @property
    def n_classes(self):
        return 2

    def model_ids(self):
        return ["selector", "expert_a", "expert_b"]

    def sample(self, n, rng):
        z = rng.integers(0, 2, n)  # region
        y = rng.integers(0, 2, n)  # label (independent of region)
        r1 = rng.integers(0, 2, n)  # distractor target for inactive expert
        r2 = rng.integers(0, 2, n)

        selector = cal.to_binary_proba(cal.binary_calibrated(z, self.acc_select, rng))
        # Expert A informative when z==0, otherwise confidently about a distractor.
        ea_target = np.where(z == 0, y, r1)
        eb_target = np.where(z == 1, y, r2)
        expert_a = cal.to_binary_proba(
            cal.binary_calibrated(ea_target, self.acc_expert, rng)
        )
        expert_b = cal.to_binary_proba(
            cal.binary_calibrated(eb_target, self.acc_expert, rng)
        )
        preds = np.stack([selector, expert_a, expert_b], axis=1)
        return preds, y, {}

    def bayes_oracle(self, preds, latent):
        p1 = preds[:, :, 1]
        s = cal.sigmoid(cal.detector_log_ratio(p1[:, 0], self.acc_select))
        ea, eb = cal.sigmoid(cal.detector_log_ratio(p1[:, 1:], self.acc_expert)).T
        return cal.to_binary_proba((1.0 - s) * ea + s * eb)
