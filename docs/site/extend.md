# Adding a Scenario

Every FusionBench scenario defines a controlled joint distribution over predicted class probabilities and target labels. When designing a new scenario, begin by stating **(1)** the exact fusion phenomenon you want to isolate and **(2)** which nuisance quantities (such as marginal accuracy or class balance) remain invariant as you turn the intervention knob.

## Minimal Custom Scenario

The example below introduces two noisy binary sensors whose within-class noise correlation `shared` varies smoothly from `0` (independent) to `1` (identical disturbances) while keeping the marginal noise variance of each sensor fixed at `1.0`:

```python
import numpy as np
from fusionbench import Scenario, generate_dataset, register_scenario

class PairedSensors(Scenario):
    task = "binary"
    n_classes = 2
    primary_metric = "brier"

    def __init__(self, shared: float = 0.5):
        if not 0.0 <= shared <= 1.0:
            raise ValueError("shared must lie in [0, 1]")
        super().__init__(shared=shared)
        self.shared = float(shared)

    def model_ids(self) -> list[str]:
        return ["strong_sensor", "weak_sensor"]

    def sample(self, n: int, rng: np.random.Generator):
        y = rng.integers(0, 2, size=n)
        common = rng.standard_normal((n, 1))
        private = rng.standard_normal((n, 2))
        noise = np.sqrt(self.shared) * common + np.sqrt(1.0 - self.shared) * private
        logits = (2 * y[:, None] - 1) * np.array([1.1, 0.7]) + noise
        p = 1.0 / (1.0 + np.exp(-logits))
        return np.stack((1.0 - p, p), axis=2), y, {}

register_scenario("paired_sensors", PairedSensors)
bank = generate_dataset("paired_sensors", n_per_split=512, seed=37, shared=0.8)
assert bank.fit_preds.shape == (512, 2, 2)
```

### Key Implementation Contracts

- **Deterministic randomness:** Draw *all* random quantities exclusively from the `rng` passed into `sample(n, rng)` (or `sample_split(n, rng, split)` for distribution shift scenarios where fit and test follow different laws).
- **Optional Bayes oracle:** Override `bayes_oracle(preds, latent)` whenever the conditional posterior $\Pr(Y \mid \mathbf{p}_1, \dots, \mathbf{p}_M)$ has an exact closed form or tractable enumeration. Clearly document what information it conditions on, and ensure it never reads latent variables unavailable to a fusion method unless explicitly marked as a privileged diagnostic.
- **Process-local registration:** Calling `register_scenario` makes the generator immediately available to `generate_dataset` and `evaluate_dataset` in the current Python session without altering the fixed 30-scenario standard suite.

## Verifying a New Generator

Before running method comparisons on a new scenario, run four sanity checks:

1. **Exact determinism:** Regenerate with identical arguments and seed; verify exact equality of `fit_preds`, `test_preds`, `fit_y`, `test_y`, and `model_ids`.
2. **Endpoint controls:** Verify boundary parameter values with known behaviour (for example, at `shared=0.0`, residual correlation within each class is zero; at `shared=1.0`, both sensors share identical disturbances while retaining distinct signal strengths).
3. **Invariance check:** Confirm across fresh seeds that quantities meant to stay fixed (such as marginal accuracy of each model or class prevalence) do not drift when sweeping the intervention knob.
4. **Baseline sanity:** Run `SimpleAverage`, `TopN(metric="brier")`, and `StackingLR` on paired draws to verify that the intended mechanism produces a measurable, theoretically consistent separation.
