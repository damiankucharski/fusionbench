# Independent Committee

<div class="fb-meta-strip">
  <span class="fb-badge fb-badge--id">committee</span>
  <span class="fb-badge">Evidence & Calibration</span>
  <span class="fb-badge">10 base models · Binary (2 classes)</span>
  <span class="fb-badge fb-badge--oracle">Exact Bayes oracle</span>
</div>

<p class="fb-lead" markdown="1">Conditionally independent calibrated classifiers where summing log-odds outperforms averaging probabilities.</p>

Serves as the clean stationary baseline of the benchmark, isolating the gap between decision accuracy and probability calibration. Every base model is marginally calibrated and observes conditionally independent Gaussian evidence about a balanced binary label. At the two model boundary (`k = 2`) under balanced priors, simple probability averaging and the Bayes posterior share the exact same 0.5 decision boundary (0 decision disagreements across 1,024 test rows at seed 1729), yet their predicted probabilities already differ (Brier loss 0.2768 vs 0.2350) because averaging underestimates joint certainty. For `k >= 3`, averaging diverges in decisions as well: at default `k = 10` (seed 1729, 1,024 test rows), both methods classify 1,002 instances correctly and disagree on 4 decisions, while Brier loss widens to 0.2402 vs 0.0318.

## Generative Model & Bayes Oracle

Draw $Y \sim \operatorname{Bernoulli}(0.5)$ and set the Gaussian separation parameter $s = \Phi^{-1}(\text{accuracy})$, where $\Phi^{-1}$ is the inverse standard normal CDF. Each base model $m \in \{1,\dots,K\}$ observes an independent noisy reading $t_m$ and reports its exact marginal posterior using the logistic sigmoid $\sigma(z) = (1 + e^{-z})^{-1}$:

$$
t_m = (2Y - 1)\,s + \varepsilon_m, \quad \varepsilon_m \stackrel{\text{i.i.d.}}{\sim} \mathcal{N}(0, 1),
\qquad p_m = \sigma(2 s\, t_m).
$$

| Model columns | Role in the ensemble pool |
| --- | --- |
| `m0` … `m9` | Conditionally independent, calibrated binary classifiers of equal accuracy ($K = 10$ by default). |

**Bayes-optimal fusion rule**

Under balanced priors and conditional independence, Bayes' rule sums the individual log-odds $\operatorname{logit}(p_m) = \log\frac{p_m}{1 - p_m}$:

$$
q^\star(\mathbf{p}) = \sigma\!\left(\sum_{m=1}^{K} \operatorname{logit}(p_m)\right).
$$

## Diagnostic Profile

<figure class="fb-figure" markdown="1">
  <img src="../figures/committee.png" alt="Independent Committee diagnostic figure">
  <figcaption markdown="1">**Left:** On true positives, probability averaging compresses confidence away from 1.0 whereas log-odds summation commits sharply. **Middle:** Held-out Brier loss for the best single model selected on the fitting split, simple averaging, Top-N, Caruana selection, logistic stacking, gradient-boosted stacking, and the Bayes oracle. **Right:** Nested paired pools over `k` keep labels and shared provider columns fixed across every prefix size, isolating pool scaling relative to the Bayes oracle. Evaluated on 1,024 fit / 1,024 test instances (seed 1729).</figcaption>
</figure>

| Method | Models used | Test Brier ↓ | Excess over Oracle |
| --- | ---: | ---: | ---: |
| Best single (m1) | `1 / 10` | `0.3286` | `+0.2969` |
| Simple average | `10 / 10` | `0.2402` | `+0.2084` |
| Top-N (Brier) | `10 / 10` | `0.2402` | `+0.2084` |
| Caruana (Brier) | `10 / 10` | `0.2420` | `+0.2103` |
| Stacking LR | `10 / 10` | `0.0369` | `+0.0051` |
| Stacking GBDT | `10 / 10` | `0.0596` | `+0.0279` |
| Bayes oracle | `10 / 10` | `0.0318` | — |

## Controlled Interventions

Sweep `k` from 2 to 20 to compare decision accuracy against confidence quality: at `k = 2`, averaging matches Bayes in classification decisions (0 disagreements at seed 1729) while already losing Brier calibration (0.2768 vs 0.2350), and for `k >= 3` it diverges in both decisions and confidence.

```python
from fusionbench import evaluate_dataset, generate_dataset
from fusionbench.methods.averaging import SimpleAverage, TopN
from fusionbench.methods.stacking import StackingLR

baselines = [SimpleAverage(), TopN(metric="brier"), StackingLR(c_value=1.0)]

default_bank = generate_dataset("committee", n_per_split=1_024, seed=1729)
variant_bank = generate_dataset("committee", n_per_split=1_024, seed=1729, k=2)

for label, ds in [("Default", default_bank), ("Two models (k=2)", variant_bank)]:
    res = evaluate_dataset(ds, baselines)
    print(f"=== {label} ===")
    print(res[["method", "fit_brier", "test_brier"]].to_string(index=False))
```

| Parameter | Default | Role | Effect |
| --- | --- | --- | --- |
| `k` | `10` | **Primary** | Number of base models in the pool (positive integer). |
| `accuracy` | `0.75` | **Primary** | Target classification accuracy of each base detector on the binary condition it observes. |

??? note "API reference & reproducibility details"
    - **Scenario ID:** `committee`
    - **Default tensor shape:** `(n_per_split, 10, 2)` · primary metric `macro_f1`
    - **Column identifiers (`model_ids`):** `m0`, `m1`, `m2`, `m3`, `m4`, `m5`, `m6`, `m7`, …, `m9`
    - **Taxonomy tags:** group `evidence_calibration` · Capability probe, Reference control.
    - **Packaged offline reference:** `load_reference_dataset("committee")` (128 fit / 128 test rows, seed `1729`, archive `reference-v1` — see [Reference Provenance](../reference-provenance.md)).
    - **Implementation:** [fusionbench/scenarios/committee.py](https://github.com/damiankucharski/fusionbench/blob/main/fusionbench/scenarios/committee.py)

