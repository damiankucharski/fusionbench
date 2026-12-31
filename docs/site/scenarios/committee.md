# Independent Committee

<div class="fb-meta-strip">
  <span class="fb-badge fb-badge--id">committee</span>
  <span class="fb-badge">Evidence & Calibration</span>
  <span class="fb-badge">10 base models · Binary (2 classes)</span>
  <span class="fb-badge fb-badge--oracle">Exact Bayes oracle</span>
</div>

<p class="fb-lead" markdown="1">Independent binary classifiers can agree on the label and disagree on its probability.</p>

Two equally accurate models can make the same joint decisions under averaging and Bayes fusion while assigning very different probabilities. On 1,024 test rows at seed 1729, the two rules agree on every decision with `k=2`. Their Brier losses are 0.2768 and 0.2350, respectively. With the default ten models each rule gets 1,002 labels right, yet they disagree on four rows. The Brier losses are 0.2402 and 0.0318.

## Generative Model & Bayes Oracle

Draw a balanced binary label $Y$. Each detector observes an independent Gaussian measurement given the label. With $s=\Phi^{-1}(\text{accuracy})$, $\epsilon=10^{-6}$ and $\sigma$ the logistic sigmoid, it reports

$$
t_m=(2Y-1)s+\varepsilon_m,\qquad \varepsilon_m\sim\mathcal N(0,1),\qquad
p_m=\operatorname{clip}\big(\sigma(2st_m),\epsilon,1-\epsilon\big).
$$

| Model columns | Role in the ensemble pool |
| --- | --- |
| `m0` … `m9` | Conditionally independent binary classifiers of equal accuracy ($K = 10$ by default). |

**Bayes-optimal fusion rule**

Each report contributes a log likelihood ratio $\ell_s(p)$. Between the clipping limits this equals $\operatorname{logit}(p)$. A report at a limit represents all measurements beyond the corresponding threshold. For $s>0$, set $a=\operatorname{logit}(1-\epsilon)/(2s)$. The upper endpoint contributes

$$
\ell_s(1-\epsilon)=\log\frac{\Phi(s-a)}{\Phi(-s-a)},\qquad
\ell_s(\epsilon)=-\ell_s(1-\epsilon).
$$

Here $\Phi$ is the standard normal CDF. A chance detector ($s=0$) reports 0.5 and contributes zero evidence. For other settings the generator bounds the argument of $\Phi^{-1}$ to $[0.500001,1-10^{-9}]$. Conditional independence gives

$$
q^\star(\mathbf p)=\sigma\!\left(\sum_{m=1}^K \ell_s(p_m)\right).
$$

## Diagnostic Profile

<figure class="fb-figure" markdown="1">
  <img src="../figures/committee.png" alt="Independent Committee diagnostic figure">
  <figcaption markdown="1">**Left:** Among rows with label 1, the oracle assigns probabilities close to 1 more often than simple averaging does. **Middle:** Held-out Brier loss for the best single model selected on the fitting split, simple averaging, Top-N, Caruana selection, logistic stacking, gradient-boosted stacking, and the Bayes oracle. **Right:** Nested paired pools over `k` keep labels and shared provider columns fixed across every prefix size, isolating pool scaling relative to the Bayes oracle. Evaluated on 1,024 fit / 1,024 test instances (seed 1729).</figcaption>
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

Start with two models and compare their mean with the oracle at a threshold of 0.5. Then add models and measure how often the decisions differ. Compare Brier losses even when both rules reach the same accuracy.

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
    - **Packaged offline reference:** `load_reference_dataset("committee")` (128 fit / 128 test rows, seed `1729`, archive `reference-v8` — see [Reference Provenance](../reference-provenance.md)).
    - **Implementation:** [fusionbench/scenarios/committee.py](https://github.com/damiankucharski/fusionbench/blob/main/fusionbench/scenarios/committee.py)

