# Polarity Fault

<div class="fb-meta-strip">
  <span class="fb-badge fb-badge--id">polarity_fault</span>
  <span class="fb-badge">Error Dependence</span>
  <span class="fb-badge">7 base models · Binary (2 classes)</span>
  <span class="fb-badge fb-badge--oracle">Exact Bayes oracle</span>
</div>

<p class="fb-lead" markdown="1">One accurate sensor that intermittently reverses sign alongside six correlated stable models.</p>

Tests robustness to sensor faults that reverse the sign of evidence and therefore cannot be handled by linear logit combination. The unstable model is the single strongest classifier (95% accuracy when intact), but flips polarity at rate `fault_rate`. Under a linear logit rule, an extreme flipped score overwhelms the entire stable committee; the Bayes posterior instead *saturates* (bounds) the log-odds contribution of the faulty sensor.

## Generative Model & Bayes Oracle

Draw $Y \sim \operatorname{Bernoulli}(0.5)$ and seven Gaussian readings $t_m = (2Y - 1)\,s_m + \varepsilon_m$, where $s_m = \Phi^{-1}(a_m)$ corresponds to nominal accuracies $(0.95,\, 0.85,\, 0.82,\, 0.79,\, 0.77,\, 0.73,\, 0.68)$. The six stable models ($m = 1, \dots, 6$) share pairwise noise correlation $\rho = \text{correlation}$, forming correlation matrix $\Sigma_{\text{stable}}$ with strength vector $\mathbf{s}_{\text{stable}} = (s_1, \dots, s_6)^\top$. Model $0$ is independent of the block, but with probability $\delta = \text{fault\_rate}$ its reading is negated ($t_0 \leftarrow -t_0$). Each model reports $p_m = \sigma(2 s_m t_m)$.

| Model columns | Role in the ensemble pool |
| --- | --- |
| `unstable` | Strong detector ($95\%$ intact accuracy) subject to random polarity flips at rate $\delta = 0.10$. |
| `stable_1` … `stable_6` | Six reliable detectors of decreasing accuracy ($85\%$ down to $68\%$) sharing noise correlation $\rho = 0.65$. |

**Bayes-optimal fusion rule**

The stable block contributes its inverse-covariance Gaussian log-odds, while the sign-flip mixture bounds the log-likelihood ratio of the unstable sensor to $\pm \log\!\left(\frac{1-\delta}{\delta}\right)$ (equal to $\pm 2.20$ at $\delta = 0.10$):

$$
q^\star(\mathbf{p}) = \sigma\!\left(
  \log\frac{(1-\delta)p_0 + \delta(1-p_0)}{(1-\delta)(1-p_0) + \delta p_0}
  + \sum_{m=1}^{6} w_m \operatorname{logit}(p_m)
\right),
$$

where $w_m = (\Sigma_{\text{stable}}^{-1}\mathbf{s}_{\text{stable}})_m / s_m$.

## Diagnostic Profile

<figure class="fb-figure" markdown="1">
  <img src="../figures/polarity_fault.png" alt="Polarity Fault diagnostic figure">
  <figcaption markdown="1">**Left:** Because extreme scores can be sign-reversed faults, the Bayes log-odds saturate at ±2.20 instead of diverging linearly. **Middle:** Held-out Brier loss for the best single model selected on the fitting split, simple averaging, Top-N, Caruana selection, logistic stacking, gradient-boosted stacking, and the Bayes oracle. **Right:** Sweeping `fault_rate` shows how each reference baseline tracks or diverges from the Bayes oracle. Evaluated on 1,024 fit / 1,024 test instances (seed 1729).</figcaption>
</figure>

| Method | Models used | Test Brier ↓ | Excess over Oracle |
| --- | ---: | ---: | ---: |
| Best single (unstable) | `1 / 7` | `0.2638` | `+0.1621` |
| Simple average | `7 / 7` | `0.2175` | `+0.1159` |
| Top-N (Brier) | `2 / 7` | `0.1602` | `+0.0586` |
| Caruana (Brier) | `3 / 7` | `0.1583` | `+0.0566` |
| Stacking LR | `7 / 7` | `0.1056` | `+0.0040` |
| Stacking GBDT | `7 / 7` | `0.1175` | `+0.0158` |
| Bayes oracle | `7 / 7` | `0.1017` | — |

## Controlled Interventions

Compare `fault_rate=0.0` (pure Gaussian linear optimum) against `fault_rate=0.10`–`0.35` to measure how linear logit stacking degrades when extreme scores can originate from polarity inversions.

```python
from fusionbench import evaluate_dataset, generate_dataset
from fusionbench.methods.averaging import SimpleAverage, TopN
from fusionbench.methods.stacking import StackingLR

baselines = [SimpleAverage(), TopN(metric="brier"), StackingLR(c_value=1.0)]

default_bank = generate_dataset("polarity_fault", n_per_split=1_024, seed=1729)
variant_bank = generate_dataset("polarity_fault", n_per_split=1_024, seed=1729, fault_rate=0.0)

for label, ds in [("Default", default_bank), ("Fault-free control (fault_rate=0.0)", variant_bank)]:
    res = evaluate_dataset(ds, baselines)
    print(f"=== {label} ===")
    print(res[["method", "fit_brier", "test_brier"]].to_string(index=False))
```

| Parameter | Default | Role | Effect |
| --- | --- | --- | --- |
| `fault_rate` | `0.1` | **Primary** | Probability that the unstable sensor reverses the sign of its evidence on a given instance. |
| `correlation` | `0.65` | **Primary** | Pairwise noise correlation within each class among the six stable models. |

??? note "API reference & reproducibility details"
    - **Scenario ID:** `polarity_fault`
    - **Default tensor shape:** `(n_per_split, 7, 2)` · primary metric `brier`
    - **Column identifiers (`model_ids`):** `unstable`, `stable_1`, `stable_2`, `stable_3`, `stable_4`, `stable_5`, `stable_6`
    - **Taxonomy tags:** group `error_dependence` · Operational stress.
    - **Packaged offline reference:** `load_reference_dataset("polarity_fault")` (128 fit / 128 test rows, seed `1729`, archive `reference-v1` — see [Reference Provenance](../reference-provenance.md)).
    - **Implementation:** [fusionbench/scenarios/polarity.py](https://github.com/damiankucharski/fusionbench/blob/main/fusionbench/scenarios/polarity.py)

