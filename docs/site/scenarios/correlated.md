# Correlated Block

<div class="fb-meta-strip">
  <span class="fb-badge fb-badge--id">correlated</span>
  <span class="fb-badge">Error Dependence</span>
  <span class="fb-badge">10 base models · Binary (2 classes)</span>
  <span class="fb-badge fb-badge--oracle">Exact Bayes oracle</span>
</div>

<p class="fb-lead" markdown="1">Eight models with correlated errors outvoting two independent models of equal marginal accuracy.</p>

Each of the ten models is correct on 75% of cases in expectation. Eight share a common source of error, while two make independent observations. Ranking models by marginal accuracy alone cannot distinguish the two groups. Their joint predictions can.

## Generative Model & Bayes Oracle

Draw $Y \sim \operatorname{Bernoulli}(0.5)$, signal $\mu = (2Y - 1)\,s$ with $s = \Phi^{-1}(\text{accuracy})$, a shared block disturbance $\eta \sim \mathcal{N}(0, 1)$, and independent noise $\varepsilon_m \sim \mathcal{N}(0, 1)$. With block correlation $\rho = \text{corr}$ and pool size $K = n_{\text{block}} + n_{\text{diverse}}$, latent readings satisfy:

$$
t_m = \begin{cases}
  \mu + \sqrt{\rho}\,\eta + \sqrt{1-\rho}\,\varepsilon_m & m \in \{0,\dots,n_{\text{block}}-1\}, \\
  \mu + \varepsilon_m & m \in \{n_{\text{block}},\dots,K-1\},
\end{cases}
\qquad p_m = \sigma(2 s\, t_m),
$$

yielding a block-diagonal class-conditional noise covariance $\Sigma$ with pairwise correlation $\rho$ inside the block and $0$ outside.

| Model columns | Role in the ensemble pool |
| --- | --- |
| `block0` … `block7` | Eight models sharing a common noise component ($\rho = 0.85$, identical $75\%$ marginal accuracy). |
| `diverse0`, `diverse1` | Two models with independent errors and the same $75\%$ marginal accuracy. |

**Bayes-optimal fusion rule**

Let $B$ contain the $b>0$ block models. Their mean logit has the variance of a single logit multiplied by $\rho+(1-\rho)/b$. The posterior discounts the block accordingly.

$$
q^\star(\mathbf p)=\sigma\!\left(
\frac{\sum_{m\in B}\operatorname{logit}(p_m)}{1+(b-1)\rho}
+\sum_{m\notin B}\operatorname{logit}(p_m)\right).
$$

At the default $b=8$ and $\rho=0.85$, the expected log likelihood ratio given $Y=1$ matches that of $8/6.95\approx 1.15$ independent models. At $\rho=1$ its members give identical reports and the entire block counts once. With `n_block=0`, omit the first term.

## Diagnostic Profile

<figure class="fb-figure" markdown="1">
  <img src="../figures/correlated.png" alt="Correlated Block diagnostic figure">
  <figcaption markdown="1">**Left:** After centring scores within each true class, the eight models in the block have strongly correlated residuals. The two independent models have correlations near zero. **Middle:** Held-out Brier loss for the best single model selected on the fitting split, simple averaging, Top-N, Caruana selection, logistic stacking, gradient-boosted stacking, and the Bayes oracle. **Right:** Sweeping `corr` shows how each reference baseline tracks or diverges from the Bayes oracle. Evaluated on 1,024 fit / 1,024 test instances (seed 1729).</figcaption>
</figure>

| Method | Models used | Test Brier ↓ | Excess over Oracle |
| --- | ---: | ---: | ---: |
| Best single (diverse0) | `1 / 10` | `0.3449` | `+0.1846` |
| Simple average | `10 / 10` | `0.2885` | `+0.1281` |
| Top-N (Brier) | `4 / 10` | `0.2627` | `+0.1023` |
| Caruana (Brier) | `7 / 10` | `0.2587` | `+0.0983` |
| Stacking LR | `10 / 10` | `0.1660` | `+0.0057` |
| Stacking GBDT | `10 / 10` | `0.1721` | `+0.0118` |
| Bayes oracle | `10 / 10` | `0.1604` | — |

## Controlled Interventions

Sweep `corr` from `0.0` (independent errors) to `1.0` (identical reports within the block) and compare the weight given to the independent models.

```python
from fusionbench import evaluate_dataset, generate_dataset
from fusionbench.methods.averaging import SimpleAverage, TopN
from fusionbench.methods.stacking import StackingLR

baselines = [SimpleAverage(), TopN(metric="brier"), StackingLR(c_value=1.0)]

default_bank = generate_dataset("correlated", n_per_split=1_024, seed=1729)
variant_bank = generate_dataset("correlated", n_per_split=1_024, seed=1729, corr=0.0)

for label, ds in [("Default", default_bank), ("Independent control (corr=0.0)", variant_bank)]:
    res = evaluate_dataset(ds, baselines)
    print(f"=== {label} ===")
    print(res[["method", "fit_brier", "test_brier"]].to_string(index=False))
```

| Parameter | Default | Role | Effect |
| --- | --- | --- | --- |
| `corr` | `0.85` | **Primary** | Correlation of Gaussian logit noise in [0, 1]. At 0 the noise is independent, at 1 it is shared completely. |
| `n_block` | `8` | **Primary** | Size of the correlated block (integer ≥ 0). At least one model must remain in the full pool. |
| `n_diverse` | `2` | **Primary** | Number of independent models outside the block (integer ≥ 0). |
| `accuracy` | `0.75` | Secondary | Accuracy on the binary condition each detector observes, in [0.5, 1). |

??? note "API reference & reproducibility details"
    - **Scenario ID:** `correlated`
    - **Default tensor shape:** `(n_per_split, 10, 2)` · primary metric `macro_f1`
    - **Column identifiers (`model_ids`):** `block0`, `block1`, `block2`, `block3`, `block4`, `block5`, `block6`, `block7`, …, `diverse1`
    - **Taxonomy tags:** group `error_dependence` · Operational stress.
    - **Packaged offline reference:** `load_reference_dataset("correlated")` (128 fit / 128 test rows, seed `1729`, archive `reference-v8` — see [Reference Provenance](../reference-provenance.md)).
    - **Implementation:** [fusionbench/scenarios/correlated.py](https://github.com/damiankucharski/fusionbench/blob/main/fusionbench/scenarios/correlated.py)

