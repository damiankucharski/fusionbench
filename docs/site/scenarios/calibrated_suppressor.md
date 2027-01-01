# Calibrated Suppressor

<div class="fb-meta-strip">
  <span class="fb-badge fb-badge--id">calibrated_suppressor</span>
  <span class="fb-badge">Error Dependence</span>
  <span class="fb-badge">2 base models · Binary (2 classes)</span>
  <span class="fb-badge fb-badge--oracle">Exact Bayes oracle</span>
</div>

<p class="fb-lead" markdown="1">Two individually calibrated models where strong noise correlation makes the optimal joint weight negative.</p>

Provides a sharp counterexample to fusion methods restricted to nonnegative weights or convex combinations (such as probability averaging, simplex weighting, and monotone operators). Both base models are individually calibrated and informative, yet because they share positively correlated Gaussian noise with unequal signal strengths, the weaker model acts as a noise reference that must be *subtracted* whenever the correlation exceeds 0.5 (Kahn, 2004).

## Generative Model & Bayes Oracle

Draw $Y \sim \operatorname{Bernoulli}(0.5)$ and sample correlated Gaussian log-odds $\mathbf{z} = (z_0, z_1)^\top$ with noise standard deviations $2$ and $1$, correlation $\rho = \text{corr} \in (-1, 1)$, and covariance matrix $\Sigma = \begin{pmatrix} 4 & 2\rho \\ 2\rho & 1 \end{pmatrix}$:

$$
\mathbf{z} \mid Y \sim \mathcal{N}\!\left((2Y - 1)\,\tfrac{1}{2}\operatorname{diag}(\Sigma),\; \Sigma\right),
\qquad p_m = \sigma(z_m).
$$

Setting each class mean to $\pm\tfrac{1}{2}\Sigma_{mm}$ guarantees exact marginal calibration $\Pr(Y = 1 \mid p_m) = p_m$ for every $\rho \in (-1, 1)$.

| Model columns | Role in the ensemble pool |
| --- | --- |
| `source_0` | Stronger calibrated base model (logit noise std. dev. $2$). |
| `source_1` | Weaker calibrated base model (logit noise std. dev. $1$) sharing noise correlation $\rho$ with `source_0`. |

**Bayes-optimal fusion rule**

The exact Gaussian log-likelihood ratio is linear in logits with closed-form weights $\mathbf{w} = (w_0, w_1)^\top = \Sigma^{-1}\operatorname{diag}(\Sigma)$:

$$
q^\star(\mathbf{p}) = \sigma\!\left(\frac{1 - \rho/2}{1 - \rho^2}\,\operatorname{logit}(p_0) + \frac{1 - 2\rho}{1 - \rho^2}\,\operatorname{logit}(p_1)\right).
$$

Whenever $\rho > 0.5$, the optimal weight $w_1$ on `source_1` becomes strictly negative (at the default $\rho = 0.85$: $w_0 \approx +2.07,\; w_1 \approx -2.52$).

## Diagnostic Profile

<figure class="fb-figure" markdown="1">
  <img src="../figures/calibrated_suppressor.png" alt="Calibrated Suppressor diagnostic figure">
  <figcaption markdown="1">**Left:** Backward-sloping Bayes contours show why increasing the weaker model's score reduces P(Y=1) once ρ > 0.5. **Middle:** Held-out Brier loss for the best single model selected on the fitting split, simple averaging, Top-N, Caruana selection, logistic stacking, gradient-boosted stacking, and the Bayes oracle. **Right:** Sweeping `corr` shows how each reference baseline tracks or diverges from the Bayes oracle. Evaluated on 1,024 fit / 1,024 test instances (seed 1729).</figcaption>
</figure>

| Method | Models used | Test Brier ↓ | Excess over Oracle |
| --- | ---: | ---: | ---: |
| Best single (source_0) | `1 / 2` | `0.2335` | `+0.0529` |
| Simple average | `2 / 2` | `0.2949` | `+0.1143` |
| Top-N (Brier) | `1 / 2` | `0.2335` | `+0.0529` |
| Caruana (Brier) | `1 / 2` | `0.2335` | `+0.0529` |
| Stacking LR | `2 / 2` | `0.1947` | `+0.0141` |
| Stacking GBDT | `2 / 2` | `0.1889` | `+0.0083` |
| Bayes oracle | `2 / 2` | `0.1806` | — |

## Controlled Interventions

Sweep `corr` across the sign change threshold $\rho = 0.5$ (from `0.0` to `0.92`). Below $0.5$, nonnegative weights suffice; above $0.5$, any method unable to assign negative coefficients incurs an irreducible bias gap.

```python
from fusionbench import evaluate_dataset, generate_dataset
from fusionbench.methods.averaging import SimpleAverage, TopN
from fusionbench.methods.stacking import StackingLR

baselines = [SimpleAverage(), TopN(metric="brier"), StackingLR(c_value=1.0)]

default_bank = generate_dataset("calibrated_suppressor", n_per_split=1_024, seed=1729)
variant_bank = generate_dataset("calibrated_suppressor", n_per_split=1_024, seed=1729, corr=0.0)

for label, ds in [("Default", default_bank), ("Independent control (corr=0.0)", variant_bank)]:
    res = evaluate_dataset(ds, baselines)
    print(f"=== {label} ===")
    print(res[["method", "fit_brier", "test_brier"]].to_string(index=False))
```

| Parameter | Default | Role | Effect |
| --- | --- | --- | --- |
| `corr` | `0.85` | **Primary** | Within-class noise correlation in (−1, 1). The weaker model receives a negative coefficient above 0.5. |

??? note "API reference & reproducibility details"
    - **Scenario ID:** `calibrated_suppressor`
    - **Default tensor shape:** `(n_per_split, 2, 2)` · primary metric `brier`
    - **Column identifiers (`model_ids`):** `source_0`, `source_1`
    - **Taxonomy tags:** group `error_dependence` · Capability probe, Operational stress.
    - **Packaged offline reference:** `load_reference_dataset("calibrated_suppressor")` (128 fit / 128 test rows, seed `1729`, archive `reference-v8` — see [Reference Provenance](../reference-provenance.md)).
    - **Implementation:** [fusionbench/scenarios/correlated.py](https://github.com/damiankucharski/fusionbench/blob/main/fusionbench/scenarios/correlated.py)

