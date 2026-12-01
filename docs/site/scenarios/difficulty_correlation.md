# Difficulty Linked Correlation

<div class="fb-meta-strip">
  <span class="fb-badge fb-badge--id">difficulty_correlation</span>
  <span class="fb-badge">Error Dependence</span>
  <span class="fb-badge">6 base models · Binary (2 classes)</span>
  <span class="fb-badge fb-badge--oracle">Exact Bayes oracle</span>
</div>

<p class="fb-lead" markdown="1">Latent difficulty switches between independent easy rows and strongly correlated hard rows, exposing a nonlinear gap beyond all linear logit rules.</p>

In stationary error correlation scenarios, a single constant covariance matrix governs every row, so a linear combiner in logit space remains optimal. Here the correlation regime is latent and varies by instance: easy rows draw independent errors across all six base models, whereas hard rows share a strong common noise factor ($\rho = 0.92$). The difficulty indicator is unobserved, yet the dispersion of the base predictions within each row reveals it. Eerily unanimous agreement among models signals a correlated hard row rather than six independent confirmations, so every linear combiner becomes overconfident on hard rows while nonlinear methods can dampen confidence selectively using cross model spread.

## Generative Model & Bayes Oracle

Draw $Y \sim \operatorname{Bernoulli}(0.5)$ and latent difficulty $H \sim \operatorname{Bernoulli}(\pi_H)$ with $\pi_H = \text{hard\_fraction} = 0.45$. Set $s_0 = \Phi^{-1}(\text{easy\_accuracy})$ and $s_1 = \Phi^{-1}(\text{hard\_accuracy})$, where $\Phi^{-1}$ is the standard normal quantile function. Conditional on $(Y, H)$, draw latent scores $\mathbf{t} \in \mathbb{R}^K$ from

$$
\mathbf{t} \mid (Y, H = 0) \sim \mathcal{N}\bigl((2Y - 1)s_0 \mathbf{1},\; I_K\bigr), \qquad
\mathbf{t} \mid (Y, H = 1) \sim \mathcal{N}\bigl((2Y - 1)s_1 \mathbf{1},\; (1 - \rho) I_K + \rho \mathbf{1}\mathbf{1}^\top\bigr),
$$

where $\rho = \text{hard\_corr} = 0.92$. Each base model reports $p_m(1) = \sigma(2 \bar{s}\, t_m)$ with fixed scale $\bar{s} = \sqrt{(1 - \pi_H)s_0^2 + \pi_H s_1^2}$, keeping the mapping invertible without leaking $H$.

| Model columns | Role in the ensemble pool |
| --- | --- |
| `model_0` … `model_5` | Six exchangeable binary models whose errors are independent on easy instances ($85\%$ accuracy) and strongly correlated on hard instances ($65\%$ accuracy, $\rho = 0.92$). |

**Bayes-optimal fusion rule**

Invert $\mathbf{t}$ from the observed logits via $t_m = \operatorname{logit}(p_m(1)) / (2\bar{s})$ and compute the two sufficient statistics: the row mean $\bar{t} = \frac{1}{K}\sum_m t_m$ and the sum of squared deviations $S^2 = \sum_m (t_m - \bar{t})^2$. Marginalising $H \in \{0, 1\}$ gives the exact Gaussian mixture posterior

$$
q^\star(Y = 1 \mid \mathbf{p}) = \frac{\sum_{h \in \{0, 1\}} \Pr(H = h)\, f_h(\bar{t}, S^2 \mid Y = 1)}{\sum_{y \in \{0, 1\}} \sum_{h \in \{0, 1\}} \Pr(H = h)\, f_h(\bar{t}, S^2 \mid Y = y)},
$$

where $\log f_h(\bar{t}, S^2 \mid Y = y) = -\tfrac{1}{2}\bigl[\log(1 + (K-1)\rho_h) + (K-1)\log(1-\rho_h) + \frac{K(\bar{t} - (2y-1)s_h)^2}{1+(K-1)\rho_h} + \frac{S^2}{1-\rho_h}\bigr]$ with $\rho_0 = 0$ and $\rho_1 = \rho$. Because $S^2$ enters quadratically inside the mixture weights, no linear function of logits can match $q^\star$.

## Diagnostic Profile

<figure class="fb-figure" markdown="1">
  <img src="../figures/difficulty_correlation.png" alt="Difficulty Linked Correlation diagnostic figure">
  <figcaption markdown="1">**Left:** Correlated hard instances collapse to tight within-row logit dispersion, allowing nonlinear combiners to infer shared error and dampen overconfidence. **Middle:** Held-out Brier loss for the best single model selected on the fitting split, simple averaging, Top-N, Caruana selection, logistic stacking, gradient-boosted stacking, and the Bayes oracle. **Right:** Sweeping `hard_corr` shows how each reference baseline tracks or diverges from the Bayes oracle. Evaluated on 1,024 fit / 1,024 test instances (seed 1729).</figcaption>
</figure>

| Method | Models used | Test Brier ↓ | Excess over Oracle |
| --- | ---: | ---: | ---: |
| Best single (model_1) | `1 / 6` | `0.3200` | `+0.1165` |
| Simple average | `6 / 6` | `0.2775` | `+0.0741` |
| Top-N (Brier) | `6 / 6` | `0.2775` | `+0.0741` |
| Caruana (Brier) | `6 / 6` | `0.2776` | `+0.0742` |
| Stacking LR | `6 / 6` | `0.2608` | `+0.0574` |
| Stacking GBDT | `6 / 6` | `0.2387` | `+0.0353` |
| Bayes oracle | `6 / 6` | `0.2034` | — |

## Controlled Interventions

Set `hard_corr=0.0` to collapse the correlation difference between easy and hard rows (making linear logit stacking nearly optimal), then raise `hard_corr` toward `0.97` to widen the nonlinear dispersion gap.

```python
from fusionbench import evaluate_dataset, generate_dataset
from fusionbench.methods.averaging import SimpleAverage, TopN
from fusionbench.methods.stacking import StackingLR

baselines = [SimpleAverage(), TopN(metric="brier"), StackingLR(c_value=1.0)]

default_bank = generate_dataset("difficulty_correlation", n_per_split=1_024, seed=1729)
variant_bank = generate_dataset("difficulty_correlation", n_per_split=1_024, seed=1729, hard_corr=0.0)

for label, ds in [("Default", default_bank), ("Independent hard rows (hard_corr=0.0)", variant_bank)]:
    res = evaluate_dataset(ds, baselines)
    print(f"=== {label} ===")
    print(res[["method", "fit_brier", "test_brier"]].to_string(index=False))
```

| Parameter | Default | Role | Effect |
| --- | --- | --- | --- |
| `hard_corr` | `0.92` | **Primary** | Equicorrelation parameter in [0, 1) governing shared Gaussian noise across all base models on hard instances. |
| `hard_fraction` | `0.45` | **Primary** | Fraction of instances marked as difficult, in [0, 1]. |
| `hard_accuracy` | `0.65` | **Primary** | Target individual accuracy in (0.5, 1) of each base model on correlated hard instances. |
| `k` | `6` | Secondary | Number of base models in the pool (positive integer). |
| `easy_accuracy` | `0.85` | Secondary | Target individual accuracy in (0.5, 1) of each base model on independent easy instances. |

??? note "API reference & reproducibility details"
    - **Scenario ID:** `difficulty_correlation`
    - **Default tensor shape:** `(n_per_split, 6, 2)` · primary metric `brier`
    - **Column identifiers (`model_ids`):** `model_0`, `model_1`, `model_2`, `model_3`, `model_4`, `model_5`
    - **Taxonomy tags:** group `error_dependence` · Capability probe, Operational stress.
    - **Packaged offline reference:** `load_reference_dataset("difficulty_correlation")` (128 fit / 128 test rows, seed `1729`, archive `reference-v7` — see [Reference Provenance](../reference-provenance.md)).
    - **Implementation:** [fusionbench/scenarios/difficulty_correlation.py](https://github.com/damiankucharski/fusionbench/blob/main/fusionbench/scenarios/difficulty_correlation.py)

