# Stratified Pool

<div class="fb-meta-strip">
  <span class="fb-badge fb-badge--id">stratified_pool</span>
  <span class="fb-badge">Pool Selection</span>
  <span class="fb-badge">8 base models · Binary (2 classes)</span>
  <span class="fb-badge fb-badge--oracle">Exact Bayes oracle</span>
</div>

<p class="fb-lead" markdown="1">Selection overfitting on finite samples despite exact stratification by class and difficulty.</p>

Demonstrates that adaptive fusion methods can lose to simple averaging even when fitting and test splits are identically distributed and perfectly stratified by both label and score amplitude. The true posterior interpolates between the pool mean and a single slightly stronger model (`specialization`). When that specialisation is weak, expressive searches incur selection variance that outweighs their bias reduction.

## Generative Model & Bayes Oracle

Each instance belongs to one of two score amplitude strata $a \in \{0.15, 0.35\}$. Eight symmetric binary predictions take values $p_m \in \{0.5 - a,\; 0.5 + a\}$ across the $2^8 \times 2 = 512$ distinct configurations. Conditional on $\mathbf{p}$, the true positive probability mixes the arithmetic mean $\bar{p}$ with model 0 using weight $\alpha = \text{specialization}$:

$$
q^\star(\mathbf{p}) = (1 - \alpha)\,\bar{p} + \alpha\, p_0,
\qquad \bar{p} = \frac{1}{8}\sum_{m=0}^{7} p_m.
$$

Both splits are stratified equally across the four `(amplitude, Y)` cells while preserving the exact population marginal.

| Model columns | Role in the ensemble pool |
| --- | --- |
| `provider_0` | Designated model receiving extra convex weight $\alpha$ in the true posterior. |
| `provider_1` … `provider_7` | Seven symmetric models contributing equally through the pool mean. |

**Bayes-optimal fusion rule**

Exact linear probability mixture over the finite support:

$$
q^\star(\mathbf{p}) = (1 - \alpha)\,\frac{1}{8}\sum_{m=0}^{7} p_m + \alpha\, p_0.
$$

## Diagnostic Profile

<figure class="fb-figure" markdown="1">
  <img src="../figures/stratified_pool.png" alt="Stratified Pool diagnostic figure">
  <figcaption markdown="1">**Left:** Within each score amplitude stratum (a = 0.35 solid, a = 0.15 dashed), splitting by model 0 produces two clean parallel lines shifted from the pool mean. **Middle:** Held-out Brier loss for the best single model selected on the fitting split, simple averaging, Top-N, Caruana selection, logistic stacking, gradient-boosted stacking, and the Bayes oracle. **Right:** Sweeping `specialization` shows how each reference baseline tracks or diverges from the Bayes oracle. Evaluated on 1,024 fit / 1,024 test instances (seed 1729).</figcaption>
</figure>

| Method | Models used | Test Brier ↓ | Excess over Oracle |
| --- | ---: | ---: | ---: |
| Best single (provider_0) | `1 / 8` | `0.5243` | `+0.0537` |
| Simple average | `8 / 8` | `0.4847` | `+0.0141` |
| Top-N (Brier) | `6 / 8` | `0.4856` | `+0.0150` |
| Caruana (Brier) | `7 / 8` | `0.4712` | `+0.0006` |
| Stacking LR | `8 / 8` | `0.4724` | `+0.0017` |
| Stacking GBDT | `8 / 8` | `0.4823` | `+0.0117` |
| Bayes oracle | `8 / 8` | `0.4706` | — |

## Controlled Interventions

Sweep `specialization` from `0.0` (exact null where simple averaging is Bayes-optimal) to `1.0` to trace the crossover point at which learned weighting or structural search justifies its estimation variance.

```python
from fusionbench import evaluate_dataset, generate_dataset
from fusionbench.methods.averaging import SimpleAverage, TopN
from fusionbench.methods.stacking import StackingLR

baselines = [SimpleAverage(), TopN(metric="brier"), StackingLR(c_value=1.0)]

default_bank = generate_dataset("stratified_pool", n_per_split=1_024, seed=1729)
variant_bank = generate_dataset("stratified_pool", n_per_split=1_024, seed=1729, specialization=0.0)

for label, ds in [("Default", default_bank), ("Symmetric null (specialization=0.0)", variant_bank)]:
    res = evaluate_dataset(ds, baselines)
    print(f"=== {label} ===")
    print(res[["method", "fit_brier", "test_brier"]].to_string(index=False))
```

| Parameter | Default | Role | Effect |
| --- | --- | --- | --- |
| `specialization` | `0.25` | **Primary** | Convex weight in [0, 1] placed on model 0 relative to the arithmetic mean of the pool. |

??? note "API reference & reproducibility details"
    - **Scenario ID:** `stratified_pool`
    - **Default tensor shape:** `(n_per_split, 8, 2)` · primary metric `brier`
    - **Column identifiers (`model_ids`):** `provider_0`, `provider_1`, `provider_2`, `provider_3`, `provider_4`, `provider_5`, `provider_6`, `provider_7`
    - **Taxonomy tags:** group `pool_selection` · Operational stress, Reference control.
    - **Packaged offline reference:** `load_reference_dataset("stratified_pool")` (128 fit / 128 test rows, seed `1729`, archive `reference-v5` — see [Reference Provenance](../reference-provenance.md)).
    - **Implementation:** [fusionbench/scenarios/stratified_pool.py](https://github.com/damiankucharski/fusionbench/blob/main/fusionbench/scenarios/stratified_pool.py)

