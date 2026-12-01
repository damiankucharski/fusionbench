# Redundant Pool

<div class="fb-meta-strip">
  <span class="fb-badge fb-badge--id">redundant_pool</span>
  <span class="fb-badge">Pool Selection</span>
  <span class="fb-badge">16 base models · Binary (2 classes)</span>
  <span class="fb-badge fb-badge--oracle">Exact Bayes oracle</span>
</div>

<p class="fb-lead" markdown="1">A Bayes-optimal anchor surrounded by conditionally redundant candidates, paired with a matched positive control.</p>

Directly measures the risk of false discoveries during ensemble search. In the default null arm, one anonymous anchor model already emits the exact conditional probability of the positive class; fifteen candidate models are constructed to look marginally plausible while contributing zero conditional information beyond the anchor. Setting `positive_control=True` grants genuine signal to exactly one candidate while keeping its marginal distribution given the anchor identical, separating conservative abstention from genuine statistical power.

## Generative Model & Bayes Oracle

Draw the anchor score $P_0 \sim \operatorname{Beta}(2, 2)$ and label $Y \sim \operatorname{Bernoulli}(P_0)$. Let $q = \text{candidate\_accuracy}$ and define the marginal vote probability $m(P_0) = P_0 q + (1 - P_0)(1 - q)$. For each candidate $j \in \{1,\dots,K_{\text{cand}}\}$, draw a binary vote $V_j \in \{0, 1\}$ and report its Bayesian update $P_j$:

$$
V_j \sim \begin{cases}
  \operatorname{Bernoulli}(q Y + (1-q)(1-Y)) & \text{if } j=1 \text{ and positive control is active,} \\
  \operatorname{Bernoulli}(m(P_0)) & \text{otherwise,}
\end{cases}
\qquad
P_j = \frac{P_0\, L(V_j)}{P_0\, L(V_j) + (1-P_0)(1 - L(V_j))},
$$

where $L(1) = q$ and $L(0) = 1 - q$. All $K_{\text{cand}} + 1$ columns are anonymously permuted by `role_seed`.

| Model columns | Role in the ensemble pool |
| --- | --- |
| `model_0` … `model_15` | One hidden calibrated anchor and 15 anonymous candidates (with at most one genuinely informative member when `positive_control=True`). |

**Bayes-optimal fusion rule**

In the null arm (`positive_control=False`), the oracle returns the anchor $P_0$ unchanged.
In the positive arm (`positive_control=True`), the informed candidate already incorporates both $P_0$ and
its own likelihood ratio, so the oracle equals that candidate's prediction $P_{j^\star}$.

## Diagnostic Profile

<figure class="fb-figure" markdown="1">
  <img src="../figures/redundant_pool.png" alt="Redundant Pool diagnostic figure">
  <figcaption markdown="1">**Left:** The single hidden Bayes anchor (green) sits well below the 15 conditionally redundant candidates (grey), none of which can improve upon it on held-out test data. **Middle:** Held-out Brier loss for the best single model selected on the fitting split, simple averaging, Top-N, Caruana selection, logistic stacking, gradient-boosted stacking, and the Bayes oracle. **Right:** Sweeping `n_candidates` shows how each reference baseline tracks or diverges from the Bayes oracle. Evaluated on 1,024 fit / 1,024 test instances (seed 1729).</figcaption>
</figure>

| Method | Models used | Test Brier ↓ | Excess over Oracle |
| --- | ---: | ---: | ---: |
| Best single (model_2) | `1 / 16` | `0.3976` | `+0.0000` |
| Simple average | `16 / 16` | `0.4005` | `+0.0029` |
| Top-N (Brier) | `1 / 16` | `0.3976` | `+0.0000` |
| Caruana (Brier) | `3 / 16` | `0.3984` | `+0.0009` |
| Stacking LR | `16 / 16` | `0.4040` | `+0.0065` |
| Stacking GBDT | `16 / 16` | `0.3965` | `-0.0010` |
| Bayes oracle | `16 / 16` | `0.3976` | — |

## Controlled Interventions

Always pair the null arm (`positive_control=False`) with the matched signal arm (`positive_control=True`) at the same `n_candidates` and `role_seed`: a rule that never leaves the anchor passes the null test trivially but fails the positive control.

```python
from fusionbench import evaluate_dataset, generate_dataset
from fusionbench.methods.averaging import SimpleAverage, TopN
from fusionbench.methods.stacking import StackingLR

baselines = [SimpleAverage(), TopN(metric="brier"), StackingLR(c_value=1.0)]

default_bank = generate_dataset("redundant_pool", n_per_split=1_024, seed=1729)
variant_bank = generate_dataset("redundant_pool", n_per_split=1_024, seed=1729, positive_control=True)

for label, ds in [("Default", default_bank), ("Positive control enabled (one informative candidate)", variant_bank)]:
    res = evaluate_dataset(ds, baselines)
    print(f"=== {label} ===")
    print(res[["method", "fit_brier", "test_brier"]].to_string(index=False))
```

| Parameter | Default | Role | Effect |
| --- | --- | --- | --- |
| `positive_control` | `False` | **Primary** | When `True`, one anonymous candidate receives genuinely informative signal; when `False`, all candidates are conditionally redundant. |
| `n_candidates` | `15` | **Primary** | Number of anonymous candidate models added alongside the calibrated anchor. |
| `candidate_accuracy` | `0.8` | Secondary | Accuracy of the extra binary signal carried by the informed candidate when `positive_control=True`. |
| `role_seed` | `0` | Secondary | Seed governing the anonymous assignment of columns to active roles, independent of the data sampling seed. |

??? note "API reference & reproducibility details"
    - **Scenario ID:** `redundant_pool`
    - **Default tensor shape:** `(n_per_split, 16, 2)` · primary metric `brier`
    - **Column identifiers (`model_ids`):** `model_0`, `model_1`, `model_2`, `model_3`, `model_4`, `model_5`, `model_6`, `model_7`, …, `model_15`
    - **Taxonomy tags:** group `pool_selection` · Operational stress, Reference control.
    - **Packaged offline reference:** `load_reference_dataset("redundant_pool")` (128 fit / 128 test rows, seed `1729`, archive `reference-v3` — see [Reference Provenance](../reference-provenance.md)).
    - **Implementation:** [fusionbench/scenarios/redundant_pool.py](https://github.com/damiankucharski/fusionbench/blob/main/fusionbench/scenarios/redundant_pool.py)

