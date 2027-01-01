# Gated Experts

<div class="fb-meta-strip">
  <span class="fb-badge fb-badge--id">gated_experts</span>
  <span class="fb-badge">Context Routing</span>
  <span class="fb-badge">3 base models · Binary (2 classes)</span>
  <span class="fb-badge fb-badge--oracle">Exact Bayes oracle</span>
</div>

<p class="fb-lead" markdown="1">A selector with chance accuracy on the target tells us how to weight two experts.</p>

The selector predicts which expert has information about the target on this row. The region and the label are independent, so ranking models by marginal accuracy can discard this useful selector. Even without it, each expert is correct on 70% of cases in expectation under the defaults. The benefit of routing comes from changing their weights across rows.

## Generative Model & Bayes Oracle

Draw independent latent region $Z \sim \operatorname{Bernoulli}(0.5)$, label $Y \sim \operatorname{Bernoulli}(0.5)$, and independent distractor bits $R_A, R_B \sim \operatorname{Bernoulli}(0.5)$. Three clipped Gaussian detectors report probabilities $(p_S, p_A, p_B)$:

$$
p_S \text{ detects } Z \text{ (acc. } 0.92\text{)}, \qquad
p_A \text{ detects } \begin{cases} Y & Z=0 \\ R_A & Z=1 \end{cases}, \qquad
p_B \text{ detects } \begin{cases} R_B & Z=0 \\ Y & Z=1 \end{cases} \text{ (acc. } 0.90\text{)}.
$$

| Model columns | Role in the ensemble pool |
| --- | --- |
| `selector` | Noisy region indicator ($92\%$ accuracy on $Z$, $50\%$ accuracy on $Y$). |
| `expert_a` | Specialist accurate ($90\%$) when $Z = 0$ and predicts an independent distractor when $Z = 1$. |
| `expert_b` | Specialist accurate ($90\%$) when $Z = 1$ and predicts an independent distractor when $Z = 0$. |

**Bayes-optimal fusion rule**

Convert each detector score $p_j$ to $u_j=\sigma(\ell_{s_j}(p_j))$ using the [committee likelihood ratio](committee.md). This leaves interior scores unchanged and accounts for the two clipped tails. The experts observe independent fair bits in either region, so their reports give no further information about the region. The selector alone gives its posterior probability $u_S$.

$$
q^\star(\mathbf p)=(1-u_S)u_A+u_Su_B.
$$

At `acc_select=0.5` the selector always reports 0.5. The optimal rule then averages the two corrected expert scores.

## Diagnostic Profile

<figure class="fb-figure" markdown="1">
  <img src="../figures/gated_experts.png" alt="Gated Experts diagnostic figure">
  <figcaption markdown="1">**Left:** Splitting at selector score 0.5 reverses which expert has lower Brier loss. The selector alone carries no information about the target label. **Middle:** Held-out Brier loss for the best single model selected on the fitting split, simple averaging, Top-N, Caruana selection, logistic stacking, gradient-boosted stacking, and the Bayes oracle. **Right:** Sweeping `acc_select` shows how each reference baseline tracks or diverges from the Bayes oracle. Evaluated on 1,024 fit / 1,024 test instances (seed 1729).</figcaption>
</figure>

| Method | Models used | Test Brier ↓ | Excess over Oracle |
| --- | ---: | ---: | ---: |
| Best single (expert_a) | `1 / 3` | `0.4951` | `+0.2886` |
| Simple average | `3 / 3` | `0.3900` | `+0.1835` |
| Top-N (Brier) | `2 / 3` | `0.3297` | `+0.1232` |
| Caruana (Brier) | `3 / 3` | `0.3304` | `+0.1239` |
| Stacking LR | `3 / 3` | `0.3349` | `+0.1284` |
| Stacking GBDT | `3 / 3` | `0.2177` | `+0.0112` |
| Bayes oracle | `3 / 3` | `0.2065` | — |

## Controlled Interventions

Sweep `acc_select` from `0.50` (unidentifiable region) to `0.96` while holding `acc_expert` fixed to measure how smoothly a fusion method exploits uncertain routing evidence.

```python
from fusionbench import evaluate_dataset, generate_dataset
from fusionbench.methods.averaging import SimpleAverage, TopN
from fusionbench.methods.stacking import StackingLR

baselines = [SimpleAverage(), TopN(metric="brier"), StackingLR(c_value=1.0)]

default_bank = generate_dataset("gated_experts", n_per_split=1_024, seed=1729)
variant_bank = generate_dataset("gated_experts", n_per_split=1_024, seed=1729, acc_select=0.55)

for label, ds in [("Default", default_bank), ("Weak selector (acc_select=0.55)", variant_bank)]:
    res = evaluate_dataset(ds, baselines)
    print(f"=== {label} ===")
    print(res[["method", "fit_brier", "test_brier"]].to_string(index=False))
```

| Parameter | Default | Role | Effect |
| --- | --- | --- | --- |
| `acc_select` | `0.92` | **Primary** | Target accuracy of the routing model identifying the active latent region, in [0.5, 1). |
| `acc_expert` | `0.9` | **Primary** | Target accuracy of each specialist inside its own active region, in [0.5, 1). |

??? note "API reference & reproducibility details"
    - **Scenario ID:** `gated_experts`
    - **Default tensor shape:** `(n_per_split, 3, 2)` · primary metric `macro_f1`
    - **Column identifiers (`model_ids`):** `selector`, `expert_a`, `expert_b`
    - **Taxonomy tags:** group `context_routing` · Capability probe.
    - **Packaged offline reference:** `load_reference_dataset("gated_experts")` (128 fit / 128 test rows, seed `1729`, archive `reference-v8` — see [Reference Provenance](../reference-provenance.md)).
    - **Implementation:** [fusionbench/scenarios/mixture.py](https://github.com/damiankucharski/fusionbench/blob/main/fusionbench/scenarios/mixture.py)

