# Rare Specialist

<div class="fb-meta-strip">
  <span class="fb-badge fb-badge--id">rare_specialist</span>
  <span class="fb-badge">Context Routing</span>
  <span class="fb-badge">3 base models · Binary (2 classes)</span>
  <span class="fb-badge fb-badge--oracle">Exact Bayes oracle</span>
</div>

<p class="fb-lead" markdown="1">A strong regional specialist active on only 10% of instances, paired with a noisy routing cue.</p>

Combines context routing with severe subpopulation scarcity. Because the specialist operates at chance on 90% of instances, its global accuracy (around 54%) and standalone Brier loss look dismal next to the 75% generalist. Global model selection (`Top-N`) discards it outright, and fixed linear weights cannot activate it selectively when `routing_cue` fires.

## Generative Model & Bayes Oracle

Draw $Y \sim \operatorname{Bernoulli}(0.5)$ and region indicator $R \sim \operatorname{Bernoulli}(\pi_R)$ with prevalence $\pi_R = \text{region\_prevalence} = 0.10$. Three binary votes $(g, s, c) \in \{0, 1\}^3$ are drawn independently given $(Y, R)$:

* `generalist` ($g$): matches $Y$ with accuracy $a_G = 0.75$ (reports $0.75$ or $0.25$);
* `specialist` ($s$): matches $Y$ with accuracy $0.5 + R \cdot \Delta_S$, where $\Delta_S = \text{specialist\_gain} = 0.40$ ($90\%$ inside its region, $50\%$ outside; reports $0.75$ or $0.25$);
* `routing_cue` ($c$): matches $R$ with accuracy $a_C = 0.85$ (reports $0.75$ or $0.25$).

| Model columns | Role in the ensemble pool |
| --- | --- |
| `generalist` | Moderate classifier ($75\%$ accuracy) active uniformly across all instances. |
| `specialist` | Accurate specialist ($90\%$) on the $10\%$ active region; random guessing elsewhere. |
| `routing_cue` | Noisy indicator ($85\%$ accuracy) of whether the specialist region is active. |

**Bayes-optimal fusion rule**

Marginalise the unobserved region $R \in \{0, 1\}$ conditional on the routing cue vote $c$ and specialist vote $s$, then combine with the generalist likelihood $\Pr(g \mid Y = y)$ via Bayes' rule:

$$
\Pr(s, c \mid Y=y) = \pi_R \Pr(c \mid R=1)\Pr(s \mid Y=y, R=1) + \tfrac{1}{2}(1-\pi_R)\Pr(c \mid R=0).
$$

## Diagnostic Profile

<figure class="fb-figure" markdown="1">
  <img src="../figures/rare_specialist.png" alt="Rare Specialist diagnostic figure">
  <figcaption markdown="1">**Left:** The specialist looks poor globally (and outside its region) yet sharply beats the generalist on the rare 10% slice. **Middle:** Held-out Brier loss for the best single model selected on the fitting split, simple averaging, Top-N, Caruana selection, logistic stacking, gradient-boosted stacking, and the Bayes oracle. **Right:** Sweeping `region_prevalence` shows how each reference baseline tracks or diverges from the Bayes oracle. Evaluated on 1,024 fit / 1,024 test instances (seed 1729).</figcaption>
</figure>

| Method | Models used | Test Brier ↓ | Excess over Oracle |
| --- | ---: | ---: | ---: |
| Best single (generalist) | `1 / 3` | `0.3730` | `+0.0085` |
| Simple average | `3 / 3` | `0.4391` | `+0.0745` |
| Top-N (Brier) | `1 / 3` | `0.3730` | `+0.0085` |
| Caruana (Brier) | `2 / 3` | `0.3719` | `+0.0074` |
| Stacking LR | `3 / 3` | `0.3714` | `+0.0069` |
| Stacking GBDT | `3 / 3` | `0.3653` | `+0.0007` |
| Bayes oracle | `3 / 3` | `0.3646` | — |

## Controlled Interventions

Vary `region_prevalence` (sample scarcity) and `cue_accuracy` (routing observability) separately to distinguish insufficient exposure to rare cases from inability to learn conditional routing.

```python
from fusionbench import evaluate_dataset, generate_dataset
from fusionbench.methods.averaging import SimpleAverage, TopN
from fusionbench.methods.stacking import StackingLR

baselines = [SimpleAverage(), TopN(metric="brier"), StackingLR(c_value=1.0)]

default_bank = generate_dataset("rare_specialist", n_per_split=1_024, seed=1729)
variant_bank = generate_dataset("rare_specialist", n_per_split=1_024, seed=1729, region_prevalence=0.02)

for label, ds in [("Default", default_bank), ("Very rare specialist region (2%)", variant_bank)]:
    res = evaluate_dataset(ds, baselines)
    print(f"=== {label} ===")
    print(res[["method", "fit_brier", "test_brier"]].to_string(index=False))
```

| Parameter | Default | Role | Effect |
| --- | --- | --- | --- |
| `region_prevalence` | `0.1` | **Primary** | Probability in [0, 1] that an instance lies in the active region of the specialist. |
| `cue_accuracy` | `0.85` | **Primary** | Accuracy of the noisy binary cue indicating membership in the specialist region, in [0.5, 1]. |
| `specialist_gain` | `0.4` | **Primary** | Accuracy advantage of the specialist above 0.5 inside its active region, in [0, 0.5]. |
| `generalist_accuracy` | `0.75` | Secondary | Accuracy of the generalist model across both regions, in [0.5, 1]. |

??? note "API reference & reproducibility details"
    - **Scenario ID:** `rare_specialist`
    - **Default tensor shape:** `(n_per_split, 3, 2)` · primary metric `brier`
    - **Column identifiers (`model_ids`):** `generalist`, `specialist`, `routing_cue`
    - **Taxonomy tags:** group `context_routing` · Capability probe, Operational stress.
    - **Packaged offline reference:** `load_reference_dataset("rare_specialist")` (128 fit / 128 test rows, seed `1729`, archive `reference-v3` — see [Reference Provenance](../reference-provenance.md)).
    - **Implementation:** [fusionbench/scenarios/rare_specialist.py](https://github.com/damiankucharski/fusionbench/blob/main/fusionbench/scenarios/rare_specialist.py)

