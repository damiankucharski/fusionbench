# Two Pathways

<div class="fb-meta-strip">
  <span class="fb-badge fb-badge--id">two_pathways</span>
  <span class="fb-badge">Structured Rules</span>
  <span class="fb-badge">12 base models · Binary (2 classes)</span>
  <span class="fb-badge fb-badge--oracle">Exact Bayes oracle</span>
</div>

<p class="fb-lead" markdown="1">A positive label requires a complete pair, $Y=(A\land B)\lor(C\land D)$.</p>

The patterns 1100 and 0011 are positive, while 1010 and 0101 are negative. The two pairs of patterns have the same midpoint, so no linear threshold on the bits separates them. With noisy detectors, taking the maximum of the two pairwise minima also misses information. For four bit probabilities of 0.5 this score is 0.5, while the probability of at least one complete pair is 7/16.

## Generative Model & Bayes Oracle

Draw four independent latent bits $A, B, C, D \sim \operatorname{Bernoulli}(0.5)$ and set $Y = (A \land B) \lor (C \land D)$. Each bit $v \in \{A, B, C, D\}$ is observed by `rep` $= 3$ independent clipped Gaussian detectors $p_{v,i}$ with $\text{accuracy} = 0.90$ (12 base models total).

| Model columns | Role in the ensemble pool |
| --- | --- |
| `a_d0` … `a_d2` | Three replicate detectors for condition $A$ (pathway 1). |
| `b_d0` … `b_d2` | Three replicate detectors for condition $B$ (pathway 1). |
| `c_d0` … `c_d2` | Three replicate detectors for condition $C$ (pathway 2). |
| `d_d0` … `d_d2` | Three replicate detectors for condition $D$ (pathway 2). |

!!! info "Decisive instance definition"
    Positive instance satisfied exclusively via the second pathway ($C \land D = 1$ while $A \land B = 0$).

**Bayes-optimal fusion rule**

For each bit $j$, sum the [committee log likelihood ratios](committee.md) of its detectors. Each contribution $\ell_{s_j}$ equals the logit inside the clipping interval and uses the Gaussian tail probability at either endpoint. With independent fair bits, $\hat p_j=\sigma(\sum_i\ell_{s_j}(p_{j,i}))$.

Both pathways can succeed together. Under the default prior, subtract their joint success probability when combining the two products.

$$
q^\star(\mathbf p)=1-(1-\hat p_A\hat p_B)(1-\hat p_C\hat p_D).
$$

Changing `positive_prevalence` or `decisive_fraction` reweights the Boolean patterns. The oracle then sums the likelihoods of positive patterns under that prior and divides by the likelihood of all patterns.

## Diagnostic Profile

<figure class="fb-figure" markdown="1">
  <img src="../figures/two_pathways.png" alt="Two Pathways diagnostic figure">
  <figcaption markdown="1">**Left:** Rows are grouped by which bit posteriors exceed 0.5. Compare complete pathways with pairs of bits drawn from different pathways. **Middle:** Held-out Brier loss for the best single model selected on the fitting split, simple averaging, Top-N, Caruana selection, logistic stacking, gradient-boosted stacking, and the Bayes oracle. **Right:** Sweeping `accuracy` shows how each reference baseline tracks or diverges from the Bayes oracle. Evaluated on 1,024 fit / 1,024 test instances (seed 1729).</figcaption>
</figure>

| Method | Models used | Test Brier ↓ | Excess over Oracle |
| --- | ---: | ---: | ---: |
| Best single (a_d2) | `1 / 12` | `0.5858` | `+0.5637` |
| Simple average | `12 / 12` | `0.2990` | `+0.2769` |
| Top-N (Brier) | `10 / 12` | `0.3049` | `+0.2828` |
| Caruana (Brier) | `11 / 12` | `0.3020` | `+0.2800` |
| Stacking LR | `12 / 12` | `0.2100` | `+0.1879` |
| Stacking GBDT | `12 / 12` | `0.0644` | `+0.0423` |
| Bayes oracle | `12 / 12` | `0.0221` | — |

## Controlled Interventions

Lower `decisive_fraction` to 0.05. Only 5% of positive rows then depend exclusively on the second pathway, on both splits. Check whether a fitted rule still recognises those cases.

```python
from fusionbench import evaluate_dataset, generate_dataset
from fusionbench.methods.averaging import SimpleAverage, TopN
from fusionbench.methods.stacking import StackingLR

baselines = [SimpleAverage(), TopN(metric="brier"), StackingLR(c_value=1.0)]

default_bank = generate_dataset("two_pathways", n_per_split=1_024, seed=1729)
variant_bank = generate_dataset("two_pathways", n_per_split=1_024, seed=1729, decisive_fraction=0.05)

for label, ds in [("Default", default_bank), ("Rare second pathway (decisive_fraction=0.05)", variant_bank)]:
    res = evaluate_dataset(ds, baselines)
    print(f"=== {label} ===")
    print(res[["method", "fit_brier", "test_brier"]].to_string(index=False))
```

| Parameter | Default | Role | Effect |
| --- | --- | --- | --- |
| `decisive_fraction` | `None` | **Primary** | Target share of decisive instances within the eligible class, in [0, 1]. `None` preserves the natural conditional share. |
| `accuracy` | `0.9` | **Primary** | Target classification accuracy of each base detector on the binary condition it observes. |
| `rep` | `3` | **Primary** | Number of independent replicate detectors assigned to each latent Boolean condition. |
| `positive_prevalence` | `None` | Secondary | Target prevalence of the positive class in [0, 1]. `None` preserves the natural prevalence under fair independent bits. |

??? note "API reference & reproducibility details"
    - **Scenario ID:** `two_pathways`
    - **Default tensor shape:** `(n_per_split, 12, 2)` · primary metric `macro_f1`
    - **Column identifiers (`model_ids`):** `a_d0`, `a_d1`, `a_d2`, `b_d0`, `b_d1`, `b_d2`, `c_d0`, `c_d1`, …, `d_d2`
    - **Taxonomy tags:** group `structured_rules` · Capability probe.
    - **Packaged offline reference:** `load_reference_dataset("two_pathways")` (128 fit / 128 test rows, seed `1729`, archive `reference-v8` — see [Reference Provenance](../reference-provenance.md)).
    - **Implementation:** [fusionbench/scenarios/gates.py](https://github.com/damiankucharski/fusionbench/blob/main/fusionbench/scenarios/gates.py)

