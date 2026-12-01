# Weakest Link

<div class="fb-meta-strip">
  <span class="fb-badge fb-badge--id">weakest_link</span>
  <span class="fb-badge">Structured Rules</span>
  <span class="fb-badge">8 base models · Binary (2 classes)</span>
  <span class="fb-badge fb-badge--oracle">Exact Bayes oracle</span>
</div>

<p class="fb-lead" markdown="1">Conjunction of $m$ conditions ($Y = \bigwedge_{j=1}^m C_j$) where any single failed link breaks the chain.</p>

Generalises `hardveto` to a conjunction of $m$ conditions (default $m = 4$, 8 detectors). The positive class occupies a single corner of the $m$-dimensional hypercube, and linear boundaries cannot prevent $m-1$ strong links from compensating for one failed link. Increasing $m$ probes both nonlinear expressivity and search depth.

## Generative Model & Bayes Oracle

Draw $m$ independent latent bits $C_1, \dots, C_m \sim \operatorname{Bernoulli}(0.5)$ and set $Y = \bigwedge_{j=1}^{m} C_j$. Each link $C_j$ is observed by `rep` $= 2$ calibrated detectors $p_{j,i}$ ($\text{accuracy} = 0.85$).

| Model columns | Role in the ensemble pool |
| --- | --- |
| `link0_d0` … `link3_d1` | Pairs of replicate detectors observing each of the $m = 4$ required chain links. |

!!! info "Decisive instance definition"
    Negative instance in which exactly one of the $m$ links fails ($\sum_{j=1}^{m} C_j = m - 1$).

**Bayes-optimal fusion rule**

Product of the $m$ condition posteriors across links under independent bits:

$$
q^\star(\mathbf{p}) = \prod_{j=1}^{m} \hat{p}_j,
\qquad \hat{p}_j = \sigma\!\left(\sum_{i=1}^{\text{rep}} \operatorname{logit}(p_{j,i})\right).
$$

## Diagnostic Profile

<figure class="fb-figure" markdown="1">
  <img src="../figures/weakest_link.png" alt="Weakest Link diagnostic figure">
  <figcaption markdown="1">**Left:** Simple averaging rises linearly with passing links, missing the sharp conjunctive cliff when only one of four links fails. **Middle:** Held-out Brier loss for the best single model selected on the fitting split, simple averaging, Top-N, Caruana selection, logistic stacking, gradient-boosted stacking, and the Bayes oracle. **Right:** Sweeping `m` shows how each reference baseline tracks or diverges from the Bayes oracle. Evaluated on 1,024 fit / 1,024 test instances (seed 1729).</figcaption>
</figure>

| Method | Models used | Test Brier ↓ | Excess over Oracle |
| --- | ---: | ---: | ---: |
| Best single (link1_d0) | `1 / 8` | `0.6932` | `+0.6437` |
| Simple average | `8 / 8` | `0.4856` | `+0.4361` |
| Top-N (Brier) | `7 / 8` | `0.4866` | `+0.4371` |
| Caruana (Brier) | `7 / 8` | `0.4891` | `+0.4395` |
| Stacking LR | `8 / 8` | `0.0699` | `+0.0204` |
| Stacking GBDT | `8 / 8` | `0.0741` | `+0.0246` |
| Bayes oracle | `8 / 8` | `0.0495` | — |

## Controlled Interventions

Increase chain length `m` from `2` to `6` to watch additive models fall progressively farther behind conjunctive or min-based fusion rules.

```python
from fusionbench import evaluate_dataset, generate_dataset
from fusionbench.methods.averaging import SimpleAverage, TopN
from fusionbench.methods.stacking import StackingLR

baselines = [SimpleAverage(), TopN(metric="brier"), StackingLR(c_value=1.0)]

default_bank = generate_dataset("weakest_link", n_per_split=1_024, seed=1729)
variant_bank = generate_dataset("weakest_link", n_per_split=1_024, seed=1729, m=2)

for label, ds in [("Default", default_bank), ("Chain of two links (m=2)", variant_bank)]:
    res = evaluate_dataset(ds, baselines)
    print(f"=== {label} ===")
    print(res[["method", "fit_brier", "test_brier"]].to_string(index=False))
```

| Parameter | Default | Role | Effect |
| --- | --- | --- | --- |
| `m` | `4` | **Primary** | Number of latent conditions required simultaneously by the conjunction. |
| `decisive_fraction` | `None` | **Primary** | Target share of decisive instances within the eligible class, in [0, 1]. `None` preserves the natural conditional share. |
| `positive_prevalence` | `None` | Secondary | Target prevalence of the positive class in [0, 1]. `None` preserves the natural prevalence under fair independent bits. |
| `accuracy` | `0.85` | Secondary | Target classification accuracy of each base detector on the binary condition it observes. |
| `rep` | `2` | Secondary | Number of independent replicate detectors assigned to each latent Boolean condition. |

??? note "API reference & reproducibility details"
    - **Scenario ID:** `weakest_link`
    - **Default tensor shape:** `(n_per_split, 8, 2)` · primary metric `macro_f1`
    - **Column identifiers (`model_ids`):** `link0_d0`, `link0_d1`, `link1_d0`, `link1_d1`, `link2_d0`, `link2_d1`, `link3_d0`, `link3_d1`
    - **Taxonomy tags:** group `structured_rules` · Capability probe.
    - **Packaged offline reference:** `load_reference_dataset("weakest_link")` (128 fit / 128 test rows, seed `1729`, archive `reference-v1` — see [Reference Provenance](../reference-provenance.md)).
    - **Implementation:** [fusionbench/scenarios/gates.py](https://github.com/damiankucharski/fusionbench/blob/main/fusionbench/scenarios/gates.py)

