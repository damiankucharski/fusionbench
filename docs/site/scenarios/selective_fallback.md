# Selective Fallback

<div class="fb-meta-strip">
  <span class="fb-badge fb-badge--id">selective_fallback</span>
  <span class="fb-badge">Context Routing</span>
  <span class="fb-badge">2 base models · Binary (2 classes)</span>
  <span class="fb-badge fb-badge--oracle">Exact Bayes oracle</span>
</div>

<p class="fb-lead" markdown="1">Ambiguous neutral predictions ($0.5$) caused either by abstention on difficult cases or genuine uncertainty.</p>

Models practical abstention and silent fallback in heterogeneous model pools. A stronger fallible model outputs `0.5` both when genuinely uncertain and when unavailable. Under `mechanism="difficulty"`, unavailability concentrates on hard instances where the backup reference model is also much less accurate (60% vs. 82%). Consequently, observing `0.5` carries hidden information about instance difficulty and should attenuate confidence in the reference model itself.

## Generative Model & Bayes Oracle

Each split assigns exact quotas of difficult instances ($H \in \{0,1\}$, `hard_fraction` $= 0.30$) and fallbacks ($F \in \{0,1\}$, `fallback_rate` $= 0.25$). Under `mechanism="difficulty"`, fallbacks occupy the hardest instances first; under `mechanism="random"`, $F$ is independent of $H$.

* `reference`: accuracy $0.82$ (easy) or $0.60$ (hard), reporting $\{0.25, 0.75\}$.
* `fallible`: accuracy $0.94$ (easy) or $0.72$ (hard), reporting $\{0.15, 0.85\}$, replaced by $0.5$ whenever unavailable ($F = 1$) or genuinely neutral (`neutral_rate` $= 0.20$).
* Optional `available` column (`expose_flag=True`): binary availability indicator $1 - F$.

| Model columns | Role in the ensemble pool |
| --- | --- |
| `reference` | Backup classifier that is always available ($82\%$ accuracy on easy cases, $60\%$ on hard cases). |
| `fallible` | Stronger classifier ($94\%$ easy, $72\%$ hard) emitting $0.5$ on fallback or genuine uncertainty. |
| `available` (opt.) | Appended when `expose_flag=True` to distinguish fallback from genuine uncertainty. |

**Bayes-optimal fusion rule**

Exact joint marginalisation over latent difficulty $H \in \{0, 1\}$ and availability $F \in \{0, 1\}$ using
the known quota design and observed scores (and `available` when exposed). When `fallible` outputs $0.5$
under fallback driven by difficulty, the posterior shrinks the confidence of `reference` toward $0.5$.

## Diagnostic Profile

<figure class="fb-figure" markdown="1">
  <img src="../figures/selective_fallback.png" alt="Selective Fallback diagnostic figure">
  <figcaption markdown="1">**Left:** When fallback depends on difficulty, observing 0.5 from the fallible model predicts a sharp drop in reference accuracy. **Middle:** Held-out Brier loss for the best single model selected on the fitting split, simple averaging, Top-N, Caruana selection, logistic stacking, gradient-boosted stacking, and the Bayes oracle. **Right:** Sweeping `fallback_rate` shows how each reference baseline tracks or diverges from the Bayes oracle. Evaluated on 1,024 fit / 1,024 test instances (seed 1729).</figcaption>
</figure>

| Method | Models used | Test Brier ↓ | Excess over Oracle |
| --- | ---: | ---: | ---: |
| Best single (fallible) | `1 / 2` | `0.2780` | `+0.0437` |
| Simple average | `2 / 2` | `0.2822` | `+0.0480` |
| Top-N (Brier) | `2 / 2` | `0.2822` | `+0.0480` |
| Caruana (Brier) | `2 / 2` | `0.2714` | `+0.0371` |
| Stacking LR | `2 / 2` | `0.2351` | `+0.0008` |
| Stacking GBDT | `2 / 2` | `0.2339` | `-0.0004` |
| Bayes oracle | `2 / 2` | `0.2343` | — |

## Controlled Interventions

Compare `mechanism="difficulty"` against `mechanism="random"` at fixed `fallback_rate=0.25`, then enable `expose_flag=True` to measure how much of the loss gap stems from conflating abstention with uncertainty.

```python
from fusionbench import evaluate_dataset, generate_dataset
from fusionbench.methods.averaging import SimpleAverage, TopN
from fusionbench.methods.stacking import StackingLR

baselines = [SimpleAverage(), TopN(metric="brier"), StackingLR(c_value=1.0)]

default_bank = generate_dataset("selective_fallback", n_per_split=1_024, seed=1729)
variant_bank = generate_dataset("selective_fallback", n_per_split=1_024, seed=1729, mechanism='random')

for label, ds in [("Default", default_bank), ("Random fallback control (mechanism='random')", variant_bank)]:
    res = evaluate_dataset(ds, baselines)
    print(f"=== {label} ===")
    print(res[["method", "fit_brier", "test_brier"]].to_string(index=False))
```

| Parameter | Default | Role | Effect |
| --- | --- | --- | --- |
| `mechanism` | `'difficulty'` | **Primary** | Fallback assignment rule — `"difficulty"` (concentrated on hard cases) or `"random"` (independent of difficulty). |
| `expose_flag` | `False` | **Primary** | When `True`, appends a binary column revealing whether the fallible model was available. |
| `fallback_rate` | `0.25` | **Primary** | Fraction of instances in [0, 1] on which the fallible model emits a neutral 0.5 fallback. |
| `hard_fraction` | `0.3` | Secondary | Fraction of instances marked as difficult, in [0, 1]. |
| `neutral_rate` | `0.2` | Secondary | Probability in [0, 1] that an available fallible model still outputs 0.5 due to genuine uncertainty. |

??? note "API reference & reproducibility details"
    - **Scenario ID:** `selective_fallback`
    - **Default tensor shape:** `(n_per_split, 2, 2)` · primary metric `brier`
    - **Column identifiers (`model_ids`):** `reference`, `fallible`
    - **Taxonomy tags:** group `context_routing` · Operational stress.
    - **Packaged offline reference:** `load_reference_dataset("selective_fallback")` (128 fit / 128 test rows, seed `1729`, archive `reference-v3` — see [Reference Provenance](../reference-provenance.md)).
    - **Implementation:** [fusionbench/scenarios/selective_fallback.py](https://github.com/damiankucharski/fusionbench/blob/main/fusionbench/scenarios/selective_fallback.py)

