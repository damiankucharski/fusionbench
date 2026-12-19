# Noisy Fitting Labels

<div class="fb-meta-strip">
  <span class="fb-badge fb-badge--id">noisy_fit_labels</span>
  <span class="fb-badge">Transfer & Shift</span>
  <span class="fb-badge">16 base models · Binary (2 classes)</span>
  <span class="fb-badge fb-badge--oracle">Exact Bayes oracle</span>
</div>

<p class="fb-lead" markdown="1">Four informative binary models mixed with twelve distractors under 20% fitting label corruption and clean test evaluation.</p>

Isolates robustness to noisy annotations on the fitting split (such as imperfect validation masks in remote sensing or medical segmentation). Four calibrated models observe the true binary label while twelve noise models emit uninformative predictions; 20% of observed labels on the fitting split are flipped symmetrically while test labels remain clean. High capacity combiners (such as boosted trees) memorize corrupted fitting rows through the twelve distractors, creating large gaps between low noisy fit loss and elevated clean test loss, whereas parsimonious selection rules stay anchored to the four informative members.

## Generative Model & Bayes Oracle

In each split, draw clean labels $Y_{\text{clean}} \sim \operatorname{Bernoulli}(0.5)$ and signal strength $s = \Phi^{-1}(\text{accuracy})$. The $n_{\text{good}} = 4$ informative models draw independent scores $t_m = (2 Y_{\text{clean}} - 1)s + \varepsilon_m$ and report $p_m(1) = \sigma(2 s t_m)$. The $n_{\text{bad}} = 12$ distractors draw independent logits $\ell_j \sim \mathcal{N}(0, 0.6^2)$ and report $p_j(1) = \sigma(\ell_j)$. Observed labels $Y$ flip $Y_{\text{clean}}$ independently with probability $\eta_{\text{split}}$ (`fit_label_noise` $= 0.20$ on fit, `test_label_noise` $= 0.0$ on test).

| Model columns | Role in the ensemble pool |
| --- | --- |
| `good_0` … `good_3` | Four independent calibrated binary models ($80\%$ accuracy on clean labels). |
| `noise_0` … `noise_11` | Twelve uninformative distractors providing spurious degrees of freedom for memorising flipped fitting labels. |

**Bayes-optimal fusion rule**

Let $q_{\text{clean}}(\mathbf{p}) = \sigma\!\left(\sum_{m=0}^{n_{\text{good}}-1} \operatorname{logit}(p_m(1))\right)$ denote the exact clean posterior over the four informative models. Under symmetric label flip rate $\eta_{\text{split}}$, the exact split posterior for the observed label is

$$
q^\star_{\text{split}}(\mathbf{p}) = (1 - \eta_{\text{split}})\, q_{\text{clean}}(\mathbf{p}) + \eta_{\text{split}}\,\bigl(1 - q_{\text{clean}}(\mathbf{p})\bigr).
$$

## Diagnostic Profile

<figure class="fb-figure" markdown="1">
  <img src="../figures/noisy_fit_labels.png" alt="Noisy Fitting Labels diagnostic figure">
  <figcaption markdown="1">**Left:** Empirical fit oracle loss is a finite sample reference, not a hard memorization boundary: a fixed rule can sit slightly left by chance. Large gaps between low noisy fit loss and elevated clean test loss (such as GBDT) indicate fitting corrupted labels; use clean test risk and expected excess Brier for proper comparison. **Middle:** Hollow circles show fit Brier and filled circles show test Brier for each baseline and the split Bayes oracle, exposing reversal between training and test. **Right:** Sweeping `fit_label_noise` shows how each reference baseline tracks or diverges from the Bayes oracle. Evaluated on 1,024 fit / 1,024 test instances (seed 1729).</figcaption>
</figure>

| Method | Models used | Fit Brier ↓ | Test Brier ↓ | Shift Δ (Test − Fit) |
| --- | ---: | ---: | ---: | ---: |
| Best single (good_3) | `1 / 16` | `0.4451` | `0.2774` | `-0.1677` |
| Simple average | `16 / 16` | `0.4422` | `0.4004` | `-0.0417` |
| Top-N (Brier) | `4 / 16` | `0.3654` | `0.1802` | `-0.1853` |
| Caruana (Brier) | `5 / 16` | `0.3633` | `0.1929` | `-0.1704` |
| Stacking LR | `16 / 16` | `0.3540` | `0.1773` | `-0.1767` |
| Stacking GBDT | `16 / 16` | `0.2669` | `0.1857` | `-0.0812` |
| Bayes oracle | `4 / 16` | `0.3497` | `0.0641` | `-0.2856` |

## Controlled Interventions

Set `fit_label_noise=0.0` as the clean fitting control, then increase `fit_label_noise` toward `0.35` to compare noisy fit loss against clean test risk and expected excess Brier. Finite sample variation can place a fixed rule slightly below the empirical fit oracle, so judge memorization using held out clean risk and known flips rather than the empirical fit gap alone.

```python
from fusionbench import evaluate_dataset, generate_dataset
from fusionbench.methods.averaging import SimpleAverage, TopN
from fusionbench.methods.stacking import StackingLR

baselines = [SimpleAverage(), TopN(metric="brier"), StackingLR(c_value=1.0)]

default_bank = generate_dataset("noisy_fit_labels", n_per_split=1_024, seed=1729)
variant_bank = generate_dataset("noisy_fit_labels", n_per_split=1_024, seed=1729, fit_label_noise=0.0)

for label, ds in [("Default", default_bank), ("Clean fitting labels (fit_label_noise=0.0)", variant_bank)]:
    res = evaluate_dataset(ds, baselines)
    print(f"=== {label} ===")
    print(res[["method", "fit_brier", "test_brier"]].to_string(index=False))
```

| Parameter | Default | Role | Effect |
| --- | --- | --- | --- |
| `fit_label_noise` | `0.2` | **Primary** | Symmetric probability in [0, 0.5) of flipping binary labels on the fitting split. |
| `n_bad` | `12` | **Primary** | Number of uninformative noise models concentrated near 0.5. |
| `accuracy` | `0.8` | **Primary** | Target classification accuracy of each base detector on the binary condition it observes. |
| `n_good` | `4` | Secondary | Number of informative base models observing the target label. |
| `test_label_noise` | `0.0` | Secondary | Symmetric probability in [0, 0.5) of flipping binary labels on the held-out test split. |

??? note "API reference & reproducibility details"
    - **Scenario ID:** `noisy_fit_labels`
    - **Default tensor shape:** `(n_per_split, 16, 2)` · primary metric `brier`
    - **Column identifiers (`model_ids`):** `good_0`, `good_1`, `good_2`, `good_3`, `noise_0`, `noise_1`, `noise_2`, `noise_3`, …, `noise_11`
    - **Taxonomy tags:** group `transfer_shift` · Operational stress.
    - **Packaged offline reference:** `load_reference_dataset("noisy_fit_labels")` (128 fit / 128 test rows, seed `1729`, archive `reference-v8` — see [Reference Provenance](../reference-provenance.md)).
    - **Implementation:** [fusionbench/scenarios/noisy_fit_labels.py](https://github.com/damiankucharski/fusionbench/blob/main/fusionbench/scenarios/noisy_fit_labels.py)

