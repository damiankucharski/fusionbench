# Rare Specialist & Shortcut Shift

<div class="fb-meta-strip">
  <span class="fb-badge fb-badge--id">rare_shortcut_noise</span>
  <span class="fb-badge">Transfer & Shift</span>
  <span class="fb-badge">4 base models · Binary (2 classes)</span>
  <span class="fb-badge fb-badge--oracle">Exact Bayes oracle</span>
</div>

<p class="fb-lead" markdown="1">Deployment shift combining rare region growth, a vanishing shortcut, model noise, and label noise.</p>

A factorial stress test separating four realistic causes of transfer failure inside a compact discrete pool with 16 possible vote patterns. At defaults, the specialist region expands tenfold from fit (5%) to test (50%), an initially 90%-accurate shortcut degrades into random noise on test instances, and the generalist and specialist suffer 20% deployment vote flips. Methods that rely on the shortcut collapse on the test split even when they appear strong on training rows.

## Generative Model & Bayes Oracle

Four binary vote columns (`generalist`, `specialist`, `routing_cue`, `shortcut`) over $2^4 = 16$ discrete patterns, with independent fit and test controls for region prevalence ($\pi_{\text{fit}} = 0.05 \to \pi_{\text{test}} = 0.50$), shortcut activity ($1.0 \to 0.0$, where active means $90\%$ accurate and inactive means $50\%$), symmetric vote flip noise on the generalist and specialist ($\eta_{\text{fit}} = 0.0 \to \eta_{\text{test}} = 0.20$), and symmetric noise on the observed labels ($0.0 \to 0.0$). The routing cue identifies the specialist region cleanly, and the specialist reaches $95\%$ clean accuracy inside its region.

| Model columns | Role in the ensemble pool |
| --- | --- |
| `generalist` | Baseline classifier ($75\%$ clean accuracy; subject to deployment noise $\eta_{\text{test}} = 0.20$). |
| `specialist` | Expert ($95\%$ clean accuracy inside the active region, random outside; grows from $5\%$ to $50\%$ at test). |
| `routing_cue` | Exact indicator of the specialist region. |
| `shortcut` | Strong training shortcut ($90\%$ active in fit) that degrades to pure chance at test. |

**Bayes-optimal fusion rule**

Exact enumeration over all 16 vote patterns using the configured parameters of each split (including label
noise), exposed via `support(split)` as well as `fit_oracle` and `test_oracle`.

## Diagnostic Profile

<figure class="fb-figure" markdown="1">
  <img src="../figures/rare_shortcut_noise.png" alt="Rare Specialist & Shortcut Shift diagnostic figure">
  <figcaption markdown="1">**Left:** Slopegraph of individual Brier loss from fit to test exposes which base models invert under deployment shift. **Middle:** Hollow circles show fit Brier and filled circles show test Brier for each baseline and the split Bayes oracle, exposing reversal between training and test. **Right:** Sweeping `shortcut_test` shows how each reference baseline tracks or diverges from the Bayes oracle. Evaluated on 1,024 fit / 1,024 test instances (seed 1729).</figcaption>
</figure>

| Method | Models used | Fit Brier ↓ | Test Brier ↓ | Shift Δ (Test − Fit) |
| --- | ---: | ---: | ---: | ---: |
| Best single (shortcut) | `1 / 4` | `0.1591` | `0.8419` | `+0.6828` |
| Simple average | `4 / 4` | `0.3171` | `0.4755` | `+0.1584` |
| Top-N (Brier) | `1 / 4` | `0.1591` | `0.8419` | `+0.6828` |
| Caruana (Brier) | `2 / 4` | `0.1561` | `0.7645` | `+0.6084` |
| Stacking LR | `4 / 4` | `0.1454` | `0.7594` | `+0.6140` |
| Stacking GBDT | `4 / 4` | `0.1448` | `0.7462` | `+0.6014` |
| Bayes oracle | `4 / 4` | `0.1417` | `0.3893` | `+0.2476` |

## Controlled Interventions

Begin with matched fit and test settings, then activate `region_test`, `shortcut_test`, `provider_noise_test`, and `label_noise_fit` one axis at a time (or in a full $2^3$ factorial) to attribute transfer loss to each individual shift mechanism.

```python
from fusionbench import evaluate_dataset, generate_dataset
from fusionbench.methods.averaging import SimpleAverage, TopN
from fusionbench.methods.stacking import StackingLR

baselines = [SimpleAverage(), TopN(metric="brier"), StackingLR(c_value=1.0)]

default_bank = generate_dataset("rare_shortcut_noise", n_per_split=1_024, seed=1729)
variant_bank = generate_dataset("rare_shortcut_noise", n_per_split=1_024, seed=1729, region_test=0.05, shortcut_test=1.0, provider_noise_test=0.0)

for label, ds in [("Default", default_bank), ("Stationary control (matched fit and test)", variant_bank)]:
    res = evaluate_dataset(ds, baselines)
    print(f"=== {label} ===")
    print(res[["method", "fit_brier", "test_brier"]].to_string(index=False))
```

| Parameter | Default | Role | Effect |
| --- | --- | --- | --- |
| `shortcut_test` | `0.0` | **Primary** | Probability in [0, 1] that the shortcut is active in the test split. |
| `region_test` | `0.5` | **Primary** | Prevalence of the specialist region in the test split, in [0, 1]. |
| `provider_noise_test` | `0.2` | **Primary** | Probability in [0, 1] of independently flipping generalist and specialist votes in the test split. |
| `label_noise_fit` | `0.0` | **Primary** | Symmetric probability in [0, 1] of flipping the observed label after generating base predictions in the fitting split. |
| `region_fit` | `0.05` | Secondary | Prevalence of the specialist region in the fitting split, in [0, 1]. |
| `shortcut_fit` | `1.0` | Secondary | Probability in [0, 1] that the shortcut is active (90% accurate) in the fitting split; otherwise random. |
| `provider_noise_fit` | `0.0` | Secondary | Probability in [0, 1] of independently flipping generalist and specialist votes in the fitting split. |
| `label_noise_test` | `0.0` | Secondary | Symmetric probability in [0, 1] of flipping the observed label in the test split. |

??? note "API reference & reproducibility details"
    - **Scenario ID:** `rare_shortcut_noise`
    - **Default tensor shape:** `(n_per_split, 4, 2)` · primary metric `brier`
    - **Column identifiers (`model_ids`):** `generalist`, `specialist`, `routing_cue`, `shortcut`
    - **Taxonomy tags:** group `transfer_shift` · Operational stress.
    - **Packaged offline reference:** `load_reference_dataset("rare_shortcut_noise")` (128 fit / 128 test rows, seed `1729`, archive `reference-v5` — see [Reference Provenance](../reference-provenance.md)).
    - **Implementation:** [fusionbench/scenarios/rare_shortcut_noise.py](https://github.com/damiankucharski/fusionbench/blob/main/fusionbench/scenarios/rare_shortcut_noise.py)

