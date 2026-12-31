# Multiclass Panel & Voting

<div class="fb-meta-strip">
  <span class="fb-badge fb-badge--id">multiclass_provider_panel</span>
  <span class="fb-badge">Additional Generator</span>
  <span class="fb-badge">3 base models · Multiclass (10 classes)</span>
  <span class="fb-badge fb-badge--oracle">Exact Bayes oracle</span>
</div>

<p class="fb-lead" markdown="1">What does a zero mean when a classifier reports seven votes for ten classes?</p>

At least three classes must get zero votes, even if the classifier assigns positive probability
to every class. A combiner that multiplies probabilities can then rule out the correct answer.
Compare the same predictions before and after voting to measure how much information was lost
and how sensitive the fusion rule is to zeros.

## Generative Model & Bayes Oracle

Draw a uniform label $y$ and a difficulty flag $h$ with probability `hard_fraction` of being hard.
Each classifier starts with the **same** vector of independent standard normal scores, one per class.
On the correct class, model $j$ adds `separation` times its strength, scaled by `hard_scale` on
hard rows. On those rows it also adds `confusion_bias` to class
$(y+1+(j\bmod(C-1)))\bmod C$. Denote these additions by $m_j(y,h)$.
Divide the scores by the model's temperature and apply softmax to obtain $p_j$.

Model 0 reports $p_0$. Models 1 and 2 each draw a private vector
$r_j\sim\mathrm{Dirichlet}(\frac12\mathbf{1}+\kappa p_j)$, where $\kappa$ is `concentration`.
The half unit in each class keeps all shape parameters positive and pulls the mean toward uniform.
A model with $v_j>0$ votes reports the frequencies of $v_j$ independent draws from $r_j$.
With $v_j=0$ it reports $r_j$ itself. With `concentration=None` both models vote directly from $p_j$.

| Model columns | Role in the ensemble pool |
| --- | --- |
| `provider_0` | Continuous probabilities. This model anchors the shared scores. |
| `provider_1` | 31 votes by default. Possible reports include 0, 1/31 and 2/31. |
| `provider_2` | 7 votes by default. A single vote changes a reported probability by 1/7. |

**Bayes-optimal fusion rule**

For each candidate $(y,h)$, the first report determines the shared noise up to an additive constant.
Write $P$ for subtraction of the class mean. The centered noise is
$u=P(T_0\log p_0-m_0(y,h))$. Its likelihood is proportional to $\exp(-\|u\|^2/2)$.
Reconstruct $p_j=\mathrm{softmax}((u+m_j(y,h))/T_j)$ for the other models.

Multiply the first likelihood by the two report likelihoods. For a continuous vector use the
Dirichlet density. For counts $n$ and $\alpha=\frac12\mathbf{1}+\kappa p_j$, the
Dirichlet–multinomial likelihood is proportional to
$\prod_c\Gamma(\alpha_c+n_c)/\Gamma(\alpha_c)$. A zero count contributes a factor of one.
Direct voting uses the multinomial likelihood instead. Average over difficulty using its prior
and normalize across labels. The oracle sees neither the private draws behind the votes nor
the difficulty flag.

## Diagnostic Profile

<figure class="fb-figure" markdown="1">
  <img src="../figures/multiclass_provider_panel.png" alt="Multiclass Panel & Voting diagnostic figure">
  <figcaption markdown="1">**Left:** Each bar counts zeros among all ten class scores on every test row. A class can receive no votes even if it is the correct answer. **Middle:** Held-out Brier loss for the best single model selected on the fitting split, simple averaging, Top-N, Caruana selection, logistic stacking, gradient-boosted stacking, and the Bayes oracle. **Right:** Sweeping `separation` shows how each reference baseline tracks or diverges from the Bayes oracle. Evaluated on 1,024 fit / 1,024 test instances (seed 1729).</figcaption>
</figure>

| Method | Models used | Test Brier ↓ | Excess over Oracle |
| --- | ---: | ---: | ---: |
| Best single (provider_1) | `1 / 3` | `0.0871` | `+0.0781` |
| Simple average | `3 / 3` | `0.0871` | `+0.0781` |
| Top-N (Brier) | `3 / 3` | `0.0871` | `+0.0781` |
| Caruana (Brier) | `3 / 3` | `0.0836` | `+0.0746` |
| Stacking LR | `3 / 3` | `0.0324` | `+0.0234` |
| Stacking GBDT | `3 / 3` | `0.0258` | `+0.0168` |
| Bayes oracle | `3 / 3` | `0.0090` | — |

## Controlled Interventions

Hold the seed fixed and change only `votes`. The two datasets below share the private vectors.
A particular fusion method can improve after voting even though sampling votes cannot improve
the population Bayes risk. If the log pool changes rank, repeat with an explicit smoothing
rule and report how you treated zeros.

For a negative control set `strengths=(1, 1, 1)` and `confusion_bias=0`. Conditional on the
first report, neither voter then supplies extra information about the class.

```python
from fusionbench import evaluate_dataset, generate_dataset
from fusionbench.methods.averaging import SimpleAverage, TopN
from fusionbench.methods.stacking import StackingLR

baselines = [SimpleAverage(), TopN(metric="brier"), StackingLR(c_value=1.0)]

default_bank = generate_dataset("multiclass_provider_panel", n_per_split=1_024, seed=1729)
variant_bank = generate_dataset("multiclass_provider_panel", n_per_split=1_024, seed=1729, votes=[0, 0])

for label, ds in [("Default", default_bank), ("Continuous reports", variant_bank)]:
    res = evaluate_dataset(ds, baselines)
    print(f"=== {label} ===")
    print(res[["method", "fit_brier", "test_brier"]].to_string(index=False))
```

| Parameter | Default | Role | Effect |
| --- | --- | --- | --- |
| `votes` | `(31, 7)` | **Primary** | Vote counts for models 1 and 2 (integers from 0 to $2^{23}$). A zero requests the continuous probability vector. |
| `concentration` | `64.0` | **Primary** | Nonnegative weight of the model scores in the Dirichlet parameters. For continuous channels use at most 100,000. With two positive vote counts, `None` skips the private draw. |
| `separation` | `6.0` | **Primary** | Base logit separation added to the true class before applying difficulty and model strength multipliers. |
| `n_classes` | `10` | Secondary | Number of target classes (integer ≥ 3). |
| `hard_fraction` | `0.15` | Secondary | Fraction of instances marked as difficult, in [0, 1]. |
| `hard_scale` | `0.55` | Secondary | Multiplier in [0, 1] attenuating class separation on difficult instances. |
| `strengths` | `(1.0, 0.9, 0.8)` | Secondary | Three nonnegative signal strength multipliers, one for each base model. |
| `temperatures` | `(1.5, 1.0, 0.75)` | Secondary | Three positive softmax temperature divisors, one for each base model. |
| `confusion_bias` | `0.0` | Secondary | Nonnegative logit boost added to a wrong class specific to each model on difficult instances. |

??? note "API reference & reproducibility details"
    - **Scenario ID:** `multiclass_provider_panel`
    - **Default tensor shape:** `(n_per_split, 3, 10)` · primary metric `brier`
    - **Column identifiers (`model_ids`):** `provider_0`, `provider_1`, `provider_2`
    - **Taxonomy tags:** Additional configurable generator.
    - **Availability:** Registered generator loaded by explicit ID via `generate_dataset` (not part of the fixed 36-scenario aggregate suite).
    - **Implementation:** [fusionbench/scenarios/multiclass_provider_panel.py](https://github.com/damiankucharski/fusionbench/blob/main/fusionbench/scenarios/multiclass_provider_panel.py)

