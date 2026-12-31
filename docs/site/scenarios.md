# Scenario Catalog & Landscape

FusionBench comprises **36 standard scenarios** partitioned into **seven disjoint mechanism families**, complemented by **two configurable generators for votes and class confusions**. Every standard scenario ships with both a deterministic generator (with tunable intervention parameters) and a small packaged offline reference bank for implementation checks. See [Notation & Conventions](methodology.md#notation-conventions) for the shared mathematical symbols used across scenario cards.

## Benchmark Landscape at a Glance

The figure compares five baselines with the **Bayes oracle** on the default settings of all 36 standard scenarios. The oracle knows the generator and predicts from the same row of classifier outputs as the baselines. For example, on a row from an image, it sees the predictions for that pixel alone.

<figure class="fb-figure" markdown="1">
  <img src="../assets/benchmark_landscape.png" alt="FusionBench 36-scenario baseline landscape">
  <figcaption markdown="1">Test Brier loss summed across classes (lower is better), with 1,024 fitting and 1,024 test examples per scenario at seed 1729. A gap on one draw can suggest a comparison to repeat across seeds. The gap alone cannot identify its cause.</figcaption>
</figure>

The **Oracle** column describes the default settings. **Exact** means a formula or a finite sum. **Split exact** uses the law of each split separately, so the test reference can account for a shift unknown during fitting. **Numerical** means that the calculation includes one-dimensional integration. See [What the oracle knows](methodology.md#what-the-oracle-knows) for details.

---

## Evidence & Calibration

Tests probability aggregation and confidence recalibration under conditionally independent base models.

| Scenario | ID | Pool | Oracle | Core mechanism & primary intervention |
| --- | --- | --- | --- | --- |
| [Independent Committee](scenarios/committee.md) | `committee` | 10 binary | Exact | Independent calibrated models where summing log-odds outperforms averaging probabilities (`k`, `accuracy`). |
| [Logit Miscalibration](scenarios/miscalibration.md) | `miscalibration` | 6 binary | Exact | Heterogeneous log-odds temperature distortions preserving binary argmax (`temperature_range`). |
| [Multiclass Committee](scenarios/multiclass_committee.md) | `multiclass_committee` | 8 × 5-class | Exact | Symmetric multiclass independent evidence favouring multiplicative pooling in log space (`k`, `n_classes`). |
| [Threshold Asymmetry](scenarios/threshold_asymmetry.md) | `threshold_asymmetry` | 6 binary | Exact | Equal skill imbalanced detectors operating at shifted precision and recall points (`bias_spread`, `bias_shift`). |

## Pool Selection

Tests sparsity, distractor rejection, and resistance to selection overfitting on finite fitting sets.

| Scenario | ID | Pool | Oracle | Core mechanism & primary intervention |
| --- | --- | --- | --- | --- |
| [Deadweight Noise](scenarios/deadweight.md) | `deadweight` | 10 binary | Exact | Four informative models diluted by six noise members near 0.5 (`n_bad`). |
| [Needle in a Haystack](scenarios/needle.md) | `needle` | 100 binary | Exact | Three informative models buried inside 97 noise distractors (`n_bad`). |
| [Redundant Pool](scenarios/redundant_pool.md) | `redundant_pool` | 16 binary | Exact | Bayes-optimal anchor plus 15 redundant candidates, paired with a matched positive control (`positive_control`). |
| [Stratified Pool](scenarios/stratified_pool.md) | `stratified_pool` | 8 binary | Exact | Selection overfitting despite exact stratification by class and score amplitude (`specialization`). |
| [High Dimensional Multiclass](scenarios/high_dim_multiclass.md) | `high_dim_multiclass` | 16 × 9-class | Exact | Correlated 9-class models plus distractors triggering severe overfitting in dense multinomial stackers (`n_bad`, `corr`). |

## Error Dependence

Tests covariance awareness, noise suppression via negative weights, polarity faults, and confusion structure across classes.

| Scenario | ID | Pool | Oracle | Core mechanism & primary intervention |
| --- | --- | --- | --- | --- |
| [Saturated Pool](scenarios/saturated.md) | `saturated` | 6 × 4-class | Exact | Six strong multiclass models sharing 95% of logit noise, serving as a parsimony check (`corr`). |
| [Correlated Block](scenarios/correlated.md) | `correlated` | 10 binary | Exact | Eight models with correlated errors outvoting two independent models of equal marginal accuracy (`corr`). |
| [Calibrated Suppressor](scenarios/calibrated_suppressor.md) | `calibrated_suppressor` | 2 binary | Exact | Two calibrated models where noise correlation above $0.5$ makes the Bayes weight on the weaker model negative (`corr`). |
| [Polarity Fault](scenarios/polarity_fault.md) | `polarity_fault` | 7 binary | Exact | One 95%-accurate sensor with random sign flips requiring bounded log-odds (`fault_rate`). |
| [Similar Classes 3 ↔ 8](scenarios/similar_classes_38.md) | `similar_classes_38` | 3 × 10-class | Exact | Continuous predictions with shared or model-specific confusions that preserve each model's Brier loss (`deviation_mix`). |
| [Difficulty Linked Correlation](scenarios/difficulty_correlation.md) | `difficulty_correlation` | 6 binary | Exact | Independent easy rows mixed with strongly correlated hard rows, defeating all linear logit combiners (`hard_corr`, `hard_fraction`). |

## Structured Rules

Tests nonlinear, compositional, non-monotone, and threshold switching fusion rules that break linear combiners.

| Scenario | ID | Pool | Oracle | Core mechanism & primary intervention |
| --- | --- | --- | --- | --- |
| [Hard Veto](scenarios/hardveto.md) | `hardveto` | 6 binary | Exact | Conjunctive $Y = \text{presence} \land \text{safe}$ vetoing unsafe alarms (`decisive_fraction`). |
| [Hard Rescue](scenarios/hardrescue.md) | `hardrescue` | 6 binary | Exact | Disjunctive noisy-OR where any single active condition triggers $Y = 1$ (`decisive_fraction`). |
| [Weakest Link](scenarios/weakest_link.md) | `weakest_link` | 8 binary | Exact | Conjunction of $m$ conditions where one failed link breaks the entire chain (`m`). |
| [Two Pathways](scenarios/two_pathways.md) | `two_pathways` | 12 binary | Exact | Non-separable DNF $(A \land B) \lor (C \land D)$ (`decisive_fraction`, `accuracy`). |
| [Parity / XOR](scenarios/parity.md) | `parity` | 4 binary | Exact | Non-monotone $C_1 \oplus C_2$ defeating both linear and monotone operators (`second_accuracy`). |
| [Compound Gate](scenarios/compound.md) | `compound` | 9 binary | Exact | Nested rule $(\text{core} \lor \text{rescue}) \land \text{safe}$ (`decisive_fraction`). |
| [Far-from-Cutoff Switch](scenarios/native_switch.md) | `native_switch` | 6 binary | Exact | Selects whichever of two hidden operands lies farther from $27/64$ (`mixing`). |
| [Close-to-Cutoff Switch](scenarios/native_close_switch.md) | `native_close_switch` | 6 binary | Exact | Paired reversed switch selecting the operand closer to $37/64$ (`mixing`). |
| [Compositional Min-Max](scenarios/compositional_switch.md) | `compositional_switch` | 6 binary | Exact | Planted lattice $\max(\min(A,B), \min(C,D))$ paired with a matched logit control (`law`). |

## Context Routing

Tests conditional gating, rare regional specialists, and informative abstention.

| Scenario | ID | Pool | Oracle | Core mechanism & primary intervention |
| --- | --- | --- | --- | --- |
| [Gated Experts](scenarios/gated_experts.md) | `gated_experts` | 3 binary | Exact | Marginally uninformative selector routing between two regional specialists (`acc_select`). |
| [Rare Specialist](scenarios/rare_specialist.md) | `rare_specialist` | 3 binary | Exact | Specialist accurate on only 10% of cases with a noisy routing cue (`region_prevalence`, `cue_accuracy`). |
| [Selective Fallback](scenarios/selective_fallback.md) | `selective_fallback` | 2–3 binary | Exact | Neutral 0.5 output conflating abstention on hard cases with genuine uncertainty (`mechanism`, `expose_flag`). |
| [Class Specialist Pool](scenarios/class_specialist.md) | `class_specialist` | 8 × 6-class | Exact | Two moderate generalists paired with six dedicated class specialists defeating global ranking (`specialist_strength`). |

## Transfer & Shift

Tests robustness when shortcuts reverse, replicate into fragile majorities, or vanish under shift.

| Scenario | ID | Pool | Oracle | Core mechanism & primary intervention |
| --- | --- | --- | --- | --- |
| [Environment Shortcut](scenarios/environment_shortcut.md) | `environment_shortcut` | 2 binary | Split exact | Shortcut aligned in fitting environments that reverses at test time (`test_mix`). |
| [Cloned Shortcut](scenarios/cloned_shortcut.md) | `cloned_shortcut` | 8 binary | Split exact | Six cloned shortcut votes outvoting two stable models before reversing (`clone_probability`, `test_reversal_probability`). |
| [Rare Specialist & Shortcut Shift](scenarios/rare_shortcut_noise.md) | `rare_shortcut_noise` | 4 binary | Split exact | Combined shift: rare region growth, vanishing shortcut, model noise, and label noise (`shortcut_test`, `region_test`). |
| [Prior Shift](scenarios/prior_shift.md) | `prior_shift` | 6 binary | Split exact | Pure label shift moving prevalence from 50% to 10% while keeping class conditional likelihoods invariant (`test_prevalence`). |
| [Noisy Fitting Labels](scenarios/noisy_fit_labels.md) | `noisy_fit_labels` | 16 binary | Split exact | Informative models plus 12 distractors under 20% fitting label corruption and clean test evaluation (`fit_label_noise`). |

## Grouped Sampling

Tests effective sample size, clustered residuals, and scene specialisation when rows are not independent.

| Scenario | ID | Pool | Oracle | Core mechanism & primary intervention |
| --- | --- | --- | --- | --- |
| [Grouped Rare Event](scenarios/grouped_rare_event.md) | `grouped_rare_event` | 8 binary | Numerical | Rare events with scene-level errors and an occasional specialist (`scene_size`, `scene_error_share`). |
| [Shared Error Bloc](scenarios/shared_error_bloc.md) | `shared_error_bloc` | 8 binary | Numerical | Six equally accurate models share most of their noise while two have independent noise (`bloc_size`, `common_error_share`). |
| [Rare Scene Specialist](scenarios/rare_scene_specialist.md) | `rare_scene_specialist` | 8 binary | Numerical | One model reports the true event probability on 20% of scenes (`specialist_rate`). |

---

## Additional Configurable Generators

Both generators model three classifiers. Compare interventions within each generator at a fixed seed.
The [sampling laws](reference-provenance.md#optional-generators) differ between the two panels.
Each has a pointwise Bayes oracle and is available by ID. The 36-scenario aggregate excludes both.

| Scenario | ID | Pool | Oracle | What changes |
| --- | --- | --- | --- | --- |
| [Multiclass Panel & Voting](scenarios/multiclass_provider_panel.md) | `multiclass_provider_panel` | 3 × $C$-class | Exact | Compare continuous probabilities with frequencies from a finite number of votes. |
| [Shared Confusion Panel](scenarios/shared_confusion_panel.md) | `shared_confusion_panel` | 3 × $C$-class | Exact | Choose which classes get confused while preserving each model's Brier loss per row. |
