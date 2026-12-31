# Diagnostic Methodology

Evaluating ensemble fusion exclusively on real-world benchmarks tells you *which* method achieved the lowest test loss on a given dataset, but rarely tells you *why*. When a learned combiner loses to simple averaging — or beats it by a narrow margin — four distinct effects are tangled together:

1. **Irreducible Bayes noise** inherent in the predictions of the base models.
2. **Expressivity gap** — whether the hypothesis class of the combiner can represent the optimal fusion rule.
3. **Search gap** — whether the learning or evolutionary procedure discovers a near-optimal rule within its budget.
4. **Selection and transfer gap** — whether the rule chosen on finite fitting data generalises to fresh instances, scenes, or shifted deployment distributions.

FusionBench is designed as a controlled laboratory to pull these four components apart.

## Notation & Conventions

The following notation is used consistently across all scenario cards and evaluation guides:

| Symbol | Meaning |
| --- | --- |
| $M$ (or $K$) | Number of base models in the ensemble pool ($K$ is used when matching the generator parameter `k`). |
| $C$ | Number of target classes ($C = 2$ for binary classification). |
| $Y \in \{0, \dots, C-1\}$ | Ground truth class label; $\mathbf{y} \in \{0,1\}^C$ denotes its one-hot vector, with $y_c = \mathbb{1}[Y = c]$. |
| $\mathbf{p}_m \in \Delta^{C-1}$ | Predicted class-probability vector of base model $m$, where $\Delta^{C-1} = \{\mathbf{p} \in [0,1]^C : \sum_{c=0}^{C-1} p_c = 1\}$. In binary scenarios, $p_m = p_{m,1}$ denotes the predicted probability of class $1$. |
| $\mathbf{p} = (\mathbf{p}_1, \dots, \mathbf{p}_M)$ | Full collection of base model predictions for one instance. |
| $q^\star(\mathbf{p})$ | Pointwise Bayes posterior, $q^\star_c(\mathbf{p}) = \Pr(Y = c \mid \mathbf{p}_1, \dots, \mathbf{p}_M)$. |
| $\sigma(z), \; \operatorname{logit}(p)$ | Logistic sigmoid $\sigma(z) = (1 + e^{-z})^{-1}$ and log-odds $\operatorname{logit}(p) = \log\!\frac{p}{1-p}$. |
| $\Phi^{-1}(a)$ | Inverse standard normal cumulative distribution function (quantile of $\mathcal{N}(0, 1)$ at probability $a$). |
| $\mathbb{1}[\cdot], \; \mathbf{e}_c, \; I_C$ | Indicator function ($1$ if true, $0$ otherwise), standard basis vector for class $c$, and $C \times C$ identity matrix. |

## What the oracle knows

The oracle knows the generator parameters for the split. Given one row of classifier predictions, it computes the probability of each label. A learned rule has to estimate the relationship from fitting data. Under distribution shift, the test oracle also knows the new distribution. Its performance can therefore be out of reach for a rule fitted on the source alone.

Consider [Grouped Rare Event](scenarios/grouped_rare_event.md). A hidden signal $\xi$ determines how likely a pixel is to contain the target. The models observe noisy versions of that signal. Two probabilities answer different questions:

- The `posterior` field in the dictionary returned by `sample()` gives $\sigma(1.8\,\xi)$ for the signal that generated the label. This lets you inspect the simulator.
- The **oracle** averages that event probability over signals and specialist states consistent with the observed predictions. It receives no scene ID, activity flag or predictions for neighbouring pixels. A method that uses other rows in the image has more information and needs a different reference.

The three grouped scenarios use Gaussian conditioning and Gauss–Hermite quadrature. Where integration is needed, the implementation doubles the number of nodes from 16 up to 256, checking whether successive probability estimates agree to $10^{-12}$ in absolute terms. This checks convergence without providing a rigorous bound on the error. A split can have no oracle if probabilities saturate at zero or one, the calculation becomes numerically unstable or the check fails.

The [Shared Confusion Panel](scenarios/shared_confusion_panel.md) and its [3 ↔ 8 preset](scenarios/similar_classes_38.md) sum over the possible original orders of the continuous scores. When a model can leave its scores untouched, the likelihood includes that possibility as well as a swap whose source and destination coincide.

In the [voting panel](scenarios/multiclass_provider_panel.md), the first model reports continuous probabilities. Each of the other models can report its probability vector or sample votes from it. Given the count report, the oracle integrates out the vector using a Dirichlet–multinomial likelihood. Reading the vector from the simulator would give the oracle information unavailable to the fusion method.

### What counts as an observation?

In [Committee](scenarios/committee.md), the detector clips its probability to $[10^{-6},1-10^{-6}]$. Seeing the lower endpoint means that the underlying measurement fell anywhere in a tail. The oracle uses the ratio of the two tail probabilities. With three detectors of accuracy 0.95 and positive scores $(0.000001,0.999998,0.7)$, summing raw logits gives 0.5385. The conditional probability is 0.3581. A small change to one extreme report can matter when the other reports give strong evidence in the opposite direction.

The design also matters. In [Selective Fallback](scenarios/selective_fallback.md) the number of hidden reports is a rounded quota. When recalculating the oracle on a slice, use the original split size as `bank_size`. In [Stratified Pool](scenarios/stratified_pool.md), quotas make labels dependent across rows. The oracle for one row does not use other test reports to infer which quota positions remain.

A subgroup score can answer a different question. For example, the `decisive` subset in [Hard Veto](scenarios/hardveto.md) consists entirely of negative cases. The subgroup's `oracle_test_brier` scores the ordinary posterior on those rows. A rule told in advance that every example belongs to this subgroup could always predict zero and achieve zero loss. Treat such scores as diagnostics of the population rule on a subset.

## Excess Risk Decomposition

FusionBench uses **Brier loss summed across all classes** as its primary proper scoring rule across all cards and aggregate tables:

$$
\mathcal{L}_{\text{Brier}}(\hat{\mathbf{p}}, \mathbf{y}) = \frac{1}{N} \sum_{i=1}^{N} \sum_{c=0}^{C-1} \bigl(\hat{p}_{i,c} - \mathbb{1}[y_i = c]\bigr)^2.
$$

For binary classification ($C = 2$), both class channels enter symmetrically, so $\mathcal{L}_{\text{Brier}}$ equals twice the mean squared error of the positive class. Comparing raw losses across tasks still requires care. A uniform forecast incurs loss $1-1/C$, which depends on the number of classes.

For a fixed fusion rule $\hat{f}$ applied to a fresh row, the expected Brier loss separates into irreducible uncertainty given that row and **excess Brier risk**:

$$
\mathbb{E}\bigl[\mathcal{L}_{\text{Brier}}(\hat{f}(\mathbf{p}), \mathbf{y})\bigr]
= \underbrace{\mathbb{E}\bigl[\mathcal{L}_{\text{Brier}}(q^\star(\mathbf{p}), \mathbf{y})\bigr]}_{\text{Irreducible Bayes risk}}
\;+\;
\underbrace{\mathbb{E}\bigl[\|\hat{f}(\mathbf{p}) - q^\star(\mathbf{p})\|_2^2\bigr]}_{\text{Excess fusion risk}}.
$$

The cross term vanishes because $\mathbb{E}[\mathbf{y}\mid\mathbf{p}]=q^\star(\mathbf p)$. This calculation concerns expected loss. A fitted rule can score better than the oracle against the realised labels of a small test set. On the scenario cards, “Excess over Oracle” is the difference between two Brier scores computed on the same realised labels. The mean squared distance to the oracle, reported separately as `test_expected_excess_brier`, is always nonnegative. See [Scoring metrics](evaluation.md#scoring-metrics-inference-sparsity) for the corresponding output columns.

## Separating Failure Modes in Practice

A controlled diagnostic workflow moves through four stages, each mapped to specific families in FusionBench:

```mermaid
flowchart LR
    A["1. Expressivity\nCan the model family\nrepresent q*(p)?"] --> B["2. Search & Discovery\nDoes the optimiser find\nthe rule within budget?"]
    B --> C["3. Selection on Finite Data\nDoes validation pick\nthe right candidate?"]
    C --> D["4. Deployment Transfer\nDoes the chosen rule\nsurvive shift & grouping?"]
```

### 1. Probing Expressivity Limits
Before tuning an optimiser, verify whether the hypothesis class can represent the target interaction at all:

- **Linear and additive combiners** depend on their inputs. Logistic regression on detector log likelihood ratios can represent their sum. Ordinary log odds coincide with those inputs only between the clipping limits. Compare both on `committee` before interpreting a gap as an optimisation problem.
- **Nonnegative and monotone combiners** (such as probability averages, simplex weights, and monotone `min`/`max` lattices) cannot solve `calibrated_suppressor` (which requires a negative weight once the noise correlation exceeds $0.5$) or `parity` (which is non-monotone).
- **Class-specific evidence.** A weighted mean with one fixed weight per model cannot transfer a contribution from class 8 directly to class 3. In `similar_classes_38`, compare it with a stacker that can learn from every class score. Changing where the wrong scores land can still change the loss of the mean.

### 2. Isolating Search vs. Representation
Start with a known rule expressible by the method under test. Score it under the same fitting objective and constraints as the candidates returned by search. If search consistently misses this attainable score, vary the search budget. A gap to the population oracle alone is inconclusive, since fitting on a finite sample can favour a different rule.

- Planted operator scenarios (`native_switch`, `native_close_switch`, `compositional_switch`) expose the exact threshold or composition rule among anonymous distractors, letting you measure whether mutation, crossover, or local parameter search actually discovers and retains the target structure at a fixed evaluation budget.
- Compare against a matched additive control on identical inputs (`mixing=1.0` or `law="logit"`) to check whether a modification helps on the planted structure at the expense of performance on linear laws.

### 3. Auditing Selection and Overfitting on Finite Data
Even when an algorithm discovers a strong candidate, finite fitting sets can cause **selection overfitting** (*the optimiser's curse*):

- `redundant_pool` pairs a null arm (where one anchor is already Bayes-optimal among 15 distractors) with a matched positive control (`positive_control=True`). A selection criterion that stays conservative on the null arm must also retain power to adopt the genuinely informative candidate on the positive arm.
- `needle` scales distractor count to 97 of 100 models, exposing unregularised dense stacking.
- `stratified_pool` holds both splits perfectly balanced and identically distributed, demonstrating that expressive search can still lose to simple averaging purely through estimation variance when specialisation is weak.
- In `grouped_rare_event` and `rare_scene_specialist`, increasing `scene_size` at fixed row count reduces the number of independent scenes. Compare the variation in selected models and test loss across seeds. The single-row oracle stays the same as a function of its inputs.

### 4. Stress-Testing Deployment Transfer
A rule that dominates in distribution can fail severely when deployment conditions change:

- `environment_shortcut` and `cloned_shortcut` isolate spurious models that look strongest during fitting (or form a cloned majority of 6 against 2) before inverting at test time.
- `rare_shortcut_noise` allows independent factorial activation of rare region expansion, shortcut disappearance, base model noise, and noise on training labels, pinpointing which shift factor breaks a given regulariser or screening rule.

## Paired Evaluation Principles

To ensure every reported improvement reflects a genuine methodological effect rather than seed luck:

1. **Hold data splits and base predictions fixed** across all compared methods and baselines (`SimpleAverage`, `TopN`, `StackingLR`).
2. **Use fresh seeds for inference.** Packaged offline reference banks are meant for unit checks and exact implementation verification; repeated draws across fresh seeds from `generate_dataset` are required for statistical comparisons and paired confidence intervals.
3. **Preserve scene boundaries.** In grouped scenarios (`grouped_rare_event`, `shared_error_bloc`, `rare_scene_specialist`), keep all rows sharing a `scene_id` together during internal validation splits or bootstrap resampling.
4. **Report family breakdowns alongside aggregates.** A single macro average can mask regressions on linear or shift scenarios behind gains on structured rules; always inspect mechanism family breakdowns using the [Taxonomy & Scoring](scoring.md) utilities.
