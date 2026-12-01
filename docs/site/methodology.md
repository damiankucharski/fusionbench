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
| $q^\star(\mathbf{p})$ | Exact Bayes-optimal fusion posterior, $q^\star_c(\mathbf{p}) = \Pr(Y = c \mid \mathbf{p}_1, \dots, \mathbf{p}_M)$. |
| $\sigma(z), \; \operatorname{logit}(p)$ | Logistic sigmoid $\sigma(z) = (1 + e^{-z})^{-1}$ and log-odds $\operatorname{logit}(p) = \log\!\frac{p}{1-p}$. |
| $\Phi^{-1}(a)$ | Inverse standard normal cumulative distribution function (quantile of $\mathcal{N}(0, 1)$ at probability $a$). |
| $\mathbb{1}[\cdot], \; \mathbf{e}_c, \; I_C$ | Indicator function ($1$ if true, $0$ otherwise), standard basis vector for class $c$, and $C \times C$ identity matrix. |

## Excess Risk Decomposition

FusionBench uses **Brier loss summed across all classes** as its primary proper scoring rule across all cards and aggregate tables:

$$
\mathcal{L}_{\text{Brier}}(\hat{\mathbf{p}}, \mathbf{y}) = \frac{1}{N} \sum_{i=1}^{N} \sum_{c=0}^{C-1} \bigl(\hat{p}_{i,c} - \mathbb{1}[y_i = c]\bigr)^2.
$$

For binary classification ($C = 2$), both class channels enter symmetrically, so $\mathcal{L}_{\text{Brier}}$ equals twice the squared error of the positive class. Some scenarios additionally declare `log_loss` or `macro_f1` as their task-specific primary metric in metadata; reporting class-summed Brier uniformly across the catalog keeps binary and multiclass losses directly comparable.

Whenever a scenario defines a tractable joint distribution over $(\mathbf{p}, Y)$, the generator computes the exact Bayes-optimal posterior $q^\star(\mathbf{p})$. Because Brier loss is strictly proper, the expected test risk of any learned fusion rule $\hat{f}$ decomposes cleanly into irreducible uncertainty plus **excess Brier risk**:

$$
\mathbb{E}\bigl[\mathcal{L}_{\text{Brier}}(\hat{f}(\mathbf{p}), \mathbf{y})\bigr]
= \underbrace{\mathbb{E}\bigl[\mathcal{L}_{\text{Brier}}(q^\star(\mathbf{p}), \mathbf{y})\bigr]}_{\text{Irreducible Bayes risk}}
\;+\;
\underbrace{\mathbb{E}\bigl[\|\hat{f}(\mathbf{p}) - q^\star(\mathbf{p})\|_2^2\bigr]}_{\text{Excess fusion risk}}.
$$

Measuring excess risk removes baseline task difficulty and directly quantifies how much room for improvement remains.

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

- **Linear and additive combiners** (such as logistic stacking) closely track the oracle on `committee`, `miscalibration`, `correlated`, and `calibrated_suppressor`, but hit an irreducible bias wall on rules that are not linearly separable such as `two_pathways`, `compound`, `parity`, `native_switch`, and `gated_experts`.
- **Nonnegative and monotone combiners** (such as probability averages, simplex weights, and monotone `min`/`max` lattices) cannot solve `calibrated_suppressor` (which requires a negative weight once the noise correlation exceeds $0.5$) or `parity` (which is non-monotone).
- **Channel-independent combiners** (sharing one weight for each base model across all classes) cannot exploit off-diagonal confusion signatures in `similar_classes_38` or `shared_confusion_panel`.

### 2. Isolating Search vs. Representation
When a hypothesis class *is* expressive enough to represent $q^\star(\mathbf{p})$ — for example, a tree-based genetic programming method such as **OKAPI** on `two_pathways`, `native_switch`, or `compositional_switch` — any remaining gap on the fitting set itself diagnoses a **search bottleneck** rather than a representational defect.

- Planted operator scenarios (`native_switch`, `native_close_switch`, `compositional_switch`) expose the exact threshold or composition rule among anonymous distractors, letting you measure whether mutation, crossover, or local parameter search actually discovers and retains the target structure at a fixed evaluation budget.
- Comparing a candidate method against a matched additive control on identical inputs (`mixing=1.0` or `law="logit"`) verifies that algorithmic modifications improve structural discovery without sacrificing performance on linear laws.

### 3. Auditing Selection and Overfitting on Finite Data
Even when an algorithm discovers a strong candidate, finite fitting sets can cause **selection overfitting** (*the optimiser's curse*):

- `redundant_pool` pairs a null arm (where one anchor is already Bayes-optimal among 15 distractors) with a matched positive control (`positive_control=True`). A selection criterion that stays conservative on the null arm must also retain power to adopt the genuinely informative candidate on the positive arm.
- `needle` scales distractor count to 97 of 100 models, exposing unregularised dense stacking.
- `stratified_pool` holds both splits perfectly balanced and identically distributed, demonstrating that expressive search can still lose to simple averaging purely through estimation variance when specialisation is weak.
- `grouped_rare_event` and `rare_scene_specialist` compress hundreds of correlated rows into a small number of independent scenes, reproducing the discrepancy between validation and test performance observed in dense medical and remote sensing segmentation.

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
