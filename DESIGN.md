# Benchmark Design Principles

FusionBench takes **class probabilities predicted by base models** as the controlled experimental unit. Every dataset supplies aligned probability vectors $\mathbf{p}_1, \dots, \mathbf{p}_M \in \Delta^{C-1}$ over a shared ordered class set together with target labels. A fusion method fits once on the fitting split and outputs class probabilities on the held-out test split. Studying fusion in prediction space makes it possible to prescribe error covariance, nonlinear interactions, context routing, and deployment shifts explicitly, separating the mechanics of ensemble combination from training base models on raw modalities.

## What a Scenario Controls

Each scenario specifies a joint distribution over base model predictions and class labels. Generative scenarios draw the label (or latent Boolean conditions) first and simulate noisy outputs; discriminative scenarios draw base scores first and sample labels from a planted conditional probability law. The latter directly probes whether an algorithm can express and discover a known rule.

Each built-in scenario supplies a reference at its default parameters. For an observation with reports $P$, the target is $q_c(P)=\Pr(Y=c\mid P)$ under the split distribution. For example, the continuous scores of `similar_classes_38` allow a finite sum over possible swaps. The grouped scenarios use numerical integration. User-defined generators can omit a reference. A proposed addition to the standard suite should specify its reference and test it independently.

The reference minimizes expected Brier loss among rules using only that observation's reports at inference. The test distribution may have changed since fitting, so a fitted method can lack information the reference has about the distribution. A method using other rows at test time may have additional information. The oracle can lose on an individual draw, and the decision that maximizes posterior probability need not maximize macro-F1.

## Experimental Controls

- **Paired evaluation:** Always fit and score competing methods on identical fitting and test rows. Rank `Top-N` prefixes and tune hyperparameters exclusively on the fitting split. Check the ordered data digest for each paired comparison. Record the sampling protocol and selection metric, since profiles and suite runs can draw different test rows from the same seed.
- **Inference across seeds:** Use packaged offline reference datasets for exact implementation checks, and generate fresh seeds via `generate_dataset` to estimate sampling uncertainty.
- **Grouping by scene:** In grouped scenarios (`grouped_rare_event`, `shared_error_bloc`, `rare_scene_specialist`), keep all rows sharing a `scene_id` together during validation splits or bootstrap resampling.
- **Explicit weighting:** The default macro score weights all 36 standard scenarios (`standard-v8`) equally; two additional built-in generators (`multiclass_provider_panel`, `shared_confusion_panel`) sit outside `standard-v8`. Weights over mechanism families and application profiles should be declared before inspecting test results and published alongside individual scenario scores.

## Reporting Checklist

Record the FusionBench version, scenario IDs and parameters, sample sizes, data seeds, base model ordering, baselines, and scoring metrics. Report individual scenario or family breakdowns alongside aggregates, and keep paired comparisons aligned across seeds. Controlled synthetic laws isolate specific mechanisms under explicit assumptions; discrepancies observed on banks of real base models motivate formulating new controlled scenarios rather than extrapolating synthetic rankings uncritically.
