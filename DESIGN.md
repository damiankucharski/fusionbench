# Benchmark Design Principles

FusionBench takes **class probabilities predicted by base models** as the controlled experimental unit. Every dataset supplies aligned probability vectors $\mathbf{p}_1, \dots, \mathbf{p}_M \in \Delta^{C-1}$ over a shared ordered class set together with target labels. A fusion method fits once on the fitting split and outputs calibrated class probabilities on the held-out test split. Studying fusion in prediction space makes it possible to prescribe error covariance, nonlinear interactions, context routing, and deployment shifts explicitly, separating the mechanics of ensemble combination from training base models on raw modalities.

## What a Scenario Controls

Each scenario specifies a joint distribution over base model predictions and class labels. Generative scenarios draw the label (or latent Boolean conditions) first and simulate noisy calibrated outputs; discriminative scenarios draw base scores first and sample labels from a planted conditional probability law. The latter directly probes whether an algorithm can express and discover a known rule.

Whenever the conditional posterior $q^\star(\mathbf{p}) = \Pr(Y \mid \mathbf{p}_1, \dots, \mathbf{p}_M)$ is analytically tractable, the scenario exposes it as a Bayes reference. Under any strictly proper scoring rule (such as Brier loss summed across classes), $q^\star$ minimizes expected risk among all predictors using the same base model outputs. On finite test samples a competing estimator can occasionally beat the empirical oracle score, and for thresholded metrics such as macro-$F_1$ the posterior argmax need not be optimal. Where a generator exposes latent quantities (such as scene IDs or hidden regions), consult the scenario documentation before interpreting an oracle gap.

## Experimental Controls

- **Paired evaluation:** Always fit and score competing methods on identical fitting and test rows. Rank `Top-N` prefixes and tune hyperparameters exclusively on the fitting split.
- **Inference across seeds:** Use packaged offline reference datasets for exact implementation checks, and generate fresh seeds via `generate_dataset` to estimate sampling uncertainty.
- **Grouping by scene:** In grouped scenarios (`grouped_rare_event`, `shared_error_bloc`, `rare_scene_specialist`), keep all rows sharing a `scene_id` together during validation splits or bootstrap resampling.
- **Explicit weighting:** The default macro score weights all 36 standard scenarios (`standard-v8`) equally; two additional built-in generators (`multiclass_provider_panel`, `shared_confusion_panel`) sit outside `standard-v8`. Weights over mechanism families and application profiles should be declared before inspecting test results and published alongside individual scenario scores.

## Reporting Checklist

Record the FusionBench version, scenario IDs and parameters, sample sizes, data seeds, base model ordering, baselines, and scoring metrics. Report individual scenario or family breakdowns alongside aggregates, and keep paired comparisons aligned across seeds. Controlled synthetic laws isolate specific mechanisms under explicit assumptions; discrepancies observed on banks of real base models motivate formulating new controlled scenarios rather than extrapolating synthetic rankings uncritically.
