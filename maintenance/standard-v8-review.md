# FusionBench review for standard-v8

These are open findings at [ca1696f](https://github.com/damiankucharski/fusionbench/commit/ca1696f053c0c1aee8e67a6fbfe7f6e0ffd0f3c0).
The project suite passed 518 tests and the strict documentation build passed.
The checks below ask whether a controlled intervention changes only what the
reader thinks it changes. Start with F1–F3 before using reliability curves for
method comparisons. Preserve the original raw tables and version any corrected
protocol so published results remain reproducible.

## F1 · Label noise can erase an entire class

[reliability_sweep](../fusionbench/eval/sweep.py#L21-L32) supplies the same
seed to generation and [degrade_fit](../fusionbench/eval/degrade.py#L62-L80).
For [threshold_asymmetry](../fusionbench/scenarios/threshold_asymmetry.py#L110),
the first uniform draws produce positives below 0.15. On the full fit split,
the same uniforms select flips. Noise 0.15 therefore flips exactly the positives.
The equality requires this draw order and matching thresholds.

```python
from fusionbench import generate_dataset
from fusionbench.eval.degrade import degrade_fit
from fusionbench.eval.transfer_grid import noisy_labels

for seed in range(3):
    bank = generate_dataset("threshold_asymmetry", n_per_split=10000, seed=seed)
    old = degrade_fit(bank, fit_n=10000, label_noise=0.15, seed=seed)
    control = noisy_labels(bank.fit_y, 2, seed, 0.15)
    print(seed, bank.fit_y.sum(), old.fit_y.sum(), control.sum())
```

| Seed | Original positives | Current | Independent mask | LR test Brier, current | LR test Brier, independent |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 1531 | 0 | 2621 | 0.3080 | 0.1001 |
| 1 | 1518 | 0 | 2523 | 0.2954 | 0.0944 |
| 2 | 1543 | 0 | 2587 | 0.2886 | 0.0949 |

Only fit labels changed between the two `stacking_lr` arms. Both used the same
clean test rows. Independent symmetric noise gives expected prevalence
`0.15 × 0.85 + 0.85 × 0.15 = 0.255`. The all-negative arm also exercises the
single-class behavior of the baseline. This comparison diagnoses the protocol.

**Acceptance.** Use independent, reproducible streams for generation, row
selection and flips. [transfer_grid](../fusionbench/eval/transfer_grid.py#L15-L48)
already separates annotation noise. Check flip rates conditional on each
original class, exact reproducibility, invariance to grid order, zero noise,
full and reduced fit sets, multiclass labels and an unchanged test split.
Keep the same rows and corruption mask across competing methods.

## F2 · Requested size, class mixture and group IDs diverge

For `grouped_rare_event`, `n_per_split=4096`, seed 0, requesting 1024 rows
via `degrade_fit` returned **898 rows** and **4096 fit scene IDs**.
[The sampler](../fusionbench/eval/degrade.py#L21-L32) aims for equal class
counts and cannot fill the rare class quota. [Metadata](../fusionbench/eval/degrade.py#L82-L96)
is copied unchanged. `reliability_sweep` records the requested count.

**Acceptance.** Share the source-preserving logic in
[sample_efficiency_bank](../fusionbench/eval/sampling.py#L66-L82). Retain an
explicit `legacy_balanced` replay path. Report requested and actual counts,
class counts and the policy. Subset all per-row metadata with the same indices
as the forecasts. Test alignment by value as well as length for grouped and
stratified scenarios. A full held-out split should remain unchanged.

## F3 · Console, plot and CSV can disagree

- With F1 seed 0, `fit_ns=[10000]` and `noises=[0.0, 0.15]`, LR scored
  0.0300 and 0.3080. [The CLI](../fusionbench/cli.py#L220-L234) shows only the
  first noise level. [The saved summary](../fusionbench/eval/sweep.py#L123-L146)
  averages them to 0.1690. The raw rows retain both conditions.
- For `evaluate_dataset(generate_dataset("deadweight", n_per_split=1024, seed=1729, n_bad=0))`,
  [winners](../fusionbench/eval/report.py#L13-L36) returned one row in memory
  and zero after `to_csv(index=False)` and a normal `pandas.read_csv`.
  Empty error strings became missing values.

**Acceptance.** Keep noise as a grouping dimension or separate panel in every
output. Test two noise levels and two fit sizes. Round-trip a mixture of
successful and failed methods. Preserve winners and regret while excluding
real failures. Use a consistent convention for missing error fields.

## F4 · An oracle needs a version and an information set

**Numerical inversion.** The default [miscalibration oracle](../fusionbench/scenarios/calibration.py#L67-L83)
intentionally preserves early clipping from v1. Symmetric raw evidence can
become asymmetric when the most sharpened probability is clipped first.

```python
import numpy as np
from scipy.special import expit
from fusionbench import get_scenario

ks = np.linspace(0.5, 2.5, 6)
p = expit(ks * np.array([[-7, 0, 0, 0, 0, 7]]))
preds = np.stack((1 - p, p), axis=-1)
print(get_scenario("miscalibration").bayes_oracle(preds, {"ks": ks})[0, 1])
```

The result is 0.186366 instead of 0.5. This is a constructed edge case.
For a corrected version, invert temperature before handling detector clipping.
Test cancellation at the default temperature and on either side of it.
Preserve [reference-v1 compatibility](../tests/test_reference.py#L19-L42)
and label the original oracle explicitly. Measure the effect on ordinary
draws before drawing conclusions about rankings.

**Empirical versus expected risk.** The [noisy_fit_labels caption](../docs/site/scenarios/noisy_fit_labels.md#L35)
treats beating the empirical fit oracle as proof of memorization. For 1024 rows,
seed 1, set `q = bank.fit_oracle`. The fixed rule `0.5 + 0.9 * (q - 0.5)`
scores 0.367796 versus 0.368455 for q without seeing any fitting labels.
This is a counterexample to the caption. See [DESIGN.md](../DESIGN.md).

For an exact posterior q given the same inputs, the expected excess Brier
loss for a fresh conditional label is `mean(sum((p - q)**2, axis=1))`.
Consider showing this alongside the empirical gap. For memorization, compare
against an independent label draw at fixed inputs and inspect known flips.
State when a reference uses latent information or is approximate. The
identity above does not extend to macro-F1.

**Cost.** [The runner](../fusionbench/eval/runner.py#L52) charges every model to
the oracle. [Needle](../fusionbench/scenarios/committee.py#L91-L110) only needs
three of 100 providers. Report actual support when known or mark it unknown.
Check the card tables as well as the evaluation rows.

## F5 · A fixed seed does not guarantee a paired curve

For `deadweight`, 1024 rows and seed 1729, changing `n_bad` from 0 to 24
changed **502 test labels**. The four informative providers follow the same
law, but [fit and test consume the same stream](../fusionbench/scenarios/base.py#L110-L112).
The empirical oracle Brier moved from 0.0371 to 0.0539. With
[paired_pool_sizes](../fusionbench/interventions.py#L45-L85), zero test labels
changed and both oracle scores were 0.0539.

**Acceptance.** Use nested pools for supported [card curves](../tools/build_scenario_cards.py#L962-L976).
Check identical labels and shared provider columns on both splits, and a
constant oracle when only irrelevant models are added. Read the actual prefix
size from `meta["interventions"]`. Report multiple paired seeds and uncertainty
for comparative claims. Where the intervention changes the target population,
describe what is resampled.

## F6 · Keep generated cards and runnable examples aligned

Edit [the YAML](../tools/scenario_cards.yml) and [the plotting code](../tools/build_scenario_cards.py)
before rebuilding cards. Review the generated diff, including captions, labels
and shading. A second build in the same environment should be stable.

- **Committee.** At seed 1729 and 1024 test rows, averaging and Bayes each
  classified 1002 correctly. They disagreed on four decisions. Their Brier
  losses were 0.2402 and 0.0318. Lead with this distinction between a decision
  and its confidence. Preserve the two-model boundary qualification already
  in [the card](../docs/site/scenarios/committee.md#L12) during regeneration.
- **Deadweight and needle.** Align the noise law with
  [random_binary](../fusionbench/scenarios/calibrated.py#L95-L98), which clips
  `0.5 + 0.05 Z` for standard normal Z. Correct the noisy-label caption and
  [memorization shading](../tools/build_scenario_cards.py#L821-L843) together.
- **Multiclass committee and saturated.** The cards use a multiplier of √2.
  [The implementation](../fusionbench/scenarios/calibrated.py#L105-L112)
  uses `1 + 0.35 ln(C)` with a capped accuracy input. At seed 1729 and
  50,000 test rows the average provider accuracies were 30.52% and 89.86%
  for settings 0.60 and 0.95. Describe a strength parameter or calibrate the
  mapping by class count with an explicit compatibility plan.
- **Scoring.** Run the [weighted example](../docs/site/scoring.md#L77-L85)
  with `scenario_id` as the grouping key for the weight dictionary.
  Align the count in DESIGN.md with [the registry](../fusionbench/scenarios/registry.py#L105-L129).
  Standard-v8 contains 36 scenarios. Two additional built-ins sit outside it.
  Run the examples as well as `python -m mkdocs build --strict`.

## F7 · Name the OKAPI variant in every comparison

The [dependency group](../pyproject.toml#L28-L31) pins OKAPI 9871dac. The
[adapter](../fusionbench/methods/okapi.py#L192-L243) uses one population,
six operators, default macro-F1, two restarts and the highest fitting score.
Installing 2.1 alone does not select heterogeneous islands.

Keep the historical configuration reproducible. Consider a separate 2.1
island preset with explicit Brier training and paired 1-SE selection. Record
revision, class, operators, objective, selector, actual cost and separate data
and optimizer seeds. Compare with simple average, fit-ranked Top-N prefixes
and logistic stacking on the same banks. Report per-scenario and family
scores alongside any aggregate. Test the adapter against a direct call
before attributing any difference to the algorithm.
