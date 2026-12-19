# Taxonomy & Scoring

Aggregating 36 heterogeneous scenarios into a single unweighted average can hide sharp trade-offs — for instance, a method that gains on structured nonlinear rules while regressing on correlated linear pools, high dimensional finite samples, or distribution shifts. FusionBench therefore organizes its 36 standard scenarios into a structured **mechanism taxonomy** and supports explicit, reproducible weighting profiles.

## Disjoint Mechanism Families and Purpose Tags

Every standard scenario belongs to exactly one of **seven disjoint mechanism families**, and carries one or more overlapping **purpose tags**:

| Mechanism family (ID) | Count | What it tests |
| --- | ---: | --- |
| Evidence & Calibration (`evidence_calibration`) | 4 | Log-odds aggregation, temperature recalibration, and operating point asymmetry under independent errors. |
| Pool Selection (`pool_selection`) | 5 | Sparsity, noise rejection, selection overfitting, and high dimensional multiclass overfitting on finite samples. |
| Error Dependence (`error_dependence`) | 6 | Correlated error blocs, negative suppression weights, polarity faults, class confusions, and difficulty linked correlation. |
| Structured Rules (`structured_rules`) | 9 | Nonlinear Boolean gates, DNF pathways, non-monotone XOR, and cutoff switches. |
| Context Routing (`context_routing`) | 4 | Conditional mixture of experts gating, rare regional specialists, selective fallback, and multiclass class specialists. |
| Transfer & Shift (`transfer_shift`) | 5 | Reversing shortcuts, cloned majorities, combined deployment shifts, pure label prior shift, and noisy fitting labels. |
| Grouped Sampling (`grouped_sampling`) | 3 | Rare events grouped by scene, shared scene blocs, and scene specialists. |

Purpose tags cut across families to match common scientific questions:

- **`capability_probe`** — isolates whether a fusion architecture can express and discover a planted interaction rule.
- **`operational_stress`** — models practical deployment pathologies (correlated blocs, shortcuts, rare specialists, grouped scenes).
- **`reference`** — stationary calibration and independent committee controls.

## Constructing Explicit Weighting Profiles

Declare your scoring profile *before* inspecting test results. `scenario_weights` returns a normalised dictionary mapping scenario IDs to nonnegative weights summing to 1:

```python
from fusionbench.taxonomy import (
    APPLICATION_PROFILES,
    MECHANISM_GROUPS,
    scenario_weights,
)

# 1. Equal weight across all 36 standard scenarios (default macro score)
standard = scenario_weights()

# 2. Restrict to a single mechanism family or purpose tag
rules = scenario_weights(groups="structured_rules")
stress = scenario_weights(purposes="operational_stress")

# 3. Equal weight across all 7 mechanism families (rather than per scenario)
equal_families = scenario_weights(group_weights=dict.fromkeys(MECHANISM_GROUPS, 1.0))

# 4. Predefined application priority profiles
multi_site = scenario_weights(group_weights=APPLICATION_PROFILES["multi_site"])
rule_design = scenario_weights(group_weights=APPLICATION_PROFILES["rule_design"])
```

The predefined `multi_site` profile places 50% weight on `transfer_shift`, 30% on `grouped_sampling`, and 20% on `context_routing`; `rule_design` places 75% on `structured_rules` and 25% on `context_routing`. These reflect explicit evaluator priorities; estimating actual mechanism prevalence in a target domain remains an empirical question.

## Aggregating Results Across Seeds

Given scenario means $\bar{L}_s$ averaged over fresh seeds and a weight map $w_s$ ($\sum_s w_s = 1$), `weighted_score` computes $\sum_s w_s \bar{L}_s$ and raises an error if any positively weighted scenario is missing or non-finite:

```python
import pandas as pd
from fusionbench import run_suite, summarize_suite
from fusionbench.taxonomy import scenario_weights, weighted_score

# Run repeated paired draws over a selected family
rows = pd.concat(
    [
        run_suite(
            ["gated_experts", "rare_specialist", "selective_fallback", "class_specialist"],
            n_per_split=512,
            seed=seed,
        )
        for seed in range(10, 15)
    ],
    ignore_index=True,
)
summary = summarize_suite(rows)
print(summary)

# Compute an explicit weighted score for one method
weights = scenario_weights(groups="context_routing")
per_scenario = (
    rows.loc[rows["method"] == "stacking_lr"]
    .groupby("scenario_id")["test_brier"]
    .mean()
    .to_dict()
)
print("Weighted context routing Brier:", round(weighted_score(per_scenario, weights), 5))
```

Always publish individual scenario and family scores alongside any weighted aggregate, together with the exact weight dictionary, sample sizes, and data seeds.
