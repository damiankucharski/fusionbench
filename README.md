# FusionBench

FusionBench is a controlled benchmark for **classification ensemble fusion**. Each dataset pairs a fitting split and a held-out test split of class probabilities predicted by multiple base models together with ground truth labels. Its deterministic generators isolate specific fusion mechanisms — such as correlated error blocs, noise suppression via negative weights, nonlinear logical gates, conditional routing, shortcut shifts, and sampling grouped by scene — allowing fusion methods to be compared on identical inputs against exact Bayes-optimal references.

The standard suite contains **34 scenarios** organized into **seven disjoint mechanism families**, each accompanied by a packaged offline reference dataset for unit checks and a configurable generator for repeated evaluation across seeds.

[Read the documentation and illustrated scenario cards](https://damiankucharski.github.io/fusionbench/).

## Quickstart

Install FusionBench (Python 3.11+) from a checkout:

```bash
python -m pip install .
```

Compare simple averaging, Brier-ranked `Top-N` selection, and regularised logistic stacking on a bank with correlated errors:

```python
from fusionbench import evaluate_dataset, generate_dataset
from fusionbench.methods.averaging import SimpleAverage, TopN
from fusionbench.methods.stacking import StackingLR

bank = generate_dataset("correlated", n_per_split=1024, seed=1729, corr=0.85)
scores = evaluate_dataset(bank, [SimpleAverage(), TopN(metric="brier"), StackingLR()])
print(scores[["method", "fit_brier", "test_brier"]].to_string(index=False))
```

Run the same comparison across all 34 packaged references summarized by mechanism family:

```bash
python examples/compare_groups.py
```

## Documentation

| Topic | Guide |
| --- | --- |
| Expressivity, search, and generalisation diagnostics | [Diagnostic Methodology](docs/site/methodology.md) |
| Browse all 34 standard scenarios and baseline landscape | [Scenario Catalog & Landscape](docs/site/scenarios.md) |
| Generate seeded splits, save banks, or wrap real models | [Datasets & Storage](docs/site/datasets.md) |
| Run baselines, intervention profiles, and transfer grids | [Evaluation Protocol](docs/site/evaluation.md) |
| Weight mechanism families and application profiles | [Taxonomy & Scoring](docs/site/scoring.md) |
| Implement and register a custom scenario | [Adding a Scenario](docs/site/extend.md) |

See [DESIGN.md](DESIGN.md) for the statistical contract and reporting principles of the benchmark.

## Building Documentation Locally

```bash
uv sync --locked --extra docs
uv run --no-sync python tools/build_scenario_cards.py
uv run --no-sync mkdocs build --strict
# Or preview live:
uv run --no-sync mkdocs serve
```
