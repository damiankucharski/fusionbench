"""Paired changes to provider pools and grouped fitting samples."""

from copy import deepcopy
from dataclasses import replace
from numbers import Integral

import numpy as np

from fusionbench._version import __version__
from fusionbench.scenarios import get_scenario
from fusionbench.types import Dataset


def _count(value, minimum, name):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def duplicate_provider(dataset, provider=0, copies=1):
    """Append exact copies on both splits. The observable posterior is preserved."""
    provider = _count(provider, 0, "provider")
    copies = _count(copies, 1, "copies")
    if provider >= dataset.n_models:
        raise ValueError("provider index outside the dataset")
    indices = [*range(dataset.n_models), *([provider] * copies)]
    ids = list(dataset.model_ids)
    base_id = ids[provider]
    suffix = 1
    while len(ids) < len(indices):
        candidate = f"{base_id}_copy_{suffix}"
        if candidate not in ids:
            ids.append(candidate)
        suffix += 1
    meta = deepcopy(dataset.meta)
    meta.setdefault("interventions", []).append(
        {"operation": "duplicate_provider", "provider": provider, "copies": copies}
    )
    return replace(
        dataset,
        name=f"{dataset.name}_clone{provider}x{copies}",
        fit_preds=dataset.fit_preds[:, indices],
        test_preds=dataset.test_preds[:, indices],
        model_ids=ids,
        meta=meta,
    )


def paired_pool_sizes(scenario_id, sizes, *, n_per_split=1024, seed=0, **params):
    """Generate nested pools from one maximal bank. Size counts bad inputs in sparse pools."""
    axis = {
        "committee": "k",
        "multiclass_committee": "k",
        "deadweight": "n_bad",
        "needle": "n_bad",
    }.get(scenario_id)
    if axis is None or axis in params:
        raise ValueError("Choose a supported pool and specify its size through sizes")
    sizes = [_count(size, int(axis == "k"), "size") for size in sizes]
    if not sizes or len(set(sizes)) != len(sizes):
        raise ValueError("sizes must be nonempty and distinct")
    largest = max(sizes)
    source = get_scenario(scenario_id, **params, **{axis: largest})
    bank = source.build(n_per_split=n_per_split, seed=seed)
    paired = {}
    for size in sizes:
        sc = get_scenario(scenario_id, **params, **{axis: size})
        ids = sc.model_ids()
        fit, test = bank.fit_preds[:, : len(ids)], bank.test_preds[:, : len(ids)]
        meta = deepcopy(bank.meta)
        meta["interventions"] = [
            {
                "operation": "prefix",
                "size_parameter": axis,
                "size": size,
                "source_size": largest,
            }
        ]
        paired[size] = replace(
            bank,
            name=sc.name,
            model_ids=ids,
            meta=meta,
            fit_preds=fit,
            test_preds=test,
            fit_oracle=sc.bayes_oracle(fit, {}),
            test_oracle=sc.bayes_oracle(test, {}),
        )
    return paired


def paired_scene_layouts(
    scenario_id,
    fit_scene_counts,
    *,
    fit_n,
    test_scenes=512,
    test_scene_size=8,
    seed=0,
    **params,
) -> dict[int, Dataset]:
    """Draw equal-sized fitting splits with different numbers of independent scenes.

    Return one Dataset per requested scene count. Each fitting split takes the
    first ``fit_n // count`` observations from the first ``count`` scenes in a
    common draw. Each count must divide ``fit_n``. Test scenes are drawn on a
    separate stream and remain identical across layouts. Generator options
    other than ``scene_size`` apply to both splits.
    """
    if scenario_id not in (
        "grouped_rare_event",
        "shared_error_bloc",
        "rare_scene_specialist",
    ):
        raise ValueError(f"{scenario_id!r} does not support paired scene layouts")
    if "scene_size" in params:
        raise ValueError(
            "Set scene sizes through fit_n, fit_scene_counts and test_scene_size"
        )
    counts = [_count(value, 1, "fit scene count") for value in fit_scene_counts]
    if not counts or len(counts) != len(set(counts)):
        raise ValueError("fit_scene_counts must be nonempty and distinct")
    fit_n = _count(fit_n, 1, "fit_n")
    if any(fit_n % count for count in counts):
        raise ValueError("Each fit scene count must divide fit_n exactly")
    test_scenes = _count(test_scenes, 1, "test_scenes")
    test_scene_size = _count(test_scene_size, 1, "test_scene_size")
    seed = _count(seed, 0, "seed")

    source_width = fit_n // min(counts)
    source = get_scenario(scenario_id, scene_size=source_width, **params)
    test_source = get_scenario(scenario_id, scene_size=test_scene_size, **params)
    fit_x, fit_y, fit_latent = source.sample(
        max(counts) * source_width, np.random.default_rng([seed, 0])
    )
    # Stream 1 is reserved for an independent diagnostic draw in the study protocol.
    test_x, test_y, test_latent = test_source.sample(
        test_scenes * test_scene_size, np.random.default_rng([seed, 2])
    )
    # A fitting split can contain at most fit_n scenes. Its identifiers and
    # the test identifiers stay disjoint even across separate layout requests.
    test_latent["scene_id"] = test_latent["scene_id"] + fit_n
    common = deepcopy(source._registry_metadata)
    for key in ("parameters", "effective_parameters", "knobs"):
        common[key].pop("scene_size", None)
    common.update(
        scenario=type(source).__name__,
        primary_metric=source.primary_metric,
        seed=seed,
        fusionbench_version=__version__,
    )

    paired = {}
    for count in counts:
        rows_per_scene = fit_n // count
        starts = np.arange(count) * source_width
        rows = (starts[:, None] + np.arange(rows_per_scene)).ravel()
        meta = deepcopy(common)
        meta["scene_layout"] = {
            "fit_n": fit_n,
            "fit_scene_counts": sorted(counts),
            "fit_scenes": count,
            "rows_per_fit_scene": rows_per_scene,
            "test_scenes": test_scenes,
            "test_scene_size": test_scene_size,
        }
        meta["evaluation_groups"] = {
            "fit": {
                k: fit_latent[k][rows].tolist() for k in source.evaluation_group_fields
            },
            "test": {
                k: test_latent[k].tolist() for k in source.evaluation_group_fields
            },
        }
        paired[count] = Dataset(
            name=f"{source.name}_{count}scenes_{rows_per_scene}rows",
            task=source.task,
            n_classes=source.n_classes,
            model_ids=source.model_ids(),
            fit_preds=fit_x[rows],
            fit_y=fit_y[rows],
            test_preds=test_x.copy(),
            test_y=test_y.copy(),
            oracle_description=source.oracle_description,
            expected_winners=list(source.expected_winners),
            meta=meta,
        )
    return paired
