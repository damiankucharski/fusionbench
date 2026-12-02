"""Paired fit-size curves drawn from a single generated prediction bank."""

from __future__ import annotations

from dataclasses import replace
from numbers import Integral

import numpy as np

from fusionbench.eval.degrade import _stratified_subsample
from fusionbench.types import Dataset


def _positive_size(name, value, available):
    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, Integral)
        or not 1 <= value <= available
    ):
        raise ValueError(f"{name} must be an integer between 1 and {available}")
    return int(value)


def _scene_size(bank, split):
    layout = bank.meta.get("scene_layout", {})
    key = "rows_per_fit_scene" if split == "fit" else "test_scene_size"
    return layout.get(key, bank.meta.get("knobs", {}).get("scene_size"))


def _source_order(bank, split, rng):
    labels = getattr(bank, f"{split}_y")
    groups = bank.meta.get("evaluation_groups", {}).get(split, {})
    if "scene_id" in groups:
        # Shuffle scenes as units. Sort a truncated final scene after full
        # scenes so every prefix can truncate at most one scene.
        _, scene, counts = np.unique(
            groups["scene_id"], return_inverse=True, return_counts=True
        )
        order = rng.permutation(len(counts))
        scene_size = _scene_size(bank, split)
        if scene_size is not None:
            partial = counts[order] < scene_size
            order = np.concatenate((order[~partial], order[partial]))
        rank = np.empty_like(order)
        rank[order] = np.arange(len(order))
        return np.argsort(rank[scene], kind="stable")

    if bank.meta.get("scenario") == "StratifiedPool":
        # The generator fixes the joint allocation of (amplitude, label).
        # Each successive block includes one random row per populated stratum.
        strata = 2 * np.asarray(groups["high_amplitude"], dtype=int) + labels
        queues = [rng.permutation(np.flatnonzero(strata == k)) for k in range(4)]
        rounds = np.full((max(map(len, queues)), 4), -1, dtype=int)
        for k, queue in enumerate(queues):
            rounds[: len(queue), k] = queue
        rows = rng.permuted(rounds, axis=1).ravel()
        return rows[rows >= 0]

    return rng.permutation(len(labels))


def _scene_counts(scene_ids, rows, nominal_size):
    _, scene, sizes = np.unique(scene_ids, return_inverse=True, return_counts=True)
    sampled = np.bincount(scene[rows], minlength=len(sizes))
    # A finite bank can itself end in a partial scene. Use the nominal size
    # when specified, and the original size of each scene otherwise.
    complete = sampled == (nominal_size if nominal_size is not None else sizes)
    return {
        "n_scenes": int(np.sum(sampled > 0)),
        "n_complete_scenes": int(np.sum(complete)),
        "n_partial_scenes": int(np.sum((sampled > 0) & ~complete)),
    }


def sample_efficiency_bank(
    bank: Dataset, *, fit_n: int, test_n: int, seed: int = 0, sampling: str = "source"
) -> Dataset:
    """Select paired fit and held-out rows from a fixed parent bank.

    With the default source design every fit size is an exact prefix of
    one seeded order. IID rows are sampled without replacement. Scene
    benchmarks sample complete scenes first, and stratified_pool retains
    its four-way allocation. A full held-out split keeps its original order.
    Use `legacy_balanced` to reproduce the fit/test rows of historical curves.
    """
    fit_n = _positive_size("fit_n", fit_n, len(bank.fit_y))
    test_n = _positive_size("test_n", test_n, len(bank.test_y))
    if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, Integral) or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    seed = int(seed)
    if sampling == "source":
        # Distinct child streams keep selection independent of the generator,
        # which may use the same integer seed to assign labels or difficulty.
        fit_stream, test_stream = np.random.SeedSequence(seed).spawn(2)
        rng = np.random.default_rng(fit_stream)
        fit = _source_order(bank, "fit", rng)[:fit_n]
        test = slice(None)
        if test_n < len(bank.test_y):
            test_rng = np.random.default_rng(test_stream)
            test = _source_order(bank, "test", test_rng)[:test_n]
    elif sampling == "legacy_balanced":
        rng = np.random.default_rng(seed)
        fit = (
            _stratified_subsample(bank.fit_y, fit_n, rng)
            if fit_n < len(bank.fit_y)
            else slice(None)
        )
        test = slice(0, test_n)
    else:
        raise ValueError("sampling must be 'source' or 'legacy_balanced'")

    info = {
        "policy": sampling,
        "seed": seed,
        "requested_fit_n": fit_n,
        "fit_n": len(bank.fit_y[fit]),
        "test_n": test_n,
        "bank_fit_n": len(bank.fit_y),
        "bank_test_n": len(bank.test_y),
    }
    meta = {**bank.meta, "sampling": info}
    groups = bank.meta.get("evaluation_groups")
    if groups is not None:
        selected = {}
        for split, rows in (("fit", fit), ("test", test)):
            if split not in groups:
                continue
            selected[split] = {
                name: np.asarray(values)[rows].tolist()
                for name, values in groups[split].items()
            }
            if "scene_id" in groups[split]:
                counts = _scene_counts(
                    groups[split]["scene_id"],
                    rows,
                    _scene_size(bank, split),
                )
                info.update({f"{split}_{key}": count for key, count in counts.items()})
        meta["evaluation_groups"] = selected
    return replace(
        bank,
        fit_preds=bank.fit_preds[fit],
        fit_y=bank.fit_y[fit],
        test_preds=bank.test_preds[test],
        test_y=bank.test_y[test],
        fit_oracle=(
            bank.fit_oracle[fit]
            if bank.fit_oracle is not None and sampling == "source"
            else None
        ),
        test_oracle=bank.test_oracle[test] if bank.test_oracle is not None else None,
        meta=meta,
    )
