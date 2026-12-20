"""Validation-reliability degradation.

The main suite holds reliability at its maximum (50k clean fit rows). This module
*deliberately degrades* the fit (selection/training) split, subsampling it and/or
injecting label noise, while leaving the large clean test split untouched. This
exposes robustness when the validation signal a method selects on is weak.
"""

from __future__ import annotations

from dataclasses import replace
from numbers import Integral

import numpy as np

from fusionbench.types import Dataset

_LABEL_NOISE_STREAM_TAG = 0x4E015E


def _stratified_subsample(y: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    """Indices of a class-stratified subsample of size ~n (kept for legacy replay)."""
    classes = np.unique(y)
    per = max(1, n // len(classes))
    idx = []
    for c in classes:
        pool = np.where(y == c)[0]
        take = min(per, len(pool))
        idx.append(rng.choice(pool, size=take, replace=False))
    out = np.concatenate(idx)
    rng.shuffle(out)
    return out


def add_optimism(ds: Dataset, *, delta_max: float = 0.3, seed: int = 0) -> Dataset:
    """Inject validation optimism (a verification gap) on the fit split only."""
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), 0x0F7131]))
    deltas = rng.uniform(0.0, delta_max, ds.n_models)
    onehot = np.eye(ds.n_classes)[ds.fit_y]
    fp = ds.fit_preds.copy()
    for i, d in enumerate(deltas):
        fp[:, i, :] = (1.0 - d) * fp[:, i, :] + d * onehot
    return replace(ds, fit_preds=fp, fit_oracle=None)


def degrade_fit(
    ds: Dataset,
    *,
    fit_n: int | None = None,
    label_noise: float = 0.0,
    seed: int = 0,
    sampling: str = "source",
) -> Dataset:
    """Return a copy of ``ds`` with a degraded fit split (test left intact).

    Uses ``sample_efficiency_bank`` so source prevalence, exact requested sizes,
    scene boundaries, and per-row metadata remain aligned under ``sampling="source"``
    (default). Pass ``sampling="legacy_balanced"`` to replay older class-balanced draws.
    Label noise is drawn from an independent ``SeedSequence`` stream decoupled from
    both scenario generation and row selection.
    """
    from fusionbench.eval.sampling import sample_efficiency_bank

    if sampling not in ("source", "legacy_balanced"):
        raise ValueError(f"Unknown sampling policy: {sampling!r}")
    if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, Integral) or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    if not (0.0 <= label_noise <= 1.0) or not np.isfinite(label_noise):
        raise ValueError("label_noise must lie in [0, 1]")
    seed = int(seed)

    if fit_n is not None and fit_n < len(ds.fit_y):
        work = sample_efficiency_bank(
            ds,
            fit_n=fit_n,
            test_n=len(ds.test_y),
            seed=seed,
            sampling=sampling,
        )
    else:
        meta = dict(ds.meta)
        meta["sampling"] = {
            "policy": sampling,
            "seed": seed,
            "requested_fit_n": len(ds.fit_y) if fit_n is None else int(fit_n),
            "fit_n": len(ds.fit_y),
            "test_n": len(ds.test_y),
            "bank_fit_n": len(ds.fit_y),
            "bank_test_n": len(ds.test_y),
        }
        work = replace(ds, meta=meta)

    fy = work.fit_y.copy()
    meta = dict(work.meta)
    fit_oracle = work.fit_oracle
    n_flipped = 0

    if label_noise > 0.0:
        noise_rng = np.random.default_rng(
            np.random.SeedSequence([seed, _LABEL_NOISE_STREAM_TAG])
        )
        flip = noise_rng.random(fy.shape[0]) < label_noise
        n_flipped = int(flip.sum())
        if ds.n_classes == 2:
            fy[flip] = 1 - fy[flip]
        else:
            shift = noise_rng.integers(1, ds.n_classes, size=n_flipped)
            fy[flip] = (fy[flip] + shift) % ds.n_classes
        fit_oracle = None

    counts = np.bincount(fy, minlength=ds.n_classes).tolist()
    meta["sampling"] = {**meta.get("sampling", {}), "fit_class_counts": counts}
    meta["label_noise"] = {
        "rate": float(label_noise),
        "seed": seed,
        "n_flipped": n_flipped,
    }
    return replace(work, fit_y=fy, fit_oracle=fit_oracle, meta=meta)
