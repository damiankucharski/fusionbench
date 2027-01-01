"""Method registry.

The runner reads the pointwise Bayes reference directly from the dataset.
The factories below instantiate competing fusion methods.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

from fusionbench.methods.averaging import (
    BestSingle,
    CaruanaSelection,
    SimpleAverage,
    TopK,
    TopN,
    ValWeighted,
)
from fusionbench.methods.base import Method
from fusionbench.methods.nsga3 import NSGA3
from fusionbench.methods.okapi import OkapiIslandsMethod, OKAPIMethod
from fusionbench.methods.operators import OpClose, OpFar, OpMax, OpMin
from fusionbench.methods.stacking import StackingGBDT, StackingLogit, StackingLR
from fusionbench.methods.tpot import TPOTMethod

FACTORIES: dict[str, Callable[[], Method]] = {
    "best_single": BestSingle,
    "simple_average": SimpleAverage,
    "top_n": TopN,
    "top_5": lambda: TopK(5),
    "caruana": CaruanaSelection,
    "val_weighted": ValWeighted,
    "op_min": OpMin,
    "op_max": OpMax,
    "op_far": OpFar,
    "op_close": OpClose,
    "stacking_lr": StackingLR,
    "stacking_logit": StackingLogit,
    "stacking_gbdt": StackingGBDT,
    "nsga3": NSGA3,
    "tpot": TPOTMethod,
    "okapi": OKAPIMethod,
    "okapi_islands": OkapiIslandsMethod,
}

DEFAULT_METHODS = ("simple_average", "top_n", "stacking_lr")

# All methods available from a base installation.
CORE = [
    "best_single",
    "simple_average",
    "top_5",
    "top_n",
    "caruana",
    "val_weighted",
    "op_min",
    "op_max",
    "op_far",
    "op_close",
    "stacking_lr",
    "stacking_logit",
    "stacking_gbdt",
]


def seed_method(method: Method, seed: int) -> int | None:
    """Set the search seed on stochastic adapters. Deterministic ones have none."""
    if not hasattr(method, "seed"):
        return None
    method.seed = seed
    return method.seed


def comparison_names(names: list[str] | None) -> list[str] | None:
    """Add the three inexpensive references when the CLI requests OKAPI."""
    if names is None:
        return None
    result = list(dict.fromkeys(names))
    if "okapi" in result or "okapi_islands" in result:
        for reference in DEFAULT_METHODS:
            if reference not in result:
                result.append(reference)
    return result


def default_methods(
    names: Sequence[str] | None = None, only_available: bool = True
) -> list[Method]:
    """Create the three default references, or the explicitly named methods."""
    if names is None:
        names = DEFAULT_METHODS
    methods = []
    for name in names:
        method = FACTORIES[name]()
        if only_available and not type(method).available():
            continue
        methods.append(method)
    return methods
