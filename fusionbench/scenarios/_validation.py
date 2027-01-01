"""Common scalar domains for scenario controls.

The constructor checks the value before sampling. In particular a boolean
cannot request one provider or a perfect correlation by accident.
"""

from numbers import Integral, Real

import numpy as np


def integer_min(value, minimum: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def _real(value, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real) or not np.isfinite(value):
        raise ValueError(f"{name} must be a finite real number")
    return float(value)


def closed_unit(value, name: str) -> float:
    value = _real(value, name)
    if not 0 <= value <= 1:
        raise ValueError(f"{name} must lie in [0, 1]")
    return value


def open_unit(value, name: str, *, low: float = 0.0, high: float = 1.0) -> float:
    value = _real(value, name)
    if not low < value < high:
        raise ValueError(f"{name} must lie in ({low}, {high})")
    return value


def detector_accuracy(value, name: str = "accuracy") -> float:
    """The inverse Gaussian CDF gives a finite nonnegative strength on [0.5, 1)."""
    value = _real(value, name)
    if not 0.5 <= value < 1:
        raise ValueError(f"{name} must lie in [0.5, 1)")
    return value


def half_open_corr(value, name: str) -> float:
    value = _real(value, name)
    if not 0 <= value < 1:
        raise ValueError(f"{name} must lie in [0, 1)")
    return value
