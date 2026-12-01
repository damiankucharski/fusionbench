"""Fusion methods under test."""

from fusionbench.methods.averaging import CaruanaSelection, SimpleAverage, TopN
from fusionbench.methods.base import Method
from fusionbench.methods.okapi import OKAPIMethod
from fusionbench.methods.registry import DEFAULT_METHODS, FACTORIES, default_methods
from fusionbench.methods.stacking import StackingGBDT, StackingLogit, StackingLR

__all__ = [
    "CaruanaSelection",
    "DEFAULT_METHODS",
    "FACTORIES",
    "Method",
    "OKAPIMethod",
    "SimpleAverage",
    "StackingGBDT",
    "StackingLR",
    "StackingLogit",
    "TopN",
    "default_methods",
]
