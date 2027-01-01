"""Content identifiers for comparing experimental inputs across runs."""

import hashlib
import json
import platform
from importlib import metadata
from inspect import signature
from pathlib import Path

import numpy as np

from fusionbench import __version__


def data_digest(model_ids, fit_preds, fit_y, test_preds, test_y):
    """Hash ordered inputs and targets, independent of method and oracle."""
    digest = hashlib.sha256(json.dumps(list(model_ids)).encode())
    for array in (fit_preds, fit_y, test_preds, test_y):
        array = np.ascontiguousarray(array)
        digest.update(json.dumps((array.shape, array.dtype.str)).encode())
        digest.update(array)
    return digest.hexdigest()


def method_parameters(method):
    """Read constructor arguments of built-in methods, excluding learned state."""
    return {
        key: getattr(method, key)
        for key in signature(type(method)).parameters
        if hasattr(method, key)
    }


def check_paired_data(rows, keys):
    """Reject comparisons on different banks sharing a name and a seed."""
    if "data_sha256" in rows:
        hashes = rows.groupby(keys, dropna=False)["data_sha256"]
        if rows["data_sha256"].isna().any() or (hashes.nunique() != 1).any():
            raise ValueError("Paired methods must use identical input data and labels")

    # Different seeds must still measure the same experimental condition.
    # A display name can be shared by multiple generator configurations.
    condition = [k for k in keys if k != "data_seed"]
    controls = [
        k
        for k in (
            "scenario_id",
            "scenario_parameters",
            "profile_parameters",
            "rng_protocol",
            "fit_rows",
            "test_rows",
        )
        if k in rows and k not in condition
    ]
    if controls and condition:
        values = rows.groupby(condition, dropna=False)[controls].nunique(dropna=False)
        if values.gt(1).any().any():
            raise ValueError(
                "Select one generator configuration and protocol per condition"
            )


def array_digest(array):
    return hashlib.sha256(np.ascontiguousarray(array)).hexdigest()


def software_versions():
    versions = {"fusionbench": __version__, "python": platform.python_version()}
    for pkg in ("numpy", "scipy", "scikit-learn", "pandas", "PyYAML", "okapi", "torch"):
        try:
            dist = metadata.distribution(pkg)
        except metadata.PackageNotFoundError:
            continue
        versions[pkg] = dist.version
        origin = dist.read_text("direct_url.json")
        if origin:
            vcs = json.loads(origin).get("vcs_info", {})
            if "commit_id" in vcs:
                versions[pkg + "_commit"] = vcs["commit_id"]
    source = Path(__file__).parent
    checksum = hashlib.sha256()
    for path in sorted(source.rglob("*.py")):
        checksum.update(path.relative_to(source).as_posix().encode() + b"\0")
        checksum.update(hashlib.sha256(path.read_bytes()).digest())
    versions["fusionbench_python_sha256"] = checksum.hexdigest()
    return versions
