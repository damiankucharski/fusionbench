"""Versioned, offline FusionBench reference samples for interoperability checks."""

from __future__ import annotations

import hashlib
import io
import json
from importlib.resources import files
from zipfile import Path as ZipPath
from zipfile import ZipFile

from fusionbench.store import _read_dataset_dir
from fusionbench.types import Dataset

_MANIFEST_SHA256 = "649878b4cf752316ee5a09b5acfb449a77103c237df2a2df0c1d3da7540d0045"


def load_reference_dataset(scenario_id: str) -> Dataset:
    """Read the packaged 128-row fit and test banks for a canonical scenario ID.

    The packaged banks store each generator's seed-1729 draw in the native
    dataset format (float32 probabilities and int64 class labels). The returned
    arrays are independent on each call. Metadata contains the bank version and
    archive SHA-256 for reproducing comparisons.
    """
    directory = files("fusionbench").joinpath("data", "reference-v8")
    raw_manifest = directory.joinpath("manifest.json").read_bytes()
    if hashlib.sha256(raw_manifest).hexdigest() != _MANIFEST_SHA256:
        raise ValueError("Reference manifest checksum mismatch")
    manifest = json.loads(raw_manifest)
    banks = manifest["banks"]
    if scenario_id not in banks:
        raise ValueError(
            f"Unknown reference scenario {scenario_id!r}, choose from {', '.join(banks)}"
        )
    expected_hash = banks[scenario_id]
    data = directory.joinpath(f"{scenario_id}.zip").read_bytes()
    if hashlib.sha256(data).hexdigest() != expected_hash:
        raise ValueError(f"{scenario_id}: reference archive checksum mismatch")
    # No member is extracted. _read_dataset_dir validates the same labels,
    # probabilities and model IDs as load_dataset() on ordinary files.
    with ZipFile(io.BytesIO(data)) as archive:
        ds = _read_dataset_dir(ZipPath(archive))
    ds.meta["reference_bank"] = manifest["bank_version"]
    ds.meta["reference_sha256"] = expected_hash
    return ds
