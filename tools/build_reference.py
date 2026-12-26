"""Rebuild the standard suite's offline samples with deterministic zip metadata."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from fusionbench import generate_dataset
from fusionbench.scenarios.registry import STANDARD_SCENARIOS
from fusionbench.store import save_dataset


def build_reference(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    spec = {"seed": 1729, "n_per_split": 128}
    hashes = {}
    for scenario_id in STANDARD_SCENARIOS:
        dataset = generate_dataset(scenario_id, **spec)
        target = out / f"{scenario_id}.zip"
        with TemporaryDirectory() as tmp, ZipFile(target, "w") as archive:
            root = save_dataset(dataset, tmp)
            for path in sorted(root.rglob("*")):
                if path.is_file():
                    entry = ZipInfo(path.relative_to(root).as_posix())
                    archive.writestr(
                        entry, path.read_bytes(), compress_type=ZIP_DEFLATED
                    )
        hashes[scenario_id] = hashlib.sha256(target.read_bytes()).hexdigest()

    manifest = {**spec, "bank_version": "reference-v8", "banks": hashes}
    raw = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode()
    (out / "manifest.json").write_bytes(raw)
    print("Manifest SHA-256", hashlib.sha256(raw).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    build_reference(parser.parse_args().out)
