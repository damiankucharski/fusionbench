# Reference Provenance

FusionBench bundles **36 fixed offline reference datasets** — one per standard scenario — organized into eight incremental archive collections as the benchmark grew. Each packaged dataset contains 128 fitting rows and 128 test rows generated at seed `1729`.

Calling `load_reference_dataset(scenario_id)` verifies both the collection manifest and the archive SHA-256 digest before returning the arrays, ensuring exact offline reproducibility for unit tests and cross-implementation checks.

## Archive Collections

| Archive collection | Datasets added | Original build script revision |
| --- | ---: | --- |
| `reference-v1` | 19 | [e51f2e7](https://github.com/damiankucharski/fusionbench/blob/e51f2e71f556c8165306bfe18deb664cdb4ca299/tools/build_reference.py) |
| `reference-v2` | 1 | [da4492a](https://github.com/damiankucharski/fusionbench/blob/da4492ab36c1b6ddd07cd81b88b6b68512719531/tools/build_reference.py) |
| `reference-v3` | 4 | [a218ee1](https://github.com/damiankucharski/fusionbench/blob/a218ee1071009a5fa3076bb49d3f40e06e6a8d6c/tools/build_reference.py) |
| `reference-v4` | 1 | [428eb4a](https://github.com/damiankucharski/fusionbench/blob/428eb4abb1777f9f07d9a365fe642164701a347f/tools/build_reference.py) |
| `reference-v5` | 2 | [06dae84](https://github.com/damiankucharski/fusionbench/blob/06dae84ea915910ec496a9f8d86976d0aba7a82a/tools/build_reference.py) |
| `reference-v6` | 3 | [aaac530](https://github.com/damiankucharski/fusionbench/blob/aaac530c80cef246c27cc710fa8bbb8ff0a35688/tools/build_reference.py) |
| `reference-v7` | 4 | `standard-v7` (`threshold_asymmetry`, `prior_shift`, `class_specialist`, `difficulty_correlation`) |
| `reference-v8` | 2 | `standard-v8` (`high_dim_multiclass`, `noisy_fit_labels`) |

## Rebuilding an Archive Bit-for-Bit

Each archive records its generator version and effective parameters inside its metadata manifest. To rebuild an archive including exact file headers, check out its original revision in the matching build environment (Linux x86-64, Python 3.12.14, NumPy 2.5.0, SciPy 1.18.0):

```bash
git worktree add --detach ../fusionbench-reference-v6 aaac530c80cef246c27cc710fa8bbb8ff0a35688
cd ../fusionbench-reference-v6
uv sync --locked --python 3.12.14
uv run --no-sync python tools/build_reference.py --version reference-v6 --out /tmp/rebuilt-v6
diff -rq fusionbench/data/reference-v6 /tmp/rebuilt-v6
```

Note that the earliest `reference-v1` build script accepts only `--out`. For new seeds, larger sample sizes, or custom intervention sweeps, generate and persist fresh banks directly via `generate_dataset` and `save_dataset` as described in [Datasets & Storage](datasets.md).
