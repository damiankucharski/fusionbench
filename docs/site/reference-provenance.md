# Reference provenance

FusionBench ships one small dataset for each of the 36 standard scenarios.
Each dataset uses the default parameters, seed 1729 and 128 rows per split.
Use these samples to compare implementations on identical inputs. For estimates
of performance, draw independent datasets with `generate_dataset`.

The packaged samples contain both fitting and test reference probabilities. The
`similar_classes_38` sample uses three continuous reports. Earlier development
snapshots used finite votes for two of them. Record the archive digest with
results so those two input distributions can be distinguished. The three
grouped samples include pointwise posterior probabilities evaluated by
quadrature. All four references are computed before conversion to float32.

## Check a sample

`load_reference_dataset` verifies the manifest and the requested ZIP against
their SHA-256 digests. The ZIP stores probabilities as float32 and labels as
int64. Its metadata includes the effective generator parameters.

```python
from fusionbench import load_reference_dataset

bank = load_reference_dataset("miscalibration")
print(bank.meta["effective_parameters"])
print(bank.meta["reference_sha256"])
```

## Rebuild the collection

Run the following commands at the repository root in the locked environment.

```bash
uv run --locked python tools/build_reference.py --out /tmp/fusionbench-reference
diff -rq fusionbench/data/reference-v8 /tmp/fusionbench-reference
```

The builder writes entries in sorted order with fixed timestamps. Byte comparisons
also depend on compression and numerical libraries. To check the stored arrays
against the current generators, run `uv run --locked --extra dev pytest tests/test_reference.py`.

After an intentional change to the generators, rebuild into
`fusionbench/data/reference-v8`, review the manifest and update
`_MANIFEST_SHA256` in `fusionbench/reference.py` with the digest printed by the builder.
