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
quadrature. All references are computed on the original reports before
conversion to float32. A stored reference approximates the posterior for
the original row. Computing the optimum for quantized inputs would require
integrating over the rounding intervals.

The detector audit corrected tail evidence in ten scenarios and updated
their archive descriptions. At the fixed seed, the only numerical change
in those archives was one fitting probability in `committee` (absolute
change about $1.1 \times 10^{-16}$) from evaluating the two posterior
channels separately. The [methodology](methodology.md#what-counts-as-an-observation)
explains why the correction can be larger on fresh draws. Record the
archive digest when comparing development snapshots.

## Optional generators

Both optional panels now provide conditional probabilities. To reproduce the earlier Gaussian panels with finite votes, use [revision e08188a](https://github.com/damiankucharski/fusionbench/tree/e08188a6f227d05f4553b85cb53f227d9f612268). The current voting panel uses shared Gaussian noise and private Dirichlet draws. The configurable confusion panel uses continuous scores and accepts `shared_error` below one. It no longer takes `votes`. The two revisions therefore describe different experiments, even at the same seed.

Removing the unused vote setting from the packaged `similar_classes_38` metadata changed its checksum. Its stored predictions, labels and conditional probabilities are identical to the arrays at `e08188a`.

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
