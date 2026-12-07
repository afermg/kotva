# kotva

An independently installable, CPU-only library for **experimental shared-compound
reference calibration** of morphological profiles. The core API is not tied to
JUMP; the raw-profile workflow supports the frozen JUMP pilot reference.

This packages the bridge-calibration candidate developed in JUMP Hub's
`workspace/analysis/jump_reference_mapping/` research prototype. It does **not** reproduce the exact
JUMP pipeline, implement Harmony's out-of-sample transform, or establish that
arbitrary laboratories, cell lines, doses, or time points can be integrated.
No reference data are bundled or automatically downloaded. Kotva is maintained
independently in [afermg/kotva](https://github.com/afermg/kotva).

## Installation

Install the released package:

```bash
python -m pip install kotva
```

For development, install from the Kotva repository root:

```bash
python -m pip install .
```

Requires Python 3.10 or newer, NumPy, SciPy, pandas, and Polars. No GPU, Harmony,
scikit-learn, full JUMP matrix, or network connection is needed at inference.
The package does not alter thread counts, CPU affinity, or resource limits.

## Functional API, following copairs

The primary interface follows the `copairs.map.average_precision(meta, feats, ...)`
pattern: a pandas metadata DataFrame and a separate feature matrix, with
metadata columns specified through `sameby`. One matrix contains both reference
and query profiles; a boolean metadata column assigns their roles. Calibration
uses a second boolean metadata column to select fitting measurements:

```python
from kotva import calibrate

calibrated, model = calibrate(
    meta,
    feats,
    reference="is_reference",
    calibration="is_calibration",
    sameby=["Metadata_JCP2022"],
    alpha=100.0,
    strength=0.5,
    return_model=True,
)
```

Here `feats` is a pandas DataFrame containing **only feature columns**; their
names and order are inferred automatically. With the default metadata column
names, the call can be as short as `calibrate(meta, feats, sameby=["compound"])`.
NumPy arrays are also accepted, but require `feature_names=[...]` because arrays
have no column labels. Explicit names supplied with a DataFrame must match its
columns exactly. The output remains a NumPy array, regardless of input type.

`feats` must contain **already-preprocessed** profile features. Align feature
meanings and column order before combining domains. `meta["is_reference"]` must
be boolean: `True` marks frozen reference rows and `False` marks query rows.
Both roles must be present; missing flags, strings, and integer flags are rejected.
Use `reference="another_column"` to choose a different boolean metadata column.
`meta["is_calibration"]` must also be boolean: only `True` rows train the model.
Mark calibration measurements in **both** reference and query roles. Use
`calibration="another_column"` to choose a different selection column. The two
flag columns must be distinct; neither may appear in `sameby`.

The output is a full NumPy matrix in original row order: reference rows are
left unchanged and only query rows are calibrated. Float32/float64 inputs retain
their dtype; integer and narrower float inputs are promoted using
`numpy.result_type(dtype, float32)`. Corrections use the model's float32 transform.
`meta` is unchanged, so `(meta, calibrated)` can be passed directly to copairs.
Without `return_model=True`, only the matrix is returned. No estimator
construction is needed for the ordinary workflow.

Metadata rows correspond **positionally** to matrix rows; DataFrame indices are
ignored, never used to join features. Reference and query rows can be interleaved.
Only selected replicates are averaged within each role and matching group, and
each group gets equal fitting weight. Unselected rows never train the model,
even if they share an identity with selected rows. All query rows, selected or
not, receive the correction; all reference rows remain unchanged. Keep held-out
evaluation measurements marked `is_calibration=False`. All query rows are one assay context:
calibrate distinct lab/cell/dose/time contexts separately, including the reference
rows with each context. A single boolean flag does not model multiple query batches.

For compound/dose matching, use `sameby=["compound", "dose"]`; matching keys are
derived from those columns on selected rows. The selected groups must match
exactly in both roles, with at least two groups. A group selected in only one
role fails rather than being silently discarded. Unknown non-calibration
identities may be null, but selected matching values may not be null or empty.

This mirrors copairs' **interface conventions**, not its full matching language:
only literal column names are accepted, without query expressions, nested rules,
or `diffby`. The reference flag establishes domain roles and must not be included
in `sameby`; filter profiles explicitly before calling for other restrictions.
Copairs is not a runtime dependency. The class below remains available for
advanced array-only fitting and persistence; `map_profiles` is a separate
raw-profile convenience workflow tied to the pilot reference bundle.

## Raw profiles: pilot-compatible workflow

```python
import polars as pl
from kotva import map_profiles

result = map_profiles(
    pl.read_parquet("new_wells.parquet"),
    bundle="workspace/analysis/jump_reference_mapping/results/portable_bundle",
)
result.profiles.write_parquet("mapped_wells.parquet")
print(result.diagnostics)
result.calibrator.save("bridge_calibration.npz")
```

The example bundle path refers to a locally generated research artifact, **not a
file guaranteed to exist in a fresh clone**. Obtain the original pilot reference
bundle or reproduce it using the research workflow; do not synthesize reference
values. Its required files are:

| File | Contents |
| --- | --- |
| `reference_spec.json` | Ordered `features`, ordered `calibration_ids`, positive `alpha`, `strength` in [0, 1], integer `min_controls_per_plate` >= 2; optional target/scope/provenance |
| `int_knots_tail.npz` | `values`: feature-by-knot finite nondecreasing matrix; `probabilities`: strictly increasing knot probabilities in [0, 1]; `n_reference`: positive scalar integer |
| `reference_panel.npz` | Distinct string `ids`, with every bridge present; finite `centers`: compound-by-feature means in reference coordinates |

Input is a Polars DataFrame containing raw finite well-level features with exact
bundle feature names, nonempty string columns `Metadata_Plate`, `Metadata_Well`,
and string treatment identities in `Metadata_JCP2022` (null or empty identities
are allowed for unknown non-bridge treatments). Plate/well pairs must be unique. If present,
`Metadata_Source` must be a single nonempty source. Other metadata columns are
preserved; unrelated non-metadata columns are omitted. Input column order is
irrelevant; output feature order follows the bundle.

Each plate needs the specified number of DMSO wells labeled `JCP2022_033924`.
Every bundle bridge compound must be measured somewhere in the supplied context.
Other treatments can have arbitrary or unknown labels. Bridge replicates are
averaged with equal weight per well, then each compound gets equal fitting weight.
Use one biologically compatible lab/cell/dose/time context per call: source checks
cannot establish biological compatibility. Every `map_profiles` call fits a new
calibration using that call's bridges; it is not a frozen-transform API.

The workflow preserves the pilot's numerical operations:

1. Subtract per-plate DMSO feature medians; divide by **unscaled** DMSO MAD.
2. Apply the frozen approximate empirical CDF, then inverse-normal transform.
   Repeated knots use mean probability; finite empirical bounds clip the tails.
3. Fit the bridge residual model against frozen reference compound means.
4. Apply the correction to every well, preserving row order and metadata.

Zero control MAD is an error by default. Explicit `drop_zero_mad=True` removes the
union of affected features across plates from **both** query and reference, up to
5% of the original feature count. QC reports the removed and retained features.
Downstream reference comparisons must use exactly that same feature subset.
This option is an explicit methodological amendment, not silent imputation.

The CLI provides the same workflow, writes QC JSON to stdout, and refuses to
replace an existing output:

```bash
kotva --input new_wells.parquet \
  --bundle workspace/analysis/jump_reference_mapping/results/portable_bundle \
  --output mapped_wells.parquet > mapping-qc.json
```

`python -m kotva` is equivalent. `--drop-zero-mad` enables the explicit mask.
Library DataFrame writes follow Polars behavior; only the CLI and calibrator
`save` method enforce no-overwrite protection.

## Already-preprocessed profiles: reusable calibration

```python
from kotva import SharedCompoundCalibrator

calibrator = SharedCompoundCalibrator(alpha=100.0, strength=0.5).fit(
    query_bridge_means,
    reference_bridge_means,
    feature_names=feature_names,
    bridge_ids=bridge_ids,
)
mapped = calibrator.transform(query_profiles, feature_names=feature_names)
calibrator.save("calibration.npz")
restored = SharedCompoundCalibrator.load("calibration.npz")
```

Both bridge arrays have shape `(n_bridges, n_features)`, with the **same compounds
in the same row order**. The caller is responsible for pairing them correctly.
`query_profiles` has shape `(n_wells, n_features)`. Feature names and order must
match exactly at transform time. All arrays must be finite; output is float32.
At least two bridges are required computationally, **not** as a validated minimum
panel size: the selected pilot used 45. Keep validation/test compounds out of the
bridge fitting arrays and select hyperparameters without opening the test split.

Saved models contain versioned numeric arrays, ordered feature names and bridge
IDs, alpha, and strength; loading never enables pickle. They contain **only the
residual calibration**, not plate normalization statistics or CDF knots. Never
pass raw profiles to a loaded calibrator. Reuse requires the same preprocessing,
feature coordinates and assay context; new batches may need new calibration.

## Mathematical definition

Let Q and R be paired query and reference bridge means. Define

```text
mu = mean(Q, axis=0)
A = Q - mu
D = R - Q
b = mean(D, axis=0)
B = solve(A Aᵀ + alpha I, D - b)
T(X) = X + strength × [(X - mu) Aᵀ B + b]
```

This is residual ridge regression with an unpenalized intercept, evaluated in
its dual formulation. The solve is bridge-by-bridge rather than feature-by-feature.
Regularization shrinks the profile-dependent correction; `strength` scales both
that correction and the intercept. The defaults preserve the selected pilot's
alpha=100 and half-strength correction; they are not universally optimal values.

## Validation and scope

The research pilot used 45 calibration compounds and held-out compounds for
evaluation, with a follow-up on a second experiment. Independent-site and
full-gallery validation remain open. Biological differences can be absorbed as
technical effects if the bridges are not biologically comparable. Compare against
uncorrected profiles and evaluate held-out biology, not just bridge fit.

Tests cover an independent primal-ridge oracle, identity/offset behavior, model
round trips, feature alignment, malformed inputs/bundles, CDF ties and tails,
metadata/row preservation, evaluation-label independence, shared zero-MAD masking,
and CLI overwrite protection. Run from the repository root:

```bash
python -m pip install -e '.[test]'
python -m pytest tests
```

The historical prototype and analysis artifacts remain in JUMP Hub, unchanged
for reproducibility. Optional prototype-parity tests use `KOTVA_PROTOTYPE_DIR`
to locate that checkout's `workspace/analysis/jump_reference_mapping` directory;
they skip when the variable is unset. All other tests are self-contained.

See [CONTRIBUTING.md](CONTRIBUTING.md) for development checks and the protected,
tokenless PyPI release setup. The distribution, import, and command are all `kotva`.
