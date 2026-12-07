import numpy as np
import pandas as pd
import pytest

from kotva import SharedCompoundCalibrator, calibrate


@pytest.fixture
def profiles():
    rng = np.random.default_rng(12)
    meta = pd.DataFrame(
        {"compound": ["a", "a", "b", "b", "test", None]}, index=[90, 20, 30, 10, 50, 40]
    )
    reference_meta = pd.DataFrame(
        {"compound": ["b", "test", "a", "a", "b"]}, index=[1, 1, 3, 8, 6]
    )
    feats = rng.normal(size=(6, 3))
    reference_feats = rng.normal(size=(5, 3))
    combined_meta = pd.concat(
        [
            meta.assign(is_reference=False),
            reference_meta.assign(is_reference=True),
        ]
    )
    combined_meta["is_calibration"] = combined_meta["compound"].isin(["a", "b"])
    return combined_meta, np.concatenate([feats, reference_feats])


def run(profiles, **kwargs):
    options = dict(sameby=["compound"], feature_names=["f1", "f2", "f3"])
    options.update(kwargs)
    return calibrate(*profiles, **options)


def test_matches_array_api_and_preserves_inputs(profiles):
    meta, feats = profiles
    original_meta = meta.copy(deep=True)
    original_feats = feats.copy()
    actual, model = run(profiles, return_model=True)
    expected = (
        SharedCompoundCalibrator()
        .fit(
            np.stack([feats[:2].mean(axis=0), feats[2:4].mean(axis=0)]),
            np.stack([feats[8:10].mean(axis=0), feats[[6, 10]].mean(axis=0)]),
            feature_names=["f1", "f2", "f3"],
            bridge_ids=["a", "b"],
        )
        .transform(feats[:6], feature_names=["f1", "f2", "f3"])
    )
    np.testing.assert_array_equal(actual[:6], expected)
    np.testing.assert_array_equal(actual[6:], feats[6:])
    assert actual.dtype == feats.dtype
    assert isinstance(model, SharedCompoundCalibrator)
    pd.testing.assert_frame_equal(meta, original_meta)
    np.testing.assert_array_equal(feats, original_feats)
    np.testing.assert_array_equal(actual, run(profiles))


def test_metadata_alignment_is_positional_and_reference_order_independent(profiles):
    meta, feats = profiles
    np.testing.assert_array_equal(
        run((meta.reset_index(drop=True), feats)), run(profiles)
    )
    order = [8, 3, 0, 6, 2, 10, 1, 5, 9, 4, 7]
    shuffled = run((meta.iloc[order], feats[order]))
    np.testing.assert_allclose(shuffled, run(profiles)[order], atol=1e-6)
    reference_mask = meta.iloc[order]["is_reference"].to_numpy()
    np.testing.assert_array_equal(
        shuffled[reference_mask], feats[order][reference_mask]
    )


def test_noncalibration_reference_values_and_query_labels_do_not_affect_fit(profiles):
    meta, feats = profiles
    modified_feats = feats.copy()
    modified_feats[7] = 1e9
    renamed = meta.copy()
    renamed.loc[50, "compound"] = "renamed_test"
    np.testing.assert_array_equal(
        run((renamed, modified_feats))[:6],
        run(profiles)[:6],
    )


def test_composite_keys_and_numeric_metadata(profiles):
    meta, feats = profiles
    meta = meta.assign(dose=1.0)
    actual = run((meta, feats), sameby=["compound", "dose"])
    np.testing.assert_array_equal(actual, run(profiles))


@pytest.mark.parametrize(
    "options",
    [
        {"sameby": "compound"},
        {"sameby": []},
        {"sameby": ["missing"]},
        {"feature_names": ["f1", "f2"]},
    ],
)
def test_invalid_matching_arguments(profiles, options):
    with pytest.raises(ValueError):
        run(profiles, **options)


@pytest.mark.parametrize(
    "case", ["row_count", "duplicate_columns", "not_pandas", "nonfinite"]
)
def test_invalid_profile_inputs(profiles, case):
    meta, feats = profiles
    error = ValueError
    if case == "row_count":
        meta = meta.iloc[:-1]
    elif case == "duplicate_columns":
        meta = pd.concat([meta, meta], axis=1)
    elif case == "not_pandas":
        meta = meta.to_dict()
        error = TypeError
    elif case == "nonfinite":
        feats = feats * np.nan
    with pytest.raises(error):
        run((meta, feats))


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.float16, np.int32])
def test_output_dtype_and_reference_preservation(profiles, dtype):
    meta, feats = profiles
    feats = feats.astype(dtype)
    result = run((meta, feats))
    assert result.dtype == np.result_type(dtype, np.float32)
    np.testing.assert_array_equal(result[6:], feats[6:])


def test_custom_reference_column_and_nullable_booleans(profiles):
    meta, feats = profiles
    meta = meta.rename(columns={"is_reference": "frozen"})
    meta["frozen"] = meta["frozen"].astype("boolean")
    np.testing.assert_array_equal(run((meta, feats), reference="frozen"), run(profiles))


@pytest.mark.parametrize(
    "flags",
    [
        [True] * 11,
        [False] * 11,
        [False] * 6 + [None] + [True] * 4,
        [0] * 6 + [1] * 5,
        ["False"] * 6 + ["True"] * 5,
    ],
)
def test_invalid_reference_flags(profiles, flags):
    meta, feats = profiles
    meta = meta.assign(is_reference=flags)
    with pytest.raises(ValueError):
        run((meta, feats))


@pytest.mark.parametrize("column", ["missing", "compound", "", None])
def test_invalid_reference_column(profiles, column):
    with pytest.raises(ValueError):
        run(profiles, reference=column)


@pytest.mark.parametrize("role", [False, True])
def test_calibration_groups_must_be_selected_in_each_role(profiles, role):
    meta, feats = profiles
    keep = ~((meta["is_reference"] == role) & (meta["compound"] == "a")).to_numpy()
    with pytest.raises(ValueError, match="groups must match"):
        run((meta.iloc[keep], feats[keep]))


def test_dataframe_infers_names_without_index_alignment(profiles):
    meta, feats = profiles
    frame = pd.DataFrame(feats, columns=["f1", "f2", "f3"], index=range(100, 111))
    original = frame.copy(deep=True)
    actual, model = calibrate(meta, frame, sameby=["compound"], return_model=True)
    np.testing.assert_array_equal(actual, run(profiles))
    assert model.feature_names_ == ("f1", "f2", "f3")
    pd.testing.assert_frame_equal(frame, original)


def test_numpy_still_requires_feature_names(profiles):
    with pytest.raises(ValueError, match="required for NumPy"):
        calibrate(*profiles, sameby=["compound"])


@pytest.mark.parametrize("columns", [["f1", "f1", "f3"], [0, 1, 2], ["", "f2", "f3"]])
def test_invalid_dataframe_columns(profiles, columns):
    meta, feats = profiles
    with pytest.raises(ValueError):
        calibrate(meta, pd.DataFrame(feats, columns=columns), sameby=["compound"])


def test_explicit_names_cannot_disagree_with_dataframe(profiles):
    meta, feats = profiles
    with pytest.raises(ValueError, match="match DataFrame columns"):
        run((meta, pd.DataFrame(feats, columns=["f3", "f2", "f1"])))


def test_custom_calibration_column_and_nullable_booleans(profiles):
    meta, feats = profiles
    meta = meta.rename(columns={"is_calibration": "fit"})
    meta["fit"] = meta["fit"].astype("boolean")
    np.testing.assert_array_equal(run((meta, feats), calibration="fit"), run(profiles))


@pytest.mark.parametrize("column", ["missing", "compound", "is_reference", "", None])
def test_invalid_calibration_column(profiles, column):
    with pytest.raises(ValueError):
        run(profiles, calibration=column)


@pytest.mark.parametrize(
    "flags",
    [
        [False] * 11,
        [True] * 11,
        [None] * 11,
        [1] * 11,
        ["True"] * 11,
    ],
)
def test_invalid_calibration_selection(profiles, flags):
    meta, feats = profiles
    with pytest.raises(ValueError):
        run((meta.assign(is_calibration=flags), feats))


def test_one_calibration_group_rejected(profiles):
    meta, feats = profiles
    with pytest.raises(ValueError, match="at least two"):
        run((meta.assign(is_calibration=meta["compound"].eq("a")), feats))


def test_only_selected_replicates_influence_fit(profiles):
    meta, feats = profiles
    meta = meta.copy()
    meta.iloc[[0, 8], meta.columns.get_loc("is_calibration")] = False
    expected = run((meta, feats))
    modified = feats.copy()
    modified[[0, 8]] = 1e9
    actual = run((meta, modified))
    np.testing.assert_array_equal(actual[1:6], expected[1:6])
    np.testing.assert_array_equal(actual[6:], modified[6:])
