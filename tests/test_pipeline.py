import json
import subprocess
import sys

import numpy as np
import polars as pl
import pytest

from kotva import map_profiles
from kotva.pipeline import _inverse_normal


def test_order_metadata_and_nonbridge_label_independence(example):
    frame, bundle, features = example
    result = map_profiles(frame, bundle)
    reversed_result = map_profiles(frame.reverse(), bundle)
    np.testing.assert_allclose(
        result.profiles.select(features).to_numpy(),
        reversed_result.profiles.reverse().select(features).to_numpy(),
        atol=1e-6,
    )
    assert (
        result.profiles["Metadata_Well"].to_list() == frame["Metadata_Well"].to_list()
    )
    renamed = frame.with_columns(
        pl.when(pl.col("Metadata_JCP2022").str.starts_with("held_out"))
        .then(pl.lit("unknown"))
        .otherwise(pl.col("Metadata_JCP2022"))
        .alias("Metadata_JCP2022")
    )
    np.testing.assert_array_equal(
        result.profiles.select(features).to_numpy(),
        map_profiles(renamed, bundle).profiles.select(features).to_numpy(),
    )
    shuffled_columns = frame.select(frame.columns[::-1])
    np.testing.assert_array_equal(
        result.profiles.select(features).to_numpy(),
        map_profiles(shuffled_columns, bundle).profiles.select(features).to_numpy(),
    )
    assert result.diagnostics["control_counts"] == {"plate1": 20}
    assert result.diagnostics["bridge_counts"]["bridge_a"] == 3
    json.dumps(result.diagnostics)


def test_unknown_treatment_identities_are_not_needed(example):
    frame, bundle, features = example
    unknown = frame.with_columns(
        pl.when(pl.col("Metadata_JCP2022").str.starts_with("held_out"))
        .then(pl.lit(None, dtype=pl.String))
        .otherwise(pl.col("Metadata_JCP2022"))
        .alias("Metadata_JCP2022")
    )
    actual = map_profiles(unknown, bundle)
    expected = map_profiles(frame, bundle)
    assert actual.profiles["Metadata_JCP2022"].null_count() == 2
    np.testing.assert_array_equal(
        actual.profiles.select(features).to_numpy(),
        expected.profiles.select(features).to_numpy(),
    )


@pytest.mark.parametrize(
    "case,match",
    [
        ("missing_bridge", "bridge"),
        ("missing_controls", "controls"),
        ("nan", "finite"),
        ("zero_mad", "zero DMSO MAD"),
        ("duplicates", "Duplicate"),
        ("missing_feature", "Missing required"),
        ("null_plate", "non-null"),
        ("empty", "empty"),
        ("mixed_source", "one lab"),
    ],
)
def test_bad_profiles_rejected(example, case, match):
    frame, bundle, features = example
    if case == "missing_bridge":
        frame = frame.filter(pl.col("Metadata_JCP2022") != "bridge_a")
    elif case == "missing_controls":
        frame = frame.filter(pl.col("Metadata_JCP2022") != "JCP2022_033924")
    elif case == "nan":
        frame = frame.with_columns(pl.lit(float("nan")).alias(features[0]))
    elif case == "zero_mad":
        frame = frame.with_columns(pl.lit(1.0).alias(features[0]))
    elif case == "duplicates":
        frame = pl.concat([frame, frame.head(1)])
    elif case == "missing_feature":
        frame = frame.drop(features[0])
    elif case == "null_plate":
        frame = frame.with_columns(
            pl.lit(None, dtype=pl.String).alias("Metadata_Plate")
        )
    elif case == "empty":
        frame = frame.head(0)
    elif case == "mixed_source":
        frame = frame.with_columns(
            pl.Series("Metadata_Source", ["a"] + ["b"] * (len(frame) - 1))
        )
    with pytest.raises(ValueError, match=match):
        map_profiles(frame, bundle)


def test_zero_mad_mask_matches_physically_reduced_bundle(example):
    frame, bundle, features = example
    frame = frame.with_columns(pl.lit(0.0).alias(features[0]))
    actual = map_profiles(frame, bundle, drop_zero_mad=True)
    assert actual.diagnostics["dropped_zero_mad_features"] == [features[0]]
    assert actual.calibrator.feature_names_ == tuple(features[1:])
    with pytest.raises(ValueError, match="More than 5%"):
        map_profiles(
            frame.with_columns(pl.lit(0.0).alias(features[1])),
            bundle,
            drop_zero_mad=True,
        )
    spec_path = bundle / "reference_spec.json"
    spec = json.loads(spec_path.read_text())
    spec["features"] = features[1:]
    spec_path.write_text(json.dumps(spec))
    with np.load(bundle / "int_knots_tail.npz") as archive:
        state = dict(archive)
    state["values"] = state["values"][1:]
    np.savez(bundle / "int_knots_tail.npz", **state)
    with np.load(bundle / "reference_panel.npz") as archive:
        state = dict(archive)
    state["centers"] = state["centers"][:, 1:]
    np.savez(bundle / "reference_panel.npz", **state)
    expected = map_profiles(frame.drop(features[0]), bundle)
    np.testing.assert_array_equal(
        actual.profiles.select(features[1:]).to_numpy(),
        expected.profiles.select(features[1:]).to_numpy(),
    )


@pytest.mark.parametrize(
    "case",
    ["unsorted_knots", "nan_probability", "count", "center_shape", "missing_bridge"],
)
def test_bad_reference_rejected(example, case):
    frame, bundle, features = example
    filename = (
        "reference_panel.npz"
        if case in ("center_shape", "missing_bridge")
        else "int_knots_tail.npz"
    )
    with np.load(bundle / filename) as archive:
        state = dict(archive)
    if case == "unsorted_knots":
        state["values"] = state["values"][:, ::-1]
    elif case == "nan_probability":
        state["probabilities"][0] = np.nan
    elif case == "count":
        state["n_reference"] = np.array(0)
    elif case == "center_shape":
        state["centers"] = state["centers"][:, :-1]
    elif case == "missing_bridge":
        state["ids"][0] = "other"
    np.savez(bundle / filename, **state)
    with pytest.raises(ValueError):
        map_profiles(frame, bundle)


def test_cdf_ties_and_tails():
    from scipy.special import ndtri

    values = np.array([[-100.0], [0.0], [100.0]])
    result = _inverse_normal(
        values, np.array([[0.0, 0.0, 1.0]]), np.array([0.1, 0.3, 0.9]), 100
    )
    expected = ndtri([0.125 / 100.25, 0.2, 100.125 / 100.25])
    np.testing.assert_allclose(result[:, 0], expected, atol=1e-6)


def test_cli_and_overwrite_protection(example, tmp_path):
    frame, bundle, features = example
    source = tmp_path / "input.parquet"
    output = tmp_path / "mapped.parquet"
    frame.write_parquet(source)
    command = [
        sys.executable,
        "-m",
        "kotva",
        "--input",
        str(source),
        "--bundle",
        str(bundle),
        "--output",
        str(output),
    ]
    completed = subprocess.run(command, capture_output=True, text=True, check=True)
    assert json.loads(completed.stdout)["n_wells"] == len(frame)
    assert (
        pl.read_parquet(output).columns == map_profiles(frame, bundle).profiles.columns
    )
    original = output.read_bytes()
    repeated = subprocess.run(command, capture_output=True, text=True)
    assert repeated.returncode != 0
    assert "already exists" in repeated.stderr
    assert output.read_bytes() == original
