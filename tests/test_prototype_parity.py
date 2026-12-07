"""Optional regression checks against an explicitly supplied research prototype."""

import importlib.util
import os
import sys
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from kotva import map_profiles


@pytest.mark.parametrize("drop_zero_mad", [False, True])
def test_prototype_parity(example, monkeypatch, drop_zero_mad):
    location = os.environ.get("KOTVA_PROTOTYPE_DIR")
    if not location:
        pytest.skip("Set KOTVA_PROTOTYPE_DIR to run research-prototype parity checks")
    prototype = Path(location)
    for name in ("models", "portable"):
        spec = importlib.util.spec_from_file_location(name, prototype / f"{name}.py")
        module = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, name, module)
        spec.loader.exec_module(module)
    frame, bundle, features = example
    second_plate = frame.with_columns(
        pl.lit("plate2").alias("Metadata_Plate"),
        *[(pl.col(feature) * 2 + 3).alias(feature) for feature in features],
    )
    if drop_zero_mad:
        second_plate = second_plate.with_columns(pl.lit(0.0).alias(features[0]))
    frame = pl.concat([frame, second_plate])
    expected, old_qc = module.process(frame, bundle, drop_zero_mad=drop_zero_mad)
    actual = map_profiles(frame, bundle, drop_zero_mad=drop_zero_mad)
    retained = actual.diagnostics["feature_names"]
    np.testing.assert_array_equal(
        actual.profiles.select(retained).to_numpy(),
        expected.select(retained).to_numpy(),
    )
    for key in (
        "n_wells",
        "n_features",
        "n_bridges",
        "dropped_zero_mad_features",
        "out_of_reference_range_fraction",
    ):
        assert actual.diagnostics[key] == old_qc[key]
