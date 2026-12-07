import json

import numpy as np
import polars as pl
import pytest


@pytest.fixture
def example(tmp_path):
    rng = np.random.default_rng(21)
    features = [f"Cells_F{index}" for index in range(20)]
    bridges = ["bridge_a", "bridge_b", "bridge_c"]
    labels = ["JCP2022_033924"] * 20 + bridges * 3 + ["held_out_a", "held_out_b"]
    values = rng.normal(size=(len(labels), len(features)))
    frame = pl.DataFrame(values, schema=features).with_columns(
        pl.Series("Metadata_JCP2022", labels),
        pl.lit("plate1").alias("Metadata_Plate"),
        pl.Series("Metadata_Well", [str(index) for index in range(len(labels))]),
    )
    bundle = tmp_path / "reference"
    bundle.mkdir()
    spec = dict(
        features=features,
        calibration_ids=bridges,
        min_controls_per_plate=16,
        alpha=100.0,
        strength=0.5,
    )
    (bundle / "reference_spec.json").write_text(json.dumps(spec))
    np.savez(
        bundle / "int_knots_tail.npz",
        values=np.tile(np.linspace(-10, 10, 101), (len(features), 1)),
        probabilities=np.linspace(0, 1, 101),
        n_reference=10000,
    )
    np.savez(
        bundle / "reference_panel.npz",
        ids=np.array(bridges),
        centers=rng.normal(size=(len(bridges), len(features))),
    )
    return frame, bundle, features
