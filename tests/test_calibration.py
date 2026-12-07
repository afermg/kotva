import numpy as np
import pytest

from kotva import SharedCompoundCalibrator

FEATURES = ["Cells_A", "Cells_B", "Cells_C", "Cells_D"]
BRIDGES = ["a", "b", "c"]


def fit(query, reference, **kwargs):
    return SharedCompoundCalibrator(**kwargs).fit(
        query,
        reference,
        feature_names=FEATURES,
        bridge_ids=BRIDGES,
    )


def test_primal_ridge_equivalence_and_input_immutability():
    rng = np.random.default_rng(11)
    query = rng.normal(size=(3, 4))
    reference = rng.normal(size=(3, 4))
    profiles = rng.normal(size=(7, 4))
    original = profiles.copy()
    model = fit(query, reference)
    centered = query - query.mean(axis=0)
    residual = reference - query
    weights = np.linalg.solve(
        centered.T @ centered + 100 * np.eye(4),
        centered.T @ (residual - residual.mean(axis=0)),
    )
    expected = profiles + 0.5 * (
        (profiles - query.mean(axis=0)) @ weights + residual.mean(axis=0)
    )
    actual = model.transform(profiles, feature_names=FEATURES)
    np.testing.assert_allclose(actual, expected, atol=1e-6)
    np.testing.assert_array_equal(profiles, original)
    assert actual.dtype == np.float32


def test_identity_offset_and_zero_strength():
    query = np.arange(12).reshape(3, 4).astype(float)
    for reference, strength, expected in [
        (query, 0.5, query),
        (query + 2, 0.5, query + 1),
        (query + 2, 0, query),
    ]:
        actual = fit(query, reference, strength=strength).transform(
            query, feature_names=FEATURES
        )
        np.testing.assert_array_equal(actual, expected)


def test_rank_deficient_bridges_are_supported():
    query = np.ones((3, 4))
    actual = fit(query, query + 2).transform(query, feature_names=FEATURES)
    np.testing.assert_array_equal(actual, query + 1)


def test_save_load_and_no_overwrite(tmp_path):
    query = np.arange(12).reshape(3, 4)
    model = fit(query, query + 2)
    path = tmp_path / "model.npz"
    model.save(path)
    loaded = SharedCompoundCalibrator.load(path)
    assert loaded.bridge_ids_ == tuple(BRIDGES)
    assert loaded.feature_names_ == tuple(FEATURES)
    np.testing.assert_array_equal(
        loaded.transform(query, feature_names=FEATURES),
        model.transform(query, feature_names=FEATURES),
    )
    with pytest.raises(FileExistsError):
        model.save(path)


@pytest.mark.parametrize(
    "options",
    [
        {"alpha": 0},
        {"alpha": -1},
        {"alpha": np.nan},
        {"alpha": np.inf},
        {"strength": -0.1},
        {"strength": 1.1},
        {"strength": np.nan},
    ],
)
def test_bad_parameters(options):
    with pytest.raises(ValueError):
        SharedCompoundCalibrator(**options)


def test_unfitted_and_feature_order_rejected(tmp_path):
    query = np.ones((3, 4))
    with pytest.raises(RuntimeError):
        SharedCompoundCalibrator().transform(query, feature_names=FEATURES)
    with pytest.raises(RuntimeError):
        SharedCompoundCalibrator().save(tmp_path / "model.npz")
    model = fit(query, query)
    with pytest.raises(ValueError, match="order"):
        model.transform(query, feature_names=FEATURES[::-1])
    with pytest.raises(ValueError, match="finite"):
        model.transform(query * np.nan, feature_names=FEATURES)


@pytest.mark.parametrize(
    "query,reference,features,bridges",
    [
        (np.ones((3, 4)), np.ones((2, 4)), FEATURES, BRIDGES),
        (np.ones((1, 4)), np.ones((1, 4)), FEATURES, ["a"]),
        (np.ones((3, 4)), np.ones((3, 4)), ["a"] * 4, BRIDGES),
        (np.ones((3, 4)), np.ones((3, 4)), FEATURES, ["a"] * 3),
        (np.empty((0, 4)), np.empty((0, 4)), FEATURES, []),
        (np.ones((3, 4)) * np.nan, np.ones((3, 4)), FEATURES, BRIDGES),
    ],
)
def test_bad_fit_inputs(query, reference, features, bridges):
    with pytest.raises(ValueError):
        SharedCompoundCalibrator().fit(
            query, reference, feature_names=features, bridge_ids=bridges
        )


@pytest.mark.parametrize(
    "field,value",
    [
        ("format_version", np.array(2)),
        ("beta", np.zeros((2, 4))),
        ("mean", np.full(4, np.nan)),
        ("bridge_ids", np.array(["a", "a", "a"])),
    ],
)
def test_invalid_archive_rejected(tmp_path, field, value):
    path = tmp_path / "model.npz"
    fit(np.ones((3, 4)), np.ones((3, 4))).save(path)
    with np.load(path, allow_pickle=False) as archive:
        state = dict(archive)
    state[field] = value
    np.savez(path, **state)
    with pytest.raises(ValueError):
        SharedCompoundCalibrator.load(path)
