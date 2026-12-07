"""Functional calibration with separate metadata and feature arrays."""

import json
from typing import Sequence

import numpy as np
import pandas as pd

from .calibration import SharedCompoundCalibrator, _matrix, _names


def _validate_profiles(meta, feats, sameby, name):
    if not isinstance(meta, pd.DataFrame):
        raise TypeError(f"{name} metadata must be a pandas DataFrame")
    if not meta.columns.is_unique:
        raise ValueError(f"{name} metadata columns must be unique")
    missing = set(sameby) - set(meta.columns)
    if missing:
        raise ValueError(f"{name} metadata is missing columns: {sorted(missing)}")
    features = _matrix(feats, f"{name} features")
    if len(meta) != len(features):
        raise ValueError(
            f"{name} metadata and features must have the same number of rows"
        )
    return features


def _calibration_keys(meta, sameby):
    keys = []
    for key in meta[list(sameby)].itertuples(index=False, name=None):
        key = tuple(
            part.item() if isinstance(part, np.generic) else part for part in key
        )
        if any(
            not isinstance(part, (str, int, float, bool))
            or (isinstance(part, str) and not part)
            or (isinstance(part, float) and not np.isfinite(part))
            for part in key
        ):
            raise ValueError(
                "Calibration keys must contain nonempty strings or finite scalar numbers"
            )
        keys.append(key)
    return list(dict.fromkeys(keys))


def _means(meta, feats, sameby, keys, name):
    means = []
    for key in keys:
        mask = np.ones(len(meta), dtype=bool)
        for column, value in zip(sameby, key):
            mask &= meta[column].eq(value).fillna(False).to_numpy(dtype=bool)
        if not mask.any():
            raise ValueError(f"{name} is missing calibration key {key!r}")
        means.append(feats[mask].mean(axis=0))
    return np.stack(means)


def calibrate(
    meta: pd.DataFrame,
    feats: np.ndarray | pd.DataFrame,
    sameby: Sequence[str],
    *,
    reference: str = "is_reference",
    calibration: str = "is_calibration",
    feature_names: Sequence[str] | None = None,
    alpha: float = 100.0,
    strength: float = 0.5,
    return_model: bool = False,
):
    """Calibrate preprocessed profiles using explicitly selected shared groups.

    Parameters
    ----------
    meta : pandas.DataFrame
        Metadata for all profiles. Rows correspond positionally to feats;
        DataFrame index labels are not used for alignment.
    feats : numpy.ndarray or pandas.DataFrame
        One finite, real numeric profile-by-feature matrix containing reference
        and query profiles in compatible preprocessed coordinates. Inputs are
        not modified. No raw-feature normalization is performed here.
    sameby : sequence of str
        Metadata columns identifying shared calibration groups, e.g.
        ["compound"] or ["compound", "dose"]. Literal column names only.
    reference : str
        Boolean metadata column, default "is_reference". True marks frozen
        reference rows; False marks query rows. Both roles must be present.
        Nulls, strings, and integer flags are rejected rather than coerced.
    calibration : str
        Boolean metadata column, default "is_calibration". Only True rows enter
        the fit. Mark calibration measurements in both reference and query roles.
        Selected groups must match exactly across roles, with at least two groups.
        Only selected replicates are averaged; each group has equal fitting weight.
    feature_names : sequence of str, optional
        Inferred from columns when feats is a pandas DataFrame; required for a
        NumPy array. If also supplied with a DataFrame, names must match its
        columns exactly. The caller must align feature meanings across domains.
    alpha : float
        Positive ridge penalty, default 100.
    strength : float
        Correction fraction in [0, 1], default 0.5.
    return_model : bool
        Also return the fitted residual calibrator, default False.

    Returns
    -------
    numpy.ndarray or tuple[numpy.ndarray, SharedCompoundCalibrator]
        Full feature matrix in original row order, with only query rows corrected.
        Float32/float64 input dtypes and reference values are preserved; narrower
        floats and integer inputs are promoted using numpy.result_type(dtype,
        float32). Query corrections are computed by the float32 model transform.
        With return_model=True, return (features, model). Metadata are unchanged
        and can be passed alongside the returned features directly to copairs.

    Notes
    -----
    This follows copairs' metadata/features separation and sameby convention,
    not its pair-finding implementation. It does not accept filter expressions,
    nested matching rules, or diffby. The boolean role column distinguishes
    domains. Role and calibration columns must be distinct and outside sameby.
    All query rows are treated as one assay
    context; calibrate distinct lab/cell/dose/time contexts separately, each with
    the reference rows included. Null matching metadata in non-calibration rows
    are allowed. Keep held-out evaluation rows marked is_calibration=False.
    Two groups is only a numerical
    minimum, not a validated experimental panel size.
    """
    columns = _names(sameby, "sameby")
    for name, column in (("reference", reference), ("calibration", calibration)):
        if not isinstance(column, str) or not column or column in columns:
            raise ValueError(f"{name} must name a metadata column outside sameby")
    if reference == calibration:
        raise ValueError("Reference and calibration columns must be distinct")
    features = _validate_profiles(
        meta, feats, (*columns, reference, calibration), "Input"
    )
    original = np.asarray(feats)
    if original.dtype.kind not in "fiu":
        raise ValueError("Features must have a real numeric dtype")
    roles = meta[reference]
    if not pd.api.types.is_bool_dtype(roles.dtype) or roles.isna().any():
        raise ValueError("Reference flags must be boolean and non-null")
    reference_mask = roles.to_numpy(dtype=bool)
    if reference_mask.all() or not reference_mask.any():
        raise ValueError("Both reference and query rows are required")
    query_mask = ~reference_mask
    selected = meta[calibration]
    if not pd.api.types.is_bool_dtype(selected.dtype) or selected.isna().any():
        raise ValueError("Calibration flags must be boolean and non-null")
    selected_mask = selected.to_numpy(dtype=bool)
    if isinstance(feats, pd.DataFrame):
        inferred = _names(feats.columns, "feature columns", features.shape[1])
        if (
            feature_names is not None
            and _names(feature_names, "feature_names") != inferred
        ):
            raise ValueError("feature_names must match DataFrame columns exactly")
        feature_names = inferred
    elif feature_names is None:
        raise ValueError(
            "feature_names is required for NumPy input; use a DataFrame to infer names"
        )
    names = _names(feature_names, "feature_names", features.shape[1])
    query_selected = query_mask & selected_mask
    reference_selected = reference_mask & selected_mask
    keys = _calibration_keys(meta.iloc[query_selected], columns)
    reference_keys = _calibration_keys(meta.iloc[reference_selected], columns)
    if set(keys) != set(reference_keys):
        raise ValueError(
            "Selected calibration groups must match in query and reference roles"
        )
    if len(keys) < 2:
        raise ValueError(
            "Select at least two distinct calibration groups in both roles"
        )
    query = features[query_mask]
    query_means = _means(
        meta.iloc[query_selected], features[query_selected], columns, keys, "Query"
    )
    reference_means = _means(
        meta.iloc[reference_selected],
        features[reference_selected],
        columns,
        keys,
        "Reference",
    )
    identities = [json.dumps(key, ensure_ascii=False) for key in keys]
    model = SharedCompoundCalibrator(alpha=alpha, strength=strength).fit(
        query_means,
        reference_means,
        feature_names=names,
        bridge_ids=identities,
    )
    mapped = original.astype(np.result_type(original.dtype, np.float32), copy=True)
    mapped[query_mask] = model.transform(query, feature_names=names)
    return (mapped, model) if return_model else mapped
