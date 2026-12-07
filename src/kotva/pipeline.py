"""Raw well profiles to frozen JUMP coordinates using a pilot reference bundle."""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl
from scipy.special import ndtri

from .calibration import SharedCompoundCalibrator, _matrix, _names


@dataclass
class MappingResult:
    """Mapped profiles, JSON-compatible QC, and the fitted residual calibrator."""

    profiles: pl.DataFrame
    diagnostics: dict
    calibrator: SharedCompoundCalibrator


def _load_bundle(path):
    path = Path(path)
    spec = json.loads((path / "reference_spec.json").read_text())
    features = _names(spec["features"], "features")
    bridges = _names(spec["calibration_ids"], "calibration_ids")
    minimum = spec["min_controls_per_plate"]
    if isinstance(minimum, bool) or not isinstance(minimum, int) or minimum < 2:
        raise ValueError("min_controls_per_plate must be an integer of at least two")
    with np.load(path / "int_knots_tail.npz", allow_pickle=False) as archive:
        knots = _matrix(archive["values"], "CDF knots")
        probabilities = np.asarray(archive["probabilities"], dtype=np.float64)
        count = archive["n_reference"].item()
    if (
        knots.shape[0] != len(features)
        or knots.shape[1] < 2
        or np.any(np.diff(knots, axis=1) < 0)
        or probabilities.shape != (knots.shape[1],)
        or not np.isfinite(probabilities).all()
        or np.any(np.diff(probabilities) <= 0)
        or np.any((probabilities < 0) | (probabilities > 1))
        or isinstance(count, bool)
        or not isinstance(count, int)
        or count < 1
    ):
        raise ValueError(
            "Invalid CDF dimensions, ordering, probabilities, or reference count"
        )
    with np.load(path / "reference_panel.npz", allow_pickle=False) as archive:
        centers = _matrix(archive["centers"], "reference centers")
        identities = _names(archive["ids"].tolist(), "reference IDs", len(centers))
    if centers.shape[1] != len(features):
        raise ValueError("Reference centers must match the feature dimension")
    lookup = dict(zip(identities, centers))
    if not set(bridges).issubset(lookup):
        raise ValueError("Reference panel is missing required bridge compounds")
    calibrator = SharedCompoundCalibrator(
        alpha=spec["alpha"], strength=spec["strength"]
    )
    return spec, features, bridges, knots, probabilities, count, lookup, calibrator


def _inverse_normal(values, knots, probabilities, count):
    output = np.empty_like(values, dtype=np.float32)
    lower = 0.125 / (count + 0.25)
    upper = (count + 0.125) / (count + 0.25)
    for index in range(values.shape[1]):
        unique, first, counts = np.unique(
            knots[index], return_index=True, return_counts=True
        )
        averaged = np.add.reduceat(probabilities, first) / counts
        cdf = np.interp(values[:, index], unique, averaged, left=lower, right=upper)
        output[:, index] = ndtri(np.clip(cdf, lower, upper))
    return output


def map_profiles(
    frame: pl.DataFrame,
    bundle: str | Path,
    *,
    drop_zero_mad: bool = False,
) -> MappingResult:
    """Normalize raw wells, fit shared bridges, and map a single assay context.

    Requires Metadata_Plate, Metadata_Well, Metadata_JCP2022, all bundle
    features, DMSO JCP2022_033924 per plate, and all bundle bridge identities.
    Optional zero-MAD masking drops at most 5% of features from both domains.
    No network, GPU, global resource limits, or evaluation-label fitting is used.
    """
    spec, features, bridges, knots, probabilities, count, lookup, calibrator = (
        _load_bundle(bundle)
    )
    metadata = ("Metadata_Plate", "Metadata_Well", "Metadata_JCP2022")
    missing = (set(features) | set(metadata)) - set(frame.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    if not len(frame):
        raise ValueError("Input profiles must not be empty")
    checked_metadata = metadata + (
        ("Metadata_Source",) if "Metadata_Source" in frame.columns else ()
    )
    for column in checked_metadata:
        if column == "Metadata_JCP2022":
            if frame[column].dtype not in (pl.String, pl.Null):
                raise ValueError(
                    "Metadata_JCP2022 must contain strings or null unknown identities"
                )
        elif (
            frame[column].dtype != pl.String
            or frame[column].null_count()
            or (frame[column] == "").any()
        ):
            raise ValueError(f"{column} must contain nonempty, non-null strings")
    if "Metadata_Source" in frame.columns and frame["Metadata_Source"].n_unique() != 1:
        raise ValueError("Map one lab/source at a time")
    if frame.select("Metadata_Plate", "Metadata_Well").n_unique() != len(frame):
        raise ValueError("Duplicate plate/well identifiers")
    labels = frame["Metadata_JCP2022"].to_numpy()
    plates = frame["Metadata_Plate"].to_numpy()
    missing_bridges = set(bridges) - set(labels)
    if missing_bridges:
        raise ValueError(
            f"Missing required bridge compounds: {sorted(missing_bridges)}"
        )
    values = _matrix(frame.select(list(features)).to_numpy(), "Raw features")
    statistics = {}
    control_counts = {}
    bad = np.zeros(len(features), dtype=bool)
    for plate in np.unique(plates):
        controls = (plates == plate) & (labels == "JCP2022_033924")
        control_counts[str(plate)] = int(controls.sum())
        if controls.sum() < spec["min_controls_per_plate"]:
            raise ValueError(f"{plate}: insufficient negative controls")
        median = np.median(values[controls], axis=0)
        mad = np.median(np.abs(values[controls] - median), axis=0)
        if np.any(mad <= 0) and not drop_zero_mad:
            raise ValueError(f"{plate}: zero DMSO MAD")
        bad |= mad <= 0
        statistics[plate] = (median, mad)
    if bad.mean() > 0.05:
        raise ValueError("More than 5% zero-MAD features; review assay compatibility")
    keep = ~bad
    retained = tuple(np.array(features)[keep])
    normalized = np.empty((len(values), int(keep.sum())), dtype=np.float64)
    for plate, (median, mad) in statistics.items():
        mask = plates == plate
        normalized[mask] = (values[mask][:, keep] - median[keep]) / mad[keep]
    if not np.isfinite(normalized).all():
        raise ValueError("Control normalization overflowed; check input scale")
    knots = knots[keep]
    query = _inverse_normal(normalized, knots, probabilities, count)
    query_bridges = np.stack(
        [query[labels == identity].mean(axis=0) for identity in bridges]
    )
    reference_bridges = np.stack([lookup[identity][keep] for identity in bridges])
    calibrator.fit(
        query_bridges, reference_bridges, feature_names=retained, bridge_ids=bridges
    )
    mapped = calibrator.transform(query, feature_names=retained)
    profiles = frame.select(pl.col("^Metadata_.*$")).hstack(
        pl.DataFrame(mapped, schema=list(retained)),
    )
    diagnostics = {
        "n_wells": len(query),
        "n_features": len(retained),
        "feature_names": list(retained),
        "n_bridges": len(bridges),
        "bridge_counts": {
            identity: int((labels == identity).sum()) for identity in bridges
        },
        "control_counts": control_counts,
        "dropped_zero_mad_features": np.array(features)[bad].tolist(),
        "out_of_reference_range_fraction": float(
            ((normalized < knots[:, 0]) | (normalized > knots[:, -1])).mean()
        ),
        "alpha": calibrator.alpha,
        "strength": calibrator.strength,
        "reference_target": spec.get("target"),
        "reference_scope": spec.get("scope"),
        "reference_provenance": spec.get("provenance"),
        "warning": "Experimental mapping, not exact JUMP processing; arbitrary assay contexts are not validated.",
    }
    return MappingResult(profiles, diagnostics, calibrator)
