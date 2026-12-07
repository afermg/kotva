"""Regularized residual calibration from paired bridge-compound means."""

from pathlib import Path
from typing import Sequence

import numpy as np


def _matrix(values, name):
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 2 or not all(array.shape):
        raise ValueError(f"{name} must be a nonempty two-dimensional matrix")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must contain only finite values")
    return array


def _names(values, name, size=None):
    if isinstance(values, (str, bytes)):
        raise ValueError(f"{name} must be a sequence of distinct nonempty strings")
    names = tuple(values)
    if (
        not names
        or any(not isinstance(value, str) or not value for value in names)
        or len(set(names)) != len(names)
        or (size is not None and len(names) != size)
    ):
        raise ValueError(
            f"{name} must contain distinct nonempty strings of the expected length"
        )
    return names


class SharedCompoundCalibrator:
    """Fit an affine ridge correction using paired bridge means only.

    Rows of query_bridges and reference_bridges must identify the same compounds
    in the same order. Inputs must already be in compatible feature coordinates.
    This class performs neither control normalization nor inverse-normalization.
    """

    def __init__(self, *, alpha: float = 100.0, strength: float = 0.5):
        if not np.isfinite(alpha) or alpha <= 0:
            raise ValueError("alpha must be finite and positive")
        if not np.isfinite(strength) or not 0 <= strength <= 1:
            raise ValueError("strength must be finite and between zero and one")
        self.alpha = float(alpha)
        self.strength = float(strength)
        self._state = None

    def fit(
        self,
        query_bridges,
        reference_bridges,
        *,
        feature_names: Sequence[str],
        bridge_ids: Sequence[str],
    ):
        """Fit from one mean per bridge; treatment evaluation labels are not used."""
        query = _matrix(query_bridges, "query_bridges")
        reference = _matrix(reference_bridges, "reference_bridges")
        if query.shape != reference.shape:
            raise ValueError("Paired bridge matrices must have identical shapes")
        if len(query) < 2:
            raise ValueError(
                "At least two bridges are required; this is not a validated panel minimum"
            )
        features = _names(feature_names, "feature_names", query.shape[1])
        bridges = _names(bridge_ids, "bridge_ids", len(query))
        mean = query.mean(axis=0)
        anchors = query - mean
        residual = reference - query
        offset = residual.mean(axis=0)
        beta = np.linalg.solve(
            anchors @ anchors.T + self.alpha * np.eye(len(anchors)),
            residual - offset,
        )
        if not all(np.isfinite(array).all() for array in (mean, anchors, beta, offset)):
            raise ValueError("Calibration overflowed; check input scale")
        self._state = (mean, anchors, beta, offset)
        self.feature_names_ = features
        self.bridge_ids_ = bridges
        return self

    def _require_fitted(self):
        if self._state is None:
            raise RuntimeError("Fit or load a calibrator before transforming or saving")

    def transform(self, profiles, *, feature_names: Sequence[str]):
        """Return float32 corrected profiles without changing the input array.

        Names and order must match fit exactly; no silent column reordering,
        feature imputation, or coordinate conversion is performed.
        """
        self._require_fitted()
        query = _matrix(profiles, "profiles")
        names = _names(feature_names, "feature_names", query.shape[1])
        if names != self.feature_names_:
            raise ValueError(
                "Feature names and order must match the fitted calibration"
            )
        mean, anchors, beta, offset = self._state
        mapped = (
            query + self.strength * ((query - mean) @ anchors.T @ beta + offset)
        ).astype(np.float32)
        if not np.isfinite(mapped).all():
            raise ValueError("Transformation overflowed; check input scale")
        return mapped

    def save(self, path: str | Path):
        """Save versioned numeric state without pickle; never overwrite a file."""
        self._require_fitted()
        mean, anchors, beta, offset = self._state
        with Path(path).open("xb") as stream:
            np.savez_compressed(
                stream,
                format_version=np.array(1),
                alpha=np.array(self.alpha),
                strength=np.array(self.strength),
                feature_names=np.array(self.feature_names_),
                bridge_ids=np.array(self.bridge_ids_),
                mean=mean,
                anchors=anchors,
                beta=beta,
                offset=offset,
            )

    @classmethod
    def load(cls, path: str | Path):
        """Load and validate an archive created by save; pickle is never enabled."""
        with np.load(path, allow_pickle=False) as archive:
            if archive["format_version"].item() != 1:
                raise ValueError("Unsupported calibration format version")
            model = cls(
                alpha=archive["alpha"].item(), strength=archive["strength"].item()
            )
            anchors = _matrix(archive["anchors"], "anchors")
            beta = _matrix(archive["beta"], "beta")
            mean = archive["mean"].astype(np.float64)
            offset = archive["offset"].astype(np.float64)
            if (
                len(anchors) < 2
                or beta.shape != anchors.shape
                or mean.shape != (anchors.shape[1],)
                or offset.shape != mean.shape
                or not np.isfinite(mean).all()
                or not np.isfinite(offset).all()
            ):
                raise ValueError("Invalid calibration state dimensions or values")
            model.feature_names_ = _names(
                archive["feature_names"].tolist(), "feature_names", len(mean)
            )
            model.bridge_ids_ = _names(
                archive["bridge_ids"].tolist(), "bridge_ids", len(anchors)
            )
            model._state = (mean, anchors, beta, offset)
        return model
