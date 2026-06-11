"""Serializable feature scaling with train-only statistics.

Implements Eq. (27) of the paper:

    m_x = (x_max + x_min) / 2,   s_x = (x_max - x_min) / 2
    x_tilde = (x - m_x) / s_x          (range [-1, 1] on the fitted data)
    x       = m_x + s_x * x_tilde

Constant features (s_x == 0) are handled explicitly: s_x is set to 1 and the
feature is flagged, so transform maps it to 0 and inverse_transform restores it
exactly.

A separate purely *multiplicative* scale is provided for stress-like targets
(``TargetScale``): the supervised loss uses sigma/s_sigma so that zero physical
stress maps to zero normalized stress (no affine offset that would break the
psi-sigma relation, see docs/paper_to_code_mapping.md item 3.3).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field

import numpy as np


@dataclass
class FeatureScaler:
    """Per-feature affine scaler, fitted on training data only."""

    m: np.ndarray | None = None          # midpoint per feature
    s: np.ndarray | None = None          # half-range per feature (>= eps or 1 for constants)
    constant_mask: np.ndarray | None = None
    n_features: int = 0
    fitted: bool = False
    feature_names: list = field(default_factory=list)

    def fit(self, x: np.ndarray, feature_names=None) -> "FeatureScaler":
        """Fit on training data. ``x`` has features on the last axis."""
        x = np.asarray(x, dtype=np.float64)
        flat = x.reshape(-1, x.shape[-1])
        xmax = np.nanmax(flat, axis=0)
        xmin = np.nanmin(flat, axis=0)
        self.m = (xmax + xmin) / 2.0
        half = (xmax - xmin) / 2.0
        self.constant_mask = half == 0.0
        self.s = np.where(self.constant_mask, 1.0, half)
        self.n_features = x.shape[-1]
        self.feature_names = list(feature_names) if feature_names else [
            f"f{i}" for i in range(self.n_features)
        ]
        self.fitted = True
        return self

    def _check(self, x):
        if not self.fitted:
            raise RuntimeError("FeatureScaler used before fit().")
        if x.shape[-1] != self.n_features:
            raise ValueError(
                f"Expected {self.n_features} features, got {x.shape[-1]}."
            )

    def transform(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        self._check(x)
        return (x - self.m) / self.s

    def inverse_transform(self, x_tilde: np.ndarray) -> np.ndarray:
        x_tilde = np.asarray(x_tilde, dtype=np.float64)
        self._check(x_tilde)
        return self.m + self.s * x_tilde

    # -- single-feature helpers (used by the model for C and dt) ------------
    def m_of(self, name: str) -> float:
        return float(self.m[self.feature_names.index(name)])

    def s_of(self, name: str) -> float:
        return float(self.s[self.feature_names.index(name)])

    # -- serialization -------------------------------------------------------
    def to_dict(self) -> dict:
        return {
            "m": self.m.tolist(),
            "s": self.s.tolist(),
            "constant_mask": self.constant_mask.astype(bool).tolist(),
            "n_features": self.n_features,
            "feature_names": self.feature_names,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "FeatureScaler":
        sc = cls()
        sc.m = np.asarray(d["m"], dtype=np.float64)
        sc.s = np.asarray(d["s"], dtype=np.float64)
        sc.constant_mask = np.asarray(d["constant_mask"], dtype=bool)
        sc.n_features = int(d["n_features"])
        sc.feature_names = list(d["feature_names"])
        sc.fitted = True
        return sc

    def save(self, path) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def load(cls, path) -> "FeatureScaler":
        with open(path, "r", encoding="utf-8") as f:
            return cls.from_dict(json.load(f))


@dataclass
class TargetScale:
    """Purely multiplicative scale for the stress target: sigma_tilde = sigma / s.

    ``s`` is max(|sigma|) over the *training* set. This keeps 0 -> 0, so the
    energy-gradient-derived stress remains thermodynamically interpretable.
    """

    s: float = 1.0
    fitted: bool = False

    def fit(self, y: np.ndarray) -> "TargetScale":
        s = float(np.nanmax(np.abs(np.asarray(y, dtype=np.float64))))
        self.s = s if s > 0 else 1.0
        self.fitted = True
        return self

    def transform(self, y):
        if not self.fitted:
            raise RuntimeError("TargetScale used before fit().")
        return np.asarray(y, dtype=np.float64) / self.s

    def inverse_transform(self, y_tilde):
        if not self.fitted:
            raise RuntimeError("TargetScale used before fit().")
        return np.asarray(y_tilde, dtype=np.float64) * self.s

    def to_dict(self):
        return {"s": self.s}

    @classmethod
    def from_dict(cls, d):
        ts = cls(s=float(d["s"]))
        ts.fitted = True
        return ts

    def save(self, path):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def load(cls, path):
        with open(path, "r", encoding="utf-8") as f:
            return cls.from_dict(json.load(f))
