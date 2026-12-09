"""
model_loader.py — Safe classifier & multi-horizon ensemble loader.

Handles CalibratedXGB instances pickled either under `__main__.CalibratedXGB`
(from older CLI runs of train_classifier.py) or `training.train_classifier.CalibratedXGB`.
"""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any

import numpy as np

from .config import AppPaths

# Horizon buckets (mins_to_expiry half-open intervals [lo, hi))
ENSEMBLE_BUCKETS = [
    ("early", 10.0, 25.0, "classifier_early.pkl"),
    ("mid", 25.0, 50.0, "classifier_mid.pkl"),
    ("late", 50.0, 90.1, "classifier_late.pkl"),
]

DEFAULT_MODEL_NAME = "classifier_model.pkl"


class CalibratedXGB:
    """
    Canonical wrapper around an XGBoost/GBT classifier plus an isotonic
    calibrator, compatible with both legacy pickled artifacts (`.iso`) and
    new artifacts (`.calibrator`).
    """

    def __init__(self, clf: Any, calibrator: Any):
        self.clf = clf
        self.calibrator = calibrator
        self.iso = calibrator

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        raw = self.clf.predict_proba(X)[:, 1]
        cal = getattr(self, "calibrator", None)
        if cal is None:
            cal = getattr(self, "iso", None)
        if cal is not None:
            p = np.clip(cal.predict(raw), 0.001, 0.999)
        else:
            p = np.clip(raw, 0.001, 0.999)
        return np.column_stack([1.0 - p, p])


def _logit(p: np.ndarray) -> np.ndarray:
    clipped = np.clip(np.asarray(p, dtype="float64"), 1e-4, 1.0 - 1e-4)
    return np.log(clipped / (1.0 - clipped))


class ResidualXGB:
    """
    Market-residual classifier: uses logit(kalshi_yes_mid) as the XGBoost
    base_margin so the booster learns ONLY the log-odds correction on top of
    live Kalshi pricing, followed by isotonic calibration.
    """

    def __init__(self, clf: Any, calibrator: Any, feature_names: list[str], mid_col_idx: int):
        self.clf = clf
        self.calibrator = calibrator
        self.feature_names = list(feature_names)
        self.mid_col_idx = int(mid_col_idx)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        arr = np.asarray(X, dtype="float32")
        base_margin = _logit(arr[:, self.mid_col_idx])
        raw = self.clf.predict_proba(arr, base_margin=base_margin)[:, 1]
        if self.calibrator is not None:
            p = np.clip(self.calibrator.predict(raw), 0.001, 0.999)
        else:
            p = np.clip(raw, 0.001, 0.999)
        return np.column_stack([1.0 - p, p])


class _CompatUnpickler(pickle.Unpickler):
    """Redirect legacy __main__ classifier references to canonical classes."""

    def find_class(self, module: str, name: str) -> Any:
        if name == "CalibratedXGB":
            return CalibratedXGB
        if name == "ResidualXGB":
            return ResidualXGB
        return super().find_class(module, name)


def load_classifier(path: Path | None = None, *, force_cpu: bool = False) -> Any:
    """Load a single pickled classifier wrapper from disk."""
    model_path = path or AppPaths.from_env().classifier_model
    with open(model_path, "rb") as f:
        clf = _CompatUnpickler(f).load()

    if force_cpu:
        try:
            clf.clf.get_booster().set_param({"device": "cpu"})
        except Exception:
            pass
    return clf


def detect_expected_features(clf: Any) -> tuple[int, int]:
    """Return (n_total_features, n_ob_features) expected by a loaded classifier."""
    inner = getattr(clf, "clf", clf)
    n_expected = int(getattr(inner, "n_features_in_", 8))
    return n_expected, max(0, n_expected - 8)


def load_ensemble(model_dir: Path | None = None, *, force_cpu: bool = False) -> list[tuple[str, float, float, Any]]:
    """
    Load available multi-horizon bucket models [(tag, lo, hi, model), ...].
    Falls back to [("all", 0.0, 1e9, default_model)] when bucket models are absent.
    """
    base = model_dir or AppPaths.from_env().model_dir
    loaded = []
    for tag, lo, hi, fname in ENSEMBLE_BUCKETS:
        p = base / fname
        if p.exists():
            loaded.append((tag, lo, hi, load_classifier(p, force_cpu=force_cpu)))

    if loaded:
        return loaded

    default = base / DEFAULT_MODEL_NAME
    if not default.exists():
        raise FileNotFoundError(f"No ensemble models found and default {default} missing")
    return [("all", 0.0, 1e9, load_classifier(default, force_cpu=force_cpu))]


def bucket_for(mins: float, ensemble: list[tuple[str, float, float, Any]]) -> int:
    """
    Return index of the bucket model responsible for horizon `mins`.
    If `mins` falls outside all bucket intervals, clamp to the nearest bucket
    midpoint rather than silently returning index 0 (M-3).
    """
    for i, (_, lo, hi, _) in enumerate(ensemble):
        if lo <= mins < hi:
            return i
    return min(
        range(len(ensemble)),
        key=lambda i: min(abs(mins - ensemble[i][1]), abs(mins - ensemble[i][2])),
    )


def predict_proba_ensemble(
    ensemble: list[tuple[str, float, float, Any]],
    X: np.ndarray,
    mins: float,
    vote: str = "bucket",
) -> np.ndarray:
    """Predict P(y=1) for rows of X at horizon `mins` via bucket routing or averaging."""
    if not ensemble:
        raise ValueError("Empty ensemble")

    if vote == "bucket" or len(ensemble) == 1:
        idx = bucket_for(mins, ensemble)
        _, _, _, model = ensemble[idx]
        return model.predict_proba(X)[:, 1].astype("float32")

    if vote == "avg":
        probs = np.stack([m.predict_proba(X)[:, 1] for _, _, _, m in ensemble], axis=0)
        return probs.mean(axis=0).astype("float32")

    raise ValueError(f"Unknown vote mode: {vote!r}")
