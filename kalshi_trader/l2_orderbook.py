"""
l2_orderbook.py — Gemini BTC L2 SQLite orderbook microstructure features.

Extracts 5 ML features from orderbook.db (populated by orderbook_collector.py)
for both live inference (`ob_features_at`) and historical training batch joins
(`ob_features_for_training`).
"""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Optional

import numpy as np

from .config import AppPaths

FEATURE_NAMES = [
    "ob_spread_bps",       # spread / mid_price, in basis points
    "ob_bid_imbalance",    # bid_depth_5 / (bid_depth_5 + ask_depth_5)
    "ob_depth_ratio_log",  # log(bid_depth_5 / ask_depth_5), clipped to [-3, 3]
    "ob_top_size_ratio",   # bid1_vol / (bid1_vol + ask1_vol)
    "ob_staleness_s",      # seconds since snapshot
]
N_FEATURES = len(FEATURE_NAMES)


def _connect(db_path: Path) -> sqlite3.Connection:
    con = sqlite3.connect(str(db_path), timeout=5.0)
    con.execute("PRAGMA busy_timeout=5000")
    con.row_factory = sqlite3.Row
    return con


def _row_to_features(row: sqlite3.Row, at_ts_ms: int) -> np.ndarray:
    mid = max(float(row["mid_price"]), 1e-9)
    spread_bps = (float(row["spread"]) / mid) * 10_000.0

    bd = max(float(row["bid_depth_5"]), 1e-6)
    ad = max(float(row["ask_depth_5"]), 1e-6)
    depth_ratio_log = float(np.clip(np.log(bd / ad), -3.0, 3.0))

    b1v = float(row["bid1_vol"])
    a1v = float(row["ask1_vol"])
    top_size_ratio = b1v / max(b1v + a1v, 1e-9)

    staleness_s = max(0.0, (at_ts_ms - int(row["timestamp_ms"])) / 1000.0)

    return np.array(
        [
            spread_bps,
            float(row["bid_imbalance"]),
            depth_ratio_log,
            top_size_ratio,
            staleness_s,
        ],
        dtype="float32",
    )


def ob_features_at(
    ts_ms: int,
    db_path: Path | None = None,
    max_staleness_s: float = 300.0,
) -> Optional[np.ndarray]:
    """
    Return 5-element float32 feature vector for the most recent snapshot <= ts_ms,
    or None if no snapshot exists within max_staleness_s.
    """
    path = db_path or AppPaths.from_env().orderbook_db
    if not path.exists():
        return None
    con = _connect(path)
    try:
        row = con.execute(
            "SELECT * FROM snapshots WHERE timestamp_ms <= ? "
            "ORDER BY timestamp_ms DESC LIMIT 1",
            (int(ts_ms),),
        ).fetchone()
        if row is None:
            return None
        feats = _row_to_features(row, int(ts_ms))
        if feats[4] > max_staleness_s:
            return None
        return feats
    finally:
        con.close()


def ob_features_for_training(
    candle_ts_ms: np.ndarray,
    db_path: Path | None = None,
    max_staleness_s: float = 300.0,
) -> np.ndarray:
    """
    Batch-join historical candle timestamps against orderbook.db snapshots.
    Returns (N, 5) float32 array with NaN rows where no fresh snapshot exists.
    """
    path = db_path or AppPaths.from_env().orderbook_db
    out = np.full((len(candle_ts_ms), N_FEATURES), np.nan, dtype="float32")
    if not path.exists() or len(candle_ts_ms) == 0:
        return out

    con = _connect(path)
    try:
        snaps = con.execute(
            "SELECT timestamp_ms, mid_price, spread, bid_imbalance, "
            "bid_depth_5, ask_depth_5, bid1, ask1, bid1_vol, ask1_vol "
            "FROM snapshots ORDER BY timestamp_ms"
        ).fetchall()
    finally:
        con.close()

    if not snaps:
        return out

    snap_ts = np.array([s["timestamp_ms"] for s in snaps], dtype=np.int64)
    idx = np.searchsorted(snap_ts, candle_ts_ms.astype(np.int64), side="right") - 1
    for i, j in enumerate(idx):
        if j < 0:
            continue
        feats = _row_to_features(snaps[j], int(candle_ts_ms[i]))
        if feats[4] <= max_staleness_s:
            out[i] = feats
    return out
