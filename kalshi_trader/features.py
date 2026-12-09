"""
features.py — Canonical 1m BTC candle feature engineering.

Shared across training, live auto_trader, asyncio daemon, paper_trader,
mock_trader, and predict_json so inference and training NEVER drift.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

WIN = 5

BASE_FEATURE_COLS = [
    "price_rel_ma",
    "price_volatility",
    "price_momentum",
    "rsi",
    "ma_slope",
    "amount",
]

FULL_FEATURE_COLS = BASE_FEATURE_COLS + ["strike_dist_pct", "horizon_mins"]


def compute_wilder_rsi(prices: pd.Series, period: int = 14) -> pd.Series:
    """
    Compute 14-period Wilder EWM RSI safely without divide-by-zero NaNs.
    - When loss == 0 and gain > 0  -> 100.0
    - When loss == 0 and gain == 0 -> 50.0 (flat window)
    """
    delta = prices.diff()
    gain = delta.where(delta > 0, 0.0).ewm(alpha=1.0 / period, adjust=False).mean()
    loss = (-delta.where(delta < 0, 0.0)).ewm(alpha=1.0 / period, adjust=False).mean()

    rs = gain / loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    flat_mask = (loss == 0.0) & (gain == 0.0)
    up_only_mask = (loss == 0.0) & (gain > 0.0)
    rsi = rsi.mask(up_only_mask, 100.0).mask(flat_mask, 50.0)
    return rsi


def compute_macd(
    prices: pd.Series,
    short_window: int = 12,
    long_window: int = 26,
    signal_window: int = 9,
) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Compute (macd_line, macd_signal, macd_hist)."""
    short_ema = prices.ewm(span=short_window, adjust=False).mean()
    long_ema = prices.ewm(span=long_window, adjust=False).mean()
    macd_line = short_ema - long_ema
    macd_signal = macd_line.ewm(span=signal_window, adjust=False).mean()
    macd_hist = macd_line - macd_signal
    return macd_line, macd_signal, macd_hist


def compute_candle_features(df: pd.DataFrame, window: int = WIN) -> pd.DataFrame:
    """
    Add canonical technical features to a candle DataFrame with 'price' and 'amount'
    (or 'close' and 'volume') columns, dropping initial warm-up NaN rows.
    """
    out = df.copy()
    if "price" not in out.columns:
        out["price"] = out["close"]
    if "amount" not in out.columns:
        out["amount"] = out["volume"]

    out["price_ma"] = out["price"].rolling(window).mean()
    out["price_rel_ma"] = out["price"] - out["price_ma"]
    out["price_volatility"] = out["price"].rolling(window).std()
    out["price_momentum"] = out["price"].diff(window)
    out["ma_slope"] = out["price_ma"].diff()
    out["rsi"] = compute_wilder_rsi(out["price"], period=14)

    macd_line, macd_signal, macd_hist = compute_macd(out["price"])
    out["macd_line"] = macd_line
    out["macd_signal"] = macd_signal
    out["macd_hist"] = macd_hist

    return out.dropna().reset_index(drop=True)


def extract_base_features(row: pd.Series) -> np.ndarray:
    """Extract the 6-element float32 base feature vector from the latest bar."""
    return np.array(
        [
            row["price_rel_ma"],
            row["price_volatility"],
            row["price_momentum"],
            row["rsi"],
            row["ma_slope"],
            row["amount"],
        ],
        dtype="float32",
    )


def build_classifier_row(
    base_feats: np.ndarray,
    current_price: float,
    strike: float,
    mins_to_expiry: float,
    ob_feats: np.ndarray | None = None,
) -> np.ndarray:
    """Build a (1, 8) or (1, 13) feature matrix row for classifier inference."""
    dist = (strike - current_price) / current_price
    parts = [base_feats, np.array([dist, mins_to_expiry], dtype="float32")]
    if ob_feats is not None:
        parts.append(np.asarray(ob_feats, dtype="float32"))
    return np.concatenate(parts).reshape(1, -1)
