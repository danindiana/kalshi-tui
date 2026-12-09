"""Unit tests for canonical feature engineering and midnight-safe prediction math."""

import unittest
from datetime import datetime

import numpy as np
import pandas as pd

from kalshi_trader.features import (
    build_classifier_row,
    compute_candle_features,
    compute_macd,
    compute_wilder_rsi,
    extract_base_features,
)
from kalshi_trader.predict_json import mins_to_next_hour


class TestFeaturesAndPredict(unittest.TestCase):
    def test_wilder_rsi_handles_flat_and_monotonic_prices_without_nan(self):
        flat = pd.Series([85000.0] * 30)
        rsi_flat = compute_wilder_rsi(flat)
        self.assertFalse(rsi_flat.isna().any())
        self.assertTrue((rsi_flat == 50.0).all())

        rising = pd.Series([85000.0 + i * 10.0 for i in range(30)])
        rsi_up = compute_wilder_rsi(rising)
        self.assertFalse(rsi_up.isna().any())
        self.assertAlmostEqual(float(rsi_up.iloc[-1]), 100.0, places=4)

        falling = pd.Series([85000.0 - i * 10.0 for i in range(30)])
        rsi_dn = compute_wilder_rsi(falling)
        self.assertFalse(rsi_dn.isna().any())
        self.assertAlmostEqual(float(rsi_dn.iloc[-1]), 0.0, places=4)

    def test_compute_candle_features_and_row_shapes(self):
        n = 60
        prices = [85000.0 + np.sin(i / 4.0) * 150.0 + i * 5.0 for i in range(n)]
        df = pd.DataFrame(
            {
                "timestampms": [1_700_000_000_000 + i * 60_000 for i in range(n)],
                "close": prices,
                "volume": [1.5 + (i % 5) * 0.2 for i in range(n)],
            }
        )
        feat_df = compute_candle_features(df)
        self.assertGreater(len(feat_df), 40)
        for col in [
            "price_rel_ma",
            "price_volatility",
            "price_momentum",
            "rsi",
            "ma_slope",
            "macd_line",
            "macd_signal",
            "macd_hist",
        ]:
            self.assertIn(col, feat_df.columns)
            self.assertFalse(feat_df[col].isna().any())

        base = extract_base_features(feat_df.iloc[-1])
        self.assertEqual(base.shape, (6,))

        row8 = build_classifier_row(base, 85500.0, 85750.0, 35.0)
        self.assertEqual(row8.shape, (1, 8))

        ob = np.array([1.2, 0.55, 0.1, 0.6, 12.0], dtype="float32")
        row13 = build_classifier_row(base, 85500.0, 85750.0, 35.0, ob)
        self.assertEqual(row13.shape, (1, 13))

    def test_macd_direction_in_strong_rally(self):
        prices = pd.Series([80000.0 + i * 50.0 for i in range(50)])
        macd, sig, hist = compute_macd(prices)
        self.assertGreater(float(macd.iloc[-1]), float(sig.iloc[-1]))
        self.assertGreater(float(hist.iloc[-1]), 0.0)

    def test_mins_to_next_hour_safe_across_midnight(self):
        # Regression test: previously crashed at 23:xx with ValueError(hour must be in 0..23)
        dt_2355 = datetime(2026, 6, 2, 23, 55, 0)
        self.assertAlmostEqual(mins_to_next_hour(dt_2355), 5.0, places=3)

        dt_235950 = datetime(2026, 6, 2, 23, 59, 50)
        self.assertEqual(mins_to_next_hour(dt_235950), 1.0)


if __name__ == "__main__":
    unittest.main()
