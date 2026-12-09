"""End-to-end integration test for auto_trader.run() with mocked Kalshi & Gemini feeds."""

import os
import pickle
import sqlite3
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd

from kalshi_trader import auto_trader
from kalshi_trader.config import AppPaths, TradingConfig
from kalshi_trader.model_loader import CalibratedXGB


class _FixedProbClf:
    def __init__(self, prob: float):
        self._prob = prob
        self.n_features_in_ = 8

    def predict_proba(self, X):
        p = np.full(len(X), self._prob, dtype="float32")
        return np.column_stack([1.0 - p, p])


class _IdentityCal:
    def predict(self, raw):
        return raw


class TestEndToEndDryRun(unittest.TestCase):
    def test_auto_trader_full_dry_run_cycle_records_run_and_trades(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            paths = AppPaths(
                repo_root=root,
                config_dir=root / "cfg",
                data_dir=root / "data",
                model_dir=root / "models",
            )
            paths.model_dir.mkdir(parents=True)
            with open(paths.classifier_model, "wb") as f:
                pickle.dump(CalibratedXGB(_FixedProbClf(0.82), _IdentityCal()), f)

            cfg = TradingConfig(
                dry_run=True,
                allow_cpu_fallback=True,
                skip_bearish_yes_below=True,
                max_placements_per_run=2,
            )

            # Synthetic 90-minute candle history around $85,000 (mild ranging, neutral MACD)
            n = 90
            base_ts = int(datetime.now(timezone.utc).timestamp() * 1000) - n * 60_000
            prices = [85000.0 + ((i % 6) - 3) * 15.0 for i in range(n)]
            candle_df = pd.DataFrame(
                {
                    "timestampms": [base_ts + i * 60_000 for i in range(n)],
                    "open": prices,
                    "high": [p + 10.0 for p in prices],
                    "low": [p - 10.0 for p in prices],
                    "close": prices,
                    "volume": [2.5] * n,
                    "timestamp": [base_ts + i * 60_000 for i in range(n)],
                    "price": prices,
                    "amount": [2.5] * n,
                }
            )

            close_time = (datetime.now(timezone.utc) + timedelta(minutes=35)).strftime(
                "%Y-%m-%dT%H:%M:%SZ"
            )
            mock_signer = MagicMock()
            mock_signer.key_id = "testkey1234567890"

            def _fake_get(url, **kwargs):
                resp = MagicMock()
                resp.raise_for_status.return_value = None
                if "/portfolio/balance" in url:
                    resp.json.return_value = {"balance": 15000}  # $150.00
                elif "/portfolio/positions" in url:
                    resp.json.return_value = {"event_positions": [], "market_positions": []}
                elif "/orderbook" in url:
                    resp.json.return_value = {
                        "orderbook": {"yes": [[55, 200]], "no": [[44, 200]]}
                    }
                elif "/markets" in url:
                    resp.json.return_value = {
                        "markets": [
                            # +20% edge (0.82 - 0.62) -> passes [5%, 25%]
                            {
                                "ticker": "KXBTCD-26JUN0218-T85250",
                                "close_time": close_time,
                                "floor_strike": 85250.0,
                                "yes_ask_dollars": 0.62,
                                "no_ask_dollars": 0.38,
                            },
                            # +12% edge (0.82 - 0.70) -> passes [5%, 25%]
                            {
                                "ticker": "KXBTCD-26JUN0218-T85500",
                                "close_time": close_time,
                                "floor_strike": 85500.0,
                                "yes_ask_dollars": 0.70,
                                "no_ask_dollars": 0.30,
                            },
                            # +42% edge (0.82 - 0.40) -> blocked by MAX_EDGE=0.25 adverse-selection cap!
                            {
                                "ticker": "KXBTCD-26JUN0218-T85750",
                                "close_time": close_time,
                                "floor_strike": 85750.0,
                                "yes_ask_dollars": 0.40,
                                "no_ask_dollars": 0.60,
                            },
                            # Strike <= spot -> blocked by SKIP_BEARISH_YES_BELOW
                            {
                                "ticker": "KXBTCD-26JUN0218-T84750",
                                "close_time": close_time,
                                "floor_strike": 84750.0,
                                "yes_ask_dollars": 0.65,
                                "no_ask_dollars": 0.35,
                            },
                        ]
                    }
                return resp

            mock_signer.get.side_effect = _fake_get

            with (
                patch.object(auto_trader.KalshiSigner, "from_config", return_value=mock_signer),
                patch.object(auto_trader, "fetch_live_candles", return_value=candle_df),
                patch.object(auto_trader, "pick_device", return_value="cpu"),
            ):
                rc = auto_trader.run(cfg=cfg, paths=paths)

            self.assertEqual(rc, 0)
            self.assertTrue(paths.auto_trader_db.exists())
            # H-2: Dry runs write isolated hwm.dry.json / streak.dry.json, never polluting live state
            self.assertTrue(paths.hwm_dry_json.exists())
            self.assertTrue(paths.streak_dry_json.exists())
            self.assertFalse(paths.hwm_json.exists())
            self.assertFalse(paths.streak_json.exists())

            con = sqlite3.connect(str(paths.auto_trader_db))
            runs = con.execute("SELECT opportunities, trades_placed, dry_run FROM runs").fetchall()
            trades = con.execute("SELECT ticker, side, status FROM trades ORDER BY ticker").fetchall()
            con.close()

            self.assertEqual(len(runs), 1)
            self.assertEqual(runs[0], (2, 0, 1))  # 2 opps above spot, 0 live orders, dry_run=1
            self.assertEqual(
                trades,
                [
                    ("KXBTCD-26JUN0218-T85250", "YES", "dry_run"),
                    ("KXBTCD-26JUN0218-T85500", "YES", "dry_run"),
                ],
            )


if __name__ == "__main__":
    unittest.main()
