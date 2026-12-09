"""Unit and integration tests for passive maker quoting, cancel rules, fill simulator, and runner."""

import pickle
import sqlite3
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd

from kalshi_trader import maker_runner
from kalshi_trader.cli import build_parser
from kalshi_trader.config import AppPaths, MakerConfig
from kalshi_trader.maker_strategy import (
    compute_maker_quote,
    is_round_strike,
    kalshi_maker_fee,
    should_cancel_resting_order,
)
from kalshi_trader.market_collector import parse_series_list
from kalshi_trader.model_loader import CalibratedXGB
from training.train_residual import backtest_passive_maker, kalshi_taker_fee


class _FixedModel:
    def __init__(self, prob: float):
        self._prob = prob
        self.n_features_in_ = 8

    def predict_proba(self, X):
        p = np.full(len(X), self._prob, dtype="float32")
        return np.column_stack([1.0 - p, p])


class _IdentityCal:
    def predict(self, raw):
        return raw


class TestMakerStrategy(unittest.TestCase):
    def test_maker_fee_much_lower_than_taker_fee(self):
        # At p=0.50: taker = ceil(0.07*25)=2c; maker = ceil(0.0175*25)=1c; zero-fee = 0c
        self.assertEqual(kalshi_taker_fee(0.50, 1, 0.07), 0.02)
        self.assertEqual(kalshi_maker_fee(0.50, 1, 0.0175), 0.01)
        self.assertEqual(kalshi_maker_fee(0.50, 1, 0.0), 0.0)

    def test_longshot_fade_never_crosses_spread(self):
        cfg = MakerConfig(
            maker_fee_rate=0.0175,
            min_maker_edge=0.03,
            min_spread_cents=2,
            improve_bid_cents=1,
            longshot_yes_max_cents=25,
        )
        # Retail bids up OTM YES lottery ticket: yes_bid=16c, yes_ask=22c -> no_bid=78c, no_ask=84c
        # Fair P(YES)=0.10 => Fair P(NO)=0.90. Passive NO bid should step to 79c (< 84c ask!)
        q = compute_maker_quote(
            ticker="KXBTCD-TEST-T86000",
            strike=86000.0,
            spot_price=85000.0,
            fair_prob_yes=0.10,
            yes_bid=0.16,
            yes_ask=0.22,
            no_bid=0.78,
            no_ask=0.84,
            mins_to_expiry=30.0,
            cfg=cfg,
        )
        self.assertIsNotNone(q)
        self.assertEqual(q.side, "NO")
        self.assertTrue(q.is_longshot_fade)
        self.assertTrue(q.is_round_number)
        self.assertLess(q.bid_cents, q.ask_cents)
        self.assertEqual(q.bid_cents, 79)
        self.assertGreater(q.net_edge, 0.08)

    def test_blocks_tight_spread_gamma_cutoff_and_cheap_longshot_buys(self):
        cfg = MakerConfig(min_spread_cents=2, min_bid_cents=15, cancel_cutoff_mins=5.0)
        # Tight 1c spread -> None
        self.assertIsNone(
            compute_maker_quote(
                ticker="T1", strike=85500, spot_price=85000, fair_prob_yes=0.10,
                yes_bid=0.19, yes_ask=0.20, no_bid=0.80, no_ask=0.81,
                mins_to_expiry=30.0, cfg=cfg,
            )
        )
        # Inside 5m gamma cutoff -> None
        self.assertIsNone(
            compute_maker_quote(
                ticker="T1", strike=85500, spot_price=85000, fair_prob_yes=0.10,
                yes_bid=0.16, yes_ask=0.22, no_bid=0.78, no_ask=0.84,
                mins_to_expiry=4.0, cfg=cfg,
            )
        )
        # Cheap YES longshot (<15c) blocked from buying
        q_cheap = compute_maker_quote(
            ticker="T1", strike=87000, spot_price=85000, fair_prob_yes=0.18,
            yes_bid=0.06, yes_ask=0.10, no_bid=0.90, no_ask=0.94,
            mins_to_expiry=30.0, cfg=cfg,
        )
        self.assertIsNone(q_cheap)

    def test_adverse_selection_cancel_rules(self):
        cfg = MakerConfig(cancel_cutoff_mins=5.0, max_adverse_spot_move_usd=150.0)

        # Gamma cutoff triggers cancel
        c1 = should_cancel_resting_order(
            side="NO", bid_cents=80, placed_spot=85000, current_spot=85010,
            mins_to_expiry=4.5, new_fair_prob=0.88, cfg=cfg,
        )
        self.assertTrue(c1.should_cancel)
        self.assertIn("gamma_cutoff", c1.reason)

        # Adverse BTC rally cancels resting NO bid
        c2 = should_cancel_resting_order(
            side="NO", bid_cents=80, placed_spot=85000, current_spot=85200,
            mins_to_expiry=25.0, new_fair_prob=0.85, cfg=cfg,
        )
        self.assertTrue(c2.should_cancel)
        self.assertIn("adverse_rally", c2.reason)

        # Vanished edge cancels resting bid
        c3 = should_cancel_resting_order(
            side="NO", bid_cents=80, placed_spot=85000, current_spot=85020,
            mins_to_expiry=25.0, new_fair_prob=0.78, cfg=cfg,
        )
        self.assertTrue(c3.should_cancel)
        self.assertIn("negative_edge", c3.reason)

        # Calm market with positive edge keeps resting bid
        c4 = should_cancel_resting_order(
            side="NO", bid_cents=80, placed_spot=85000, current_spot=85020,
            mins_to_expiry=25.0, new_fair_prob=0.88, cfg=cfg,
        )
        self.assertFalse(c4.should_cancel)

    def test_round_strike_and_multi_series_parsing(self):
        self.assertTrue(is_round_strike(85000.0))
        self.assertTrue(is_round_strike(85499.99))
        self.assertFalse(is_round_strike(85250.0))
        self.assertEqual(parse_series_list("KXBTCD, kxhighny , KXETHUSD"), ["KXBTCD", "KXHIGHNY", "KXETHUSD"])

    def test_passive_maker_fill_simulator_handles_fill_cancel_and_unfilled(self):
        # 3 tickers in chronological test DataFrame:
        #   T-FILL:   bid NO @79c at t=0; at t=1 no_ask drops to 78c -> PASSIVE FILL, y=0 (NO wins!)
        #   T-CANCEL: bid NO @79c at t=0; at t=1 spot jumps +$250 -> CANCELED before fill!
        #   T-UNFILL: bid NO @79c at t=0; at t=1 no_ask stays 84c -> UNFILLED!
        df = pd.DataFrame(
            [
                # T-FILL
                {"ticker": "T-FILL", "captured_at_ms": 1000, "mins_to_expiry": 30.0, "strike": 86000.0,
                 "spot_price": 85000.0, "yes_bid": 0.16, "yes_ask": 0.22, "no_bid": 0.78, "no_ask": 0.84,
                 "ret_5m": 0.0, "y": 0, "f0": 0.0},
                {"ticker": "T-FILL", "captured_at_ms": 2000, "mins_to_expiry": 25.0, "strike": 86000.0,
                 "spot_price": 84980.0, "yes_bid": 0.22, "yes_ask": 0.26, "no_bid": 0.74, "no_ask": 0.78,
                 "ret_5m": 0.0, "y": 0, "f0": 0.0},
                # T-CANCEL
                {"ticker": "T-CANCEL", "captured_at_ms": 1000, "mins_to_expiry": 30.0, "strike": 86000.0,
                 "spot_price": 85000.0, "yes_bid": 0.16, "yes_ask": 0.22, "no_bid": 0.78, "no_ask": 0.84,
                 "ret_5m": 0.0, "y": 1, "f0": 0.0},
                {"ticker": "T-CANCEL", "captured_at_ms": 2000, "mins_to_expiry": 25.0, "strike": 86000.0,
                 "spot_price": 85250.0, "yes_bid": 0.22, "yes_ask": 0.26, "no_bid": 0.74, "no_ask": 0.78,
                 "ret_5m": 0.0, "y": 1, "f0": 0.0},
                # T-UNFILL
                {"ticker": "T-UNFILL", "captured_at_ms": 1000, "mins_to_expiry": 30.0, "strike": 86000.0,
                 "spot_price": 85000.0, "yes_bid": 0.16, "yes_ask": 0.22, "no_bid": 0.78, "no_ask": 0.84,
                 "ret_5m": 0.0, "y": 0, "f0": 0.0},
                {"ticker": "T-UNFILL", "captured_at_ms": 2000, "mins_to_expiry": 25.0, "strike": 86000.0,
                 "spot_price": 84990.0, "yes_bid": 0.14, "yes_ask": 0.18, "no_bid": 0.82, "no_ask": 0.86,
                 "ret_5m": 0.0, "y": 0, "f0": 0.0},
            ]
        )
        # Model outputs P(YES)=0.10 => P(NO)=0.90
        res = backtest_passive_maker(_FixedModel(0.10), df, ["f0"])
        self.assertEqual(res["quotes_posted"], 3)
        self.assertEqual(res["fills"], 1)
        self.assertEqual(res["canceled_adverse"], 1)
        self.assertEqual(res["unfilled"], 1)
        self.assertEqual(res["longshot_fills"], 1)
        self.assertEqual(res["wins"], 1)
        self.assertGreater(res["net_pnl"], 0.15)

    def test_maker_runner_dry_run_cycle_and_cli_parsing(self):
        parser = build_parser()
        ns = parser.parse_args(["maker", "--once", "--interval", "20", "--series", "KXBTCD"])
        self.assertEqual(ns.command, "maker")
        self.assertTrue(ns.once)

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            paths = AppPaths(root, root / "cfg", root / "data", root / "models")
            paths.model_dir.mkdir(parents=True)
            with open(paths.classifier_model, "wb") as f:
                pickle.dump(CalibratedXGB(_FixedModel(0.10), _IdentityCal()), f)

            n = 80
            base_ts = int(datetime.now(timezone.utc).timestamp() * 1000) - n * 60_000
            prices = [85000.0 + ((i % 4) - 2) * 10.0 for i in range(n)]
            candle_df = pd.DataFrame(
                {
                    "timestampms": [base_ts + i * 60_000 for i in range(n)],
                    "open": prices, "high": prices, "low": prices, "close": prices,
                    "volume": [2.0] * n, "timestamp": [base_ts + i * 60_000 for i in range(n)],
                    "price": prices, "amount": [2.0] * n,
                }
            )
            close_iso = (datetime.now(timezone.utc) + timedelta(minutes=30)).strftime("%Y-%m-%dT%H:%M:%SZ")
            mock_signer = MagicMock()
            mock_resp = MagicMock()
            mock_resp.raise_for_status.return_value = None
            mock_resp.json.return_value = {
                "markets": [
                    {
                        "ticker": "KXBTCD-26JUN1015-T86000",
                        "close_time": close_iso,
                        "floor_strike": 86000.0,
                        "yes_bid_dollars": 0.16,
                        "yes_ask_dollars": 0.22,
                        "no_bid_dollars": 0.78,
                        "no_ask_dollars": 0.84,
                        "volume": 200,
                    }
                ]
            }
            mock_signer.get.return_value = mock_resp

            cfg = MakerConfig(dry_run=True)
            with (
                patch.object(maker_runner.KalshiSigner, "from_config", return_value=mock_signer),
                patch.object(maker_runner, "fetch_live_candles", return_value=candle_df),
                patch.object(maker_runner, "pick_device", return_value="cpu"),
            ):
                rc = maker_runner.run_maker_cycle(series_ticker="KXBTCD", cfg=cfg, paths=paths)

            self.assertEqual(rc, 0)
            con = sqlite3.connect(str(paths.maker_trader_db))
            rows = con.execute("SELECT side, bid_cents, ask_cents, is_longshot_fade, status FROM maker_orders").fetchall()
            con.close()
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0], ("NO", 79, 84, 1, "dry_run"))


if __name__ == "__main__":
    unittest.main()
