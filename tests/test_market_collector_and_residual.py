"""Unit and end-to-end tests for Kalshi market snapshot collector, MAX_EDGE gate, and real-price residual trainer."""

import math
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from kalshi_trader.cli import build_parser
from kalshi_trader.config import TradingConfig
from kalshi_trader.gates import evaluate_strike_gates
from kalshi_trader.market_collector import (
    backfill_settlements,
    build_snapshot_rows,
    compute_spot_context,
    init_db,
    insert_snapshots,
)
from kalshi_trader.model_loader import ResidualXGB, load_classifier
from training.train_residual import (
    kalshi_taker_fee,
    split_by_expiry_chronological,
    train_and_evaluate,
)


class TestMarketCollectorAndResidualTrainer(unittest.TestCase):
    def test_max_edge_gate_blocks_extreme_adverse_selection(self):
        cfg = TradingConfig(min_edge=0.05, max_edge=0.25)
        # 28% claimed edge > 25% cap -> blocked
        dec_hi = evaluate_strike_gates(
            strike=85500,
            current_price=85000,
            clf_prob=0.80,
            side="YES",
            model_prob=0.80,
            market_price=0.52,
            edge=0.28,
            macd_line=0.0,
            macd_signal=0.0,
            macd_hist=0.0,
            cfg=cfg,
            check_orderbook=False,
        )
        self.assertFalse(dec_hi.allowed)
        self.assertEqual(dec_hi.tag, "SKIP-MAX-EDGE")

        # 18% edge inside [5%, 25%] -> allowed
        dec_ok = evaluate_strike_gates(
            strike=85500,
            current_price=85000,
            clf_prob=0.70,
            side="YES",
            model_prob=0.70,
            market_price=0.52,
            edge=0.18,
            macd_line=0.0,
            macd_signal=0.0,
            macd_hist=0.0,
            cfg=cfg,
            check_orderbook=False,
        )
        self.assertTrue(dec_ok.allowed)

    def test_kalshi_taker_fee_schedule(self):
        # At p=0.50, 0.07 * 0.25 = $0.0175 -> rounds up to $0.02 per contract
        self.assertAlmostEqual(kalshi_taker_fee(0.50, 1, 0.07), 0.02, places=4)
        # At p=0.10, 0.07 * 0.09 = $0.0063 -> rounds up to $0.01 per contract
        self.assertAlmostEqual(kalshi_taker_fee(0.10, 1, 0.07), 0.01, places=4)
        self.assertEqual(kalshi_taker_fee(0.0, 1, 0.07), 0.0)
        self.assertEqual(kalshi_taker_fee(1.0, 1, 0.07), 0.0)

    def test_market_collector_snapshot_capture_and_settlement_backfill(self):
        n = 80
        base_ts = 1_780_000_000_000
        prices = [85000.0 + math.sin(i / 5.0) * 120.0 + i * 2.0 for i in range(n)]
        candle_df = pd.DataFrame(
            {
                "timestampms": [base_ts + i * 60_000 for i in range(n)],
                "close": prices,
                "volume": [2.0] * n,
            }
        )
        spot_ctx = compute_spot_context(candle_df)
        self.assertGreater(spot_ctx["rv_5m"], 0.0)
        self.assertGreater(spot_ctx["rv_60m"], 0.0)

        now_dt = datetime(2026, 6, 10, 15, 0, 0, tzinfo=timezone.utc)
        now_ms = int(now_dt.timestamp() * 1000)
        close_iso = (now_dt + timedelta(minutes=30)).strftime("%Y-%m-%dT%H:%M:%SZ")
        far_iso = (now_dt + timedelta(hours=6)).strftime("%Y-%m-%dT%H:%M:%SZ")

        raw_markets = [
            {
                "ticker": "KXBTCD-26JUN1015-T85250",
                "close_time": close_iso,
                "floor_strike": 85250.0,
                "yes_bid_dollars": 0.44,
                "yes_ask_dollars": 0.46,
                "no_bid_dollars": 0.54,
                "no_ask_dollars": 0.56,
                "volume": 300,
                "volume_24h_fp": 1500,
                "open_interest_fp": 400,
            },
            # Beyond 120m horizon -> skipped
            {
                "ticker": "KXBTCD-26JUN1021-T85250",
                "close_time": far_iso,
                "floor_strike": 85250.0,
                "yes_bid_dollars": 0.44,
                "yes_ask_dollars": 0.46,
            },
            # Beyond 2.5% strike distance -> skipped
            {
                "ticker": "KXBTCD-26JUN1015-T95000",
                "close_time": close_iso,
                "floor_strike": 95000.0,
                "yes_bid_dollars": 0.02,
                "yes_ask_dollars": 0.04,
            },
        ]

        rows = build_snapshot_rows(raw_markets, spot_ctx, captured_at_ms=now_ms)
        self.assertEqual(len(rows), 1)
        self.assertAlmostEqual(rows[0]["yes_mid"], 0.45, places=4)
        self.assertAlmostEqual(rows[0]["spread"], 0.02, places=4)

        with tempfile.TemporaryDirectory() as td:
            con = init_db(Path(td) / "kalshi_markets.db")
            try:
                self.assertEqual(insert_snapshots(con, rows), 1)

                # Simulate time moving past close_time + grace
                future_ms = rows[0]["close_time_ms"] + 180_000
                with patch(
                    "kalshi_trader.market_collector._http_get_json",
                    return_value={"market": {"result": "yes"}},
                ):
                    n_settled = backfill_settlements(con, now_ms=future_ms)
                self.assertEqual(n_settled, 1)

                res = con.execute(
                    "SELECT result FROM market_settlements WHERE ticker=?",
                    ("KXBTCD-26JUN1015-T85250",),
                ).fetchone()
                self.assertEqual(res["result"], "yes")
            finally:
                con.close()

    def test_residual_trainer_end_to_end_chronological_and_fee_aware(self):
        rng = np.random.default_rng(1234)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            db_path = root / "kalshi_markets.db"
            model_out = root / "models" / "residual_model.pkl"
            metrics_out = root / "models" / "residual_metrics.json"

            con = init_db(db_path)
            # Generate 40 distinct chronological hourly expiries x 10 strikes = 400 rows
            # Inject a clean synthetic residual signal on `ret_5m` so the residual
            # model learns a non-trivial adjustment on top of `yes_mid`.
            base_close_ms = 1_780_000_000_000
            snap_rows = []
            settle_rows = []
            for e in range(40):
                close_ms = base_close_ms + e * 3_600_000
                cap_ms = close_ms - 30 * 60_000
                ev_tkr = f"KXBTCD-TEST{e:03d}"
                spot = 85000.0
                for s_idx in range(10):
                    strike = 84500.0 + s_idx * 100.0
                    tkr = f"{ev_tkr}-T{int(strike)}"
                    dist = (strike - spot) / spot
                    # Market mid roughly reflects distance
                    mkt_logit = -dist * 220.0
                    yes_mid = float(np.clip(1.0 / (1.0 + math.exp(-mkt_logit)), 0.08, 0.92))
                    ret_5m = float(rng.normal(0.0, 0.004))
                    # True probability includes momentum shift that market under-prices
                    true_logit = mkt_logit + ret_5m * 280.0
                    true_p = 1.0 / (1.0 + math.exp(-true_logit))
                    outcome = "yes" if rng.random() < true_p else "no"

                    yes_ask = min(0.98, round(yes_mid + 0.01, 4))
                    yes_bid = max(0.02, round(yes_mid - 0.01, 4))
                    no_ask = round(1.0 - yes_bid, 4)
                    no_bid = round(1.0 - yes_ask, 4)

                    snap_rows.append(
                        {
                            "captured_at_ms": cap_ms,
                            "ticker": tkr,
                            "event_ticker": ev_tkr,
                            "close_time_ms": close_ms,
                            "mins_to_expiry": 30.0,
                            "strike": strike,
                            "spot_price": spot,
                            "strike_dist_pct": dist,
                            "yes_bid": yes_bid,
                            "yes_ask": yes_ask,
                            "no_bid": no_bid,
                            "no_ask": no_ask,
                            "yes_mid": yes_mid,
                            "spread": round(yes_ask - yes_bid, 4),
                            "volume": 200.0,
                            "volume_24h": 1000.0,
                            "open_interest": 300.0,
                            "rv_5m": 0.002,
                            "rv_15m": 0.0035,
                            "rv_60m": 0.006,
                            "ret_5m": ret_5m,
                            "ret_15m": ret_5m * 1.2,
                            "ret_60m": ret_5m * 0.8,
                            "rsi_14": 50.0 + ret_5m * 2000.0,
                            "macd_hist": ret_5m * 5000.0,
                            "ob_spread_bps": None,
                            "ob_bid_imbalance": None,
                            "ob_depth_ratio_log": None,
                        }
                    )
                    settle_rows.append(
                        (tkr, ev_tkr, strike, close_ms, outcome, "2026-06-10T00:00:00Z")
                    )

            insert_snapshots(con, snap_rows)
            con.executemany(
                "INSERT INTO market_settlements VALUES (?,?,?,?,?,?)", settle_rows
            )
            con.commit()
            con.close()

            metrics = train_and_evaluate(
                db_path=db_path,
                model_out=model_out,
                metrics_out=metrics_out,
                min_edge=0.05,
                max_edge=0.25,
                min_test_bets=5,
                force=True,
                use_gpu=False,
            )

            self.assertTrue(metrics_out.exists())
            self.assertTrue(model_out.exists())
            self.assertEqual(metrics["expiries"]["train"] + metrics["expiries"]["val"] + metrics["expiries"]["test"], 40)
            self.assertIn("brier_skill_vs_market", metrics["test_metrics"])
            self.assertIn("total_fees", metrics["backtest_real_asks"])

            # Verify pickled ResidualXGB reloads cleanly via model_loader
            loaded = load_classifier(model_out)
            self.assertIsInstance(loaded, ResidualXGB)
            sample_X = np.zeros((2, len(loaded.feature_names)), dtype="float32")
            sample_X[:, loaded.mid_col_idx] = [0.25, 0.75]
            probs = loaded.predict_proba(sample_X)
            self.assertEqual(probs.shape, (2, 2))
            self.assertTrue(np.all((probs > 0.0) & (probs < 1.0)))

    def test_chronological_expiry_split_has_zero_overlap(self):
        df = pd.DataFrame(
            {
                "close_time_ms": [100, 100, 200, 200, 300, 300, 400, 400, 500, 500],
                "y": [0, 1] * 5,
            }
        )
        tr, va, te = split_by_expiry_chronological(df)
        self.assertLess(tr["close_time_ms"].max(), va["close_time_ms"].min())
        self.assertLess(va["close_time_ms"].max(), te["close_time_ms"].min())

    def test_cli_parses_new_subcommands(self):
        parser = build_parser()
        ns1 = parser.parse_args(["collect-markets", "--once", "--series", "KXBTCD"])
        self.assertEqual(ns1.command, "collect-markets")
        self.assertTrue(ns1.once)
        ns2 = parser.parse_args(["train-residual", "--min-edge", "0.06", "--max-edge", "0.22"])
        self.assertEqual(ns2.command, "train-residual")
        self.assertAlmostEqual(ns2.max_edge, 0.22)


if __name__ == "__main__":
    unittest.main()
