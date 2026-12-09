"""Unit tests for unified production safety gates, reconciliation, and orderbook modules."""

import sqlite3
import tempfile
import unittest
from pathlib import Path

import numpy as np

from kalshi_trader.config import TradingConfig
from kalshi_trader.gates import (
    apply_bullish_trend_gate,
    apply_regime_scaling,
    cap_top_n,
    check_expiry_caps,
    evaluate_strike_gates,
    reconcile_positions,
)
from kalshi_trader.kalshi_orderbook import (
    OrderbookSnapshot,
    imbalance_allows_bet,
    parse_orderbook_payload,
)
from kalshi_trader.l2_orderbook import (
    N_FEATURES,
    ob_features_at,
    ob_features_for_training,
)
from kalshi_trader.orderbook_collector import init_db, parse_book_snapshot, write_snapshot


class TestGatesAndReconciliation(unittest.TestCase):
    def setUp(self):
        self.cfg = TradingConfig()

    def test_conviction_gate_blocks_0400_regression(self):
        # clf_prob=0.614 => conviction=0.114 < 0.15
        dec = evaluate_strike_gates(
            strike=73700,
            current_price=73400,
            clf_prob=0.614,
            side="YES",
            model_prob=0.614,
            market_price=0.52,
            edge=0.094,
            macd_line=0.0,
            macd_signal=0.0,
            macd_hist=0.0,
            cfg=self.cfg,
            check_orderbook=False,
        )
        self.assertFalse(dec.allowed)
        self.assertEqual(dec.tag, "SKIP-CONV")

    def test_bearish_yes_below_and_no_proximity_gates(self):
        # YES with strike <= spot blocked by SKIP_BEARISH_YES_BELOW
        dec_yes = evaluate_strike_gates(
            strike=85000,
            current_price=85100,
            clf_prob=0.80,
            side="YES",
            model_prob=0.80,
            market_price=0.60,
            edge=0.20,
            macd_line=0.0,
            macd_signal=0.0,
            macd_hist=0.0,
            cfg=self.cfg,
            check_orderbook=False,
        )
        self.assertFalse(dec_yes.allowed)
        self.assertEqual(dec_yes.tag, "SKIP-BEARISH-YES")

        # NO with spot within $200 of strike blocked by NO_PROXIMITY_BUFFER
        dec_no = evaluate_strike_gates(
            strike=85150,
            current_price=85000,
            clf_prob=0.20,
            side="NO",
            model_prob=0.80,
            market_price=0.60,
            edge=0.20,
            macd_line=0.0,
            macd_signal=0.0,
            macd_hist=0.0,
            cfg=self.cfg,
            check_orderbook=False,
        )
        self.assertFalse(dec_no.allowed)
        self.assertEqual(dec_no.tag, "SKIP-NO-PROXIMITY")

        # NO with $300 buffer passes
        dec_ok = evaluate_strike_gates(
            strike=85300,
            current_price=85000,
            clf_prob=0.20,
            side="NO",
            model_prob=0.80,
            market_price=0.60,
            edge=0.20,
            macd_line=0.0,
            macd_signal=0.0,
            macd_hist=0.0,
            cfg=self.cfg,
            check_orderbook=False,
        )
        self.assertTrue(dec_ok.allowed)

    def test_macd_and_bullish_trend_gates(self):
        dec_up = evaluate_strike_gates(
            strike=85500,
            current_price=85000,
            clf_prob=0.20,
            side="NO",
            model_prob=0.80,
            market_price=0.60,
            edge=0.20,
            macd_line=120.0,
            macd_signal=40.0,
            macd_hist=80.0,
            cfg=self.cfg,
            check_orderbook=False,
        )
        self.assertFalse(dec_up.allowed)
        self.assertEqual(dec_up.tag, "SKIP-MACD")

        opps = [
            {"ticker": "A", "side": "NO", "edge": 0.15},
            {"ticker": "B", "side": "YES", "edge": 0.12},
        ]
        kept, logs = apply_bullish_trend_gate(opps, price_change_60min=650.0, cfg=self.cfg)
        self.assertEqual([o["ticker"] for o in kept], ["B"])
        self.assertEqual(len(logs), 1)

    def test_regime_scaling(self):
        s_norm, ext_norm = apply_regime_scaling(0.10, 50.0, self.cfg)
        self.assertAlmostEqual(s_norm, 0.10)
        self.assertFalse(ext_norm)

        s_low, ext_low = apply_regime_scaling(0.10, 15.0, self.cfg)
        self.assertAlmostEqual(s_low, 0.05)
        self.assertTrue(ext_low)

        s_high, ext_high = apply_regime_scaling(0.10, 85.0, self.cfg)
        self.assertAlmostEqual(s_high, 0.05)
        self.assertTrue(ext_high)

    def test_reconciliation_same_side_dedup_and_netting(self):
        # 2026-04-16 regression: same-side NO add blocked
        opps = [
            {"ticker": "KXBTCD-26APR1612-T74399.99", "side": "NO", "conviction": 0.20},
            {"ticker": "KXBTCD-26APR1612-T74499.99", "side": "NO", "conviction": 0.20},
        ]
        open_pos = {"KXBTCD-26APR1612-T74399.99": -3}
        kept, _ = reconcile_positions(opps, open_pos, self.cfg)
        self.assertEqual([o["ticker"] for o in kept], ["KXBTCD-26APR1612-T74499.99"])

        # Weak opposing blocked, strong opposing (>= 2 * 0.15 = 0.30) nets
        opps_opp = [
            {"ticker": "K1", "side": "NO", "conviction": 0.18},
            {"ticker": "K2", "side": "NO", "conviction": 0.35},
        ]
        kept2, _ = reconcile_positions(opps_opp, {"K1": 5, "K2": 5}, self.cfg)
        self.assertEqual(len(kept2), 1)
        self.assertEqual(kept2[0]["ticker"], "K2")
        self.assertTrue(kept2[0].get("_netted"))

        # Block-only mode rejects even strong opposing
        cfg_block = TradingConfig(net_reconciliation=False)
        kept3, _ = reconcile_positions(opps_opp, {"K1": 5, "K2": 5}, cfg_block)
        self.assertEqual(kept3, [])

    def test_top_n_and_expiry_caps(self):
        opps = [{"ticker": f"T{i}", "edge": 0.2 - i * 0.01} for i in range(6)]
        kept, dropped = cap_top_n(opps, 3)
        self.assertEqual(len(kept), 3)
        self.assertEqual(dropped, 3)

        d1 = check_expiry_caps(
            ticker="KXBTCD-26APR1504-T73699.99",
            side="NO",
            cost=15.0,
            expiry_cost={"KXBTCD-26APR1504": 40.0},
            expiry_cap=50.0,
            no_count_by_expiry={},
            max_no_bets_per_expiry=2,
        )
        self.assertFalse(d1.allowed)
        self.assertEqual(d1.tag, "SKIP-EXPIRY-CAP")

        d2 = check_expiry_caps(
            ticker="KXBTCD-26APR1504-T73699.99",
            side="NO",
            cost=5.0,
            expiry_cost={"KXBTCD-26APR1504": 10.0},
            expiry_cap=50.0,
            no_count_by_expiry={"KXBTCD-26APR1504": 2},
            max_no_bets_per_expiry=2,
        )
        self.assertFalse(d2.allowed)
        self.assertEqual(d2.tag, "SKIP-NO-CAP")

    def test_kalshi_orderbook_imbalance_gate(self):
        payload = {
            "orderbook": {
                "yes": [[55, 800], [54, 200]],
                "no": [[44, 150], [43, 50]],
            }
        }
        snap = parse_orderbook_payload("KXBTCD-TEST", payload, fetched_at=1000.0)
        self.assertIsNotNone(snap)
        self.assertAlmostEqual(snap.yes_imbalance, 1000 / 1200, places=4)
        self.assertEqual(snap.market_spread, 1)

        # Crowd is 83% YES -> NO bet suppressed, YES allowed
        ok_no, _ = imbalance_allows_bet(snap, "NO", threshold=0.65)
        ok_yes, _ = imbalance_allows_bet(snap, "YES", threshold=0.65)
        self.assertFalse(ok_no)
        self.assertTrue(ok_yes)

        # Thin spread (>30c) fails open
        thin = OrderbookSnapshot("T", 900, 100, 0.90, 30, 30, 40, 1000.0)
        ok_thin, _ = imbalance_allows_bet(thin, "NO", threshold=0.65)
        self.assertTrue(ok_thin)

        # None fails open
        self.assertTrue(imbalance_allows_bet(None, "NO")[0])

    def test_gemini_l2_orderbook_db_roundtrip(self):
        with tempfile.TemporaryDirectory() as td:
            db_path = Path(td) / "orderbook.db"
            conn = init_db(db_path)
            raw_book = {
                "bids": [{"price": "85000.0", "amount": "2.0"}, {"price": "84999.0", "amount": "1.0"}],
                "asks": [{"price": "85002.0", "amount": "1.0"}, {"price": "85003.0", "amount": "1.0"}],
            }
            snap = parse_book_snapshot(raw_book, ts_ms=1_700_000_000_000)
            self.assertIsNotNone(snap)
            write_snapshot(conn, snap)
            conn.close()

            feats = ob_features_at(1_700_000_010_000, db_path=db_path)
            self.assertIsNotNone(feats)
            self.assertEqual(feats.shape, (N_FEATURES,))
            self.assertAlmostEqual(float(feats[4]), 10.0, places=2)  # 10s staleness

            # Too stale (>300s) -> None
            self.assertIsNone(ob_features_at(1_700_000_500_000, db_path=db_path))

            # Batch join
            batch = ob_features_for_training(
                np.array([1_700_000_010_000, 1_700_000_900_000], dtype=np.int64),
                db_path=db_path,
            )
            self.assertEqual(batch.shape, (2, N_FEATURES))
            self.assertFalse(np.isnan(batch[0]).any())
            self.assertTrue(np.isnan(batch[1]).all())


if __name__ == "__main__":
    unittest.main()
