"""Unit tests for streak breaker, HWM drawdown, RSA-PSS signing, DB, and settlement parsing."""

import base64
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import MagicMock

from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import padding, rsa

from kalshi_trader.auth import KalshiSigner
from kalshi_trader.config import TradingConfig
from kalshi_trader.db import daily_loss, insert_run, insert_trade, open_db, update_run_summary
from kalshi_trader.kalshi_client import (
    event_ticker_of,
    fetch_positions_snapshot,
    parse_next_settlement,
)
from kalshi_trader.mock_trader import open_mock_db, settle_pending_mock_trades
from kalshi_trader.paper_trader import normalize_price_dollars
from kalshi_trader.streak import check_streak, dominant_side_from_list, update_hwm


class TestStreakAuthAndDb(unittest.TestCase):
    def test_hwm_ratchets_up_and_computes_drawdown(self):
        with tempfile.TemporaryDirectory() as td:
            hwm_path = Path(td) / "hwm.json"
            hwm1, dd1 = update_hwm(100.0, hwm_path=hwm_path)
            self.assertEqual(hwm1, 100.0)
            self.assertEqual(dd1, 0.0)

            hwm2, dd2 = update_hwm(120.0, hwm_path=hwm_path)
            self.assertEqual(hwm2, 120.0)
            self.assertEqual(dd2, 0.0)

            hwm3, dd3 = update_hwm(84.0, hwm_path=hwm_path)
            self.assertEqual(hwm3, 120.0)
            self.assertAlmostEqual(dd3, 0.30, places=4)

    def test_streak_breaker_0415_evening_regression_and_cooldown_expiry(self):
        with tempfile.TemporaryDirectory() as td:
            sp = Path(td) / "streak.json"
            cfg = TradingConfig(consec_loss_halt=2, bias_cooldown_mins=60)
            t0 = datetime(2026, 4, 15, 20, 0, 0)
            all_no = ["NO"] * 12

            # First settlement loss
            ok, _, _ = check_streak(42.56, 24.90, cfg=cfg, streak_path=sp, recent_sides=all_no, now_fn=lambda: t0)
            self.assertTrue(ok)
            ok, s, _ = check_streak(27.66, 0.0, cfg=cfg, streak_path=sp, recent_sides=all_no, now_fn=lambda: t0 + timedelta(minutes=10))
            self.assertTrue(ok)
            self.assertEqual(s["consecutive_losses"], 1)
            self.assertEqual(s["last_loss_side"], "NO")

            # Second consecutive loss -> HALT
            ok, _, _ = check_streak(32.83, 15.23, cfg=cfg, streak_path=sp, recent_sides=all_no, now_fn=lambda: t0 + timedelta(hours=1))
            self.assertTrue(ok)
            t_halt = t0 + timedelta(hours=1, minutes=10)
            ok, s, _ = check_streak(19.60, 0.0, cfg=cfg, streak_path=sp, recent_sides=all_no, now_fn=lambda: t_halt)
            self.assertFalse(ok)
            self.assertEqual(s["consecutive_losses"], 2)
            self.assertIsNotNone(s["cooldown_until"])

            # Still blocked during cooldown
            ok, _, _ = check_streak(19.60, 0.0, cfg=cfg, streak_path=sp, recent_sides=[], now_fn=lambda: t_halt + timedelta(minutes=30))
            self.assertFalse(ok)

            # Resumes and resets after cooldown expires
            ok, s, _ = check_streak(19.60, 0.0, cfg=cfg, streak_path=sp, recent_sides=[], now_fn=lambda: t_halt + timedelta(minutes=61))
            self.assertTrue(ok)
            self.assertEqual(s["consecutive_losses"], 0)
            self.assertIsNone(s["cooldown_until"])

    def test_dominant_side_thresholds(self):
        self.assertIsNone(dominant_side_from_list(["YES", "NO", "YES", "NO"]))
        self.assertEqual(dominant_side_from_list(["NO"] * 7 + ["YES"] * 3), "NO")
        self.assertEqual(dominant_side_from_list(["YES"] * 8 + ["NO"] * 2), "YES")

    def test_rsa_pss_signer_verifies_cryptographically(self):
        key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
        pem = key.private_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PrivateFormat.PKCS8,
            encryption_algorithm=serialization.NoEncryption(),
        )
        with tempfile.TemporaryDirectory() as td:
            key_path = Path(td) / "test_key.pem"
            key_path.write_bytes(pem)
            signer = KalshiSigner("test-key-1234", key_path)
            try:
                url = "https://api.elections.kalshi.com/trade-api/v2/portfolio/balance?foo=1"
                headers = signer.auth_headers("GET", url)
                self.assertEqual(headers["KALSHI-ACCESS-KEY"], "test-key-1234")
                sig = base64.b64decode(headers["KALSHI-ACCESS-SIGNATURE"])
                msg = f"{headers['KALSHI-ACCESS-TIMESTAMP']}GET/trade-api/v2/portfolio/balance".encode()
                # Raises InvalidSignature if anything in signing is wrong
                key.public_key().verify(
                    sig,
                    msg,
                    padding.PSS(mgf=padding.MGF1(hashes.SHA256()), salt_length=32),
                    hashes.SHA256(),
                )
            finally:
                signer.close()

    def test_auto_trader_db_and_daily_loss(self):
        with tempfile.TemporaryDirectory() as td:
            con = open_db(Path(td) / "auto_trader.db")
            try:
                run_id = insert_run(
                    con,
                    {
                        "current_price": 85000.0,
                        "mins_to_expiry": 30.0,
                        "rsi": 52.0,
                        "volatility": 40.0,
                        "momentum": 20.0,
                    },
                    opportunity_count=2,
                    dry_run=False,
                )
                opp = {
                    "ticker": "KXBTCD-26JUN0218-T85250",
                    "strike": 85250.0,
                    "side": "YES",
                    "model_prob": 0.72,
                    "edge": 0.12,
                    "stake_pct": 0.05,
                }
                insert_trade(
                    con,
                    run_id=run_id,
                    opp=opp,
                    count=4,
                    price_cents=60,
                    cost_dollars=2.40,
                    contract_price=0.60,
                    order_id="ord-1",
                    status="placed",
                    error=None,
                )
                insert_trade(
                    con,
                    run_id=run_id,
                    opp=opp,
                    count=4,
                    price_cents=60,
                    cost_dollars=2.40,
                    contract_price=0.60,
                    order_id=None,
                    status="dry_run",
                    error=None,
                )
                update_run_summary(con, run_id, 1, 2.40)
                self.assertAlmostEqual(daily_loss(con), 2.40, places=4)
            finally:
                con.close()

    def test_market_parsing_positions_snapshot_and_mock_settlement(self):
        now = datetime(2026, 6, 2, 16, 15, 0, tzinfo=timezone.utc)
        raw = [
            {"ticker": "TOO_SOON", "close_time": "2026-06-02T16:20:00Z", "floor_strike": 85000, "yes_ask_dollars": 0.5, "no_ask_dollars": 0.5},
            {"ticker": "KXBTCD-26JUN0217-T85250", "close_time": "2026-06-02T17:00:00Z", "floor_strike": 85250, "yes_ask_dollars": 0.45, "no_ask_dollars": 0.55},
            {"ticker": "KXBTCD-26JUN0217-T85000", "close_time": "2026-06-02T17:00:00Z", "floor_strike": 85000, "yes_ask_dollars": 0.60, "no_ask_dollars": 0.40},
            {"ticker": "TOO_FAR", "close_time": "2026-06-02T22:00:00Z", "floor_strike": 85000, "yes_ask_dollars": 0.5, "no_ask_dollars": 0.5},
        ]
        ct, mins, mkts = parse_next_settlement(raw, cutoff_minutes=10, max_window_minutes=90, now_utc=now)
        self.assertIsNotNone(ct)
        self.assertAlmostEqual(mins, 45.0, places=2)
        self.assertEqual([m["strike"] for m in mkts], [85000.0, 85250.0])
        self.assertEqual(event_ticker_of("KXBTCD-26JUN0217-T85000"), "KXBTCD-26JUN0217")

        # Single-call positions snapshot
        mock_signer = MagicMock()
        mock_resp = MagicMock()
        mock_resp.json.return_value = {
            "event_positions": [{"event_ticker": "EV1", "total_cost_dollars": 12.5}],
            "market_positions": [{"ticker": "EV1-T85000", "position": -4}],
        }
        mock_signer.get.return_value = mock_resp
        snap = fetch_positions_snapshot(mock_signer)
        self.assertAlmostEqual(snap.total_open_cost, 12.5)
        self.assertEqual(snap.market_positions, {"EV1-T85000": -4})
        self.assertEqual(snap.cost_by_event, {"EV1": 12.5})
        self.assertEqual(mock_signer.get.call_count, 1)

        # Paper trader price normalization (cents vs dollars)
        self.assertAlmostEqual(normalize_price_dollars({"yes_ask": 55}, "yes"), 0.55)
        self.assertAlmostEqual(normalize_price_dollars({"yes_ask_dollars": 0.42}, "yes"), 0.42)

        # Mock trader settlement resolution
        with tempfile.TemporaryDirectory() as td:
            mcon = open_mock_db(Path(td) / "mock.db", start_balance=100.0)
            mcon.execute(
                """INSERT INTO mock_trades
                   (placed_at, ticker, strike, side, count, price_cents, cost_dollars, status)
                   VALUES ('2026-06-02T16:00:00Z', 'T-WIN', 85000, 'NO', 5, 40, 2.0, 'pending')"""
            )
            mcon.commit()
            s_mock = MagicMock()
            s_resp = MagicMock()
            s_resp.json.return_value = {"market": {"result": "no"}}
            s_mock.get.return_value = s_resp
            resolved, payout = settle_pending_mock_trades(mcon, s_mock)
            self.assertEqual(resolved, 1)
            # C-2: 5ct @ 40c incurs $0.09 Kalshi taker fee -> payout $4.91, net PnL +$2.91
            self.assertAlmostEqual(payout, 4.91)
            row = mcon.execute("SELECT status, pnl FROM mock_trades WHERE ticker='T-WIN'").fetchone()
            self.assertEqual(row[0], "win")
            self.assertAlmostEqual(row[1], 2.91)
            mcon.close()


if __name__ == "__main__":
    unittest.main()
