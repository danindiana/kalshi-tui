"""
Regression tests for every Critical (C-1..C-4), High (H-1..H-14), and key Medium
finding remediated from postmortems/05_ADVERSARIAL_CODE_AUDIT.md.
"""

from __future__ import annotations

import asyncio
import json
import os
import sqlite3
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd

from kalshi_trader import auto_trader, maker_runner, paper_trader
from kalshi_trader.bracket_scanner import (
    BracketMarket,
    detect_partition_mispricings,
    is_collectively_exhaustive,
)
from kalshi_trader.config import AppPaths, MakerConfig, TradingConfig
from kalshi_trader.db import open_db as open_auto_trader_db
from kalshi_trader.device import evict_ollama, pick_device
from kalshi_trader.fees import kalshi_maker_fee, kalshi_taker_fee, normalize_kalshi_price
from kalshi_trader.kalshi_client import PositionsSnapshot, fetch_positions_snapshot
from kalshi_trader.kalshi_orderbook import parse_orderbook_payload
from kalshi_trader.maker_strategy import _pick_passive_bid_cents
from kalshi_trader.market_collector import (
    backfill_settlements,
    build_snapshot_rows,
    init_db as init_market_db,
    insert_snapshots,
)
from kalshi_trader.mock_trader import open_mock_db, settle_pending_mock_trades
from kalshi_trader.model_loader import bucket_for
from kalshi_trader.risk import size_order_contracts
from kalshi_trader.simulation import simulate_contract_trade
from kalshi_trader.streak import load_streak, save_streak, update_hwm
from training.train_residual import backtest_real_prices, load_joined_dataset


class _FixedProbModel:
    def __init__(self, prob_yes: float) -> None:
        self.prob_yes = prob_yes

    def predict_proba(self, X):
        n = len(X)
        return np.column_stack([np.full(n, 1.0 - self.prob_yes), np.full(n, self.prob_yes)])


class TestCriticalRemediations(unittest.TestCase):
    @staticmethod
    def _calm_candles(price: float = 85000.0) -> pd.DataFrame:
        now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
        return pd.DataFrame(
            {
                "timestampms": [now_ms - (200 - i) * 60_000 for i in range(200)],
                "open": [price] * 200,
                "high": [price + 10.0] * 200,
                "low": [price - 10.0] * 200,
                "close": [price] * 200,
                "volume": [10.0] * 200,
            }
        )

    def test_c1_auto_trader_uses_real_no_ask_not_one_minus_yes_ask(self):
        """Wide-spread market: yes_ask=0.40, no_ask=0.80. True NO cost is 80c (not 60c)."""
        cfg = TradingConfig(
            allow_cpu_fallback=True,
            min_edge=0.05,
            max_edge=0.25,
            min_conviction=0.10,
            no_proximity_buffer=0.0,
            taker_fee_rate=0.0,
        )
        # Model says P(YES)=0.25 => P(NO)=0.75.
        # Against bogus 1 - yes_ask = 0.60, edge would look like +15% (FALSE POSITIVE).
        # Against real no_ask = 0.80, edge is -5% (MUST BE REJECTED).
        markets = [
            {
                "ticker": "KXBTCD-TEST-T86000",
                "strike": 86000.0,
                "yes_price": 0.40,
                "no_price": 0.80,
                "yes_bid": 0.20,
                "no_bid": 0.60,
            }
        ]
        settle = datetime.now(timezone.utc) + timedelta(minutes=30)
        with (
            patch.object(auto_trader, "fetch_live_candles", return_value=self._calm_candles()),
            patch.object(auto_trader, "pick_device", return_value="cpu"),
            patch.object(auto_trader, "load_classifier", return_value=_FixedProbModel(0.25)),
            patch.object(auto_trader, "detect_expected_features", return_value=(8, 0)),
        ):
            res1 = auto_trader.run_classifier(
                None, settle, 30.0, markets, cfg=cfg, clf_path=Path("/dev/null")
            )
            self.assertEqual(res1["opportunities"], [])

            # When real no_ask = 0.60, edge = 0.75 - 0.60 = +0.15 -> accepted with market_price=0.60
            markets[0]["no_price"] = 0.60
            res2 = auto_trader.run_classifier(
                None, settle, 30.0, markets, cfg=cfg, clf_path=Path("/dev/null")
            )
        opps2 = res2["opportunities"]
        self.assertEqual(len(opps2), 1)
        self.assertAlmostEqual(opps2[0]["market_price"], 0.60)
        self.assertAlmostEqual(opps2[0]["edge"], 0.15)

    def test_c2_taker_fees_deducted_in_auto_trader_and_simulation(self):
        """Borderline 6% gross edge disappears after ~2c Kalshi taker fee at 50c."""
        cfg = TradingConfig(
            allow_cpu_fallback=True,
            min_edge=0.05,
            max_edge=0.25,
            min_conviction=0.05,
            skip_bearish_yes_below=False,
            taker_fee_rate=0.07,
        )
        # P(YES)=0.56, yes_ask=0.50 -> gross edge=6%, fee=ceil(0.07*0.25*100)/100 = $0.02 -> net edge=4% < 5%
        markets = [
            {
                "ticker": "KXBTCD-FEE-T86000",
                "strike": 86000.0,
                "yes_price": 0.50,
                "no_price": 0.50,
            }
        ]
        settle = datetime.now(timezone.utc) + timedelta(minutes=30)
        with (
            patch.object(auto_trader, "fetch_live_candles", return_value=self._calm_candles()),
            patch.object(auto_trader, "pick_device", return_value="cpu"),
            patch.object(auto_trader, "load_classifier", return_value=_FixedProbModel(0.56)),
            patch.object(auto_trader, "detect_expected_features", return_value=(8, 0)),
        ):
            res = auto_trader.run_classifier(
                None, settle, 30.0, markets, cfg=cfg, clf_path=Path("/dev/null")
            )
        self.assertEqual(res["opportunities"], [])

        # Simulation also deducts taker fees on both wins and losses
        res_win = simulate_contract_trade(
            prediction=86500.0,
            actual_settlement_price=87000.0,
            strike=86000.0,
            mae=300.0,
            market_yes_price=0.50,
            bankroll=100.0,
            fee_rate=0.07,
        )
        self.assertIsNotNone(res_win)
        self.assertTrue(res_win.won)
        self.assertGreater(res_win.fee, 0.0)
        expected_fee = kalshi_taker_fee(0.50, res_win.contracts, 0.07)
        self.assertAlmostEqual(res_win.fee, expected_fee, places=4)
        self.assertAlmostEqual(
            res_win.pnl,
            res_win.contracts * 1.0 - res_win.cost - expected_fee,
            places=4,
        )

    def test_c3_residual_backtest_uses_production_evaluate_strike_gates(self):
        """backtest_real_prices must enforce no_proximity_buffer & MACD via gates.evaluate_strike_gates."""
        df = pd.DataFrame(
            [
                {
                    "ticker": "KXBTCD-CLOSE-NO",
                    "strike": 85100.0,
                    "spot_price": 85000.0,  # within default $200 no_proximity_buffer!
                    "yes_mid": 0.40,
                    "yes_ask": 0.42,
                    "no_ask": 0.60,
                    "macd_hist": 0.0,
                    "y": 0,
                },
                {
                    "ticker": "KXBTCD-MACD-NO",
                    "strike": 86000.0,
                    "spot_price": 85000.0,  # safe distance, but strong MACD uptrend suppresses NO!
                    "yes_mid": 0.40,
                    "yes_ask": 0.42,
                    "no_ask": 0.60,
                    "macd_hist": 80.0,
                    "y": 0,
                },
                {
                    "ticker": "KXBTCD-VALID-NO",
                    "strike": 86000.0,
                    "spot_price": 85000.0,
                    "yes_mid": 0.40,
                    "yes_ask": 0.42,
                    "no_ask": 0.60,
                    "macd_hist": 0.0,
                    "y": 0,
                },
            ]
        )
        model = _FixedProbModel(0.20)  # P(NO)=0.80, no_ask=0.60, fee=0.02 -> edge=0.18
        bt = backtest_real_prices(model, df, ["yes_mid"], fee_rate=0.07)
        # Only KXBTCD-VALID-NO should pass production gates!
        self.assertEqual(bt["bets"], 1)
        self.assertEqual(bt["wins"], 1)

    def test_c4_size_order_contracts_never_exceeds_caps(self):
        """size_order_contracts must never force 1 contract or min_stake above remaining budget/caps."""
        # Remaining run budget is $0.50, contract is 80c -> unaffordable -> 0 contracts!
        cnt, cost, cents, _ = size_order_contracts(
            bankroll=100.0,
            stake_pct=0.10,
            max_stake=25.0,
            remaining_run_budget=0.50,
            contract_price=0.80,
            side="NO",
            max_yes_stake_dollars=2.50,
            fee_rate=0.07,
        )
        self.assertEqual(cnt, 0)
        self.assertEqual(cost, 0.0)
        self.assertEqual(cents, 0)

        # YES cap is $0.40, contract is 60c -> unaffordable -> 0 contracts (never forced to 1!)
        cnt2, cost2, _, capped = size_order_contracts(
            bankroll=100.0,
            stake_pct=0.10,
            max_stake=25.0,
            remaining_run_budget=50.0,
            contract_price=0.60,
            side="YES",
            max_yes_stake_dollars=0.40,
            fee_rate=0.07,
        )
        self.assertEqual(cnt2, 0)
        self.assertEqual(cost2, 0.0)
        self.assertTrue(capped)

        # Total outlay (cost + fee) must NEVER exceed hard ceiling
        cnt3, cost3, _, _ = size_order_contracts(
            bankroll=500.0,
            stake_pct=0.10,
            max_stake=2.00,
            remaining_run_budget=2.00,
            contract_price=0.50,
            side="NO",
            max_yes_stake_dollars=2.50,
            fee_rate=0.07,
        )
        fee3 = kalshi_taker_fee(0.50, cnt3, 0.07)
        self.assertGreater(cnt3, 0)
        self.assertLessEqual(cost3 + fee3, 2.00 + 1e-9)


class TestHighRemediations(unittest.TestCase):
    def test_h1_and_h2_dry_run_tracks_budgets_and_isolates_state(self):
        """H-1: DRY_RUN enforces MAX_NO_BETS_PER_EXPIRY; H-2: live hwm.json stays untouched."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            paths = AppPaths(
                repo_root=root,
                config_dir=root / "cfg",
                data_dir=root / "data",
                model_dir=root / "models",
            )
            paths.data_dir.mkdir(parents=True, exist_ok=True)
            paths.model_dir.mkdir(parents=True, exist_ok=True)
            paths.hwm_json.write_text(json.dumps({"hwm": 50.0}), encoding="utf-8")
            paths.classifier_model.write_bytes(b"placeholder")

            # Build 200 calm 1m candles
            now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
            candle_df = pd.DataFrame(
                {
                    "timestampms": [now_ms - (200 - i) * 60_000 for i in range(200)],
                    "open": [85000.0] * 200,
                    "high": [85020.0] * 200,
                    "low": [84980.0] * 200,
                    "close": [85000.0] * 200,
                    "volume": [10.0] * 200,
                }
            )
            close_time = (datetime.now(timezone.utc) + timedelta(minutes=30)).isoformat()
            mkts = [
                {
                    "ticker": f"KXBTCD-26DEC0918-T{strike}",
                    "close_time": close_time,
                    "floor_strike": float(strike),
                    "yes_ask_dollars": 0.40,
                    "no_ask_dollars": 0.60,
                }
                for strike in (85400, 85600, 85800)
            ]

            mock_signer = MagicMock()
            mock_signer.key_id = "testkey123"

            def _fake_get(url, **kw):
                resp = MagicMock()
                if "/portfolio/balance" in url:
                    resp.json.return_value = {"balance": 999_000}  # $9,990 dry balance!
                elif "/portfolio/positions" in url:
                    resp.json.return_value = {"event_positions": [], "market_positions": []}
                elif "/markets?" in url:
                    resp.json.return_value = {"markets": mkts}
                return resp

            mock_signer.get.side_effect = _fake_get

            cfg = TradingConfig(
                dry_run=True,
                allow_cpu_fallback=True,
                max_no_bets_per_expiry=1,  # H-1: must cap dry-run NO bets at 1!
                max_placements_per_run=5,
                min_edge=0.05,
                max_edge=0.25,
                taker_fee_rate=0.07,
            )

            with (
                patch.object(auto_trader.KalshiSigner, "from_config", return_value=mock_signer),
                patch.object(auto_trader, "fetch_live_candles", return_value=candle_df),
                patch.object(auto_trader, "pick_device", return_value="cpu"),
                patch.object(auto_trader, "load_classifier", return_value=_FixedProbModel(0.20)),
                patch.object(auto_trader, "detect_expected_features", return_value=(8, 0)),
            ):
                rc = auto_trader.run(cfg=cfg, paths=paths)

            self.assertEqual(rc, 0)
            # H-2: Live hwm.json MUST still be $50.00, while hwm.dry.json captured dry state
            self.assertEqual(json.loads(paths.hwm_json.read_text())["hwm"], 50.0)
            self.assertTrue(paths.hwm_dry_json.exists())

            # H-1: Only 1 NO trade should have been recorded (not all 3!)
            con = sqlite3.connect(str(paths.auto_trader_db))
            n_dry = con.execute("SELECT COUNT(*) FROM trades WHERE status='dry_run'").fetchone()[0]
            con.close()
            self.assertEqual(n_dry, 1)

    def test_h3_positions_snapshot_fails_closed(self):
        """API failure in fetch_positions_snapshot returns ok=False and aborts trading."""
        bad_signer = MagicMock()
        bad_signer.get.side_effect = RuntimeError("network timeout")
        snap = fetch_positions_snapshot(bad_signer)
        self.assertFalse(snap.ok)
        self.assertEqual(snap.market_positions, {})

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            paths = AppPaths(root, root / "cfg", root / "data", root / "models")
            mock_signer = MagicMock()
            mock_signer.key_id = "testkey123"
            bal_resp = MagicMock()
            bal_resp.json.return_value = {"balance": 10000}
            mock_signer.get.return_value = bal_resp

            with (
                patch.object(auto_trader.KalshiSigner, "from_config", return_value=mock_signer),
                patch.object(
                    auto_trader,
                    "fetch_positions_snapshot",
                    return_value=PositionsSnapshot(0.0, {}, {}, ok=False),
                ),
            ):
                rc = auto_trader.run(cfg=TradingConfig(dry_run=True), paths=paths)
            self.assertEqual(rc, 0)
            # Must abort BEFORE fetching candles or opening auto_trader.db
            self.assertFalse(paths.auto_trader_db.exists())

    def test_h4_h5_h9_h10_maker_ownership_fills_and_inventory(self):
        """H-4: Only cancel maker-owned orders; H-9: reconcile fills into DB."""
        known = {"ord-known-1"}
        self.assertTrue(
            maker_runner.is_maker_owned_order({"client_order_id": "maker-KXBTCD-abc", "order_id": "x"}, known)
        )
        self.assertTrue(
            maker_runner.is_maker_owned_order({"client_order_id": "other", "order_id": "ord-known-1"}, known)
        )
        self.assertFalse(
            maker_runner.is_maker_owned_order({"client_order_id": "daemon-YES-123", "order_id": "ord-foreign"}, known)
        )
        self.assertFalse(
            maker_runner.is_maker_owned_order({"order_id": "manual-ui-order"}, known)
        )

        # H-9: reconcile_maker_fills updates filled_count and transitions status to 'filled'
        with tempfile.TemporaryDirectory() as td:
            con = maker_runner.open_maker_db(Path(td) / "maker.db")
            con.execute(
                """INSERT INTO maker_orders
                   (placed_at, ticker, strike, side, bid_cents, ask_cents, count,
                    cost_dollars, order_id, status)
                   VALUES ('2026-12-08T00:00:00Z', 'T1', 86000, 'NO', 75, 78, 4, 3.0, 'oid-1', 'resting')"""
            )
            con.commit()
            maker_runner.reconcile_maker_fills(
                con,
                fills=[{"order_id": "oid-1", "count": 2}, {"order_id": "oid-1", "count": 2}],
                resting_order_ids=set(),
            )
            row = con.execute("SELECT status, filled_count FROM maker_orders WHERE order_id='oid-1'").fetchone()
            con.close()
            self.assertEqual(row["status"], "filled")
            self.assertEqual(row["filled_count"], 4)

    def test_h6_h7_h8_h9_daemon_scheduler_watchdog_rehydrate_and_fills(self):
        """Test daemon H-6 atomic claim, H-7 watchdog exit, H-8 rehydration, H-9 fill-aware PnL."""
        try:
            import aiosqlite  # noqa: F401
        except ImportError:
            self.skipTest("aiosqlite not installed")

        from kalshi_trader.daemon.daemon import watchdog_loop
        from kalshi_trader.daemon.db import (
            insert_run,
            insert_trade,
            load_open_placed_orders,
            open_db,
            sync_settlement_to_db,
            update_order_fill_count,
        )
        from kalshi_trader.daemon.scheduler import claim_due_job, schedule_job

        async def _run():
            with tempfile.TemporaryDirectory() as td:
                db = await open_db(Path(td) / "daemon.db")
                try:
                    # H-6: Two concurrent consumers must claim the due job AT MOST ONCE
                    past = datetime.now(timezone.utc) - timedelta(minutes=1)
                    await schedule_job(db, "strategy:20261208T1800", past)
                    r1, r2 = await asyncio.gather(
                        claim_due_job(db),
                        claim_due_job(db),
                    )
                    claimed = [r for r in (r1, r2) if r is not None]
                    self.assertEqual(claimed, ["strategy:20261208T1800"])

                    # H-8 & H-9: Rehydrate open placed orders & settle on actual filled_count
                    run_id = await insert_run(
                        db,
                        {"current_price": 85000.0, "mins_to_expiry": 30.0, "rsi": 50.0,
                         "volatility": 20.0, "momentum": 0.0, "macd_hist": 0.0, "opportunities": []},
                        balance=100.0,
                        dry_run=False,
                    )
                    await insert_trade(
                        db, run_id,
                        {"ticker": "T-UNFILLED", "strike": 86000.0, "side": "NO", "yes_price": 0.40, "no_price": 0.60, "model_prob": 0.80, "edge": 0.18},
                        count=5, cost=3.0, client_order_id="cid-u", order_id="oid-u", status="placed",
                    )
                    await insert_trade(
                        db, run_id,
                        {"ticker": "T-PARTIAL", "strike": 86000.0, "side": "NO", "yes_price": 0.60, "no_price": 0.40, "model_prob": 0.80, "edge": 0.38},
                        count=10, cost=4.0, client_order_id="cid-p", order_id="oid-p", status="placed",
                    )
                    open_orders = await load_open_placed_orders(db)
                    open_tickers = {o["ticker"] for o in open_orders}
                    self.assertIn("T-UNFILLED", open_tickers)
                    self.assertIn("T-PARTIAL", open_tickers)

                    # 0 fills -> unfilled with $0.00 PnL!
                    await update_order_fill_count(db, "oid-u", 0)
                    await sync_settlement_to_db(db, "T-UNFILLED", "no", "2026-12-08T18:00:00Z", 0, {})
                    async with db.execute("SELECT status, pnl FROM daemon_trades WHERE ticker='T-UNFILLED'") as cur:
                        u_row = await cur.fetchone()
                    self.assertEqual(u_row["status"], "unfilled")
                    self.assertAlmostEqual(u_row["pnl"], 0.0)

                    # Partial fill: 5 of 10 contracts filled @ 40c -> cost=$2.00, fee=$0.09, win payout=$5.00 -> PnL=$2.91
                    await update_order_fill_count(db, "oid-p", 5)
                    await sync_settlement_to_db(db, "T-PARTIAL", "no", "2026-12-08T18:00:00Z", 500, {})
                    async with db.execute("SELECT status, pnl, filled_count FROM daemon_trades WHERE ticker='T-PARTIAL'") as cur:
                        p_row = await cur.fetchone()
                    self.assertEqual(p_row["status"], "settled_win")
                    self.assertEqual(p_row["filled_count"], 5)
                    self.assertAlmostEqual(p_row["pnl"], 2.91, places=4)

                    # H-7: Watchdog detects dead core task immediately
                    async def _crash():
                        raise RuntimeError("boom")

                    dead_task = asyncio.create_task(_crash(), name="crashed-loop")
                    await asyncio.sleep(0)
                    # watchdog_loop must return immediately (not hang forever)
                    await asyncio.wait_for(watchdog_loop([dead_task]), timeout=1.0)
                    # Consume task exception cleanly
                    with self.assertRaises(RuntimeError):
                        await dead_task
                finally:
                    await db.close()

        asyncio.run(_run())

    def test_h11_orderbook_best_bid_is_sort_order_independent(self):
        """Kalshi L2 bids may be ascending OR descending — best bid must always be max(price)."""
        asc_snap = parse_orderbook_payload(
            "T-ASC",
            {"orderbook": {"yes": [[5, 10], [40, 20], [58, 15]], "no": [[10, 5], [40, 12]]}},
        )
        desc_snap = parse_orderbook_payload(
            "T-DESC",
            {"orderbook": {"yes": [[58, 15], [40, 20], [5, 10]], "no": [[40, 12], [10, 5]]}},
        )
        self.assertEqual(asc_snap.best_yes_bid, 58)
        self.assertEqual(desc_snap.best_yes_bid, 58)
        self.assertEqual(asc_snap.best_no_bid, 40)
        self.assertEqual(desc_snap.best_no_bid, 40)
        self.assertEqual(asc_snap.market_spread, 2)
        self.assertEqual(desc_snap.market_spread, 2)

    def test_h12_fresh_auto_trader_db_has_settlements_raw_and_trade_outcomes_view(self):
        """Fresh auto_trader.db must immediately support Rust TUI queries."""
        with tempfile.TemporaryDirectory() as td:
            con = open_auto_trader_db(Path(td) / "auto_trader.db")
            try:
                rows = con.execute("SELECT * FROM trade_outcomes").fetchall()
                self.assertEqual(rows, [])
                s_rows = con.execute("SELECT * FROM settlements_raw").fetchall()
                self.assertEqual(s_rows, [])
            finally:
                con.close()

    def test_h13_safe_by_default_dry_run_and_systemd_units(self):
        """DRY_RUN defaults to True (even if DRY_RUN=''), and live units require EnvironmentFile."""
        with patch.dict(os.environ, {"DRY_RUN": ""}, clear=False):
            self.assertTrue(TradingConfig.from_env().dry_run)
            self.assertTrue(MakerConfig.from_env().dry_run)

        env_no_dry = {k: v for k, v in os.environ.items() if k != "DRY_RUN"}
        with patch.dict(os.environ, env_no_dry, clear=True):
            self.assertTrue(TradingConfig.from_env().dry_run)
            self.assertTrue(MakerConfig.from_env().dry_run)

        repo_root = Path(__file__).resolve().parent.parent
        for unit in ("kalshi-auto-trader.service", "kalshi-daemon.service", "kalshi-maker.service"):
            text = (repo_root / "systemd" / unit).read_text(encoding="utf-8")
            self.assertNotIn("EnvironmentFile=-", text, f"{unit} must not use optional -EnvironmentFile")

    def test_h14_one_cent_price_normalizes_to_0_01_not_1_00(self):
        """normalize_kalshi_price must convert cent value `1` -> 0.01, never 1.00!"""
        self.assertAlmostEqual(normalize_kalshi_price({"yes_bid": 1}, "yes_bid_dollars", "yes_bid"), 0.01)
        self.assertAlmostEqual(normalize_kalshi_price({"yes_bid": 55}, "yes_bid_dollars", "yes_bid"), 0.55)
        self.assertAlmostEqual(normalize_kalshi_price({"yes_bid": 99}, "yes_bid_dollars", "yes_bid"), 0.99)
        self.assertAlmostEqual(normalize_kalshi_price({"yes_bid": 0}, "yes_bid_dollars", "yes_bid"), 0.0)
        self.assertAlmostEqual(
            normalize_kalshi_price({"yes_bid_dollars": 1.0}, "yes_bid_dollars", "yes_bid"), 1.0
        )


class TestMediumRemediations(unittest.TestCase):
    def test_m3_bucket_for_clamps_to_nearest_boundary(self):
        ensemble = [
            ("short", 10.0, 25.0, "m15"),
            ("mid", 25.0, 45.0, "m30"),
            ("long", 45.0, 90.0, "m60"),
        ]
        self.assertEqual(bucket_for(5.0, ensemble), 0)
        self.assertEqual(bucket_for(120.0, ensemble), 2)
        self.assertEqual(bucket_for(30.0, ensemble), 1)

    def test_m4_and_m5_device_pins_best_gpu_and_never_pkills_ollama(self):
        fake_out = "1200\n8000\n"
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("CUDA_VISIBLE_DEVICES", None)
            with patch("kalshi_trader.device.subprocess.check_output", return_value=fake_out):
                dev = pick_device(min_free_mib=1500)
                self.assertEqual(dev, "cuda")
                self.assertEqual(os.environ.get("CUDA_VISIBLE_DEVICES"), "1")

        # M-5: evict_ollama must never invoke pkill
        with patch("kalshi_trader.device.subprocess.run") as mock_run:
            mock_resp = MagicMock(status_code=200)
            mock_resp.json.return_value = {"models": []}
            with patch("kalshi_trader.device.requests.get", return_value=mock_resp):
                evict_ollama()
            mock_run.assert_not_called()

    def test_m6_m7_m8_m9_collector_and_residual_data_hygiene(self):
        """M-6 retry backoff, M-7 series isolation, M-8 one-sided quote NULL mid, M-9 NaN spread."""
        now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
        close_iso = (datetime.fromtimestamp((now_ms + 30 * 60_000) / 1000, tz=timezone.utc)).isoformat()
        spot_ctx = {
            "spot_price": 85000.0,
            "rv_5m": 0.001, "rv_15m": 0.002, "rv_60m": 0.004,
            "ret_5m": 0.0, "ret_15m": 0.0, "ret_60m": 0.0,
            "rsi_14": 50.0, "macd_hist": 0.0,
        }

        # M-8: One-sided book (missing yes_bid) -> yes_mid is None, spread is None
        one_sided = build_snapshot_rows(
            [{"ticker": "KXBTCD-1SIDE", "close_time": close_iso, "floor_strike": 85250.0, "yes_ask_dollars": 0.60}],
            spot_ctx,
            captured_at_ms=now_ms,
            series_ticker="KXBTCD",
        )
        self.assertEqual(len(one_sided), 1)
        self.assertIsNone(one_sided[0]["yes_mid"])
        self.assertIsNone(one_sided[0]["spread"])

        # M-7: Non-BTC series (KXHIGHNY) must NOT record BTC spot_price/indicators
        wx_rows = build_snapshot_rows(
            [{"ticker": "KXHIGHNY-T72", "close_time": close_iso, "floor_strike": 72.0, "yes_bid_dollars": 0.45, "yes_ask_dollars": 0.50}],
            spot_ctx,
            captured_at_ms=now_ms,
            series_ticker="KXHIGHNY",
            max_strike_dist_pct=1e9,
        )
        self.assertEqual(len(wx_rows), 1)
        self.assertEqual(wx_rows[0]["series_ticker"], "KXHIGHNY")
        self.assertIsNone(wx_rows[0]["spot_price"])
        self.assertIsNone(wx_rows[0]["rv_5m"])

        # M-6, M-7, M-8, M-9 end-to-end with SQLite
        with tempfile.TemporaryDirectory() as td:
            db_path = Path(td) / "markets.db"
            con = init_market_db(db_path)
            try:
                btc_rows = build_snapshot_rows(
                    [{"ticker": "KXBTCD-GOOD", "close_time": close_iso, "floor_strike": 85250.0, "yes_bid_dollars": 0.48, "yes_ask_dollars": 0.52}],
                    spot_ctx,
                    captured_at_ms=now_ms,
                    series_ticker="KXBTCD",
                )
                insert_snapshots(con, btc_rows + one_sided + wx_rows)
                # Mark all 3 settled
                for t in ("KXBTCD-GOOD", "KXBTCD-1SIDE", "KXHIGHNY-T72"):
                    con.execute(
                        "INSERT INTO market_settlements (ticker, event_ticker, strike, close_time_ms, result, settled_at) "
                        "VALUES (?, 'EV', 1, ?, 'yes', '2026-12-08T00:00:00Z')",
                        (t, now_ms + 30 * 60_000),
                    )
                # Null out spread on KXBTCD-GOOD and yes_bid to test M-9 preservation of NaN spread
                con.execute("UPDATE market_snapshots SET spread=NULL, yes_bid=NULL WHERE ticker='KXBTCD-GOOD'")
                con.commit()

                # M-6: Expired stuck ticker increments settlement_attempts and stops after max_attempts
                stuck_row = dict(btc_rows[0])
                stuck_row["ticker"] = "KXBTCD-STUCK"
                stuck_row["close_time_ms"] = now_ms - 600_000
                insert_snapshots(con, [stuck_row])

                with patch(
                    "kalshi_trader.market_collector._http_get_json",
                    return_value={"market": {"result": ""}},
                ) as mock_get:
                    backfill_settlements(con, now_ms=now_ms, max_attempts=2, retry_backoff_ms=0)
                    backfill_settlements(con, now_ms=now_ms + 1, max_attempts=2, retry_backoff_ms=0)
                    backfill_settlements(con, now_ms=now_ms + 2, max_attempts=2, retry_backoff_ms=0)
                    # Should only query twice, then stop retrying!
                    self.assertEqual(mock_get.call_count, 2)
            finally:
                con.close()

            df = load_joined_dataset(db_path, series_ticker="KXBTCD")
            # Only KXBTCD-GOOD qualifies (KXBTCD-1SIDE has NULL yes_mid; KXHIGHNY-T72 is another series)
            self.assertEqual(list(df["ticker"]), ["KXBTCD-GOOD"])
            # M-9: spread must stay NaN (not imputed to 0.0!)
            self.assertTrue(pd.isna(df.iloc[0]["spread"]))

    def test_m10_maker_never_jumps_bid_far_above_best_bid(self):
        cfg = MakerConfig(min_bid_cents=15, improve_bid_cents=1)
        # Best bid is 5c, ask is 25c -> 5 + 1 = 6c < 15c -> must return None (never jump to 15c!)
        self.assertIsNone(_pick_passive_bid_cents(5, 25, 0.30, cfg))
        # Best bid is 14c, ask is 25c -> 14 + 1 = 15c >= 15c -> allowed
        self.assertEqual(_pick_passive_bid_cents(14, 25, 0.30, cfg), 15)

    def test_m11_and_m12_bracket_scanner_gap_detection_and_skew_none_ask(self):
        # M-12: Interior gap between 62 and 65 -> NOT collectively exhaustive!
        gapped = [
            BracketMarket("B1", "EV", "KXHIGHNY", "<=60", "less", None, 60.0, 0.20, 0.22, 0.78, 0.80, 0.21, 10, ""),
            BracketMarket("B2", "EV", "KXHIGHNY", "61-62", "between", 61.0, 62.0, 0.20, 0.22, 0.78, 0.80, 0.21, 10, ""),
            BracketMarket("B3", "EV", "KXHIGHNY", ">=65", "greater", 65.0, None, 0.20, 0.22, 0.78, 0.80, 0.21, 10, ""),
        ]
        self.assertFalse(is_collectively_exhaustive(gapped))
        # Must NOT emit dutch_book_yes on a gapped partition!
        res = detect_partition_mispricings("EV", gapped, mutually_exclusive=True)
        self.assertEqual([r for r in res if r.kind == "dutch_book_yes"], [])

        # M-11: Skew leg with no_ask=None must not raise TypeError in float(None)
        skew_mkts = [
            BracketMarket("S1", "EVS", "KX", "A", "custom", None, None, 0.55, 0.59, None, None, 0.57, 10, ""),
            BracketMarket("S2", "EVS", "KX", "B", "custom", None, None, 0.55, 0.59, None, None, 0.57, 10, ""),
        ]
        skew_res = detect_partition_mispricings("EVS", skew_mkts, mutually_exclusive=True, min_skew=0.05)
        self.assertEqual(len(skew_res), 1)
        self.assertEqual(skew_res[0].kind, "partition_sum_skew")
        self.assertEqual(skew_res[0].legs[0].ask_price, 0.0)

    def test_m14_paper_trader_isolated_db_and_bid_mtm(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            paths = AppPaths(root, root / "cfg", root / "data", root / "models")
            self.assertNotEqual(paths.paper_trader_db, paths.auto_trader_db)

            # _fetch_mtm_positions marks at exit BID (not ask) and holds last_known on fetch error
            mock_signer = MagicMock()
            ok_resp = MagicMock()
            ok_resp.json.return_value = {
                "market": {"yes_bid_dollars": 0.42, "yes_ask_dollars": 0.58}
            }
            mock_signer.get.return_value = ok_resp
            trades = [{"ticker": "T1", "side": "YES", "count": 2, "price_cents": 50, "cost_dollars": 1.0}]
            last_known: dict[str, dict[str, float]] = {}
            _, mtm1, _, pos_list1 = paper_trader._fetch_mtm_positions(trades, mock_signer, last_known)
            self.assertEqual(pos_list1[0]["cur_cents"], 42)
            self.assertAlmostEqual(mtm1, 0.84)

            # On fetch error, holds last_known mark (0.42) instead of marking to 0.0
            mock_signer.get.side_effect = RuntimeError("503")
            _, mtm2, _, pos_list2 = paper_trader._fetch_mtm_positions(trades, mock_signer, last_known)
            self.assertEqual(pos_list2[0]["cur_cents"], 42)
            self.assertAlmostEqual(mtm2, 0.84)

    def test_m16_mock_trader_voids_stuck_unsettled_trades_after_max_attempts(self):
        with tempfile.TemporaryDirectory() as td:
            mcon = open_mock_db(Path(td) / "mock.db", start_balance=100.0)
            mcon.execute(
                """INSERT INTO mock_trades
                   (placed_at, ticker, strike, side, count, price_cents, cost_dollars, status)
                   VALUES ('2026-06-02T16:00:00Z', 'T-VOID', 85000, 'NO', 5, 40, 2.0, 'pending')"""
            )
            mcon.commit()
            s_mock = MagicMock()
            s_resp = MagicMock()
            s_resp.json.return_value = {"market": {"result": ""}}
            s_mock.get.return_value = s_resp

            settle_pending_mock_trades(mcon, s_mock, max_attempts=2)
            row1 = mcon.execute("SELECT status, settle_attempts FROM mock_trades WHERE ticker='T-VOID'").fetchone()
            self.assertEqual(row1[0], "pending")
            self.assertEqual(row1[1], 1)

            settle_pending_mock_trades(mcon, s_mock, max_attempts=2)
            row2 = mcon.execute("SELECT status, settle_attempts FROM mock_trades WHERE ticker='T-VOID'").fetchone()
            self.assertEqual(row2[0], "void")
            self.assertEqual(row2[1], 2)
            mcon.close()

    def test_m20_atomic_hwm_and_streak_writes_leave_no_temp_files(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            hwm_p = d / "hwm.json"
            streak_p = d / "streak.json"
            hwm, dd = update_hwm(125.0, hwm_path=hwm_p)
            self.assertAlmostEqual(hwm, 125.0)
            self.assertAlmostEqual(dd, 0.0)
            save_streak({"consecutive_losses": 1, "last_loss_side": "NO"}, streak_path=streak_p)
            self.assertEqual(load_streak(streak_path=streak_p)["consecutive_losses"], 1)
            # No leftover .tmp files in directory
            leftovers = [p.name for p in d.iterdir() if p.name.endswith(".tmp")]
            self.assertEqual(leftovers, [])


if __name__ == "__main__":
    unittest.main()
